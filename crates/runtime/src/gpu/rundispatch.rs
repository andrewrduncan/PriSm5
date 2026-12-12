//! `prism5 --app <game> --run-dispatch <dir>`: runs single compute dispatches through the whole GPU
//! path (libSceAgc writers, command processor, translation, the backend) for conformance tests.
//!
//! A server: each `<name>.req` that appears in `<dir>` is one dispatch; its answer is written to
//! `<name>.resp` (through a temporary name), and the request removed. A file named `stop` ends it.
//!
//! Request (little-endian u32 words): `RUN1`, wave size (32/64), COMPUTE_PGM_RSRC1, RSRC2,
//! threads x/y/z, groups x/y/z, LDS bytes, the program's original address (lo, hi), its dword count
//! and dwords, the user-data count and dwords, then the buffer count and per buffer its original
//! address (lo, hi), byte length and bytes (padded to dwords). The program and buffers are copied
//! into guest memory; user-data dword pairs that address an original buffer (a V#'s 48-bit base or
//! a 64-bit pointer) are rewritten to the copies. The command buffer sets the compute registers
//! (RSRC1 carries the float mode as the title's would), dispatches, and ends with a RELEASE_MEM
//! label the server waits for; the buffers are then read back.
//!
//! Answer: `RSP1`, status (0 done, 1 failed), then on success per buffer its byte length and bytes;
//! on failure the message's byte length and bytes.

use crate::hle::libs::agc_cmd;
use crate::mem;
use std::path::Path;
use std::time::{Duration, Instant};

const REQ: u32 = u32::from_le_bytes(*b"RUN1");
const RSP: u32 = u32::from_le_bytes(*b"RSP1");

/// Shader registers (offsets from 0x2C00, SET_SH_REG).
const NUM_THREAD_X: u32 = 0x207;
const PGM_LO: u32 = 0x20C;
const PGM_RSRC1: u32 = 0x212;
const RESOURCE_LIMITS: u32 = 0x215;
const USER_DATA_0: u32 = 0x240;

struct Words<'a> {
    w: &'a [u32],
    i: usize,
}

impl Words<'_> {
    fn u(&mut self) -> Result<u32, String> {
        let x = *self.w.get(self.i).ok_or("request truncated")?;
        self.i += 1;
        Ok(x)
    }
    fn take(&mut self, n: usize) -> Result<&[u32], String> {
        let s = self.w.get(self.i..self.i + n).ok_or("request truncated")?;
        self.i += n;
        Ok(s)
    }
}

struct Buffer {
    orig: u64,
    len: u64,
    at: u64,
}

fn guest(len: u64, name: &str) -> Result<u64, String> {
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    mem::MEM.lock().alloc_internal(len.max(mem::PAGE), prot, name).map_err(|e| format!("guest memory for {name}: {e:?}"))
}

/// Points dword pairs of `user` that address an original buffer at its copy.
fn rebase(user: &mut [u32], bufs: &[Buffer]) {
    let find = |a: u64| bufs.iter().find(|b| a >= b.orig && a < b.orig + b.len.max(1));
    let mut i = 0;
    while i + 1 < user.len() {
        let wide = user[i] as u64 | (user[i + 1] as u64) << 32;
        let base48 = user[i] as u64 | ((user[i + 1] & 0xFFFF) as u64) << 32;
        if let Some(b) = find(wide) {
            let a = wide - b.orig + b.at;
            user[i] = a as u32;
            user[i + 1] = (a >> 32) as u32;
            i += 2;
        } else if let Some(b) = find(base48) {
            let a = base48 - b.orig + b.at;
            user[i] = a as u32;
            user[i + 1] = (user[i + 1] & !0xFFFF) | ((a >> 32) as u32 & 0xFFFF);
            i += 2;
        } else {
            i += 1;
        }
    }
}

fn one(req: &[u32]) -> Result<Vec<u32>, String> {
    let mut r = Words { w: req, i: 0 };
    if r.u()? != REQ {
        return Err("not a RUN1 request".into());
    }
    let wave = r.u()?;
    let rsrc1 = r.u()?;
    let rsrc2_in = r.u()?;
    let threads = [r.u()?, r.u()?, r.u()?];
    let groups = [r.u()?, r.u()?, r.u()?];
    let lds = r.u()?;
    let code_orig = r.u()? as u64 | (r.u()? as u64) << 32;
    let n = r.u()? as usize;
    let code = r.take(n)?.to_vec();
    let n = r.u()? as usize;
    let mut user = r.take(n)?.to_vec();
    let nb = r.u()? as usize;
    let mut bufs = Vec::with_capacity(nb + 1);
    let mut datas = Vec::with_capacity(nb);
    for k in 0..nb {
        let orig = r.u()? as u64 | (r.u()? as u64) << 32;
        let len = r.u()? as u64;
        let data = r.take(len.div_ceil(4) as usize)?.to_vec();
        let at = guest(len, &format!("run-dispatch buffer {k}"))?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, at as *mut u8, len as usize) };
        bufs.push(Buffer { orig, len, at });
        datas.push(len);
    }
    let code_at = guest(code.len() as u64 * 4, "run-dispatch program")?;
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), code_at as *mut u32, code.len()) };
    bufs.push(Buffer { orig: code_orig, len: code.len() as u64 * 4, at: code_at });
    rebase(&mut user, &bufs);

    let label = guest(mem::PAGE, "run-dispatch label")?;
    unsafe { std::ptr::write_volatile(label as *mut u32, 0) };
    let cb_len = 64 * 1024u64;
    let cb_mem = guest(cb_len, "run-dispatch command buffer")?;
    // The title-owned CommandBuffer struct `agc::alloc_dw` reads: {bottom, top, cursor_up,
    // cursor_down, callback, user_data, reserved_dw}.
    let mut cb = [cb_mem, cb_mem + cb_len, cb_mem, cb_mem + cb_len, 0, 0, 0u64, 0];
    let cbp = cb.as_mut_ptr() as u64;
    // LDS_SIZE (RSRC2[23:15]) in 512-byte units.
    let rsrc2 = (rsrc2_in & !(0x1FF << 15)) | (lds.div_ceil(512).min(0x1FF) << 15);
    let set = |offset: u32, values: &[u32]| unsafe { agc_cmd::sceAgcCbSetShRegisterRangeDirect(cbp, offset, values.as_ptr(), values.len() as u32) };
    let mut ok = set(NUM_THREAD_X, &threads) != 0;
    ok &= set(PGM_LO, &[(code_at >> 8) as u32, (code_at >> 40) as u32]) != 0;
    ok &= set(PGM_RSRC1, &[rsrc1, rsrc2]) != 0;
    ok &= set(RESOURCE_LIMITS, &[0]) != 0;
    if !user.is_empty() {
        ok &= set(USER_DATA_0, &user[..user.len().min(16)]) != 0;
    }
    let modifier = if wave == 32 { 0x8000 } else { 0 };
    ok &= unsafe { agc_cmd::sceAgcCbDispatch(cbp, groups[0].max(1), groups[1].max(1), groups[2].max(1), modifier) } != 0;
    // End of pipe (BOTTOM_OF_PIPE_TS), 32-bit data, no interrupt.
    ok &= unsafe { agc_cmd::sceAgcCbReleaseMem(cbp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } != 0;
    if !ok {
        return Err("command buffer writers failed".into());
    }
    // (The writers moved the upward cursor through the pointer.)
    let dwords = ((unsafe { std::ptr::read_volatile((cbp + 16) as *const u64) } - cb_mem) / 4) as u32;
    super::submit(super::GFX, vec![(cb_mem, dwords)]);
    // Nothing follows (no flip): the command processor completes its recorded work, the label's
    // write included, as a frame replay's quiesce has it.
    super::enqueue(super::GFX, Vec::new(), Some(super::Ctl::Finish));
    let t0 = Instant::now();
    while unsafe { std::ptr::read_volatile(label as *const u32) } != 1 {
        if t0.elapsed() > Duration::from_secs(30) {
            let q = super::queue(super::GFX);
            let lv = unsafe { std::ptr::read_volatile(label as *const u32) };
            return Err(format!(
                "dispatch did not complete in 30 s (graphics queue: {} entries queued, {} done; label {lv:#x}; command buffer {cb_mem:#x}, {dwords} dwords)",
                q.submitted.load(std::sync::atomic::Ordering::SeqCst),
                q.done.load(std::sync::atomic::Ordering::SeqCst)
            ));
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    let mut out = vec![RSP, 0];
    for (b, &len) in bufs.iter().zip(&datas) {
        out.push(len as u32);
        let mut words = vec![0u32; len.div_ceil(4) as usize];
        unsafe { std::ptr::copy_nonoverlapping(b.at as *const u8, words.as_mut_ptr() as *mut u8, len as usize) };
        out.extend(words);
    }
    Ok(out)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }).collect()
}

fn answer(path: &Path, out: &[u32]) {
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tmp = path.with_extension("resp.tmp");
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, path.with_extension("resp"));
    }
}

pub fn run(dir: &Path) -> i32 {
    info!("run-dispatch: serving requests in {}", dir.display());
    let _ = std::fs::write(dir.join("ready"), b"");
    loop {
        if dir.join("stop").exists() {
            let _ = std::fs::remove_file(dir.join("ready"));
            return 0;
        }
        let mut reqs: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "req")).collect();
        reqs.sort();
        if reqs.is_empty() {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        for p in reqs {
            let Ok(bytes) = std::fs::read(&p) else { continue };
            let out = match one(&words(&bytes)) {
                Ok(v) => v,
                Err(e) => {
                    let mut v = vec![RSP, 1, e.len() as u32];
                    v.extend(words(e.as_bytes()));
                    v
                }
            };
            answer(&p, &out);
            let _ = std::fs::remove_file(&p);
        }
    }
}
