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
//!
//! `--conformance` runs PriSm5's own cases (`rdna::conformance`) through the same `Dispatch`; the
//! request files serve external suites.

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

/// Reads a request's words in order.
struct Reader<'a> {
    w: &'a [u32],
    i: usize,
}

impl Reader<'_> {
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

/// A buffer of the request: its address in the test process, byte length and copy in guest memory.
struct Buffer {
    orig: u64,
    len: u64,
    at: u64,
}

/// Fresh guest memory for one request. Never freed: each request gets addresses no earlier one
/// used, so nothing kept by address (decoded programs, translations, GPU-side copies) can serve
/// one request another's state. A suite run uses a few hundred MiB of guest address space.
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

/// One compute dispatch: its registers, program and buffers (by their addresses in the requester;
/// user-data pointers to them are rebased).
pub struct Dispatch {
    pub wave64: bool,
    /// COMPUTE_PGM_RSRC1 (the float mode with it) and RSRC2 (its LDS_SIZE is set from `lds`).
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub groups: [u32; 3],
    /// The size in threads instead (`USE_THREAD_DIMENSIONS`): the last workgroup may be partial.
    pub sized: Option<[u32; 3]>,
    /// LDS bytes.
    pub lds: u32,
    pub code_orig: u64,
    pub code: Vec<u32>,
    /// At most 16 dwords.
    pub user: Vec<u32>,
    /// (Original address, bytes.)
    pub buffers: Vec<(u64, Vec<u8>)>,
}

/// COMPUTE_PGM_RSRC1 as the titles run (FLOAT_MODE 0xC0, DX10_CLAMP), with VGPR / SGPR blocks for
/// any small program.
pub const RSRC1_TITLE: u32 = 0x3F | 0xF << 6 | 0xC0 << 12 | 1 << 21;

impl Dispatch {
    /// Parses a `RUN1` request.
    fn parse(req: &[u32]) -> Result<Dispatch, String> {
        let mut r = Reader { w: req, i: 0 };
        if r.u()? != REQ {
            return Err("not a RUN1 request".into());
        }
        let wave64 = r.u()? == 64;
        let (rsrc1, rsrc2) = (r.u()?, r.u()?);
        let threads = [r.u()?, r.u()?, r.u()?];
        let groups = [r.u()?, r.u()?, r.u()?];
        let lds = r.u()?;
        let code_orig = r.u()? as u64 | (r.u()? as u64) << 32;
        let n = r.u()? as usize;
        let code = r.take(n)?.to_vec();
        let n = r.u()? as usize;
        let user = r.take(n)?.to_vec();
        let nb = r.u()? as usize;
        let mut buffers = Vec::with_capacity(nb);
        for _ in 0..nb {
            let orig = r.u()? as u64 | (r.u()? as u64) << 32;
            let len = r.u()? as usize;
            let bytes: Vec<u8> = r.take(len.div_ceil(4))?.iter().flat_map(|w| w.to_le_bytes()).take(len).collect();
            buffers.push((orig, bytes));
        }
        Ok(Dispatch { wave64, rsrc1, rsrc2, threads, groups, sized: None, lds, code_orig, code, user, buffers })
    }

    /// Runs the dispatch on the GPU; the buffers' contents after it.
    pub fn run(&self) -> Result<Vec<Vec<u8>>, String> {
        if self.user.len() > 16 {
            return Err(format!("{} user-data dwords (USER_DATA holds 16)", self.user.len()));
        }
        let mut bufs = Vec::with_capacity(self.buffers.len() + 1);
        for (k, (orig, data)) in self.buffers.iter().enumerate() {
            let at = guest(data.len() as u64, &format!("run-dispatch buffer {k}"))?;
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), at as *mut u8, data.len()) };
            bufs.push(Buffer { orig: *orig, len: data.len() as u64, at });
        }
        let code_at = guest(self.code.len() as u64 * 4, "run-dispatch program")?;
        unsafe { std::ptr::copy_nonoverlapping(self.code.as_ptr(), code_at as *mut u32, self.code.len()) };
        bufs.push(Buffer { orig: self.code_orig, len: self.code.len() as u64 * 4, at: code_at });
        let mut user = self.user.clone();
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
        let rsrc2 = (self.rsrc2 & !(0x1FF << 15)) | (self.lds.div_ceil(512).min(0x1FF) << 15);
        let set = |offset: u32, values: &[u32]| unsafe { agc_cmd::sceAgcCbSetShRegisterRangeDirect(cbp, offset, values.as_ptr(), values.len() as u32) };
        let mut ok = set(NUM_THREAD_X, &self.threads) != 0;
        ok &= set(PGM_LO, &[(code_at >> 8) as u32, (code_at >> 40) as u32]) != 0;
        ok &= set(PGM_RSRC1, &[self.rsrc1, rsrc2]) != 0;
        ok &= set(RESOURCE_LIMITS, &[0]) != 0;
        if !user.is_empty() {
            ok &= set(USER_DATA_0, &user) != 0;
        }
        let modifier = if self.wave64 { 0 } else { 0x8000 } | if self.sized.is_some() { 1 << 5 } else { 0 };
        let g = self.sized.unwrap_or(self.groups).map(|n| n.max(1));
        ok &= unsafe { agc_cmd::sceAgcCbDispatch(cbp, g[0], g[1], g[2], modifier) } != 0;
        // End of pipe (BOTTOM_OF_PIPE_TS), 32-bit data, no interrupt.
        ok &= unsafe { agc_cmd::sceAgcCbReleaseMem(cbp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } != 0;
        if !ok {
            return Err("command buffer writers failed".into());
        }
        // (The writers moved the upward cursor through the pointer.)
        let dwords = ((unsafe { std::ptr::read_volatile((cbp + 16) as *const u64) } - cb_mem) / 4) as u32;
        super::submit(super::GFX, vec![(cb_mem, dwords)]);
        // Nothing follows (no flip): the command processor completes its recorded work, the
        // label's write included, as a frame replay's quiesce has it.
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
        // (The program's copy, last, is not returned.)
        let n = self.buffers.len();
        Ok(bufs[..n].iter().map(|b| unsafe { std::slice::from_raw_parts(b.at as *const u8, b.len as usize) }.to_vec()).collect())
    }
}

/// Runs one request; the answer's words.
fn one(req: &[u32]) -> Result<Vec<u32>, String> {
    let mut out = vec![RSP, 0];
    for b in Dispatch::parse(req)?.run()? {
        out.push(b.len() as u32);
        out.extend(words(&b));
    }
    Ok(out)
}

/// `prism5 --app <game> --conformance`: runs `rdna::conformance`'s cases on the GPU; the exit
/// status (0 when every case gives the hardware's output).
pub fn conformance() -> i32 {
    use rdna::conformance as c;
    let mut failed = 0;
    let whole = c::cases().into_iter().map(|c| (c, None));
    let cases: Vec<_> = whole.chain(c::sized_cases().into_iter().map(|(c, n)| (c, Some([n, 1, 1])))).collect();
    for (case, sized) in &cases {
        let d = Dispatch {
            wave64: case.wave64,
            rsrc1: RSRC1_TITLE,
            rsrc2: case.rsrc2(),
            threads: [case.threads(), 1, 1],
            groups: [1, 1, 1],
            sized: *sized,
            lds: case.lds,
            code_orig: 0,
            code: case.code.clone(),
            user: case.user_data(c::INPUT_BASE, c::OUTPUT_BASE),
            buffers: vec![
                (c::INPUT_BASE, case.input.iter().flat_map(|w| w.to_le_bytes()).collect()),
                (c::OUTPUT_BASE, vec![c::UNWRITTEN; case.expect.len()].iter().flat_map(|w| w.to_le_bytes()).collect()),
            ],
        };
        // (Per case: PASS, or FAIL and each differing instruction with its count and first
        // difference.)
        match d.run().map(|b| c::summary(case, &words(&b[1]))) {
            Ok(diffs) if diffs.is_empty() => println!("PASS {}", case.name),
            Ok(diffs) => {
                failed += 1;
                println!("FAIL {}", case.name);
                for x in diffs {
                    println!("  {x}");
                }
            }
            Err(e) => {
                failed += 1;
                println!("FAIL {}: {e}", case.name);
            }
        }
    }
    println!("conformance: {} of {} cases pass", cases.len() - failed, cases.len());
    (failed != 0) as i32
}

/// Little-endian words of `bytes`, the last one zero-padded.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }).collect()
}

/// Writes the answer to request `path` (`<name>.resp`, through a temporary name).
fn answer(path: &Path, out: &[u32]) {
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tmp = path.with_extension("resp.tmp");
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, path.with_extension("resp"));
    }
}

/// Serves the requests in `dir` until a `stop` file appears; the exit status.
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
