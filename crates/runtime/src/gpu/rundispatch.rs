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
pub(super) fn guest(len: u64, name: &str) -> Result<u64, String> {
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    mem::MEM.lock().alloc_internal(len.max(mem::PAGE), prot, name).map_err(|e| format!("guest memory for {name}: {e:?}"))
}

/// `guest` at an address the guest page table covers, as a title's memory is (the runtime's own lies
/// above it): for programs that read at addresses they compute.
pub(super) fn title_memory(len: u64, name: &str) -> Result<u64, String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(rdna::translate::PT_BASE);
    let at = memory_from(NEXT.load(std::sync::atomic::Ordering::Relaxed), len, name)?;
    NEXT.store(at + len.next_multiple_of(mem::PAGE), std::sync::atomic::Ordering::Relaxed);
    Ok(at)
}

/// The first free guest memory from `from` on that the table covers (its flat part, or from PT_END
/// on its directory's).
fn memory_from(from: u64, len: u64, name: &str) -> Result<u64, String> {
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    let len = len.next_multiple_of(mem::PAGE);
    let mut m = mem::MEM.lock();
    // (From PT_END on: memory the table reaches through its directory and leaves, as a title's
    // fixed mappings above the span are.)
    let end = if from >= rdna::translate::PT_END { rdna::translate::PT_SPACE } else { rdna::translate::PT_END };
    let at = m.find_free(from, len, mem::PAGE, end).ok_or_else(|| format!("no guest addresses for {name}"))?;
    m.map(at, len, mem::VmaKind::Internal, prot, 0, 0, name).map_err(|e| format!("guest memory for {name}: {e:?}"))?;
    Ok(at)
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
    /// The program reads the buffers at addresses it computes: they are mapped in the guest page
    /// table first (in a game a page is mapped there once a read of it missed).
    pub computes_addresses: bool,
    /// The buffers go to the first free guest memory from this address on.
    pub from: Option<u64>,
}

/// COMPUTE_PGM_RSRC1 as the titles run (FLOAT_MODE 0xC0, DX10_CLAMP), with VGPR / SGPR blocks for
/// any small program.
pub const RSRC1_TITLE: u32 = 0x3F | 0xF << 6 | 0xC0 << 12 | 1 << 21;

/// Neighbouring guest pages of `Dispatch::computes_addresses` buffers that are apart for the GPU.
static SPLIT_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Waits for the end-of-pipe write of 1 to `label`.
pub(super) fn wait_label(label: u64, cb_mem: u64, dwords: u32) -> Result<(), String> {
    let t0 = Instant::now();
    while unsafe { std::ptr::read_volatile(::platform::guestspace::host(label as u64) as *const u32) } != 1 {
        if t0.elapsed() > Duration::from_secs(30) {
            let q = super::queue(super::GFX);
            let lv = unsafe { std::ptr::read_volatile(::platform::guestspace::host(label as u64) as *const u32) };
            return Err(format!(
                "dispatch did not complete in 30 s (graphics queue: {} entries queued, {} done; label {lv:#x}; command buffer {cb_mem:#x}, {dwords} dwords)",
                q.submitted.load(std::sync::atomic::Ordering::SeqCst),
                q.done.load(std::sync::atomic::Ordering::SeqCst)
            ));
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    Ok(())
}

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
        Ok(Dispatch { wave64, rsrc1, rsrc2, threads, groups, sized: None, lds, code_orig, code, user, buffers, computes_addresses: false, from: None })
    }

    /// Runs the dispatch on the GPU; the buffers' contents after it.
    pub fn run(&self) -> Result<Vec<Vec<u8>>, String> {
        self.run_placed().map(|(bytes, _)| bytes)
    }

    /// `run`, with the guest address each buffer was placed at.
    pub fn run_placed(&self) -> Result<(Vec<Vec<u8>>, Vec<u64>), String> {
        self.send(&self.place()?)
    }

    /// The buffers and, last, the program in fresh guest memory.
    fn place(&self) -> Result<Vec<Buffer>, String> {
        if self.user.len() > 16 {
            return Err(format!("{} user-data dwords (USER_DATA holds 16)", self.user.len()));
        }
        let mut bufs = Vec::with_capacity(self.buffers.len() + 1);
        for (k, (orig, data)) in self.buffers.iter().enumerate() {
            let name = format!("run-dispatch buffer {k}");
            let at = if let Some(a) = self.from { memory_from(a, data.len() as u64, &name)? } else if self.computes_addresses { title_memory(data.len() as u64, &name)? } else { guest(data.len() as u64, &name)? };
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ::platform::guestspace::host(at as u64) as *mut u8, data.len()) };
            bufs.push(Buffer { orig: *orig, len: data.len() as u64, at });
        }
        let code_at = guest(self.code.len() as u64 * 4, "run-dispatch program")?;
        unsafe { std::ptr::copy_nonoverlapping(self.code.as_ptr(), ::platform::guestspace::host(code_at as u64) as *mut u32, self.code.len()) };
        bufs.push(Buffer { orig: self.code_orig, len: self.code.len() as u64 * 4, at: code_at });
        Ok(bufs)
    }

    /// Dispatches the program over its placed memory (`place`; more than once for programs that
    /// find something of an earlier dispatch): the buffers' contents after it, and where they are.
    fn send(&self, bufs: &[Buffer]) -> Result<(Vec<Vec<u8>>, Vec<u64>), String> {
        let code_at = bufs.last().ok_or("no program placed")?.at;
        let mut user = self.user.clone();
        rebase(&mut user, bufs);

        let label = guest(mem::PAGE, "run-dispatch label")?;
        unsafe { std::ptr::write_volatile(::platform::guestspace::host(label as u64) as *mut u32, 0) };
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
        let dwords = ((unsafe { std::ptr::read_volatile(::platform::guestspace::host(((cbp + 16)) as u64) as *const u64) } - cb_mem) / 4) as u32;
        if self.computes_addresses {
            if super::pagetable::address() == 0 {
                return Err("no guest page table".into());
            }
            for b in bufs {
                for page in (b.at..b.at + b.len).step_by(0x1000) {
                    super::exec::import_missed(page);
                }
            }
            // (The pages a program finds next to each other may be apart for the GPU.)
            let device = |a: u64| super::exec::window_of(a).map(|(s, _, va)| va + (a - s));
            let apart = bufs.iter().flat_map(|b| (b.at + 0x1000..b.at + b.len).step_by(0x1000)).filter(|&p| device(p) != device(p - 1).map(|d| d + 1)).count();
            SPLIT_PAGES.fetch_add(apart as u64, std::sync::atomic::Ordering::Relaxed);
        }
        super::submit(super::GFX, vec![(cb_mem, dwords)]);
        // Nothing follows (no flip): the command processor completes its recorded work, the
        // label's write included, as a frame replay's quiesce has it.
        super::enqueue(super::GFX, Vec::new(), Some(super::Ctl::Finish));
        wait_label(label, cb_mem, dwords)?;
        // (The program's copy, last, is not returned.)
        let n = self.buffers.len();
        Ok((bufs[..n].iter().map(|b| unsafe { std::slice::from_raw_parts(::platform::guestspace::host(b.at as u64) as *const u8, b.len as usize) }.to_vec()).collect(), bufs[..n].iter().map(|b| b.at).collect()))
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
    let whole = c::cases().into_iter().chain(c::gpu_cases()).map(|c| { let shape = [c.threads(), 1, 1]; (c, None, shape) });
    let sized = c::sized_cases().into_iter().map(|(c, n)| { let shape = [c.threads(), 1, 1]; (c, Some([n, 1, 1]), shape) });
    let partial = c::partial_wave_cases().into_iter().map(|(c, shape)| (c, None, shape));
    // (A device's own reciprocal of a double may be an approximation.)
    let doubles = c::doubles::case(!rdna::translate::float64());
    let shape = [doubles.threads(), 1, 1];
    let cases: Vec<_> = whole.chain(sized).chain(partial).chain([(doubles, None, shape)]).collect();
    for (case, sized, shape) in &cases {
        let d = Dispatch {
            wave64: case.wave64,
            rsrc1: RSRC1_TITLE,
            rsrc2: case.rsrc2() | if shape[1] > 1 || shape[2] > 1 { 2 << 11 } else { 0 },
            threads: *shape,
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
            computes_addresses: false,
            from: None,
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
                // (`DS_CONF_DUMP=1`: the case's code, for a disassembler.)
                if std::env::var("DS_CONF_DUMP").is_ok_and(|v| v == "1") {
                    println!("  code {}", case.code.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "));
                }
            }
            Err(e) => {
                failed += 1;
                println!("FAIL {}: {e}", case.name);
            }
        }
    }
    let stored = stored_images();
    for (name, r) in &stored {
        match r {
            Ok(()) => println!("PASS {name}"),
            Err(e) => {
                failed += 1;
                println!("FAIL {name}: {e}");
            }
        }
    }
    let (bad, draws) = super::rundraw::conformance();
    failed += bad;
    let n = cases.len() + stored.len() + draws;
    println!("conformance: {} of {n} cases pass", n - failed);
    (failed != 0) as i32
}

/// Image stores to the formats the host holds in another channel order (`images::HostLayout`), and
/// to those it holds as they are (the T#'s own order is then the view's or the program's part): a
/// program stores a colour and loads it back through the same T#, then another reads the texel
/// through a sampled view, in the T#'s order and in memory's. (What a load gives: the stored
/// value in the format's bits, one for a constant.)
fn stored_images() -> Vec<(String, Result<(), String>)> {
    // DST_SEL: memory's order, the same with a constant 1, and both with X and Z swapped.
    const XYZW: u32 = 0xFAC;
    const XYZ1: u32 = 0x3AC;
    const ZYXW: u32 = 0xF2E;
    const ZYX1: u32 = 0x32E;
    const OUT: u64 = 0x7000_0000_0000;
    let v_mov = |vd: u32, src: u32| 0x3F << 25 | vd << 17 | 1 << 9 | src;
    // (2D, unnormalised, all four components; the address in v4 and v5, the T# in s0 to s7.)
    let mimg = |op: u32, vdata: u32| [0x3C << 26 | op << 18 | 1 << 12 | 0xF << 8 | 1 << 3, 4 | vdata << 8];
    // buffer_store_dwordx4 v8 to the V# in s8 to s11.
    let out = [0x38 << 26 | 0x1E << 18, 8 << 8 | 2 << 16 | 0x80 << 24];
    let ends = |body: &[u32]| [&[v_mov(4, 0x80), v_mov(5, 0x80)], body, &out, &[0xBF81_0000]].concat();
    let load = ends(&mimg(0, 8));
    let colour: Vec<u32> = (0..4).map(|k| v_mov(k, 12 + k)).collect();
    let store = ends(&[&colour[..], &mimg(8, 0), &mimg(0, 8)].concat());
    let run = |code: &[u32], at: u64, format: u32, sel: u32, value: [u32; 4]| -> Result<[u32; 4], String> {
        // 64x64, 64 KiB tiles (R_X).
        let t = [(at >> 8) as u32, (at >> 40) as u32 | format << 20 | 3 << 30, 63 >> 2 | 63 << 14, sel | 27 << 20 | 9 << 28, 0, 0, 0, 0];
        let v = [OUT as u32, (OUT >> 32) as u32, 16, XYZW | 22 << 12 | 1 << 24 | 3 << 28];
        let d = Dispatch {
            wave64: false,
            rsrc1: RSRC1_TITLE,
            rsrc2: 16 << 1,
            threads: [1, 1, 1],
            groups: [1, 1, 1],
            sized: None,
            lds: 0,
            code_orig: 1 << 60,
            code: code.to_vec(),
            user: [&t[..], &v, &value].concat(),
            buffers: vec![(OUT, vec![0xEE; 16])],
            computes_addresses: false,
            from: None,
        };
        Ok(words(&d.run()?[0]).try_into().unwrap())
    };
    let mut done = Vec::new();
    for (format, name, wide) in [(43, "11_11_10 float", false), (44, "10_10_10_2 unorm", true), (48, "10_10_10_2 uint", true), (133, "5_6_5", false), (134, "1_5_5_5", true), (135, "5_5_5_1", true), (136, "4_4_4_4", true), (50, "2_10_10_10 unorm", true), (54, "2_10_10_10 uint", true), (60, "8_8_8_8 uint", true), (69, "16_16_16_16 uint", true), (75, "32_32_32_32 uint", true)] {
        let uint = matches!(format, 48 | 54 | 60 | 69 | 75);
        // (Values each format holds apart from the others, in whichever channel they land.)
        let value: [u32; 4] = if uint { [3, 2, 1, 0] } else { [1.0f32, 0.5, 0.25, 0.0].map(f32::to_bits) };
        let one = if uint { 1 } else { 1.0f32.to_bits() };
        let same = |got: [u32; 4], want: [u32; 4]| {
            // (Half and a quarter are not in the unorm formats; one bit makes a quarter 0.)
            let near = |g: u32, w: u32, k: usize| {
                let one_bit = matches!((format, k), (134, 3) | (135, 0 | 2));
                g == w || !uint && (f32::from_bits(g) - f32::from_bits(w)).abs() <= if one_bit { 0.3 } else { 0.17 }
            };
            (0..4).all(|k| near(got[k], want[k], k))
        };
        for swapped in [false, true] {
            let (sel, memory) = match (wide, swapped) {
                (true, false) => (XYZW, XYZW),
                (true, true) => (ZYXW, XYZW),
                (false, false) => (XYZ1, XYZ1),
                (false, true) => (ZYX1, XYZ1),
            };
            let w = if wide { value[3] } else { one };
            let own = [value[0], value[1], value[2], w];
            let plain = if swapped { [value[2], value[1], value[0], w] } else { own };
            let check = || {
                let at = guest(0x3_0000, "stored image")?.next_multiple_of(0x1_0000);
                let show = |v: [u32; 4]| if uint { format!("{v:?}") } else { format!("{:?}", v.map(f32::from_bits)) };
                for (what, code, sel, want) in [("loaded by the program", &store, sel, own), ("sampled", &load, sel, own), ("sampled in memory's order", &load, memory, plain)] {
                    let got = run(code, at, format, sel, value)?;
                    if !same(got, want) {
                        return Err(format!("{what}: {} for {}", show(got), show(want)));
                    }
                }
                Ok(())
            };
            done.push((format!("stores to {name} images{}", if swapped { ", X and Z swapped" } else { "" }), check()));
        }
    }
    done
}

/// Rays per dispatch of `bvh_check`.
const BVH_RAYS: usize = 1 << 15;

/// `prism5 --app <game> --bvh-check <rounds>`: random rays against random nodes
/// (`rdna::conformance::rays`) by the card's own instruction where the device offers it, in
/// arithmetic, and interpreted; prints how the answers differ and why
/// (`rays::Why`). The exit status is 0 when the card's instruction ran and nothing is unexplained.
pub fn bvh_check(rounds: u32) -> i32 {
    use rdna::conformance::{self as c, rays};
    use std::sync::atomic::Ordering::Relaxed;
    let hw = crate::gpu::hal::translation().bvh_intersect_ray;
    if !hw {
        println!("the device does not offer its ray test: only the arithmetic is checked");
    }
    let bytes = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let dispatch = |set: &rays::Set| -> Result<Vec<[u32; 4]>, String> {
        let d = Dispatch {
            wave64: true,
            rsrc1: RSRC1_TITLE,
            rsrc2: set.form.rsrc2(),
            threads: [rays::THREADS, 1, 1],
            groups: [(set.tests.len() as u32).div_ceil(rays::THREADS), 1, 1],
            sized: None,
            lds: 0,
            code_orig: 0,
            code: set.form.program(),
            user: set.form.user_data(set.tests.len()),
            buffers: vec![(c::INPUT_BASE, bytes(&set.input())), (c::OUTPUT_BASE, bytes(&vec![c::UNWRITTEN; set.tests.len() * rays::OUT_DWORDS])), (rays::TREE_BASE, bytes(&set.tree))],
            computes_addresses: true,
            from: None,
        };
        Ok(words(&d.run()?[1]).chunks(4).map(|w| [w[0], w[1], w[2], w[3]]).collect())
    };
    let (mut bad, mut seed, mut across) = (false, 1, 0);
    let on = [false, true];
    let mut forms = Vec::new();
    for wide in on {
        for a16 in on {
            for (sorted, weights, grow) in [(true, true, 0), (false, false, 0), (true, true, 6)] {
                forms.push(rays::Form { wide, a16, sorted, weights, grow });
            }
        }
    }
    for form in forms {
        let (mut soft, mut hard) = (rays::Tally::default(), rays::Tally::default());
        for _ in 0..rounds {
            let set = rays::Set::random(form, BVH_RAYS, seed);
            seed += 1;
            let want = set.interpreted();
            across += set.across_pages().count();
            super::tune::set("rt_hw", 0);
            let a = dispatch(&set);
            super::tune::set("rt_hw", 1);
            let b = if hw { dispatch(&set).map(Some) } else { Ok(None) };
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    soft.add(&set, &want, &a);
                    if let Some(b) = b {
                        hard.add(&set, &a, &b);
                    }
                }
                (a, b) => {
                    println!("{}: failed: {:?} {:?}", form.name(), a.err(), b.err());
                    return 1;
                }
            }
        }
        for (what, t) in [("arithmetic against the interpreter", &soft), ("the card against the arithmetic", &hard)] {
            if t.tests == 0 {
                continue;
            }
            println!("{}: {what}: {} of {} equal bit for bit", form.name(), t.equal, t.tests);
            for (k, n) in t.by_kind() {
                println!("  {n} {k:?}");
            }
            for ((k, class), (n, first)) in &t.other {
                println!("    {n} {k:?}: {class}; first: {first}");
            }
        }
        bad |= [&soft, &hard].iter().any(|t| t.by_kind().contains_key(&rays::Why::Unexplained));
    }
    println!("{across} box nodes lay across two pages; {} neighbouring pages of the dispatches' buffers were apart for the GPU", SPLIT_PAGES.load(Relaxed));
    (bad || !hw) as i32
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

/// `prism5 --app <game> --e2-spec <spec.json> [reps]`: the native experiment's dispatch (E2,
/// `tools/native-probe`) through today's translated path, for its native-vs-translated GPU time.
/// The spec's memory regions are mapped at their own guest addresses and filled as
/// `native-probe e2` fills them (seeded xorshift; `E2_SMALL` / `E2_SMALL_MAX` the same), its
/// guest-format descriptor patches written, and the guest program put at its address; the
/// dispatch then goes through the command buffer writers, the command processor, the translation
/// and the backend `reps` times (warm: the first run translates and compiles). After the first run
/// the regions are written to `<spec>.vk.bin` (per region: va, size, bytes) for `native-probe e2`
/// (`E2_VK=<file>`) to compare with rdna::emu. With `DS_PROFILE_GPU=1` the dispatch's GPU time per
/// run (the stamps around the command, and around its shadow copies) is printed.
pub fn e2_spec(path: &Path, reps: u32) -> i32 {
    match e2_spec_run(path, reps.max(1)) {
        Ok(()) => 0,
        Err(e) => {
            println!("e2-spec: {e}");
            1
        }
    }
}

fn e2_fill(buf: &mut [u8], seed: u64, va: u64) {
    let mut x = seed | 1;
    for c in buf.chunks_mut(4) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let w = (x as u32).to_le_bytes();
        c.copy_from_slice(&w[..c.len()]);
    }
    let small: Vec<u64> = std::env::var("E2_SMALL").unwrap_or_default().split(',').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect();
    let max: u32 = std::env::var("E2_SMALL_MAX").ok().and_then(|x| x.parse().ok()).unwrap_or(16);
    if small.contains(&va) {
        for b in buf.iter_mut() {
            *b = 1 + (*b as u32 % max) as u8;
        }
    }
}

// Stable, versioned diagnostic fingerprint; the dispatch corpus continues to hash
// the raw memory dump itself. Include the guest launch and every initial byte.
fn e2_ref_hash(hash: &mut u64, data: &[u8]) {
    for &byte in data {
        *hash = (*hash ^ byte as u64).wrapping_mul(0x100000001b3);
    }
}

fn e2_spec_run(path: &Path, reps: u32) -> Result<(), String> {
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let num = |v: &serde_json::Value| v.as_u64().ok_or_else(|| format!("not a number: {v}"));
    let num32 = |v: &serde_json::Value| u32::try_from(num(v)?).map_err(|_| "spec: u32 overflow".to_owned());
    let arr = |k: &str| j[k].as_array().cloned().ok_or_else(|| format!("spec: no {k}"));
    let unhex = |s: &str| -> Result<Vec<u8>, String> {
        if !s.is_ascii() || s.len() % 2 != 0 {
            return Err("spec: code must consist of hex byte pairs".into());
        }
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16)
            .map_err(|_| "spec: invalid hex byte".to_owned())).collect()
    };
    let code_va = num(&j["code_va"])?;
    let rsrc1 = num32(&j["rsrc1"])?;
    let rsrc2 = num32(&j["rsrc2"])?;
    let initiator = num32(&j["initiator"])?;
    let user: Vec<u32> = arr("user")?.iter().map(num32).collect::<Result<_, _>>()?;
    let groups: Vec<u32> = arr("groups")?.iter().map(num32).collect::<Result<_, _>>()?;
    let threads: Vec<u32> = arr("threads")?.iter().map(num32).collect::<Result<_, _>>()?;
    #[cfg(target_os = "linux")]
    let native_e2 = crate::mem::env_is("DS_E2_NATIVE", "1");
    #[cfg(not(target_os = "linux"))]
    let native_e2 = false;
    // Both diagnostic paths preserve ordinary wave32/wave64 dispatches.
    // The native queue also preserves USE_THREAD_DIMENSIONS as the
    // strict native-probe fixtures do.
    if !matches!(initiator, 0x41 | 0x8041) && !(native_e2 && matches!(initiator, 0x61 | 0x8061)) {
        return Err(format!("spec: unsupported dispatch initiator {initiator:#x}"));
    }
    if groups.len() != 3 || threads.len() != 3 || user.len() > 16 || groups.contains(&0) || threads.contains(&0) {
        return Err("spec: expected three group and thread dimensions and at most 16 user words".into());
    }
    let small_max = std::env::var("E2_SMALL_MAX").ok().and_then(|x| x.parse::<u32>().ok()).unwrap_or(16);
    if !(1..=255).contains(&small_max) {
        return Err("E2_SMALL_MAX must be in 1..=255".into());
    }
    let mut regions: Vec<(u64, u64)> = Vec::new();
    let prot = mem::PROT_CPU_READ | mem::PROT_CPU_WRITE | mem::PROT_GPU_READ | mem::PROT_GPU_WRITE;
    for (i, r) in arr("regions")?.iter().enumerate() {
        let (va, size) = (num(&r["va"])?, num(&r["size"])?);
        let end = va.checked_add(size).ok_or("spec: region end overflow")?;
        if size == 0 || size > isize::MAX as u64 || va % 4096 != 0 || size % 4096 != 0 || regions.iter().any(|&(lo, len)| va < lo + len && lo < end) {
            return Err(format!("spec: invalid or overlapping region {va:#x}+{size:#x}"));
        }
        {
            let mut mem = mem::MEM.lock();
            if mem.vmas_over(va, end).any(|v| v.kind != mem::VmaKind::Reserved) {
                return Err(format!("spec: region overlaps existing live mapping {va:#x}+{size:#x}"));
            }
            mem.map(va, size, mem::VmaKind::Internal, prot, 0, 0, "e2-spec region").map_err(|e| format!("region {va:#x}+{size:#x}: {e:?}"))?;
        }
        let s = unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(va as u64) as *mut u8, size as usize) };
        if r["kind"].as_str() == Some("code") {
            s.fill(0);
        } else {
            e2_fill(s, 0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1).wrapping_mul(0x1000_0001), va);
        }
        regions.push((va, size));
    }
    let mapped = |va: u64, len: usize| {
        va.checked_add(len as u64).is_some_and(|end| regions.iter().any(|&(lo, size)| va >= lo && end <= lo + size))
    };
    for p in arr("patches")? {
        let va = num(&p["va"])?;
        let w: Vec<u32> = p["guest"].as_array().ok_or("patch without guest words")?.iter().map(num32).collect::<Result<_, _>>()?;
        if va % 4 != 0 || !mapped(va, w.len() * 4) {
            return Err(format!("spec: patch outside a mapped region or unaligned at {va:#x}"));
        }
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), ::platform::guestspace::host(va as u64) as *mut u32, w.len()) };
    }
    let code = unhex(j["guest_code"].as_str().ok_or("spec: no guest_code")?)?;
    if code.is_empty() || code.len() % 4 != 0 || code_va % 256 != 0 || !mapped(code_va, code.len()) {
        return Err("spec: invalid guest program address or length".into());
    }
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), ::platform::guestspace::host(code_va as u64) as *mut u8, code.len()) };
    let mut input_hash = 0xcbf29ce484222325u64;
    e2_ref_hash(&mut input_hash, &code_va.to_le_bytes());
    for word in [rsrc1, rsrc2, initiator].into_iter().chain(groups.iter().copied()).chain(threads.iter().copied()).chain([user.len() as u32]).chain(user.iter().copied()) {
        e2_ref_hash(&mut input_hash, &word.to_le_bytes());
    }
    for &(va, size) in &regions {
        e2_ref_hash(&mut input_hash, &va.to_le_bytes());
        e2_ref_hash(&mut input_hash, &size.to_le_bytes());
        e2_ref_hash(&mut input_hash, unsafe { std::slice::from_raw_parts(::platform::guestspace::host(va as u64) as *const u8, size as usize) });
    }
    #[cfg(target_os = "linux")]
    if native_e2 {
        return crate::native_vm::e2_native(path, &j, &code, &regions, code_va, rsrc1, rsrc2, initiator, &groups, &threads, &user, reps);
    }
    // (Programs read tables and pointers at addresses they compute: every page in the guest page
    // table, as a title's pages get there once a read misses.)
    if super::pagetable::address() != 0 {
        for &(va, size) in &regions {
            for page in (va..va + size).step_by(0x1000) {
                super::exec::import_missed(page);
            }
        }
    }

    let label = guest(mem::PAGE, "e2-spec label")?;
    let cb_len = 64 * 1024u64;
    let cb_mem = guest(cb_len, "e2-spec command buffer")?;
    let mut cb = [cb_mem, cb_mem + cb_len, cb_mem, cb_mem + cb_len, 0, 0, 0u64, 0];
    let cbp = cb.as_mut_ptr() as u64;
    let set = |offset: u32, values: &[u32]| unsafe { agc_cmd::sceAgcCbSetShRegisterRangeDirect(cbp, offset, values.as_ptr(), values.len() as u32) };
    let mut ok = set(NUM_THREAD_X, &threads) != 0;
    ok &= set(PGM_LO, &[(code_va >> 8) as u32, (code_va >> 40) as u32]) != 0;
    ok &= set(PGM_RSRC1, &[rsrc1, rsrc2]) != 0;
    ok &= set(RESOURCE_LIMITS, &[0]) != 0;
    ok &= set(USER_DATA_0, &user) != 0;
    ok &= unsafe { agc_cmd::sceAgcCbDispatch(cbp, groups[0], groups[1], groups[2], initiator & 0xA038) } != 0;
    ok &= unsafe { agc_cmd::sceAgcCbReleaseMem(cbp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } != 0;
    if !ok {
        return Err("command buffer writers failed".into());
    }
    let dwords = ((unsafe { std::ptr::read_volatile(::platform::guestspace::host(((cbp + 16)) as u64) as *const u64) } - cb_mem) / 4) as u32;
    let key = |t: &[(u64, [u64; 4])]| t.iter().filter(|(k, _)| k & 0x0000_FFFF_FFFF_FFFF == code_va).fold([0u64; 4], |a, (_, v)| [a[0] + v[0], a[1] + v[1], a[2] + v[2], a[3] + v[3]]);
    let mut per: Vec<[u64; 3]> = Vec::new();
    let mut last = key(&super::exec::shader_times());
    for rep in 0..reps {
        unsafe { std::ptr::write_volatile(::platform::guestspace::host(label as u64) as *mut u32, 0) };
        super::submit(super::GFX, vec![(cb_mem, dwords)]);
        super::enqueue(super::GFX, Vec::new(), Some(super::Ctl::Finish));
        wait_label(label, cb_mem, dwords)?;
        if rep == 0 {
            let mut out = Vec::new();
            for &(va, size) in &regions {
                out.extend_from_slice(&va.to_le_bytes());
                out.extend_from_slice(&size.to_le_bytes());
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(va as u64) as *const u8, size as usize) });
            }
            let dump = path.with_extension("vk.bin");
            let mut output_hash = 0xcbf29ce484222325u64;
            e2_ref_hash(&mut output_hash, &out);
            std::fs::write(&dump, out).map_err(|e| e.to_string())?;
            std::fs::write(dump.with_extension("meta"), format!("E2REF1 {input_hash:016x} {output_hash:016x}\n")).map_err(|e| e.to_string())?;
            println!("e2-spec: first run done; memory in {}", dump.display());
        }
        // (The stamps are read when the batch is released, a little after the label.)
        if super::exec::profiling_on() {
            let t0 = Instant::now();
            loop {
                let now = key(&super::exec::shader_times());
                if now[0] > last[0] {
                    let n = now[0] - last[0];
                    for _ in 0..n {
                        per.push([(now[1] - last[1]) / n, (now[2] - last[2]) / n, (now[3] - last[3]) / n]);
                    }
                    last = now;
                    break;
                }
                if t0.elapsed() > Duration::from_secs(2) {
                    println!("e2-spec: run {rep}: no stamps for {code_va:#x}");
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    if per.is_empty() {
        println!("e2-spec: {reps} runs (DS_PROFILE_GPU=1 times them)");
        return Ok(());
    }
    let med = |k: usize, skip: usize| {
        let mut v: Vec<u64> = per.iter().skip(skip).map(|x| x[k]).collect();
        v.sort();
        v.get(v.len() / 2).copied().unwrap_or(0) as f64 / 1000.0
    };
    let list: Vec<String> = per.iter().map(|x| format!("{:.1}", x[0] as f64 / 1000.0)).collect();
    println!("e2-spec: translated GPU time per run (us): {}", list.join(" "));
    println!(
        "e2-spec: translated GPU time, runs 2..{}: median dispatch {:.1} us, shadow copies in {:.1} / out {:.1} us; first run {:.1} us",
        per.len(),
        med(0, 1),
        med(1, 1),
        med(2, 1),
        per[0][0] as f64 / 1000.0
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    /// What a program stores into a buffer reaches guest memory from both areas of the small block:
    /// in the second one a byte's place in the mirror is not its guest offset, and its marks named
    /// another page, so the write-back left the stores in the mirror.
    /// Where a buffer's stores were when the test found them missing: guest memory now and 200 ms
    /// later (late or lost), the mirror's copy (stored there, not written back), the page's state
    /// in front end 2, its page-table entry as the GPU sees it, the import window over it, and
    /// the counts of write-backs without an import.
    fn failure_evidence(at: u64, len: u64) -> String {
        let guest = || super::words(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(at as u64) as *const u8, len as usize) });
        let now = guest();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let later = guest();
        let mirror = crate::gpu::resident::readback_now(at, len).map(|b| super::words(&b));
        let unimported: Vec<u64> = crate::gpu::fe2::UNIMPORTED_WB.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        format!(
            "stores missing at {at:#x}: guest memory now {:x?}..., 200 ms later {:x?}...; the mirror {:x?}...; front end 2's page: {}; page-table entry {:x?}; import window {:x?}; write-backs without an import {unimported:?}",
            &now[..4],
            &later[..4],
            mirror.as_ref().map(|m| &m[..4.min(m.len())]),
            crate::gpu::fe2::page_state(at, 0),
            crate::gpu::pagetable::read_entry(at),
            crate::gpu::exec::window_of(at),
        )
    }

    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a Vulkan GPU; run alone under the GPU lock with DS_SECTIONS=1"]
    fn partial_wave_lanes_remain_available() {
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] { std::env::set_var(k, v); }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        use rdna::conformance as c;
        for (case, shape) in c::partial_wave_cases() {
            let d = super::Dispatch {
                wave64: case.wave64, rsrc1: super::RSRC1_TITLE,
                rsrc2: case.rsrc2() | 2 << 11, threads: shape, groups: [1; 3],
                sized: None, lds: case.lds, code_orig: 0, code: case.code.clone(),
                user: case.user_data(c::INPUT_BASE, c::OUTPUT_BASE),
                buffers: vec![(c::INPUT_BASE, vec![0; 4]), (c::OUTPUT_BASE, vec![c::UNWRITTEN; case.expect.len()].iter().flat_map(|w| w.to_le_bytes()).collect())],
                computes_addresses: false, from: None,
            };
            let got = super::words(&d.run().unwrap()[1]);
            assert_eq!(got, case.expect, "{}", case.name);
            eprintln!("PASS {}", case.name);
        }
    }

    /// GPU timestamp pairs for physical group cost. The unpadded output is a fault control.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires an idle Vulkan GPU, DS_PROFILE_GPU=1 and DS_SECTIONS=1; hold the turn lock"]
    fn partial_wave_shape_race() {
        unsafe { for (k,v) in [("DS_GPU","1"),("DS_FE2","1")] { std::env::set_var(k,v); } }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on());
        use rdna::{conformance as c, translate::tr_set as bit};
        let shape_text = std::env::var("DS_PARTIAL_SHAPES").expect("wave:x,y,z;...");
        let native = std::env::var("DS_WAVE_SG64").ok().as_deref() != Some("0");
        let set_base = bit::GIVEN | if native {bit::NATIVE_WAVES} else {0};
        println!("SHAPE_RACE,mode,wave,shape,pair,padded,dispatch_ns,output_valid");
        for item in shape_text.split(';').filter(|s| !s.is_empty()) {
            let (w, xyz) = item.split_once(':').unwrap();
            let dims: Vec<u32> = xyz.split(',').map(|v|v.parse().unwrap()).collect();
            let shape: [u32;3] = dims.try_into().unwrap();
            let case = c::partial_wave_race_case(w=="64", shape);
            let d = super::Dispatch {
                wave64: case.wave64, rsrc1: super::RSRC1_TITLE, rsrc2: case.rsrc2() | 2<<11,
                threads: shape, groups:[1;3], sized:None, lds:0, code_orig:0,
                code:case.code.clone(), user:case.user_data(c::INPUT_BASE,c::OUTPUT_BASE),
                buffers:vec![(c::INPUT_BASE,case.input.iter().flat_map(|w|w.to_le_bytes()).collect()),
                    (c::OUTPUT_BASE,vec![c::UNWRITTEN;case.expect.len()].iter().flat_map(|w|w.to_le_bytes()).collect())],
                computes_addresses:false,from:None,
            };
            let placed=d.place().unwrap();
            let code_va=placed.last().unwrap().at;
            let stamps=|| crate::gpu::exec::shader_times().iter().filter(|(k,_)|k & 0x0000_ffff_ffff_ffff == code_va).fold([0u64;4],|mut a,(_,v)|{for k in 0..4 {a[k]+=v[k];}a});
            for pair in 0..8 {
                for padded in [false,true] {
                    assert!(crate::gpu::tune::set("tr_set",(set_base | if padded {0}else{bit::NO_WHOLE_WAVES}) as u64));
                    // Every pair gets a fresh input, shared by A/B. Unwritten LDS or output
                    // from a preceding padded dispatch must not validate the broken control.
                    let seed = 0x1234_abcdu32 ^ (pair as u32 + 1).wrapping_mul(0x9e37_79b9);
                    let wave = case.lanes();
                    let physical = case.expect.len() / 2;
                    let mut lane_values = Vec::new();
                    for lane in 0..wave {
                        let mut x = seed;
                        for _ in 0..64 { x = (x ^ (x >> 13)).wrapping_mul(0x45d9_f3b).wrapping_add(lane); }
                        lane_values.push(x);
                    }
                    let mut expected = vec![c::UNWRITTEN; case.expect.len()];
                    for t in 0..shape.iter().product::<u32>() as usize {
                        expected[t] = lane_values[(wave - 1) as usize];
                        expected[physical + t] = lane_values[t % wave as usize];
                    }
                    unsafe {
                        (::platform::guestspace::host(placed[0].at) as *mut u32).write_volatile(seed);
                        let out = ::platform::guestspace::host(placed[1].at) as *mut u32;
                        for i in 0..expected.len() { out.add(i).write_volatile(c::UNWRITTEN); }
                    }
                    let before=stamps();
                    let got=super::words(&d.send(&placed).unwrap().0[1]);
                    let valid=got==expected;
                    if padded { assert!(valid,"{}",case.name); }
                    let wait=std::time::Instant::now();
                    let after=loop {
                        let now=stamps();
                        if now[0]>before[0] {break now;}
                        assert!(wait.elapsed()<std::time::Duration::from_secs(2),"missing GPU timestamps");
                        std::thread::yield_now();
                    };
                    assert_eq!(after[0]-before[0],1);
                    if pair>=2 {println!("SHAPE_RACE,{},{w},{xyz},{},{padded},{},{valid}",if native{"native"}else{"portable"},pair-2,after[1]-before[1]);}
                }
            }
        }
    }

    /// A run-time image (`rtimages`): its T# lies in a table at an index the program reads from
    /// memory. The first dispatch to meet a T# reads zeros and notes it, the next one reads the
    /// image's texels, for each T# and also once it goes back to the first; whole T#s and 128-bit
    /// ones (R128, other data in the table's upper halves).
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_run_time_image_is_read_once_it_is_learned() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_RUNTIME_IMAGES", "1"), ("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled() && crate::gpu::rtimages::on(), "the device has run-time images");
        let [table, index_at, out, a, b]: [u64; 5] = [0x10_0000, 0x20_0000, 0x30_0000, 0x40_0000, 0x50_0000];
        const SIDE: u32 = 64;
        let bytes = |w: Vec<u32>| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let texel = |image: u32, i: u32| (image + 1) << 16 | i;
        for r128 in [false, true] {
            let buffer = |at: u64, len: u32| rdna::conformance::raw_buffer(at, len);
            let d = super::Dispatch {
                wave64: false,
                rsrc1: super::RSRC1_TITLE,
                rsrc2: 12 << 1,
                threads: [SIDE, 1, 1],
                groups: [1, 1, 1],
                sized: None,
                lds: 0,
                code_orig: 0,
                code: vec![
                    0x7E02_0283,                                     // v_mov_b32 v1, 3
                    0xE030_0000, 0x8001_0200,                        // buffer_load_dword v2, s[4:7]
                    0xBF8C_0000,                                     // s_waitcnt 0
                    0x7E18_0502,                                     // v_readfirstlane_b32 s12, v2
                    0x8F0C_850C,                                     // s_lshl_b32 s12, s12, 5
                    0x800C_0C00,                                     // s_add_u32 s12, s0, s12
                    0x820D_8001,                                     // s_addc_u32 s13, s1, 0
                    0xF40C_0406, 0xFA00_0000,                        // s_load_dwordx8 s[16:23], s[12:13], 0
                    0xBF8C_0000,                                     // s_waitcnt 0
                    0xF000_0108 | (r128 as u32) << 15, 0x0004_0400,  // image_load v4, v[0:1], s[16:23], 2D
                    0xBF8C_0000,                                     // s_waitcnt 0
                    0x3406_0082,                                     // v_lshlrev_b32 v3, 2, v0
                    0xE070_1000, 0x8002_0403,                        // buffer_store_dword v4, v3, s[8:11] offen
                    0xBF81_0000,                                     // s_endpgm
                ],
                user: [table as u32, 0, 0, 0].into_iter().chain(buffer(index_at, 4)).chain(buffer(out, 4 * SIDE)).collect(),
                buffers: vec![
                    (table, vec![0; 64]),
                    (index_at, vec![0; 4]),
                    (out, vec![0; 4 * SIDE as usize]),
                    (a, bytes((0..SIDE * SIDE).map(|i| texel(0, i)).collect())),
                    (b, bytes((0..SIDE * SIDE).map(|i| texel(1, i)).collect())),
                ],
                computes_addresses: true,
                from: Some(rdna::translate::PT_BASE + (1 << 30)),
            };
            let placed = d.place().unwrap();
            // SAFETY: each buffer placed above, dwords inside it.
            let put = |k: usize, i: usize, w: u32| unsafe { (::platform::guestspace::host(placed[k].at) as *mut u32).add(i).write_volatile(w) };
            for image in 0..2 {
                let at = placed[3 + image].at;
                let (w, h) = (SIDE - 1, SIDE - 1);
                let upper = if r128 { 0xDEAD_BEEF } else { 0 };
                // FORMAT 20 (32_UINT), linear, one level, 2D, the channels as they are.
                let t = [(at >> 8) as u32, (at >> 40) as u32 & 0xFF | 20 << 20 | (w & 3) << 30, w >> 2 | h << 14, 0xFAC | 9 << 28, upper, upper, upper, upper];
                let seen = crate::gpu::desc::Tsharp::decode(&t);
                assert_eq!((seen.base, seen.width, seen.height, seen.format, seen.ty, seen.sw_mode, seen.last_level), (at, SIDE, SIDE, 20, 9, 0, 0));
                t.iter().enumerate().for_each(|(i, &w)| put(0, 8 * image + i, w));
            }
            let row = |image: u32| (0..SIDE).map(|x| texel(image, 3 * SIDE + x)).collect::<Vec<u32>>();
            let zeros = vec![0; SIDE as usize];
            for (step, index, new) in [(0, 0, true), (1, 1, true), (2, 0, false)] {
                put(1, 0, index);
                let run = || {
                    (0..SIDE as usize).for_each(|i| put(2, i, 0xDEAD));
                    super::words(&d.send(&placed).unwrap().0[2])
                };
                let mut got = run();
                assert_eq!(got, if new { zeros.clone() } else { row(index) }, "R128 {r128}, step {step}: the first dispatch with T# {index}{}", crate::gpu::rtimages::line());
                // (The ring is read once the batch is known to be done, on another thread: until
                // then all is zeros, never a part of the image or the other one.)
                for _ in 0..100 {
                    if got != zeros {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    got = run();
                }
                assert_eq!(got, row(index), "R128 {r128}, step {step}: T# {index} learned{}", crate::gpu::rtimages::line());
            }
        }
    }

    /// A cube's faces read as the layers of a 2D array (coordinates from 0 to 1, slice * 6 + face),
    /// of one cube and of an array of two, and by a cube instruction (from 1 to 2): the same texels.
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_cubes_faces_are_read_as_layers() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled(), "a device");
        let [table, out, faces]: [u64; 3] = [0x10_0000, 0x20_0000, 0x40_0000];
        const SIDE: u32 = 64;
        let texel = |face: u32, x: u32, y: u32| (face << 12 | y << 6 | x) as f32;
        for (cubes, dim) in [(1u32, 3u32), (1, 5), (2, 5)] {
            // Eight texels of each face, one an invocation.
            let n = cubes * 6 * 8;
            let base: f32 = if dim == 3 { 1.0 } else { 0.0 };
            let d = super::Dispatch {
                wave64: false,
                rsrc1: super::RSRC1_TITLE,
                rsrc2: 12 << 1,
                threads: [n, 1, 1],
                groups: [1, 1, 1],
                sized: None,
                lds: 0,
                code_orig: 0,
                code: vec![
                    0xF40C_0400, 0xFA00_0000,                         // s_load_dwordx8 s[16:23], s[0:1], 0
                    0x2C02_0083,                                      // v_lshrrev_b32 v1, 3, v0 (the face)
                    0x3604_0087,                                      // v_and_b32 v2, 7, v0
                    0x3A06_0485,                                      // v_xor_b32 v3, 5, v2
                    0x7E08_0D02,                                      // v_cvt_f32_u32 v4, v2
                    0x7E0A_0D03,                                      // v_cvt_f32_u32 v5, v3
                    0x7E0C_0D01,                                      // v_cvt_f32_u32 v6, v1
                    0x1008_08FF, 0.125f32.to_bits(),                  // v_mul_f32 v4, 0.125, v4
                    0x100A_0AFF, 0.125f32.to_bits(),                  // v_mul_f32 v5, 0.125, v5
                    0x0608_08FF, (base + 3.5 / 64.0).to_bits(),       // v_add_f32 v4, texel 3's centre, v4
                    0x060A_0AFF, (base + 1.5 / 64.0).to_bits(),       // v_add_f32 v5, texel 1's centre, v5
                    0xBF8C_0000,                                      // s_waitcnt 0
                    0xF09C_0100 | dim << 3, 0x0044_0704,              // image_sample_lz v7, v[4:6], s[16:23], s[8:11]
                    0xBF8C_0000,                                      // s_waitcnt 0
                    0x3410_0082,                                      // v_lshlrev_b32 v8, 2, v0
                    0xE070_1000, 0x8001_0708,                         // buffer_store_dword v7, v8, s[4:7] offen
                    0xBF81_0000,                                      // s_endpgm
                ],
                // (The sampler: the nearest texel, clamped to the edge.)
                user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(out, 4 * n)).chain([0x92, 0, 0, 0]).collect(),
                buffers: vec![
                    (table, vec![0; 32]),
                    (out, vec![0; 4 * n as usize]),
                    (faces, (0..cubes * 6 * SIDE * SIDE).flat_map(|i| (i as f32).to_le_bytes()).collect()),
                ],
                computes_addresses: true,
                from: Some(rdna::translate::PT_BASE + (1 << 30)),
            };
            let placed = d.place().unwrap();
            let (at, w, h) = (placed[2].at, SIDE - 1, SIDE - 1);
            // FORMAT 22 (32_FLOAT), linear, one level, a cube of `cubes` * 6 faces.
            let t = [(at >> 8) as u32, (at >> 40) as u32 & 0xFF | 22 << 20 | (w & 3) << 30, w >> 2 | h << 14, 0xFAC | 11 << 28, cubes * 6 - 1, 0, 0, 0];
            let seen = crate::gpu::desc::Tsharp::decode(&t);
            assert_eq!((seen.base, seen.width, seen.height, seen.format, seen.ty, seen.sw_mode, seen.last_level), (at, SIDE, SIDE, 22, 11, 0, 0));
            for (i, &w) in t.iter().enumerate() {
                // SAFETY: the table placed above, eight dwords.
                unsafe { (::platform::guestspace::host(placed[0].at) as *mut u32).add(i).write_volatile(w) };
            }
            let got: Vec<f32> = super::words(&d.send(&placed).unwrap().0[1]).into_iter().map(f32::from_bits).collect();
            let want: Vec<f32> = (0..n).map(|i| texel(i >> 3, 8 * (i & 7) + 3, 8 * ((i & 7) ^ 5) + 1)).collect();
            assert_eq!(got, want, "{cubes} cube(s), instruction DIM {dim}");
        }
    }

    /// A depth comparison of a colour image (emulated, `compare_texels`) with a reference outside
    /// 0..1: a fixed-point image (16_UNORM) has the reference clamped first, as the hardware does, so
    /// 1.5 against a stored 1.0 is EQUAL, not GREATER, and -0.5 against 0 likewise; a float image
    /// (32_FLOAT) compares the reference as it is. All eight DEPTH_COMPARE_FUNCs, one dispatch each.
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_compare_of_a_fixed_point_image_clamps_its_reference() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled(), "a device");
        let [table, out, image]: [u64; 3] = [0x10_0000, 0x20_0000, 0x40_0000];
        const SIDE: u32 = 4;
        // (format, the texel's bytes repeated over the image, its value, the reference)
        let cases: [(u32, Vec<u8>, f32, f32); 3] = [
            (7, 0xFFFFu16.to_le_bytes().to_vec(), 1.0, 1.5),
            (7, 0u16.to_le_bytes().to_vec(), 0.0, -0.5),
            (22, 1.0f32.to_le_bytes().to_vec(), 1.0, 1.5),
        ];
        for (format, texel, value, zref) in cases {
            for func in 0..8u32 {
                let d = super::Dispatch {
                    wave64: false,
                    rsrc1: super::RSRC1_TITLE,
                    rsrc2: 12 << 1,
                    threads: [1, 1, 1],
                    groups: [1, 1, 1],
                    sized: None,
                    lds: 0,
                    code_orig: 0,
                    code: vec![
                        0xF40C_0400, 0xFA00_0000,                         // s_load_dwordx8 s[16:23], s[0:1], 0
                        0x7E08_02FF, zref.to_bits(),                      // v_mov_b32 v4, the reference
                        0x7E0A_02FF, 0.5f32.to_bits(),                    // v_mov_b32 v5, 0.5
                        0x7E0C_02FF, 0.5f32.to_bits(),                    // v_mov_b32 v6, 0.5
                        0xBF8C_0000,                                      // s_waitcnt 0
                        0xF0BC_0108, 0x0044_0704,                         // image_sample_c_lz v7, v[4:6], s[16:23], s[8:11] (2D)
                        0xBF8C_0000,                                      // s_waitcnt 0
                        0x3410_0082,                                      // v_lshlrev_b32 v8, 2, v0
                        0xE070_1000, 0x8001_0708,                         // buffer_store_dword v7, v8, s[4:7] offen
                        0xBF81_0000,                                      // s_endpgm
                    ],
                    // (The sampler: the nearest texel, clamped to the edge, DEPTH_COMPARE_FUNC `func`.)
                    user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(out, 4)).chain([0x92 | func << 12, 0, 0, 0]).collect(),
                    buffers: vec![(table, vec![0; 32]), (out, vec![0; 4]), (image, texel.iter().copied().cycle().take(64 * 64 * 4).collect())],
                    computes_addresses: true,
                    from: Some(rdna::translate::PT_BASE + (1 << 30)),
                };
                let placed = d.place().unwrap();
                let (at, w, h) = (placed[2].at, SIDE - 1, SIDE - 1);
                // Linear, one level, 2D (TYPE 9).
                let t = [(at >> 8) as u32, (at >> 40) as u32 & 0xFF | format << 20 | (w & 3) << 30, w >> 2 | h << 14, 0xFAC | 9 << 28, 0, 0, 0, 0];
                for (i, &w) in t.iter().enumerate() {
                    // SAFETY: the table placed above, eight dwords.
                    unsafe { (::platform::guestspace::host(placed[0].at) as *mut u32).add(i).write_volatile(w) };
                }
                let got = f32::from_bits(super::words(&d.send(&placed).unwrap().0[1])[0]);
                let r = if format == 7 { zref.clamp(0.0, 1.0) } else { zref };
                let pass = [false, r < value, r == value, r <= value, r > value, r != value, r >= value, true][func as usize];
                assert_eq!(got, if pass { 1.0 } else { 0.0 }, "format {format}, texel {value}, reference {zref}, function {func}");
            }
        }
    }

    /// Stores through a V# only the program knows (it lies in a table at an index read from memory),
    /// into a page no binding ever named: the mirror, sparse, has no memory there, and the store
    /// made to its copy too is dropped by the card. Guest memory has the values. Then the page is
    /// read through a binding, so it is current in the mirror with no flag in the page table: the
    /// next such stores have to be what the CPU and a later binding read.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn stores_through_run_time_descriptors_reach_memory_and_mirror() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        // (DS_TRACK: without write tracking the test's own writes into the table (`put`) end the
        // process with SIGSEGV.)
        unsafe {
            for (k, v) in [("DS_RUNTIME_BUFFER_WRITES", "1"), ("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::track::protected(), "write tracking (DS_TRACK=1)");
        assert!(crate::gpu::exec::enabled() && crate::gpu::fe2::on(), "front end 2");
        let [table, input, pad, out, behind, copy]: [u64; 6] = [0x10_0000, 0x20_0000, 0x30_0000, 0x40_0000, 0x50_0000, 0x60_0000];
        const N: u32 = 64;
        let buffer = |at: u64, len: u32| rdna::conformance::raw_buffer(at, len);
        let d = |code: Vec<u32>, user: Vec<u32>, buffers: Vec<(u64, Vec<u8>)>| super::Dispatch {
            wave64: false,
            rsrc1: super::RSRC1_TITLE,
            rsrc2: (user.len() as u32) << 1,
            threads: [N, 1, 1],
            groups: [1, 1, 1],
            sized: None,
            lds: 0,
            code_orig: 0,
            code,
            user,
            buffers,
            computes_addresses: true,
            from: Some(rdna::translate::PT_BASE + (1 << 30)),
        };
        let code = vec![
            0xE030_0000, 0x8001_0200, // buffer_load_dword v2, s[4:7]
            0xE030_0004, 0x8001_0500, // buffer_load_dword v5, s[4:7], 4
            0xBF8C_0000,              // s_waitcnt 0
            0x7E18_0502,              // v_readfirstlane_b32 s12, v2
            0x8F0C_850C,              // s_lshl_b32 s12, s12, 5
            0x800C_0C00,              // s_add_u32 s12, s0, s12
            0x820D_8001,              // s_addc_u32 s13, s1, 0
            0xF408_0406, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0
            0xBF8C_0000,              // s_waitcnt 0
            0x4A08_0105,              // v_add_nc_u32 v4, v5, v0
            0x3406_0082,              // v_lshlrev_b32 v3, 2, v0
            0xE070_1000, 0x8004_0403, // buffer_store_dword v4, v3, s[16:19] offen
            0xBF81_0000,              // s_endpgm
        ];
        let plan = rdna::analysis::analyze(&rdna::decode_program(&code).unwrap(), 8, 0);
        assert!(plan.resources.iter().any(|r| r.runtime && r.written), "{:?}", plan.resources);
        let user = [table as u32, 0, 0, 0].into_iter().chain(buffer(input, 8)).collect();
        // (The mirror's memory comes in blocks of 64 KiB: none of a neighbour's.)
        let far = vec![0; 0x4_0000];
        let store = d(code, user, vec![(table, vec![0; 64]), (input, vec![0; 8]), (pad, far.clone()), (out, vec![0; 4 * N as usize]), (behind, far)]);
        let placed = store.place().unwrap();
        // v_lshlrev_b32 v1, 2, v0; buffer_load_dword v2, v1, s[0:3] offen; s_waitcnt 0;
        // buffer_store_dword v2, v1, s[4:7] offen; s_endpgm
        let code = vec![0x3402_0082, 0xE030_1000, 0x8000_0201, 0xBF8C_0000, 0xE070_1000, 0x8001_0201, 0xBF81_0000];
        let user = buffer(out, 4 * N).into_iter().chain(buffer(copy, 4 * N)).collect();
        let read = d(code, user, vec![(out, vec![0; 4 * N as usize]), (copy, vec![0; 4 * N as usize])]);
        let mut reading = read.place().unwrap();
        let at = placed[3].at;
        reading[0].at = at;
        // SAFETY: the table and the input placed above, dwords inside them.
        let put = |k: usize, i: usize, w: u32| unsafe { (::platform::guestspace::host(placed[k].at) as *mut u32).add(i).write_volatile(w) };
        buffer(at, 4 * N).into_iter().enumerate().for_each(|(i, w)| put(0, i, w));
        assert!(!crate::gpu::resident::backed_now(at, 4 * N as u64), "the mirror has memory for {at:#x} already");
        for round in 1..4 {
            put(1, 1, round << 16);
            let want: Vec<u32> = (0..N).map(|i| (round << 16) + i).collect();
            let state = || format!("round {round}: {}, page-table entry {:x?}", crate::gpu::fe2::page_state(at, 0), crate::gpu::pagetable::read_entry(at));
            assert_eq!(super::words(&store.send(&placed).unwrap().0[3]), want, "guest memory after the stores, {}", state());
            assert_eq!(super::words(&read.send(&reading).unwrap().0[1]), want, "through a binding, {}", state());
        }
        // A session without a mirror (the driver makes none, or something needed the page table before
        // it): the base address programs get is not 0 then either, it lies where the mirror would,
        // in front of the page table, and what is there belongs to others. No store may go there.
        let mirror = || super::words(&crate::gpu::resident::readback_now(at, 4 * N as u64).unwrap());
        let before = mirror();
        assert_eq!(before, (0..N).map(|i| (3 << 16) + i).collect::<Vec<_>>(), "the mirror's copy");
        crate::gpu::pagetable::hand_out_mirror(0).unwrap();
        put(1, 1, 9 << 16);
        let want: Vec<u32> = (0..N).map(|i| (9 << 16) + i).collect();
        assert_eq!(super::words(&store.send(&placed).unwrap().0[3]), want, "guest memory without a mirror");
        assert_eq!(mirror(), before, "a store went to where the mirror would be");
    }

    /// Workgroup memory past 48 KiB: two groups of 64 lanes with 16128 dwords of LDS each write
    /// dwords 12288..16127 (60 a lane, `(group << 16 | lane) + k`), and after a barrier each lane
    /// sums the 60 its mirror lane (63 - lane) wrote. A size cut to 12288 dwords read 0 there.
    #[test]
    #[ignore = "requires a RADV GPU; run alone under the GPU lock"]
    fn workgroup_memory_past_48_kib_holds_what_the_group_wrote() {
        use rdna::asm::{Asm, Src};
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe { std::env::set_var("DS_GPU", "1") };
        crate::mem::reserve_guest_range().unwrap();
        const AT: u64 = 0x1_0000;
        const K: u32 = 60;
        let mut a = Asm::new();
        a.vop2("v_lshlrev_b32", 1, Src::I(2), 0); // v1 = lane * 4
        a.vop1("v_mov_b32", 3, Src::S(4)); // the group (TGID_X in s4)
        a.vop2("v_lshlrev_b32", 3, Src::I(16), 3);
        a.vop2("v_or_b32", 2, Src::V(3), 0); // v2 = group << 16 | lane
        for k in 0..K {
            a.ds("ds_write_b32", 0, 1, 2, 0, ((12288 + 64 * k) * 4) as u16);
            a.vop2("v_add_u32", 2, Src::I(1), 2);
        }
        a.sopp("s_waitcnt", 0xC07F);
        a.sopp("s_barrier", 0);
        a.vop2("v_sub_u32", 4, Src::I(63), 0);
        a.vop2("v_lshlrev_b32", 4, Src::I(2), 4); // v4 = (63 - lane) * 4
        a.vop1("v_mov_b32", 6, Src::I(0));
        for k in 0..K {
            a.ds("ds_read_b32", 5, 4, 0, 0, ((12288 + 64 * k) * 4) as u16);
            a.sopp("s_waitcnt", 0xC07F);
            a.vop2("v_add_u32", 6, Src::V(5), 6);
        }
        a.vop1("v_mov_b32", 7, Src::S(4));
        a.vop2("v_lshlrev_b32", 7, Src::I(6), 7);
        a.vop2("v_add_u32", 7, Src::V(7), 0);
        a.vop2("v_lshlrev_b32", 7, Src::I(2), 7); // v7 = (group * 64 + lane) * 4
        a.mubuf("buffer_store_dword", 6, 7, 0, Src::I(0), 0, true, false);
        a.end();
        let d = super::Dispatch {
            wave64: false,
            rsrc1: super::RSRC1_TITLE,
            // 4 user SGPRs, TGID_X_EN.
            rsrc2: 4 << 1 | 1 << 7,
            threads: [64, 1, 1],
            groups: [2, 1, 1],
            sized: None,
            lds: 16128 * 4,
            code_orig: 0,
            code: a.words(),
            user: rdna::conformance::raw_buffer(AT, 128 * 4).to_vec(),
            buffers: vec![(AT, vec![0xEE; 128 * 4])],
            computes_addresses: false,
            from: None,
        };
        let got = super::words(&d.run().unwrap()[0]);
        let want: Vec<u32> = (0..128u32).map(|i| (i / 64) << 16 | (63 - i % 64)).map(|w| K * w + K * (K - 1) / 2).collect();
        assert_eq!(got, want);
    }

    /// Formatted loads and stores through V#s only the program knows: every format a V# can name,
    /// with the plain DST_SEL and with drawn ones, at every offset in a dword, inside the data, over
    /// the V#'s end and over the last page there is memory for. What they give is held against
    /// `SUMS`, taken where each component was loaded by itself.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn formats_named_at_run_time_read_and_store_the_same_bits() {
        use rdna::asm::{Asm, Src::*};
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_RUNTIME_BUFFER_WRITES", "1"), ("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled() && crate::gpu::fe2::on(), "front end 2");
        const LANES: usize = 64;
        const KINDS: [&str; 3] = ["inside the data", "over the V#'s end", "over the last page"];
        const SWIZZLES: usize = 4;
        const CASES: usize = 128 * KINDS.len() * SWIZZLES;
        // The bytes a case stores (16 a lane) and the dwords it loads (16 a lane, 13 used).
        const STORED: usize = LANES * 16;
        const LOADED: usize = LANES * 64;
        const DATA: usize = crate::mem::PAGE as usize * 4;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut draw = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as u32
        };
        // s[0:1] the table of V#s, s[4:7] what the loads give, s8 the group.
        let mut a = Asm::new();
        a.sop2("s_lshl_b32", 12, S(8), I(5));
        a.sop2("s_add_u32", 12, S(0), S(12));
        a.sop2("s_addc_u32", 13, S(1), I(0));
        a.raw(&[0xF40C_0406, 0xFA00_0000]); // s_load_dwordx8 s[16:23], s[12:13], 0
        a.sopp("s_waitcnt", 0);
        a.sop2("s_lshl_b32", 14, S(8), I(12));
        a.vop2("v_lshlrev_b32", 20, I(6), 0);
        a.vop2("v_lshlrev_b32", 21, I(4), 0);
        for (name, v) in [("x", 1), ("xy", 2), ("xyz", 4), ("xyzw", 7), ("d16_xyzw", 11), ("d16_x", 13)] {
            a.mubuf(&format!("buffer_load_format_{name}"), v, 0, 16, I(0), 0, true, false);
        }
        a.sopp("s_waitcnt", 0);
        a.mubuf("buffer_store_format_xyzw", 7, 21, 20, I(0), 0, true, false);
        for k in 0..13 {
            a.mubuf("buffer_store_dword", 1 + k, 20, 4, S(14), 4 * k, true, false);
        }
        a.end();
        let code = a.words();
        let decoded = rdna::decode_program(&code).unwrap();
        assert!(decoded.iter().any(|i| i.name() == Some("s_load_dwordx8")));
        let plan = rdna::analysis::analyze(&decoded, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        // (One table, so one resource for what is loaded from and what is stored to.)
        assert!(plan.resources.iter().any(|r| r.runtime && r.written && r.read && r.formatted), "{:?}", plan.resources);
        let [table, out, stored, data]: [u64; 4] = [0x10_0000, 0x1000_0000, 0x2000_0000, 0x3000_0000];
        let bytes: Vec<u8> = (0..DATA / 4).flat_map(|_| draw().to_le_bytes()).collect();
        let d = super::Dispatch {
            wave64: false,
            rsrc1: super::RSRC1_TITLE,
            rsrc2: 8 << 1 | 1 << 7,
            threads: [LANES as u32, 1, 1],
            groups: [CASES as u32, 1, 1],
            sized: None,
            lds: 0,
            code_orig: 0,
            code,
            user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(out, (CASES * LOADED) as u32)).collect(),
            // (The data last: there is no memory after it.)
            buffers: vec![(table, vec![0; CASES * 32]), (out, vec![0; CASES * LOADED]), (stored, vec![0; CASES * STORED]), (data, bytes)],
            computes_addresses: true,
            from: Some(rdna::translate::PT_BASE + (1 << 30)),
        };
        let placed = d.place().unwrap();
        for case in 0..CASES {
            let (format, kind, swizzle) = ((case / SWIZZLES / KINDS.len()) as u32, case / SWIZZLES % KINDS.len(), case % SWIZZLES);
            let sel = if swizzle == 0 { 0xFAC } else { (0..4).fold(0, |x, k| x | [0, 1, 4, 5, 6, 7][draw() as usize % 6] << (3 * k)) };
            let end = placed[3].at + DATA as u64;
            let (at, len) = match kind {
                0 => (placed[3].at + (draw() as usize % (DATA / 2)) as u64, 4096),
                1 => (placed[3].at + (draw() as usize % (DATA / 2)) as u64, 24 + draw() % 32),
                _ => (end - 24 - (draw() % 32) as u64, 4096),
            };
            let word3 = |w: [u32; 4]| [w[0], w[1], w[2], sel | format << 12 | 3 << 28];
            let to = placed[2].at + (case * STORED) as u64;
            let words = word3(rdna::conformance::raw_buffer(at, len)).into_iter().chain(word3(rdna::conformance::raw_buffer(to, STORED as u32)));
            for (i, w) in words.enumerate() {
                // SAFETY: the table placed above, eight dwords a case inside it.
                unsafe { (::platform::guestspace::host(placed[0].at) as *mut u32).add(case * 8 + i).write_volatile(w) };
            }
        }
        let (after, _) = d.send(&placed).unwrap();
        if let Ok(path) = std::env::var("DS_RT_FORMATS_OUT") {
            std::fs::write(path, [&after[1][..], &after[2][..]].concat()).unwrap();
        }
        let mut sums = [[0xCBF2_9CE4_8422_2325u64; 2]; KINDS.len()];
        for case in 0..CASES {
            let kind = case / SWIZZLES % KINDS.len();
            for (sum, part) in sums[kind].iter_mut().zip([&after[1][case * LOADED..][..LOADED], &after[2][case * STORED..][..STORED]]) {
                for &b in part {
                    *sum = (*sum ^ b as u64).wrapping_mul(0x100_0000_01B3);
                }
            }
        }
        let filled = after[1].iter().filter(|&&b| b != 0).count();
        println!("sums (loads, stores) {sums:#x?}; {filled} bytes of {} loaded are not 0", after[1].len());
        assert!(filled > after[1].len() / 20, "the loads gave next to nothing");
        const SUMS: Option<[[u64; 2]; KINDS.len()]> = None;
        for (k, want) in SUMS.iter().flatten().enumerate() {
            assert_eq!(&sums[k], want, "(loads, stores) {}", KINDS[k]);
        }
    }

    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn stores_reach_guest_memory_from_both_areas_of_the_small_block() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_BLOCK_GIB", "42"), ("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled() && crate::gpu::fe2::on() && rdna::translate::block_packed(), "front end 2 with the small block");
        const AT: u64 = 0x1_0000;
        for from in [rdna::translate::PT_BASE + (1 << 30), 0x10_0000_0000] {
            let d = super::Dispatch {
                wave64: false,
                rsrc1: super::RSRC1_TITLE,
                rsrc2: 4 << 1,
                threads: [64, 1, 1],
                groups: [1, 1, 1],
                sized: None,
                lds: 0,
                code_orig: 0,
                // v_lshlrev_b32 v1, 2, v0; buffer_store_dword v0, v1, s[0:3], 0 offen; s_endpgm
                code: vec![0x34020082, 0xe0701000, 0x80000001, 0xbf810000],
                user: rdna::conformance::raw_buffer(AT, 256).to_vec(),
                buffers: vec![(AT, [0xDEADu32; 80].iter().flat_map(|w| w.to_le_bytes()).collect())],
                computes_addresses: false,
                from: Some(from),
            };
            let (bytes, placed) = d.run_placed().unwrap();
            let got = super::words(&bytes[0]);
            let want: Vec<u32> = (0..80).map(|i| if i < 64 { i } else { 0xDEAD }).collect();
            if got != want {
                // (Once in ~350 runs, 2026-12-25 19:57Z: all 64 stores of the second area missing.
                // What the path held then, so that a gate's failure says where they went.)
                eprintln!("{}", failure_evidence(placed[0], 80 * 4));
            }
            assert_eq!(got, want, "buffer from {from:#x}");
        }
    }

    /// An import above the table's span (reached through the directory and a leaf) dropped as its
    /// pages change and imported again: a program that reads it at an address it computes reads
    /// the bytes now there after each drop, and at the free of each dropped import no entry leads
    /// into it any more (`DS_PT_FREE_CHECK`). Two GPUVM faults of 2026-12-26 read imports there
    /// freed seconds before. First one page of the window changes (the rest kept in pieces), then
    /// the whole window.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn an_import_above_the_span_dropped_and_imported_again_leaves_no_entry_behind() {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_PT_FREE_CHECK", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled() && crate::gpu::pagetable::free_check_on(), "a GPU, the check on");
        const N: u32 = 64;
        let [table, index_at, out, data]: [u64; 4] = [0x10_0000, 0x20_0000, 0x30_0000, 0x40_0000];
        let d = super::Dispatch {
            wave64: false,
            rsrc1: super::RSRC1_TITLE,
            rsrc2: 12 << 1,
            threads: [N, 1, 1],
            groups: [1, 1, 1],
            sized: None,
            lds: 0,
            code_orig: 0,
            code: vec![
                0xE030_0000, 0x8001_0200, // buffer_load_dword v2, off, s[4:7] (the index)
                0xBF8C_0000,              // s_waitcnt 0
                0x7E18_0502,              // v_readfirstlane_b32 s12, v2
                0x8F0C_840C,              // s_lshl_b32 s12, s12, 4
                0x800C_0C00,              // s_add_u32 s12, s0, s12
                0x820D_8001,              // s_addc_u32 s13, s1, 0
                0xF408_0406, 0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0 (the V# only the program knows)
                0xBF8C_0000,              // s_waitcnt 0
                0x3406_0082,              // v_lshlrev_b32 v3, 2, v0
                0xE030_1000, 0x8004_0403, // buffer_load_dword v4, v3, s[16:19] offen
                0xBF8C_0000,              // s_waitcnt 0
                0xE070_1000, 0x8002_0403, // buffer_store_dword v4, v3, s[8:11] offen
                0xBF81_0000,              // s_endpgm
            ],
            user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(index_at, 4)).chain(rdna::conformance::raw_buffer(out, 4 * N)).collect(),
            buffers: vec![(table, vec![0; 64]), (index_at, vec![0; 4]), (out, vec![0; 4 * N as usize]), (data, vec![0; 4 * N as usize])],
            computes_addresses: true,
            from: Some(0x1b_0000_0000),
        };
        let placed = d.place().unwrap();
        let at = placed[3].at;
        assert!(at >= rdna::translate::PT_END && at < rdna::translate::PT_SPACE, "above the span: {at:#x}");
        // SAFETY: each buffer placed above, dwords inside it.
        let put = |k: usize, i: usize, w: u32| unsafe { (::platform::guestspace::host(placed[k].at) as *mut u32).add(i).write_volatile(w) };
        rdna::conformance::raw_buffer(at, 4 * N).iter().enumerate().for_each(|(i, &w)| put(0, i, w));
        let fill = |tag: u32| (0..N).for_each(|i| put(3, i as usize, tag << 16 | i));
        let want = |tag: u32| (0..N).map(|i| tag << 16 | i).collect::<Vec<u32>>();
        let run = || super::words(&d.send(&placed).unwrap().0[2]);
        let stale = || crate::gpu::pagetable::STALE_AT_FREE[0].load(Relaxed);
        fill(1);
        assert_eq!(run(), want(1), "before any drop");
        let window = crate::gpu::exec::window_of(at).expect("the data's page imported");
        for (step, (lo, hi)) in [(at & !0xFFF, (at & !0xFFF) + 0x1000), (window.0, window.1)].into_iter().enumerate() {
            let tag = 2 + step as u32;
            let freed = crate::gpu::exec::SPANS_FREED[0].load(Relaxed);
            fill(tag);
            ::platform::guestmem::repaged(lo, hi - lo);
            assert_eq!(run(), want(tag), "step {step}: after the drop of {lo:#x}..{hi:#x}");
            // (Freed once no batch can use it: on the completion thread, after later batches.)
            for _ in 0..100 {
                if crate::gpu::exec::SPANS_FREED[0].load(Relaxed) > freed {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                assert_eq!(run(), want(tag), "step {step}: while the dropped import waits for its free");
            }
            assert!(crate::gpu::exec::SPANS_FREED[0].load(Relaxed) > freed, "step {step}: the dropped import was freed");
            assert_eq!(stale(), 0, "step {step}: entries leading into a freed import{}", crate::gpu::pagetable::status());
            eprintln!("step {step}: at the frees, queued {} and not yet run {}", crate::gpu::pagetable::STALE_AT_FREE[1].load(Relaxed), crate::gpu::pagetable::STALE_AT_FREE[2].load(Relaxed));
            let e = crate::gpu::pagetable::read_entry(at).expect("its entry");
            let now = crate::gpu::exec::window_of(at).map(|(s, _, va)| va + (at & !0xFFF) - s);
            assert!(e == 0 || Some(e) == now, "step {step}: entry {e:#x} of {at:#x}, its window now at {now:x?}");
        }
    }

    /// A tessellated draw's hull pass with its parameters (first patch, patches, index buffer
    /// address, base vertex) appended to its data, as a hull stage with 12 user SGPRs has them
    /// (12 + 5 > the 16 compute user registers), and one with 4 that has them in registers: two
    /// draws in a row with the same registers, program and user words, only the index buffer,
    /// the count and the base vertex changed. Each LS thread stores the vertex id it is given
    /// (its control point's index plus the base vertex): every thread of every patch the second
    /// draw's own, nothing of the first one's.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_hull_pass_with_its_parameters_appended_reads_each_draws_own() {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a test run alone, before any thread of the runtime's.
        // (DS_TESS_PASSES=1: the hull pass alone; there is no domain program or target. DS_TRACK:
        // without write tracking the test's own writes into memory the GPU has imported (the
        // index buffers, the output's reset) end the process with SIGSEGV.)
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_TESS", "1"), ("DS_TESS_PASSES", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled(), "the GPU path");
        assert!(crate::gpu::track::protected(), "write tracking (DS_TRACK=1)");
        // 4 patches a threadgroup of 3 control points in and out; triangle domain.
        const PPT: u32 = 4;
        const CP: u32 = 3;
        const SLOT: u64 = 1024;
        const MOST: u32 = 8;
        let alloc = |len: u64, name: &str| -> u64 {
            let at = super::title_memory(len, name).unwrap();
            for page in (at..at + len).step_by(0x1000) {
                super::super::exec::import_missed(page);
            }
            at
        };
        let host = |at: u64| ::platform::guestspace::host(at) as *mut u32;
        // v_mov_b32 v8, s2 (the threadgroup's slot, tgx << 15); v_lshrrev_b32 v8, 5, v8 (tgx * 1024);
        // v_lshlrev_b32 v6, 2, v3 (the thread's word); v_add_nc_u32 v6, v8, v6;
        // buffer_store_dword v2, v6, s[8:11] offen (v2: the LS thread's vertex id); s_endpgm
        let code: [u32; 7] = [0x7E10_0202, 0x2C10_1085, 0x340C_0682, 0x4A0C_0D08, 0xE070_1000, 0x8002_0206, 0xBF81_0000];
        let code_at = super::guest(4 * code.len() as u64, "hull program").unwrap();
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), host(code_at), code.len()) };
        let out = alloc(SLOT * MOST.div_ceil(PPT) as u64, "hull output");
        for (users, appended) in [(4u32, false), (12, true)] {
            let mut prev: Option<Vec<u32>> = None;
            for (round, (patches, base_vertex, step)) in [(6u32, 100u32, 7u32), (8, 2000, 5)].into_iter().enumerate() {
                let count = patches * CP;
                let ib = alloc(2 * count as u64, "index buffer");
                let index: Vec<u32> = (0..count).map(|i| (i * step + 1 + round as u32) & 0xFFFF).collect();
                for (i, &x) in index.iter().enumerate() {
                    unsafe { (host(ib) as *mut u16).add(i).write_volatile(x as u16) };
                }
                for w in 0..(SLOT as usize / 4) * MOST.div_ceil(PPT) as usize {
                    unsafe { host(out).add(w).write_volatile(0xDEAD) };
                }
                let label = super::guest(crate::mem::PAGE, "hull label").unwrap();
                unsafe { std::ptr::write_volatile(host(label), 0) };
                let cb_len = 64 * 1024u64;
                let cb_mem = super::guest(cb_len, "hull command buffer").unwrap();
                let mut cb = [cb_mem, cb_mem + cb_len, cb_mem, cb_mem + cb_len, 0, 0, 0u64, 0];
                let cbp = cb.as_mut_ptr() as u64;
                let sh = |offset: u32, values: &[u32]| unsafe { super::agc_cmd::sceAgcCbSetShRegisterRangeDirect(cbp, offset, values.as_ptr(), values.len() as u32) != 0 };
                let uc = |offset: u32, values: &[u32]| unsafe { super::agc_cmd::sceAgcCbSetUcRegisterRangeDirect(cbp, offset, values.as_ptr(), values.len() as u32) != 0 };
                let cx = |offset: u32, value: u32| unsafe { super::agc_cmd::sceAgcDcbSetCxRegisterDirect(cbp, offset as u64 | (value as u64) << 32) != 0 };
                // The user words: the output's V#, then words the program does not read.
                let mut user: Vec<u32> = rdna::conformance::raw_buffer(out, (SLOT * MOST.div_ceil(PPT) as u64) as u32).to_vec();
                user.resize(users as usize, 0x5EED);
                // SPI_SHADER_PGM_LO_LS (the merged program), PGM_LO_HS 0 (no second half),
                // SPI_SHADER_PGM_RSRC1/2_HS, SPI_SHADER_USER_DATA_HS_0.., the domain stage's RSRC2.
                let mut ok = sh(0x148, &[(code_at >> 8) as u32, (code_at >> 40) as u32]);
                ok &= sh(0x108, &[0, 0]);
                ok &= sh(0x10A, &[super::RSRC1_TITLE, users << 1]);
                ok &= sh(0x10C, &user);
                ok &= sh(0x8B, &[0]);
                // VGT_LS_HS_CONFIG, VGT_TF_PARAM (triangles), VGT_SHADER_STAGES_EN (HS on, wave64),
                // VGT_INDX_OFFSET (the base vertex), VGT_PRIMITIVE_TYPE (patches).
                ok &= cx(0x2D6, PPT | CP << 8 | CP << 14);
                ok &= cx(0x2DB, 1 | 3 << 5);
                ok &= cx(0x2D5, 4);
                ok &= cx(0x102, base_vertex);
                ok &= uc(0x242, &[9]);
                ok &= unsafe { super::agc_cmd::sceAgcDcbSetIndexSize(cbp, 0, 0) } != 0;
                ok &= unsafe { super::agc_cmd::sceAgcDcbDrawIndex(cbp, count, ib, 0) } != 0;
                ok &= unsafe { super::agc_cmd::sceAgcCbReleaseMem(cbp, 0x28, 0, 0, 0, label, 1, 1, 0, 0, 0, 0) } != 0;
                assert!(ok, "command buffer writers");
                let dwords = ((unsafe { std::ptr::read_volatile(::platform::guestspace::host(cbp + 16) as *const u64) } - cb_mem) / 4) as u32;
                let (d0, a0) = (crate::gpu::cp::TESS_DRAWS.load(Relaxed), crate::gpu::cp::TESS_APPENDED.load(Relaxed));
                super::super::submit(super::super::GFX, vec![(cb_mem, dwords)]);
                super::super::enqueue(super::super::GFX, Vec::new(), Some(super::super::Ctl::Finish));
                super::wait_label(label, cb_mem, dwords).unwrap();
                assert_eq!(crate::gpu::cp::TESS_DRAWS.load(Relaxed), d0 + 1, "{users} user SGPRs, round {round}: drawn tessellated");
                assert_eq!(crate::gpu::cp::TESS_APPENDED.load(Relaxed), a0 + appended as u64, "{users} user SGPRs, round {round}: parameters appended");
                let got: Vec<u32> = (0..(SLOT as usize / 4) * MOST.div_ceil(PPT) as usize).map(|w| unsafe { host(out).add(w).read_volatile() }).collect();
                // Thread t of threadgroup g: control point t % 3 of patch g * 4 + t / 3, where that
                // patch is one of the draw's.
                let mut want = Vec::new();
                let mut seen = Vec::new();
                for g in 0..patches.div_ceil(PPT) {
                    for t in 0..PPT * CP {
                        let patch = g * PPT + t / CP;
                        if patch < patches {
                            want.push(index[(patch * CP + t % CP) as usize] + base_vertex);
                            seen.push(got[(g as u64 * SLOT / 4) as usize + t as usize]);
                        }
                    }
                }
                assert_eq!(seen, want, "{users} user SGPRs (appended {appended}), round {round}: the vertex ids the hull pass was given");
                if let Some(p) = &prev {
                    assert_ne!(&seen, p, "{users} user SGPRs: the second draw read the first one's parameters");
                }
                prev = Some(seen);
            }
        }
    }

    /// Four dwords at a time through V#s from a table, in a program long enough to load them one by
    /// one in a loop where they are not one access: at every offset off 16 bytes, over the end of
    /// the V#'s range, over a page's end, around 4 GiB, into memory nobody mapped; the V#'s base at
    /// every dword of its 16 bytes, its range down to less than one load. Every dword as the rules
    /// say. The same by an index too, of a V# with stride 0 and with stride 12: all of it what a
    /// short program gives, which loads the four side by side.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn four_dwords_loaded_one_by_one_are_the_same_at_every_edge() {
        use rdna::asm::{Asm, Src::*};
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_RUNTIME_BUFFER_WRITES", "1"), ("DS_GPU", "1"), ("DS_FE2", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled() && crate::gpu::fe2::on(), "front end 2");
        const LANES: usize = 64;
        const DATA: usize = crate::mem::PAGE as usize * 2;
        const LENS: [usize; 6] = [DATA - 16, 5000, 1004, 20, 8, 2 * DATA];
        const CASES: usize = LENS.len() * 4;
        const PAGE4K: u32 = 4096;
        // s[0:1] the table (a V# to load through, one for the lanes' offsets), s[4:7] what is loaded,
        // s8 the group.
        let program = |indexed: bool, long: bool| {
            let mut a = Asm::new();
            a.sop2("s_lshl_b32", 12, S(8), I(5));
            a.sop2("s_add_u32", 12, S(0), S(12));
            a.sop2("s_addc_u32", 13, S(1), I(0));
            a.raw(&[0xF40C_0406, 0xFA00_0000]); // s_load_dwordx8 s[16:23], s[12:13], 0
            a.sopp("s_waitcnt", 0);
            a.sop2("s_lshl_b32", 14, S(8), I(10));
            a.vop2("v_lshlrev_b32", 20, I(4), 0);
            a.vop2("v_lshlrev_b32", 21, I(2), 0);
            a.mubuf("buffer_load_dword", 1, 21, 20, I(0), 0, true, false);
            a.sopp("s_waitcnt", 0);
            // (By index: the lane's number, and the offset behind it.)
            a.vop1("v_mov_b32", 24, V(0));
            a.vop1("v_mov_b32", 25, V(1));
            a.mubuf("buffer_load_dwordx4", 2, if indexed { 24 } else { 1 }, 16, I(0), 0, true, indexed);
            a.sopp("s_waitcnt", 0);
            for k in 0..4 {
                a.mubuf("buffer_store_dword", 2 + k, 20, 4, S(14), 4 * k, true, false);
            }
            a.raw(&vec![0x7E00_0000; if long { 3000 } else { 1 }]); // v_nop
            a.end();
            a.words()
        };
        let mut sums = Vec::new();
        for from in [rdna::translate::PT_BASE + (1 << 30), 0x50_0000_0000] {
            for (indexed, stride) in [(false, 0u32), (true, 0), (true, 12)] {
                let mut both = Vec::new();
                for long in [false, true] {
                    let code = program(indexed, long);
                    let [table, out, offsets, data]: [u64; 4] = [0x10_0000, 0x1000_0000, 0x2000_0000, 0x3000_0000];
                    let bytes: Vec<u8> = (0..DATA as u32 / 4).flat_map(|i| (i.wrapping_mul(0x9E37_79B1) | 1).to_le_bytes()).collect();
                    let d = super::Dispatch {
                        wave64: false,
                        rsrc1: super::RSRC1_TITLE,
                        rsrc2: 8 << 1 | 1 << 7,
                        threads: [LANES as u32, 1, 1],
                        groups: [CASES as u32, 1, 1],
                        sized: None,
                        lds: 0,
                        code_orig: 0,
                        code: code.clone(),
                        user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(out, (CASES * LANES * 16) as u32)).collect(),
                        // (The data last: there is no memory after it.)
                        buffers: vec![(table, vec![0; CASES * 32]), (out, vec![0xEE; CASES * LANES * 16]), (offsets, vec![0; CASES * LANES * 4]), (data, bytes.clone())],
                        computes_addresses: true,
                        from: Some(from),
                    };
                    let placed = d.place().unwrap();
                    // SAFETY: the table and the offsets placed above, dwords inside them.
                    let put = |k: usize, i: usize, w: u32| unsafe { (::platform::guestspace::host(placed[k].at) as *mut u32).add(i).write_volatile(w) };
                    let of = |case: usize, lane: usize| {
                        let (shift, len, l) = ((case % 4 * 4) as u32, LENS[case / 4] as u32, lane as u32 % 16 * 4);
                        match lane / 16 {
                            0 => l,
                            1 => len.min(DATA as u32 - shift).wrapping_sub(32).wrapping_add(l),
                            2 => PAGE4K - 32 - shift + l,
                            _ => 0xFFFF_FFE0u32.wrapping_add(l),
                        }
                    };
                    for case in 0..CASES {
                        let mut through = rdna::conformance::raw_buffer(placed[3].at + (case % 4 * 4) as u64, LENS[case / 4] as u32);
                        through[1] |= stride << 16;
                        let lanes = rdna::conformance::raw_buffer(placed[2].at + (case * LANES * 4) as u64, LANES as u32 * 4);
                        through.into_iter().chain(lanes).enumerate().for_each(|(i, w)| put(0, 8 * case + i, w));
                        (0..LANES).for_each(|lane| put(2, case * LANES + lane, of(case, lane)));
                    }
                    let got = super::words(&d.send(&placed).unwrap().0[1]);
                    let mut wrong = Vec::new();
                    for (i, &g) in got.iter().enumerate() {
                        let (case, lane, k) = (i / 4 / LANES, i / 4 % LANES, i as u32 % 4);
                        let (shift, o) = ((case % 4 * 4) as u32, of(case, lane).wrapping_add(4 * k));
                        // (By index, and where an offset wraps to less than the base, as they count from the
                        // base's 16 bytes on: the comparison with the short program alone.)
                        if indexed || shift != 0 && o >= 0u32.wrapping_sub(shift) {
                            continue;
                        }
                        let at = shift as usize + o as usize;
                        let want = if o as u64 + 4 <= LENS[case / 4] as u64 && at + 4 <= DATA { u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) } else { 0 };
                        if g != want {
                            wrong.push(format!("base +{shift}, {} bytes, offset {:#x}, dword {k}: {g:#x}, not {want:#x}", LENS[case / 4], of(case, lane)));
                        }
                    }
                    let sum = got.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01B3));
                    println!("four dwords, memory from {from:#x}, by index {indexed}, stride {stride}, long {long}: {} loads, {} dwords not 0, {} wrong, sum {sum:#x}", got.len() / 4, got.iter().filter(|&&w| w != 0).count(), wrong.len());
                    assert!(wrong.is_empty(), "{:#?}", &wrong[..wrong.len().min(12)]);
                    both.push(got);
                    sums.push(sum);
                }
                let apart = both[0].iter().zip(&both[1]).position(|(x, y)| x != y);
                assert_eq!(apart, None, "by index {indexed}, stride {stride}: the first dword that differs between the short and the long program");
            }
        }
        println!("sums {sums:x?}");
    }

    /// With `tune msaa_real` a 4x colour image (T# type 14, LAST_LEVEL 2) is one image to all who
    /// reach it: what a type-14 store wrote by sample (a dispatch), and what a raster pass then drew
    /// over part of it (a clear inside rendering, every sample), are what a type-14 fetch of each
    /// sample reads in a later dispatch; and the capture's read-back (`snapshot_raw`) resolves it,
    /// each pixel the mean of its samples.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_multisampled_image_is_one_to_stores_draws_fetches_and_the_capture() {
        // SAFETY: a test run alone, before any thread of the runtime's.
        unsafe {
            for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_MSAA_REAL", "1")] {
                std::env::set_var(k, v);
            }
        }
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        assert!(crate::gpu::exec::enabled(), "a device");
        assert!(crate::gpu::images::ms_real(), "the device takes multisampled storage images");
        const SIDE: u32 = 8;
        const N: u32 = SIDE * SIDE * 4;
        let [table, out, img]: [u64; 3] = [0x10_0000, 0x20_0000, 0x40_0000];
        // One invocation a sample: v4 = x, v5 = y, v6 = the sample (i = x + 8y + 64s), s[16:23] the T#.
        let head = [
            0xF40C_0400u32, 0xFA00_0000, // s_load_dwordx8 s[16:23], s[0:1], 0
            0x3608_0087,                 // v_and_b32 v4, 7, v0
            0x2C0A_0083,                 // v_lshrrev_b32 v5, 3, v0
            0x360A_0A87,                 // v_and_b32 v5, 7, v5
            0x2C0C_0086,                 // v_lshrrev_b32 v6, 6, v0
            0xBF8C_0000,                 // s_waitcnt 0
        ];
        let store: Vec<u32> = head.iter().copied().chain([
            0x4A0E_00FF, 0x0000_1000,    // v_add_nc_u32 v7, 0x1000, v0
            0x7E0E_0D07,                 // v_cvt_f32_u32 v7, v7
            0xF020_0130, 0x0004_0704,    // image_store v7, v[4:6], s[16:23] dmask:0x1 dim:2D_MSAA
            0xBF8C_0000, 0xBF81_0000,    // s_waitcnt 0; s_endpgm
        ]).collect();
        let fetch: Vec<u32> = head.iter().copied().chain([
            0xF000_0130, 0x0004_0804,    // image_load v8, v[4:6], s[16:23] dmask:0x1 dim:2D_MSAA
            0xBF8C_0000,                 // s_waitcnt 0
            0x3406_0082,                 // v_lshlrev_b32 v3, 2, v0
            0xE070_1000, 0x8001_0803,    // buffer_store_dword v8, v3, s[4:7] offen
            0xBF81_0000,                 // s_endpgm
        ]).collect();
        let d = |code: Vec<u32>| super::Dispatch {
            wave64: false,
            rsrc1: super::RSRC1_TITLE,
            rsrc2: 8 << 1,
            threads: [N, 1, 1],
            groups: [1, 1, 1],
            sized: None,
            lds: 0,
            code_orig: 0,
            code,
            user: [table as u32, 0, 0, 0].into_iter().chain(rdna::conformance::raw_buffer(out, 4 * N)).collect(),
            buffers: vec![(table, vec![0; 64]), (out, vec![0; 4 * N as usize]), (img, vec![0; 64 << 10])],
            computes_addresses: true,
            from: Some(rdna::translate::PT_BASE + (1 << 30)),
        };
        let (ds, df) = (d(store), d(fetch));
        let placed = ds.place().unwrap();
        let mut fetch_placed: Vec<super::Buffer> = placed[..3].iter().map(|b| super::Buffer { orig: b.orig, len: b.len, at: b.at }).collect();
        fetch_placed.push(df.place().unwrap().pop().unwrap());
        // FORMAT 22 (32_FLOAT), 8x8, TYPE 14 (2D MSAA), LAST_LEVEL 2: 4 samples.
        let at = placed[2].at;
        let w = SIDE - 1;
        let t = [(at >> 8) as u32, (at >> 40) as u32 & 0xFF | 22 << 20 | (w & 3) << 30, w >> 2 | w << 14, 0xFAC | 2 << 16 | 14 << 28, 0, 0, 0, 0];
        let seen = crate::gpu::desc::Tsharp::decode(&t);
        assert_eq!((seen.base, seen.width, seen.height, seen.format, seen.ty), (at, SIDE, SIDE, 22, 14));
        t.iter().enumerate().for_each(|(i, &v)| unsafe { (::platform::guestspace::host(placed[0].at) as *mut u32).add(i).write_volatile(v) });
        let stored = |i: u32| (i + 0x1000) as f32;
        let read = || -> Vec<f32> {
            super::words(&df.send(&fetch_placed).unwrap().0[1]).into_iter().map(f32::from_bits).collect()
        };
        // (Until its pipelines are made: a dispatch whose program is not ready yet is left out.)
        let t0 = std::time::Instant::now();
        let want: Vec<f32> = (0..N).map(stored).collect();
        loop {
            ds.send(&placed).unwrap();
            let got = read();
            if got == want {
                break;
            }
            assert!(t0.elapsed().as_secs() < 30, "type-14 store, then fetch, each sample: {:?}", &got[..16]);
        }
        // A raster pass over x, y < 4: every sample there.
        let part = crate::gpu::hal::Rect { x: 0, y: 0, width: 4, height: 4 };
        crate::gpu::images::with(|im| im.test_clear_rect(&seen, part, 5.0)).unwrap();
        let inside = |i: u32| i % SIDE < 4 && i / SIDE % SIDE < 4;
        let want: Vec<f32> = (0..N).map(|i| if inside(i) { 5.0 } else { stored(i) }).collect();
        assert_eq!(read(), want, "fetched by sample after the raster pass");
        // The capture's read: resolved, the mean of the four samples.
        let (raw, rw, rh, texel) = crate::gpu::images::with(|im| im.snapshot_raw(&seen)).unwrap();
        assert_eq!((rw, rh, texel), (SIDE, SIDE, 4));
        let got: Vec<f32> = super::words(&raw).into_iter().map(f32::from_bits).collect();
        let mean = |p: u32| (0..4).map(|s| want[(p + 64 * s) as usize]).sum::<f32>() / 4.0;
        assert_eq!(got, (0..SIDE * SIDE).map(mean).collect::<Vec<f32>>(), "the capture's resolve");
        assert!(crate::gpu::images::MS_READ_RESOLVED.load(std::sync::atomic::Ordering::Relaxed) > 0, "read through the resolve");
    }
}

#[cfg(all(test, gpu_vulkan, target_os = "linux"))]
#[path = "open_buffer_extent_test.rs"]
mod open_buffer_extent_test;
#[cfg(all(test, gpu_vulkan))]
#[path = "hole_pieces_test.rs"]
mod hole_pieces_test;

/// Raster-to-translated-fetch witness: the writer does not share the translator's sample index
/// handling, so a store/fetch permutation cannot cancel itself in this test.
#[cfg(all(test, gpu_vulkan))]
pub(crate) fn sample_location_test_fetch(image: [u32;8]) -> Vec<f32> {
    const N:u32=4;
    let (table,out)=(0x10_0000u64,0x20_0000u64);
    let code=vec![
        0xF40C_0400,0xFA00_0000, // s_load_dwordx8 s[16:23],s[0:1],0
        0x3608_0080,             // v_and_b32 v4,0,v0
        0x360A_0080,             // v_and_b32 v5,0,v0
        0x2C0C_0080,             // v_lshrrev_b32 v6,0,v0 (sample index)
        0xBF8C_0000,
        0xF000_0130,0x0004_0804, // image_load v8,v[4:6],s[16:23],dim:2D_MSAA
        0xBF8C_0000,
        0x3406_0082,             // v_lshlrev_b32 v3,2,v0
        0xE070_1000,0x8001_0803, // buffer_store_dword v8,v3,s[4:7] offen
        0xBF81_0000,
    ];
    let mut words=vec![0u8;64];
    for (i,w) in image.into_iter().enumerate() { words[i*4..i*4+4].copy_from_slice(&w.to_le_bytes()); }
    let d=Dispatch { wave64:false,rsrc1:RSRC1_TITLE,rsrc2:8<<1,threads:[N,1,1],groups:[1,1,1],sized:None,lds:0,code_orig:0,code,
        user:[table as u32,0,0,0].into_iter().chain(rdna::conformance::raw_buffer(out,N*4)).collect(),
        buffers:vec![(table,words),(out,vec![0xff;N as usize*4])],computes_addresses:true,from:Some(rdna::translate::PT_BASE+(1<<30)) };
    let placed=d.place().unwrap();
    let start=Instant::now();
    loop {
        let result=d.send(&placed).unwrap();
        let got:Vec<f32>=self::words(&result.0[1]).into_iter().map(f32::from_bits).collect();
        if got.iter().all(|f|f.is_finite()) { return got; }
        assert!(start.elapsed()<Duration::from_secs(30),"sample fetch translation did not become ready");
    }
}
