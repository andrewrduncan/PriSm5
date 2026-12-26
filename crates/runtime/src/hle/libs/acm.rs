//! libSceAcm: the PS5 audio compute manager (DSP jobs run on the audio
//! coprocessor). The title's audio engine uses it for one DSP module,
//! `NCA::ACMConvolver1` (a partitioned convolution reverb), and requires the
//! context to exist (its engine init fails otherwise, eboot+0x1ddea9b).
//!
//! Batch buffers are descriptors {u64 data, u64 used, u64 capacity} holding
//! records that start with a u64 opcode. The title writes one record kind
//! itself: opcode 0x0B {u64 0x0B, u64 status*}, a status/statistics request
//! whose u32 at status+8 it reads back as the batch's processor load
//! (value * 100 / 2^31 percent, eboot+0x1de477d). Job records from the
//! builder below use this runtime's own private opcode (the builder is a
//! library function, so the encoding is ours).
//!
//! Batches are consumed at submission: the title builds its per-tick batch in
//! a stack buffer and returns right after `sceAcmBatchStartBuffers`, so the
//! records cannot be read later. Waits therefore always find the batch done.
//! Convolution jobs are computed then, on the submitting thread
//! (`acm_conv`; `tune acm_reverb 0` / `DS_ACM_REVERB=0`: left undone, the
//! dry stand-in of before).

use super::acm_fft::{half, to_half};
use crate::hle::Registry;
use crate::{reg, sysv};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const ERR_INVALID_PARAMETER: i32 = 0x8194_0002u32 as i32;
const ERR_BUFFER_FULL: i32 = 0x8194_0004u32 as i32;

/// Title-written status record (see module docs).
const OP_STATUS: u64 = 0x0B;
/// Private opcode of the convolution job records written by the builder:
/// {u64 OP_DS_CONVOLVE, u64 record bytes, 6 x u64 builder arguments, a word, 3 x u64 values of
/// the argument lists}.
const OP_DS_CONVOLVE: u64 = 0x4453_4143_0000_0001; // "DSAC" | 1
const CONVOLVE_RECORD: u64 = 12 * 8;
/// Private opcode of the FFT job records: {u64 OP_DS_FFT, u64 record bytes, u32 size, u32 samples
/// read per input (the rest of `size` is zeros), u64 count,
/// count input pointers, count output pointers}. The lists are copied at the build: GTA VI's are
/// on its stack.
const OP_DS_FFT: u64 = 0x4453_4143_0000_0002; // "DSAC" | 2

static NEXT_BATCH: AtomicU32 = AtomicU32::new(1);
/// Diagnostics: when the recent batches were started (ns, by id modulo 64)
/// and the waits for them: [waits, polls (timeout 0), ns from the start to
/// the wait summed, the longest].
static STARTED: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
static WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn now_ns() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// How the title waits for its batches (profile report; "" before any wait).
pub fn wait_line() -> String {
    let w = |i: usize| WAITS[i].load(Ordering::Relaxed);
    if w(0) == 0 {
        return String::new();
    }
    format!("    acm: {} batch waits ({} polls), {:.0} us from the start on average, at most {:.0} us\n", w(0), w(1), w(2) as f64 / 1e3 / w(0) as f64, w(3) as f64 / 1e3)
}
static JOBS: AtomicU64 = AtomicU64::new(0);
static DUMPED: AtomicU32 = AtomicU32::new(0);

fn hexdump(addr: u64, len: usize) -> String {
    if addr < 0x10000 {
        return format!("{addr:#x} (not a pointer)");
    }
    let mut s = format!("{addr:#x}:");
    for i in (0..len).step_by(8) {
        if i % 32 == 0 {
            s.push_str("\n          ");
        }
        let v = unsafe { (::platform::guestspace::host(((addr + i as u64)) as u64) as *const u64).read_unaligned() };
        s.push_str(&format!(" {v:016x}"));
    }
    s
}

/// Logs the builder arguments and the structures they point to (first jobs only).
unsafe fn dump_job(args: &[u64; 7]) {
    if DUMPED.fetch_add(1, Ordering::Relaxed) >= 2 {
        return;
    }
    let [batch, n_conv, conv, n_in, inputs, gains, outputs] = *args;
    let mut s = format!("acm: convolution job builder u70oWo92SYQ(batch {batch:#x}, {n_conv}, {conv:#x}, {n_in}, {inputs:#x}, {gains:#x}, {outputs:#x})");
    s.push_str(&format!("\n    convolver[0] {}", hexdump(conv, 0x60)));
    unsafe {
        if inputs >= 0x10000 {
            let p = *(::platform::guestspace::host(inputs as u64) as *const u64);
            s.push_str(&format!("\n    input[0] -> {}", hexdump(p, 0x40)));
        }
        if gains >= 0x10000 {
            s.push_str(&format!("\n    gain[0] = {}", *(::platform::guestspace::host(gains as u64) as *const f32)));
        }
        if outputs >= 0x10000 {
            let p = *(::platform::guestspace::host(outputs as u64) as *const u64);
            s.push_str(&format!("\n    output[0] -> {}", hexdump(p, 0x40)));
        }
    }
    crate::info!("{s}");
}

/// Diagnosis (`DS_ACM_DUMP=1`): the buffers a convolution job's structures
/// point to, at a few jobs (statistics as f32, f16 and i16 words), to learn
/// which ones the title fills and in what format.
fn dump_buffers(args: &[u64; 7], job: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_ACM_DUMP").ok().as_deref() == Some("1")) {
        return;
    }
    if !matches!(job, 50 | 2000 | 6000 | 9000) {
        return;
    }
    let readable = |a: u64, n: u64| a >= 0x10000 && crate::platform::loader_hooks::guest_readable(a, n);
    let stats = |a: u64, bytes: u64| -> String {
        if !readable(a, bytes) {
            return format!("{a:#x} (not readable)");
        }
        let n32 = (bytes / 4) as usize;
        let f: &[f32] = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const f32, n32) };
        let w: &[u16] = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u16, (bytes / 2) as usize) };
        let nz32 = f.iter().filter(|v| v.to_bits() != 0).count();
        let fin: Vec<f32> = f.iter().copied().filter(|v| v.is_finite()).collect();
        let max32 = fin.iter().fold(0f32, |m, v| m.max(v.abs()));
        let rms32 = (fin.iter().map(|v| (v * v) as f64).sum::<f64>() / fin.len().max(1) as f64).sqrt();
        let h = |x: u16| -> f32 { half(x) };
        let maxh = w.iter().map(|&x| h(x)).filter(|v| v.is_finite()).fold(0f32, |m, v| m.max(v.abs()));
        let maxi = w.iter().map(|&x| (x as i16).unsigned_abs()).max().unwrap_or(0);
        let head: Vec<String> = f.iter().take(6).map(|v| format!("{v:.4e}")).collect();
        let headw: Vec<String> = w.iter().take(8).map(|x| format!("{x:04x}")).collect();
        format!("{a:#x}+{bytes:#x}: nonzero dwords {nz32}/{n32}, f32 max {max32:.4e} rms {rms32:.3e} [{}], as f16 max {maxh:.4e}, as i16 max {maxi} [{}]", head.join(" "), headw.join(" "))
    };
    let rd = |a: u64| -> u64 { if readable(a, 8) { unsafe { *(::platform::guestspace::host(a as u64) as *const u64) } } else { 0 } };
    let rd32 = |a: u64| -> u32 { if readable(a, 4) { unsafe { *(::platform::guestspace::host(a as u64) as *const u32) } } else { 0 } };
    let [_, _, conv, _, inputs, gains, outputs] = *args;
    let mut s = format!("acm dump at job {job}:");
    // The convolver: {block, partitions, n_ir, ?, 0, ptr ir_list, ptr out_list}.
    let (block, parts, n_ir) = (rd32(conv) as u64, rd32(conv + 4) as u64, rd32(conv + 8) as u64);
    s.push_str(&format!("\n  convolver {conv:#x}: block {block}, partitions {parts}, irs {n_ir}, word3 {}", rd32(conv + 12)));
    let irs = rd(conv + 0x18);
    for k in 0..n_ir.min(2) {
        let pair = rd(irs + 8 * k);
        let ir = rd(pair);
        s.push_str(&format!("\n    ir[{k}] (pair {pair:#x}, second word {:#x}): {}", rd(pair + 8), stats(ir, 2 * block * parts * 2)));
        s.push_str(&format!("\n      first partition: {}", stats(ir, 4 * block)));
    }
    let outs = rd(conv + 0x20);
    for k in 0..n_ir.min(2) {
        s.push_str(&format!("\n    out[{k}]: {}", stats(rd(outs + 8 * k), 4 * block)));
    }
    // The input descriptor: {block, partitions, channels, ?, ptr, ptr list}.
    let ind = rd(inputs);
    let (ib, ip, ich) = (rd32(ind) as u64, rd32(ind + 4) as u64, rd32(ind + 8) as u64);
    s.push_str(&format!("\n  input {ind:#x}: block {ib}, partitions {ip}, channels {ich}, word3 {}, gain {}", rd32(ind + 12), if readable(gains, 4) { unsafe { *(::platform::guestspace::host(gains as u64) as *const f32) } } else { f32::NAN }));
    s.push_str(&format!("\n    buffer: {}", stats(rd(ind + 16), 4 * ip.max(1))));
    let chl = rd(ind + 24);
    for k in 0..ich.min(2) {
        let c = rd(chl + 8 * k);
        s.push_str(&format!("\n    channel[{k}] {c:#x}: a {}", stats(rd(c), 4 * ib * ip)));
        s.push_str(&format!("\n      b {}", stats(rd(c + 8), 4 * ip)));
        // Partitions as packed spectra of 2048-point frames, transformed
        // back: where their energy lies in the frame.
        let ir = rd(c);
        if readable(ir, 4 * ib * ip) && ib == 1024 {
            let fft = super::acm_fft::Fft::new(2048);
            let mut spec = vec![super::acm_fft::C::default(); 1024];
            let mut t = vec![0f32; 2048];
            let mut scratch = vec![super::acm_fft::C::default(); 1024];
            for p in [0u64, 1, ip / 4, ip / 2, ip.saturating_sub(1)] {
                let w: &[u16] = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(((ir + 4096 * p)) as u64) as *const u16, 2048) };
                for (j, v) in spec.iter_mut().enumerate() {
                    *v = super::acm_fft::C { re: half(w[2 * j]), im: half(w[2 * j + 1]) };
                }
                fft.inverse(&spec, &mut t, &mut scratch);
                let e1: f64 = t[..1024].iter().map(|v| (v * v) as f64).sum();
                let e2: f64 = t[1024..].iter().map(|v| (v * v) as f64).sum();
                let (pk, pv) = t.iter().enumerate().fold((0, 0f32), |m, (i, v)| if v.abs() > m.1.abs() { (i, *v) } else { m });
                s.push_str(&format!("\n      partition {p}: energy first half {e1:.3e}, second half {e2:.3e}, peak {pv:.4} at {pk}, head [{:.4} {:.4} {:.4} {:.4}]", t[0], t[1], t[2], t[3]));
            }
        }
    }
    // The output descriptor: {block, count, ptr list a, ptr list b}.
    let od = rd(outputs);
    let (ob, oc) = (rd32(od) as u64, rd32(od + 4) as u64);
    s.push_str(&format!("\n  output {od:#x}: block {ob}, count {oc}"));
    for k in 0..oc.min(2) {
        s.push_str(&format!("\n    a[{k}]: {}", stats(rd(rd(od + 8) + 8 * k), 4 * ob)));
        s.push_str(&format!("\n    b[{k}]: {}", stats(rd(rd(od + 16) + 8 * k), 4 * (ob + 4))));
    }
    crate::info!("{s}");
}

/// The reverb computed (`tune acm_reverb`, default on).
fn reverb_on() -> bool {
    crate::platform::loader_hooks::acm_reverb()
}

/// Computes a convolution job (builder arguments after the batch: convolver
/// count, convolvers, input count, impulse response set pointers, gains,
/// output pointers). One convolver and one set per job is what the title
/// builds; others are reported once and left undone.
fn convolve(_job: u64, a: [u64; 6]) {
    let [n_conv, conv, n_in, inputs, gains, outputs] = a;
    if !reverb_on() {
        static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !OFF.swap(true, Ordering::Relaxed) {
            crate::warn!("acm: convolution jobs left undone (`tune acm_reverb 0`: no reverb)");
        }
        return;
    }
    static WARNED: AtomicU32 = AtomicU32::new(0);
    if n_conv != 1 || n_in != 1 || inputs < 0x10000 || gains < 0x10000 || outputs < 0x10000 {
        if WARNED.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::warn!("acm: convolution job with {n_conv} convolvers and {n_in} inputs not computed (one of each handled)");
        }
        return;
    }
    let (irs, gain, out) = unsafe { (*(::platform::guestspace::host(inputs as u64) as *const u64), *(::platform::guestspace::host(gains as u64) as *const f32), *(::platform::guestspace::host(outputs as u64) as *const u64)) };
    if let Err(e) = super::acm_conv::run(conv, irs, gain, out) {
        if WARNED.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::warn!("acm: convolution job not computed: {e}");
        }
    }
}

/// One transform of an FFT job: `samples` real f32 and zeros up to `n` to the packed half-float
/// spectrum.
unsafe fn fft_job(n: usize, samples: usize, input: u64, output: u64) {
    use super::acm_conv::readable;
    if !readable(input, 4 * samples as u64) || !readable(output, 2 * n as u64) {
        crate::hle::stub_log("acm: FFT job over unreadable memory left undone", n as i64);
        return;
    }
    thread_local! {
        static INPUT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let (peak, top) = INPUT.with_borrow_mut(|x| {
        x.clear();
        x.extend_from_slice(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(input as u64) as *const f32, samples) });
        x.resize(n, 0.0);
        fft_packed(x, unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(output as u64) as *mut u16, n) })
    });
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 12 {
        crate::info!("acm: FFT of {n} at {input:#x} -> {output:#x}: {samples} samples read, input peak {peak:.4}, largest bin {top:.4}");
    }
}

/// The packed spectrum of the real samples `x` in half floats; returns the largest sample and the
/// largest component.
fn fft_packed(x: &[f32], out: &mut [u16]) -> (f32, f32) {
    use super::acm_fft::C;
    thread_local! {
        static SPECTRUM: std::cell::RefCell<Vec<C>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = x.len();
    let fft = super::acm_fft::fft(n);
    let top = SPECTRUM.with_borrow_mut(|spec| {
        spec.resize(n / 2, C::default());
        fft.forward(x, spec);
        let mut top = 0f32;
        for (c, o) in spec.iter().zip(out.chunks_exact_mut(2)) {
            top = top.max(c.re.abs()).max(c.im.abs());
            (o[0], o[1]) = (to_half(c.re), to_half(c.im));
        }
        top
    });
    (x.iter().fold(0f32, |m, v| m.max(v.abs())), top)
}

thread_local! {
    /// The job records this thread built since its last start of a batch, each with its batch's
    /// descriptor (`run_pending`).
    static PENDING: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Most records kept for `run_pending`.
const MAX_PENDING: usize = 64;
/// Private opcode of a record already run: {u64 OP_DS_DONE, u64 record bytes, ...}.
const OP_DS_DONE: u64 = 0x4453_4143_0000_00FF;

fn note_pending(batch: u64, record: u64, used: u64) {
    PENDING.with_borrow_mut(|p| {
        // (The first job of a batch: one built before in the same place was given up.)
        if used == 0 {
            p.retain(|j| j.0 != batch);
        }
        if p.len() >= MAX_PENDING {
            p.remove(0);
            static FULL: AtomicU32 = AtomicU32::new(0);
            if FULL.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::warn!("acm: more than {MAX_PENDING} jobs built before a batch starts: the oldest is left undone");
            }
        }
        p.push((batch, record));
    });
}

/// GTA VI builds FFT and convolution jobs and then starts a batch of no buffers: the jobs this
/// thread built for the batch at the head of the list `descs` since its last start are run, once.
/// Any others are dropped: their memory may be in other use. (Its call, eboot+0x2737926, has a constant 0 for
/// the count beside a list of one batch; the meaning of that 0 is not known.)
unsafe fn run_pending(descs: *const u64) {
    let started = if descs.is_null() { 0 } else { unsafe { *descs } };
    for (batch, rec) in PENDING.take() {
        if batch != started {
            static DROPPED: AtomicU32 = AtomicU32::new(0);
            if DROPPED.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("acm: a job built for batch {batch:#x} dropped at the start of {started:#x}");
            }
            continue;
        }
        let (op, size) = unsafe { (*(::platform::guestspace::host(rec as u64) as *const u64), *(::platform::guestspace::host(((rec + 8)) as u64) as *const u64)) };
        if !matches!(op, OP_DS_CONVOLVE | OP_DS_FFT) {
            continue;
        }
        static NOTED: AtomicU32 = AtomicU32::new(0);
        if NOTED.fetch_add(1, Ordering::Relaxed) < 2 {
            crate::info!("acm: a batch of no buffers started: the jobs built since the last one are run");
        }
        if let Err(e) = unsafe { run_buffer([rec, size].as_ptr()) } {
            crate::hle::stub_log("acm: a job built for a batch of no buffers not run (see error)", 0);
            crate::error!("acm: {e}");
        }
        unsafe { *(::platform::guestspace::host(rec as u64) as *mut u64) = OP_DS_DONE };
    }
}

/// Executes the records of one batch buffer descriptor.
unsafe fn run_buffer(desc: *const u64) -> Result<(), String> {
    let (data, used) = unsafe { (*desc, *desc.add(1)) };
    let mut off = 0u64;
    while off < used {
        let rec = data + off;
        let op = unsafe { *(::platform::guestspace::host(rec as u64) as *const u64) };
        match op {
            OP_STATUS => {
                // status+8: processor load of the batch (no coprocessor time is spent).
                let status = unsafe { *(::platform::guestspace::host(((rec + 8)) as u64) as *const u64) };
                if status >= 0x10000 {
                    unsafe { *(::platform::guestspace::host(((status + 8)) as u64) as *mut u32) = 0 };
                }
                off += 16;
            }
            OP_DS_CONVOLVE => {
                let size = unsafe { *(::platform::guestspace::host(((rec + 8)) as u64) as *const u64) };
                if size < 16 {
                    return Err(format!("bad record size {size:#x} at +{off:#x}"));
                }
                let job = JOBS.fetch_add(1, Ordering::Relaxed);
                let w = |i: u64| unsafe { *(::platform::guestspace::host(((rec + 8 * i)) as u64) as *const u64) };
                dump_buffers(&[0, w(2), w(3), w(4), w(5), w(6), w(7)], job);
                convolve(job, [w(2), w(3), w(4), w(5), w(6), w(7)]);
                off += size;
            }
            OP_DS_DONE => {
                let size = unsafe { *(::platform::guestspace::host(((rec + 8)) as u64) as *const u64) };
                if size < 16 {
                    return Err(format!("bad record size {size:#x} at +{off:#x}"));
                }
                off += size;
            }
            OP_DS_FFT => {
                let w = |i: u64| unsafe { *(::platform::guestspace::host(((rec + 8 * i)) as u64) as *const u64) };
                let (size, n, samples, count) = (w(1), w(2) as u32 as usize, (w(2) >> 32) as usize, w(3));
                for k in 0..count {
                    unsafe { fft_job(n, samples, w(4 + k), w(4 + count + k)) };
                }
                off += size;
            }
            other => return Err(format!("unknown record opcode {other:#x} at +{off:#x} (buffer {data:#x}, {used:#x} bytes)")),
        }
    }
    Ok(())
}

/// A buffer the coprocessor reads or writes not on a 128-byte boundary.
const ERR_ALIGNMENT: i32 = 0x8194_000Au32 as i32;

/// `sceAcm_Panner`'s arguments: counts and modes in range, every list and pointer in them
/// present and 128-byte aligned (`ERR_ALIGNMENT`), else `ERR_INVALID_PARAMETER`.
#[allow(clippy::too_many_arguments)]
unsafe fn panner_check(batch: *mut u64, count: u32, sources: *const u64, source_mode: u32, output_mode: u32, channels: u32, params: *const u64, matrices: *const u64, inputs: *const u64, outputs: *const u64) -> i32 {
    if batch.is_null() || count == 0 || count > 65535 || source_mode > 2 || output_mode > 1 || channels == 0 || channels > 36 || sources.is_null() || params.is_null() || matrices.is_null() || outputs.is_null() {
        return ERR_INVALID_PARAMETER;
    }
    let mut any = sources as u64 | params as u64 | matrices as u64 | inputs as u64 | outputs as u64;
    for k in 0..count as usize {
        let (s, p, m) = unsafe { (*sources.add(k), *params.add(k), *matrices.add(k)) };
        if s == 0 || p == 0 || m == 0 {
            return ERR_INVALID_PARAMETER;
        }
        any |= s | p | m;
    }
    for k in 0..channels as usize {
        let o = unsafe { *outputs.add(k) };
        if o == 0 {
            return ERR_INVALID_PARAMETER;
        }
        any |= o | if inputs.is_null() { 0 } else { unsafe { *inputs.add(k) } };
    }
    if any & 127 != 0 { ERR_ALIGNMENT } else { 0 }
}

sysv! {
    fn sceAcmContextCreate(out: *mut u32) -> i32 {
        if out.is_null() { return ERR_INVALID_PARAMETER; }
        *out = 1;
        crate::info!("sceAcmContextCreate -> 1");
        0
    }
    fn sceAcmContextDestroy(ctx: u32) -> i32 { 0 }
    /// (ctx, buffer count, buffer descriptor pointers, flags, out batch id)
    fn sceAcmBatchStartBuffers(ctx: u32, count: u32, descs: *const u64, flags: u32, out_id: *mut u32) -> i32 {
        if count == 0 {
            run_pending(descs);
        } else {
            PENDING.take();
        }
        if descs.is_null() { return ERR_INVALID_PARAMETER; }
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if count > 0 && LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
            let used: Vec<u64> = (0..count as usize).map(|i| *descs.add(i) as *const u64).filter(|d| !d.is_null()).map(|d| *d.add(1)).collect();
            crate::info!("acm: batch of {count} buffer(s) started, bytes used {used:x?}");
        }
        for i in 0..count as usize {
            let d = *descs.add(i) as *const u64;
            if d.is_null() { return ERR_INVALID_PARAMETER; }
            if let Err(e) = run_buffer(d) {
                crate::error!("acm: batch buffer {i}: {e}");
                return ERR_INVALID_PARAMETER;
            }
        }
        let id = NEXT_BATCH.fetch_add(1, Ordering::Relaxed);
        STARTED[id as usize % 64].store(now_ns(), Ordering::Relaxed);
        if !out_id.is_null() { *out_id = id; }
        0
    }
    /// (ctx, batch id, timeout in microseconds; 0 polls, !0 waits forever).
    /// Batches complete at submission, so waits always succeed.
    fn sceAcmBatchWait(ctx: u32, batch: u32, timeout: u32) -> i32 {
        let started = STARTED[batch as usize % 64].load(Ordering::Relaxed);
        if started != 0 {
            let gap = now_ns().saturating_sub(started);
            WAITS[0].fetch_add(1, Ordering::Relaxed);
            WAITS[1].fetch_add((timeout == 0) as u64, Ordering::Relaxed);
            WAITS[2].fetch_add(gap, Ordering::Relaxed);
            WAITS[3].fetch_max(gap, Ordering::Relaxed);
        }
        0
    }
    /// Sets the priority of the batch's following jobs (Wwise's convolution reverb asks before
    /// adding its jobs). Batches run whole and in order at submission here, so there is no
    /// queue for a priority to reorder: the call is checked and nothing is appended.
    fn sceAcmBatchJobPriority(batch: *mut u64, priority: u64) -> i32 {
        if batch.is_null() { return ERR_INVALID_PARAMETER; }
        let _ = priority;
        0
    }
    /// An FFT job (export KovqaFbmtsM; roles per public sources): (batch descriptor, size, count,
    /// input format, input pointers, output format, output pointers, flags). GTA VI transforms
    /// its reverbs' impulse responses with it: 512 points, formats 0 -> 1, flags 1, taken as real
    /// f32 samples to the packed half-float spectra the convolver reads (`acm_fft`), unscaled.
    /// With flags 1 an input is the first half only and zeros follow it: GTA's are 256 samples
    /// apart, and what follows its last one is not audio (rig run 20261218-175022).
    /// Other formats are reported and left undone.
    fn ds_acm_batch_fft(batch: *mut u64, size: i32, count: i32, in_format: i32, inputs: *const u64, out_format: i32, outputs: *const u64, flags: u32) -> i32 {
        if batch.is_null() || inputs.is_null() || outputs.is_null() || count <= 0 || count > 1024 { return ERR_INVALID_PARAMETER; }
        let (data, used, cap) = (*batch, *batch.add(1), *batch.add(2));
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::info!("acm: FFT job: {used:#x} of {cap:#x} bytes used; size {size}, count {count}, formats {in_format} -> {out_format}, flags {flags:#x}; first input {:#x}, output {:#x}", *inputs, *outputs);
        }
        if (in_format, out_format) != (0, 1) || !(64..=8192).contains(&size) || !(size as u32).is_power_of_two() {
            crate::hle::stub_log("acm: FFT job of an unknown form left undone", size as i64);
            return 0;
        }
        let n = count as u64;
        let bytes = 8 * (4 + 2 * n);
        if used + bytes > cap {
            crate::hle::stub_log("acm: no room for an FFT job in its batch", bytes as i64);
            return ERR_BUFFER_FULL;
        }
        let rec = ::platform::guestspace::host(((data + used)) as u64) as *mut u64;
        *rec = OP_DS_FFT;
        *rec.add(1) = bytes;
        let samples = if flags & 1 != 0 { size / 2 } else { size };
        *rec.add(2) = size as u64 | (samples as u64) << 32;
        *rec.add(3) = n;
        std::ptr::copy_nonoverlapping(inputs, rec.add(4), n as usize);
        std::ptr::copy_nonoverlapping(outputs, rec.add(4 + n as usize), n as usize);
        *batch.add(1) = used + bytes;
        note_pending(batch as u64, rec as u64, used);
        0
    }
    /// sceAcm_Panner (export LA4RCNKnFjg; SAROS, Spider-Man 2 and Wolverine import it, none
    /// called it in the logs of 2026-12-13..23): (batch descriptor, source count, sources, source
    /// mode 0..2, output mode 0..1, channel count 1..36, each source's parameters and matrix,
    /// input channels or NULL, output channels). Its arguments are checked as a builder's are,
    /// buffers 128-byte aligned; the job itself, whose parameter layout is not known here, is
    /// reported and left undone, its outputs as the title left them.
    fn ds_acm_batch_panner(batch: *mut u64, count: u32, sources: *const u64, source_mode: u32, output_mode: u32, channels: u32, params: *const u64, matrices: *const u64, inputs: *const u64, outputs: *const u64) -> i32 {
        let r = panner_check(batch, count, sources, source_mode, output_mode, channels, params, matrices, inputs, outputs);
        if r == 0 {
            crate::hle::stub_log("acm: a panner job left undone (its parameters are not known)", count as i64);
        }
        r
    }
    /// sceAcm_ConvReverb_SharedInput (export u70oWo92SYQ): appends one convolution job.
    /// (batch descriptor, convolver count, convolvers, input count, input
    /// pointers, input gains, output pointers) -- argument roles inferred from
    /// the call at eboot+0x1dfcfa1.
    fn ds_acm_batch_convolution(batch: *mut u64, n_conv: u64, conv: u64, n_in: u64, inputs: u64, gains: u64, outputs: u64) -> i32 {
        if batch.is_null() { return ERR_INVALID_PARAMETER; }
        let args = [batch as u64, n_conv, conv, n_in, inputs, gains, outputs];
        dump_job(&args);
        let (data, used, cap) = (*batch, *batch.add(1), *batch.add(2));
        if used + CONVOLVE_RECORD > cap {
            static FULL: AtomicU32 = AtomicU32::new(0);
            if FULL.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::warn!("acm: no room for a convolution job in batch {:#x}: buffer {data:#x}, {used:#x} of {cap:#x} bytes used", batch as u64);
            }
            return ERR_BUFFER_FULL;
        }
        let rec = ::platform::guestspace::host(((data + used)) as u64) as *mut u64;
        *rec = OP_DS_CONVOLVE;
        *rec.add(1) = CONVOLVE_RECORD;
        for (i, a) in args.iter().enumerate().skip(1) {
            *rec.add(1 + i) = *a;
        }
        // One set, gain and output: their values are kept in the record and the pointers made to
        // point there (words 5, 6, 7 hold the pointers, so the values follow them). The title's
        // are in its stack frame, which is gone when the batch starts (GTA VI).
        if n_in == 1 && inputs != 0 && gains != 0 && outputs != 0 {
            *rec.add(8) = 1;
            *rec.add(9) = *(::platform::guestspace::host(inputs as u64) as *const u64);
            *rec.add(10) = *(::platform::guestspace::host(gains as u64) as *const u32) as u64;
            *rec.add(11) = *(::platform::guestspace::host(outputs as u64) as *const u64);
            for k in 0..3 {
                *rec.add(5 + k) = rec.add(9 + k) as u64;
            }
        }
        *batch.add(1) = used + CONVOLVE_RECORD;
        note_pending(batch as u64, rec as u64, used);
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAcm", [sceAcmContextCreate, sceAcmContextDestroy, sceAcmBatchStartBuffers, sceAcmBatchWait, sceAcmBatchJobPriority]);
    r.func_nid("libSceAcm", "u70oWo92SYQ", "sceAcm_ConvReverb_SharedInput (convolution job builder)", ::platform::guestspace::host(ds_acm_batch_convolution as u64) as *const () as u64);
    r.func_nid("libSceAcm", "KovqaFbmtsM", "sceAcm_FFT (job builder)", ::platform::guestspace::host(ds_acm_batch_fft as u64) as *const () as u64);
    r.func_nid("libSceAcm", "LA4RCNKnFjg", "sceAcm_Panner (job builder, left undone)", ::platform::guestspace::host(ds_acm_batch_panner as u64) as *const () as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FFT and convolution records go through a batch buffer; the lists they were built from may
    /// be gone by then.
    #[test]
    fn records_keep_their_lists() {
        let mut buffer = vec![0u64; 64];
        let mut batch = [buffer.as_mut_ptr() as u64, 0, 512];
        let mut lists = [[0x11u64, 0x22, 0x33], [0x44, 0x55, 0x66]];
        assert_eq!(unsafe { ds_acm_batch_fft(batch.as_mut_ptr(), 512, 3, 0, lists[0].as_ptr(), 1, lists[1].as_ptr(), 1) }, 0);
        let mut one = [0x77u64, 1.0f32.to_bits() as u64, 0x88];
        let at = |p: &[u64; 3], i: usize| &p[i] as *const u64 as u64;
        assert_eq!(unsafe { ds_acm_batch_convolution(batch.as_mut_ptr(), 1, 0x99, 1, at(&one, 0), at(&one, 1), at(&one, 2)) }, 0);
        unsafe {
            std::ptr::write_volatile(&mut lists, [[0; 3]; 2]);
            std::ptr::write_volatile(&mut one, [0; 3]);
        }
        assert_eq!(buffer[..10], [OP_DS_FFT, 80, 512 | 256 << 32, 3, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
        let c = &buffer[10..22];
        assert_eq!((c[0], c[1], c[2], c[3], c[4]), (OP_DS_CONVOLVE, CONVOLVE_RECORD, 1, 0x99, 1));
        let v = |p: u64| unsafe { *(::platform::guestspace::host(p as u64) as *const u64) };
        assert_eq!((v(c[5]), v(c[6]), v(c[7]), batch[1]), (0x77, 0x3F80_0000, 0x88, 80 + CONVOLVE_RECORD));
        assert_eq!(unsafe { ds_acm_batch_fft(batch.as_mut_ptr(), 512, 100, 0, at(&one, 0) as *const u64, 1, at(&one, 0) as *const u64, 1) }, ERR_BUFFER_FULL);
    }

    /// A start of no buffers runs the jobs built before it, once; they are then skipped in a
    /// batch that holds them.
    #[test]
    fn a_start_of_no_buffers_runs_the_jobs_built() {
        let mut buffer = vec![0u64; 64];
        let mut batch = [buffer.as_mut_ptr() as u64, 0, 512];
        // (Over memory that is not the title's: the job itself is left undone.)
        let list = [0x11u64];
        unsafe {
            assert_eq!(ds_acm_batch_fft(batch.as_mut_ptr(), 512, 1, 0, list.as_ptr(), 1, list.as_ptr(), 1), 0);
            assert_eq!(buffer[0], OP_DS_FFT);
            run_pending([batch.as_ptr() as u64].as_ptr());
            assert_eq!(buffer[0], OP_DS_DONE);
            assert!(PENDING.take().is_empty());
            assert_eq!(run_buffer(batch.as_ptr()), Ok(()));
            // Another batch started: the job is neither run nor kept.
            batch[1] = 0;
            assert_eq!(ds_acm_batch_fft(batch.as_mut_ptr(), 512, 1, 0, list.as_ptr(), 1, list.as_ptr(), 1), 0);
            run_pending([0x1234u64].as_ptr());
            assert_eq!(buffer[0], OP_DS_FFT);
            assert!(PENDING.take().is_empty());
        }
    }

    #[test]
    fn impulse_has_a_flat_spectrum() {
        let mut x = vec![0f32; 512];
        x[0] = 0.5;
        let mut out = vec![0u16; 512];
        assert_eq!(fft_packed(&x, &mut out), (0.5, 0.5));
        // Bin 0 holds DC and Nyquist, every other bin 0.5 + 0i.
        assert_eq!((half(out[0]), half(out[1])), (0.5, 0.5));
        assert!(out[2..].chunks(2).all(|c| half(c[0]) == 0.5 && half(c[1]).abs() < 1e-6));
    }

    #[test]
    fn a_panner_job_checks_its_lists_and_their_alignment() {
        #[repr(align(128))]
        struct A([u64; 16]);
        let (src, par, mat, out) = (A([0; 16]), A([0; 16]), A([0; 16]), A([0; 16]));
        let at = |a: &A| a.0.as_ptr() as u64;
        let mut batch = [0u64; 3];
        let sources = A([at(&src); 16]);
        let params = A([at(&par); 16]);
        let matrices = A([at(&mat); 16]);
        let outputs = A([at(&out); 16]);
        let batch = batch.as_mut_ptr();
        let check = |count, channels, outputs: *const u64| unsafe { panner_check(batch, count, sources.0.as_ptr(), 0, 0, channels, params.0.as_ptr(), matrices.0.as_ptr(), std::ptr::null(), outputs) };
        assert_eq!(check(2, 2, outputs.0.as_ptr()), 0);
        assert_eq!(check(0, 2, outputs.0.as_ptr()), ERR_INVALID_PARAMETER);
        assert_eq!(check(2, 37, outputs.0.as_ptr()), ERR_INVALID_PARAMETER);
        let odd = A([at(&out) + 8; 16]);
        assert_eq!(check(2, 2, odd.0.as_ptr()), ERR_ALIGNMENT);
        let none = A([0; 16]);
        assert_eq!(check(2, 2, none.0.as_ptr()), ERR_INVALID_PARAMETER);
    }
}
