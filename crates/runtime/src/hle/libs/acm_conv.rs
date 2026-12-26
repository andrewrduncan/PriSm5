//! The convolution reverb job of libSceAcm (`NCA::ACMConvolver1`), computed
//! on the CPU at its submission (FINDINGS.md 2026-10-23: the structures, from
//! the title's reverb module around eboot+0x1dfa640 / 0x1dfc350 and its data).
//!
//! The title accumulates 1024 samples of each reverb send (the convolver's
//! dry buffers) and submits one job per full block; during the next block it
//! plays the output buffers. The impulse response comes per output channel
//! as P partitions, each the packed 2048-point spectrum (`acm_fft`) of 1024
//! samples followed by 1024 zeros, in half floats, with a per-partition
//! byte size (shorter partitions keep only their low bins) and a gain per
//! partition (the title fades the tail with it). So the output is the
//! uniformly partitioned convolution (overlap-save) of the input with the
//! impulse response, times the job's gain. The DSP's own state buffers (a
//! spectrum history per input) are not used: the history is kept here in
//! f32; the title only clears them at a reset, which a marker word in the
//! first one shows.
//!
//! Other titles use other sizes: GTA VI's blocks are 256 samples (512-point spectra), its set has
//! no partition gains (a null pointer: all 1).
//!
//! An output is one block, from its buffer's first sample, whatever the size. The title whose
//! module is described above makes its buffers 4 samples longer, but reads from the first one
//! (eboot+0x1dfc670) and puts the samples a resampler needs before it there itself (+0x1dfc833).
//! Others have exactly a block: Wolverine (1024 samples: eboot+0x18f30, read at +0x19380) and
//! GTA VI (eboot+0x838ee80, +0x838f370, read at +0x78a123). 4 samples more, as this once wrote,
//! overwrite the header of the heap block behind: both then crashed in their heap's free, now and
//! then. GTA's state buffers are cleared at each set-up, so the marker works there.
//!
//! Layouts (offsets in bytes):
//! - convolver: u32 block, u32 partitions (its capacity: 248 where seen,
//!   impulse responses of up to that many), u32 inputs, u32 ?, u64 0,
//!   +0x18 list of {u64 state buffer, u64 0} per input, +0x20 list of dry
//!   buffers (block f32) per input.
//! - impulse response set: u32 block, u32 partitions (135 where seen),
//!   u32 channels, u32 ?,
//!   +0x10 partition gains (partitions f32), +0x18 list of {u64 spectra
//!   (partitions x 2048 f16), u64 sizes (partitions x 2 u16: bytes)} per
//!   channel.
//! - output: u32 block, u32 channels, +8 list of state buffers (block f32),
//!   +0x10 list of output buffers (block f32).

use super::acm_fft::{C, fft, half};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Written into the first state buffer after each job: missing at the next
/// one when the title reset the reverb.
const MARKER: u64 = 0x5245_5642_4453_4143; // "CASDBVER"

struct State {
    /// Samples a block.
    block: usize,
    parts: usize,
    channels: usize,
    /// Per input: the last block, and the spectra of the last `parts`
    /// frames (ring, newest at `pos`).
    prev: Vec<Vec<f32>>,
    hist: Vec<Vec<Vec<C>>>,
    pos: usize,
    /// Per input: whether the last block was all zeros, and per ring slot
    /// whether its frame was (its spectrum is zero: skipped, not stored).
    prev_zero: Vec<bool>,
    zero: Vec<Vec<bool>>,
    /// The job count when last used (states of convolvers the title no
    /// longer submits are dropped).
    used: u64,
}

impl State {
    fn new(block: usize, parts: usize, channels: usize, inputs: usize) -> State {
        State {
            block,
            parts,
            channels,
            prev: vec![vec![0.0; block]; inputs],
            hist: vec![vec![vec![C::default(); block]; parts]; inputs],
            pos: 0,
            prev_zero: vec![true; inputs],
            zero: vec![vec![true; parts]; inputs],
            used: 0,
        }
    }

    /// As new, in the memory it has (a history slot marked zero is not read).
    fn clear(&mut self) {
        self.prev.iter_mut().for_each(|p| p.fill(0.0));
        self.prev_zero.fill(true);
        self.zero.iter_mut().for_each(|z| z.fill(true));
        self.pos = 0;
    }
}

static STATES: Mutex<Option<HashMap<u64, State>>> = Mutex::new(None);
const MIN_BLOCK: usize = 64;
const MAX_BLOCK: usize = 4096;
/// [jobs computed, jobs refused, resets seen, ns computing, jobs whose
/// outputs were silent without computing, ns of the longest job]
pub static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Levels (diagnostics): dry sum of squares and samples, wet sum of squares
/// and samples, wet peak, non-finite wet samples replaced by 0.
static LEVELS: Mutex<[f64; 6]> = Mutex::new([0.0; 6]);

fn half_table() -> &'static [f32] {
    static T: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    T.get_or_init(|| (0..=u16::MAX).map(half).collect())
}

/// Whether [a, a + n) is mapped guest memory, from what `mem::readable` keeps, and drops as
/// mappings change. (`guest_readable` takes the memory map's lock each time: a job
/// asks about 15 times on the title's audio thread, and GTA VI setting up nine reverbs at once
/// waited long enough for the sound to run dry: a mapping change holds it for up to 68 ms.)
pub(super) fn readable(a: u64, n: u64) -> bool {
    a >= 0x10000 && a.checked_add(n).is_some() && crate::mem::readable(a, n)
}

unsafe fn rd64(a: u64) -> u64 {
    unsafe { (::platform::guestspace::host(a as u64) as *const u64).read_unaligned() }
}

unsafe fn rd32(a: u64) -> u32 {
    unsafe { (::platform::guestspace::host(a as u64) as *const u32).read_unaligned() }
}

/// Computes one job: convolver `conv`, impulse response set `irs`, gain
/// `gain`, output `out`. Err: a structure this does not handle (the job is
/// left undone).
pub fn run(conv: u64, irs: u64, gain: f32, out: u64) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let r = unsafe { run_inner(conv, irs, gain, out) };
    STATS[if r.is_ok() { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    let ns = t0.elapsed().as_nanos() as u64;
    STATS[3].fetch_add(ns, Ordering::Relaxed);
    STATS[5].fetch_max(ns, Ordering::Relaxed);
    r
}

unsafe fn run_inner(conv: u64, irs: u64, gain: f32, out: u64) -> Result<(), String> {
    if !readable(conv, 0x28) || !readable(irs, 0x20) || !readable(out, 0x18) {
        return Err("structures not readable".into());
    }
    let (block, parts, inputs) = unsafe { (rd32(conv) as usize, rd32(conv + 4) as usize, rd32(conv + 8) as usize) };
    let (iblock, iparts, channels) = unsafe { (rd32(irs) as usize, rd32(irs + 4) as usize, rd32(irs + 8) as usize) };
    let (oblock, ochannels) = unsafe { (rd32(out) as usize, rd32(out + 4) as usize) };
    if !block.is_power_of_two() || !(MIN_BLOCK..=MAX_BLOCK).contains(&block) || iblock != block || oblock != block {
        return Err(format!("block sizes {block}/{iblock}/{oblock}"));
    }
    if parts == 0 || parts > 4096 || iparts == 0 || iparts > parts || inputs == 0 || inputs > 8 || channels == 0 || channels > 16 || ochannels < channels {
        return Err(format!("partitions {parts}/{iparts}, inputs {inputs}, channels {channels}/{ochannels}"));
    }
    let (state_list, dry_list) = unsafe { (rd64(conv + 0x18), rd64(conv + 0x20)) };
    let (gains_at, ch_list) = unsafe { (rd64(irs + 0x10), rd64(irs + 0x18)) };
    let (_ostate_list, out_list) = unsafe { (rd64(out + 8), rd64(out + 0x10)) };
    if !readable(state_list, 16 * inputs as u64) || !readable(dry_list, 8 * inputs as u64) || (gains_at != 0 && !readable(gains_at, 4 * iparts as u64)) || !readable(ch_list, 8 * channels as u64) || !readable(out_list, 8 * channels as u64) {
        return Err("lists not readable".into());
    }
    let ones: Vec<f32> = if gains_at == 0 { vec![1.0; iparts] } else { Vec::new() };
    let pgain: &[f32] = if gains_at == 0 { &ones } else { unsafe { std::slice::from_raw_parts(::platform::guestspace::host(gains_at as u64) as *const f32, iparts) } };
    // (No partition sizes, a null pointer: every partition whole.)
    let full = std::cell::OnceCell::new();
    // Per channel: the impulse response (spectra, partition sizes), output.
    let mut ir = Vec::with_capacity(channels);
    let mut outs = Vec::with_capacity(channels);
    for c in 0..channels {
        let pair = unsafe { rd64(ch_list + 8 * c as u64) };
        if !readable(pair, 16) {
            return Err(format!("channel {c} not readable"));
        }
        let (spec_at, sizes_at) = unsafe { (rd64(pair), rd64(pair + 8)) };
        let ob = unsafe { rd64(out_list + 8 * c as u64) };
        let bad = [
            ("spectra", !readable(spec_at, (4 * block * iparts) as u64)),
            ("partition sizes", sizes_at != 0 && !readable(sizes_at, 4 * iparts as u64)),
            ("output", !readable(ob, 4 * block as u64)),
        ];
        if let Some((what, _)) = bad.iter().find(|b| b.1) {
            return Err(format!("channel {c}'s {what} not readable (pair {pair:#x}: spectra {spec_at:#x}, sizes {sizes_at:#x}; output {ob:#x}; {iparts} partitions of {block})"));
        }
        let sizes: &[u16] = if sizes_at == 0 { full.get_or_init(|| vec![(4 * block) as u16; 2 * iparts]) } else { unsafe { std::slice::from_raw_parts(::platform::guestspace::host(sizes_at as u64) as *const u16, 2 * iparts) } };
        ir.push(unsafe { (std::slice::from_raw_parts(::platform::guestspace::host(spec_at as u64) as *const u16, 2 * block * iparts), sizes) });
        outs.push(unsafe { std::slice::from_raw_parts_mut(::platform::guestspace::host(ob as u64) as *mut f32, block) });
    }
    let mut dry = Vec::with_capacity(inputs);
    for i in 0..inputs {
        let d = unsafe { rd64(dry_list + 8 * i as u64) };
        if !readable(d, 4 * block as u64) {
            return Err(format!("dry buffer {i} not readable"));
        }
        dry.push(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(d as u64) as *const f32, block) });
    }
    // The state buffer of input 0 (the title clears it at a reset).
    // (Without one there is no reset to see: the history is kept.)
    let state_pair = unsafe { rd64(state_list) };
    let marker_at = if readable(state_pair, 8) { unsafe { rd64(state_pair) } } else { 0 };
    let reset = readable(marker_at, 8) && unsafe { rd64(marker_at) } != MARKER;
    // The convolver's state, out of the map while it is computed (the
    // title's job workers submit the convolvers' jobs concurrently).
    let job = STATS[0].load(Ordering::Relaxed) + STATS[1].load(Ordering::Relaxed);
    let mut st = {
        let mut g = STATES.lock();
        let states = g.get_or_insert_with(HashMap::new);
        if job % 1024 == 0 {
            states.retain(|_, s| s.used + 8192 > job);
        }
        states.remove(&conv)
    };
    match &mut st {
        Some(s) if s.block == block && s.parts == parts && s.channels == channels && s.prev.len() == inputs => {
            if reset {
                if STATS[2].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("acm: convolver {conv:#x} set up again by the title: its history starts silent");
                }
                s.clear();
            }
        }
        _ => {
            crate::info!("acm: convolver {conv:#x}: {inputs} input(s), {channels} channel(s), impulse responses of {iparts} of its {parts} partitions of {block}; first channel's partition sizes {:x?}, largest value of the first partition {:.4}",
                &ir[0].1[..ir[0].1.len().min(8)], ir[0].0[..2 * block].iter().fold(0f32, |m, &v| m.max(half(v).abs())));
            st = Some(State::new(block, parts, channels, inputs));
        }
    }
    let mut st = st.unwrap();
    st.used = job;
    let mut lv = [0f64; 6];
    process(&mut st, &dry, &ir, pgain, gain, &mut outs, &mut lv);
    if readable(marker_at, 8) {
        unsafe { (::platform::guestspace::host(marker_at as u64) as *mut u64).write_unaligned(MARKER) };
    }
    STATES.lock().get_or_insert_with(HashMap::new).insert(conv, st);
    let mut l = LEVELS.lock();
    for k in [0, 1, 2, 3, 5] {
        l[k] += lv[k];
    }
    l[4] = l[4].max(lv[4]);
    Ok(())
}

/// One block: the inputs' `dry` samples in, each channel's output buffer
/// (`out`, one block) from its impulse response `ir` (packed half-float spectra of 2048 values per
/// partition, sizes in bytes per partition), partition gains `pgain` and
/// gain. `lv`: levels (`LEVELS`).
fn process(st: &mut State, dry: &[&[f32]], ir: &[(&[u16], &[u16])], pgain: &[f32], gain: f32, out: &mut [&mut [f32]], lv: &mut [f64; 6]) {
    let block = st.block;
    let fft = fft(2 * block);
    let parts = st.parts;
    // The inputs' new frames.
    st.pos = (st.pos + 1) % parts;
    let mut frame = vec![0f32; 2 * block];
    for (i, cur) in dry.iter().enumerate() {
        let energy = cur.iter().map(|&v| v as f64 * v as f64).sum::<f64>();
        lv[0] += energy;
        lv[1] += block as f64;
        // (Reverb sends are often silent: a frame of zeros has a zero
        // spectrum, so its partitions' products are skipped.)
        let cur_zero = energy == 0.0 && cur.iter().all(|&v| v == 0.0);
        let pos = st.pos;
        st.zero[i][pos] = cur_zero && st.prev_zero[i];
        if !st.zero[i][pos] {
            frame[..block].copy_from_slice(&st.prev[i]);
            frame[block..].copy_from_slice(cur);
            fft.forward(&frame, &mut st.hist[i][pos]);
        }
        st.prev[i].copy_from_slice(cur);
        st.prev_zero[i] = cur_zero;
    }
    // Each channel: the sum over partitions of the history times the
    // impulse response's partition (partition by partition, every channel
    // from the same history spectrum).
    let mut acc = vec![vec![C::default(); block]; ir.len()];
    let mut summed = vec![false; ir.len()];
    for (p, &pg) in pgain.iter().enumerate() {
        let slot = (st.pos + parts - p) % parts;
        if pg == 0.0 || !pg.is_finite() || st.zero.iter().all(|z| z[slot]) {
            continue;
        }
        for (c, &(spec, sizes)) in ir.iter().enumerate() {
            let bins = ((sizes[2 * p] as usize) / 4).min(block);
            if bins == 0 {
                continue;
            }
            let h = &spec[2 * block * p..2 * block * p + 2 * bins];
            for (x, z) in st.hist.iter().zip(&st.zero) {
                if !z[slot] {
                    mac(&mut acc[c], &x[slot], h, pg);
                    summed[c] = true;
                }
            }
        }
    }
    if !summed.contains(&true) {
        STATS[4].fetch_add(1, Ordering::Relaxed);
    }
    let mut y = vec![0f32; 2 * block];
    let mut scratch = vec![C::default(); block];
    for (c, o) in out.iter_mut().enumerate() {
        if summed[c] {
            fft.inverse(&acc[c], &mut y, &mut scratch);
        } else {
            y.fill(0.0);
        }
        debug_assert_eq!(o.len(), block);
        for k in 0..block {
            let v = y[block + k] * gain;
            if v.is_finite() {
                o[k] = v;
                lv[2] += v as f64 * v as f64;
                lv[4] = lv[4].max(v.abs() as f64);
            } else {
                o[k] = 0.0;
                lv[5] += 1.0;
            }
        }
        lv[3] += block as f64;
    }
}

/// acc += pg * x h over the bins of `h` (half floats, re and im), bin 0
/// holding two real products (DC, Nyquist).
fn mac(acc: &mut [C], x: &[C], h: &[u16], pg: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *AVX.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            return unsafe { mac_avx(acc, x, h, pg) };
        }
    }
    mac_scalar(acc, x, h, pg, 0)
}

/// `mac` from bin `from` on.
fn mac_scalar(acc: &mut [C], x: &[C], h: &[u16], pg: f32, from: usize) {
    let t = half_table();
    if from == 0 {
        acc[0].re += x[0].re * t[h[0] as usize] * pg;
        acc[0].im += x[0].im * t[h[1] as usize] * pg;
    }
    for k in from.max(1)..h.len() / 2 {
        let (hr, hi) = (t[h[2 * k] as usize] * pg, t[h[2 * k + 1] as usize] * pg);
        let a = x[k];
        acc[k].re += a.re * hr - a.im * hi;
        acc[k].im += a.re * hi + a.im * hr;
    }
}

/// `mac` four bins at a time (F16C conversion, FMA).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mac_avx(acc: &mut [C], x: &[C], h: &[u16], pg: f32) {
    use std::arch::x86_64::*;
    let bins = h.len() / 2;
    let n4 = bins / 4 * 4;
    let a0 = acc[0];
    let (ap, xp, hp) = (acc.as_mut_ptr() as *mut f32, x.as_ptr() as *const f32, h.as_ptr());
    let pgv = _mm256_set1_ps(pg);
    let mut k = 0;
    while k < n4 {
        unsafe {
            // Four complex bins: h as [re0 im0 re1 im1 ..], x likewise.
            let hv = _mm256_cvtph_ps(_mm_loadu_si128(hp.add(2 * k) as *const __m128i));
            let xv = _mm256_loadu_ps(xp.add(2 * k));
            let t = _mm256_mul_ps(_mm256_permute_ps::<0b10_11_00_01>(xv), _mm256_movehdup_ps(hv));
            // Even lanes x.re h.re - x.im h.im, odd lanes x.im h.re + x.re h.im.
            let prod = _mm256_fmaddsub_ps(xv, _mm256_moveldup_ps(hv), t);
            _mm256_storeu_ps(ap.add(2 * k), _mm256_fmadd_ps(prod, pgv, _mm256_loadu_ps(ap.add(2 * k))));
        }
        k += 4;
    }
    // Bin 0 again as its two real products, then the bins after the last four.
    let t = half_table();
    acc[0] = C { re: a0.re + x[0].re * t[h[0] as usize] * pg, im: a0.im + x[0].im * t[h[1] as usize] * pg };
    mac_scalar(acc, x, h, pg, n4.max(1));
}

/// One status line ("" before any job).
pub fn status() -> String {
    let n = |i: usize| STATS[i].load(Ordering::Relaxed);
    if n(0) + n(1) == 0 {
        return String::new();
    }
    let l = *LEVELS.lock();
    let rms = |s: f64, n: f64| (s / n.max(1.0)).sqrt();
    let jobs = format!(
        "    acm: {} convolution jobs computed ({} silent, {} refused, {} resets), {:.0} us each, at most {:.0}; dry rms {:.4}, wet rms {:.4} (peak {:.3}, {} non-finite replaced)\n",
        n(0),
        n(4),
        n(1),
        n(2),
        n(3) as f64 / 1e3 / (n(0) + n(1)).max(1) as f64,
        n(5) as f64 / 1e3,
        rms(l[0], l[1]),
        rms(l[2], l[3]),
        l[4],
        l[5]
    );
    super::acm::wait_line() + &jobs
}

#[cfg(test)]
mod tests {
    use super::super::acm_fft::{Fft, to_half};
    use super::*;

    const BLOCK: usize = 1024;
    const N: usize = 2 * BLOCK;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % 20001) as f32 / 10000.0 - 1.0
            })
            .collect()
    }

    /// A job as a title submits it writes its output's one block and nothing behind it: titles
    /// make the buffer exactly that long, and their heap's next header follows.
    #[test]
    fn a_job_writes_nothing_behind_its_output() {
        crate::mem::reserve_guest_range().unwrap();
        for block in [256usize, 1024] {
            let at = {
                let mut m = crate::mem::MEM.lock();
                let at = m.find_free(crate::mem::MMAP_BASE, 0x10_0000, crate::mem::PAGE, crate::mem::TITLE_END).unwrap();
                m.map(at, 0x10_0000, crate::mem::VmaKind::Internal, 3, 0, 0, "reverb output test").unwrap();
                at
            };
            let bytes = 4 * block as u64;
            // (The structures, then the buffers, each on a page of its own.)
            let (conv, irs, out, pair, lists) = (at, at + 0x100, at + 0x200, at + 0x300, at + 0x400);
            let (spectra, dry, output) = (at + 0x10000, at + 0x20000, at + 0x30000);
            let w32 = |a: u64, v: u32| unsafe { (::platform::guestspace::host(a as u64) as *mut u32).write_unaligned(v) };
            let w64 = |a: u64, v: u64| unsafe { (::platform::guestspace::host(a as u64) as *mut u64).write_unaligned(v) };
            for (s, third) in [(conv, 1), (irs, 1)] {
                w32(s, block as u32);
                w32(s + 4, 1);
                w32(s + 8, third);
            }
            w64(conv + 0x18, lists);
            w64(conv + 0x20, lists + 0x20);
            w64(lists + 0x20, dry);
            w64(irs + 0x18, lists + 0x30);
            w64(lists + 0x30, pair);
            w64(pair, spectra);
            w32(out, block as u32);
            w32(out + 4, 1);
            w64(out + 0x10, lists + 0x40);
            w64(lists + 0x40, output);
            for (i, v) in noise(2 * block, 5).iter().enumerate() {
                unsafe { (::platform::guestspace::host(spectra as u64) as *mut u16).add(i).write(to_half(*v)) };
            }
            for (i, v) in noise(block, 9).iter().enumerate() {
                unsafe { (::platform::guestspace::host(dry as u64) as *mut f32).add(i).write(*v) };
            }
            const GUARD: u32 = 0xDEAD_BEEF;
            for k in 0..16 {
                w32(output + bytes + 4 * k, GUARD);
            }
            for _ in 0..2 {
                run(conv, irs, 1.0, out).unwrap();
            }
            let o = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(output as u64) as *const u32, block + 16) };
            assert!(o[..block].iter().any(|&v| v != 0), "the block is written ({block} samples)");
            assert!(o[block..].iter().all(|&v| v == GUARD), "written behind an output of {block} samples: {:x?}", &o[block..]);
        }
    }

    /// A state set up again in place gives what a new one gives.
    #[test]
    fn a_cleared_state_is_as_new() {
        for block in [256, 1024] {
            let (parts, pgain) = (3usize, [1.0f32, 0.5, 0.25]);
            let spectra: Vec<u16> = noise(2 * block * parts, 3).iter().map(|&v| to_half(v)).collect();
            let sizes = vec![4 * block as u16; 2 * parts];
            let play = |st: &mut State, seed: u64| -> Vec<f32> {
                (0..5)
                    .flat_map(|b| {
                        let input = noise(block, seed + b);
                        let mut buf = vec![0f32; block];
                        process(st, &[&input], &[(&spectra[..], &sizes[..])], &pgain, 0.5, &mut [&mut buf[..]], &mut [0.0; 6]);
                        buf
                    })
                    .collect()
            };
            let mut used = State::new(block, parts, 1, 1);
            play(&mut used, 100);
            used.clear();
            let (again, new) = (play(&mut used, 7), play(&mut State::new(block, parts, 1, 1), 7));
            assert!(new.iter().any(|&v| v != 0.0) && again == new);
        }
    }

    /// Several blocks through `process` against the direct convolution of
    /// the same (half-float rounded) impulse response, partition gains and
    /// gain included: checks the overlap-save arrangement, the partitions'
    /// order in the history and the packed bin 0.
    #[test]
    fn matches_direct_convolution() {
        for block in [256, 1024] {
            check_direct(block);
        }
    }

    fn check_direct(block: usize) {
        let (parts, iparts, channels, blocks) = (6usize, 4usize, 2usize, 16usize);
        let fft = Fft::new(2 * block);
        let pgain = [1.0f32, 0.5, 0.0, 0.25];
        let gain = 0.75f32;
        let mut spectra = vec![vec![0u16; 2 * block * iparts]; channels];
        let sizes = vec![4 * block as u16; 2 * iparts];
        // The impulse responses as the half-float spectra give them back.
        let mut h = vec![vec![0f64; block * iparts]; channels];
        for c in 0..channels {
            let taps = noise(block * iparts, 7 + c as u64);
            for p in 0..iparts {
                let mut frame = vec![0f32; 2 * block];
                for k in 0..block {
                    frame[k] = taps[p * block + k] * 0.01;
                }
                let mut spec = vec![C::default(); block];
                fft.forward(&frame, &mut spec);
                for k in 0..block {
                    spectra[c][2 * block * p + 2 * k] = to_half(spec[k].re);
                    spectra[c][2 * block * p + 2 * k + 1] = to_half(spec[k].im);
                }
                let back: Vec<C> = (0..block).map(|k| C { re: half(spectra[c][2 * block * p + 2 * k]), im: half(spectra[c][2 * block * p + 2 * k + 1]) }).collect();
                let mut t = vec![0f32; 2 * block];
                let mut scratch = vec![C::default(); block];
                fft.inverse(&back, &mut t, &mut scratch);
                for k in 0..block {
                    h[c][p * block + k] = t[k] as f64 * pgain[p] as f64;
                }
            }
        }
        // Sound, a silent stretch longer than the response (its tail ends,
        // then whole jobs are silent), sound again.
        let mut input = noise(block * blocks, 3);
        input[3 * block + 100..10 * block].fill(0.0);
        let mut st = State::new(block, parts, channels, 1);
        let mut got = vec![Vec::new(); channels];
        for b in 0..blocks {
            let dry = [&input[b * block..(b + 1) * block]];
            let ir: Vec<(&[u16], &[u16])> = spectra.iter().map(|s| (&s[..], &sizes[..])).collect();
            let mut bufs = vec![vec![0f32; block]; channels];
            let mut outs: Vec<&mut [f32]> = bufs.iter_mut().map(|v| &mut v[..]).collect();
            let mut lv = [0f64; 6];
            process(&mut st, &dry, &ir, &pgain, gain, &mut outs, &mut lv);
            for c in 0..channels {
                got[c].extend_from_slice(&bufs[c]);
            }
        }
        for c in 0..channels {
            let mut worst = 0f64;
            for n in 0..input.len() {
                let mut y = 0f64;
                for (k, &hk) in h[c].iter().enumerate().take(n + 1) {
                    y += hk * input[n - k] as f64;
                }
                worst = worst.max((got[c][n] as f64 - gain as f64 * y).abs());
            }
            assert!(worst < 1e-3, "channel {c}: worst difference {worst}");
        }
    }

    /// Cost of one job at the gate's largest shape (4 channels, 183 of 248
    /// partitions): `cargo test --release bench_process -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_process() {
        let (parts, iparts, channels) = (248usize, 183usize, 4usize);
        let spectra: Vec<Vec<u16>> = (0..channels).map(|c| noise(2048 * iparts, 11 + c as u64).iter().map(|&v| to_half(v * 0.01)).collect()).collect();
        let sizes = vec![0x1000u16; 2 * iparts];
        let pgain = vec![1.0f32; iparts];
        let input = noise(BLOCK, 4);
        let mut st = State::new(BLOCK, parts, channels, 1);
        let ir: Vec<(&[u16], &[u16])> = spectra.iter().map(|s| (&s[..], &sizes[..])).collect();
        let mut bufs = vec![vec![0f32; BLOCK]; channels];
        let mut lv = [0f64; 6];
        let fft = Fft::new(N);
        let t = std::time::Instant::now();
        let mut spec = vec![C::default(); BLOCK];
        let mut y = vec![0f32; N];
        let mut scratch = vec![C::default(); BLOCK];
        let frame = noise(N, 6);
        for _ in 0..1000 {
            fft.forward(&frame, &mut spec);
            fft.inverse(&spec, &mut y, &mut scratch);
        }
        assert!(y[0].is_finite());
        println!("forward + inverse FFT: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / 1000.0);
        let t = std::time::Instant::now();
        for _ in 0..200 {
            let mut outs: Vec<&mut [f32]> = bufs.iter_mut().map(|v| &mut v[..]).collect();
            process(&mut st, &[&input], &ir, &pgain, 1.0, &mut outs, &mut lv);
        }
        println!("process ({channels} channels, {iparts} partitions): {:.0} us per job", t.elapsed().as_secs_f64() * 1e6 / 200.0);
    }

    /// GTA VI's reverbs: 9 convolvers of one channel, 350 partitions of 256, in turn (so each
    /// finds the caches as the others left them).
    #[test]
    #[ignore]
    fn bench_small_blocks() {
        let (block, parts) = (256usize, 350usize);
        let spectra: Vec<Vec<u16>> = (0..9).map(|c| noise(2 * block * parts, 11 + c as u64).iter().map(|&v| to_half(v * 0.01)).collect()).collect();
        let sizes = vec![(4 * block) as u16; 2 * parts];
        let pgain = vec![1.0f32; parts];
        let input = noise(block, 4);
        let mut states: Vec<State> = (0..9).map(|_| State::new(block, parts, 1, 1)).collect();
        let mut buf = vec![0f32; block];
        let mut lv = [0f64; 6];
        let mut run = |n: usize| {
            let t = std::time::Instant::now();
            for _ in 0..n {
                for (st, s) in states.iter_mut().zip(&spectra) {
                    process(st, &[&input], &[(&s[..], &sizes[..])], &pgain, 1.0, &mut [&mut buf[..]], &mut lv);
                }
            }
            t.elapsed().as_secs_f64() * 1e6 / (9 * n) as f64
        };
        run(parts);
        println!("GTA's size: {:.1} us per job", run(400));
    }

    #[test]
    fn mac_paths_agree() {
        let x: Vec<C> = noise(2 * BLOCK, 5).chunks(2).map(|p| C { re: p[0], im: p[1] }).collect();
        let h: Vec<u16> = noise(2 * BLOCK, 9).iter().map(|&v| to_half(v)).collect();
        for bins in [1usize, 3, 4, 5, 511, 1024] {
            let mut a = vec![C { re: 0.5, im: -0.25 }; BLOCK];
            let mut b = a.clone();
            mac(&mut a, &x, &h[..2 * bins], 0.7);
            mac_scalar(&mut b, &x, &h[..2 * bins], 0.7, 0);
            for k in 0..BLOCK {
                assert!((a[k].re - b[k].re).abs() < 1e-5 && (a[k].im - b[k].im).abs() < 1e-5, "bins {bins}, bin {k}: {:?} {:?}", a[k], b[k]);
            }
        }
    }
}
