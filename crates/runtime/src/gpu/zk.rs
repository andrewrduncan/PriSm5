//! Zero-known guest pages: a zero fill's stores into guest memory left out where guest memory
//! already holds zeros (FINDINGS.md 2026-11-15 evening).
//!
//! The title clears render-target pool memory with fill kernels every frame. Each such fill is
//! recorded as a fill of front end 2's mirror (video memory: ~6 us for 15 MiB) and a store of
//! the same zeros into guest memory across PCIe (~1.47 ms for 15 MiB, ~10.7 GB/s: ~14 MiB a
//! frame in the 1-1 walk, ~85 MiB at the title screen). In a walk all 62,235 large fills found
//! guest memory still zero from the fill before: nothing stores there between them (images
//! rendered there stay in video memory).
//!
//! A bitmap in video memory holds a bit per 4 KiB page of the span: set, guest memory's copy of
//! the page is all zeros. `rdna::kernels::zero_store` stores the pages of a fill whose bit is
//! clear and sets the bits of the pages it covers whole. Every other writer of guest memory
//! clears the bits of the pages it stores into, in GPU order: front end 2's write-back kernel
//! (every listed page, in the kernel), held pages' releases, other in-place fills, CP writes,
//! homes' write-backs (`clear`). CPU writes and mapping changes: the pages any write-watch take
//! finds written (`cpu_written`), the pages whose mapping changed (`cpu_dirty_range`) and a
//! query of the fill's pages when it is recorded have their bits cleared before the store
//! (`record_store`); the runtime's own host writes mark their pages the same way
//! (`cpu_dirty_range`). The bits are set only for fills `eligible` accepts, and the clears are
//! recorded only where a bit may be set (`TRACKED`).
//!
//! `tune zk` (`DS_ZK`, default 1): 0 stores every fill whole as before. `DS_ZK_AUDIT=1`
//! (diagnosis): pages left out are read and their non-zero dwords counted (status line): a
//! writer that left a bit set.

use crate::gpu::hal;
use super::resident::{MIRROR_BASE, MIRROR_END};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: u64 = 4096;
const PAGES: u64 = (MIRROR_END - MIRROR_BASE) / PAGE;
/// The bitmap's 32-bit words (a bit per page).
const WORDS: u64 = PAGES / 32;
const BITMAP_BYTES: u64 = WORDS * 4;
/// Zero stores between copies of the GPU's counters to the host.
const COUNTER_COPY_EVERY: u64 = 64;

struct Zk {
    bits: hal::Buffer,
    bits_addr: u64,
    counters: hal::Buffer,
    counters_addr: u64,
    readback: hal::Buffer,
    readback_ptr: usize,
    pipeline: hal::Pipeline,
    layout: hal::PipelineLayout,
}

static ZK: OnceLock<Option<Zk>> = OnceLock::new();

/// Bitmap words where a zero store may have set bits (a bit per word): only there do other
/// writers record clears.
static TRACKED: [AtomicU64; (WORDS / 64) as usize] = [const { AtomicU64::new(0) }; (WORDS / 64) as usize];

/// Pages the CPU wrote or whose mapping changed since a zero store last handled them (a bit
/// per page), made at first use.
static DIRTY: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

/// [zero stores recorded, bytes they covered, pages cleared before them for CPU writes, clears
/// recorded for other writers, CPU writes found by the fills' queries (pages), fills left to
/// the plain store (not eligible)].
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn dirty() -> &'static [AtomicU64] {
    DIRTY.get_or_init(|| (0..PAGES / 64).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice())
}

fn audit() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| std::env::var("DS_ZK_AUDIT").ok().as_deref() == Some("1"))
}

/// Makes the bitmap, the counters and the kernel's pipeline (front end 2's set-up, the mirror
/// made); without device addresses, none (every fill stored whole).
pub fn init() {
    ZK.get_or_init(|| match make() {
        Ok(z) => {
            crate::info!("zk: zero-known pages on (a {} KiB bitmap; `tune zk`, DS_ZK_AUDIT={})", BITMAP_BYTES >> 10, audit() as u8);
            Some(z)
        }
        Err(e) => {
            crate::warn!("zk: zero-known pages off: {e}");
            None
        }
    });
}

fn make() -> Result<Zk, String> {
    let usage = hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST | hal::BufUsage::TRANSFER_SRC;
    let (bits, _m, bits_addr) = hal::device_buffer_addressed(BITMAP_BYTES, usage)?;
    let cbytes = 4 * rdna::kernels::ZERO_STORE_COUNTERS as u64;
    let (counters, _cm, counters_addr) = hal::device_buffer_addressed(cbytes, usage)?;
    if bits_addr == 0 || counters_addr == 0 {
        return Err("no buffer device addresses".into());
    }
    let (readback, _rm, rptr) = hal::host_buffer(cbytes, hal::BufUsage::TRANSFER_DST)?;
    unsafe { std::ptr::write_bytes(rptr, 0, cbytes as usize) };
    super::resident::one_off_now(|cmd| {
        hal::Cmd::raw(cmd).fill_buffer(bits, 0, hal::WHOLE_SIZE, 0);
        hal::Cmd::raw(cmd).fill_buffer(counters, 0, hal::WHOLE_SIZE, 0);
    })?;
    let layout = hal::create_pipeline_layout(None, &[hal::PushRange { stages: hal::ShaderStages::COMPUTE, offset: 0, size: 40 }]).map_err(|e| format!("zero store {e}"))?;
    let code = rdna::kernels::zero_store();
    let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: Some(47) }).map_err(|e| format!("zero store {e}"))?;
    Ok(Zk { bits, bits_addr, counters, counters_addr, readback, readback_ptr: rptr as usize, pipeline, layout })
}

fn get() -> Option<&'static Zk> {
    ZK.get().and_then(|z| z.as_ref())
}

/// Zero stores check the bitmap (`tune zk`, made).
pub fn on() -> bool {
    super::tune::zk() && get().is_some()
}

/// The bitmap's device address for front end 2's write-back kernels (0: none; they then clear
/// nothing, and no store leaves a page out: `on` is false too).
pub fn address() -> u64 {
    get().map_or(0, |z| z.bits_addr)
}

/// Smallest zero fill whose guest stores are checked page by page (smaller ones are stored
/// whole: the store kernel and its barriers would cost more than the bytes).
pub const MIN_FILL: u64 = 256 << 10;

/// A zero fill of [base, base + len) whose guest stores may be left out where known zero: inside
/// front end 2's span, from `MIN_FILL` to 1 GiB, front end 2 on, and every MiB of it seen in such
/// a fill in an earlier flip (`seen_ready`; this call marks the MiBs it sees first).
pub fn eligible(base: u64, len: u64) -> bool {
    eligible_by(base, len, super::fe2::on()) && seen_ready(&SEEN, base, len, super::FRAMES.load(Ordering::Relaxed))
}

/// `eligible`'s size and span test, front end 2's state given. Any memory qualifies, not only
/// one title's render-target pool (until 2026-12-23 an engine allocator lookup that only Demon's
/// Souls answers kept every other game out): every writer of guest memory clears the bits it
/// stores over (module comment), the runtime's own host writes included (`backend::host_wrote`).
fn eligible_by(base: u64, len: u64, fe2_on: bool) -> bool {
    fe2_on && (MIN_FILL..=1 << 30).contains(&len) && base >= MIRROR_BASE && base.checked_add(len).is_some_and(|e| e <= MIRROR_END)
}

const MIBS: usize = ((MIRROR_END - MIRROR_BASE) >> 20) as usize;

/// Per MiB of the span: 0, never in an eligible-sized zero fill; else the flip it was first seen
/// in, plus one. Writers clear bits wherever a MiB was seen (`clear_if`), tracked or not.
static SEEN: [std::sync::atomic::AtomicU32; MIBS] = [const { std::sync::atomic::AtomicU32::new(0) }; MIBS];

/// Whether every MiB of [base, base + len) was seen in an earlier flip than `flip`; MiBs not seen
/// yet are marked now. (Why a flip: from a MiB's marking on, every writer recorded over it clears
/// its bits; one recorded on another thread before the marking may still run after a zero store
/// of the same flip, but not after one recorded a flip later. The first fill of a MiB is stored
/// whole.)
fn seen_ready(seen: &[std::sync::atomic::AtomicU32], base: u64, len: u64, flip: u64) -> bool {
    let (m0, m1) = (((base - MIRROR_BASE) >> 20) as usize, ((base + len - 1 - MIRROR_BASE) >> 20) as usize + 1);
    let now = (flip as u32).saturating_add(1);
    let mut ready = true;
    for m in &seen[m0..m1.min(seen.len())] {
        match m.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => ready = false,
            Err(at) => ready &= at < now,
        }
    }
    ready
}

/// Whether any MiB of [lo, hi) was seen in an eligible-sized zero fill (`SEEN`).
fn seen_touched(lo: u64, hi: u64) -> bool {
    let (m0, m1) = (((lo - MIRROR_BASE) >> 20) as usize, ((hi - 1 - MIRROR_BASE) >> 20) as usize + 1);
    SEEN[m0..m1.min(MIBS)].iter().any(|m| m.load(Ordering::Relaxed) != 0)
}

fn page_of(a: u64) -> u64 {
    (a - MIRROR_BASE) / PAGE
}

fn tracked(w0: u64, w1: u64) -> bool {
    (w0..w1).any(|w| TRACKED[(w / 64) as usize].load(Ordering::Relaxed) & (1 << (w % 64)) != 0)
}

/// Records into `cmd` the bitmap words over pages [p0, p1) cleared (whole words: a page beside
/// them is stored again at its next fill), then a barrier before compute work reads them.
fn record_clear_pages(cmd: hal::CmdBuffer, z: &Zk, p0: u64, p1: u64) {
    let (w0, w1) = (p0 / 32, p1.div_ceil(32));
    {
        hal::Cmd::raw(cmd).fill_buffer(z.bits, w0 * 4, (w1 - w0) * 4, 0);
        let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::COMPUTE, &[mb], &[]);
    }
}

/// Another writer stores into guest [base, base + len) at this point of `cmd` (an in-place
/// fill, a CP write, a home's write-back, a held page's release): the pages' bits cleared in
/// GPU order where a zero store may have set them.
pub fn clear(cmd: hal::CmdBuffer, base: u64, len: u64) {
    clear_if(Some(cmd), base, len);
}

/// Whether `clear` would record commands for [base, base + len).
pub fn clears(base: u64, len: u64) -> bool {
    clear_if(None, base, len)
}

fn clear_if(cmd: Option<hal::CmdBuffer>, base: u64, len: u64) -> bool {
    let Some(z) = get() else { return false };
    if len == 0 || base >= MIRROR_END || base.saturating_add(len) <= MIRROR_BASE {
        return false;
    }
    let (lo, hi) = (base.max(MIRROR_BASE), base.saturating_add(len).min(MIRROR_END));
    let (p0, p1) = (page_of(lo), page_of(hi - 1) + 1);
    // (Tracked words, and every MiB an eligible fill was seen in: a writer recorded beside the
    // first zero store of a word, before it marked the word tracked, still clears in GPU order.)
    if !tracked(p0 / 32, p1.div_ceil(32)) && !seen_touched(lo, hi) {
        return false;
    }
    if let Some(cmd) = cmd {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        record_clear_pages(cmd, z, p0, p1);
    }
    true
}

/// Pages a write-watch take found written by the CPU (`mem::take_written`): their bits cleared
/// before the next zero store over them.
pub fn cpu_written(pages: &[u64]) {
    if pages.is_empty() || get().is_none() {
        return;
    }
    let d = dirty();
    for &a in pages {
        if (MIRROR_BASE..MIRROR_END).contains(&a) {
            let p = page_of(a);
            if TRACKED[(p / 32 / 64) as usize].load(Ordering::Relaxed) & (1 << (p / 32 % 64)) != 0 {
                d[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::Relaxed);
            }
        }
    }
}

/// Guest [base, base + len)'s mapping changed (`fe2::hash_clear_range`): its pages' bits
/// cleared before the next zero store over them.
pub fn cpu_dirty_range(base: u64, len: u64) {
    if len == 0 || get().is_none() || base >= MIRROR_END || base.saturating_add(len) <= MIRROR_BASE {
        return;
    }
    let (lo, hi) = (base.max(MIRROR_BASE), base.saturating_add(len).min(MIRROR_END));
    let d = dirty();
    // (Words no zero store tracks hold no set bit: skipped.)
    let (p0, p1) = (page_of(lo), page_of(hi - 1) + 1);
    let mut w = p0 / 32;
    while w < p1.div_ceil(32) {
        if TRACKED[(w / 64) as usize].load(Ordering::Relaxed) & (1 << (w % 64)) != 0 {
            for p in (w * 32).max(p0)..((w + 1) * 32).min(p1) {
                d[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::Relaxed);
            }
        }
        w += 1;
    }
}

/// Records into `cmd` the zero store of guest [base, base + len) (eligible, 4-byte aligned),
/// guest memory's copy of `base` at device address `dst`: the bits of pages the CPU wrote
/// meanwhile cleared first, then `rdna::kernels::zero_store` between barriers. Returns the
/// pipeline it bound (the caller's bound compute state is gone); None: not recorded (the caller
/// stores the fill itself).
pub fn record_store(cmd: hal::CmdBuffer, dst: u64, base: u64, len: u64) -> Option<hal::Pipeline> {
    let z = get()?;
    if dst == 0 || base % 4 != 0 || len % 4 != 0 || len == 0 || len > 1 << 30 {
        return None;
    }
    let (p0, p1) = (page_of(base), page_of(base + len - 1) + 1);
    // (Marked tracked before the dirty pages are read: a take finding a page written from here
    // on marks it for the next store.)
    for w in p0 / 32..p1.div_ceil(32) {
        TRACKED[(w / 64) as usize].fetch_or(1 << (w % 64), Ordering::Relaxed);
    }
    // CPU writes: pages written since their last take (a query that resets nothing) and pages
    // takes found written since the last store here (`DIRTY`).
    let mut written = Vec::new();
    crate::mem::written_pages(p0 * PAGE + MIRROR_BASE, p1 * PAGE + MIRROR_BASE, &mut written)?;
    STATS[4].fetch_add(written.len() as u64, Ordering::Relaxed);
    let d = dirty();
    let mut clear_runs: Vec<(u64, u64)> = Vec::new();
    let mut add = |p: u64| match clear_runs.last_mut() {
        Some(r) if r.1 == p => r.1 = p + 1,
        Some(r) if r.1 > p => {}
        _ => clear_runs.push((p, p + 1)),
    };
    let mut wi = 0;
    for p in p0..p1 {
        let bit = 1u64 << (p % 64);
        let from_take = d[(p / 64) as usize].fetch_and(!bit, Ordering::Relaxed) & bit != 0;
        while wi < written.len() && page_of(written[wi]) < p {
            wi += 1;
        }
        let from_query = wi < written.len() && page_of(written[wi]) == p;
        if from_take || from_query {
            add(p);
        }
    }
    for &(a, b) in &clear_runs {
        STATS[2].fetch_add(b - a, Ordering::Relaxed);
        record_clear_pages(cmd, z, a, b);
    }
    let lead = base % PAGE;
    let groups = (lead + len).div_ceil(PAGE) as u32;
    let pc: Vec<u8> = [dst as u32, (dst >> 32) as u32, z.bits_addr as u32, (z.bits_addr >> 32) as u32, z.counters_addr as u32, (z.counters_addr >> 32) as u32, p0 as u32, lead as u32, len as u32, audit() as u32]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    {
        let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::SHADER_READ | hal::Access::SHADER_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::COMPUTE, &[before], &[]);
        hal::Cmd::raw(cmd).bind_pipeline(hal::BindPoint::Compute, z.pipeline);
        hal::Cmd::raw(cmd).push_constants(z.layout, hal::ShaderStages::COMPUTE, 0, &pc);
        hal::checkpoint(cmd, hal::mark::OWN, hal::mark::OWN_ZERO_STORE);
        hal::Cmd::raw(cmd).dispatch(groups, 1, 1);
        let after = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE | hal::Access::HOST_READ);
        hal::Cmd::raw(cmd).barrier(hal::Stages::COMPUTE, hal::Stages::ALL | hal::Stages::HOST, &[after], &[]);
        if STATS[0].fetch_add(1, Ordering::Relaxed) % COUNTER_COPY_EVERY == COUNTER_COPY_EVERY - 1 {
            let bytes = 4 * rdna::kernels::ZERO_STORE_COUNTERS as u64;
            hal::Cmd::raw(cmd).copy_buffer(z.counters, z.readback, &[hal::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
            hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[mb], &[]);
        }
    }
    STATS[1].fetch_add(len, Ordering::Relaxed);
    Some(z.pipeline)
}

/// A zero fill left to the plain store (not eligible).
pub fn note_plain() {
    STATS[5].fetch_add(1, Ordering::Relaxed);
}

/// Status: the zero stores, what the GPU stored and left out (as of the last counter copy),
/// the clears.
pub fn status_line() -> String {
    let Some(z) = get() else { return String::new() };
    let s: Vec<u64> = STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    if s[0] == 0 && s[5] == 0 {
        return String::new();
    }
    let g: Vec<u32> = (0..rdna::kernels::ZERO_STORE_COUNTERS as usize).map(|i| unsafe { std::ptr::read_volatile((z.readback_ptr as *const u32).add(i)) }).collect();
    let all = (g[0] as u64 + g[1] as u64).max(1);
    format!(
        "    zero-known pages (`tune zk` {}): {} zero stores of eligible fills ({} MiB), the GPU's count as of its last copy: pages stored {}, left out as zero {} ({:.1}%){}; bits cleared before stores for CPU writes or mapping changes {} pages (CPU writes the fills' queries found {}), clears recorded for other writers {}; fills stored whole as before (not eligible) {}\n",
        super::tune::zk() as u8,
        s[0],
        s[1] >> 20,
        g[0],
        g[1],
        100.0 * g[1] as f64 / all as f64,
        if audit() { format!(", audit: non-zero dwords in pages left out {}", g[2]) } else { String::new() },
        s[2],
        s[4],
        s[3],
        s[5]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn a_zero_fill_qualifies_by_size_and_span_alone() {
        assert!(eligible_by(MIRROR_BASE, MIN_FILL, true));
        assert!(eligible_by(MIRROR_END - (8 << 20), 8 << 20, true));
        assert!(!eligible_by(MIRROR_BASE, MIN_FILL, false), "front end 2 off");
        assert!(!eligible_by(MIRROR_BASE, MIN_FILL - 4, true), "too small");
        assert!(!eligible_by(MIRROR_BASE, (1 << 30) + 4, true), "too large");
        assert!(!eligible_by(MIRROR_BASE - 4096, MIN_FILL, true), "starts before the span");
        assert!(!eligible_by(MIRROR_END - 4096, MIN_FILL, true), "ends after the span");
        assert!(!eligible_by(u64::MAX - 4096, MIN_FILL, true), "wraps");
    }

    #[test]
    fn a_mib_is_ready_from_the_flip_after_it_was_first_seen() {
        let seen: Vec<AtomicU32> = (0..8).map(|_| AtomicU32::new(0)).collect();
        let base = MIRROR_BASE + (2 << 20);
        assert!(!seen_ready(&seen, base, 2 << 20, 10), "first sight: stored whole");
        assert!(!seen_ready(&seen, base, 2 << 20, 10), "same flip: a writer recorded before the marking may still follow");
        assert!(seen_ready(&seen, base, 2 << 20, 11));
        assert!(!seen_ready(&seen, base, 3 << 20, 11), "one MiB new");
        assert!(seen_ready(&seen, base, 3 << 20, 12));
        assert_eq!(seen.iter().filter(|m| m.load(Ordering::Relaxed) != 0).count(), 3);
    }
}
