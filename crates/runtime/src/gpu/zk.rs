//! Zero-known guest pages: a zero fill's stores into guest memory left out where guest memory
//! already holds zeros (FINDINGS.md 2026-11-15 evening).
//!
//! Titles clear memory with fill kernels every frame (render-target pools, scratch buffers).
//! Each such fill is recorded as a fill of front end 2's mirror (video memory: ~6 us for 15 MiB)
//! and a store of the same zeros into guest memory across PCIe (~1.47 ms for 15 MiB, ~10.7 GB/s).
//! In a walk all 62,235 large fills of one title's render-target pool found guest memory still
//! zero from the fill before; another title's large zero fills (~48 MiB a frame in the span)
//! found 17,573 of 20,666 MiB zero already.
//!
//! A bitmap in video memory holds a bit per 4 KiB page of the span: set, guest memory's copy of
//! the page is all zeros. `rdna::kernels::zero_store` stores the pages of a fill whose bit is
//! clear and sets the bits of the pages it covers whole. Every other writer of guest memory
//! clears the bits of the pages it stores into: in GPU order front end 2's write-back kernel
//! (every listed page, in the kernel), held pages' releases, other in-place fills, CP writes,
//! homes' write-backs (`clear`); before the next zero store over them resident shadows' merges
//! and written bindings bound to guest memory directly (`gpu_wrote`), and the CPU: the pages any
//! write-watch take finds written (`cpu_written`), file reads and other host writes into guest
//! memory, mapping changes (`cpu_dirty_range`), and a query of the fill's pages when it is
//! recorded (`record_store`). Bits are set for any eligible fill (`eligible`: at least 1 MiB in
//! the span), only over words past their warm-up (`Warm`); clears are recorded only where a bit
//! may be set (`TRACKED`).
//!
//! `tune zk` (`DS_ZK`, default 1): 0 stores every fill whole as before. `DS_ZK_AUDIT=1`
//! (diagnosis, and the gate's check while this is young): pages left out are read and their
//! non-zero dwords counted (status line; any is warned as "zk audit FAILED"): a writer that
//! left a bit set.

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
/// the plain store (not eligible), eligible fills stored whole while their words warmed up].
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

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

/// Smallest zero fill whose guest stores may be left out (smaller ones cost little to store).
pub const ELIGIBLE_MIN: u64 = 1 << 20;

/// A zero fill of [base, base + len) whose guest stores may be left out where known zero: at
/// least `ELIGIBLE_MIN`, at most 1 GiB, inside front end 2's span. (Any memory: every writer of
/// guest memory clears the bits of what it writes, `clear` and `gpu_wrote`, and bits are set only
/// over words armed after the warm-up, `Warm`. It was the render-target pool's memory of one
/// engine, found by its allocator's name: no title without that allocator had any.)
pub fn eligible(base: u64, len: u64) -> bool {
    span_ok(base, len) && super::fe2::on()
}

fn span_ok(base: u64, len: u64) -> bool {
    (ELIGIBLE_MIN..=1 << 30).contains(&len) && base >= MIRROR_BASE && base.checked_add(len).is_some_and(|e| e <= MIRROR_END)
}

/// Bitmap words a zero store may set bits in (a bit per word): tracked words armed by `Warm`.
static ARMED: [AtomicU64; (WORDS / 64) as usize] = [const { AtomicU64::new(0) }; (WORDS / 64) as usize];

fn armed(w0: u64, w1: u64) -> bool {
    (w0..w1).all(|w| ARMED[(w / 64) as usize].load(Ordering::Acquire) & (1 << (w % 64)) != 0)
}

/// The warm-up of newly tracked bitmap words. A writer of guest memory records its clear only
/// where the words are tracked when it is recorded: one recorded before the first zero store
/// over a word marked it tracked, on any executor or queue, may still run on the GPU after a
/// later zero store set the word's bits, and leave a non-zero page marked zero. So a word marked
/// tracked at span generation `generation` is armed only once (1) every batch open at it was handed
/// over (every executor's oldest open batch began at it or later: writers recorded from then on saw
/// the word tracked), at which point the next sequence is `seq`, and (2) every batch before
/// `seq` completed. Until then fills over it are stored whole and set no bits.
#[derive(Default)]
struct Warm {
    /// (first word, end word, generation, the sequence once (1) held).
    pending: Vec<(u64, u64, u64, Option<u64>)>,
}

impl Warm {
    fn mark(&mut self, w0: u64, w1: u64, generation: u64) {
        self.pending.push((w0, w1, generation, None));
    }

    fn waiting(&self, w: u64) -> bool {
        self.pending.iter().any(|&(a, b, _, _)| (a..b).contains(&w))
    }

    /// The word ranges armed now, given every executor's oldest open generation, the next
    /// sequence and the last completed one (all earlier completed too).
    fn poll(&mut self, oldest_open: u64, next: u64, done: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        self.pending.retain_mut(|p| {
            if p.3.is_none() && oldest_open >= p.2 {
                p.3 = Some(next);
            }
            match p.3 {
                Some(s) if done + 1 >= s => {
                    out.push((p.0, p.1));
                    false
                }
                _ => true,
            }
        });
        out
    }
}

static WARM: parking_lot::Mutex<Option<Warm>> = parking_lot::Mutex::new(None);

/// Whether bits may be set over words [w0, w1): words neither armed nor warming start their
/// warm-up (`Warm`); armed ones are taken from the warm-up's poll.
fn arm(w0: u64, w1: u64) -> bool {
    if armed(w0, w1) {
        return true;
    }
    let mut g = WARM.lock();
    let warm = g.get_or_insert_with(Warm::default);
    let mut w = w0;
    while w < w1 {
        if ARMED[(w / 64) as usize].load(Ordering::Relaxed) & (1 << (w % 64)) != 0 || warm.waiting(w) {
            w += 1;
            continue;
        }
        let mut e = w + 1;
        while e < w1 && ARMED[(e / 64) as usize].load(Ordering::Relaxed) & (1 << (e % 64)) == 0 && !warm.waiting(e) {
            e += 1;
        }
        // (The generation taken after the words were marked tracked: an executor opening a batch
        // at it or later sees them tracked.)
        warm.mark(w, e, super::exec::zk_generation());
        w = e;
    }
    let (oldest_open, next, done) = super::exec::zk_view();
    for (a, b) in warm.poll(oldest_open, next, done) {
        for w in a..b {
            ARMED[(w / 64) as usize].fetch_or(1 << (w % 64), Ordering::Release);
        }
    }
    armed(w0, w1)
}

/// GPU work recorded now stores into guest [base, base + len) outside the paths that clear bits
/// in GPU order (a resident shadow's merge, a written binding bound to guest memory directly):
/// the pages' bits are cleared before the next zero store over them, as for CPU writes.
pub fn gpu_wrote(base: u64, len: u64) {
    cpu_dirty_range(base, len);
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
    // (Tracked words: a writer recorded before the first zero store over a word marked it is
    // waited out by the word's warm-up, `Warm`.)
    if !tracked(p0 / 32, p1.div_ceil(32)) {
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
                d[(p / 64) as usize].fetch_or(1 << (p % 64), Ordering::SeqCst);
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
    // (Words still warming up: stored whole, no bit set.)
    if !arm(p0 / 32, p1.div_ceil(32)) {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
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
        let from_take = d[(p / 64) as usize].fetch_and(!bit, Ordering::SeqCst) & bit != 0;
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
        // (Audit: after every store, so a late status sees all but the stores still in flight.)
        if STATS[0].fetch_add(1, Ordering::Relaxed) % COUNTER_COPY_EVERY == COUNTER_COPY_EVERY - 1 || audit() {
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

/// Zero fills of at least `ELIGIBLE_MIN` in front end 2's span, by where they were recorded:
/// [main queue, compute queues, parallel workers] x [fills, bytes]. Only the main queue's may be
/// left out: which queue the large ones are on says what the rule can win (Wolverine's ~48 MiB a
/// flip were all ineligible, 2026-12-22).
static FILL_QUEUES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A zero fill of `len` bytes recorded on `queue` (`FILL_QUEUES`'s order): counted when large and
/// in the span, and the warm-up polled, so words wait for no further eligible fill to arm.
pub fn note_fill(base: u64, len: u64, queue: usize) {
    if !span_ok(base, len) || !on() {
        return;
    }
    FILL_QUEUES[2 * queue.min(2)].fetch_add(1, Ordering::Relaxed);
    FILL_QUEUES[2 * queue.min(2) + 1].fetch_add(len, Ordering::Relaxed);
    poll_warm();
}

/// Arms the words whose warm-up has ended (`Warm::poll`).
fn poll_warm() {
    let mut g = WARM.lock();
    let Some(warm) = g.as_mut() else { return };
    if warm.pending.is_empty() {
        return;
    }
    let (oldest_open, next, done) = super::exec::zk_view();
    for (a, b) in warm.poll(oldest_open, next, done) {
        for w in a..b {
            ARMED[(w / 64) as usize].fetch_or(1 << (w % 64), Ordering::Release);
        }
    }
}

/// Status: the zero stores, what the GPU stored and left out (as of the last counter copy),
/// the clears.
pub fn status_line() -> String {
    let Some(z) = get() else { return String::new() };
    let s: Vec<u64> = STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    if s[0] == 0 && s[5] == 0 && s[6] == 0 && FILL_QUEUES[0].load(Ordering::Relaxed) + FILL_QUEUES[2].load(Ordering::Relaxed) + FILL_QUEUES[4].load(Ordering::Relaxed) == 0 {
        return String::new();
    }
    let g: Vec<u32> = (0..rdna::kernels::ZERO_STORE_COUNTERS as usize).map(|i| unsafe { std::ptr::read_volatile((z.readback_ptr as *const u32).add(i)) }).collect();
    let all = (g[0] as u64 + g[1] as u64).max(1);
    if audit() && g[2] != 0 {
        static WARNED: AtomicU64 = AtomicU64::new(0);
        if WARNED.swap(g[2] as u64, Ordering::Relaxed) != g[2] as u64 {
            crate::warn!("zk audit FAILED: {} non-zero dwords in pages left out as zero", g[2]);
        }
    }
    format!(
        "    zero-known pages (`tune zk` {}): {} zero stores of eligible fills ({} MiB), the GPU's count as of its last copy: pages stored {}, left out as zero {} ({:.1}%){}; bits cleared before stores for CPU writes or mapping changes {} pages (CPU writes the fills' queries found {}), clears recorded for other writers {}; eligible fills stored whole while warming up {}; fills stored whole as before (not eligible) {}\n",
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
        s[6],
        s[5]
    ) + &{
        let q = FILL_QUEUES.each_ref().map(|x| x.load(Ordering::Relaxed));
        format!("      large zero fills in the span by queue: main {} ({} MiB), compute {} ({} MiB), parallel workers {} ({} MiB); words warming {}\n", q[0], q[1] >> 20, q[2], q[3] >> 20, q[4], q[5] >> 20, WARM.lock().as_ref().map_or(0, |w| w.pending.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eligible_needs_no_allocator_name() {
        // (No engine allocator is known in a unit test: the old rule refused everything.)
        assert!(span_ok(MIRROR_BASE + (1 << 30), 15 << 20));
        assert!(span_ok(MIRROR_BASE, ELIGIBLE_MIN));
        assert!(!span_ok(MIRROR_BASE, ELIGIBLE_MIN - 4096));
        assert!(!span_ok(MIRROR_BASE, (1 << 30) + 4096));
        assert!(!span_ok(MIRROR_BASE - 4096, 4 << 20));
        assert!(!span_ok(MIRROR_END - (1 << 20), 2 << 20));
        assert!(!span_ok(u64::MAX - 4096, 2 << 20));
    }

    #[test]
    fn warm_up_waits_for_open_batches_then_their_completion() {
        let mut w = Warm::default();
        w.mark(10, 12, 100);
        assert!(w.waiting(10) && w.waiting(11) && !w.waiting(12));
        // A batch opened before generation 100 is still open: nothing armed, however much is done.
        assert!(w.poll(99, 50, 49).is_empty());
        // Every open batch began at 100 or later: batches up to 59 were handed over before it.
        assert!(w.poll(100, 60, 49).is_empty());
        assert!(w.poll(u64::MAX, 70, 58).is_empty());
        // (The sequence was fixed at the first poll that found (1): 60, not 70.)
        assert_eq!(w.poll(u64::MAX, 80, 59), vec![(10, 12)]);
        assert!(!w.waiting(10));
    }

    /// R2 (2026-12-23): the CPU's own stores into guest memory mark their pages before the store
    /// and after it, in the command processor's store helpers, in every effect with a write range
    /// (`Exec::after_gpu`) and in labels left to the CPU.
    #[test]
    fn cpu_stores_mark_their_pages_around_the_store() {
        let cp = include_str!("cp.rs");
        for f in ["unsafe fn wr32(", "unsafe fn wr64("] {
            let body = &cp[cp.find(f).unwrap()..];
            let body = &body[..body.find("\n}").unwrap()];
            let (m1, w, m2) = (body.find("zk::cpu_dirty_range").unwrap(), body.find("write_volatile").unwrap(), body.rfind("zk::cpu_dirty_range").unwrap());
            assert!(m1 < w && w < m2, "{f}");
        }
        let ex = include_str!("exec.rs");
        let body = &ex[ex.find("pub fn after_gpu(").unwrap()..];
        let body = &body[..body.find("if self.held {").unwrap()];
        let (m1, f, m2) = (body.find("Box::new(move || {\n                    super::zk::cpu_dirty_range(a, n);").unwrap(), body.find("                    f();").unwrap(), body.rfind("super::zk::cpu_dirty_range(a, n);").unwrap());
        assert!(m1 < f && f < m2, "after_gpu");
        let body = &ex[ex.find("pub fn write_late_labels(").unwrap()..];
        let body = &body[..body.find("self.pending_promises.push").unwrap()];
        assert!(body.matches("zk::cpu_dirty_range(a, bytes as u64)").count() >= 2, "labels left to the CPU");
    }

    #[test]
    fn warm_up_ranges_are_independent() {
        let mut w = Warm::default();
        w.mark(0, 1, 5);
        w.mark(7, 9, 8);
        assert_eq!(w.poll(6, 20, 19), vec![(0, 1)]);
        assert!(w.waiting(7));
        assert!(w.poll(9, 30, 28).is_empty());
        assert_eq!(w.poll(9, 40, 29), vec![(7, 9)]);
    }
}
