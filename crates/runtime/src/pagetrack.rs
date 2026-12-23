//! CPU-write tracking of guest pages by protection: per 4 KiB page a state (`ST_*`), the arming of
//! pages (read-only until the CPU's next write), the write faults that end it, and the takes that
//! report what was written. It runs with section-backed guest memory whichever backend is active,
//! and is what write tracking falls back to where the kernel offers no write watch.
//!
//! Vulkan's mirror (`gpu::resident`, `DS_RESIDENT`) keeps its own bits in the same table; its
//! module doc describes both. All that tracking asks of it goes through `mirror`.

use crate::gpu::backend::on_memory;
use gpu_backend::{Backend, GuestRange};
use crate::gpu::resident as mirror;
use crate::platform::guestvm as vm;
use crate::remapgate::*;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering};

pub const PAGE: u64 = 4096;

thread_local! {
    /// The faulting instruction of the access violation being handled (set
    /// by the exception handler before `on_fault`).
    pub static FAULT_RIP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Page states per chunk of the table: 64 MiB of guest memory.
pub(crate) const CHUNK_SHIFT: u32 = 26;
pub(crate) const CHUNK_PAGES: usize = 1 << (CHUNK_SHIFT - 12);
/// Guest span the mirror covers: all of the guest's mappings from GUEST_BASE
/// (fixed direct mappings such as 0x4_0000_0000 and 0x5_0000_0000 hold GPU
/// buffers too, which outside the span were copied in at every batch start).
/// It is sparse, so only the pages bound cost memory.
#[cfg(not(target_os = "macos"))]
pub const MIRROR_BASE: u64 = 0x3_0000_0000;
#[cfg(not(target_os = "macos"))]
pub const MIRROR_END: u64 = 0x18_0000_0000;
/// (On macOS the guest's mappings land from 0x70_0000_0000: the lower range is the host's there;
/// the direct mappings seen at the Outpost lie in [0x70_0030_0000, 0x74_99a0_0000).)
#[cfg(target_os = "macos")]
pub const MIRROR_BASE: u64 = 0x70_0000_0000;
#[cfg(target_os = "macos")]
pub const MIRROR_END: u64 = 0x78_0000_0000;
/// Device memory blocks the mirror's pages are bound from.
pub(crate) const BLOCK: u64 = 64 << 20;

/// The mirror holds the page's current contents (no CPU write since).
pub const ST_VALID: u8 = 1;
/// Made read-only by us: the CPU's next write faults.
pub const ST_ARMED: u8 = 2;
/// A protection change of the page is in progress (`arm`, `on_fault`).
pub(crate) const ST_BUSY: u8 = 4;
/// Host class: imported or written by CP writes the GPU performs; never armed.
pub const ST_HOST: u8 = 8;
/// Written by the CPU in nearby frames again and again: never armed.
pub const ST_VOLATILE: u8 = 16;
/// GPU work wrote it in guest memory (`gpu_wrote`; cleared by remaps): read
/// in place rather than uploaded again after every such write (a binding of
/// it is refused; `DS_RES_GPU_PAGES=1` keeps such pages in the mirror).
pub(crate) const ST_GPU_W: u8 = 32;
/// Taken since its last write (`take_written`; cleared by write faults, file
/// reads, remaps).
pub(crate) const ST_CLEAN: u8 = 64;
/// The guest cannot write it (read-only or no-access protection when it was
/// to be armed): clean once taken, without arming (cleared by remaps).
pub(crate) const ST_GUEST_RO: u8 = 128;
/// A page's upload sequence while the batch copying it is not submitted.
pub(crate) const PENDING: u64 = u64::MAX;
/// A write fault this many frames after the page's last one makes it volatile.
pub(crate) const VOLATILE_FRAMES: u32 = 8;
/// A volatile page stays unarmed VOL_BASE << n frames the n-th time it
/// turns volatile (n up to VOL_MAX_LEVEL: 32 frames, then 64, .. 1024).
pub(crate) const VOL_BASE: u32 = 16;
pub(crate) const VOL_MAX_LEVEL: u8 = 6;
/// A page whose next write fault comes this many frames after its stay
/// unarmed ended loses its level (a burst of writes, a load's, is over; a
/// page written all the time faults right after its stay).
pub(crate) const QUIET_FRAMES: u32 = 64;

pub(crate) struct Chunk {
    pub(crate) pages: Box<[AtomicU8]>,
    /// The batch that uploaded the page (PENDING: not submitted yet; 0: none).
    pub(crate) seqs: Box<[AtomicU64]>,
    /// The frame of the page's last write fault, plus one (0: none).
    pub(crate) faulted: Box<[AtomicU32]>,
    /// Writes that cannot fault in progress over the page (`host_write_begin`).
    pub(crate) writing: Box<[AtomicU8]>,
    /// The synchronization epoch (`precache::epoch`, low bits) a page that
    /// cannot be armed was last reported written in (`take_written`).
    pub(crate) stamp: Box<[AtomicU32]>,
    /// Volatile pages: the frame (`FRAMES` plus one) their stay unarmed
    /// ends, and how many times they turned volatile.
    pub(crate) vol_until: Box<[AtomicU32]>,
    pub(crate) vol_level: Box<[AtomicU8]>,
    /// Mirror mode: one bit per page the mirror holds current (a placement
    /// need not look at it): set by placements that found it so
    /// (`mm_page_in`), cleared with its attention bit (`flag`) and wherever
    /// it stops being device-valid otherwise (`uncur`).
    pub(crate) cur: Box<[AtomicU64]>,
    /// Mirror mode: one bit per page with dwords GPU work wrote that guest
    /// memory lacks (no-access until released: `DIRTY`, `release_dirty`).
    pub(crate) gdirty: Box<[AtomicU64]>,
    /// Lazy mirror mode: one bit per page made no-access for GPU ownership
    /// (`own_begin`: from before the writing batch's submission; dirty or
    /// not) until a CPU access settles it (`settle`).
    pub(crate) gprot: Box<[AtomicU64]>,
    /// The batch sequence the next batch would have had when the page was
    /// last remapped: masks of batches submitted before it belong to the old
    /// mapping and are dropped (`apply_masks`).
    pub(crate) rseq: Box<[AtomicU64]>,
    /// Attention bits, one per page: set when the page may not be clean
    /// (write faults, disarming, file reads, remaps, new chunks; pages that
    /// cannot be armed keep it), cleared by the take that makes it clean.
    /// Takes visit only these pages (`take_written`).
    pub(crate) attn: Box<[AtomicU64]>,
    /// Hosted write tracking: one bit per page armed through the host (by
    /// us, or joined: its host bit was set already). The host clears its
    /// own bit when it answers a write fault there; takes find such pages
    /// (`reconcile`).
    pub(crate) harmed: Box<[AtomicU64]>,
    /// The host's count of bits cleared in this chunk's 128 MiB
    /// (`hosted::leaf_events`) as of the last `reconcile` of the chunk.
    pub(crate) host_ev: AtomicU64,
}

/// Flags page `i` of `c` for the next take's attention (`Chunk::attn`); it
/// is no longer known current in the mirror (`Chunk::cur`).
#[inline]
pub(crate) fn flag(c: &Chunk, i: usize) {
    c.attn[i >> 6].fetch_or(1u64 << (i & 63), Ordering::AcqRel);
    uncur(c, i);
}

/// Page `i` of `c` is no longer known current in the mirror (after its
/// state changed).
#[inline]
pub(crate) fn uncur(c: &Chunk, i: usize) {
    if c.cur[i >> 6].load(Ordering::Relaxed) & (1u64 << (i & 63)) != 0 {
        c.cur[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::AcqRel);
    }
}

/// Clears the attention bits of the pages [a, e) of chunk `c` (one chunk).
pub(crate) fn clear_attn(c: &Chunk, a: u64, e: u64) {
    let (mut i, j) = (idx(a), idx(e - PAGE) + 1);
    while i < j {
        let end = (((i >> 6) + 1) << 6).min(j);
        let n = end - i;
        let mask = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << (i & 63) };
        c.attn[i >> 6].fetch_and(!mask, Ordering::AcqRel);
        i = end;
    }
}

/// The first page of [p, stop) (one chunk) whose attention bit is set.
pub(crate) fn next_flagged(c: &Chunk, p: u64, stop: u64) -> Option<u64> {
    let base = p & !((1u64 << CHUNK_SHIFT) - 1);
    let (mut i, j) = (idx(p), idx(stop - PAGE) + 1);
    while i < j {
        let w = c.attn[i >> 6].load(Ordering::Acquire) >> (i & 63);
        if w != 0 {
            let k = i + w.trailing_zeros() as usize;
            return (k < j).then_some(base + ((k as u64) << 12));
        }
        i = ((i >> 6) + 1) << 6;
    }
    None
}

/// `DS_TAKE_FULL=1`: takes visit every page of their range, as before the
/// attention bits (A/B).
pub(crate) fn take_full() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_TAKE_FULL").ok().as_deref() == Some("1"))
}

/// Chunks by guest address >> CHUNK_SHIFT, over the guest range; never
/// removed (288 KiB each). Lock-free: a take looks one up for every page it
/// walks (a shared lock and a hash map there cost ~0.4 us per page with
/// several queue threads taking, tour 20261015-151613).
pub(crate) const CHUNK_SLOTS: usize = (crate::mem::GUEST_END >> CHUNK_SHIFT) as usize;
pub(crate) static TABLE: [AtomicPtr<Chunk>; CHUNK_SLOTS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; CHUNK_SLOTS];
pub(crate) static ON: AtomicBool = AtomicBool::new(false);

/// Counters (`status`): pages armed, write faults taken, arm calls, their
/// protection calls and ns, mirror pages backed, uploads, readbacks, resets,
/// fault races, pages claimed for upload, pages made volatile, pages made
/// host class, bindings served from the mirror, and refusals by REFUSE_NAMES.
pub(crate) static STATS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];
/// Levels reset by a write fault long after the page's stay (`QUIET_FRAMES`).
pub(crate) const S_VOL_DECAYED: usize = 21;
/// Write faults the host answered, read from its ring (`host_fault`).
pub(crate) const S_HOST_FAULTS: usize = 22;
/// Mirror pages made stale by GPU writes in guest memory (`gpu_wrote`).
pub(crate) const S_GPU_INVAL: usize = 20;
/// Volatile pages armed again after their stay (`take_written`).
pub(crate) const S_VOL_REARMED: usize = 19;
/// Pages left unarmed by `arm` for their protection (neither plain
/// read-write nor unwritable: executable read-write, guard): a take reports
/// them every time.
pub(crate) const S_OTHER_PROT: usize = 18;
/// Protection calls and ns that disarmed (the others armed).
pub(crate) const S_UNPROTECTS: usize = 14;
pub(crate) const S_UNPROTECT_NS: usize = 15;
/// Host writes announced, and pages disarmed by them.
pub(crate) const S_HOST_WRITES: usize = 16;
pub(crate) const S_HOST_WRITE_PAGES: usize = 17;
pub(crate) const S_CLAIMED: usize = 9;
pub(crate) const S_VOLATILE: usize = 10;
pub(crate) const S_HOSTED: usize = 11;
pub(crate) const S_BINDS: usize = 12;
pub(crate) const S_BIND_PAGES: usize = 13;
/// Why a read-only binding was not served from the mirror (`refused`).
pub const REFUSE_NAMES: [&str; 9] = ["outside the mirror or too large", "GPU or CP writes pending", "host or volatile pages", "another batch's upload pending", "imported pages", "staging full", "arming failed", "mirror pages not bound", "GPU-written pages"];
pub(crate) static REFUSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Counts a refusal (`REFUSE_NAMES` index).
pub fn refused(why: usize) {
    REFUSED[why.min(8)].fetch_add(1, Ordering::Relaxed);
}

/// Counts a binding served from the mirror and its pages.
pub fn served(pages: u64) {
    STATS[S_BINDS].fetch_add(1, Ordering::Relaxed);
    STATS[S_BIND_PAGES].fetch_add(pages, Ordering::Relaxed);
}
pub(crate) const S_ARMED: usize = 0;
pub(crate) const S_FAULTS: usize = 1;
pub(crate) const S_PROTECTS: usize = 2;
pub(crate) const S_PROTECT_NS: usize = 3;
pub(crate) const S_BACKED: usize = 4;
pub(crate) const S_UPLOADS: usize = 5;
pub(crate) const S_READBACKS: usize = 6;
pub(crate) const S_RESETS: usize = 7;
pub(crate) const S_RACES: usize = 8;

/// `DS_RESIDENT=1`: residency is wanted (the device enables sparse buffers);
/// `DS_RESIDENT=2`: mirror mode (`mirror_mode`).
pub fn wanted() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| matches!(std::env::var("DS_RESIDENT").ok().as_deref(), Some("1" | "2")))
}

pub(crate) fn wanted_mode2() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_RESIDENT").ok().as_deref() == Some("2"))
}

/// Mirror mode was asked for (`DS_RESIDENT=2`; whether it runs is known
/// after its self-test: `mirror_mode`). Shader specs follow this, so the
/// pipelines precompiled at a session's start match its translations.
pub fn mirror_wanted() -> bool {
    wanted_mode2()
}

/// Residency runs (wanted, and the mirror was made).
pub fn enabled() -> bool {
    ON.load(Ordering::Acquire)
}

/// The page table, arming and write faults run: residency, or section-backed
/// guest memory (its CPU-write tracking, `take_written`).
pub fn tracking() -> bool {
    ON.load(Ordering::Acquire) || crate::sections::on() || crate::mem::views_on()
}

/// The parts of [lo, hi) the write tracking covers: all guest memory with
/// section-backed memory, the mirror's span with residency alone, else the
/// mixed range's view windows (`mem::view_window`).
pub(crate) fn tracked_parts(lo: u64, hi: u64) -> Vec<(u64, u64)> {
    if crate::sections::on() {
        return vec![(lo, hi)];
    }
    if enabled() {
        let (a, e) = (lo.max(MIRROR_BASE), hi.min(MIRROR_END));
        return if a < e { vec![(a, e)] } else { Vec::new() };
    }
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut p = lo;
    while p < hi {
        // (2 MiB steps: no window of the mixed range is smaller.)
        let e = (((p >> 21) + 1) << 21).min(hi);
        if crate::mem::view_window(p) {
            match out.last_mut() {
                Some(l) if l.1 == p => l.1 = e,
                _ => out.push((p, e)),
            }
        }
        p = e;
    }
    out
}

#[inline]
pub(crate) fn chunk(addr: u64, create: bool) -> Option<&'static Chunk> {
    let slot = TABLE.get((addr >> CHUNK_SHIFT) as usize)?;
    let p = slot.load(Ordering::Acquire);
    if !p.is_null() {
        return Some(unsafe { &*p });
    }
    if !create {
        return None;
    }
    let new = Box::into_raw(Box::new(Chunk {
        pages: (0..CHUNK_PAGES).map(|_| AtomicU8::new(0)).collect(),
        seqs: (0..CHUNK_PAGES).map(|_| AtomicU64::new(0)).collect(),
        faulted: (0..CHUNK_PAGES).map(|_| AtomicU32::new(0)).collect(),
        writing: (0..CHUNK_PAGES).map(|_| AtomicU8::new(0)).collect(),
        stamp: (0..CHUNK_PAGES).map(|_| AtomicU32::new(0)).collect(),
        vol_until: (0..CHUNK_PAGES).map(|_| AtomicU32::new(0)).collect(),
        vol_level: (0..CHUNK_PAGES).map(|_| AtomicU8::new(0)).collect(),
        attn: (0..CHUNK_PAGES / 64).map(|_| AtomicU64::new(u64::MAX)).collect(),
        cur: (0..CHUNK_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        gdirty: (0..CHUNK_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        gprot: (0..CHUNK_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        rseq: (0..CHUNK_PAGES).map(|_| AtomicU64::new(0)).collect(),
        harmed: (0..CHUNK_PAGES / 64).map(|_| AtomicU64::new(0)).collect(),
        host_ev: AtomicU64::new(0),
    }));
    match slot.compare_exchange(std::ptr::null_mut(), new, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => Some(unsafe { &*new }),
        Err(cur) => {
            // Another thread made it first.
            drop(unsafe { Box::from_raw(new) });
            Some(unsafe { &*cur })
        }
    }
}

#[inline]
pub(crate) fn idx(addr: u64) -> usize {
    ((addr >> 12) as usize) & (CHUNK_PAGES - 1)
}

#[inline]
pub(crate) fn slot(c: &Chunk, addr: u64) -> &AtomicU8 {
    &c.pages[idx(addr)]
}

/// The state of the page holding `addr` (0 when untracked).
pub fn state(addr: u64) -> u8 {
    chunk(addr, false).map_or(0, |c| slot(c, addr).load(Ordering::Acquire) & !ST_BUSY)
}

/// Marks [base, base+len) host class: never armed (disarmed now if armed).
pub fn mark_host(base: u64, len: u64) {
    let (lo, hi) = (base & !(PAGE - 1), (base + len).next_multiple_of(PAGE));
    disarm_range(lo, hi);
    let mut p = lo;
    let mut n = 0;
    while p < hi {
        if let Some(c) = chunk(p, true) {
            if slot(c, p).fetch_or(ST_HOST, Ordering::AcqRel) & ST_HOST == 0 {
                n += 1;
            }
            slot(c, p).fetch_and(!ST_CLEAN, Ordering::AcqRel);
            flag(c, idx(p));
        }
        p += PAGE;
    }
    STATS[S_HOSTED].fetch_add(n, Ordering::Relaxed);
}

// Linux section tracking has logical guest permissions in `os`, and temporary read-only
// permissions here. Keeping those separate avoids allocating/splitting the VMA map per fault.
// Mirror/held-page modes still use the service thread (they can require GPU readback).
#[cfg(unix)]
pub(crate) static LINUX_DIRECT: AtomicBool = AtomicBool::new(false);
// Leaving a page unarmed saves faults but reports it dirty at every epoch. On Linux
// the old 32..1024-frame backoff copied unchanged pages into VRAM thousands of times.
// Keep it available for relay comparisons; exact tracking is the default. Read by
// the signal handler, so initialize outside it and use only an atomic load there.
#[cfg(unix)]
pub(crate) static LINUX_VOLATILE_BACKOFF: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
pub(crate) static LINUX_FAULT_TIMING: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
pub(crate) static LINUX_FAULT_SAMPLES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(unix)]
pub(crate) fn linux_clock_ns(clock: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    if unsafe { crate::platform::sys::clock_gettime( clock, &mut ts) } != 0 { return 0; }
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(unix)]
pub fn linux_fault_samples() -> [u64; 3] {
    LINUX_FAULT_SAMPLES.each_ref().map(|x| x.load(Ordering::Relaxed))
}

#[cfg(unix)]
pub fn linux_fault_timing() -> String {
    let [n, wall, cpu] = LINUX_FAULT_SAMPLES.each_ref().map(|x| x.load(Ordering::Relaxed));
    format!("Linux direct fault timing: {n} samples (1/256 attempts), mean {:.2} us wall / {:.2} us thread CPU; excludes kernel signal delivery and service-thread faults", wall as f64 / n.max(1) as f64 / 1000.0, cpu as f64 / n.max(1) as f64 / 1000.0)
}
#[cfg(unix)]
pub fn init_linux_faults() {
    crate::platform::write_watch::initialize();
    let on = crate::sections::on() && !wanted() && !crate::platform::write_watch::enabled() && std::env::var("DS_LINUX_DIRECT_FAULT").ok().as_deref() != Some("0");
    let backoff = std::env::var("DS_LINUX_VOLATILE_BACKOFF").ok().as_deref() == Some("1");
    LINUX_VOLATILE_BACKOFF.store(backoff, Ordering::Release);
    LINUX_FAULT_TIMING.store(std::env::var("DS_LINUX_FAULT_TIMING").ok().as_deref() == Some("1"), Ordering::Release);
    LINUX_DIRECT.store(on, Ordering::Release);
    REMAP_RANGE_GATE.store(std::env::var("DS_REMAP_RANGE_GATE").ok().as_deref() != Some("0"), Ordering::Release);
    RANGED_TAKES.store(std::env::var("DS_RANGED_TAKES").ok().as_deref() != Some("0"), Ordering::Release);
    crate::info!("Linux write-watch takes during mapping changes: {}", if RANGED_TAKES.load(Ordering::Relaxed) { "wait only for a change of their own range" } else { "wait for every change (DS_RANGED_TAKES=0)" });
    crate::info!("Linux signal readers during remaps: {}", if REMAP_RANGE_GATE.load(Ordering::Relaxed) { "admitted outside the remap's range" } else { "all wait (DS_REMAP_RANGE_GATE=0)" });
    crate::info!("Linux resident direct write-fault recovery: {on} (section tracking only)");
    crate::info!("Linux resident volatile backoff: {backoff} (false: exact dirty tracking; true: legacy 32..1024-frame cooldown)");
}

/// VirtualQuery's actual permissions: arming is temporary, distinct from guest permissions.
/// Bound each query's scan; callers already walk successive regions.
#[cfg(unix)]
pub fn linux_protection_span(a: u64, end: u64) -> (u64, bool) {
    if !LINUX_DIRECT.load(Ordering::Acquire) { return (end, false); }
    let armed = state(a) & ST_ARMED != 0;
    let mut p = (a & !(PAGE - 1)) + PAGE;
    let stop = end.min(p.saturating_add(63 * PAGE));
    while p < stop && (state(p) & ST_ARMED != 0) == armed { p += PAGE; }
    (p.min(end), armed)
}

/// Async-signal-safe: permanent table chunks, atomics and one mprotect syscall only.
/// Never wait on ST_BUSY: the interrupted thread might hold it. Remaps exclude this path
/// with a lock-free reader count; the slow service handles collisions and readback faults.
#[cfg(unix)]
pub fn linux_write_fault(addr: u64) -> bool {
    // (A held page (C4) is never made writable here: the service thread puts its words back.)
    if !LINUX_DIRECT.load(Ordering::Acquire) || crate::hosted::page_held(addr) { return false; }
    let Some(c) = chunk(addr, false) else { return false };
    if !signal_admit() { return false; }
    let timed = LINUX_FAULT_TIMING.load(Ordering::Relaxed) && STATS[S_FAULTS].load(Ordering::Relaxed) % 256 == 0;
    let start = if timed { (linux_clock_ns(libc::CLOCK_MONOTONIC), linux_clock_ns(libc::CLOCK_THREAD_CPUTIME_ID)) } else { (0, 0) };
    let i = idx(addr);
    let s = &c.pages[i];
    let cur = s.load(Ordering::Acquire);
    let mut ok = false;
    if cur & (ST_ARMED | ST_BUSY) == ST_ARMED && s.compare_exchange(cur, cur | ST_BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        let page = addr & !(PAGE - 1);
        if unsafe { crate::platform::sys::mprotect( page, PAGE, libc::PROT_READ | libc::PROT_WRITE) } == 0 {
            let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u32 + 1;
            let volatile = note_write_fault(c, i, frame);
            // Publish dirty state before attention, as on_fault does. A take can clear
            // attention concurrently: flagging first let it still see CLEAN|ARMED|BUSY,
            // skip the page, then lose this fault when the state became dirty afterwards.
            s.store((cur & !(ST_ARMED | ST_VALID | ST_BUSY | ST_CLEAN)) | if volatile { ST_VOLATILE } else { 0 }, Ordering::Release);
            flag(c, i);
            STATS[S_FAULTS].fetch_add(1, Ordering::Relaxed);
            // The direct counter is in signals; protect()'s call/time averages cover only
            // its timed calls, not these signal-context syscalls.
            ok = true;
        } else { s.store(cur, Ordering::Release); }
    }
    signal_leave();
    if timed && ok {
        let cpu = linux_clock_ns(libc::CLOCK_THREAD_CPUTIME_ID).saturating_sub(start.1);
        let wall = linux_clock_ns(libc::CLOCK_MONOTONIC).saturating_sub(start.0);
        LINUX_FAULT_SAMPLES[1].fetch_add(wall, Ordering::Relaxed);
        LINUX_FAULT_SAMPLES[2].fetch_add(cpu, Ordering::Relaxed);
        LINUX_FAULT_SAMPLES[0].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

pub(crate) fn protect(a: u64, n: u64, prot: u32) -> bool {
    use crate::platform::os::Win32::System::Memory::PAGE_READONLY;
    let t = std::time::Instant::now();
    #[cfg(windows)]
    let ok = vm::protect(a, n, prot).is_ok();
    #[cfg(unix)]
    let ok = if LINUX_DIRECT.load(Ordering::Acquire) && matches!(prot, PAGE_READONLY | crate::platform::os::Win32::System::Memory::PAGE_READWRITE) {
        vm::protect_direct(a, n, prot != PAGE_READONLY)
    } else { vm::protect(a, n, prot).is_ok() };
    let k = if prot == PAGE_READONLY { 0 } else { S_UNPROTECTS - S_PROTECTS };
    STATS[S_PROTECTS + k].fetch_add(1, Ordering::Relaxed);
    STATS[S_PROTECT_NS + k].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    ok
}

/// Protects [a, e) with `prot`, one call per memory region (a call cannot
/// span two section views). With `need_rw` only when every region is plain
/// read-write now; false (nothing changed) otherwise.
pub(crate) fn protect_regions(a: u64, e: u64, prot: u32, need_rw: bool) -> bool {
    use crate::platform::os::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE};
    let mut regions = Vec::new();
    let mut p = a;
    while p < e {
        let Some(info) = vm::query(p) else {
            return false;
        };
        if need_rw && (info.state != MEM_COMMIT || info.protect != PAGE_READWRITE) {
            return false;
        }
        let end = (info.base + info.size).min(e);
        regions.push((p, end));
        p = end;
    }
    for (k, &(s, t)) in regions.iter().enumerate() {
        if !protect(s, t - s, prot) {
            for &(s0, t0) in &regions[..k] {
                protect(s0, t0 - s0, PAGE_READWRITE);
            }
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionKind {
    /// Committed, plain read-write.
    Rw,
    /// Committed, and the guest cannot write it (read-only, no access).
    NotWritable,
    /// Not committed (reserved, placeholders, unmapped tiles of partially
    /// resident textures): nothing to track.
    Uncommitted,
    /// Anything else (guard, executable read-write).
    Other,
}

/// The memory region holding `p`, clipped to `e`: (end, kind).
pub(crate) fn region_kind(p: u64, e: u64) -> (u64, RegionKind) {
    use crate::platform::os::Win32::System::Memory::{MEM_COMMIT, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
    let Some(info) = vm::query(p) else {
        return (e, RegionKind::Other);
    };
    let end = (info.base + info.size).min(e).max(p + PAGE);
    let kind = if info.state != MEM_COMMIT {
        RegionKind::Uncommitted
    } else if info.protect == PAGE_READWRITE {
        RegionKind::Rw
    } else if matches!(info.protect, PAGE_READONLY | PAGE_EXECUTE_READ | PAGE_NOACCESS | PAGE_EXECUTE) {
        RegionKind::NotWritable
    } else {
        RegionKind::Other
    };
    (end, kind)
}

/// Whether [a, a+n) is committed plain read-write memory now.
/// `DS_TRACE_PAGES=<hex lo>-<hex hi>` (diagnosis): mirror mode's page
/// events in that range are logged (GPU-written dword runs per batch at
/// completion, CPU write faults with the faulting instruction, releases).
pub(crate) fn trace_range() -> (u64, u64) {
    static R: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("DS_TRACE_PAGES").unwrap_or_default();
        let num = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        v.split_once('-').and_then(|(a, b)| Some((num(a)?, num(b)?))).unwrap_or((0, 0))
    })
}

pub(crate) fn traced(p: u64) -> bool {
    let (lo, hi) = trace_range();
    p + PAGE > lo && p < hi
}

/// Logs a traced page event (at most 3,000 lines).
pub(crate) fn trace_event(p: u64, what: std::fmt::Arguments) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 3000 {
        crate::info!("mm trace {p:#x}: {what} (flip {}, {})", crate::gpu::FRAMES.load(Ordering::Relaxed), crate::log::thread_name());
    }
}

/// The runs of set bits of 32 mask words as "first+count" dword runs.
pub(crate) fn mask_runs(masks: &[u32]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut k = 0usize;
    while k < 32 * masks.len() {
        if masks[k / 32] >> (k % 32) & 1 != 0 {
            let s = k;
            while k < 32 * masks.len() && masks[k / 32] >> (k % 32) & 1 != 0 {
                k += 1;
            }
            out.push(format!("{s}+{}", k - s));
        } else {
            k += 1;
        }
    }
    out.join(",")
}

/// Whether the page holding `a` is committed and readable now.
pub(crate) fn readable_now(a: u64) -> bool {
    use crate::platform::os::Win32::System::Memory::{MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let Some(info) = vm::query(a) else {
        return false;
    };
    info.state == MEM_COMMIT && info.protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && info.protect != 0
}

pub(crate) fn plain_rw(a: u64, n: u64) -> bool {
    use crate::platform::os::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE};
    let mut p = a;
    while p < a + n {
        let Some(info) = vm::query(p) else {
            return false;
        };
        if info.state != MEM_COMMIT || info.protect != PAGE_READWRITE {
            return false;
        }
        p = info.base + info.size;
    }
    true
}

/// Hosted write tracking (`status`): pages takes found answered by the host
/// (or disarmed through it), write faults on pages armed through the host
/// that reached us anyway, pages answered between their arming and its
/// marks, pages joined (armed through the host by another already), chunk
/// scans (`reconcile`), armings through the host that failed.
pub(crate) static HOST_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) const H_ANSWERED: usize = 0;
pub(crate) const H_IN_PROCESS: usize = 1;
pub(crate) const H_LOST: usize = 2;
pub(crate) const H_JOINED: usize = 3;
pub(crate) const H_SCANS: usize = 4;
pub(crate) const H_FAILED: usize = 5;

/// Write tracking arms through the host (`--host`, section-backed memory):
/// the host answers its write faults, so they leave the guest's red zone
/// intact (`hosted`).
#[inline]
pub(crate) fn via_host() -> bool {
    crate::hosted::on() && (crate::sections::on() || crate::mem::views_on())
}

/// Whether the host's bit of page `q` is set (armed through the host).
#[inline]
pub(crate) fn host_armed(q: u64) -> bool {
    crate::hosted::armed_word(q & !(64 * PAGE - 1)) >> ((q >> 12) & 63) & 1 != 0
}

/// Arms [a, a+n) (one region, plain read-write) through the host.
pub(crate) fn arm_host(a: u64, n: u64) -> bool {
    let t = std::time::Instant::now();
    let r = crate::hosted::arm(a, n);
    STATS[S_PROTECTS].fetch_add(1, Ordering::Relaxed);
    STATS[S_PROTECT_NS].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if let Err(e) = &r {
        if HOST_STATS[H_FAILED].fetch_add(1, Ordering::Relaxed) < 8 {
            crate::warn!("resident: arming {a:#x}+{n:#x} through the host failed: {e}");
        }
    }
    r.is_ok()
}

/// Clears page `i`'s host-armed bit; whether it was set.
#[inline]
pub(crate) fn clear_harmed(c: &Chunk, i: usize) -> bool {
    let m = 1u64 << (i & 63);
    c.harmed[i >> 6].load(Ordering::Acquire) & m != 0 && c.harmed[i >> 6].fetch_and(!m, Ordering::AcqRel) & m != 0
}

/// Hosted write tracking: the pages of chunk `c` (at `base`) armed through
/// the host whose bit the host has cleared since (a write fault it answered
/// for the page or for its 64-page word, a disarm, a mapping change) end
/// their arming as a write fault here would (`on_fault`). Skipped while the
/// host's count of cleared bits for the chunk is the one a scan read before
/// it began (an arming whose bits are cleared before its marks finds that
/// itself: `arm_with`).
pub(crate) fn reconcile(c: &Chunk, base: u64) {
    let ev = crate::hosted::leaf_events(base);
    if c.host_ev.load(Ordering::Acquire) == ev {
        return;
    }
    HOST_STATS[H_SCANS].fetch_add(1, Ordering::Relaxed);
    let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u32 + 1;
    for w in 0..CHUNK_PAGES / 64 {
        let ours = c.harmed[w].load(Ordering::Acquire);
        if ours == 0 {
            continue;
        }
        let gone = ours & !crate::hosted::armed_word(base + (w as u64) * 64 * PAGE);
        if gone == 0 {
            continue;
        }
        // (Claimed: each page is done by one scan.)
        let mut r = c.harmed[w].fetch_and(!gone, Ordering::AcqRel) & gone;
        while r != 0 {
            let i = w * 64 + r.trailing_zeros() as usize;
            r &= r - 1;
            host_answered(c, i, frame);
        }
    }
    c.host_ev.store(ev, Ordering::Release);
}

/// Page `i` of `c` lost its host bit while armed through the host: no
/// longer armed or clean, volatile when written again soon (as `on_fault`).
/// With the faults read from the host's ring (`faults_from_ring`) only the
/// page written counts toward volatility (`host_fault`): the host's answer
/// for a 64-page word (`hosted::set_word_mode`) ends the arming of the rest
/// with no write of theirs, and counting them made a hot page's whole word
/// volatile, reported in every epoch.
pub(crate) fn host_answered(c: &Chunk, i: usize, frame: u32) {
    let s = &c.pages[i];
    loop {
        let cur = s.load(Ordering::Acquire);
        if cur & ST_BUSY != 0 {
            // A protection change in progress (a disarm): retry after.
            std::hint::spin_loop();
            continue;
        }
        if cur & ST_ARMED == 0 {
            // Disarmed or reset meanwhile: their marks stand.
            return;
        }
        if s.compare_exchange(cur, cur | ST_BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let volatile = !faults_from_ring() && note_write_fault(c, i, frame);
            s.store((cur & !(ST_ARMED | ST_VALID | ST_BUSY | ST_CLEAN)) | if volatile { ST_VOLATILE } else { 0 }, Ordering::Release);
            flag(c, i);
            HOST_STATS[H_ANSWERED].fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
}

/// A write fault on page `i` of `c` in `frame`: whether the page turns
/// volatile (written again within VOLATILE_FRAMES of its last fault: it
/// stays unarmed VOL_BASE << level frames, its level one up). A fault more
/// than QUIET_FRAMES after the page's last stay ended resets its level.
pub(crate) fn note_write_fault(c: &Chunk, i: usize, frame: u32) -> bool {
    #[cfg(unix)]
    if !LINUX_VOLATILE_BACKOFF.load(Ordering::Relaxed) { return false; }
    let last = c.faulted[i].swap(frame, Ordering::AcqRel);
    #[cfg(windows)]
    let volatile = last != 0 && frame.wrapping_sub(last) <= VOLATILE_FRAMES;
    #[cfg(unix)]
    let volatile = last != 0 && (frame.wrapping_sub(last) <= 64 ||
        (c.vol_level[i].load(Ordering::Acquire) != 0 && frame.wrapping_sub(c.vol_until[i].load(Ordering::Acquire)) <= VOLATILE_FRAMES));
    if volatile {
        let level = c.vol_level[i].load(Ordering::Acquire).saturating_add(1).min(VOL_MAX_LEVEL);
        c.vol_level[i].store(level, Ordering::Release);
        c.vol_until[i].store(frame.wrapping_add(VOL_BASE << level), Ordering::Release);
        STATS[S_VOLATILE].fetch_add(1, Ordering::Relaxed);
    } else if c.vol_level[i].load(Ordering::Acquire) != 0 && frame.wrapping_sub(c.vol_until[i].load(Ordering::Acquire)) as i32 > QUIET_FRAMES as i32 {
        c.vol_level[i].store(0, Ordering::Release);
        STATS[S_VOL_DECAYED].fetch_add(1, Ordering::Relaxed);
    }
    volatile
}

/// Whether the host's answered faults reach `host_fault` from its ring
/// (front end 2's fault reader, `fe2::watch`, runs: hosted with front end 2
/// on), so that `host_answered` leaves volatility to them.
pub(crate) fn faults_from_ring() -> bool {
    crate::hosted::on() && crate::gpu::fe2::on() && !crate::sections::on()
}

/// A write fault the host answered on guest `page` (front end 2's reader of
/// the host's ring, for view windows): the page written, so its volatility
/// (`note_write_fault`); its arming ends when a take finds its host bit gone
/// (`reconcile`), before or after this.
pub fn host_fault(page: u64) {
    if !via_host() || !faults_from_ring() {
        return;
    }
    let Some(c) = chunk(page, false) else { return };
    let i = idx(page);
    STATS[S_HOST_FAULTS].fetch_add(1, Ordering::Relaxed);
    let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u32 + 1;
    if note_write_fault(c, i, frame) {
        c.pages[i].fetch_or(ST_VOLATILE, Ordering::AcqRel);
        flag(c, i);
    }
}

/// Hosted write tracking, under the host's arm lock (`arm_with`): the mark
/// of page `q` (busy), just armed through the host (`armed_now`) or in a
/// region read-only when looked at (for the guest, or for another's arming
/// through the host).
pub(crate) fn host_mark(c: &Chunk, q: u64, armed_now: bool) -> u8 {
    let i = idx(q);
    if host_armed(q) {
        // Ours to watch while its host bit stays (marked before the second
        // look: a bit the host clears after it is found by `reconcile`).
        c.harmed[i >> 6].fetch_or(1u64 << (i & 63), Ordering::AcqRel);
        if host_armed(q) {
            if !armed_now {
                HOST_STATS[H_JOINED].fetch_add(1, Ordering::Relaxed);
            }
            return ST_ARMED;
        }
        clear_harmed(c, i);
        HOST_STATS[H_LOST].fetch_add(1, Ordering::Relaxed);
        return 0;
    }
    if armed_now {
        // The host answered a write there already.
        HOST_STATS[H_LOST].fetch_add(1, Ordering::Relaxed);
        return 0;
    }
    // Read-only without a host bit: no arming can begin under the lock and
    // the host only makes pages writable, so the guest's own protection,
    // unless the host answered a fault there since the region was looked
    // at (writable now: flagged for the next take).
    if region_kind(q, q + PAGE).1 == RegionKind::NotWritable {
        ST_GUEST_RO
    } else {
        0
    }
}

/// Arms the pages of [base, base+len) (rounded out to pages): read-only,
/// device-valid. Pages of the host class, busy or already armed are left;
/// a run that is not plain read-write memory is not armed. Returns the
/// pages armed.
pub fn arm(base: u64, len: u64) -> u64 {
    arm_with(base, len, ST_VALID)
}

/// `arm`, setting `extra` besides ST_ARMED (ST_VALID for the mirror; nothing
/// for write tracking).
pub(crate) fn arm_with(base: u64, len: u64, extra: u8) -> u64 {
    use crate::platform::os::Win32::System::Memory::PAGE_READONLY;
    // No mapping change meanwhile (`ARM_LOCK`). Linux takes hold this guard across
    // queries and attention clearing too; recursive read cannot block behind a writer.
    #[cfg(windows)]
    let _arming = ARM_LOCK.read();
    #[cfg(unix)]
    let _arming = arm_read(true);
    // Write tracking through the host (`via_host`): no other arm or disarm
    // between a page's host bit and protection being looked at and its
    // marks (`hosted::arm_lock`; the host itself only makes pages
    // writable).
    let host = extra == 0 && via_host();
    let _host_lock = host.then(crate::hosted::arm_lock);
    let (lo, hi) = (base & !(PAGE - 1), (base + len).next_multiple_of(PAGE));
    let mut armed = 0;
    let mut p = lo;
    // Runs of pages taken busy, protected with one call each.
    let mut run: Option<(u64, u64)> = None;
    // Region by region (a protection call cannot span two section views):
    // plain read-write regions are armed, regions the guest cannot write are
    // marked so (clean once taken), others are left.
    let flush = |run: &mut Option<(u64, u64)>, armed: &mut u64| {
        if let Some((a, e)) = run.take() {
            let mut p = a;
            while p < e {
                let (r_end, kind) = region_kind(p, e);
                let ok = kind == RegionKind::Rw && if host { arm_host(p, r_end - p) } else { protect(p, r_end - p, PAGE_READONLY) };
                let mark = if ok {
                    ST_ARMED | extra
                } else if matches!(kind, RegionKind::NotWritable | RegionKind::Uncommitted) {
                    ST_GUEST_RO
                } else {
                    if kind == RegionKind::Other {
                        STATS[S_OTHER_PROT].fetch_add((r_end - p) / PAGE, Ordering::Relaxed);
                    }
                    0
                };
                let mut q = p;
                while q < r_end {
                    if let Some(c) = chunk(q, false) {
                        let m = if host && (ok || kind == RegionKind::NotWritable) { host_mark(c, q, ok) } else { mark };
                        let s = slot(c, q);
                        s.store((s.load(Ordering::Acquire) | m) & !ST_BUSY, Ordering::Release);
                        if m == 0 {
                            flag(c, idx(q));
                        }
                        if m & ST_ARMED != 0 {
                            *armed += 1;
                            // (A view page armed at a take: the backend's
                            // arming too.)
                            if host && crate::mem::view_window(q) {
                                on_memory!(b => b.write_protected(q));
                            }
                        }
                    }
                    q += PAGE;
                }
                p = r_end;
            }
        }
    };
    while p < hi {
        let c = chunk(p, true).expect("chunk");
        let s = slot(c, p);
        let cur = s.load(Ordering::Acquire);
        let take = cur & (ST_HOST | ST_BUSY | ST_ARMED) == 0 && c.writing[idx(p)].load(Ordering::Acquire) == 0 && !is_dirty(c, idx(p)) && s.compare_exchange(cur, cur | ST_BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok();
        if take {
            run = Some(match run {
                Some((a, e)) if e == p => (a, p + PAGE),
                other => {
                    let mut r = other;
                    flush(&mut r, &mut armed);
                    (p, p + PAGE)
                }
            });
        } else {
            flush(&mut run, &mut armed);
        }
        p += PAGE;
    }
    flush(&mut run, &mut armed);
    STATS[S_ARMED].fetch_add(armed, Ordering::Relaxed);
    armed
}

/// Disarms the armed pages of [lo, hi) (page-aligned): writable again and
/// device-invalid. Runs of armed pages are taken busy and made writable with
/// one call each (an import window covers up to 16,384 pages).
pub(crate) fn disarm_range(lo: u64, hi: u64) {
    use crate::platform::os::Win32::System::Memory::PAGE_READWRITE;
    let host = via_host();
    let release = |a: u64, e: u64| {
        // Pages armed through the host: writable, then their host bits
        // cleared (`hosted::disarm`), before anything else is made
        // writable (a writable page keeping its bit would hide writes from
        // front end 2).
        if host {
            crate::hosted::disarm(a, e - a);
        }
        protect_regions(a, e, PAGE_READWRITE, false);
        let mut q = a;
        while q < e {
            if let Some(c) = chunk(q, false) {
                slot(c, q).fetch_and(!(ST_ARMED | ST_VALID | ST_BUSY | ST_CLEAN), Ordering::AcqRel);
                clear_harmed(c, idx(q));
                flag(c, idx(q));
            }
            q += PAGE;
        }
    };
    let mut run: Option<(u64, u64)> = None;
    let mut p = lo;
    while p < hi {
        let Some(c) = chunk(p, false) else {
            if let Some((a, e)) = run.take() {
                release(a, e);
            }
            p = ((p >> CHUNK_SHIFT) + 1) << CHUNK_SHIFT;
            continue;
        };
        let s = slot(c, p);
        let took = loop {
            let cur = s.load(Ordering::Acquire);
            if cur & ST_BUSY != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cur & ST_ARMED == 0 {
                break false;
            }
            if s.compare_exchange(cur, cur | ST_BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                break true;
            }
        };
        match (took, run) {
            (true, Some((a, e))) if e == p => run = Some((a, p + PAGE)),
            (true, r) => {
                if let Some((a, e)) = r {
                    release(a, e);
                }
                run = Some((p, p + PAGE));
            }
            (false, Some((a, e))) => {
                release(a, e);
                run = None;
            }
            (false, None) => {}
        }
        p += PAGE;
    }
    if let Some((a, e)) = run {
        release(a, e);
    }
}

/// A guest commit, decommit or protection change of [base, base+len): its
/// pages are no longer armed or valid (the new protection is the guest's).
pub fn remapped(base: u64, len: u64) {
    if !tracking() || len == 0 {
        return;
    }
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE));
    let mut p = lo;
    while p < hi {
        let Some(c) = chunk(p, false) else {
            p = ((p >> CHUNK_SHIFT) + 1) << CHUNK_SHIFT;
            continue;
        };
        let s = slot(c, p);
        loop {
            let cur = s.load(Ordering::Acquire);
            if cur & ST_BUSY != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cur & (ST_ARMED | ST_VALID | ST_CLEAN | ST_GUEST_RO | ST_GPU_W) == 0 || s.compare_exchange(cur, cur & !(ST_ARMED | ST_VALID | ST_CLEAN | ST_GUEST_RO | ST_GPU_W), Ordering::AcqRel, Ordering::Acquire).is_ok() {
                break;
            }
        }
        // (Its host bit goes with the change: `settled`.)
        clear_harmed(c, idx(p));
        // Uncommitted pages a take skipped have no attention: committing
        // them comes here.
        flag(c, idx(p));
        if is_dirty(c, idx(p)) {
            undirty(c, idx(p));
            if let Some(m) = mirror::DIRTY.lock().as_mut() {
                m.remove(&p);
            }
            mirror::OWN_STATS[mirror::O_REMAP_DROPS].fetch_add(1, Ordering::Relaxed);
        }
        if mirror_mode() {
            mirror::baseline_drop(p, p + PAGE);
            // The remap set the page's protection anew; batches submitted
            // before it wrote the old mapping (`apply_masks` drops theirs).
            clear_gprot(c, idx(p));
            c.rseq[idx(p)].store(crate::gpu::exec::next_seq(), Ordering::Release);
        }
        p += PAGE;
    }
    STATS[S_RESETS].fetch_add(1, Ordering::Relaxed);
}

/// A mapping or protection change of [base, base+len) is done (called under
/// `remap_guard`): its page states are reset (`remapped`), now that the
/// change set the pages' protection (a page marked armed and clean but
/// writable would hide CPU writes from every later take; one reset before
/// the change left armed pages read-only and unmarked until it landed).
pub fn settled(base: u64, len: u64) {
    #[cfg(unix)]
    crate::platform::write_watch::remapped(base, len);
    remapped(base, len);
    crate::hosted::forget(base, len);
    on_memory!(b => b.remap_settled(GuestRange { start: base, size: len }));
}

/// An access violation at `addr` (`write`: a write): handled when it is a
/// write to a page we armed (it becomes writable and device-invalid) or one
/// that another thread disarmed meanwhile. Called by the exception handler
/// before anything else; takes no lock a faulting thread of ours could hold
/// (the table's read lock only).
/// Whether recovery can wait for GPU ownership/readback. The Linux fault dispatcher sends
/// these to independent workers so a wait cannot block the faults of a GPU worker.
#[cfg(unix)]
pub fn fault_may_wait(addr: u64) -> bool {
    mirror_mode() && chunk(addr, false).is_some_and(|c| is_gprot(c, idx(addr)) || is_dirty(c, idx(addr)))
}

pub fn on_fault(addr: u64, write: bool) -> bool {
    #[cfg(unix)]
    let _remap = LINUX_DIRECT.load(Ordering::Acquire).then(|| arm_read(false));
    use crate::platform::os::Win32::System::Memory::PAGE_READWRITE;
    if !tracking() {
        return false;
    }
    let page = addr & !(PAGE - 1);
    // Mirror mode: a page with GPU-written dwords guest memory lacks gets
    // them first (any access); a page owned by batches in flight waits for
    // them (lazy write-backs: `settle`).
    if mirror_mode() {
        if let Some(c) = chunk(page, false) {
            if is_gprot(c, idx(page)) {
                return mirror::settle(page, true);
            }
            if is_dirty(c, idx(page)) {
                return mirror::release_dirty(page, true);
            }
        }
        // Settled by another thread between the fault and these checks:
        // the access may be retried when the page now allows it.
        if !write && readable_now(page) {
            STATS[S_RACES].fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    if !write {
        return false;
    }
    let Some(c) = chunk(page, false) else { return false };
    let s = slot(c, page);
    loop {
        let cur = s.load(Ordering::Acquire);
        if cur & ST_BUSY != 0 {
            // Armed or disarmed by another thread right now: retry after.
            std::hint::spin_loop();
            continue;
        }
        if cur & ST_ARMED == 0 {
            // Disarmed meanwhile (the write can be retried) or not ours.
            if plain_rw(page, PAGE) {
                STATS[S_RACES].fetch_add(1, Ordering::Relaxed);
                return true;
            }
            return false;
        }
        if s.compare_exchange(cur, cur | ST_BUSY, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            // (Armed through the host, whose bit is gone without its
            // answer: none expected.)
            if clear_harmed(c, idx(page)) {
                HOST_STATS[H_IN_PROCESS].fetch_add(1, Ordering::Relaxed);
            }
            if traced(page) {
                let rip = FAULT_RIP.with(|r| r.get());
                let at = if rip >= crate::mem::GUEST_BASE && rip < crate::mem::GUEST_END { crate::exception::describe_guest(rip) } else { crate::exception::host_symbol(rip) };
                trace_event(page, format_args!("CPU write fault at {at} (state {cur:#x})"));
            }
            // Mirror mode: the page's bytes before the CPU's writes (the
            // mirror's from the CPU's side) for its next copy there.
            if mirror_mode() && cur & ST_VALID != 0 {
                mirror::baseline_snap(page);
            }
            protect(page, PAGE, PAGE_READWRITE);
            // Written again soon after the last write: volatile from now on.
            let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u32 + 1;
            let volatile = note_write_fault(c, idx(page), frame);
            s.store((cur & !(ST_ARMED | ST_VALID | ST_BUSY | ST_CLEAN)) | if volatile { ST_VOLATILE } else { 0 }, Ordering::Release);
            flag(c, idx(page));
            STATS[S_FAULTS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
}

/// Statistics of `take_written`: [calls, pages reported, pages armed, pages
/// walked (committed), region queries, reports of unarmable pages].
pub static TAKE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The 4 KiB pages of [base, base+size) the CPU may have written since they
/// were last taken (section-backed memory: `mem::take_written`), into `out`.
/// Reported pages are marked clean and armed (read-only), so their next
/// write faults and clears the mark; volatile and host-class pages, and
/// pages a file read is writing, stay unarmed and are always reported.
pub fn take_written(base: u64, size: u64, out: &mut Vec<u64>) -> Option<()> {
    #[cfg(unix)]
    if crate::platform::write_watch::enabled() { return crate::platform::write_watch::take(base, size, out); }
    // Match uffd: a commit/remap must not flag a page between a cached Uncommitted
    // region query and clear_attn below, which would discard the new mapping's dirtiness.
    #[cfg(unix)]
    let _mapping = arm_guard();
    if size == 0 {
        return Some(());
    }
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(size).next_multiple_of(PAGE));
    let first = out.len();
    let epoch = crate::gpu::precache::epoch() as u32;
    let frame = crate::gpu::FRAMES.load(Ordering::Relaxed) as u32 + 1;
    let full = take_full();
    // The run of pages to arm, [a, e), armed with one call per region.
    let mut run: Option<(u64, u64)> = None;
    let mut armed = 0;
    let flush = |run: &mut Option<(u64, u64)>, armed: &mut u64| {
        if let Some((a, e)) = run.take() {
            *armed += arm_with(a, e - a, 0);
        }
    };
    // Uncommitted regions are skipped whole (write watching never reported
    // them; partially resident textures span ~1 TiB of them): no pages to
    // report, no table chunks made, their attention cleared until a commit.
    let (mut region_end, mut region) = (lo, RegionKind::Other);
    let (mut walked, mut queries, mut unarmed) = (0u64, 0u64, 0u64);
    // Hosted: each chunk's pages the host answered are flagged first.
    let host = via_host();
    let mut seen = u64::MAX;
    let mut p = lo;
    while p < hi {
        let chunk_end = (((p >> CHUNK_SHIFT) + 1) << CHUNK_SHIFT).min(hi);
        let c = match chunk(p, false) {
            Some(c) => c,
            None => {
                if p >= region_end {
                    (region_end, region) = region_kind(p, hi);
                    queries += 1;
                }
                if region == RegionKind::Uncommitted {
                    flush(&mut run, &mut armed);
                    p = region_end;
                    continue;
                }
                chunk(p, true)?
            }
        };
        if host && p >> CHUNK_SHIFT != seen {
            seen = p >> CHUNK_SHIFT;
            reconcile(c, seen << CHUNK_SHIFT);
        }
        // Only pages flagged for attention can be other than clean.
        let Some(q) = (if full { Some(p) } else { next_flagged(c, p, chunk_end) }) else {
            flush(&mut run, &mut armed);
            p = chunk_end;
            continue;
        };
        if q != p {
            flush(&mut run, &mut armed);
            p = q;
        }
        if p >= region_end {
            (region_end, region) = region_kind(p, hi);
            queries += 1;
        }
        if region == RegionKind::Uncommitted {
            flush(&mut run, &mut armed);
            let e = region_end.min(chunk_end);
            clear_attn(c, p, e);
            p = e;
            continue;
        }
        let i = idx(p);
        walked += 1;
        let mut s = c.pages[i].load(Ordering::Acquire);
        if s & (ST_VOLATILE | ST_HOST | ST_BUSY) == ST_VOLATILE && frame.wrapping_sub(c.vol_until[i].load(Ordering::Acquire)) as i32 >= 0 {
            // Its stay unarmed is over: tracked again (reported and armed
            // below; written again soon, it turns volatile for longer).
            if c.pages[i].compare_exchange(s, s & !ST_VOLATILE, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                s &= !ST_VOLATILE;
                STATS[S_VOL_REARMED].fetch_add(1, Ordering::Relaxed);
            }
        }
        let unarmable = s & (ST_VOLATILE | ST_HOST) != 0 || c.writing[i].load(Ordering::Acquire) != 0;
        if unarmable {
            // Not tracked: written as far as anyone knows, reported once per
            // synchronization epoch (the title orders its writes for our
            // commands before an epoch ends; write watching reported a page
            // once per write). Its attention stays.
            if c.stamp[i].swap(epoch, Ordering::AcqRel) != epoch {
                out.push(p);
                unarmed += 1;
            }
        } else {
            // Attention cleared before the page is made clean: a fault
            // after this flags it again.
            c.attn[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::AcqRel);
            let s = c.pages[i].load(Ordering::Acquire);
            if !(s & ST_CLEAN != 0 && s & (ST_ARMED | ST_GUEST_RO) != 0) {
                out.push(p);
                // Clean before armed: a write in between needs no fault, as
                // the caller reads the memory after this returns.
                c.pages[i].fetch_or(ST_CLEAN, Ordering::AcqRel);
            }
        }
        // Runs of pages to arm (clean, neither armed nor known unwritable;
        // pages left unarmed are flagged again by `arm_with`).
        let want = !unarmable && c.pages[i].load(Ordering::Acquire) & (ST_ARMED | ST_CLEAN | ST_GUEST_RO) == ST_CLEAN;
        if want {
            run = Some(match run {
                Some((a, e)) if e == p => (a, p + PAGE),
                mut other => {
                    flush(&mut other, &mut armed);
                    (p, p + PAGE)
                }
            });
        } else {
            flush(&mut run, &mut armed);
        }
        p += PAGE;
    }
    flush(&mut run, &mut armed);
    TAKE_STATS[0].fetch_add(1, Ordering::Relaxed);
    TAKE_STATS[1].fetch_add((out.len() - first) as u64, Ordering::Relaxed);
    TAKE_STATS[2].fetch_add(armed, Ordering::Relaxed);
    TAKE_STATS[3].fetch_add(walked, Ordering::Relaxed);
    TAKE_STATS[4].fetch_add(queries, Ordering::Relaxed);
    TAKE_STATS[5].fetch_add(unarmed, Ordering::Relaxed);
    Some(())
}

/// GPU work writes `writes` of guest memory where it lives (in place
/// through an import, a shadow's merge, a fill, a CP write): the mirror's
/// copies of those pages are stale (with section-backed memory such pages
/// may be in the mirror; the writes bypass the guest view's protection).
pub fn gpu_wrote(writes: &crate::gpu::ranges::Ranges) {
    if !enabled() || writes.is_empty() {
        return;
    }
    let mut stale = 0;
    for (a, n) in writes.iter() {
        let (lo, hi) = ((a & !(PAGE - 1)).max(MIRROR_BASE), a.saturating_add(n).next_multiple_of(PAGE).min(MIRROR_END));
        let mut p = lo;
        while p < hi {
            match chunk(p, false) {
                Some(c) => {
                    if c.pages[idx(p)].fetch_update(Ordering::AcqRel, Ordering::Acquire, |s| Some((s & !ST_VALID) | ST_GPU_W)).is_ok_and(|s| s & ST_VALID != 0) {
                        stale += 1;
                    }
                    p += PAGE;
                }
                None => p = ((p >> CHUNK_SHIFT) + 1) << CHUNK_SHIFT,
            }
        }
    }
    STATS[S_GPU_INVAL].fetch_add(stale, Ordering::Relaxed);
}

/// What a read-only binding may do with a page (`page`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Page {
    /// The mirror holds it (uploaded by a submitted batch).
    Ready,
    /// A batch not submitted yet uploads it (usable by that batch only).
    Pending,
    /// It needs an upload (`claim_pages`).
    Upload,
    /// Host class, volatile or busy: not from the mirror.
    Refuse,
    /// GPU work writes it in guest memory (`ST_GPU_W`): not from the mirror.
    GpuWritten,
}

/// `DS_RES_GPU_PAGES=1`: pages GPU work writes in guest memory stay in the
/// mirror (uploaded again after each such write; A/B).
pub(crate) fn gpu_pages_kept() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("DS_RES_GPU_PAGES").ok().as_deref() == Some("1"))
}

/// The page holding `addr` for a read-only binding.
pub fn page(addr: u64) -> Page {
    let Some(c) = chunk(addr, false) else { return Page::Upload };
    let i = idx(addr);
    let s = c.pages[i].load(Ordering::Acquire);
    if s & (ST_HOST | ST_VOLATILE | ST_BUSY) != 0 || c.writing[i].load(Ordering::Acquire) != 0 {
        return Page::Refuse;
    }
    if s & ST_GPU_W != 0 && !gpu_pages_kept() {
        return Page::GpuWritten;
    }
    let seq = c.seqs[i].load(Ordering::Acquire);
    if seq == PENDING {
        Page::Pending
    } else if s & (ST_VALID | ST_ARMED) == ST_VALID | ST_ARMED && seq != 0 {
        Page::Ready
    } else {
        Page::Upload
    }
}

/// Claims the uploads of `pages` (ascending, each `Page::Upload` when
/// looked at): their uploads become pending and they are armed (read-only,
/// device-valid), so the caller may copy them out. Returns how many were
/// claimed, in order: the caller uploads those and gives up on the rest.
pub fn claim_pages(pages: &[u64]) -> usize {
    // Take the uploads (stop at the first another thread holds).
    let mut taken = 0;
    for &p in pages {
        let c = chunk(p, true).expect("chunk");
        let i = idx(p);
        let cur = c.seqs[i].load(Ordering::Acquire);
        if cur == PENDING || c.seqs[i].compare_exchange(cur, PENDING, Ordering::AcqRel, Ordering::Acquire).is_err() {
            break;
        }
        taken += 1;
    }
    // Arm them, contiguous runs with one call each (pages still armed are
    // unchanged since: valid again).
    let mut k = 0;
    while k < taken {
        let mut e = k + 1;
        while e < taken && pages[e] == pages[e - 1] + PAGE {
            e += 1;
        }
        arm(pages[k], pages[e - 1] + PAGE - pages[k]);
        k = e;
    }
    // The claim holds up to the first page that could not be armed; the
    // pages after it are given up (never back to an older upload: device
    // memory may hold a copy older than what the host has now).
    let mut n = 0;
    for (j, &p) in pages[..taken].iter().enumerate() {
        let c = chunk(p, false).expect("chunk");
        let i = idx(p);
        let s = c.pages[i].load(Ordering::Acquire);
        let ok = j == n
            && s & ST_ARMED != 0
            && s & (ST_HOST | ST_VOLATILE) == 0
            && c.writing[i].load(Ordering::Acquire) == 0;
        if ok {
            c.pages[i].fetch_or(ST_VALID, Ordering::AcqRel);
            n += 1;
        } else {
            c.pages[i].fetch_and(!ST_VALID, Ordering::AcqRel);
            uncur(c, i);
            c.seqs[i].store(0, Ordering::Release);
        }
    }
    STATS[S_CLAIMED].fetch_add(n as u64, Ordering::Relaxed);
    n
}

/// A write that cannot fault (a file read into guest memory) begins over
/// [base, base+len): its pages in the mirror's span are disarmed and stay
/// out of the mirror until `host_write_end`.
pub fn host_write_begin(base: u64, len: u64) {
    #[cfg(unix)]
    if crate::platform::write_watch::enabled() { crate::platform::write_watch::host_write(base, len, true); return; }
    if !tracking() || len == 0 {
        return;
    }
    // Residency alone arms only the mirror's span; section-backed memory's
    // write tracking arms all guest memory, the mixed range's its views.
    for (lo, hi) in tracked_parts(base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE)) {
        host_write_begin_in(lo, hi);
    }
}

pub(crate) fn host_write_begin_in(lo: u64, hi: u64) {
    if lo >= hi {
        return;
    }
    // Mirror mode: GPU-written dwords first (a file read may cover pages in
    // part).
    mirror::release_range(lo, hi - lo);
    let mut p = lo;
    while p < hi {
        if let Some(c) = chunk(p, true) {
            c.writing[idx(p)].fetch_add(1, Ordering::AcqRel);
            c.pages[idx(p)].fetch_and(!ST_CLEAN, Ordering::AcqRel);
            flag(c, idx(p));
        }
        p += PAGE;
    }
    disarm_range(lo, hi);
    STATS[S_HOST_WRITES].fetch_add(1, Ordering::Relaxed);
    STATS[S_HOST_WRITE_PAGES].fetch_add((hi - lo) / PAGE, Ordering::Relaxed);
}

/// A kernel-mode write into [base, base+len) failed (`mem::kernel_io`): its
/// armed pages are made writable again before it is retried.
pub fn disarm_for_host(base: u64, len: u64) {
    if !tracking() || len == 0 {
        return;
    }
    for (lo, hi) in tracked_parts(base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE)) {
        disarm_range(lo, hi);
    }
}

/// The tracking states of [base, base+len)'s pages (diagnostics).
pub fn describe(base: u64, len: u64) -> String {
    if !tracking() {
        return "no write tracking".into();
    }
    let (lo, hi) = (base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE));
    // armed, clean, guest read-only, busy, being written, volatile, host class
    let mut n = [0u64; 7];
    let bits = [ST_ARMED, ST_CLEAN, ST_GUEST_RO, ST_BUSY, 0, ST_VOLATILE, ST_HOST];
    let mut p = lo;
    while p < hi {
        if let Some(c) = chunk(p, false) {
            let i = idx(p);
            let s = c.pages[i].load(Ordering::Acquire);
            for (k, &b) in bits.iter().enumerate() {
                if b != 0 && s & b != 0 {
                    n[k] += 1;
                }
            }
            if c.writing[i].load(Ordering::Acquire) != 0 {
                n[4] += 1;
            }
        }
        p += PAGE;
    }
    format!(
        "{} pages: armed {}, clean {}, guest read-only {}, busy {}, being written {}, volatile {}, host class {}",
        (hi - lo) / PAGE,
        n[0],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6]
    )
}

/// The write announced by `host_write_begin(base, len)` ended: its pages
/// may be armed again (the mirror's copies of them are stale).
pub fn host_write_end(base: u64, len: u64) {
    #[cfg(unix)]
    if crate::platform::write_watch::enabled() { crate::platform::write_watch::host_write(base, len, false); return; }
    if !tracking() || len == 0 {
        return;
    }
    for (lo, hi) in tracked_parts(base & !(PAGE - 1), base.saturating_add(len).next_multiple_of(PAGE)) {
        host_write_end_in(lo, hi);
    }
}

pub(crate) fn host_write_end_in(lo: u64, hi: u64) {
    let mut p = lo;
    while p < hi {
        if let Some(c) = chunk(p, false) {
            let i = idx(p);
            c.pages[i].fetch_and(!ST_VALID, Ordering::AcqRel);
            let _ = c.writing[i].fetch_update(Ordering::AcqRel, Ordering::Acquire, |w| w.checked_sub(1));
        }
        p += PAGE;
    }
}

/// The batch that uploads `pages` was submitted as `seq`.
pub fn submitted(pages: &[u64], seq: u64) {
    for &p in pages {
        if let Some(c) = chunk(p, false) {
            let _ = c.seqs[idx(p)].compare_exchange(PENDING, seq, Ordering::AcqRel, Ordering::Acquire);
        }
    }
}

/// The batch that would have uploaded `pages` was dropped: they need an
/// upload again.
pub fn dropped(pages: &[u64]) {
    for &p in pages {
        if let Some(c) = chunk(p, false) {
            let i = idx(p);
            if c.seqs[i].compare_exchange(PENDING, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                c.pages[i].fetch_and(!ST_VALID, Ordering::AcqRel);
                uncur(c, i);
            }
        }
    }
}

/// Status line.
/// The write tracking of the mixed range's view windows (`mem::views_state`):
/// its takes, reports, arming, faults and volatility.
pub fn view_census() -> String {
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let t: Vec<u64> = TAKE_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let h: Vec<u64> = HOST_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        " (pages visited {}, {} of the reports for pages left unarmed (volatile, or a file read writing them: once per epoch), {} pages armed in {} calls ({:.1} us each); write faults {} here, {} answered by the host ({} of them read from its ring); {} turned volatile, {} armed again after their stay, {} levels reset after a quiet stay)",
        t[3],
        t[5],
        t[2],
        v[S_PROTECTS],
        v[S_PROTECT_NS] as f64 / v[S_PROTECTS].max(1) as f64 / 1000.0,
        v[S_FAULTS],
        h[H_ANSWERED],
        v[S_HOST_FAULTS],
        v[S_VOLATILE],
        v[S_VOL_REARMED],
        v[S_VOL_DECAYED]
    )
}

/// Lightweight relay counters; no page walks or GPU synchronization.
#[cfg(unix)]
pub fn dirty_counters() -> [u64; 2] {
    if crate::platform::write_watch::enabled() { return [crate::platform::write_watch::counters()[2], 0]; }
    [TAKE_STATS[1].load(Ordering::Relaxed), TAKE_STATS[5].load(Ordering::Relaxed)]
}

pub fn status() -> String {
    let v: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    // Section-backed memory's write tracking (with residency too), then
    // residency's line.
    let mut out = String::new();
    if crate::sections::on() {
        let t: Vec<u64> = TAKE_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        out = format!(
            "    write tracking by protection (sections): {} takes visited {} pages ({} region queries), reported {} ({} of them unarmable: once per epoch), armed {} ({} left for other protections); {} write faults ({} races){}, {} turned volatile ({} armed again after their stay), {} host class; {} arming calls ({:.1} us each), {} disarming calls ({:.1} us each); {} host writes ({} pages); {} remaps; {}; {:.0} MiB zeroed for new mappings (direct {:.0}); {} imports without an alias slot ({} alias views bridged); kernel-mode accesses retried {} ({} retries, {} failed for good); unmapped with GPU writes pending {} (direct {}), mapped again while pending {} ({} waited for)\n",
            t[0],
            t[3],
            t[4],
            t[1],
            t[5],
            t[2],
            v[S_OTHER_PROT],
            v[S_FAULTS],
            v[S_RACES],
            if via_host() {
                let h: Vec<u64> = HOST_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
                format!(
                    " handled here; armed through the host: {} pages the host answered (or disarmed) found by takes ({} chunk scans), {} joined (armed through the host by another), {} answered before their marks, {} faults on them that reached us, {} armings that failed",
                    h[H_ANSWERED], h[H_SCANS], h[H_JOINED], h[H_LOST], h[H_IN_PROCESS], h[H_FAILED]
                )
            } else {
                String::new()
            },
            v[S_VOLATILE],
            v[S_VOL_REARMED],
            v[S_HOSTED],
            v[S_PROTECTS],
            v[S_PROTECT_NS] as f64 / v[S_PROTECTS].max(1) as f64 / 1000.0,
            v[S_UNPROTECTS],
            v[S_UNPROTECT_NS] as f64 / v[S_UNPROTECTS].max(1) as f64 / 1000.0,
            v[S_HOST_WRITES],
            v[S_HOST_WRITE_PAGES],
            v[S_RESETS],
            crate::sections::split_line(),
            (crate::sections::zeroed().0 + crate::sections::zeroed().1) as f64 / (1u64 << 20) as f64,
            crate::sections::zeroed().0 as f64 / (1u64 << 20) as f64,
            crate::gpu::exec::alias_misses(),
            crate::mem::BRIDGES.load(Ordering::Relaxed),
            crate::mem::KERNEL_IO[0].load(Ordering::Relaxed),
            crate::mem::KERNEL_IO[1].load(Ordering::Relaxed),
            crate::mem::KERNEL_IO[2].load(Ordering::Relaxed),
            crate::mem::PENDING_STATS[0].load(Ordering::Relaxed),
            crate::mem::PENDING_STATS[1].load(Ordering::Relaxed),
            crate::mem::PENDING_STATS[2].load(Ordering::Relaxed),
            crate::mem::PENDING_STATS[3].load(Ordering::Relaxed)
        );
    }
    if !wanted() {
        return out;
    }
    let refused: Vec<String> = REFUSE_NAMES.iter().zip(REFUSED.iter()).map(|(n, c)| format!("{n} {}", c.load(Ordering::Relaxed))).collect();
    out + &format!(
        "    residency ({}): {} bindings from the mirror ({} pages), {} pages uploaded, {} made stale by GPU writes; {} pages armed, {} write faults ({} races), {} volatile, {} host class; {} arming calls ({:.1} us each), {} disarming calls ({:.1} us each); {} host writes ({} pages); {} mirror pages backed, {} uploads, {} readbacks, {} remaps; refused: {}\n",
        if enabled() { "on" } else { "off" },
        v[S_BINDS],
        v[S_BIND_PAGES],
        v[S_CLAIMED],
        v[S_GPU_INVAL],
        v[S_ARMED],
        v[S_FAULTS],
        v[S_RACES],
        v[S_VOLATILE],
        v[S_HOSTED],
        v[S_PROTECTS],
        v[S_PROTECT_NS] as f64 / v[S_PROTECTS].max(1) as f64 / 1000.0,
        v[S_UNPROTECTS],
        v[S_UNPROTECT_NS] as f64 / v[S_UNPROTECTS].max(1) as f64 / 1000.0,
        v[S_HOST_WRITES],
        v[S_HOST_WRITE_PAGES],
        v[S_BACKED],
        v[S_UPLOADS],
        v[S_READBACKS],
        v[S_RESETS],
        refused.join(", ")
    )
}

pub(crate) static MODE2: AtomicBool = AtomicBool::new(false);

/// Mirror mode is on (`DS_RESIDENT=2` and its self-test passed).
pub fn mirror_mode() -> bool {
    MODE2.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn is_gprot(c: &Chunk, i: usize) -> bool {
    c.gprot[i >> 6].load(Ordering::Acquire) & (1u64 << (i & 63)) != 0
}

#[inline]
pub(crate) fn clear_gprot(c: &Chunk, i: usize) {
    if is_gprot(c, i) {
        c.gprot[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::AcqRel);
    }
}

#[inline]
pub(crate) fn is_dirty(c: &Chunk, i: usize) -> bool {
    c.gdirty[i >> 6].load(Ordering::Acquire) & (1u64 << (i & 63)) != 0
}

#[inline]
pub(crate) fn undirty(c: &Chunk, i: usize) {
    c.gdirty[i >> 6].fetch_and(!(1u64 << (i & 63)), Ordering::AcqRel);
}
