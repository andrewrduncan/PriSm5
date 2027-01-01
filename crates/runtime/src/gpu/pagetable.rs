//! The guest page table of GPU-resolved chains (RENDERER.md "GPU-resolved
//! item passes"; `rdna::translate::Spec::gpu_loads`, `gpu_res`): per 4 KiB
//! guest page of [PT_BASE, PT_END) a u64, the device address where the
//! page's contents are for the GPU, 0 where the table maps nothing (shaders
//! read 0 there). Addresses outside that span go through a directory of 2 MiB blocks
//! (`PT_DIR`) to leaves made as memory there is first mapped. The entries are the import windows of guest memory
//! (`exec::import_span`): mapped when a window is imported, cleared when it
//! is dropped after a remap.
//!
//! A page front end 2 holds current in the mirror is read there instead, in
//! video memory (`point_at_mirror`, before each command that reads through
//! the table at addresses it computes).
//!
//! Updates are queued (`map`, `unmap`) and copied into the table by a command
//! buffer submitted on the main queue right before the next batch
//! (`submit_pending`, from `exec::submit_batch`, which runs in sequence
//! order): a batch queued after an update sees it, as does every later one.
//! Batches dropped from the table's windows still run against the old
//! windows' memory, which stays until no batch can use it (`exec`'s
//! graveyard).

use crate::gpu::hal;

use parking_lot::Mutex;
#[cfg(gpu_vulkan)]
use rdna::translate::{block_table, block_zero};
use rdna::translate::{PT_BASE, PT_DIR, PT_DIR_SHIFT, PT_END, PT_FEEDBACK, PT_FLAGS, PT_IN_MIRROR, PT_KNOWN, PT_MIRROR, PT_PAGE_SHIFT, PT_MISSES, PT_MISS_FLOOR, PT_MISS_MIX, PT_MISS_SLOTS, PT_REGIONS, PT_REGION_SHIFT, PT_SPACE};
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE: u64 = 1 << PT_PAGE_SHIFT;
const PAGES: u64 = (PT_END - PT_BASE) >> PT_PAGE_SHIFT;
/// The table's size (8 bytes per page), then the feedback words' address, then the directory.
pub const BYTES: u64 = PT_DIR + (PT_SPACE >> PT_DIR_SHIFT) * 8;
const _: () = assert!(PT_DIR == PAGES * 8 + 256);
// (Memory a title can have and the directory does not cover reads 0 in every program.)
const _: () = assert!(PT_SPACE == crate::mem::GUEST_END && PT_SPACE % (1 << PT_DIR_SHIFT) == 0);
/// Entries of a leaf (4 KiB).
const LEAF: u64 = 1 << (PT_DIR_SHIFT - PT_PAGE_SHIFT);
/// Leaves made at a time (4 MiB, mapping 2 GiB of guest memory).
const POOL_LEAVES: u64 = 1024;
/// Bytes the pools and the table are longer than their entries: programs load an entry together
/// with the one behind it (`rdna`'s `load_entries`) and drop the second where it belongs to another
/// leaf, and behind the last one too nothing unmapped may lie.
pub(super) const PAST: u64 = 8;

/// The regions programs report reading (`PT_REGION_SHIFT`), and the feedback words with theirs.
const REGIONS: usize = ((PT_END - PT_BASE) >> PT_REGION_SHIFT) as usize;
const FEEDBACK_BYTES: u64 = rdna::translate::PT_CHUNK_READS + 4 * rdna::translate::PT_COUNT_CHUNKS;
const _: () = assert!(rdna::translate::PT_CHUNK_READS == PT_REGIONS + 4 * REGIONS as u64);
const REGION_PAGES: u64 = 1 << (PT_REGION_SHIFT - PT_PAGE_SHIFT);

/// The regions programs were found to read, 64 a word (`note_regions`).
static KNOWN: [AtomicU64; REGIONS.div_ceil(64)] = [const { AtomicU64::new(0) }; REGIONS.div_ceil(64)];

/// Whether programs read the region of the table's page `page`.
fn known(page: u64) -> bool {
    let r = (page / REGION_PAGES) as usize;
    KNOWN[r / 64].load(Ordering::Relaxed) >> (r % 64) & 1 != 0
}

/// Whether the page at guest `a` (`resident::holds`) counts as read by programs that compute
/// addresses: found to be (`known`), or of an opened window. A program reports the regions it read
/// within the table alone, and a window's lie past it: its pages would never be checked for CPU
/// writes, and what the card wrote before would be read for good.
fn read_by_address(a: u64) -> bool {
    a >= super::resident::MIRROR_END || known(super::resident::page_no(a))
}

/// Whether programs were found to read any region of guest [start, end) through the table
/// (`KNOWN`, from the feedback words). No binding names such memory, so no use of it stamps its
/// import window (`exec::read_through_table` asks here as well as after misses).
pub(super) fn programs_read(start: u64, end: u64) -> bool {
    let (a, b) = (start.max(PT_BASE), end.min(PT_END));
    a < b && ((a - PT_BASE) >> PT_REGION_SHIFT..=(b - 1 - PT_BASE) >> PT_REGION_SHIFT).any(|r| KNOWN[r as usize / 64].load(Ordering::Relaxed) >> (r % 64) & 1 != 0)
}

/// The regions programs were found to read, as ranges of guest memory.
pub(super) fn regions_read() -> Vec<(u64, u64)> {
    let region = |r: u64| (PT_BASE + (r << PT_REGION_SHIFT), PT_BASE + ((r + 1) << PT_REGION_SHIFT));
    let bits = |(k, w): (usize, &AtomicU64)| {
        let w = w.load(Ordering::Relaxed);
        (0..64u64).filter(move |b| w >> b & 1 != 0).map(move |b| region(64 * k as u64 + b))
    };
    KNOWN.iter().enumerate().flat_map(bits).collect()
}

/// Forgets `regions` (`regions_read`'s), which the title has nothing mapped in: their entries are
/// empty, and those made there later ask `known` again. The feedback word first, or the next flip
/// would take the old report for a new one (`note_regions`).
pub(super) fn forget_regions(regions: &[(u64, u64)]) {
    let table = TABLE.get().and_then(|t| t.as_ref());
    for &(a, _) in regions {
        let r = ((a - PT_BASE) >> PT_REGION_SHIFT) as usize;
        if let Some(t) = table {
            // SAFETY: the region's host-visible word, as `note_regions` reads it.
            unsafe { std::ptr::write_volatile(t.feedback.add(PT_REGIONS as usize / 4 + r), 0) };
        }
        let _p = PENDING.lock();
        KNOWN[r / 64].fetch_and(!(1 << (r % 64)), Ordering::Relaxed);
    }
}

#[cfg(test)]
#[test]
fn a_region_programs_reported_is_read_and_no_other() {
    // (A region near the span's end, which no other test uses.)
    let size = 1u64 << PT_REGION_SHIFT;
    let a = PT_END - 3 * size;
    let r = ((a - PT_BASE) >> PT_REGION_SHIFT) as usize;
    assert!(!programs_read(a, a + size));
    KNOWN[r / 64].fetch_or(1 << (r % 64), Ordering::Relaxed);
    assert!(programs_read(a, a + size) && programs_read(a - size, a + 1) && programs_read(a + size - 1, a + 4 * size));
    assert!(!programs_read(a + size, a + 2 * size) && !programs_read(a - size, a), "beside it");
    assert!(!programs_read(a, a) && !programs_read(PT_END, PT_END + size) && !programs_read(0, PT_BASE), "empty, or outside the table");
    assert!(regions_read().contains(&(a, a + size)));
    forget_regions(&[(a, a + size)]);
    assert!(!programs_read(a, a + size) && !regions_read().contains(&(a, a + size)), "forgotten");
}

/// Diagnosis (`DS_PT_COUNT=1`, `rdna::translate::pt_count`): lookups through the table by 64 MiB
/// chunk of guest memory, as programs counted them, read once a flip (`count_lookups`): [all, in
/// chunks a slot holds now (chunk table step 3), in chunks whose slot was thrown out].
pub static LOOKUPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Adds what programs counted since the last flip (`DS_PT_COUNT=1`); every 30 flips a line with the
/// totals, by which a screen's flips are told apart.
pub fn count_lookups() {
    if !rdna::translate::pt_count() {
        return;
    }
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return };
    static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let mut last = LAST.lock();
    let n = rdna::translate::PT_COUNT_CHUNKS as usize;
    if last.len() != n {
        *last = vec![0; n];
    }
    let mut sum = [0u64; 3];
    for c in 0..n {
        // SAFETY: host-visible u32s the shaders add to (`PT_CHUNK_READS`).
        let now = unsafe { std::ptr::read_volatile(t.feedback.add(rdna::translate::PT_CHUNK_READS as usize / 4 + c)) };
        let d = now.wrapping_sub(last[c]) as u64;
        last[c] = now;
        if d == 0 {
            continue;
        }
        sum[0] += d;
        match super::resident::chunk_slot((c as u64) << rdna::translate::PT_COUNT_SHIFT) {
            Some(true) => sum[1] += d,
            Some(false) => sum[2] += d,
            None => {}
        }
    }
    for (c, v) in LOOKUPS.iter().zip(sum) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    let flip = super::FRAMES.load(Ordering::Relaxed);
    if flip % 30 == 0 {
        let v: Vec<u64> = LOOKUPS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        crate::info!("gpu: guest page table lookups at flip {flip} (a sample: one page in {}): {} in all, {} in chunks a slot holds, {} in chunks thrown out of their slot", rdna::translate::PT_COUNT_SAMPLE, v[0], v[1], v[2]);
    }
}

/// Once a flip: the regions programs reported since, known from now on: their entries say so, and
/// their pages are checked and read in the mirror (`point_at_mirror`).
pub fn note_regions() {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return };
    for (k, w) in KNOWN.iter().enumerate() {
        for b in 0..64.min(REGIONS - k * 64) {
            let r = k * 64 + b;
            // SAFETY: host-visible words the shaders store 1 into.
            if w.load(Ordering::Relaxed) >> b & 1 != 0 || unsafe { std::ptr::read_volatile(t.feedback.add(PT_REGIONS as usize / 4 + r)) } == 0 {
                continue;
            }
            let first = r as u64 * REGION_PAGES;
            // (Nothing of the title's is mapped at a window's borrowed addresses: no program should
            // have one. It is given the block's memory.)
            let at = PT_BASE + (first << PT_PAGE_SHIFT);
            if super::borrowed::get().map(|w| w.borrowed()).is_some_and(|(a, b)| at < b && at + (REGION_PAGES << PT_PAGE_SHIFT) > a) {
                crate::warn!("gpu: a program reads at {at:#x}, an address a window borrows");
            }
            let mut p = PENDING.lock();
            w.fetch_or(1 << b, Ordering::Relaxed);
            p.push(Run::table(first, REGION_PAGES, KNOWN_ON));
            for (&at, m) in MIRRORED.lock().range_mut(..=first) {
                if at + 64 * m.bits.len() as u64 > first {
                    m.seen = None;
                    seen_at(at).store(0, Ordering::Release);
                }
            }
            super::fe2::any_changed();
        }
    }
}

struct Table {
    buf: hal::Buffer,
    /// Where the table starts in `buf`.
    at: u64,
    va: u64,
    /// The feedback words (host visible: `PT_FEEDBACK`).
    feedback: *mut u32,
}

unsafe impl Send for Table {}
unsafe impl Sync for Table {}

/// The table, once made (None: device addresses unavailable or it failed).
static TABLE: std::sync::OnceLock<Option<Table>> = std::sync::OnceLock::new();

/// An update: `n` entries from entry `first` of buffer `buf` on.
#[derive(Clone, Copy)]
struct Run {
    /// 0: the table (and its directory); k: the leaves' buffer k - 1.
    buf: u32,
    first: u64,
    n: u64,
    /// Device address of the first page, or 0 to clear.
    dev: u64,
}

impl Run {
    fn table(first: u64, n: u64, dev: u64) -> Run {
        Run { buf: 0, first, n, dev }
    }
}

/// Updates not copied into the table yet, in order.
static PENDING: Mutex<Vec<Run>> = Mutex::new(Vec::new());

/// The leaves of the guest addresses outside the table's span.
#[derive(Default)]
struct Leaves {
    /// Their buffers and device addresses.
    pools: Vec<(hal::Buffer, u64)>,
    /// Per 2 MiB block that has one, its leaf's number.
    of: std::collections::HashMap<u64, u64>,
    /// When no buffer could be made last (`GROW_AGAIN` until the next try).
    failed: Option<std::time::Instant>,
    /// Blocks mapped meanwhile, which got no leaf: pointed at again once there are leaves.
    short: std::collections::BTreeSet<u64>,
}

/// Leaf buffers made at the first leaf: 16 GiB of guest memory's (GTA VI has 11 GiB of its streamed
/// heap mapped after 150 s), while video memory has room.
const FIRST_POOLS: usize = 8;
const GROW_AGAIN: std::time::Duration = std::time::Duration::from_millis(100);

impl Leaves {
    /// Makes room for a leaf (`make`: a buffer of `POOL_LEAVES` and its device address, in host
    /// memory when told so). False: there is none now. (Until 2026-12-19 one refusal, as video
    /// memory ran full for a moment, ended it for good: what GTA VI mapped from then on had no
    /// entries, its rays read nothing there 4 billion times, 20261219-044116.)
    fn grow(&mut self, now: std::time::Instant, mut make: impl FnMut(bool) -> Result<(hal::Buffer, u64), String>) -> bool {
        if self.failed.is_some_and(|t| now.duration_since(t) < GROW_AGAIN) {
            return false;
        }
        let want = if self.pools.is_empty() { FIRST_POOLS } else { 1 };
        let had = self.pools.len();
        while self.pools.len() < had + want {
            match make(false) {
                Ok(p) => self.pools.push(p),
                Err(_) if self.pools.len() > had => break,
                Err(e) => match make(true) {
                    Ok(p) => {
                        crate::info!("gpu: guest page table leaves in host memory: {e}");
                        self.pools.push(p);
                        break;
                    }
                    Err(h) => {
                        if self.failed.is_none() {
                            crate::warn!("gpu: guest page table leaves: {e}; in host memory: {h}; tried again");
                        }
                        self.failed = Some(now);
                        return false;
                    }
                },
            }
        }
        self.failed = None;
        true
    }

    /// Makes room for a leaf, and has the helper's thread point at the blocks that got none
    /// (their direct memory; other memory there is met again when it is imported anew).
    fn room(&mut self) -> bool {
        let (size, usage) = (POOL_LEAVES * LEAF * 8 + PAST, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST | hal::BufUsage::TRANSFER_SRC);
        let had = self.pools.len();
        let made = self.grow(std::time::Instant::now(), |host| {
            if host {
                hal::host_buffer(size, usage).map(|(b, _mem, _)| (b, hal::buffer_address(b)))
            } else {
                hal::device_buffer_addressed(size, usage).map(|(b, _mem, va)| (b, va))
            }
        });
        // (Named in a device fault's report, `vk::describe_address`.)
        for (k, &(b, va)) in self.pools.iter().enumerate().skip(had) {
            hal::note_gpu_range(b, va, size, || format!("guest page table leaves, pool {k}"));
        }
        if made && !self.short.is_empty() {
            let list: Vec<(u64, u64)> = std::mem::take(&mut self.short).into_iter().map(|b| (b << PT_DIR_SHIFT, (b + 1) << PT_DIR_SHIFT)).collect();
            super::dmempool::late(&list);
        }
        made
    }
}

/// Once a flip: blocks that got no leaf are tried again, also when the title maps nothing more.
pub fn retry_leaves() {
    if let Some(mut l) = LEAVES.try_lock() {
        if !l.short.is_empty() {
            l.room();
        }
    }
}

/// The list of where entries lead: a map over part of a range keeps the rest, a clear cuts it out,
/// and a device range finds exactly the guest pages that lead into it, clipped to it.
#[cfg(test)]
#[test]
fn leads_follow_maps_and_clears() {
    let p = PAGE;
    let mut l = Leads::new();
    l.set(0x10 * p, 0x20 * p, 0x1000_0000);
    // (A later map over its middle, elsewhere; a clear over its tail.)
    l.set(0x14 * p, 0x16 * p, 0x2000_0000);
    l.set(0x1e * p, 0x22 * p, 0);
    assert_eq!(l.len(), 3);
    let into = |va, len| l.toward(va, len).into_iter().map(|(a, b, _)| (a / p, b / p)).collect::<Vec<_>>();
    // The first import: its pages before and after the later map, less the cleared tail.
    assert_eq!(into(0x1000_0000, 0x10 * p), [(0x10, 0x14), (0x16, 0x1e)]);
    // Only the part of it that a device range covers.
    assert_eq!(into(0x1000_0000 + 2 * p, 3 * p), [(0x12, 0x14)]);
    assert_eq!(into(0x2000_0000, 0x100 * p), [(0x14, 0x16)]);
    assert!(into(0x3000_0000, 0x10 * p).is_empty());
    l.set(0, 0x100 * p, 0);
    assert_eq!(l.len(), 0);
}

/// An entry a window listed now maps at the same address on purpose stays: only the others count as
/// leading into the import at its free; one the window maps elsewhere counts.
#[cfg(test)]
#[test]
fn entries_a_window_maps_on_purpose_are_not_leading_at_a_free() {
    let p = PAGE;
    let mut l = Leads::new();
    l.set(0x10 * p, 0x18 * p, 0x1000_0000);
    // A window over pages 0x12..0x14 at the same address; one over 0x16..0x18 at another.
    let window = |a: u64| match a / p {
        0x12..0x14 => Some((0x12 * p, 0x14 * p, 0x1000_0000 + 2 * p)),
        0x16..0x18 => Some((0x16 * p, 0x18 * p, 0x5000_0000)),
        _ => None,
    };
    let got = leading_ranges_with(&l, 0x1000_0000, 0x8 * p, window);
    assert_eq!(got.iter().map(|&(a, b)| (a / p, b / p)).collect::<Vec<_>>(), [(0x10, 0x12), (0x14, 0x18)]);
    assert!(leading_ranges_with(&Leads::new(), 0x1000_0000, 0x8 * p, window).is_empty());
}

/// A map of the game's memory to a new import while the old import's free looks and clears: the
/// new entries stay whatever the order (look and clear are one step under the list's lock, as maps
/// take it), and the old import's pages that were not mapped again are cleared.
#[cfg(test)]
#[test]
fn a_map_between_look_and_clear_keeps_its_new_entries() {
    let p = PAGE;
    let (old, new) = (0x1000_0000u64, 0x2000_0000u64);
    for _ in 0..200 {
        let list = std::sync::Mutex::new(Leads::new());
        list.lock().unwrap().set(0x10 * p, 0x18 * p, old);
        std::thread::scope(|t| {
            t.spawn(|| list.lock().unwrap().set(0x12 * p, 0x14 * p, new));
            t.spawn(|| {
                let mut l = list.lock().unwrap();
                look_and_clear(&mut l, old, 8 * p, |_| None, |l, a, b| l.set(a, b, 0));
            });
        });
        let l = list.lock().unwrap();
        let into_new: Vec<(u64, u64)> = l.toward(new, 2 * p).into_iter().map(|(a, b, _)| (a / p, b / p)).collect();
        assert_eq!(into_new, [(0x12, 0x14)], "the new import's entries were cleared");
        assert!(l.toward(old, 8 * p).is_empty(), "the old import still has entries");
    }
}

/// A batch in flight that took the queue before the clears were pushed does not carry them: an
/// import waits for a batch whose take saw them, and that batch must be done.
#[cfg(test)]
#[test]
fn clears_count_as_run_only_once_a_batch_that_took_them_is_done() {
    let mut t = Takes::new();
    // Batch 7 took the queue at stamp 3; the clears were pushed after, by stamp 4.
    t.note(7, 3, 0);
    assert!(!t.landed(4, 7), "batch 7 did not carry them");
    t.note(8, 4, 7);
    assert!(!t.landed(4, 7), "batch 8 carries them and is not done");
    assert!(t.landed(4, 8));
    assert!(t.landed(3, 9) && t.landed(0, 0), "earlier pushes, and none at all");
    t.note(9, 6, 8);
    assert!(t.landed(5, 9) && !t.landed(7, 9));
}

/// History is pruned by submissions even when there is no grave to ask
/// landed(). Only the completed carrier and outstanding updates remain.
#[cfg(test)]
#[test]
fn takes_history_is_bounded_without_reaper_queries() {
    let mut t = Takes::new();
    for seq in 1..=100_000u64 {
        t.note(seq, seq, seq.saturating_sub(3));
        assert!(t.q.len() <= 4);
    }
    assert!(t.landed(99_997, 99_997));
    assert!(!t.landed(100_000, 99_997));
    let mut unchanged = Takes::new();
    for seq in 1..=100_000 {
        unchanged.note(seq, 1, 0);
    }
    assert_eq!(unchanged.q.len(), 1, "the earliest carrier suffices for an unchanged stamp");
}

/// Runs of a recording that failed go back in front of the runs queued meanwhile, in their order:
/// none is lost, and a later run of the same page still wins.
#[cfg(test)]
#[test]
fn runs_of_a_failed_recording_go_back_in_front() {
    let run = |first, dev| Run { buf: 1, first, n: 1, dev };
    let mut queue = vec![run(7, 0x2000)];
    put_back(&mut queue, vec![run(7, 0), run(9, 0)]);
    let got: Vec<(u64, u64)> = queue.iter().map(|r| (r.first, r.dev)).collect();
    assert_eq!(got, [(7, 0), (9, 0), (7, 0x2000)]);
}

#[cfg(test)]
#[test]
fn leaves_grow_again_after_a_refusal() {
    let (mut l, t) = (Leaves::default(), std::time::Instant::now());
    let got = |at| Ok((hal::Buffer::default(), at));
    assert!(!l.grow(t, |_| Err("full".into())));
    assert!(!l.grow(t + GROW_AGAIN / 2, |_| got(1)), "not tried at every mapping");
    let mut n = 0;
    let part = |host: bool| {
        n += 1;
        if n <= 3 && !host { got(n) } else { Err("full".into()) }
    };
    assert!(l.grow(t + GROW_AGAIN, part));
    assert_eq!(l.pools.len(), 3, "those it could get");
    assert!(l.grow(t + GROW_AGAIN, |host| if host { got(9) } else { Err("full".into()) }));
    assert_eq!((l.pools.len(), l.pools[3].1), (4, 9), "in host memory when video memory is full");
}

static LEAVES: std::sync::LazyLock<Mutex<Leaves>> = std::sync::LazyLock::new(Default::default);

/// The parts of guest [guest, guest+len) outside the table's span, by 2 MiB block: (block, its
/// first page, pages, the part's start).
fn blocks(guest: u64, len: u64) -> Vec<(u64, u64, u64, u64)> {
    let end = guest.saturating_add(len).min(PT_SPACE);
    let mut v = Vec::new();
    for (lo, hi) in [(guest, end.min(PT_BASE)), (guest.max(PT_END), end)] {
        let mut a = lo & !(PAGE - 1);
        while a < hi {
            let block = a >> PT_DIR_SHIFT;
            let to = ((block + 1) << PT_DIR_SHIFT).min(hi).next_multiple_of(PAGE);
            // (Block 0 stays without a leaf, `PT_DIR`.)
            if block != 0 {
                v.push((block, (a >> PT_PAGE_SHIFT) % LEAF, (to - a) >> PT_PAGE_SHIFT, a));
            }
            a = to;
        }
    }
    v
}

/// Updates for the parts of [guest, guest+len) outside the table's span, its first byte at
/// device address `dev` (0: cleared); returns the pages they cover.
fn push_outside(guest: u64, len: u64, dev: u64) -> u64 {
    if guest >= PT_BASE && guest.saturating_add(len) <= PT_END {
        return 0;
    }
    let mut l = LEAVES.lock();
    let mut runs = Vec::new();
    let pages = outside_runs(&mut l, &mut runs, guest, len, dev);
    borrowed_runs(&mut runs, guest, len, dev);
    let mut p = PENDING.lock();
    borrowed_not_mirrored(&runs);
    p.extend(runs);
    PUSHES.fetch_add(1, Ordering::AcqRel);
    drop(p);
    pages
}

/// `push_outside`'s updates, added to `runs`.
fn outside_runs(l: &mut Leaves, runs: &mut Vec<Run>, guest: u64, len: u64, dev: u64) -> u64 {
    let mut pages = 0;
    for (block, first, n, at) in blocks(guest, len) {
        let leaf = match l.of.get(&block) {
            Some(&x) => x,
            None if dev == 0 => continue,
            None => {
                let x = l.of.len() as u64;
                if x == l.pools.len() as u64 * POOL_LEAVES {
                    if !l.room() {
                        l.short.insert(block);
                        continue;
                    }
                }
                l.of.insert(block, x);
                // Its entries cleared, then the directory's entry.
                let (pool, k) = (x / POOL_LEAVES, x % POOL_LEAVES);
                runs.push(Run { buf: pool as u32 + 1, first: k * LEAF, n: LEAF, dev: 0 });
                runs.push(Run::table(PT_DIR / 8 + block, 1, l.pools[pool as usize].1 + k * LEAF * 8));
                x
            }
        };
        let d = if dev == 0 { 0 } else { dev.wrapping_add(at.wrapping_sub(guest)) };
        runs.push(Run { buf: (leaf / POOL_LEAVES) as u32 + 1, first: leaf % POOL_LEAVES * LEAF + first, n, dev: d });
        pages += n;
    }
    pages
}

/// What tells that an update has run: the fence of its own submission, or the main queue's batch
/// it went with.
enum Landed {
    Fence(hal::Fence),
    Batch(u64),
}

/// A buffer an update copies its entries from, mapped. Kept for later updates once its own has run:
/// GTA VI sends 97,000 updates in seven minutes, 3.5 KiB each on average, and each had a buffer
/// made and freed. Such a call took the driver 0.4-1.2 s at times while the title loaded, on the
/// thread that submits (v164b, v165h1, 2026-12-19).
#[derive(Clone, Copy)]
struct Staging {
    buf: hal::Buffer,
    mem: hal::Memory,
    ptr: usize,
    size: u64,
}

/// Staging buffers made (status).
static STAGING_MADE: AtomicU64 = AtomicU64::new(0);

/// The size made for an update of `bytes`: powers of two from 64 KiB.
fn staging_size(bytes: u64) -> u64 {
    bytes.next_power_of_two().max(64 << 10)
}

/// The smallest spare buffer that holds `bytes`.
fn staging_fit(sizes: impl Iterator<Item = u64>, bytes: u64) -> Option<usize> {
    sizes.enumerate().filter(|&(_, n)| n >= bytes).min_by_key(|&(_, n)| n).map(|(i, _)| i)
}

/// Whether a buffer of `size` is kept beside spare ones of `held` bytes: 32 MiB of them at most.
fn staging_kept(held: u64, size: u64) -> bool {
    held + size <= 32 << 20
}

#[cfg(test)]
#[test]
fn an_updates_staging_is_used_again() {
    assert_eq!((staging_size(8), staging_size(65_537), staging_size(6 << 20)), (64 << 10, 128 << 10, 8 << 20));
    let spare = [8 << 20, 64 << 10, 128 << 10];
    assert_eq!(staging_fit(spare.into_iter(), 3_500), Some(1), "the smallest that holds it");
    assert_eq!(staging_fit(spare.into_iter(), 65_537), Some(2));
    assert_eq!(staging_fit(spare.into_iter(), 9 << 20), None);
    assert!(staging_kept(24 << 20, 8 << 20) && !staging_kept(25 << 20, 8 << 20) && !staging_kept(0, 64 << 20));
}

/// Updates still running: (command buffer, when it has run, staging buffer), freed or kept then.
struct Flight {
    cmd: hal::CmdBuffer,
    landed: Landed,
    staging: Staging,
    /// Its number (`flight_runs`).
    id: u64,
}

struct Updater {
    pool: hal::CmdPool,
    flights: Vec<Flight>,
    /// Staging buffers of updates that have run, for the next ones.
    spare: Vec<Staging>,
}

static UPDATER: Mutex<Option<Updater>> = Mutex::new(None);

/// Pages mapped and cleared, update submissions and the bytes they copied.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn table() -> Option<&'static Table> {
    TABLE
        .get_or_init(|| {
            if !hal::caps().device_addresses {
                crate::warn!("gpu: guest page table: no device addresses");
                return None;
            }
            #[cfg(not(gpu_vulkan))]
            let usage = hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST;
            // (On Vulkan behind the mirror, reached from the same address: `block`.)
            #[cfg(gpu_vulkan)]
            let made = super::block::tail().map(|t| (t.buf, t.at + (block_table() - block_zero()), super::block::base().wrapping_add(block_table())));
            #[cfg(not(gpu_vulkan))]
            let made = hal::device_buffer_addressed(BYTES + PAST, usage).map(|(b, _, va)| (b, 0, va));
            let (buf, at, va) = match made {
                Ok(x) => x,
                Err(e) => {
                    crate::warn!("gpu: guest page table ({} MiB): {e}", BYTES >> 20);
                    return None;
                }
            };
            let (_fbuf, _fmem, fptr) = match hal::host_buffer(FEEDBACK_BYTES, hal::BufUsage::STORAGE) {
                Ok(x) => x,
                Err(e) => {
                    crate::warn!("gpu: guest page table feedback: {e}");
                    return None;
                }
            };
            unsafe { std::ptr::write_bytes(fptr, 0, FEEDBACK_BYTES as usize) };
            // SAFETY: host-visible, 8-byte aligned; no shader has the buffer's address yet.
            unsafe { AtomicU64::from_ptr(fptr.add(PT_MISS_MIX as usize) as *mut u64) }.store(miss_mix(0), Ordering::Relaxed);
            let fva = hal::buffer_address(_fbuf);
            // Cleared once (no page mapped).
            {
                let pool = hal::create_cmd_pool(hal::Queue::Main, false).ok()?;
                let cmd = hal::allocate_cmds(pool, 1).ok()?[0];
                let fence = hal::create_fence(false).ok()?;
                hal::begin(cmd, true).ok();
                hal::Cmd::raw(cmd).fill_buffer(buf, at, BYTES + PAST, 0);
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[mb], &[]);
                hal::Cmd::raw(cmd).update_buffer(buf, at + PT_FEEDBACK, &fva.to_le_bytes());
                let mirror = super::resident::mirror_address();
                MIRROR_AT.store(mirror, Ordering::Relaxed);
                hal::Cmd::raw(cmd).update_buffer(buf, at + PT_MIRROR, &mirror.to_le_bytes());
                hal::end(cmd).ok();
                if hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).is_ok() {
                    hal::wait_fence_done(fence, u64::MAX).ok();
                }
                hal::destroy_fence(fence);
                hal::destroy_cmd_pool(pool);
            }
            // (The device address too: two starts' logs say whether the driver gave the same, issue #7.)
            crate::info!("gpu: guest page table made ({} MiB for {:#x}..{:#x}, {} KiB pages; device address {va:#x})", BYTES >> 20, PT_BASE, PT_END, PAGE >> 10);
            Some(Table { buf, at, va, feedback: ::platform::guestspace::host(fptr as u64) as *mut u32 })
        })
        .as_ref()
        .inspect(|_| {
            // The imports made before the table: mapped once.
            if !SYNCED.swap(true, Ordering::AcqRel) {
                super::exec::map_imports_into_table();
                super::dmempool::sync();
            }
        })
}

/// The imports made before the table are mapped (`table`).
static SYNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The table's device address (0: none), made on first use.
pub fn address() -> u64 {
    table().map_or(0, |t| t.va)
}

/// Whether the table exists (no side effect).
pub fn made() -> bool {
    TABLE.get().is_some_and(|t| t.is_some())
}

/// The table's buffer and where the table starts in it, made on first use (front end 2's
/// self-test writes an entry of its own and clears it again).
pub(super) fn buffer() -> Option<(hal::Buffer, u64)> {
    table().map(|t| (t.buf, t.at))
}

/// The pages of guest [guest, guest+len) clipped to the table: (first page,
/// pages, the clipped range's start).
fn pages(guest: u64, len: u64) -> Option<(u64, u64, u64)> {
    let lo = guest.max(PT_BASE) & !(PAGE - 1);
    let hi = guest.saturating_add(len).min(PT_END).next_multiple_of(PAGE);
    (hi > lo).then(|| ((lo - PT_BASE) >> PT_PAGE_SHIFT, (hi - lo) >> PT_PAGE_SHIFT, lo))
}

/// The table's page of guest `a`, by the place it borrows if a window holds it
/// (`borrowed::Window`); None: neither in the span nor in an opened chunk.
#[inline]
fn page_of(a: u64) -> Option<u64> {
    super::resident::holds(a).then(|| super::resident::page_no(a))
}

/// The entries a window's opened chunks borrow for the parts of [guest, guest+len), its first byte
/// at device address `dev` (0: cleared), added to `runs`: always the pages' own guest memory, where
/// the write-back stores. (What programs load by is the directory's leaf, `lead_outer`.)
fn borrowed_runs(runs: &mut Vec<Run>, guest: u64, len: u64, dev: u64) {
    let Some(w) = super::borrowed::get() else { return };
    for (a, b, s) in w.parts(guest & !(PAGE - 1), guest.saturating_add(len)) {
        let first = (s - PT_BASE) >> PT_PAGE_SHIFT;
        runs.push(Run::table(first, (b - a).div_ceil(PAGE), if dev == 0 { 0 } else { dev.wrapping_add(a.wrapping_sub(guest)) }));
    }
}

/// The borrowed entries among `runs` are written by someone else now (`not_mirrored`), so the next
/// look leads their pages again. Under `PENDING`, with the runs queued.
fn borrowed_not_mirrored(runs: &[Run]) {
    for r in runs.iter().filter(|r| r.buf == 0 && r.first < PAGES) {
        not_mirrored(r.first, r.n);
    }
}

/// Opens the chunks of guest [base, base+size) of the session's window, their borrowed entries
/// written for what is mapped there already. False: a part is outside the window or was closed.
pub(super) fn open_borrowed(base: u64, size: u64) -> bool {
    let Some(w) = super::borrowed::get() else { return false };
    // (Under the list's lock: a map before it is in the list, one after it finds the chunk open.)
    let leads = LEADS.lock();
    if !w.open(base, size) {
        return false;
    }
    let (lo, hi) = super::borrowed::chunks_of(base, size);
    let mut runs = Vec::new();
    for (a, b, dev) in leads.within(lo, hi) {
        borrowed_runs(&mut runs, a, b - a, dev);
    }
    let mut p = PENDING.lock();
    PUSHES.fetch_add(1, Ordering::AcqRel);
    borrowed_not_mirrored(&runs);
    p.extend(runs);
    true
}

/// A leaf's entries to write for pages of a window: `n` from entry `first` of leaf buffer `buf`,
/// for the table's (borrowed) pages from `page` on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Outer {
    buf: u32,
    first: u64,
    n: u64,
    page: u64,
}

/// The span's pieces of 64 MiB that ever had an entry queued, for good: a map since cleared may
/// still be queued, or recorded and not run, where neither the list of leads nor the entries say so.
static EVER: [AtomicU64; EVER_WORDS] = [const { AtomicU64::new(0) }; EVER_WORDS];
const EVER_PAGES: u64 = 1 << (26 - PT_PAGE_SHIFT);
const EVER_WORDS: usize = (PAGES.div_ceil(EVER_PAGES) as usize).div_ceil(64);

/// Pages [first, first+n) of the span get entries (`EVER`).
fn note_ever(first: u64, n: u64) {
    for c in first / EVER_PAGES..(first + n).div_ceil(EVER_PAGES) {
        let (w, b) = (&EVER[c as usize / 64], 1 << (c % 64));
        if w.load(Ordering::Relaxed) & b == 0 {
            w.fetch_or(b, Ordering::SeqCst);
        }
    }
}

/// Whether nothing of span addresses [lo, hi) ever had an entry.
pub(super) fn never_mapped(lo: u64, hi: u64) -> bool {
    pages(lo, hi - lo).is_some_and(|(first, n, _)| (first / EVER_PAGES..(first + n).div_ceil(EVER_PAGES)).all(|c| EVER[c as usize / 64].load(Ordering::SeqCst) >> (c % 64) & 1 == 0))
}

#[cfg(test)]
#[test]
fn a_mapped_place_was_mapped_for_good() {
    // (A piece no other test maps.)
    let a = PT_BASE + 5 * (EVER_PAGES << PT_PAGE_SHIFT);
    let size = EVER_PAGES << PT_PAGE_SHIFT;
    assert!(never_mapped(a, a + size));
    let (first, n, _) = pages(a + size - PAGE, 2 * PAGE).unwrap();
    note_ever(first, n);
    assert!(!never_mapped(a, a + size) && !never_mapped(a + size, a + size + PAGE), "both pieces it touches");
    assert!(never_mapped(a - size, a) && never_mapped(a + 2 * size, a + 3 * size));
    assert!(!never_mapped(PT_END, PT_END + size), "not of the span: no answer");
}

/// What a program's own address leads to for a window's page `page` whose borrowed entry is `e`:
/// its place in the mirror (at device address `mirror`) while flagged, its guest memory otherwise.
fn outer_entry(e: u64, page: u64, mirror: u64) -> u64 {
    if e & PT_IN_MIRROR != 0 && mirror != 0 { mirror + page * PAGE } else { e & !PT_FLAGS }
}

/// The leaves' entries that follow from the borrowed ones among pages `spans` of `entries`: one
/// source for both, so they cannot say different things. Pages with no entry are left out: what
/// clears them clears the leaf too (`outside_runs`), and an opened chunk's may still be to come.
fn lead_outer(entries: &[u64], spans: &[(u64, u64)], w: &super::borrowed::Window, leaf: impl Fn(u64) -> Option<u64>) -> Vec<Outer> {
    let (at, end) = w.borrowed();
    let (lo, hi) = ((at - PT_BASE) >> PT_PAGE_SHIFT, (end - PT_BASE) >> PT_PAGE_SHIFT);
    let mut v: Vec<Outer> = Vec::new();
    for &(a, b) in spans {
        for page in a.max(lo)..b.min(hi) {
            if entries[page as usize] == 0 {
                continue;
            }
            let Some(g) = w.guest_of(PT_BASE + (page << PT_PAGE_SHIFT)) else { continue };
            let k = (g >> PT_PAGE_SHIFT) % LEAF;
            // (On in the same leaf: no look-up a page.)
            if let Some(o) = v.last_mut().filter(|o| o.page + o.n == page && k != 0) {
                o.n += 1;
                continue;
            }
            let Some(x) = leaf(g >> PT_DIR_SHIFT) else { continue };
            v.push(Outer { buf: (x / POOL_LEAVES) as u32 + 1, first: x % POOL_LEAVES * LEAF + k, n: 1, page });
        }
    }
    v
}

/// Guest [guest, guest+len) is at device address `dev` (its first byte)
/// from the next batch on; the range's pages are whole pages of it.
pub fn map(guest: u64, len: u64, dev: u64) {
    if !made() || dev == 0 {
        return;
    }
    // (The list of where entries lead and the queue change under the list's lock: in the same
    // order for every thread, and no free looks between the two (`clear_leading`).)
    let mut leads = LEADS.lock();
    STATS[0].fetch_add(push_outside(guest, len, dev), Ordering::Relaxed);
    lead(&mut leads, guest, len, dev);
    let Some((first, n, lo)) = pages(guest, len) else { return };
    // The device address of page `lo` (import windows start on a page).
    let d = dev.wrapping_add(lo.wrapping_sub(guest));
    let mut p = PENDING.lock();
    PUSHES.fetch_add(1, Ordering::AcqRel);
    note_ever(first, n);
    p.push(Run::table(first, n, d));
    not_mirrored(first, n);
    drop(p);
    STATS[0].fetch_add(n, Ordering::Relaxed);
}

/// `LEADS` for the whole pages of guest [guest, guest+len), their first byte at device `dev` (0:
/// cleared), as `map`, `unmap` and `repoint` queue them (the table's span and the leaves alike).
/// Lock order: the import list (`exec::SPANS`) where taken, `LEADS`, the leaves, `PENDING`.
fn lead(leads: &mut Leads, guest: u64, len: u64, dev: u64) {
    let (lo, hi) = (guest & !(PAGE - 1), guest.saturating_add(len).next_multiple_of(PAGE));
    leads.set(lo, hi, if dev == 0 { 0 } else { dev.wrapping_add(lo.wrapping_sub(guest)) });
}

/// Guest [guest, guest+len) is no longer mapped from the next batch on.
pub fn unmap(guest: u64, len: u64) {
    if !made() {
        return;
    }
    unmap_in(&mut LEADS.lock(), guest, len);
}

/// `unmap` under the list's lock (`LEADS`).
fn unmap_in(leads: &mut Leads, guest: u64, len: u64) {
    STATS[1].fetch_add(push_outside(guest, len, 0), Ordering::Relaxed);
    lead(leads, guest, len, 0);
    let Some((first, n, _)) = pages(guest, len) else { return };
    let mut p = PENDING.lock();
    PUSHES.fetch_add(1, Ordering::AcqRel);
    p.push(Run::table(first, n, 0));
    not_mirrored(first, n);
    super::dmempool::note(first, n, false);
    drop(p);
    STATS[1].fetch_add(n, Ordering::Relaxed);
}

/// Clears guest [guest, guest+len) and maps `maps` (guest, bytes, device
/// address) over it as one update: a batch submitted between a clear and
/// its maps would read nothing there. (`dmempool::repoint`.)
pub(super) fn repoint(guest: u64, len: u64, maps: &[(u64, u64, u64)]) {
    if !made() {
        return;
    }
    // (The parts outside the table's span in the same update. Lock order: the list of where entries
    // lead, the leaves, then the queue.)
    let mut leads = LEADS.lock();
    let mut l = LEAVES.lock();
    let mut runs = Vec::new();
    STATS[1].fetch_add(outside_runs(&mut l, &mut runs, guest, len, 0), Ordering::Relaxed);
    borrowed_runs(&mut runs, guest, len, 0);
    for &(g, n, dev) in maps {
        STATS[0].fetch_add(outside_runs(&mut l, &mut runs, g, n, dev), Ordering::Relaxed);
        borrowed_runs(&mut runs, g, n, dev);
    }
    let mut p = PENDING.lock();
    PUSHES.fetch_add(1, Ordering::AcqRel);
    borrowed_not_mirrored(&runs);
    p.extend(runs);
    if len > 0 {
        if let Some((first, n, _)) = pages(guest, len) {
            p.push(Run::table(first, n, 0));
            not_mirrored(first, n);
            super::dmempool::note(first, n, false);
            STATS[1].fetch_add(n, Ordering::Relaxed);
        }
    }
    for &(g, l, dev) in maps {
        if let Some((first, n, lo)) = pages(g, l) {
            note_ever(first, n);
            p.push(Run::table(first, n, dev.wrapping_add(lo.wrapping_sub(g))));
            not_mirrored(first, n);
            super::dmempool::note(first, n, true);
            STATS[0].fetch_add(n, Ordering::Relaxed);
        }
    }
    drop((p, l));
    if len > 0 {
        lead(&mut leads, guest, len, 0);
    }
    for &(g, n, dev) in maps {
        lead(&mut leads, g, n, dev);
    }
}

/// Where the table's entries lead, by guest range, as the updates were queued: [start, end) of whole
/// pages at device address `dev` (of `start`). Kept at every map, clear and repoint, so that an
/// import's free finds the entries still leading into it (`leading_ranges`) with memory per range
/// mapped, not per page (a copy of the entries: 8 bytes a page, `DS_PT_FREE_CHECK`). Lock order:
/// import list, this list, leaves, pending updates.
#[derive(Default)]
pub(crate) struct Leads {
    /// start -> (end, dev).
    by_guest: std::collections::BTreeMap<u64, (u64, u64)>,
    /// (dev, start), for the ranges leading into a device range.
    by_dev: std::collections::BTreeSet<(u64, u64)>,
    /// The longest range ever kept: where `toward` starts looking.
    longest: u64,
}

impl Leads {
    pub(crate) const fn new() -> Leads {
        Leads { by_guest: std::collections::BTreeMap::new(), by_dev: std::collections::BTreeSet::new(), longest: 0 }
    }

    fn put(&mut self, s: u64, e: u64, dev: u64) {
        self.by_guest.insert(s, (e, dev));
        self.by_dev.insert((dev, s));
        self.longest = self.longest.max(e - s);
    }

    /// Guest [s, e) leads to `dev` (of `s`) from now on; 0: to nothing (cleared). Ranges it covers
    /// in part keep their other parts.
    pub(crate) fn set(&mut self, s: u64, e: u64, dev: u64) {
        if e <= s {
            return;
        }
        // (Disjoint and in order: going down from `e`, the ends fall too.)
        let over: Vec<(u64, u64, u64)> = self.by_guest.range(..e).rev().take_while(|&(_, &(end, _))| end > s).map(|(&a, &(end, d))| (a, end, d)).collect();
        for (a, end, d) in over {
            self.by_guest.remove(&a);
            self.by_dev.remove(&(d, a));
            if a < s {
                self.put(a, s, d);
            }
            if end > e {
                self.put(e, end, d.wrapping_add(e - a));
            }
        }
        if dev != 0 {
            self.put(s, e, dev);
        }
    }

    /// The parts of guest [lo, hi) whose entries lead anywhere: (start, end, device address of start).
    fn within(&self, lo: u64, hi: u64) -> Vec<(u64, u64, u64)> {
        // (Disjoint and in order: going down from `hi`, the ends fall too.)
        let mut v: Vec<_> = self.by_guest.range(..hi).rev().take_while(|&(_, &(end, _))| end > lo).map(|(&a, &(end, d))| (a.max(lo), end.min(hi), d.wrapping_add(a.max(lo) - a))).collect();
        v.reverse();
        v
    }

    /// The guest pieces whose entries lead into device [va, va+len): (start, end, device address of
    /// start), in device order.
    pub(crate) fn toward(&self, va: u64, len: u64) -> Vec<(u64, u64, u64)> {
        let end = va.saturating_add(len);
        let mut out = Vec::new();
        for &(d, s) in self.by_dev.range((va.saturating_sub(self.longest), 0)..(end, 0)) {
            let Some(&(e, _)) = self.by_guest.get(&s) else { continue };
            let (lo, hi) = (d.max(va), d.saturating_add(e - s).min(end));
            if lo < hi {
                out.push((s + (lo - d), s + (hi - d), lo));
            }
        }
        out
    }

    /// Ranges kept.
    pub(crate) fn len(&self) -> usize {
        self.by_guest.len()
    }
}

static LEADS: Mutex<Leads> = Mutex::new(Leads::new());

/// The guest ranges (whole pages) whose entries, as queued, still lead into device [va, va+len),
/// less the pages that a window listed now maps at the same address on purpose (`on_purpose`: the
/// window holding a guest address, (start, end, device address of start), `exec::window_of`).
pub(crate) fn leading_ranges_with(leads: &Leads, va: u64, len: u64, on_purpose: impl Fn(u64) -> Option<(u64, u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (g0, g1, d0) in leads.toward(va, len) {
        let mut a = g0;
        while a < g1 {
            match on_purpose(a) {
                Some((s, e, w)) if w.wrapping_add(a - s) == d0 + (a - g0) && e > a => a = e.min(g1),
                _ => {
                    match out.last_mut() {
                        Some(last) if last.1 == a => last.1 = a + PAGE,
                        _ => out.push((a, a + PAGE)),
                    }
                    a += PAGE;
                }
            }
        }
    }
    out
}

/// Clears the entries that, as queued, still lead into device [va, va+len), less those a window
/// listed now maps there on purpose: looked up and cleared in one step, under the import list's read
/// lock and `LEADS`, so that no map (made under the same locks) falls between the look and the clear:
/// a window imported again meanwhile keeps its new entries. Returns the guest ranges cleared and the
/// queue's stamp once their clears are in it (`taken`). Lock order: `exec::SPANS`, `LEADS`, the
/// leaves, `PENDING`; map, unmap and repoint take the same from `LEADS` on, some of them with
/// `exec::SPANS` held.
///
/// None are cleared where direct memory imported once holds the range (`dmempool::holds`): that
/// memory stays, and the entries are the pool's own, which nothing would write again. (GTA VI,
/// 2026-12-29: hundreds of thousands of pages a start were cleared so once the window that had
/// shared their address was freed, and programs read zeros there, 60 million times and more in two
/// minutes; with the entries left alone, none were cleared and hardly a read missed.)
pub(crate) fn clear_leading(va: u64, len: u64) -> (Vec<(u64, u64)>, u64) {
    if !made() || va == 0 || len == 0 {
        return (Vec::new(), 0);
    }
    if pool_keeps(va, len) {
        FREES_IN_POOL.fetch_add(1, Ordering::Relaxed);
        return (Vec::new(), 0);
    }
    super::exec::with_windows(|window| {
        let mut leads = LEADS.lock();
        let t = std::time::Instant::now();
        LOOKS[2].fetch_max(leads.longest, Ordering::Relaxed);
        let ranges = look_and_clear(&mut leads, va, len, window, |l, a, b| unmap_in(l, a, b - a));
        LOOKS[0].fetch_add(1, Ordering::Relaxed);
        LOOKS[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        (ranges, PUSHES.load(Ordering::Acquire))
    })
}

/// Whether entries leading into device [va, va+len) stay at an import's free: the pool holds that
/// memory (`tune free_keeps_pool`).
fn pool_keeps(va: u64, len: u64) -> bool {
    super::tune::free_keeps_pool() && super::dmempool::holds(va, len)
}

/// Imports freed whose memory the pool holds, their entries left alone (`clear_leading`).
static FREES_IN_POOL: AtomicU64 = AtomicU64::new(0);

pub(crate) fn frees_in_pool() -> u64 {
    FREES_IN_POOL.load(Ordering::Relaxed)
}

/// The ranges leading into device [va, va+len) (`leading_ranges_with`), each cleared by `clear` on
/// the same list, with no change between: the caller holds the list.
fn look_and_clear(leads: &mut Leads, va: u64, len: u64, window: impl Fn(u64) -> Option<(u64, u64, u64)>, mut clear: impl FnMut(&mut Leads, u64, u64)) -> Vec<(u64, u64)> {
    let ranges = leading_ranges_with(leads, va, len, window);
    for &(a, b) in &ranges {
        clear(leads, a, b);
    }
    ranges
}

/// `clear_leading`'s looks: [count, ns, the longest range listed (where every look starts)].
static LOOKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Updates pushed onto `PENDING` so far (raised under its lock by `push_outside` and every push of
/// a map or a clear): a stamp that orders a push against a take (`taken`).
static PUSHES: AtomicU64 = AtomicU64::new(0);

/// A retirement's fixed watermark, read after its replacements/clears were
/// queued. Do not replace it with newer unrelated pushes at later frees.
pub(super) fn queued_stamp() -> u64 {
    PUSHES.load(Ordering::Acquire)
}

/// `PUSHES` as the latest take of `PENDING` (`record_pending`) read it, under the queue's lock: the
/// submitter thread's, which notes it with the batch's number right after (`note_take`).
static TAKE_STAMP: AtomicU64 = AtomicU64::new(0);

/// Takes of the queue by numbered batches: (batch, stamp as of the take), in batch order.
#[derive(Default)]
pub(crate) struct Takes {
    q: std::collections::VecDeque<(u64, u64)>,
}

impl Takes {
    pub(crate) const fn new() -> Takes {
        Takes { q: std::collections::VecDeque::new() }
    }

    pub(crate) fn note(&mut self, seq: u64, stamp: u64, done: u64) {
        self.prune(done);
        // The first carrier suffices. More batches with no new updates do
        // not add history, even when no import is currently being reaped.
        if self.q.back().is_none_or(|&(_, old)| old != stamp) {
            self.q.push_back((seq, stamp));
        }
    }

    fn prune(&mut self, done: u64) {
        while self.q.len() >= 2 && self.q[1].0 <= done {
            self.q.pop_front();
        }
    }

    /// Whether what was pushed by stamp `stamp` has been taken by a batch that is done (every
    /// batch up to `done` is): one done whose take saw the stamp. Stamps rise with batches, so a
    /// later take that is done covers an earlier one, which is dropped.
    pub(crate) fn landed(&mut self, stamp: u64, done: u64) -> bool {
        self.prune(done);
        stamp == 0 || self.q.iter().any(|&(seq, st)| seq <= done && st >= stamp)
    }
}

static TAKES: Mutex<Takes> = Mutex::new(Takes::new());

/// The batch `seq` has taken the queue (`pending_for`, `submit_pending`; the batch is numbered
/// before it is submitted, `exec::push_batch`): what was pushed by the stamp its take read is
/// carried by it or by an earlier batch.
pub(crate) fn note_take(seq: u64) {
    TAKES.lock().note(seq, TAKE_STAMP.load(Ordering::Acquire), super::exec::completed_seq());
}

/// Whether the updates pushed by `stamp` (`clear_leading`) have run: taken by a batch now done.
pub(crate) fn landed(stamp: u64, done: u64) -> bool {
    TAKES.lock().landed(stamp, done)
}

/// Ranges in `LEADS`, the longest, and `clear_leading`'s looks: (ranges, longest bytes, looks, ms).
pub(crate) fn leads_kept() -> (usize, u64, u64, u64) {
    (LEADS.lock().len(), LOOKS[2].load(Ordering::Relaxed), LOOKS[0].load(Ordering::Relaxed), LOOKS[1].load(Ordering::Relaxed) / 1_000_000)
}

/// The mirror's address the table holds (`PT_MIRROR`; 0: there was no mirror, nothing is flagged).
static MIRROR_AT: AtomicU64 = AtomicU64::new(0);

/// In place of a device address in `PENDING`: the pages' entries gain or lose [`PT_IN_MIRROR`].
const FLAG_ON: u64 = 1;
const FLAG_OFF: u64 = 2;
/// The same for [`PT_KNOWN`], which entries only gain.
const KNOWN_ON: u64 = 3;

/// The entries as of the last update submitted, for the flags' updates (its lock held by the
/// submitter alone; address space for the whole table, memory for the pages mapped).
static ENTRIES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// `DS_PT_FREE_CHECK=1` (diagnosis, default off): the CPU keeps a copy of the leaves' entries and
/// the entries that updates not yet run change, and every import's free looks for entries still
/// leading into it (`check_at_free`).
pub fn free_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PT_FREE_CHECK").ok().as_deref() == Some("1"))
}

/// Entries (`Run::buf`, first entry, entries) whose addresses the update recorded last changes,
/// cleared or pointed elsewhere (not the flags alone), until its flight is pushed (`flight_runs`).
static RECORDED_RUNS: Mutex<Vec<(u32, u64, u64)>> = Mutex::new(Vec::new());
/// Those of updates recorded whose flight has not landed, by flight number: until then the card
/// holds the entries as they were.
static UNLANDED: Mutex<Vec<(u64, Vec<(u32, u64, u64)>)>> = Mutex::new(Vec::new());
static NEXT_FLIGHT: AtomicU64 = AtomicU64::new(1);

/// A number for the flight of the update recorded last, the entries it changes listed as not landed.
fn flight_runs() -> u64 {
    let id = NEXT_FLIGHT.fetch_add(1, Ordering::Relaxed);
    if free_check_on() {
        let c = std::mem::take(&mut *RECORDED_RUNS.lock());
        if !c.is_empty() {
            UNLANDED.lock().push((id, c));
        }
    }
    id
}

/// The leaves' entries as of the last update recorded, by `Run::buf` (the leaves' buffer k + 1): the
/// CPU's copy, for `leading_into` (the GPU's own copy is read only by `audit_outside`).
static LEAF_COPY: Mutex<std::collections::BTreeMap<u32, Vec<u64>>> = Mutex::new(std::collections::BTreeMap::new());

/// At imports' frees (`check_at_free`), entries of their pages: [still leading into the freed
/// import with no update for them, leading into it with their update still queued, changed (cleared
/// or pointed at a new import) by an update recorded but not yet run: the card may still hold the
/// old entry], and the frees with any. A card that reads such an entry once the memory is gone loses the device (a GPUVM fault
/// in freed memory).
pub static STALE_AT_FREE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Frees with entries still leading into them that were logged (`check_at_free`).
static STALE_FREES_SAID: AtomicU64 = AtomicU64::new(0);

/// What `leading_into` found: the first entries still leading into the import (page, entry), and
/// the counts as in `STALE_AT_FREE`.
#[derive(Default, Debug)]
pub struct AtFree {
    pub first: Vec<(u64, u64)>,
    pub stale: u64,
    pub queued: u64,
    pub unfinished: u64,
}

/// The entries of guest page `a` as last recorded for the GPU: (device address, `Run::buf`, entry).
/// A window's page has two: the borrowed one, which the write-back stores by, and the leaf's.
fn recorded_entries(a: u64, entries: &[u64], of: &std::collections::HashMap<u64, u64>, copy: &std::collections::BTreeMap<u32, Vec<u64>>) -> impl Iterator<Item = (u64, u32, u64)> + use<> {
    let table = page_of(a).map(|k| (entries.get(k as usize).copied().unwrap_or(0) & !PT_FLAGS, 0, k));
    let leaf = of.get(&(a >> PT_DIR_SHIFT)).filter(|_| !(PT_BASE..PT_END).contains(&a)).map(|&leaf| {
        let (buf, k) = ((leaf / POOL_LEAVES) as u32 + 1, leaf % POOL_LEAVES * LEAF + (a >> PT_PAGE_SHIFT) % LEAF);
        (copy.get(&buf).and_then(|v| v.get(k as usize)).copied().unwrap_or(0), buf, k)
    });
    table.into_iter().chain(leaf)
}

/// `values` written to the CPU's copy of leaf buffer `buf` from entry `first` on: whether any of
/// them is new there.
fn copy_leaf(copy: &mut std::collections::BTreeMap<u32, Vec<u64>>, buf: u32, first: u64, values: impl Iterator<Item = u64>) -> bool {
    let v = copy.entry(buf).or_default();
    let mut new = false;
    for (k, e) in values.enumerate() {
        let at = first as usize + k;
        if v.len() <= at {
            v.resize((POOL_LEAVES * LEAF) as usize, 0);
        }
        new |= std::mem::replace(&mut v[at], e) != e;
    }
    new
}

/// The pages of guest [guest, end) whose entries, as last recorded for the GPU, lead into device
/// range [va, va + len): with no update queued for them (`stale`) or one queued (`queued`); and the
/// others that an update recorded but not yet run changes (`unfinished`: cleared, or pointed at a
/// new import, while the card still holds the entry as it was). For an import's free: nothing may lead
/// there once no batch can use it. (A page whose window is listed at that address keeps it: a
/// piece of the same memory, `window_of`.) Nothing without `free_check_on`.
pub fn leading_into(guest: u64, end: u64, va: u64, len: u64) -> AtFree {
    let mut r = AtFree::default();
    if !free_check_on() || !made() || va == 0 || len == 0 {
        return r;
    }
    // (Candidates first, under the copies' locks; the queue only asked about them: it may hold
    // millions of runs while a title loads.)
    let mut cand: Vec<(u64, u64, u32, u64)> = Vec::new();
    let mut places: Vec<(u32, u64)> = Vec::new();
    let entries = ENTRIES.lock();
    let (of, copy) = (LEAVES.lock().of.clone(), LEAF_COPY.lock());
    let mut a = guest & !(PAGE - 1);
    while a < end {
        for (e, buf, at) in recorded_entries(a, &entries, &of, &copy) {
            if e >= va && e < va + len {
                cand.push((a, e, buf, at));
            } else {
                places.push((buf, at));
            }
        }
        a += PAGE;
    }
    drop((entries, copy));
    // Changed by an update not yet run.
    {
        let u = UNLANDED.lock();
        r.unfinished = places.iter().filter(|&&(buf, at)| u.iter().any(|(_, c)| c.iter().any(|&(b, f, n)| b == buf && (f..f + n).contains(&at)))).count() as u64;
    }
    if cand.is_empty() {
        return r;
    }
    // (The import list asked before the queue's lock: elsewhere the list's lock is taken first.)
    cand.retain(|&(a, e, _, _)| !super::exec::window_of(a).is_some_and(|(s, _, w)| w + (a - s) == e));
    let queued = PENDING.lock();
    for (a, e, buf, at) in cand {
        if queued.iter().any(|q| q.buf == buf && (q.first..q.first + q.n).contains(&at)) {
            r.queued += 1;
            continue;
        }
        r.stale += 1;
        if r.first.len() < 8 {
            r.first.push((a, e));
        }
    }
    r
}

/// `leading_into` at the free of the import of guest [guest, end) at device [va, va + len):
/// counted, and the first ones said.
pub fn check_at_free(guest: u64, end: u64, va: u64, len: u64) {
    if pool_keeps(va, len) {
        return;
    }
    let r = leading_into(guest, end, va, len);
    if r.stale + r.queued + r.unfinished == 0 {
        return;
    }
    STALE_AT_FREE[0].fetch_add(r.stale, Ordering::Relaxed);
    STALE_AT_FREE[1].fetch_add(r.queued, Ordering::Relaxed);
    STALE_AT_FREE[2].fetch_add(r.unfinished, Ordering::Relaxed);
    // (The first 20 frees with anything, and every one with entries still leading into it, up to
    // 500 of those: they are the ones a card can fault on.)
    let nth = STALE_AT_FREE[3].fetch_add(1, Ordering::Relaxed);
    let leading = if r.stale > 0 { STALE_FREES_SAID.fetch_add(1, Ordering::Relaxed) < 500 } else { false };
    if nth < 20 || leading {
        let list: Vec<String> = r.first.iter().map(|(a, e)| format!("{a:#x} -> {e:#x}")).collect();
        // Where the first such page's memory is imported now, if anywhere.
        let now = r.first.first().and_then(|&(a, _)| super::exec::window_of(a)).map_or("none".to_string(), |(s, e, w)| format!("{s:#x}..{e:#x} at {w:#x}"));
        crate::warn!(
            "gpu: guest page table: at the free of import {guest:#x}..{end:#x} (device {va:#x}+{len:#x}): {} entries still lead into it ({}; the first page's window now {now}), {} with their update still queued, {} changed by an update not yet run; recordings that failed and kept their runs so far {}",
            r.stale,
            list.join(", "),
            r.queued,
            r.unfinished,
            RUNS_KEPT_AT_ERROR.load(Ordering::Relaxed)
        );
    }
}

/// Applies one queued update to `entries`, those of the pages from `first` on.
fn apply(entries: &mut [u64], first: u64, dev: u64) {
    for (k, x) in entries.iter_mut().enumerate() {
        *x = match dev {
            0 => 0,
            FLAG_ON | KNOWN_ON if *x == 0 => 0,
            FLAG_ON => *x | PT_IN_MIRROR,
            FLAG_OFF => *x & !PT_IN_MIRROR,
            KNOWN_ON => *x | PT_KNOWN,
            _ => (dev + k as u64 * PAGE) & !PT_FLAGS | if known(first + k as u64) { PT_KNOWN } else { 0 },
        };
    }
}

/// The pages of one of front end 2's chunks whose entries say they are in the mirror, 64 a word, and
/// what of the chunk they reflect (None: look at it again).
struct Mirrored {
    seen: Option<super::fe2::MirrorSeen>,
    bits: Vec<u64>,
}

/// By the chunk's first page (`point_at_mirror`). Locked after `PENDING`.
static MIRRORED: Mutex<std::collections::BTreeMap<u64, Mirrored>> = Mutex::new(std::collections::BTreeMap::new());

/// `Mirrored::seen` by chunk (`MirrorSeen::word`; 0: None), read without the lock: written under it,
/// once the flags it stands for are queued.
static SEEN: [AtomicU64; super::fe2::MIRROR_CHUNKS] = [const { AtomicU64::new(0) }; super::fe2::MIRROR_CHUNKS];

/// The place in `SEEN` of the chunk with first page `first`.
fn seen_at(first: u64) -> &'static AtomicU64 {
    &SEEN[super::fe2::chunk_no(super::resident::page_at(first))]
}

/// The last look at all chunks (`point_at_mirror`): the low half of `fe2::mirror_stamp` from before
/// it above, the newest view it holds for below. 0: none.
static LOOKED: AtomicU64 = AtomicU64::new(0);

fn looked(stamp: u64, holds: u32) -> u64 {
    stamp << 32 | holds as u64
}

/// Whether the look `last` answers for view `want` with the changes at `stamp`.
fn still(last: u64, stamp: u64, want: u32) -> bool {
    last != 0 && last >> 32 == stamp & 0xFFFF_FFFF && last as u32 >= want
}

/// The entries of pages [first, first+n) are written by someone else now: no longer ours.
fn not_mirrored(first: u64, n: u64) {
    let end = first + n;
    for (&at, m) in MIRRORED.lock().range_mut(..end) {
        let last = at + 64 * m.bits.len() as u64;
        if last <= first {
            continue;
        }
        m.seen = None;
        seen_at(at).store(0, Ordering::Release);
        for w in (first.max(at) - at) / 64..(end.min(last) - at).div_ceil(64) {
            let base = at + 64 * w;
            let (a, b) = (first.max(base) - base, end.min(base + 64) - base);
            m.bits[w as usize] &= !((u64::MAX >> (64 - (b - a))) << a);
        }
    }
    super::fe2::any_changed();
}

/// Pages whose mark as GPU-written a CPU write took (`fe2::cpu_written`, `fe2::invalidate`), with
/// the flip it did. A batch recorded, not submitted yet, may have written such a page and read it
/// through the table: its own words are in the mirror alone until its write-back, but the next look
/// (any queue's, `point_at_mirror`) turns the entry to guest memory, ahead of that batch. (GTA VI's
/// sort of ray tree leaves: its table of places shares a page with constants the title writes; the
/// pass then took an old table, the tree lost leaves and gained loops, 2026-12-28.)
static UNMARKED: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());
/// Counts them: a batch looks again only after a new one (`unmarks`).
static UNMARKS: AtomicU64 = AtomicU64::new(0);
/// Flips a page is remembered for: longer than a batch stays open.
const UNMARKED_FLIPS: u64 = 4;
/// Above so many pages the old ones are looked for, once a flip (`UNMARKED_SWEPT`, the latest such
/// flip): a second look within a flip finds none. Looked for at each call, a load that marks more
/// pages than this in a few flips went through all of them for every page.
const UNMARKED_MANY: usize = 1 << 16;
static UNMARKED_SWEPT: AtomicU64 = AtomicU64::new(u64::MAX);
/// What batches that read through the table wrote of those pages, by batch (`own_pages`).
static OWN: Mutex<std::collections::BTreeMap<u64, Vec<(u64, u64)>>> = Mutex::new(std::collections::BTreeMap::new());
/// Batches with such pages, pages found, pages whose entry led to guest memory at the submission.
static OWN_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_PT_OWN=0`: batches run with the entries as the last look left them; 2: counted only.
fn own_mode() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PT_OWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Whether old pages are looked for among `len` now: at most once a flip.
fn sweep_due(len: usize, now: u64, swept: &AtomicU64) -> bool {
    len > UNMARKED_MANY && swept.swap(now, Ordering::Relaxed) != now
}

/// Pages `bits` of the 64 (or fewer) at guest `at` are marked GPU-written no longer.
pub fn unmarked(at: u64, bits: u64) {
    if own_mode() == 0 {
        return;
    }
    let Some(first) = page_of(at) else { return };
    let now = super::FRAMES.load(Ordering::Relaxed);
    let mut m = UNMARKED.lock();
    if sweep_due(m.len(), now, &UNMARKED_SWEPT) {
        m.retain(|_, f| *f + UNMARKED_FLIPS >= now);
    }
    UNMARKS.fetch_add(1, Ordering::AcqRel);
    let mut b = bits;
    while b != 0 {
        m.insert(first + b.trailing_zeros() as u64, now);
        b &= b - 1;
    }
}

/// How often marks were taken so far.
pub fn unmarks() -> u64 {
    UNMARKS.load(Ordering::Acquire)
}

/// The unmarked pages of `writes`, as runs of (first page, pages).
fn unmarked_in(m: &mut std::collections::BTreeMap<u64, u64>, now: u64, writes: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut old = Vec::new();
    for (a, n) in writes {
        let (a, e) = (a.max(PT_BASE), a.saturating_add(n).min(PT_END));
        if a >= e {
            continue;
        }
        let (lo, hi) = ((a - PT_BASE) >> PT_PAGE_SHIFT, (e - 1 - PT_BASE) >> PT_PAGE_SHIFT);
        for (&p, &f) in m.range(lo..=hi) {
            if f + UNMARKED_FLIPS < now {
                old.push(p);
                continue;
            }
            match runs.last_mut() {
                Some(r) if p < r.0 + r.1 && p >= r.0 => {}
                Some(r) if r.0 + r.1 == p => r.1 += 1,
                _ => runs.push((p, 1)),
            }
        }
    }
    for p in old {
        m.remove(&p);
    }
    runs
}

/// The pages among `writes` (what an open batch wrote) whose mark a CPU write took: guest (base,
/// bytes). What the CPU wrote there is not in the mirror unless it is placed again.
pub fn own_pages(writes: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    if own_mode() == 0 {
        return Vec::new();
    }
    let mut m = UNMARKED.lock();
    if m.is_empty() {
        return Vec::new();
    }
    // (A window's writes by the places they borrow, the pages found by their own addresses again.)
    let writes = writes.map(|(a, n)| (if a >= PT_END { page_of(a).map_or(a, |p| PT_BASE + (p << PT_PAGE_SHIFT) + a % PAGE) } else { a }, n));
    unmarked_in(&mut m, super::FRAMES.load(Ordering::Relaxed), writes).into_iter().map(|(p, n)| (super::resident::page_at(p), n << PT_PAGE_SHIFT)).collect()
}

/// Batch `seq`, about to be submitted, reads through the table and wrote `writes`.
pub fn batch_reads_own(seq: u64, writes: &[(u64, u64)]) {
    let own = own_pages(writes.iter().copied());
    if !own.is_empty() {
        OWN.lock().insert(seq, own);
    }
}

/// Whether batch `seq` has pages of its own to read (it is submitted by itself: the entries it needs
/// are not those of the batches behind it). Whatever their entries say now: they may be turned
/// between this look and the submission, which plays the lists first.
pub fn has_own(seq: u64) -> bool {
    OWN.lock().contains_key(&seq)
}

/// The pages of [first, first+n) whose entries do not lead into the mirror (`Mirrored::bits`), as
/// runs of (first page, pages).
fn led_out(m: &std::collections::BTreeMap<u64, Mirrored>, first: u64, n: u64) -> Vec<(u64, u64)> {
    let end = first + n;
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut at = first;
    while at < end {
        // (The 64 pages `at` lies in, by the chunk that has them; no chunk looked at: none led.)
        let base = at & !63;
        let had = m.range(..=at).next_back().and_then(|(&c, m)| m.bits.get(((base - c) / 64) as usize).copied()).unwrap_or(0);
        let e = end.min(base + 64);
        let mut out = !had & (u64::MAX >> (64 - (e - at))) << (at - base);
        while out != 0 {
            let k = out.trailing_zeros() as u64;
            let len = (!(out >> k)).trailing_zeros().min(64 - k as u32) as u64;
            out &= !((u64::MAX >> (64 - len)) << k);
            match runs.last_mut() {
                Some(r) if r.0 + r.1 == base + k => r.1 += len,
                _ => runs.push((base + k, len)),
            }
        }
        at = e;
    }
    runs
}

#[cfg(test)]
#[test]
fn pages_led_out_of_the_mirror_are_found_as_runs() {
    let mut bits = vec![0u64; 4];
    bits[0] = !(1 << 5);
    bits[1] = u64::MAX << 2;
    let m = std::collections::BTreeMap::from([(640, Mirrored { seen: None, bits })]);
    assert_eq!(led_out(&m, 640, 128), vec![(645, 1), (704, 2)]);
    assert_eq!(led_out(&m, 646, 58), vec![], "all led");
    assert_eq!(led_out(&m, 700, 5), vec![(704, 1)], "cut at both ends");
    assert_eq!(led_out(&m, 760, 16), vec![(768, 8)], "across words");
    assert_eq!(led_out(&m, 100, 200), vec![(100, 200)], "no chunk there: none led");
}

/// For the batches up to `seq`: the entries of their own pages led into the mirror for them, and
/// back to where the last look left them for the batches after. (Under `PENDING`.)
fn own_runs(seq: u64) -> (Vec<Run>, Vec<Run>) {
    let own = {
        let mut o = OWN.lock();
        if o.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let later = o.split_off(&(seq + 1));
        std::mem::replace(&mut *o, later)
    };
    // (Ranges of several batches may overlap: sorted, each page once.)
    let mut pages: Vec<(u64, u64)> = own.values().flatten().map(|&(a, n)| (super::resident::page_no(a), n >> PT_PAGE_SHIFT)).collect();
    pages.sort_unstable();
    OWN_STATS[0].fetch_add(own.len() as u64, Ordering::Relaxed);
    let m = MIRRORED.lock();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut upto = 0;
    for (p, n) in pages {
        let (a, e) = (p.max(upto), p + n);
        if a < e {
            OWN_STATS[1].fetch_add(e - a, Ordering::Relaxed);
            runs.extend(led_out(&m, a, e - a));
            upto = e;
        }
    }
    drop(m);
    let n: u64 = runs.iter().map(|r| r.1).sum();
    if n != 0 && OWN_STATS[2].fetch_add(n, Ordering::Relaxed) < 40 {
        let (p, k) = runs[0];
        crate::info!("gpu: page table: batches up to #{seq} wrote {n} page(s) whose entries lead to guest memory, the first {k} from {:#x}: led into the mirror for them", PT_BASE + (p << PT_PAGE_SHIFT));
    }
    if own_mode() != 1 {
        return (Vec::new(), Vec::new());
    }
    let to = |dev: u64| runs.iter().map(|&(p, n)| Run::table(p, n, dev)).collect();
    (to(FLAG_ON), to(FLAG_OFF))
}

#[cfg(test)]
#[test]
fn old_unmarked_pages_are_looked_for_once_a_flip() {
    let swept = AtomicU64::new(u64::MAX);
    let looks = |len, flip| (0..1000).filter(|_| sweep_due(len, flip, &swept)).count();
    assert_eq!(looks(UNMARKED_MANY, 7), 0, "few pages");
    assert_eq!(looks(UNMARKED_MANY + 1, 7), 1, "many: once, however many calls the flip has");
    assert_eq!(looks(UNMARKED_MANY + 1, 8), 1, "and at the next flip again");
}

#[cfg(test)]
#[test]
fn unmarked_pages_of_a_batchs_writes_are_found_once_and_forgotten() {
    let page = |p: u64| PT_BASE + (p << PT_PAGE_SHIFT);
    let mut m = std::collections::BTreeMap::from([(10, 100), (11, 100), (13, 100), (20, 90)]);
    let writes = [(page(9) + 8, 3 << PT_PAGE_SHIFT), (page(11), 16), (page(13) + 100, 4), (page(20), 4)];
    assert_eq!(unmarked_in(&mut m, 101, writes.into_iter()), vec![(10, 2), (13, 1)], "each page once; an old one not");
    assert!(!m.contains_key(&20), "the old one forgotten");
    assert_eq!(unmarked_in(&mut m, 101, [(page(12), 1 << PT_PAGE_SHIFT)].into_iter()), vec![], "beside them");
    assert_eq!(unmarked_in(&mut m, 101, [(16, 16)].into_iter()), vec![], "outside the table's span");
}

/// Whether pages are flagged (`DS_PT_MIRROR=0`: guest memory itself is read).
fn mirror_entries() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PT_MIRROR").ok().as_deref() != Some("0"))
}

/// For a command that reads guest memory through the table, as it is recorded (`want`: the epoch
/// whose CPU writes it must see, `ep`: the epoch now, both as for `fe2::ensure`): the pages to read
/// in the mirror (`fe2::mirror_pages`) are flagged so, the others not. A ray walks hundreds of tree
/// nodes; from system memory each is a transfer over the bus, and what earlier commands of the
/// batch built is in the mirror alone.
pub fn point_at_mirror(want: u32, ep: u32) {
    let va = super::resident::mirror_address();
    if !made() || va == 0 || va != MIRROR_AT.load(Ordering::Relaxed) || !mirror_entries() || !super::fe2::on() {
        return;
    }
    // (Read before anything looked at: a change during the look makes the next one look again.)
    let stamp = super::fe2::mirror_stamp();
    if super::tune::mirror_still() && still(LOOKED.load(Ordering::Acquire), stamp, want) {
        MIRROR_STATS[7].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let t0 = std::time::Instant::now();
    let first_of = super::resident::page_no;
    // (Chunks whose pages changed, with their bits: looked up without the locks, which the takes
    // would hold for long.)
    let mut news = Vec::new();
    let (takes, pages, holds) = super::fe2::mirror_pages(want, ep, |a| read_by_address(a), |at, changes, host| super::fe2::seen_view(SEEN[super::fe2::chunk_no(at)].load(Ordering::Acquire), changes, host), |at, seen, bits| news.push((first_of(at), seen, *bits)));
    let checked = t0.elapsed();
    if !news.is_empty() {
        flag_pages(&news);
    }
    // (After the flags are queued: who finds this needs them in its batch.)
    LOOKED.store(looked(stamp, holds), Ordering::Release);
    if super::exec::profiling() {
        let name = std::thread::current().name().unwrap_or("?").to_string();
        let mut m = BY_THREAD.lock();
        let e = m.entry(name).or_default();
        e.0 += 1;
        e.1 += checked.as_micros() as u64;
    }
    for (k, v) in [1, 0, 0, (t0.elapsed() - checked).as_micros() as u64, takes, pages, checked.as_micros() as u64].into_iter().enumerate() {
        MIRROR_STATS[k].fetch_add(v, Ordering::Relaxed);
    }
}

/// Queues the flags of the pages that changed: per chunk its first page, what its bits reflect, the
/// bits.
fn flag_pages(news: &[(u64, super::fe2::MirrorSeen, [u64; super::fe2::WORDS])]) {
    let mut p = PENDING.lock();
    let mut m = MIRRORED.lock();
    // (Runs of pages to change, joined across words: (first page, pages, into the mirror).)
    let mut runs: Vec<(u64, u64, bool)> = Vec::new();
    for (first, seen, bits) in news {
        let m = m.entry(*first).or_insert_with(|| Mirrored { seen: None, bits: vec![0; bits.len()] });
        // (Another recorder looked at the chunk later and was here first.)
        if m.seen.is_some_and(|s| s.newer_than(seen)) {
            continue;
        }
        m.seen = Some(*seen);
        for (w, (had, &now)) in m.bits.iter_mut().zip(bits).enumerate() {
            let mut diff = *had ^ now;
            *had = now;
            while diff != 0 {
                let k = diff.trailing_zeros() as u64;
                let on = now >> k & 1 != 0;
                let same = if on { diff & now } else { diff & !now };
                let n = (!(same >> k)).trailing_zeros().min(64 - k as u32) as u64;
                diff &= !((u64::MAX >> (64 - n)) << k);
                let page = first + 64 * w as u64 + k;
                match runs.last_mut() {
                    Some(r) if r.0 + r.1 == page && r.2 == on => r.1 += n,
                    _ => runs.push((page, n, on)),
                }
            }
        }
    }
    p.extend(runs.iter().map(|&(first, n, on)| Run::table(first, n, if on { FLAG_ON } else { FLAG_OFF })));
    // (Who finds these needs the flags queued: after them.)
    for (first, ..) in news {
        if let Some(s) = m.get(first).and_then(|m| m.seen) {
            seen_at(*first).store(s.word(), Ordering::Release);
        }
    }
    drop(m);
    drop(p);
    MIRROR_STATS[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    MIRROR_STATS[2].fetch_add(runs.iter().map(|r| r.1).sum(), Ordering::Relaxed);
}

/// `point_at_mirror` by thread while profiling: calls, microseconds checking.
static BY_THREAD: Mutex<std::collections::BTreeMap<String, (u64, u64)>> = Mutex::new(std::collections::BTreeMap::new());

/// `point_at_mirror`: calls, runs and pages changed, microseconds; takes of its
/// checks (`fe2::mirror_pages`), pages taken, microseconds; calls with nothing changed since the
/// last look (not among the first).
static MIRROR_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// `DS_PT_RIDE=0`: every update is a submission of its own.
fn ride() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PT_RIDE").ok().as_deref() != Some("0"))
}

/// The queued updates as a command buffer to go first in the main queue's batch `seq` (the
/// submission that signals it); None: none queued, or they went to the queue by themselves
/// (`submit_pending`). On their own they were 11 submissions a frame in Galactic Racer, 0.45 ms of
/// the submitting thread, each one cutting the batches around it apart (2026-12-17).
pub(super) fn pending_for(seq: u64, cwait: u64) -> Result<Option<hal::CmdBuffer>, String> {
    // (With a compute queue the update waits for that queue's work, the batch need not.)
    if !ride() || hal::timelines().compute.is_some() {
        return submit_pending(seq, cwait).map(|_| None);
    }
    let _trace = super::timeline::section("record pagetable");
    let mut u = UPDATER.lock();
    let Some((cmd, staging)) = record_pending(&mut u, seq)? else { return Ok(None) };
    u.as_mut().ok_or("no page table updater")?.flights.push(Flight { cmd, landed: Landed::Batch(seq), staging, id: flight_runs() });
    Ok(Some(cmd))
}

/// Copies the queued updates into the table on the main queue, before the
/// batch about to be submitted (called in sequence order, `submit_batch`),
/// after batch `cwait` of the compute family's queue (ordered async
/// compute: its shaders read the old entries; 0: none).
pub(super) fn submit_pending(seq: u64, cwait: u64) -> Result<(), String> {
    let _trace = super::timeline::section("submit pagetable");
    let mut u = UPDATER.lock();
    let Some((cmd, staging)) = record_pending(&mut u, seq)? else { return Ok(()) };
    let fence = hal::create_fence(false).map_err(|e| format!("page table fence: {e}"))?;
    super::exec::sent_unstamped();
    match hal::timelines().compute {
        Some(t) if cwait > hal::timeline_value(t) => hal::submit(hal::Queue::Main, &[cmd], &[(t, cwait, hal::Wait::All)], &[], Some(fence))?,
        _ => hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence))?,
    }
    u.as_mut().ok_or("no page table updater")?.flights.push(Flight { cmd, landed: Landed::Fence(fence), staging, id: flight_runs() });
    Ok(())
}

/// The queued updates recorded: the command buffer and the buffer it copies from (None: none
/// queued). Frees the earlier ones that have run, their buffers kept for the next.
fn record_pending(u: &mut Option<Updater>, seq: u64) -> Result<Option<(hal::CmdBuffer, Staging)>, String> {
    if !made() {
        return Ok(None);
    }
    let runs = {
        let mut q = PENDING.lock();
        TAKE_STAMP.store(PUSHES.load(Ordering::Acquire), Ordering::Release);
        let (on, off) = own_runs(seq);
        let taken = std::mem::replace(&mut *q, off);
        (taken, on)
    };
    let (mut runs, on) = runs;
    let queued = runs.len();
    runs.extend(on);
    if runs.is_empty() {
        return Ok(None);
    }
    // (A failure past this point must not lose the runs: a lost clear leaves the card an entry into
    // memory that is freed later, and the GPUVM fault that follows names a freed import (a title,
    // 2026-12-27). They go back in front of what was queued meanwhile, and are recorded next time;
    // writing an entry twice is harmless.)
    match record_runs(u, &runs) {
        Err(e) => {
            // (Not those for this batch alone: the entries stay as the last look left them.)
            runs.truncate(queued);
            put_back(&mut PENDING.lock(), runs);
            RUNS_KEPT_AT_ERROR.fetch_add(1, Ordering::Relaxed);
            Err(e)
        }
        ok => ok,
    }
}

#[cfg(test)]
#[test]
fn a_windows_leaf_entries_follow_the_borrowed_ones() {
    use super::borrowed::{Window, test_set};
    if rdna::translate::block_packed() {
        return;
    }
    let chunk = 1u64 << super::resident::SLOT_SHIFT;
    let lo = PT_END + 200 * chunk;
    let w: &'static Window = Box::leak(Box::new(Window::new(lo, lo + 2 * chunk, &[]).unwrap()));
    test_set(Some(w));
    let (dev, mirror) = (0x9_0000_0000u64, 0x50_0000_0000u64);
    let mut runs = Vec::new();
    borrowed_runs(&mut runs, lo, chunk, dev);
    assert!(runs.is_empty() && page_of(lo).is_none(), "no chunk of it opened");
    assert!(w.open(lo, chunk));
    // Six pages over a leaf's edge (2 MiB), mapped: only the opened chunk's borrowed entries.
    let g = lo + (LEAF - 3) * PAGE;
    borrowed_runs(&mut runs, g, 6 * PAGE, dev);
    borrowed_runs(&mut runs, lo + chunk, PAGE, dev);
    let p = page_of(g).unwrap();
    assert!(read_by_address(g) && !known(p), "checked for CPU writes though no program can report it");
    assert_eq!(runs.iter().map(|r| (r.buf, r.first, r.n, r.dev)).collect::<Vec<_>>(), [(0, p, 6, dev)]);
    let mut e = vec![0u64; (p + 8) as usize];
    let set = |e: &mut Vec<u64>, first: u64, n: u64, to: u64| apply(&mut e[first as usize..(first + n) as usize], first, to);
    set(&mut e, p, 6, dev);
    // Two pages in the mirror, one of them across the edge.
    set(&mut e, p + 2, 2, FLAG_ON);
    let block = g >> PT_DIR_SHIFT;
    let leaf = |b: u64| Some(if b == block { 5 } else { POOL_LEAVES + 1 });
    let o = lead_outer(&e, &[(0, p + 8)], w, leaf);
    assert_eq!(o, [Outer { buf: 1, first: 5 * LEAF + LEAF - 3, n: 3, page: p }, Outer { buf: 2, first: LEAF, n: 3, page: p + 3 }], "in two leaves, unmapped pages left out");
    let leads = |e: &[u64]| (p..p + 6).map(|k| outer_entry(e[k as usize], k, mirror)).collect::<Vec<_>>();
    let own = |k: u64| dev + k * PAGE;
    assert_eq!(leads(&e), [own(0), own(1), mirror + (p + 2) * PAGE, mirror + (p + 3) * PAGE, own(4), own(5)]);
    assert_eq!(mirror + (p + 2) * PAGE, mirror + super::resident::mirror_at(g + 2 * PAGE), "the place its bindings use");
    // The borrowed entries lead to guest memory all the while; off again, the leaf's do too.
    assert!((0..6).all(|k| e[(p + k) as usize] & !PT_FLAGS == own(k)));
    set(&mut e, p + 2, 2, FLAG_OFF);
    assert_eq!(leads(&e), (0..6).map(own).collect::<Vec<_>>());
    // Flagged, then mapped anew: guest memory at the new address, until a look leads it again.
    set(&mut e, p, 6, FLAG_ON);
    set(&mut e, p, 6, 2 * dev);
    assert_eq!(leads(&e)[5], 2 * dev + 5 * PAGE);
    // Cleared: flags do nothing, and nothing is written over the leaf's own clear.
    set(&mut e, p, 6, 0);
    set(&mut e, p, 6, FLAG_ON);
    assert!(lead_outer(&e, &[(p, p + 6)], w, leaf).is_empty());
    test_set(None);
}

/// What an import's free asks knows both entries of a window's page, and the leaf's as a flag left
/// it: an old address there would name a freed import that nothing leads to, or miss one.
#[cfg(test)]
#[test]
fn a_frees_look_sees_both_entries_of_a_windows_page() {
    use super::borrowed::{Window, test_set};
    if rdna::translate::block_packed() {
        return;
    }
    let chunk = 1u64 << super::resident::SLOT_SHIFT;
    let lo = PT_END + 300 * chunk;
    let w: &'static Window = Box::leak(Box::new(Window::new(lo, lo + chunk, &[]).unwrap()));
    test_set(Some(w));
    let (dev, mirror, g) = (0x9_0000_0000u64, 0x50_0000_0000u64, lo + 7 * PAGE);
    let of = std::collections::HashMap::from([(g >> PT_DIR_SHIFT, 3u64)]);
    let mut copy = std::collections::BTreeMap::new();
    let at = 3 * LEAF + (g >> PT_PAGE_SHIFT) % LEAF;
    // Before its chunk is opened: the leaf's alone.
    assert!(copy_leaf(&mut copy, 1, at, [dev].into_iter()));
    assert_eq!(recorded_entries(g, &[], &of, &copy).collect::<Vec<_>>(), [(dev, 1, at)]);
    assert!(w.open(lo, chunk));
    let p = page_of(g).unwrap();
    let mut e = vec![0u64; p as usize + 1];
    apply(&mut e[p as usize..], p, dev);
    assert!(!copy_leaf(&mut copy, 1, at, [outer_entry(e[p as usize], p, mirror)].into_iter()), "the same address: nothing to wait for");
    // Led into the mirror: the borrowed entry alone still leads to the import; the leaf's changed.
    apply(&mut e[p as usize..], p, FLAG_ON);
    assert!(copy_leaf(&mut copy, 1, at, [outer_entry(e[p as usize], p, mirror)].into_iter()), "a flag moves it");
    assert_eq!(recorded_entries(g, &e, &of, &copy).collect::<Vec<_>>(), [(dev, 0, p), (mirror + p * PAGE, 1, at)]);
    // An address of the span has one entry, as ever.
    assert_eq!(recorded_entries(PT_BASE + PAGE, &[0, dev | PT_IN_MIRROR], &of, &copy).collect::<Vec<_>>(), [(dev, 0, 1)]);
    test_set(None);
}

#[cfg(test)]
#[test]
fn the_list_of_leads_gives_the_parts_within_a_range() {
    let mut l = Leads::new();
    l.set(0x1000, 0x5000, 0x10_0000);
    l.set(0x8000, 0x9000, 0x20_0000);
    assert_eq!(l.within(0x3000, 0x8800), [(0x3000, 0x5000, 0x10_2000), (0x8000, 0x8800, 0x20_0000)]);
    assert!(l.within(0x5000, 0x8000).is_empty());
}

/// Runs taken for a recording that failed, back in front of those queued meanwhile: later runs of
/// the same pages win, so the order stays the order they were queued in.
fn put_back(queue: &mut Vec<Run>, runs: Vec<Run>) {
    let later = std::mem::replace(queue, runs);
    queue.extend(later);
}

/// Recordings of queued updates that failed and put their runs back (`record_pending`).
pub static RUNS_KEPT_AT_ERROR: AtomicU64 = AtomicU64::new(0);

fn record_runs(u: &mut Option<Updater>, runs: &[Run]) -> Result<Option<(hal::CmdBuffer, Staging)>, String> {
    let t = table().ok_or("no page table")?;
    let up = match u.as_mut() {
        Some(x) => x,
        None => {
            let pool = hal::create_cmd_pool(hal::Queue::Main, true).map_err(|e| format!("page table pool: {e}"))?;
            u.insert(Updater { pool, flights: Vec::new(), spare: Vec::new() })
        }
    };
    // Earlier updates that completed: freed.
    let batches = super::exec::batch_value();
    let Updater { pool, flights, spare } = up;
    flights.retain(|f| {
        let done = match f.landed {
            Landed::Fence(fence) => hal::fence_status(fence).unwrap_or(false),
            Landed::Batch(seq) => batches >= seq,
        };
        if done {
            if let Landed::Fence(fence) = f.landed {
                hal::destroy_fence(fence);
            }
            if free_check_on() {
                UNLANDED.lock().retain(|x| x.0 != f.id);
            }
            hal::free_cmds(*pool, &[f.cmd]);
            if staging_kept(spare.iter().map(|s| s.size).sum(), f.staging.size) {
                spare.push(f.staging);
            } else {
                hal::free_buffer(f.staging.buf, f.staging.mem);
            }
        }
        !done
    });
    // The table's own runs are applied to `entries` in order and copied once each as the union of
    // the pages they touched (merged spans): the last run of a page wins either way. Copied run by
    // run, GTA 6's title (2026-12-18) queued one update of 162 million entries, 1239 MiB of
    // staging (7 times the whole table: regions noted known, mirror flags and remaps of the same
    // pages again and again), which filled the GTT and lost the device.
    let mut entries = ENTRIES.lock();
    if entries.is_empty() {
        *entries = vec![0; PAGES as usize];
    }
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut others: Vec<Run> = Vec::new();
    for r in runs {
        if r.buf == 0 && r.first < PAGES {
            apply(&mut entries[r.first as usize..(r.first + r.n) as usize], r.first, r.dev);
            spans.push((r.first, r.first + r.n));
        } else {
            others.push(*r);
        }
    }
    if free_check_on() {
        // (Clears and new addresses; the flags' runs keep the address.)
        *RECORDED_RUNS.lock() = runs.iter().filter(|r| r.dev == 0 || r.dev > KNOWN_ON).map(|r| (r.buf, r.first, r.n)).collect();
    }
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    // (A window's pages: what programs load by follows from the entries as they are now.)
    let outer = super::borrowed::get().map_or(Vec::new(), |w| {
        let l = LEAVES.lock();
        lead_outer(&entries, &merged, w, |block| l.of.get(&block).copied())
    });
    let total: u64 = merged.iter().map(|&(a, b)| b - a).sum::<u64>() + others.iter().map(|r| r.n).sum::<u64>() + outer.iter().map(|o| o.n).sum::<u64>();
    let bytes = (total * 8).max(8);
    let from = match staging_fit(spare.iter().map(|s| s.size), bytes) {
        Some(i) => spare.swap_remove(i),
        None => {
            let size = staging_size(bytes);
            let (buf, mem, ptr) = hal::host_buffer(size, hal::BufUsage::TRANSFER_SRC)?;
            STAGING_MADE.fetch_add(1, Ordering::Relaxed);
            Staging { buf, mem, ptr: ptr as usize, size }
        }
    };
    let staging = from.buf;
    // (The merged spans cannot overlap: one copy command, no barriers between.)
    let mut whole = Vec::with_capacity(merged.len());
    let mut regions = Vec::with_capacity(others.len());
    let mut at = 0u64;
    unsafe {
        let words = ::platform::guestspace::host(from.ptr as u64) as *mut u64;
        for &(a, b) in &merged {
            std::ptr::copy_nonoverlapping(entries[a as usize..b as usize].as_ptr(), words.add(at as usize), (b - a) as usize);
            whole.push(hal::BufferCopy { src_offset: at * 8, dst_offset: t.at + a * 8, size: (b - a) * 8 });
            at += b - a;
        }
        let mut copy = LEAF_COPY.lock();
        for &Run { buf, first, n, dev } in &others {
            // (The directory, or a leaf: no flags. With `free_check_on` the leaves' entries are kept
            // on the CPU too, `LEAF_COPY`.)
            let mut kept = (buf > 0 && free_check_on()).then(|| {
                let v = copy.entry(buf).or_default();
                if v.len() < (first + n) as usize {
                    v.resize((POOL_LEAVES * LEAF) as usize, 0);
                }
                v
            });
            for k in 0..n {
                let e = if dev == 0 { 0 } else { (dev + k * PAGE) & !PT_FLAGS };
                words.add((at + k) as usize).write(e);
                if let Some(v) = kept.as_mut() {
                    v[(first + k) as usize] = e;
                }
            }
            regions.push((buf, hal::BufferCopy { src_offset: at * 8, dst_offset: first * 8, size: n * 8 }));
            at += n;
        }
        // (Last: they win over the same pages' maps above.)
        let mirror = MIRROR_AT.load(Ordering::Relaxed);
        for o in &outer {
            let value = |k: u64| outer_entry(entries[(o.page + k) as usize], o.page + k, mirror);
            for k in 0..o.n {
                words.add((at + k) as usize).write(value(k));
            }
            // (Here a flag changes where the entry leads: until the update has run the card holds
            // the old address.)
            if free_check_on() && copy_leaf(&mut copy, o.buf, o.first, (0..o.n).map(value)) {
                RECORDED_RUNS.lock().push((o.buf, o.first, o.n));
            }
            regions.push((o.buf, hal::BufferCopy { src_offset: at * 8, dst_offset: o.first * 8, size: o.n * 8 }));
            at += o.n;
        }
    }
    let cmd = hal::allocate_cmds(*pool, 1).map_err(|e| format!("page table command buffer: {e}"))?[0];
    {
        hal::begin(cmd, true).ok();
        // Later runs of the same pages win: copies in order, each behind
        // the last when they overlap (rare: a window dropped and imported
        // again before a batch).
        // (After the work before it: that reads the entries as they are, and a page flagged now may
        // still be on its way into the mirror.)
        let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
        hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
        let pools: Vec<hal::Buffer> = LEAVES.lock().pools.iter().map(|p| p.0).collect();
        if !whole.is_empty() {
            hal::Cmd::raw(cmd).copy_buffer(staging, t.buf, &whole);
        }
        // (The others lie past the table's entries, or in other buffers.)
        let mut done: Vec<(u32, u64, u64)> = Vec::new();
        for (buf, r) in &regions {
            let (a, b) = (r.dst_offset, r.dst_offset + r.size);
            if done.iter().any(|&(d, x, y)| d == *buf && x < b && a < y) {
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[mb], &[]);
                done.clear();
            }
            let (to, at) = if *buf == 0 { (t.buf, t.at) } else { (pools[*buf as usize - 1], 0) };
            hal::Cmd::raw(cmd).copy_buffer(staging, to, &[hal::BufferCopy { dst_offset: at + r.dst_offset, ..*r }]);
            done.push((*buf, a, b));
        }
        let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ);
        hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[mb], &[]);
        hal::end(cmd).ok();
    }
    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(bytes, Ordering::Relaxed);
    Ok(Some((cmd, from)))
}

/// Reads through unmapped pages the shaders counted, and the last one's
/// guest address.
pub fn misses() -> (u32, u64) {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return (0, 0) };
    // SAFETY: host-visible words the shaders update atomically.
    unsafe {
        let n = std::ptr::read_volatile(t.feedback);
        let lo = std::ptr::read_volatile(t.feedback.add(2)) as u64;
        let hi = std::ptr::read_volatile(t.feedback.add(3)) as u64;
        (n, lo | hi << 32)
    }
}

/// Where a ray tree began whose memory was gone when a ray walked it to `last` (GTA VI): its list
/// of 8-byte entries read as zeros, without an end mark, up to the program's own limit of 65,535
/// steps, 512 KiB on. (Trees lie on 64 KiB: 22 such addresses of two broken sessions, 2026-12-19,
/// lay up to 0x270 under or 0x6d8 over a multiple of it.) An inference, for the log only.
fn lost_tree(last: u64) -> Option<u64> {
    ((last + 0x8000) & !0xffff).checked_sub(0x8_0000).filter(|&t| t >= 0x100_0000_0000)
}

#[cfg(test)]
#[test]
fn a_lost_tree_begins_512_kib_before_its_last_read() {
    assert_eq!(lost_tree(0x4059_c86f_f98), Some(0x4059_c7f0_000));
    assert_eq!(lost_tree(0x4059_c880_098), Some(0x4059_c800_000));
    assert_eq!(lost_tree(0x4059_c870_6d8), Some(0x4059_c7f0_000));
    assert_eq!(lost_tree(0x4010_e600_048), Some(0x4010_e580_000));
    assert_eq!((lost_tree(0), lost_tree(0xc0)), (None, None));
}

/// The CPU's copy answers for pages of the span by page, and nothing outside it (`written_entry`:
/// in play no entry is copied from the GPU, whose copy can wait behind a batch of seconds).
#[test]
fn written_entries_by_page_within_the_span() {
    let mut entries = vec![0u64; 4];
    entries[2] = 0xabc0_0003;
    let page = 1u64 << PT_PAGE_SHIFT;
    assert_eq!(entry_of(&entries, PT_BASE + 2 * page), Some(0xabc0_0003));
    assert_eq!(entry_of(&entries, PT_BASE + 2 * page + page - 1), Some(0xabc0_0003));
    assert_eq!(entry_of(&entries, PT_BASE + page), Some(0));
    assert_eq!(entry_of(&entries, PT_BASE + 9 * page), None, "past the copy kept so far");
    assert_eq!(entry_of(&entries, PT_BASE.wrapping_sub(page)), None, "below the span");
    assert_eq!(entry_of(&entries, PT_END), None, "above the span");
}

/// What happened to the memory of `lost_tree`, and what is there now.
fn lost_tree_line(last: u64) -> String {
    let Some(t) = lost_tree(last) else { return String::new() };
    let now = crate::mem::vma_label(t).map_or("nothing mapped".into(), |(a, b, l)| format!("{a:#x}+{b:#x} {l}"));
    // (Its first words tell a tree from memory the title gave something else; the entry, whether
    // the GPU reads that same memory.)
    let words = peek_words(t).map_or("not readable".into(), |w| w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
    let entry = written_entry(t).map_or("not kept".into(), |e| format!("{e:#x}"));
    format!("; a tree may have begun at {t:#x} (now {now}, its entry as last written {entry}, its words {words}): {}", crate::hle::libs::ampr::history::of(t))
}

/// The 16 dwords at `a`, None where it cannot be read (no fault: the title may unmap it now).
fn peek_words(a: u64) -> Option<[u32; 16]> {
    use crate::platform::os::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let (mut w, mut n) = ([0u32; 16], 0usize);
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), ::platform::guestspace::host(a as u64) as *const core::ffi::c_void, w.as_mut_ptr() as *mut core::ffi::c_void, 64, &mut n) } != 0;
    (ok && n == 64).then_some(w)
}

#[cfg(test)]
#[test]
fn words_are_peeked_without_a_fault() {
    let here: [u32; 16] = core::array::from_fn(|i| i as u32 + 7);
    assert_eq!(peek_words(here.as_ptr() as u64), Some(here));
    assert_eq!(peek_words(0x10), None);
}

const _: () = assert!(PT_MISS_FLOOR <= crate::mem::GUEST_BASE);

/// How the slots are dealt out after `takes` takes (`PT_MISS_MIX`): odd, its bits spread.
fn miss_mix(takes: u64) -> u64 {
    let x = takes.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ x >> 31) | 1
}

#[cfg(test)]
#[test]
fn no_block_hides_another_ones_missing_page_for_long() {
    use rdna::translate::miss_slot;
    // A table of addresses whose page is not imported reads as zeros: reads at zero and an offset
    // take no slot; those the title only reserved do, and by the address's low bits the table's
    // first block met them in slot 0 every time.
    let (table, reserved) = (0x87f_0000_0000u64, 0x800_0000_0000u64);
    assert_eq!((table >> 16) & 63, (reserved >> 16) & 63);
    for g in [0, 4, 0x1f_ffe0, 0xffff_ffff] {
        assert_eq!(miss_slot(g, miss_mix(0)), None, "{g:#x}");
    }
    for block in [table, table + 0x1e_0000, table + 0x40_0000, table + 0x7e_2200] {
        let met = (0..256).filter(|&n| miss_slot(block, miss_mix(n)) == miss_slot(reserved, miss_mix(n))).count();
        assert!(met < 16, "{block:#x} met in {met} of 256");
        let run = (0..256u64).fold((0, 0), |(most, now), n| if miss_slot(block, miss_mix(n)) == miss_slot(reserved, miss_mix(n)) { (most.max(now + 1), now + 1) } else { (most, 0) }).0;
        assert!(run <= 2, "{block:#x} hidden {run} takes on end");
    }
    // Every slot is one, and a lone table of 64 blocks fills most of them.
    let used: std::collections::BTreeSet<u64> = (0..64).filter_map(|b| miss_slot(table + (b << 16), miss_mix(3))).collect();
    assert!(used.iter().all(|&k| k < PT_MISS_SLOTS) && used.len() > 24, "{}", used.len());
}

/// The guest addresses read unmapped since the last call, at most one a slot (`PT_MISSES`).
fn take_misses() -> Vec<u64> {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return Vec::new() };
    // Dealt out anew for the reads to come (one still running may take a slot of the old deal:
    // the slots hold whole addresses, so that is as good).
    static TAKES: AtomicU64 = AtomicU64::new(0);
    // SAFETY: as below; the shaders only read it.
    unsafe { AtomicU64::from_ptr(t.feedback.add(PT_MISS_MIX as usize / 4) as *mut u64) }.store(miss_mix(TAKES.fetch_add(1, Ordering::Relaxed) + 1), Ordering::Relaxed);
    (0..PT_MISS_SLOTS as usize)
        .filter_map(|k| {
            // SAFETY: host-visible, 8-byte aligned words the shaders store addresses into.
            let w = unsafe { AtomicU64::from_ptr(t.feedback.add(PT_MISSES as usize / 4 + 2 * k) as *mut u64) };
            Some(w.load(Ordering::Relaxed)).filter(|&a| a != 0).inspect(|_| w.store(0, Ordering::Relaxed))
        })
        .collect()
}

/// Guest memory imported at most a flip for reads that missed (each import pins its pages).
const PAGE_IN_MAX: u64 = 32 << 20;

/// Once a flip: the guest memory shaders read through the table without a mapping, imported
/// (`exec::import_missed`): programs that compute guest addresses (`Output::guest_reads`) find
/// memory no buffer binding imported from then on. A read before that gave 0.
///
/// On a thread of its own. The flip's holds the display's lock, and an import may wait for the GPU:
/// the GPU waited for the CP effects of a batch, those probably for that lock, and nothing moved
/// again (a title loading a match, 2026-12-23; 5f3b35b56 on the breadth line). While one pass runs
/// the slots stay as they are for a later flip.
pub fn page_in_misses() {
    if misses().0 == 0 {
        return;
    }
    static ONE: Alone = Alone::new();
    let Some(pass) = ONE.enter() else { return };
    let addresses = take_misses();
    if addresses.is_empty() {
        return;
    }
    let run = move || {
        let _pass = pass;
        page_in(addresses);
    };
    if let Err(e) = std::thread::Builder::new().name("gpu-page-in".into()).spawn(run) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("gpu: guest page table: no thread to import missed pages on: {e}"));
    }
}

/// Lets one pass in at a time; it ends when what `enter` gave is dropped.
struct Alone(std::sync::atomic::AtomicBool);

struct Pass(&'static Alone);

impl Alone {
    const fn new() -> Alone {
        Alone(std::sync::atomic::AtomicBool::new(false))
    }

    fn enter(&'static self) -> Option<Pass> {
        (!self.0.swap(true, Ordering::AcqRel)).then(|| Pass(self))
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        self.0 .0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[test]
fn one_pass_at_a_time() {
    static ONE: Alone = Alone::new();
    let first = ONE.enter();
    assert!(first.is_some() && ONE.enter().is_none());
    let (go, wait) = std::sync::mpsc::channel::<()>();
    let t = std::thread::spawn(move || {
        let _pass = first;
        wait.recv().ok();
    });
    assert!(ONE.enter().is_none(), "it runs on another thread");
    go.send(()).unwrap();
    t.join().unwrap();
    assert!(ONE.enter().is_some());
}

/// Imports what lies at the guest addresses shaders missed.
fn page_in(addresses: Vec<u64>) {
    let mut room = PAGE_IN_MAX;
    for at in addresses {
        // (What is left is read again, and reported again.)
        if room == 0 {
            break;
        }
        let (what, bytes) = super::exec::import_missed(at);
        room = room.saturating_sub(bytes);
        PAGED_IN.fetch_add(bytes, Ordering::Relaxed);
        PAGE_INS.fetch_add((bytes != 0) as u64, Ordering::Relaxed);
        static LOGGED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
        if LOGGED[what as usize].fetch_add(1, Ordering::Relaxed) < 16 {
            let entry = if what == super::exec::Missed::Window { written_entry(at) } else { None };
            crate::info!("gpu: guest page table: {at:#x} read unmapped by a shader ({} such reads so far): {what:?}{}; {}{}; batch {} completed", misses().0, entry.map_or(String::new(), |e| format!(", its entry {e:#x}")), crate::hle::libs::ampr::history::of(at), lost_tree_line(at), super::exec::completed_seq());
        }
    }
}

/// Imports made for reads that missed.
static PAGE_INS: AtomicU64 = AtomicU64::new(0);

#[cfg(gpu_metal)]
pub fn page_ins() -> u64 {
    PAGE_INS.load(Ordering::Relaxed)
}

/// Bytes imported for reads that missed (status).
static PAGED_IN: AtomicU64 = AtomicU64::new(0);

/// The mirror's address the table hands to programs ([`PT_MIRROR`]) set to `va`: 0 is what a session
/// without a mirror has there, while a test keeps the mirror to see what is written into it.
#[cfg(all(test, gpu_vulkan))]
pub fn hand_out_mirror(va: u64) -> Result<(), String> {
    let t = table().ok_or("no table")?;
    super::resident::one_off_now(|cmd| hal::Cmd::raw(cmd).update_buffer(t.buf, t.at + PT_MIRROR, &va.to_le_bytes()))
}

/// Diagnosis: the table's entry for guest page `guest` as the GPU sees it
/// (a synchronous copy into host memory).
pub fn read_entry(guest: u64) -> Option<u64> {
    let t = TABLE.get()?.as_ref()?;
    let (buf, at, page) = if (PT_BASE..PT_END).contains(&guest) {
        (t.buf, t.at, (guest - PT_BASE) >> PT_PAGE_SHIFT)
    } else {
        let l = LEAVES.lock();
        let Some(&leaf) = l.of.get(&(guest >> PT_DIR_SHIFT)) else { return (guest < PT_SPACE).then_some(0) };
        (l.pools[(leaf / POOL_LEAVES) as usize].0, 0, leaf % POOL_LEAVES * LEAF + (guest >> PT_PAGE_SHIFT) % LEAF)
    };
    unsafe {
        let (hb, hm, hp) = hal::host_buffer(8, hal::BufUsage::TRANSFER_DST).ok()?;
        let pool = hal::create_cmd_pool(hal::Queue::Main, false).ok()?;
        let cmd = hal::allocate_cmds(pool, 1).ok()?[0];
        let fence = hal::create_fence(false).ok()?;
        hal::begin(cmd, true).ok();
        let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
        hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
        hal::Cmd::raw(cmd).copy_buffer(buf, hb, &[hal::BufferCopy { src_offset: at + page * 8, dst_offset: 0, size: 8 }]);
        hal::end(cmd).ok();
        if hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).is_err() {
            hal::destroy_fence(fence);
            hal::destroy_cmd_pool(pool);
            hal::free_buffer(hb, hm);
            return None;
        }
        // (Past the wait's limit the copy may still be queued behind a long batch: its command
        // buffer, fence and buffer stay alive, left, and are never touched again. Destroyed then,
        // the queue's submit thread met them freed and the driver took the process down: a batch
        // of 2,091 ms against a limit of 2,000, Ratchet & Clank, 2026-12-24.)
        if hal::wait_fence_done(fence, 2_000_000_000).is_err() {
            if READS_LEFT.fetch_add(1, Ordering::Relaxed) == 0 {
                crate::warn!("gpu: guest page table: a read of an entry did not complete in 2 s (a long batch ahead of it): its command buffer, fence and buffer are left alive (counted in the status line)");
            }
            return None;
        }
        let v = std::ptr::read_volatile(::platform::guestspace::host(hp as u64) as *const u64);
        hal::destroy_fence(fence);
        hal::destroy_cmd_pool(pool);
        hal::free_buffer(hb, hm);
        Some(v)
    }
}

/// Reads of an entry (`read_entry`) whose copy did not complete within the wait: their objects
/// are left alive.
static READS_LEFT: AtomicU64 = AtomicU64::new(0);

/// The table's entry for guest page `guest` as the runtime last wrote it (its copy on the CPU,
/// `ENTRIES`, kept for the table's span; None outside it, or before the first update). Reads
/// nothing on the GPU: for log lines in play, where `read_entry`'s synchronous copy waits behind
/// the GPU's batches.
pub fn written_entry(guest: u64) -> Option<u64> {
    entry_of(&ENTRIES.lock(), guest)
}

/// Entry `guest` of `entries` (the CPU's copy of the span's entries).
fn entry_of(entries: &[u64], guest: u64) -> Option<u64> {
    if !(PT_BASE..PT_END).contains(&guest) {
        return None;
    }
    entries.get(((guest - PT_BASE) >> PT_PAGE_SHIFT) as usize).copied()
}

/// Whether one of `runs` gives entry `at` of buffer `buf` (`Run::buf`) an address.
fn is_queued(runs: &[Run], buf: u32, at: u64) -> bool {
    runs.iter().any(|r| r.buf == buf && r.dev > KNOWN_ON && (r.first..r.first + r.n).contains(&at))
}

#[cfg(test)]
#[test]
fn a_queued_update_is_found() {
    let runs = [Run { buf: 1, first: 10, n: 4, dev: 0 }, Run { buf: 2, first: 10, n: 4, dev: 0x1_0000 }];
    assert!(is_queued(&runs, 2, 10) && is_queued(&runs, 2, 13));
    assert!(!is_queued(&runs, 2, 14) && !is_queued(&runs, 1, 10), "past its end; a clear");
}

/// What a leaf's entry should be: what the page's borrowed entry says (`led`) where it has one,
/// even if that is nothing; else where the memory mapped there is.
fn wanted(led: Option<u64>, direct: u64) -> u64 {
    led.unwrap_or(direct)
}

#[cfg(test)]
#[test]
fn a_leaf_at_guest_memory_is_wrong_while_its_page_is_led_into_the_mirror() {
    let (page, mirror, host) = (7, 0x50_0000_0000u64, 0x9_0000_0000u64);
    let on = Some(outer_entry(host | PT_IN_MIRROR, page, mirror));
    let off = Some(outer_entry(host, page, mirror));
    let place = mirror + 7 * PAGE;
    assert_eq!((wanted(on, host), wanted(off, host)), (place, host));
    assert!(wanted(on, host) != host && wanted(off, host) != place, "the other one is wrong each time");
    assert_eq!((wanted(None, host), wanted(Some(0), host)), (host, 0));
}

/// Diagnosis (`ptaudit`): the leaves outside the table's span as the GPU sees them, each entry
/// against the direct memory mapped there now: right, missing, leading elsewhere, left over where
/// nothing is mapped; the directory's entries against the leaves. (A missing entry whose update is
/// still queued is counted as such: while a title loads there are thousands. Others may show as wrong
/// for a change made during the audit: what a second one finds again is not that.)
pub fn audit_outside() -> String {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return "no guest page table".into() };
    let (pools, of) = {
        let l = LEAVES.lock();
        (l.pools.clone(), l.of.clone())
    };
    let mut queued = PENDING.lock().clone();
    let read = |buf: hal::Buffer, at: u64, bytes: u64| -> Result<Vec<u64>, String> {
        let (hb, hm, hp) = hal::host_buffer(bytes, hal::BufUsage::TRANSFER_DST)?;
        let r = super::resident::one_off_now(|cmd| hal::Cmd::raw(cmd).copy_buffer(buf, hb, &[hal::BufferCopy { src_offset: at, dst_offset: 0, size: bytes }]));
        // SAFETY: `bytes` of host-visible memory, whose copy has ended.
        let v = r.map(|_| unsafe { std::slice::from_raw_parts(::platform::guestspace::host(hp as u64) as *const u64, (bytes / 8) as usize).to_vec() });
        // SAFETY: nothing uses the buffer any more.
        unsafe { hal::free_buffer(hb, hm) };
        v.map_err(|e| format!("readback: {e}"))
    };
    let mut got = Vec::new();
    for p in &pools {
        match read(p.0, 0, POOL_LEAVES * LEAF * 8) {
            Ok(v) => got.push(v),
            Err(e) => return e,
        }
    }
    let dir = match read(t.buf, t.at + PT_DIR, (PT_SPACE >> PT_DIR_SHIFT) * 8) {
        Ok(v) => v,
        Err(e) => return e,
    };
    queued.extend(PENDING.lock().iter().copied());
    // (A window's pages: what their borrowed entries say, as last recorded.)
    let mirror = MIRROR_AT.load(Ordering::Relaxed);
    let led = |a: u64| page_of(a).map(|p| outer_entry(ENTRIES.lock().get(p as usize).copied().unwrap_or(0), p, mirror));
    let (mut coming, mut borrowed) = (0u64, 0u64);
    let (mut right, mut windows, mut missing, mut other, mut left, mut lost) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut first: Vec<String> = Vec::new();
    let mut blocks: Vec<(u64, u64)> = of.into_iter().collect();
    blocks.sort_unstable();
    for &(block, leaf) in &blocks {
        let (pool, k) = ((leaf / POOL_LEAVES) as usize, leaf % POOL_LEAVES);
        if dir[block as usize] != pools[pool].1 + k * LEAF * 8 {
            lost += 1;
        }
        let at = block << PT_DIR_SHIFT;
        let want = super::dmempool::entries(at, 1 << PT_DIR_SHIFT);
        for (i, &e) in got[pool][(k * LEAF) as usize..][..LEAF as usize].iter().enumerate() {
            // (What the borrowed entry says goes before what is mapped: a leaf still at guest
            // memory while its page is led into the mirror is wrong.)
            let led = led(at + i as u64 * PAGE);
            let w = wanted(led, want[i]);
            let kind = match (w, e) {
                (0, 0) => continue,
                _ if w == e => {
                    *(if led.is_some() { &mut borrowed } else { &mut right }) += 1;
                    continue;
                }
                // (Through an import window of its own: other memory, or a page reached both ways.)
                (_, 1..) if led.is_none() && super::exec::window_of(at + i as u64 * PAGE).is_some_and(|(a, _, va)| va + (at + i as u64 * PAGE - a) == e) => {
                    windows += 1;
                    continue;
                }
                (_, 0) if is_queued(&queued, pool as u32 + 1, k * LEAF + i as u64) => {
                    coming += 1;
                    continue;
                }
                (_, 0) => {
                    missing += 1;
                    "missing"
                }
                (0, _) => {
                    left += 1;
                    "left over"
                }
                _ => {
                    other += 1;
                    "elsewhere"
                }
            };
            if first.len() < 12 {
                first.push(format!("{:#x} {kind} ({e:#x} for {w:#x})", at + i as u64 * PAGE));
            }
        }
    }
    let none = super::dmempool::outside_blocks().into_iter().filter(|b| blocks.binary_search_by_key(b, |x| x.0).is_err()).count();
    format!("outside the span {} leaves: {right} entries right, {borrowed} as their borrowed entries say, {windows} through an import window, {coming} with their update still queued, {missing} missing, {other} elsewhere, {left} left over; {lost} leaves the directory does not name, {none} blocks with direct memory without a leaf; first: {}", blocks.len(), first.join(", "))
}

/// Status line ("" before the table is made).
pub fn status() -> String {
    if !made() {
        return String::new();
    }
    let (n, last) = misses();
    let paged = PAGED_IN.load(Ordering::Relaxed) >> 20;
    let left = READS_LEFT.load(Ordering::Relaxed);
    let why = if n > 0 {
        let e = written_entry(last).map_or("not kept".to_string(), |v| format!("{v:#x}"));
        let w = super::exec::window_of(last).map_or("none".to_string(), |(a, b, va)| format!("{a:#x}..{b:#x} at {va:#x}"));
        format!(" (its entry as last written {e}, import window {w})")
    } else {
        String::new()
    };
    let stale = match STALE_AT_FREE[3].load(Ordering::Relaxed) {
        0 => String::new(),
        f => format!(
            "; at imports' frees ({f} with any): STILL LEADING INTO THEM {} entries, their update still queued {}, changed by an update not yet run {}",
            STALE_AT_FREE[0].load(Ordering::Relaxed),
            STALE_AT_FREE[1].load(Ordering::Relaxed),
            STALE_AT_FREE[2].load(Ordering::Relaxed)
        ),
    };
    let stale = format!("{stale}; {}", super::exec::leading_at_free_status());
    let [ranges, pages, written, us] = [0, 1, 2, 3].map(|i| super::fe2::WINDOW_CHECKS[i].load(Ordering::Relaxed));
    let stale = match super::borrowed::get() {
        Some(_) => format!("{stale}; of a window's pages checked for CPU writes: {pages} in {ranges} ranges, {written} found written, {} ms", us / 1000),
        None => stale,
    };
    let line = format!(
        "    guest page table: {} pages mapped, {} cleared, {} update submissions ({} KiB; {} staging buffers made), windows imported again right after a drop {} ({} ms), kept in pieces {} ({} MiB kept, {} MiB of changed pages imported again; pieces joined again once settled {}, {} MiB), left to their next use for being cold {}; imports dropped for being cold while the host heap ran short {} ({} MiB, {} passes), for being unused (DS_IMPORT_TRIM) {} ({} MiB, {} passes); shader reads through unmapped pages {n} (last {last:#x}{why}), {paged} MiB imported for them; reads of an entry left alive past their wait {left}; programs read {} regions of 256 KiB; entries into the mirror: {} updates ({} more found nothing changed), {} runs, {} pages, {} ms; checks first: {} takes, {} pages, {} ms (by thread: {}; pages valid {}, placed for GPU writes {}, GPU-written {}, neither {}; found written by the CPU {} in {} takes; left to another thread's check {} pages, all of them in {} calls, {} ms waiting for it)\n",
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed),
        STATS[3].load(Ordering::Relaxed) >> 10,
        STAGING_MADE.load(Ordering::Relaxed),
        super::exec::REIMPORTS.load(Ordering::Relaxed),
        super::exec::REIMPORT_NS.load(Ordering::Relaxed) / 1_000_000,
        super::exec::PIECES[0].load(Ordering::Relaxed),
        super::exec::PIECES[1].load(Ordering::Relaxed) >> 20,
        super::exec::PIECES[2].load(Ordering::Relaxed) >> 20,
        super::exec::PIECES_JOINED[0].load(Ordering::Relaxed),
        super::exec::PIECES_JOINED[1].load(Ordering::Relaxed) >> 20,
        super::exec::REIMPORTS_SKIPPED.load(Ordering::Relaxed),
        super::exec::COLD_EVICTED[0].load(Ordering::Relaxed),
        super::exec::COLD_EVICTED[1].load(Ordering::Relaxed) >> 20,
        super::exec::COLD_EVICTED[2].load(Ordering::Relaxed),
        super::exec::TRIM_EVICTED[0].load(Ordering::Relaxed),
        super::exec::TRIM_EVICTED[1].load(Ordering::Relaxed) >> 20,
        super::exec::TRIM_EVICTED[2].load(Ordering::Relaxed),
        KNOWN.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum::<u32>(),
        MIRROR_STATS[0].load(Ordering::Relaxed),
        MIRROR_STATS[7].load(Ordering::Relaxed),
        MIRROR_STATS[1].load(Ordering::Relaxed),
        MIRROR_STATS[2].load(Ordering::Relaxed),
        MIRROR_STATS[3].load(Ordering::Relaxed) / 1000,
        MIRROR_STATS[4].load(Ordering::Relaxed),
        MIRROR_STATS[5].load(Ordering::Relaxed),
        MIRROR_STATS[6].load(Ordering::Relaxed) / 1000,
        BY_THREAD.lock().iter().map(|(n, (c, us))| format!("{n} {c} {} ms", us / 1000)).collect::<Vec<_>>().join(", "),
        super::fe2::LOOSE[0].load(Ordering::Relaxed),
        super::fe2::LOOSE[1].load(Ordering::Relaxed),
        super::fe2::LOOSE[2].load(Ordering::Relaxed),
        super::fe2::LOOSE[3].load(Ordering::Relaxed),
        super::fe2::LOOSE[4].load(Ordering::Relaxed),
        super::fe2::LOOSE[5].load(Ordering::Relaxed),
        super::fe2::SHARED_CHECKS[0].load(Ordering::Relaxed),
        super::fe2::SHARED_CHECKS[1].load(Ordering::Relaxed),
        super::fe2::SHARED_CHECKS[2].load(Ordering::Relaxed) / 1000
    );
    let again = &super::exec::MAPPED_AGAIN;
    let stale = format!("{stale}; memory programs read mapped again: {} windows imported at once, {} failed", again[0].load(Ordering::Relaxed), again[1].load(Ordering::Relaxed));
    let own = match OWN_STATS[0].load(Ordering::Relaxed) {
        0 => String::new(),
        n => format!(
            "    guest page table: {n} batches read pages they wrote after a CPU write took their mark: {} pages, {} of them led into the mirror for their batch\n",
            OWN_STATS[1].load(Ordering::Relaxed),
            OWN_STATS[2].load(Ordering::Relaxed)
        ),
    };
    line + &stale + &own
}

#[cfg(test)]
#[test]
fn a_look_answers_until_something_changes() {
    let last = looked(0x1_0000_0007, 40);
    assert!(still(last, 0x1_0000_0007, 40) && still(last, 0x1_0000_0007, 12));
    // A view past the one it checked for; a change since; no look yet.
    assert!(!still(last, 0x1_0000_0007, 41));
    assert!(!still(last, 0x1_0000_0008, 12));
    assert!(!still(0, 0, 0));
    // Every thing the look depends on moves the stamp.
    let before = super::fe2::mirror_stamp();
    super::fe2::any_changed();
    assert_ne!(before, super::fe2::mirror_stamp());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest ranges outside the table's span are cut at 2 MiB blocks and at the span; inside it
    /// none is left for the leaves.
    #[test]
    fn blocks_cover_what_the_table_does_not() {
        assert!(blocks(PT_BASE, PT_END - PT_BASE).is_empty());
        let block = 1u64 << PT_DIR_SHIFT;
        let a = PT_END + 5 * block - PAGE;
        assert_eq!(blocks(a, 3 * PAGE), [(a >> PT_DIR_SHIFT, LEAF - 1, 1, a), ((a >> PT_DIR_SHIFT) + 1, 0, 2, a + PAGE)]);
        // Over both ends of the span: only the pages outside it.
        let over = blocks(PT_BASE - PAGE, PT_END - PT_BASE + 2 * PAGE);
        assert_eq!(over.iter().map(|x| (x.2, x.3)).collect::<Vec<_>>(), [(1, PT_BASE - PAGE), (1, PT_END)]);
        // Part of a page is that page; nothing for block 0 or past the directory.
        assert_eq!(blocks(PT_END + 12, 8).iter().map(|x| (x.2, x.3)).collect::<Vec<_>>(), [(1, PT_END)]);
        assert!(blocks(0, block).is_empty() && blocks(PT_SPACE, PAGE).is_empty());
        // (The last page of guest memory, in the Memory Manager's fixed area.)
        assert_eq!(blocks(PT_SPACE - PAGE, 2 * PAGE), vec![((PT_SPACE >> PT_DIR_SHIFT) - 1, LEAF - 1, 1, PT_SPACE - PAGE)]);
        // (Where GTA VI maps its streamed memory.)
        assert_eq!(blocks(0x405_D767_E000, PAGE), vec![(0x405_D767_E000 >> PT_DIR_SHIFT, 0x7E, 1, 0x405_D767_E000)]);
    }
}
