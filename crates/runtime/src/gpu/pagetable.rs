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
use rdna::translate::{PT_BASE, PT_DIR, PT_DIR_SHIFT, PT_END, PT_FEEDBACK, PT_NULL_READ, PT_FLAGS, PT_IN_MIRROR, PT_KNOWN, PT_MIRROR, PT_PAGE_SHIFT, PT_BLOCK_READ, PT_BLOCK_READS, PT_BLOCK_SLOTS, PT_MISSES, PT_MISS_REGIONS, PT_MISS_SLOTS, PT_REGIONS, PT_REGION_SHIFT, PT_SPACE};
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
const PAST: u64 = 8;

/// The regions programs report reading (`PT_REGION_SHIFT`), and the feedback words with theirs.
const REGIONS: usize = ((PT_END - PT_BASE) >> PT_REGION_SHIFT) as usize;
const FEEDBACK_BYTES: u64 = PT_BLOCK_READS + 4 * PT_BLOCK_SLOTS;
const _: () = assert!(PT_MISS_REGIONS == PT_REGIONS + 4 * REGIONS as u64 && PT_BLOCK_READS == PT_MISS_REGIONS + 4 * REGIONS as u64);
const REGION_PAGES: u64 = 1 << (PT_REGION_SHIFT - PT_PAGE_SHIFT);

/// The regions programs were found to read, 64 a word (`note_regions`).
static KNOWN: [AtomicU64; REGIONS.div_ceil(64)] = [const { AtomicU64::new(0) }; REGIONS.div_ceil(64)];

/// Whether programs read the region of the table's page `page`.
fn known(page: u64) -> bool {
    let r = (page / REGION_PAGES) as usize;
    KNOWN[r / 64].load(Ordering::Relaxed) >> (r % 64) & 1 != 0
}

/// The flip programs were last found to read each region at (0: never): reported (`note_regions`) or
/// missed (`page_in_regions`).
static READ_AT: [std::sync::atomic::AtomicU32; REGIONS] = [const { std::sync::atomic::AtomicU32::new(0) }; REGIONS];

/// The known regions whose entries do not say so for now ([`KNOWN_OFF`]): the next read reports again.
static ASKED: [AtomicU64; REGIONS.div_ceil(64)] = [const { AtomicU64::new(0) }; REGIONS.div_ceil(64)];

/// A known region is asked for again once in this many flips (each at its own flip of them, so that
/// a level's regions are not all asked for at once).
const ASK_FLIPS: u32 = 240;

fn asked(r: usize) -> bool {
    ASKED[r / 64].load(Ordering::Relaxed) >> (r % 64) & 1 != 0
}

fn flip_now() -> u32 {
    super::FRAMES.load(Ordering::Relaxed) as u32
}

fn note_read(r: usize, now: u32) {
    READ_AT[r].store(now.max(1), Ordering::Relaxed);
}

/// Whether a region read last at flip `at` counts as read in the last `flips` flips (at least the
/// two rounds of asking a region read all the time can go without a report).
fn read_lately(at: u32, now: u32, flips: u32) -> bool {
    at != 0 && (now.wrapping_sub(at) as i32) < flips.max(2 * ASK_FLIPS) as i32
}

/// The table's regions guest [start, end) touches (clipped to its span).
fn regions_of(start: u64, end: u64) -> std::ops::Range<usize> {
    let (a, b) = (start.max(PT_BASE), end.min(PT_END));
    if a >= b {
        return 0..0;
    }
    ((a - PT_BASE) >> PT_REGION_SHIFT) as usize..((b - PT_BASE).div_ceil(1 << PT_REGION_SHIFT)) as usize
}

/// Whether programs read guest [start, end) through the table in the last `flips` flips. No binding
/// names such memory, so nothing stamps its import window as used: `exec::window_cold` asks here.
pub(super) fn programs_read(start: u64, end: u64, flips: u32) -> bool {
    let now = flip_now();
    regions_of(start, end).any(|r| read_lately(READ_AT[r].load(Ordering::Relaxed), now, flips)) || blocks_read(start, end, now, flips)
}

/// Tests: the region of guest `a` was read at flip `at` (0: never).
#[cfg(test)]
pub(super) fn set_read_at(a: u64, at: u32) {
    for r in regions_of(a, a + 1) {
        READ_AT[r].store(at, Ordering::Relaxed);
    }
}

fn reads_line() -> String {
    let now = flip_now();
    let (mut ever, mut lately) = (0, 0);
    for a in READ_AT.iter().map(|a| a.load(Ordering::Relaxed)).filter(|&a| a != 0) {
        ever += 1;
        lately += read_lately(a, now, 0) as u32;
    }
    let (bever, blately) = {
        let m = BLOCKS_READ.lock();
        (m.len(), m.values().filter(|&&(at, _)| read_lately(at, now, 0)).count())
    };
    format!("    regions read through the table: {ever} ever, {lately} in the last {} flips; blocks of 2 MiB outside its span: {bever} ever, {blately} lately\n", 2 * ASK_FLIPS)
}

#[cfg(test)]
#[test]
fn memory_programs_read_is_found_by_its_regions() {
    // (Two regions near the span's end, which no other test uses.)
    let a = PT_END - (4 << PT_REGION_SHIFT);
    let size = 1u64 << PT_REGION_SHIFT;
    assert_eq!((regions_of(a, a + 1).len(), regions_of(a, a + size + 1).len()), (1, 2));
    assert!(regions_of(PT_END, PT_END + size).is_empty() && regions_of(PT_BASE - size, PT_BASE).is_empty());
    assert!(!programs_read(a, a + size, 600));
    note_read(regions_of(a, a + 1).start, flip_now());
    assert!(programs_read(a, a + size, 600) && programs_read(a - size, a + 1, 600) && !programs_read(a + size, a + 2 * size, 600));
    set_read_at(a, 0);
}

#[cfg(test)]
#[test]
fn a_region_read_ages_and_a_flip_count_that_wraps_does_not_matter() {
    assert!(!read_lately(0, 5, 600));
    assert!(read_lately(1000, 1599, 600) && !read_lately(1000, 1600, 600));
    // (Never less than two rounds of asking: a region read at every flip is reported once a round.)
    assert!(read_lately(1000, 1000 + 2 * ASK_FLIPS - 1, 120) && !read_lately(1000, 1000 + 2 * ASK_FLIPS, 120));
    assert!(read_lately(u32::MAX - 5, 10, 600));
}

#[cfg(test)]
#[test]
fn an_asked_regions_entries_lose_only_the_known_bit() {
    let mut e = [0x1000 | PT_KNOWN | PT_IN_MIRROR, 0, 0x3000 | PT_KNOWN];
    apply(&mut e, 0, KNOWN_OFF);
    assert_eq!(e, [0x1000 | PT_IN_MIRROR, 0, 0x3000]);
    apply(&mut e, 0, KNOWN_ON);
    assert_eq!(e, [0x1000 | PT_KNOWN | PT_IN_MIRROR, 0, 0x3000 | PT_KNOWN]);
}

/// Blocks outside the table's span (2 MiB, `PT_DIR_SHIFT`) programs reported reading: the flip of
/// the last report, and whether their directory entry says so now (`PT_BLOCK_READ`). Outside the
/// span no region is known, so without these a heap read only through the table was dropped at
/// every trim age, read as zeros and imported again on the misses (R3's F1, NBA 2K27's heaps at
/// 8 TiB, 2026-12-23).
static BLOCKS_READ: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, (u32, bool)>>> = std::sync::LazyLock::new(Default::default);

/// Whether programs reported reading a block of guest [start, end) outside the span in the last
/// `flips` flips (as of flip `now`).
fn blocks_read(start: u64, end: u64, now: u32, flips: u32) -> bool {
    let parts = blocks(start, end.saturating_sub(start));
    if parts.is_empty() {
        return false;
    }
    let m = BLOCKS_READ.lock();
    !m.is_empty() && parts.iter().any(|p| m.get(&p.0).is_some_and(|&(at, _)| read_lately(at, now, flips)))
}

/// The directory entry updates for `reports` (blocks read, from `PT_BLOCK_READS`) and for the
/// blocks whose turn it is to be asked again at flip `now`: stamps them in `read`, and gives each
/// changed block's entry, `leaf_at` naming its leaf's address (blocks without one are left).
fn block_updates(read: &mut std::collections::HashMap<u64, (u32, bool)>, reports: &[u64], now: u32, leaf_at: impl Fn(u64) -> Option<u64>) -> Vec<Run> {
    let mut runs = Vec::new();
    for &b in reports {
        let Some(leaf) = leaf_at(b) else { continue };
        let e = read.entry(b).or_insert((0, false));
        e.0 = now.max(1);
        if !e.1 {
            e.1 = true;
            runs.push(Run::table(PT_DIR / 8 + b, 1, leaf | PT_BLOCK_READ));
        }
    }
    // (Each at its own flip of `ASK_FLIPS`, so that a level's blocks are not all asked at once. A
    // block whose leaf went is forgotten: nothing reads it through the table now.)
    read.retain(|&b, e| {
        let Some(leaf) = leaf_at(b) else { return false };
        if e.1 && now.wrapping_add(b as u32) % ASK_FLIPS == 0 && !reports.contains(&b) {
            e.1 = false;
            runs.push(Run::table(PT_DIR / 8 + b, 1, leaf));
        }
        true
    });
    runs
}

/// Entry `k` of a run into the directory or a leaf (`Run`): a page's device address without
/// flags, or 0; a directory entry is a leaf's address with its own flag, `PT_BLOCK_READ`, as given.
fn other_word(buf: u32, first: u64, k: u64, dev: u64) -> u64 {
    if dev == 0 {
        0
    } else if buf == 0 && first >= PT_DIR / 8 {
        dev
    } else {
        (dev + k * PAGE) & !PT_FLAGS
    }
}

#[cfg(test)]
#[test]
fn a_blocks_directory_entry_says_it_is_read_until_its_turn_to_be_asked_again() {
    let mut read = std::collections::HashMap::new();
    let leaf = |b: u64| (b != 7).then_some(0xffff_8000_0000_0000 + b * 4096);
    let (b, now) = (0x4000u64, 1000u32);
    let runs = block_updates(&mut read, &[b, 7], now, leaf);
    assert_eq!(runs.len(), 1, "no leaf: nothing to say it in");
    assert_eq!((runs[0].first, runs[0].dev), (PT_DIR / 8 + b, leaf(b).unwrap() | PT_BLOCK_READ));
    assert_eq!(other_word(runs[0].buf, runs[0].first, 0, runs[0].dev), leaf(b).unwrap() | PT_BLOCK_READ, "the flag reaches the table");
    assert_eq!(other_word(1, 5, 2, 0x1000_0003), 0x1000_2000, "a leaf's entries carry no flags");
    assert!(block_updates(&mut read, &[b], now + 1, leaf).is_empty(), "reported again before the entry changed: a stamp only");
    assert_eq!(read[&b].0, now + 1);
    let turn = (0..ASK_FLIPS).map(|f| now + 2 + f).find(|&f| f.wrapping_add(b as u32) % ASK_FLIPS == 0).unwrap();
    assert!(block_updates(&mut read, &[], turn - 1, leaf).is_empty());
    let asked = block_updates(&mut read, &[], turn, leaf);
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].dev, leaf(b).unwrap(), "asked again: the flag goes");
    assert!(!read[&b].1 && read[&b].0 == now + 1, "the stamp stays until a read reports");
    assert_eq!(block_updates(&mut read, &[b], turn + 3, leaf)[0].dev, leaf(b).unwrap() | PT_BLOCK_READ);
    assert!(block_updates(&mut read, &[], turn + 4, |_| None).is_empty() && read.is_empty(), "its leaf gone: forgotten");
}

#[cfg(test)]
#[test]
fn memory_outside_the_span_programs_read_is_read_until_they_stop() {
    let a = 0x800_0000_0000u64 + (3 << PT_DIR_SHIFT);
    let w = 64u64 << 20;
    let b = (a + w / 2) >> PT_DIR_SHIFT;
    assert!(!blocks_read(a, a + w, 5000, 600));
    BLOCKS_READ.lock().insert(b, (4500, true));
    assert!(blocks_read(a, a + w, 5000, 600) && !blocks_read(a + w, a + 2 * w, 5000, 600));
    assert!(blocks_read(a, a + w, 4500 + 599, 600) && !blocks_read(a, a + w, 4500 + 600, 600), "until no read was seen for the age");
    assert!(!blocks_read(PT_BASE, PT_BASE + w, 5000, 600), "inside the span: the regions' business");
    BLOCKS_READ.lock().remove(&b);
}

/// Once a flip: the blocks outside the span programs reported reading (`PT_BLOCK_READS`), taken.
fn note_blocks(t: &Table, now: u32) {
    let mut reports = Vec::new();
    for k in 0..PT_BLOCK_SLOTS as usize {
        // SAFETY: host-visible words the shaders store block numbers into.
        let w = unsafe { std::sync::atomic::AtomicU32::from_ptr(t.feedback.add(PT_BLOCK_READS as usize / 4 + k)) };
        let b = w.load(Ordering::Relaxed);
        if b != 0 {
            w.store(0, Ordering::Relaxed);
            reports.push(b as u64);
        }
    }
    let mut read = BLOCKS_READ.lock();
    if reports.is_empty() && read.is_empty() {
        return;
    }
    // (Lock order: the leaves, then the queue.)
    let l = LEAVES.lock();
    let runs = block_updates(&mut read, &reports, now, |b| l.of.get(&b).map(|&x| l.pools[(x / POOL_LEAVES) as usize].1 + x % POOL_LEAVES * LEAF * 8));
    if !runs.is_empty() {
        PENDING.lock().extend(runs);
    }
}

/// Once a flip: the regions programs reported since, known from now on: their entries say so, and
/// their pages are checked and read in the mirror (`point_at_mirror`). A known region's entries stop
/// saying so once in `ASK_FLIPS` flips, until a read reports it again: when it was last read
/// (`programs_read`).
pub fn note_regions() {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return };
    let now = flip_now();
    note_blocks(t, now);
    for (k, w) in KNOWN.iter().enumerate() {
        for b in 0..64.min(REGIONS - k * 64) {
            let r = k * 64 + b;
            if w.load(Ordering::Relaxed) >> b & 1 != 0 {
                let word = PT_REGIONS as usize / 4 + r;
                let first = r as u64 * REGION_PAGES;
                if !asked(r) {
                    // (Its turn: the word first, so that a report after the entries change stays.)
                    if (now.wrapping_add(r as u32)) % ASK_FLIPS == 0 {
                        // SAFETY: as below.
                        unsafe { std::ptr::write_volatile(t.feedback.add(word), 0) };
                        ASKED[k].fetch_or(1 << b, Ordering::Relaxed);
                        PENDING.lock().push(Run::table(first, REGION_PAGES, KNOWN_OFF));
                    }
                // SAFETY: as below.
                } else if unsafe { std::ptr::read_volatile(t.feedback.add(word)) } != 0 {
                    note_read(r, now);
                    ASKED[k].fetch_and(!(1 << b), Ordering::Relaxed);
                    PENDING.lock().push(Run::table(first, REGION_PAGES, KNOWN_ON));
                }
                continue;
            }
            // SAFETY: host-visible words the shaders store 1 into.
            if unsafe { std::ptr::read_volatile(t.feedback.add(PT_REGIONS as usize / 4 + r)) } == 0 {
                continue;
            }
            let first = r as u64 * REGION_PAGES;
            let mut p = PENDING.lock();
            w.fetch_or(1 << b, Ordering::Relaxed);
            note_read(r, now);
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
        let made = self.grow(std::time::Instant::now(), |host| {
            if host {
                hal::host_buffer(size, usage).map(|(b, _mem, _)| (b, hal::buffer_address(b)))
            } else {
                hal::device_buffer_addressed(size, usage).map(|(b, _mem, va)| (b, va))
            }
        });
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
    PENDING.lock().extend(runs);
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
            let usage = hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST;
            let (buf, _mem, va) = match hal::device_buffer_fixed(super::fixedva::Slot::Table, BYTES + PAST, usage) {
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
            let fva = hal::buffer_address(_fbuf);
            // Cleared once (no page mapped).
            {
                let pool = hal::create_cmd_pool(hal::Queue::Main, false).ok()?;
                let cmd = hal::allocate_cmds(pool, 1).ok()?[0];
                let fence = hal::create_fence(false).ok()?;
                hal::begin(cmd, true).ok();
                hal::Cmd::raw(cmd).fill_buffer(buf, 0, hal::WHOLE_SIZE, 0);
                let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_WRITE);
                hal::Cmd::raw(cmd).barrier(hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[mb], &[]);
                hal::Cmd::raw(cmd).update_buffer(buf, PT_FEEDBACK, &fva.to_le_bytes());
                let mirror = super::resident::mirror_address();
                MIRROR_AT.store(mirror, Ordering::Relaxed);
                hal::Cmd::raw(cmd).update_buffer(buf, PT_MIRROR, &mirror.to_le_bytes());
                hal::end(cmd).ok();
                if hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).is_ok() {
                    hal::wait_fence_done(fence, u64::MAX).ok();
                }
                hal::destroy_fence(fence);
                hal::destroy_cmd_pool(pool);
            }
            crate::info!("gpu: guest page table made ({} MiB for {:#x}..{:#x}, {} KiB pages)", BYTES >> 20, PT_BASE, PT_END, PAGE >> 10);
            Some(Table { buf, va, feedback: fptr as *mut u32 })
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

/// The table's buffer, made on first use (front end 2's self-test writes an
/// entry of its own and clears it again).
pub(super) fn buffer() -> Option<hal::Buffer> {
    table().map(|t| t.buf)
}

/// The pages of guest [guest, guest+len) clipped to the table: (first page,
/// pages, the clipped range's start).
fn pages(guest: u64, len: u64) -> Option<(u64, u64, u64)> {
    let lo = guest.max(PT_BASE) & !(PAGE - 1);
    let hi = guest.saturating_add(len).min(PT_END).next_multiple_of(PAGE);
    (hi > lo).then(|| ((lo - PT_BASE) >> PT_PAGE_SHIFT, (hi - lo) >> PT_PAGE_SHIFT, lo))
}

/// Guest [guest, guest+len) is at device address `dev` (its first byte)
/// from the next batch on; the range's pages are whole pages of it.
pub fn map(guest: u64, len: u64, dev: u64) {
    if !made() || dev == 0 {
        return;
    }
    STATS[0].fetch_add(push_outside(guest, len, dev), Ordering::Relaxed);
    let Some((first, n, lo)) = pages(guest, len) else { return };
    // The device address of page `lo` (import windows start on a page).
    let d = dev.wrapping_add(lo.wrapping_sub(guest));
    let mut p = PENDING.lock();
    p.push(Run::table(first, n, d));
    not_mirrored(first, n);
    drop(p);
    STATS[0].fetch_add(n, Ordering::Relaxed);
}

/// Guest [guest, guest+len) is no longer mapped from the next batch on.
#[track_caller]
pub fn unmap(guest: u64, len: u64) {
    if !made() {
        return;
    }
    STATS[1].fetch_add(push_outside(guest, len, 0), Ordering::Relaxed);
    let Some((first, n, _)) = pages(guest, len) else { return };
    note_clear(first, n);
    let mut p = PENDING.lock();
    p.push(Run::table(first, n, 0));
    not_mirrored(first, n);
    super::dmempool::note(first, n, false);
    drop(p);
    STATS[1].fetch_add(n, Ordering::Relaxed);
}

/// Clears guest [guest, guest+len) and maps `maps` (guest, bytes, device
/// address) over it as one update: a batch submitted between a clear and
/// its maps would read nothing there. (`dmempool::repoint`.)
#[track_caller]
pub(super) fn repoint(guest: u64, len: u64, maps: &[(u64, u64, u64)]) {
    if !made() {
        return;
    }
    if len > 0 {
        if let Some((first, n, _)) = pages(guest, len) {
            note_clear(first, n);
        }
    }
    // (The parts outside the table's span in the same update. Lock order: the leaves, then the queue.)
    let mut l = LEAVES.lock();
    let mut runs = Vec::new();
    STATS[1].fetch_add(outside_runs(&mut l, &mut runs, guest, len, 0), Ordering::Relaxed);
    for &(g, n, dev) in maps {
        STATS[0].fetch_add(outside_runs(&mut l, &mut runs, g, n, dev), Ordering::Relaxed);
    }
    let mut p = PENDING.lock();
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
            p.push(Run::table(first, n, dev.wrapping_add(lo.wrapping_sub(g))));
            not_mirrored(first, n);
            super::dmempool::note(first, n, true);
            STATS[0].fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// The mirror's address the table holds (`PT_MIRROR`; 0: there was no mirror, nothing is flagged).
static MIRROR_AT: AtomicU64 = AtomicU64::new(0);

/// In place of a device address in `PENDING`: the pages' entries gain or lose [`PT_IN_MIRROR`].
const FLAG_ON: u64 = 1;
const FLAG_OFF: u64 = 2;
/// The same for [`PT_KNOWN`].
const KNOWN_ON: u64 = 3;
const KNOWN_OFF: u64 = 4;

/// The entries as of the last update submitted, for the flags' updates (its lock held by the
/// submitter alone; address space for the whole table, memory for the pages mapped).
static ENTRIES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Applies one queued update to `entries`, those of the pages from `first` on.
fn apply(entries: &mut [u64], first: u64, dev: u64) {
    for (k, x) in entries.iter_mut().enumerate() {
        *x = match dev {
            0 => 0,
            FLAG_ON | KNOWN_ON if *x == 0 => 0,
            FLAG_ON => *x | PT_IN_MIRROR,
            FLAG_OFF => *x & !PT_IN_MIRROR,
            KNOWN_ON => *x | PT_KNOWN,
            KNOWN_OFF => *x & !PT_KNOWN,
            _ => (dev + k as u64 * PAGE) & !PT_FLAGS | if known(first + k as u64) && !asked(((first + k as u64) / REGION_PAGES) as usize) { PT_KNOWN } else { 0 },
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
    &SEEN[super::fe2::chunk_no(PT_BASE + (first << PT_PAGE_SHIFT))]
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
    let first_of = |at: u64| (at - PT_BASE) >> PT_PAGE_SHIFT;
    // (Chunks whose pages changed, with their bits: looked up without the locks, which the takes
    // would hold for long.)
    let mut news = Vec::new();
    let (takes, pages, holds) = super::fe2::mirror_pages(want, ep, |a| known((a - PT_BASE) >> PT_PAGE_SHIFT), |at, changes, host| super::fe2::seen_view(SEEN[super::fe2::chunk_no(at)].load(Ordering::Acquire), changes, host), |at, seen, bits| news.push((first_of(at), seen, *bits)));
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
        return submit_pending(cwait).map(|_| None);
    }
    let _trace = super::timeline::section("record pagetable");
    let mut u = UPDATER.lock();
    let Some((cmd, staging)) = record_pending(&mut u)? else { return Ok(None) };
    u.as_mut().ok_or("no page table updater")?.flights.push(Flight { cmd, landed: Landed::Batch(seq), staging });
    Ok(Some(cmd))
}

/// Copies the queued updates into the table on the main queue, before the
/// batch about to be submitted (called in sequence order, `submit_batch`),
/// after batch `cwait` of the compute family's queue (ordered async
/// compute: its shaders read the old entries; 0: none).
pub(super) fn submit_pending(cwait: u64) -> Result<(), String> {
    let _trace = super::timeline::section("submit pagetable");
    let mut u = UPDATER.lock();
    let Some((cmd, staging)) = record_pending(&mut u)? else { return Ok(()) };
    let fence = hal::create_fence(false).map_err(|e| format!("page table fence: {e}"))?;
    super::exec::sent_unstamped();
    match hal::timelines().compute {
        Some(t) if cwait > hal::timeline_value(t) => hal::submit(hal::Queue::Main, &[cmd], &[(t, cwait, hal::Wait::All)], &[], Some(fence))?,
        _ => hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence))?,
    }
    u.as_mut().ok_or("no page table updater")?.flights.push(Flight { cmd, landed: Landed::Fence(fence), staging });
    Ok(())
}

/// The queued updates recorded: the command buffer and the buffer it copies from (None: none
/// queued). Frees the earlier ones that have run, their buffers kept for the next.
fn record_pending(u: &mut Option<Updater>) -> Result<Option<(hal::CmdBuffer, Staging)>, String> {
    if !made() {
        return Ok(None);
    }
    let runs = std::mem::take(&mut *PENDING.lock());
    if runs.is_empty() {
        return Ok(None);
    }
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
    for r in &runs {
        if r.buf == 0 && r.first < PAGES {
            apply(&mut entries[r.first as usize..(r.first + r.n) as usize], r.first, r.dev);
            spans.push((r.first, r.first + r.n));
        } else {
            others.push(*r);
        }
    }
    spans.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let total: u64 = merged.iter().map(|&(a, b)| b - a).sum::<u64>() + others.iter().map(|r| r.n).sum::<u64>();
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
        let words = from.ptr as *mut u64;
        for &(a, b) in &merged {
            std::ptr::copy_nonoverlapping(entries[a as usize..b as usize].as_ptr(), words.add(at as usize), (b - a) as usize);
            whole.push(hal::BufferCopy { src_offset: at * 8, dst_offset: a * 8, size: (b - a) * 8 });
            at += b - a;
        }
        for &Run { buf, first, n, dev } in &others {
            // (The directory, or a leaf: no copy of them is kept.)
            for k in 0..n {
                words.add((at + k) as usize).write(other_word(buf, first, k, dev));
            }
            regions.push((buf, hal::BufferCopy { src_offset: at * 8, dst_offset: first * 8, size: n * 8 }));
            at += n;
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
        hal::checkpoint(cmd, hal::mark::OWN, hal::mark::OWN_PAGE_TABLE);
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
            let to = if *buf == 0 { t.buf } else { pools[*buf as usize - 1] };
            hal::Cmd::raw(cmd).copy_buffer(staging, to, std::slice::from_ref(r));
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

/// What happened to the memory of `lost_tree`, and what is there now.
fn lost_tree_line(last: u64) -> String {
    let Some(t) = lost_tree(last) else { return String::new() };
    let now = crate::mem::vma_label(t).map_or("nothing mapped".into(), |(a, b, l)| format!("{a:#x}+{b:#x} {l}"));
    // (Its first words tell a tree from memory the title gave something else; its entry, whether
    // the GPU reads that same memory, with `DS_TRACE_PT`: `entries_aside`.)
    let words = peek_words(t).map_or("not readable".into(), |w| w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(" "));
    format!("; a tree may have begun at {t:#x} (now {now}, its words {words}): {}", crate::hle::libs::ampr::history::of(t))
}

/// The 16 dwords at `a`, None where it cannot be read (no fault: the title may unmap it now).
fn peek_words(a: u64) -> Option<[u32; 16]> {
    use crate::platform::os::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let (mut w, mut n) = ([0u32; 16], 0usize);
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), a as *const core::ffi::c_void, w.as_mut_ptr() as *mut core::ffi::c_void, 64, &mut n) } != 0;
    (ok && n == 64).then_some(w)
}

#[cfg(test)]
#[test]
fn words_are_peeked_without_a_fault() {
    let here: [u32; 16] = core::array::from_fn(|i| i as u32 + 7);
    assert_eq!(peek_words(here.as_ptr() as u64), Some(here));
    assert_eq!(peek_words(0x10), None);
}

/// The guest addresses read unmapped since the last call, at most one a slot (`PT_MISSES`).
fn take_misses() -> Vec<u64> {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return Vec::new() };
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
/// again (NBA 2K27 loading a match, 2026-12-23). While one pass runs the slots stay as they are for a
/// later flip.
pub fn page_in_misses() {
    note_null_read();
    static LAST_N: AtomicU64 = AtomicU64::new(0);
    let (n, last) = misses();
    if n as u64 != LAST_N.swap(n as u64, Ordering::Relaxed) || PAGE_IN_LEFT.load(Ordering::Relaxed) {
        page_in_regions();
    }
    if n == 0 {
        return;
    }
    static ONE: Alone = Alone::new();
    let Some(pass) = ONE.enter() else { return };
    // (Inside the table's span the regions' own thread imports them; only what became of the last
    // one is looked at here.)
    let mut addresses = take_misses();
    addresses.retain(|at| *at == last || !(PT_BASE..PT_END).contains(at));
    if addresses.is_empty() {
        return;
    }
    let run = move || {
        let _pass = pass;
        page_in(addresses, n);
    };
    if let Err(e) = std::thread::Builder::new().name("gpu-page-in".into()).spawn(run) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("gpu: guest page table: no thread to import missed pages on: {e}"));
    }
}

/// Reads through a zero pointer recorded so far (`PT_NULL_READ`), and lines written for them.
static NULL_READS: AtomicU64 = AtomicU64::new(0);

/// Once a flip (`DS_TRACE_PT_NULL=1`): the record of the first read below `PT_NULL_BELOW` since the last look (a load
/// through a pointer that read 0), logged with the program its tag names (`exec::tagged_program`)
/// and freed for the next. The first 64 a run.
fn note_null_read() {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return };
    let w = PT_NULL_READ as usize / 4;
    // SAFETY: host-visible, aligned words the shaders write the record into.
    let claimed = unsafe { std::sync::atomic::AtomicU32::from_ptr(t.feedback.add(w)) };
    // (Claimed but not ready: the wave that claimed it is still writing; looked at next flip.)
    // SAFETY: as `claimed`.
    let ready = unsafe { std::sync::atomic::AtomicU32::from_ptr(t.feedback.add(w + 3)) };
    if claimed.load(Ordering::Acquire) == 0 || ready.load(Ordering::Acquire) == 0 {
        return;
    }
    let (tag, pc, lo, hi) = unsafe { (std::ptr::read_volatile(t.feedback.add(w + 1)), std::ptr::read_volatile(t.feedback.add(w + 2)), std::ptr::read_volatile(t.feedback.add(w + 4)), std::ptr::read_volatile(t.feedback.add(w + 5))) };
    ready.store(0, Ordering::Release);
    claimed.store(0, Ordering::Release);
    if NULL_READS.fetch_add(1, Ordering::Relaxed) < 64 {
        let at = (hi as u64) << 32 | lo as u64;
        let program = super::exec::tagged_program(tag).map_or_else(|| "a program not named yet".to_string(), |a| format!("program {a:#x}"));
        crate::info!("gpu: guest page table: {at:#x} read through a zero pointer by {program} (tag {tag:#010x}) at pc {pc:#x}; batch {} completed", super::exec::completed_seq());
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

/// Imports what lies at the guest addresses shaders missed (`n` such reads so far).
fn page_in(addresses: Vec<u64>, n: u32) {
    let mut room = PAGE_IN_MAX;
    for at in addresses {
        // (What is left is read again, and reported again.)
        if room == 0 {
            break;
        }
        let (what, bytes) = super::exec::import_missed(at);
        room = room.saturating_sub(bytes);
        MISSED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if MISSED[what as usize].fetch_add(1, Ordering::Relaxed) < 16 {
            crate::info!("gpu: guest page table: {at:#x} read unmapped by a shader ({n} such reads so far): {what:?}; {}{}; batch {} completed", crate::hle::libs::ampr::history::of(at), lost_tree_line(at), super::exec::completed_seq());
            if tracing() {
                entries_aside([at].into_iter().chain(lost_tree(at)).collect(), |line| crate::info!("gpu: guest page table: {line}"));
            }
        }
    }
}

/// The addresses looked at for reads that missed, by what came of each (`exec::Missed`).
static MISSED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Bytes imported for them (status).
static MISSED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes of missed regions paged in a flip at most (`page_in_regions`); the rest waits for the next.
const PAGE_IN_BUDGET: u64 = 64 << 20;
/// Regions were left for the next flip.
static PAGE_IN_LEFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Paged in so far: [regions, bytes imported, windows mapped again, regions with nothing to import].
static PAGED_IN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Every region shaders reported reading through an unmapped page (`PT_MISS_REGIONS`), in runs of
/// adjacent regions, paged in (`exec::page_in_range`) up to `PAGE_IN_BUDGET` bytes a flip. One
/// address a flip (`page_in_misses`'s last) left a ray tree's pages unread for minutes: its leaf
/// lists read as zeros and their walks never ended (Ratchet & Clank, 1M such reads, 2026-12-22).
fn page_in_regions() {
    let Some(t) = TABLE.get().and_then(|t| t.as_ref()) else { return };
    // (The imports, ~2.6 ms per 32 MiB, run on a thread of their own, not on the flip's (vblank);
    // while one batch runs the regions stay flagged for a later flip.)
    if PAGING_IN.swap(true, Ordering::AcqRel) {
        PAGE_IN_LEFT.store(true, Ordering::Relaxed);
        return;
    }
    let words = PT_MISS_REGIONS as usize / 4;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for r in 0..REGIONS {
        // SAFETY: host-visible words the shaders store 1 into.
        if unsafe { std::ptr::read_volatile(t.feedback.add(words + r)) } == 0 {
            continue;
        }
        match runs.last_mut() {
            Some(l) if l.1 == r => l.1 = r + 1,
            _ => runs.push((r, r + 1)),
        }
    }
    let mut left = false;
    let take = regions_within(&runs, PAGE_IN_BUDGET >> PT_REGION_SHIFT, &mut left);
    PAGE_IN_LEFT.store(left, Ordering::Relaxed);
    if take.is_empty() {
        PAGING_IN.store(false, Ordering::Release);
        return;
    }
    for &(a, b) in &take {
        for r in a..b {
            // SAFETY: as above; cleared before the import, so a read meanwhile flags it again.
            unsafe { std::ptr::write_volatile(t.feedback.add(words + r), 0) };
            note_read(r, flip_now());
        }
    }
    let spawned = std::thread::Builder::new().name("gpu-page-in".into()).spawn(move || {
        for (a, b) in take {
            let start = PT_BASE + ((a as u64) << PT_REGION_SHIFT);
            let end = PT_BASE + ((b as u64) << PT_REGION_SHIFT);
            let (bytes, remapped, none) = super::exec::page_in_range(start, end);
            PAGED_IN[0].fetch_add((b - a) as u64, Ordering::Relaxed);
            PAGED_IN[1].fetch_add(bytes, Ordering::Relaxed);
            PAGED_IN[2].fetch_add(remapped, Ordering::Relaxed);
            PAGED_IN[3].fetch_add(none as u64, Ordering::Relaxed);
        }
        PAGING_IN.store(false, Ordering::Release);
    });
    if spawned.is_err() {
        PAGING_IN.store(false, Ordering::Release);
    }
}

/// A batch of `page_in_regions` is being imported.
static PAGING_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The first of `runs` (region ranges) that together hold at most `budget` regions; a run longer
/// than the budget is cut. `left`: some were not taken.
fn regions_within(runs: &[(usize, usize)], budget: u64, left: &mut bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut n = 0u64;
    for &(a, b) in runs {
        if n >= budget {
            *left = true;
            break;
        }
        let take = ((b - a) as u64).min(budget - n) as usize;
        out.push((a, a + take));
        n += take as u64;
        if take < b - a {
            *left = true;
            break;
        }
    }
    out
}

#[cfg(test)]
#[test]
fn missed_regions_are_paged_in_within_a_budget() {
    let mut left = false;
    assert_eq!(regions_within(&[(0, 2), (5, 6)], 8, &mut left), vec![(0, 2), (5, 6)]);
    assert!(!left);
    assert_eq!(regions_within(&[(0, 2), (5, 9)], 4, &mut left), vec![(0, 2), (5, 7)]);
    assert!(left);
    left = false;
    assert_eq!(regions_within(&[(0, 4), (5, 9)], 4, &mut left), vec![(0, 4)]);
    assert!(left);
}

/// Status line: what `page_in_regions` did.
pub fn page_in_line() -> String {
    let v: Vec<u64> = PAGED_IN.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let (n, last) = misses();
    let causes = reads_line();
    format!("    guest page table misses: {n} reads (last {last:#x}); missed regions paged in: {} (256 KiB each), {} MiB imported, {} windows mapped again, {} regions with nothing to import (unmapped, reserved or no access)\n", v[0], v[1] >> 20, v[2], v[3]) + &causes
}

/// The last clears of entries (`unmap`, `repoint`): [first page, end page) and the flip, with the
/// source line that asked (`#[track_caller]`), the newest last; for `cleared_by`.
static CLEARS: Mutex<std::collections::VecDeque<(u64, u64, u64, &'static std::panic::Location<'static>)>> = Mutex::new(std::collections::VecDeque::new());
const CLEARS_KEPT: usize = 16384;

/// Clears by source line: [calls, pages].
static CLEAR_SITES: Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> = Mutex::new(Vec::new());

/// `DS_PT_CLEARS=1` (a diagnosis): clears are kept with who asked for them, two locks a clear.
fn clears_noted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PT_CLEARS").is_ok_and(|v| v == "1"))
}

#[track_caller]
fn note_clear(first: u64, n: u64) {
    if !clears_noted() {
        return;
    }
    let at = std::panic::Location::caller();
    let flip = super::FRAMES.load(Ordering::Relaxed);
    {
        let mut c = CLEARS.lock();
        if c.len() >= CLEARS_KEPT {
            c.pop_front();
        }
        c.push_back((first, first + n, flip, at));
    }
    let mut s = CLEAR_SITES.lock();
    match s.iter_mut().find(|x| std::ptr::eq(x.0, at)) {
        Some(x) => {
            x.1 += 1;
            x.2 += n;
        }
        None => s.push((at, 1, n)),
    }
}

/// Valid windows page-in met over missed pages (`note_window_met`): their entry there present
/// (the miss read by a batch from before a map, or no miss), absent with the last clear by source
/// line, or absent with no clear kept over it (never mapped into the table, or cleared long ago).
static MET: Mutex<(u64, Vec<(String, u64)>, u64, u64)> = Mutex::new((0, Vec::new(), 0, 0));

/// Page-in met a listed, valid window over missed guest page `guest`.
pub(super) fn note_window_met(guest: u64) {
    if !clears_noted() {
        return;
    }
    if !(PT_BASE..PT_END).contains(&guest) {
        return;
    }
    let page = (guest - PT_BASE) >> PT_PAGE_SHIFT;
    let entry = ENTRIES.try_lock().and_then(|e| e.get(page as usize).copied());
    let mut m = MET.lock();
    match entry {
        None => {
            m.3 += 1;
            return;
        }
        Some(e) if e != 0 => {
            m.0 += 1;
            return;
        }
        _ => {}
    }
    let by = CLEARS.lock().iter().rev().find(|c| c.0 <= page && page < c.1).map(|c| (c.3, c.2));
    match by {
        Some((at, flip)) => {
            let key = format!("{}:{}", at.file().rsplit('/').next().unwrap_or(""), at.line());
            let ago = super::FRAMES.load(Ordering::Relaxed).saturating_sub(flip);
            if m.1.iter().map(|x| x.1).sum::<u64>() < 16 {
                crate::info!("gpu: guest page table: page-in met a valid window without its entry at {guest:#x}; last cleared by {key}, {ago} flips ago");
            }
            match m.1.iter_mut().find(|x| x.0 == key) {
                Some(x) => x.1 += 1,
                None => m.1.push((key, 1)),
            }
        }
        None => m.2 += 1,
    }
}

/// The status line's clear causes (`note_clear`, `note_window_met`).
pub fn clears_line() -> String {
    if !clears_noted() {
        return String::new();
    }
    let sites: Vec<String> = CLEAR_SITES.lock().iter().map(|(at, calls, pages)| format!("{}:{} {calls}x/{pages}p", at.file().rsplit('/').next().unwrap_or(""), at.line())).collect();
    let m = MET.lock();
    let by: Vec<String> = m.1.iter().map(|(k, n)| format!("{k} {n}")).collect();
    format!("    guest page table clears by caller: {}; valid windows page-in met: entry there {}, absent and last cleared by [{}], absent with no clear kept {}, not looked at (entries busy) {}\n", sites.join(", "), m.0, by.join(", "), m.2, m.3)
}

/// `DS_TRACE_PT=1` (diagnosis): the table's entries for the pages of `page_in_misses`, as the GPU
/// has them, a line each.
fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TRACE_PT").is_ok_and(|v| v == "1"))
}

/// Diagnosis: `say` gets the entries for the guest pages `at`, read on a thread of their own. The
/// read waits for all the work queued on the GPU: a thread that work waits for (the releases, the
/// flips) must not wait for it.
pub fn entries_aside(at: Vec<u64>, say: impl FnOnce(String) + Send + 'static) {
    let read = move || say(entries_line(&at, read_entry));
    if let Err(e) = crate::thread::spawn_host("pt-read", 1 << 20, Box::new(read)) {
        crate::warn!("gpu: guest page table: no thread to read entries: {e}");
    }
}

/// `at` with what `read` finds: a read that failed is "not read", never 0 or "none".
fn entries_line(at: &[u64], read: impl Fn(u64) -> Option<u64>) -> String {
    let one = |&a: &u64| read(a).map_or(format!("the entry for {a:#x} was not read"), |e| format!("the entry for {a:#x} is {e:#x}"));
    at.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// Diagnosis: the table's entry for guest page `guest` as the GPU sees it (a synchronous copy into
/// host memory, after all the GPU has queued: `entries_aside` where others wait for this thread).
/// None: not read in time.
pub fn read_entry(guest: u64) -> Option<u64> {
    let t = TABLE.get()?.as_ref()?;
    let (buf, page) = if (PT_BASE..PT_END).contains(&guest) {
        (t.buf, (guest - PT_BASE) >> PT_PAGE_SHIFT)
    } else {
        let l = LEAVES.lock();
        let Some(&leaf) = l.of.get(&(guest >> PT_DIR_SHIFT)) else { return (guest < PT_SPACE).then_some(0) };
        (l.pools[(leaf / POOL_LEAVES) as usize].0, leaf % POOL_LEAVES * LEAF + (guest >> PT_PAGE_SHIFT) % LEAF)
    };
    read_back(buf, page * 8, 2_000_000_000)
}

/// A `read_back` the GPU had not finished in time: what its submission still uses.
struct Unfinished {
    fence: hal::Fence,
    pool: hal::CmdPool,
    buf: hal::Buffer,
    mem: hal::Memory,
}

impl Unfinished {
    fn free(self) {
        hal::destroy_fence(self.fence);
        hal::destroy_cmd_pool(self.pool);
        hal::free_buffer(self.buf, self.mem);
    }
}

/// The reads given up on, until their fences signal. They were freed at once until 2026-12-22,
/// with the submission still in the driver's queue: Ratchet's launch ended in the driver 9 ms
/// after two such reads.
static UNFINISHED: Mutex<Vec<Unfinished>> = Mutex::new(Vec::new());
/// With this many given up on, no more are tried.
const UNFINISHED_MOST: usize = 16;

/// The 8 bytes at `at` of `buf` as the GPU has them; None when it did not get to them within
/// `limit_ns` (they are not known then, which is not 0).
fn read_back(buf: hal::Buffer, at: u64, limit_ns: u64) -> Option<u64> {
    {
        let mut u = UNFINISHED.lock();
        let (done, left): (Vec<_>, Vec<_>) = u.drain(..).partition(|x| hal::fence_status(x.fence).unwrap_or(false));
        *u = left;
        let full = u.len() >= UNFINISHED_MOST;
        drop(u);
        done.into_iter().for_each(Unfinished::free);
        if full {
            return None;
        }
    }
    let (hb, mem, hp) = hal::host_buffer(8, hal::BufUsage::TRANSFER_DST).ok()?;
    let pool = hal::create_cmd_pool(hal::Queue::Main, false).ok()?;
    let cmd = hal::allocate_cmds(pool, 1).ok()?[0];
    let fence = hal::create_fence(false).ok()?;
    let read = Unfinished { fence, pool, buf: hb, mem };
    hal::begin(cmd, true).ok();
    let mb = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_READ);
    hal::Cmd::raw(cmd).barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
    hal::Cmd::raw(cmd).copy_buffer(buf, hb, &[hal::BufferCopy { src_offset: at, dst_offset: 0, size: 8 }]);
    hal::end(cmd).ok();
    if hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).is_err() {
        read.free();
        return None;
    }
    if hal::wait_fence_done(fence, limit_ns).is_err() {
        UNFINISHED.lock().push(read);
        return None;
    }
    let v = unsafe { std::ptr::read_volatile(hp as *const u64) };
    read.free();
    Some(v)
}

/// Whether one of `runs` gives entry `at` of buffer `buf` (`Run::buf`) an address.
fn is_queued(runs: &[Run], buf: u32, at: u64) -> bool {
    runs.iter().any(|r| r.buf == buf && r.dev > KNOWN_OFF && (r.first..r.first + r.n).contains(&at))
}

#[cfg(test)]
#[test]
fn a_queued_update_is_found() {
    let runs = [Run { buf: 1, first: 10, n: 4, dev: 0 }, Run { buf: 2, first: 10, n: 4, dev: 0x1_0000 }];
    assert!(is_queued(&runs, 2, 10) && is_queued(&runs, 2, 13));
    assert!(!is_queued(&runs, 2, 14) && !is_queued(&runs, 1, 10), "past its end; a clear");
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
        let v = r.map(|_| unsafe { std::slice::from_raw_parts(hp as *const u64, (bytes / 8) as usize).to_vec() });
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
    let dir = match read(t.buf, PT_DIR, (PT_SPACE >> PT_DIR_SHIFT) * 8) {
        Ok(v) => v,
        Err(e) => return e,
    };
    queued.extend(PENDING.lock().iter().copied());
    let mut coming = 0u64;
    let (mut right, mut windows, mut missing, mut other, mut left, mut lost) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut first: Vec<String> = Vec::new();
    let mut blocks: Vec<(u64, u64)> = of.into_iter().collect();
    blocks.sort_unstable();
    for &(block, leaf) in &blocks {
        let (pool, k) = ((leaf / POOL_LEAVES) as usize, leaf % POOL_LEAVES);
        // (Its own flag aside, `PT_BLOCK_READ`.)
        if dir[block as usize] & !PT_BLOCK_READ != pools[pool].1 + k * LEAF * 8 {
            lost += 1;
        }
        let at = block << PT_DIR_SHIFT;
        let want = super::dmempool::entries(at, 1 << PT_DIR_SHIFT);
        for (i, &e) in got[pool][(k * LEAF) as usize..][..LEAF as usize].iter().enumerate() {
            let w = want[i];
            let kind = match (w, e) {
                (0, 0) => continue,
                _ if w == e => {
                    right += 1;
                    continue;
                }
                // (Through an import window of its own: other memory, or a page reached both ways.)
                (_, 1..) if super::exec::window_of(at + i as u64 * PAGE).is_some_and(|(a, _, va)| va + (at + i as u64 * PAGE - a) == e) => {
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
    format!("outside the span {} leaves: {right} entries right, {windows} through an import window, {coming} with their update still queued, {missing} missing, {other} elsewhere, {left} left over; {lost} leaves the directory does not name, {none} blocks with direct memory without a leaf; first: {}", blocks.len(), first.join(", "))
}

/// Status line ("" before the table is made).
pub fn status() -> String {
    if !made() {
        return String::new();
    }
    let (n, last) = misses();
    let paged = MISSED_BYTES.load(Ordering::Relaxed) >> 20;
    let missed: [u64; 6] = std::array::from_fn(|k| MISSED[k].load(Ordering::Relaxed));
    let why = if n > 0 {
        let w = super::exec::window_of(last).map_or("none".to_string(), |(a, b, va)| format!("{a:#x}..{b:#x} at {va:#x}"));
        format!(" (import window {w})")
    } else {
        String::new()
    };
    format!(
        "    guest page table: {} pages mapped, {} cleared, {} update submissions ({} KiB; {} staging buffers made), windows imported again right after a drop {} ({} ms), left to their next use for being cold {}; imports dropped for being cold while the host heap ran short {} ({} MiB, {} passes), for being unused (DS_IMPORT_TRIM) {} ({} MiB, {} passes), as old but kept for shaders' reads through this table {} ({} MiB); shader reads through unmapped pages {n} (last {last:#x}{why}), {paged} MiB imported for them (addresses looked at, by what came of it: imported, in a window already, unmapped, reserved, no access, failed {missed:?}); programs read {} regions of 256 KiB; entries into the mirror: {} updates ({} more found nothing changed), {} runs, {} pages, {} ms; checks first: {} takes, {} pages, {} ms (by thread: {}; pages valid {}, placed for GPU writes {}, GPU-written {}, neither {}; found written by the CPU {} in {} takes; left to another thread's check {} pages, all of them in {} calls, {} ms waiting for it)\n",
        STATS[0].load(Ordering::Relaxed),
        STATS[1].load(Ordering::Relaxed),
        STATS[2].load(Ordering::Relaxed),
        STATS[3].load(Ordering::Relaxed) >> 10,
        STAGING_MADE.load(Ordering::Relaxed),
        super::exec::REIMPORTS.load(Ordering::Relaxed),
        super::exec::REIMPORT_NS.load(Ordering::Relaxed) / 1_000_000,
        super::exec::REIMPORTS_SKIPPED.load(Ordering::Relaxed),
        super::exec::COLD_EVICTED[0].load(Ordering::Relaxed),
        super::exec::COLD_EVICTED[1].load(Ordering::Relaxed) >> 20,
        super::exec::COLD_EVICTED[2].load(Ordering::Relaxed),
        super::exec::TRIM_EVICTED[0].load(Ordering::Relaxed),
        super::exec::TRIM_EVICTED[1].load(Ordering::Relaxed) >> 20,
        super::exec::TRIM_EVICTED[2].load(Ordering::Relaxed),
        super::exec::KEPT_READ[0].load(Ordering::Relaxed),
        super::exec::KEPT_READ[1].load(Ordering::Relaxed) >> 20,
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
    )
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

    #[test]
    fn an_entry_not_read_is_not_an_empty_one() {
        let line = entries_line(&[0x1000, 0x2000, 0x3000], |a| [Some(0), None, Some(0xabc1)][(a >> 12) as usize - 1]);
        assert_eq!(line, "the entry for 0x1000 is 0x0, the entry for 0x2000 was not read, the entry for 0x3000 is 0xabc1");
    }

    /// A read the GPU does not get to in time keeps what its submission uses until it is done.
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a Vulkan GPU; run under the GPU lock"]
    fn a_read_given_up_on_is_freed_only_once_the_gpu_is_done() {
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let usage = hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST;
        let (src, src_mem, p) = hal::host_buffer(16, usage).unwrap();
        unsafe { std::ptr::write_volatile((p as *mut u64).add(1), 0x1234_5678_9abc) };
        assert_eq!(read_back(src, 8, 2_000_000_000), Some(0x1234_5678_9abc));
        assert!(UNFINISHED.lock().is_empty());
        // The queue held up: a submission waits for a value not signalled yet.
        let gate = hal::create_timeline(0).unwrap();
        let pool = hal::create_cmd_pool(hal::Queue::Main, false).unwrap();
        let cmd = hal::allocate_cmds(pool, 1).unwrap()[0];
        let fence = hal::create_fence(false).unwrap();
        hal::begin(cmd, true).unwrap();
        hal::end(cmd).unwrap();
        hal::submit(hal::Queue::Main, &[cmd], &[(gate, 1, hal::Wait::All)], &[], Some(fence)).unwrap();
        for n in 1..=2 {
            assert_eq!(read_back(src, 8, 20_000_000), None, "not read, and not 0");
            assert_eq!(UNFINISHED.lock().len(), n, "kept while the submission is queued");
        }
        hal::signal_timeline(gate, 1).unwrap();
        hal::wait_fence_done(fence, 2_000_000_000).unwrap();
        for u in UNFINISHED.lock().iter() {
            hal::wait_fence_done(u.fence, 2_000_000_000).unwrap();
        }
        assert_eq!(read_back(src, 8, 2_000_000_000), Some(0x1234_5678_9abc));
        assert!(UNFINISHED.lock().is_empty(), "freed once done");
        hal::destroy_fence(fence);
        hal::destroy_cmd_pool(pool);
        hal::destroy_timeline(gate);
        hal::free_buffer(src, src_mem);
    }

    /// The driver takes a program that reads through the table, with the report of blocks read
    /// outside its span (`rdna`'s `report_block`; spirv-val is not on every machine).
    #[cfg(gpu_vulkan)]
    #[test]
    #[ignore = "requires a Vulkan GPU; run under the GPU lock"]
    fn a_program_reporting_blocks_outside_the_span_compiles() {
        super::super::vk::init().unwrap();
        use rdna::translate::{ResSpec, Spec};
        // buffer_load_dword v1, v0, s[0:3] idxen; buffer_store_dword v1, v0, s[4:7] idxen.
        let insts = rdna::decode_program(&[0xE030_2000, 0x8000_0100, 0xE070_2000, 0x8001_0100, 0xbf81_0000]).unwrap();
        let plan = rdna::analysis::analyze(&insts, 8, 0);
        let mut spec = Spec { user_sgprs: 8, addresses: true, ..Spec::compute([64, 1, 1]) };
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.gpu_res = 1 << plan.resources.iter().position(|r| r.read && !r.written).expect("the loaded buffer");
        let out = rdna::translate::translate(&insts, &plan, &spec).expect("translates");
        let t = super::super::shaders::translated_for_test(&insts, out, plan, spec);
        super::super::exec::store_compute_pipeline(&t).expect("compiles");
    }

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
