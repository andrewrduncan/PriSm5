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
use rdna::translate::{PT_BASE, PT_DIR, PT_DIR_SHIFT, PT_END, PT_FEEDBACK, PT_FLAGS, PT_IN_MIRROR, PT_IN_SLOT, PT_KNOWN, PT_MIRROR, PT_SLOTS, PT_SLOT_SHIFT, PT_PAGE_SHIFT, PT_MISSES, PT_MISS_FLOOR, PT_MISS_MIX, PT_MISS_SLOTS, PT_REGIONS, PT_REGION_SHIFT, PT_SPACE};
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
    /// Bits set in every entry of a leaf's run (with `dev`): [`PT_IN_SLOT`] and the slot's number.
    or: u64,
}

impl Run {
    fn table(first: u64, n: u64, dev: u64) -> Run {
        Run { buf: 0, first, n, dev, or: 0 }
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
    let mut p = PENDING.lock();
    p.extend(runs);
    // (Entries flagged for a slot there are written over: no longer its.)
    slot_forget(guest, guest.saturating_add(len));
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
                runs.push(Run { buf: pool as u32 + 1, first: k * LEAF, n: LEAF, dev: 0, or: 0 });
                runs.push(Run::table(PT_DIR / 8 + block, 1, l.pools[pool as usize].1 + k * LEAF * 8));
                x
            }
        };
        let d = if dev == 0 { 0 } else { dev.wrapping_add(at.wrapping_sub(guest)) };
        runs.push(Run { buf: (leaf / POOL_LEAVES) as u32 + 1, first: leaf % POOL_LEAVES * LEAF + first, n, dev: d, or: 0 });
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
                let slots = super::resident::slot_area_address();
                SLOTS_AT.store(slots, Ordering::Relaxed);
                hal::Cmd::raw(cmd).update_buffer(buf, at + PT_SLOTS, &slots.to_le_bytes());
                hal::end(cmd).ok();
                if hal::submit(hal::Queue::Main, &[cmd], &[], &[], Some(fence)).is_ok() {
                    hal::wait_fence_done(fence, u64::MAX).ok();
                }
                hal::destroy_fence(fence);
                hal::destroy_cmd_pool(pool);
            }
            // (The device address too: two starts' logs say whether the driver gave the same, issue #7.)
            crate::info!("gpu: guest page table made ({} MiB for {:#x}..{:#x}, {} KiB pages; device address {va:#x})", BYTES >> 20, PT_BASE, PT_END, PAGE >> 10);
            Some(Table { buf, at, va, feedback: fptr as *mut u32 })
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
    // (An entry's low bits are flags and a slot's number, `PT_FLAGS`: a page's address must be whole.)
    if d & (PAGE - 1) != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("page table: guest {guest:#x} mapped at device address {dev:#x}, not on a page: its entries lose the low bits"));
    }
    let mut p = PENDING.lock();
    p.push(Run::table(first, n, d));
    not_mirrored(first, n);
    drop(p);
    STATS[0].fetch_add(n, Ordering::Relaxed);
}

/// Guest [guest, guest+len) is no longer mapped from the next batch on.
pub fn unmap(guest: u64, len: u64) {
    if !made() {
        return;
    }
    STATS[1].fetch_add(push_outside(guest, len, 0), Ordering::Relaxed);
    let Some((first, n, _)) = pages(guest, len) else { return };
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
pub(super) fn repoint(guest: u64, len: u64, maps: &[(u64, u64, u64)]) {
    if !made() {
        return;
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
    slot_forget(guest, guest.saturating_add(len));
    for &(g, n, _) in maps {
        slot_forget(g, g.saturating_add(n));
    }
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

/// The first slot's device address the table holds (`PT_SLOTS`; 0: no slots, nothing is flagged
/// [`PT_IN_SLOT`]).
static SLOTS_AT: AtomicU64 = AtomicU64::new(0);

/// A run of leaf entries flagged [`PT_IN_SLOT`] (chunk table step 3, `tune slot_entries`): its
/// first guest page, pages, the device address it holds for the first (its import window's), the
/// leaf's buffer and first entry. Kept so that turning them back writes what was there.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SlotRun {
    page: u64,
    n: u64,
    dev: u64,
    buf: u32,
    first: u64,
}

/// By guest chunk (its first byte): the slot pointed at, the runs flagged. Locked after `PENDING`
/// (and `LEAVES`, and the window list before them).
static SLOT_ON: Mutex<std::collections::BTreeMap<u64, (u32, Vec<SlotRun>)>> = Mutex::new(std::collections::BTreeMap::new());
/// Whether `SLOT_ON` holds anything (read without its lock).
static SLOT_ON_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Pages flagged, pages turned back, looks dropped for a change meanwhile (status).
static SLOT_PT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The parts of `runs` over guest pages [a, b), taken out of it (runs cut at a and b).
fn take_overlap(runs: &mut Vec<SlotRun>, a: u64, b: u64) -> Vec<SlotRun> {
    let mut out = Vec::new();
    let mut kept = Vec::with_capacity(runs.len());
    for r in runs.drain(..) {
        let (x, y) = (r.page.max(a), (r.page + r.n).min(b));
        if x >= y {
            kept.push(r);
            continue;
        }
        let part = |from: u64, to: u64| SlotRun { page: from, n: to - from, dev: r.dev + (from - r.page) * PAGE, buf: r.buf, first: r.first + (from - r.page) };
        if r.page < x {
            kept.push(part(r.page, x));
        }
        out.push(part(x, y));
        if y < r.page + r.n {
            kept.push(part(y, r.page + r.n));
        }
    }
    *runs = kept;
    out
}

#[cfg(test)]
#[test]
fn a_slot_runs_middle_is_taken_and_its_ends_kept() {
    let r = SlotRun { page: 100, n: 10, dev: 0x10_0000, buf: 2, first: 500 };
    let mut v = vec![r];
    let t = take_overlap(&mut v, 103, 105);
    assert_eq!(t, vec![SlotRun { page: 103, n: 2, dev: 0x10_3000, buf: 2, first: 503 }]);
    assert_eq!(v, vec![SlotRun { n: 3, ..r }, SlotRun { page: 105, n: 5, dev: 0x10_5000, buf: 2, first: 505 }]);
    assert!(take_overlap(&mut v, 0, 100).is_empty() && v.len() == 2);
}

/// Guest [lo, hi)'s entries flagged for a slot are written over by an update queued now (the
/// caller holds `PENDING`): forgotten, and their chunks looked at again.
fn slot_forget(lo: u64, hi: u64) {
    if SLOT_ON_ANY.load(Ordering::Acquire) {
        let mut s = SLOT_ON.lock();
        slot_take(&mut s, lo, hi);
    }
}

/// `slot_forget`'s part: the runs over guest [lo, hi) taken out (their chunks looked at again).
fn slot_take(s: &mut std::collections::BTreeMap<u64, (u32, Vec<SlotRun>)>, lo: u64, hi: u64) -> Vec<SlotRun> {
    let chunk = 1u64 << rdna::translate::PT_SLOT_CHUNK_SHIFT;
    let (a, b) = (lo >> PT_PAGE_SHIFT, hi.next_multiple_of(PAGE) >> PT_PAGE_SHIFT);
    let mut out = Vec::new();
    for (&base, (_, runs)) in s.range_mut(lo & !(chunk - 1)..hi) {
        let t = take_overlap(runs, a, b);
        if !t.is_empty() {
            SEEN[super::fe2::chunk_no(base)].store(0, Ordering::Release);
            out.extend(t);
        }
    }
    s.retain(|_, (_, r)| !r.is_empty());
    SLOT_ON_ANY.store(!s.is_empty(), Ordering::Release);
    out
}

/// Guest [lo, hi) is written (a MiB marked, a slot thrown out: `resident::slots_written`): entries
/// pointing at a slot there point at guest memory again, queued now, before the writer's batch is
/// submitted (which takes `PENDING` then: never a later one).
pub fn slot_entries_off(lo: u64, hi: u64) {
    if !SLOT_ON_ANY.load(Ordering::Acquire) {
        return;
    }
    let mut p = PENDING.lock();
    let mut s = SLOT_ON.lock();
    slot_off(&mut p, &mut s, lo, hi);
}

fn slot_off(p: &mut Vec<Run>, s: &mut std::collections::BTreeMap<u64, (u32, Vec<SlotRun>)>, lo: u64, hi: u64) {
    for r in slot_take(s, lo, hi) {
        p.push(Run { buf: r.buf, first: r.first, n: r.n, dev: r.dev, or: 0 });
        SLOT_PT[1].fetch_add(r.n, Ordering::Relaxed);
    }
}

/// Whether pages may be flagged for slots now: asked for (`tune slot_entries`), the table told
/// where the slots are, programs translated for it, and no compute queue (whose batches are not
/// ordered after the main queue's updates: not in v1).
fn slot_entries_allowed() -> bool {
    super::tune::slot_entries() && rdna::translate::slot_entries() && hal::timelines().compute.is_none() && SLOTS_AT.load(Ordering::Relaxed) != 0 && SLOTS_AT.load(Ordering::Relaxed) == super::resident::slot_area_address()
}

/// Before a look (`point_at_mirror`): when slots were thrown out or switched since, chunks whose
/// slot may no longer be read through the table point at guest memory again; a change makes the
/// next look look at every chunk.
fn slot_sweep(allowed: bool) {
    static GEN: AtomicU64 = AtomicU64::new(u64::MAX);
    let g = super::resident::slots_out() ^ (allowed as u64) << 63 ^ (super::tune::slots_read() as u64) << 62;
    if GEN.swap(g, Ordering::AcqRel) == g {
        return;
    }
    LOOKED.store(0, Ordering::Release);
    if !SLOT_ON_ANY.load(Ordering::Acquire) {
        return;
    }
    let mut p = PENDING.lock();
    let mut s = SLOT_ON.lock();
    let gone: Vec<u64> = s.iter().filter(|(base, (k, _))| !allowed || super::resident::slot_entry_slot(**base) != Some(*k)).map(|(&b, _)| b).collect();
    let chunk = 1u64 << rdna::translate::PT_SLOT_CHUNK_SHIFT;
    for base in gone {
        slot_off(&mut p, &mut s, base, base + chunk);
    }
}

/// Flags the pages of slot chunks a look found current in their slot (`point_at_mirror`), and
/// turns back those no longer: per chunk its first byte, what its bits reflect, the bits. With
/// the window list read-locked: a window dropped meanwhile is dropped before or after all of it.
/// A chunk changed since the look (a write's mark, a repaging) is left to the next.
fn flag_slot_pages(news: &[(u64, super::fe2::MirrorSeen, [u64; super::fe2::WORDS])]) {
    super::exec::with_windows(|find| {
        let l = LEAVES.lock();
        let mut p = PENDING.lock();
        let mut s = SLOT_ON.lock();
        for (base, seen, bits) in news {
            let Some(k) = super::resident::slot_entry_slot(*base) else { continue };
            if super::fe2::chunk_changes(*base) != Some(seen.changes()) {
                SEEN[super::fe2::chunk_no(*base)].store(0, Ordering::Release);
                SLOT_PT[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let page0 = base >> PT_PAGE_SHIFT;
            let pages = 64 * super::fe2::WORDS as u64;
            // (No page of a MiB marked out: read under the queue's lock, so a mark after it queues
            // its turning back behind what this queues.)
            let bits = &unmarked(bits, super::resident::out_mib(*base));
            // (Another slot's runs left: all turned back first.)
            if s.get(base).is_some_and(|e| e.0 != k) {
                slot_off(&mut p, &mut s, *base, base + pages * PAGE);
            }
            let mut on = [0u64; super::fe2::WORDS];
            for r in s.get(base).map(|e| e.1.as_slice()).unwrap_or(&[]) {
                for q in r.page - page0..r.page - page0 + r.n {
                    on[q as usize / 64] |= 1 << (q % 64);
                }
            }
            let runs_of = |m: &dyn Fn(usize) -> u64| {
                let mut v: Vec<(u64, u64)> = Vec::new();
                for w in 0..super::fe2::WORDS {
                    let mut x = m(w);
                    while x != 0 {
                        let b = x.trailing_zeros() as u64;
                        let n = (!(x >> b)).trailing_zeros().min(64 - b as u32) as u64;
                        x &= !((u64::MAX >> (64 - n)) << b);
                        let a = page0 + 64 * w as u64 + b;
                        match v.last_mut() {
                            Some(r) if r.1 == a => r.1 += n,
                            _ => v.push((a, a + n)),
                        }
                    }
                }
                v
            };
            for (a, b) in runs_of(&|w| on[w] & !bits[w]) {
                slot_off(&mut p, &mut s, a << PT_PAGE_SHIFT, b << PT_PAGE_SHIFT);
            }
            let or = PT_IN_SLOT | (k as u64) << PT_SLOT_SHIFT;
            let mut made = Vec::new();
            for (a, b) in runs_of(&|w| bits[w] & !on[w]) {
                let mut x = a;
                while x < b {
                    let Some((st, en, dev)) = find(x << PT_PAGE_SHIFT) else {
                        x += 1;
                        continue;
                    };
                    let y = b.min(en >> PT_PAGE_SHIFT);
                    for (block, first, n, at) in blocks(x << PT_PAGE_SHIFT, (y - x) << PT_PAGE_SHIFT) {
                        // (Pages without a leaf have no entry to flag.)
                        let Some(&leaf) = l.of.get(&block) else { continue };
                        let r = SlotRun { page: at >> PT_PAGE_SHIFT, n, dev: dev + (at - st), buf: (leaf / POOL_LEAVES) as u32 + 1, first: leaf % POOL_LEAVES * LEAF + first };
                        p.push(Run { buf: r.buf, first: r.first, n, dev: r.dev, or });
                        SLOT_PT[0].fetch_add(n, Ordering::Relaxed);
                        made.push(r);
                    }
                    x = y.max(x + 1);
                }
            }
            if !made.is_empty() {
                // (DS_SLOT_CHECK=1: pages flagged are compared with guest memory too.)
                if super::resident::slot_check_on() {
                    for r in &made {
                        super::resident::slot_check_note(r.page << PT_PAGE_SHIFT, (r.page + r.n) << PT_PAGE_SHIFT);
                    }
                }
                s.entry(*base).or_insert((k, Vec::new())).1.extend(made);
            }
            SEEN[super::fe2::chunk_no(*base)].store(seen.word(), Ordering::Release);
        }
        SLOT_ON_ANY.store(!s.is_empty(), Ordering::Release);
    })
}

/// A slot chunk's page bits without the pages of MiB marked out (`out`, a bit per MiB of 256 pages).
fn unmarked(bits: &[u64; super::fe2::WORDS], out: u64) -> [u64; super::fe2::WORDS] {
    let per = super::fe2::WORDS / 64;
    std::array::from_fn(|w| if out >> (w / per) & 1 != 0 { 0 } else { bits[w] })
}

#[cfg(test)]
#[test]
fn no_page_of_a_mib_out_is_flagged() {
    const { assert!(super::fe2::WORDS == 256) };
    let all = [u64::MAX; super::fe2::WORDS];
    let u = unmarked(&all, 1 << 2 | 1 << 63);
    // (MiB 2: words 8..12; MiB 63: the last four.)
    assert!(u[..8].iter().all(|&w| w == u64::MAX) && u[8..12].iter().all(|&w| w == 0) && u[12..252].iter().all(|&w| w == u64::MAX) && u[252..].iter().all(|&w| w == 0));
}

/// Tests that use `SLOT_ON` and `PENDING` (they run apart).
#[cfg(test)]
pub(super) static SLOT_TESTS: Mutex<()> = Mutex::new(());

/// Test: pages [page, page+n) of guest chunk `base` flagged for slot `k` (as a look leaves them).
#[cfg(test)]
pub(super) fn test_flag(base: u64, k: u32, page: u64, n: u64) {
    let _p = PENDING.lock();
    SLOT_ON.lock().entry(base).or_insert((k, Vec::new())).1.push(SlotRun { page, n, dev: 0x66_0000_0000, buf: 1, first: page % LEAF });
    SLOT_ON_ANY.store(true, Ordering::Release);
}

/// Test: the queued updates taken, as (first entry, entries, the bits set in them).
#[cfg(test)]
pub(super) fn test_take_pending() -> Vec<(u64, u64, u64)> {
    std::mem::take(&mut *PENDING.lock()).into_iter().map(|r| (r.first, r.n, r.or)).collect()
}

#[cfg(test)]
#[test]
fn a_written_slot_range_is_turned_back_at_once() {
    let _serial = SLOT_TESTS.lock();
    // A look flagged pages 0x8_0040_0000.. of a chunk; a write's mark during a later chunk's
    // recording queues their entries back to guest memory at once (the writer's batch, submitted
    // after it, takes them then), and only the written part's.
    let base = 0x87f_c000_0000u64;
    let r = SlotRun { page: base >> PT_PAGE_SHIFT, n: 64, dev: 0x55_0000_0000, buf: 3, first: 7 };
    {
        let _p = PENDING.lock();
        SLOT_ON.lock().insert(base, (9, vec![r]));
        SLOT_ON_ANY.store(true, Ordering::Release);
    }
    slot_entries_off(base + 0x4000, base + 0x6000);
    let p = std::mem::take(&mut *PENDING.lock());
    assert_eq!(p.len(), 1);
    assert_eq!((p[0].buf, p[0].first, p[0].n, p[0].dev, p[0].or), (3, 11, 2, 0x55_0000_4000, 0));
    // The rest stays flagged; an update of the window over it (a remap) forgets it, queuing nothing.
    assert_eq!(SLOT_ON.lock()[&base].1.iter().map(|r| r.n).sum::<u64>(), 62);
    slot_forget(base, base + 0x40000);
    assert!(SLOT_ON.lock().is_empty() && !SLOT_ON_ANY.load(Ordering::Acquire) && PENDING.lock().is_empty());
}

/// In place of a device address in `PENDING`: the pages' entries gain or lose [`PT_IN_MIRROR`].
const FLAG_ON: u64 = 1;
const FLAG_OFF: u64 = 2;
/// The same for [`PT_KNOWN`], which entries only gain.
const KNOWN_ON: u64 = 3;

/// The entries as of the last update submitted, for the flags' updates (its lock held by the
/// submitter alone; address space for the whole table, memory for the pages mapped).
static ENTRIES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The entry of page `k` of a run at device address `dev`, with flags `or`: the address whole, any
/// bit of it (a device's addresses may use all 64), the flags in its low bits.
#[inline]
fn entry_word(dev: u64, k: u64, or: u64) -> u64 {
    (dev + k * PAGE) & !PT_FLAGS | or
}

#[cfg(test)]
#[test]
fn an_entry_keeps_a_high_device_address_whole() {
    // (RADV's addresses on the evo; the translator's side: rdna's a_slot_entry_keeps_its_address_and_number_apart.)
    let dev = 0xffff_c001_0020_0000u64;
    let or = PT_IN_SLOT | 511 << rdna::translate::PT_SLOT_SHIFT;
    assert_eq!(entry_word(dev, 3, or) & !PT_FLAGS, dev + 3 * PAGE);
    assert_eq!(entry_word(dev, 3, or) & PT_FLAGS, or);
    let mut e = [0u64; 2];
    apply(&mut e, 0, dev);
    assert_eq!(e.map(|x| x & !PT_FLAGS), [dev, dev + PAGE]);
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
            _ => entry_word(dev, k as u64, if known(first + k as u64) { PT_KNOWN } else { 0 }),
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
    // (Slots' entries: allowed now, and those of slots thrown out or switched off turned back.)
    let slots = slot_entries_allowed();
    slot_sweep(slots);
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
    let mut slot_news = Vec::new();
    let span = PT_BASE..PT_END;
    // (A slot's pages: regions read are known in the span alone; its pages are flagged where armed.)
    let (takes, pages, holds) = super::fe2::mirror_pages(
        want,
        ep,
        slots,
        |a| span.contains(&a) && known((a - PT_BASE) >> PT_PAGE_SHIFT),
        |at, changes, host| super::fe2::seen_view(SEEN[super::fe2::chunk_no(at)].load(Ordering::Acquire), changes, host),
        |at, seen, bits| if span.contains(&at) { news.push((first_of(at), seen, *bits)) } else { slot_news.push((at, seen, *bits)) },
    );
    let checked = t0.elapsed();
    if !news.is_empty() {
        flag_pages(&news);
    }
    if !slot_news.is_empty() {
        flag_slot_pages(&slot_news);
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
            whole.push(hal::BufferCopy { src_offset: at * 8, dst_offset: t.at + a * 8, size: (b - a) * 8 });
            at += b - a;
        }
        for &Run { buf, first, n, dev, or } in &others {
            // (The directory, or a leaf: no flags but a slot's (`flag_slot_pages`), whose runs it
            // keeps itself.)
            for k in 0..n {
                words.add((at + k) as usize).write(if dev == 0 { 0 } else { entry_word(dev, k, or) });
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
        static LOGGED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
        if LOGGED[what as usize].fetch_add(1, Ordering::Relaxed) < 16 {
            let entry = if what == super::exec::Missed::Window { written_entry(at) } else { None };
            crate::info!("gpu: guest page table: {at:#x} read unmapped by a shader ({} such reads so far): {what:?}{}; {}{}; batch {} completed", misses().0, entry.map_or(String::new(), |e| format!(", its entry {e:#x}")), crate::hle::libs::ampr::history::of(at), lost_tree_line(at), super::exec::completed_seq());
        }
    }
}

/// Bytes imported for reads that missed (status).
static PAGED_IN: AtomicU64 = AtomicU64::new(0);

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
        let v = std::ptr::read_volatile(hp as *const u64);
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
    let runs = [Run { buf: 1, first: 10, n: 4, dev: 0, or: 0 }, Run { buf: 2, first: 10, n: 4, dev: 0x1_0000, or: 0 }];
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
    let dir = match read(t.buf, t.at + PT_DIR, (PT_SPACE >> PT_DIR_SHIFT) * 8) {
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
        if dir[block as usize] != pools[pool].1 + k * LEAF * 8 {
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
    let paged = PAGED_IN.load(Ordering::Relaxed) >> 20;
    let left = READS_LEFT.load(Ordering::Relaxed);
    let why = if n > 0 {
        let e = written_entry(last).map_or("not kept".to_string(), |v| format!("{v:#x}"));
        let w = super::exec::window_of(last).map_or("none".to_string(), |(a, b, va)| format!("{a:#x}..{b:#x} at {va:#x}"));
        format!(" (its entry as last written {e}, import window {w})")
    } else {
        String::new()
    };
    format!(
        "    guest page table: {} pages mapped, {} cleared, {} update submissions ({} KiB; {} staging buffers made), windows imported again right after a drop {} ({} ms), kept in pieces {} ({} MiB kept, {} MiB of changed pages imported again; pieces joined again once settled {}, {} MiB), left to their next use for being cold {}; imports dropped for being cold while the host heap ran short {} ({} MiB, {} passes), for being unused (DS_IMPORT_TRIM) {} ({} MiB, {} passes); shader reads through unmapped pages {n} (last {last:#x}{why}), {paged} MiB imported for them; reads of an entry left alive past their wait {left}; programs read {} regions of 256 KiB; entries into the mirror: {} updates ({} more found nothing changed), {} runs, {} pages, {} ms; checks first: {} takes, {} pages, {} ms (by thread: {}; pages valid {}, placed for GPU writes {}, GPU-written {}, neither {}; found written by the CPU {} in {} takes; left to another thread's check {} pages, all of them in {} calls, {} ms waiting for it); entries into slots (tune slot_entries {}): {} pages flagged, {} turned back, {} looks dropped for a change meanwhile, {} chunks flagged now\n",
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
        super::fe2::SHARED_CHECKS[2].load(Ordering::Relaxed) / 1000,
        if slot_entries_allowed() { "on" } else { "off" },
        SLOT_PT[0].load(Ordering::Relaxed),
        SLOT_PT[1].load(Ordering::Relaxed),
        SLOT_PT[2].load(Ordering::Relaxed),
        SLOT_ON.lock().len()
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
