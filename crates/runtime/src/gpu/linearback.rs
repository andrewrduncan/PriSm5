//! Linear images written back for the program that stores for the CPU (`tune linear_kin`), merged
//! with what the CPU writes meanwhile.
//!
//! The card's own copy into guest memory (`Exec::linear_write_back`) puts a whole level there,
//! whatever the program stored: a page the CPU writes between the copy's recording and its
//! execution is lost. Where the CPU was seen preparing the image's memory it waits for the store,
//! so that is the title's own order. Where only the program is known (`CpuSide::stored`) it is not:
//! there the card copies into memory of ours, and once the batch is done the CPU carries the texels
//! over, leaving out the pages the title wrote since and every word that changed under way. The
//! stores go through the section's alias, which no write watch covers: they are never taken for the
//! title's. Nothing waits for them; the card's later readers have the mirror's copy.
use super::track;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};

const PAGE: u64 = 4096;
/// The staging memory made at most, kept for reuse.
const STAGES_MAX: u64 = 128 << 20;

/// Levels carried over, bytes; pages left out as the CPU's; levels left out: written by later GPU
/// work, remapped or without an alias, locks held, no staging.
pub static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

struct Stage {
    buf: super::hal::Buffer,
    _mem: super::hal::Memory,
    ptr: *mut u8,
    size: u64,
}
// SAFETY: the mapping is persistent, and a stage has one owner at a time.
unsafe impl Send for Stage {}

static POOL: Mutex<Vec<Stage>> = Mutex::new(Vec::new());
static MADE: AtomicU64 = AtomicU64::new(0);

fn stage(bytes: u64) -> Option<Stage> {
    let size = bytes.next_power_of_two().max(64 << 10);
    {
        let mut g = POOL.lock();
        if let Some(i) = g.iter().position(|s| s.size == size) {
            return Some(g.swap_remove(i));
        }
    }
    if MADE.fetch_add(size, Ordering::AcqRel) + size > STAGES_MAX {
        MADE.fetch_sub(size, Ordering::AcqRel);
        return None;
    }
    match super::hal::host_buffer(size, super::hal::BufUsage::TRANSFER_DST) {
        Ok((buf, mem, ptr)) => Some(Stage { buf, _mem: mem, ptr, size }),
        Err(_) => {
            MADE.fetch_sub(size, Ordering::AcqRel);
            None
        }
    }
}

/// The CPU's writes to [a, a+n) from now on: a region of its own, since others take the marks of theirs.
pub struct Watch(u32);

impl Watch {
    pub fn new(a: u64, n: u64) -> Option<Self> {
        track::watch(a, n).map(Self)
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        track::unwatch(self.0);
    }
}

/// One level of one layer: where it goes, and its rows.
pub struct Level {
    pub at: u64,
    pub bytes: u64,
    /// Bytes of a row's texels, and from row to row.
    pub row: u64,
    pub pitch: u64,
    /// The mirror got its copy too; else the card's copies of guest memory are told.
    pub mirrored: bool,
    pub watch: Watch,
}

struct Item {
    level: Level,
    off: u64,
    /// The alias views over it, and the repage sequence they were current at.
    alias: u64,
    since: u64,
}

/// A batch's levels to carry over. Dropped unstored (a batch never submitted), nothing is written.
pub struct Back {
    items: Vec<Item>,
    stage: Option<Stage>,
}

impl Drop for Back {
    fn drop(&mut self) {
        POOL.lock().extend(self.stage.take());
    }
}

impl Back {
    /// Staging for `levels`: its buffer; `places` tells which levels are in it, and where.
    pub fn new(levels: Vec<Level>) -> Option<(Self, super::hal::Buffer)> {
        let mut items = Vec::with_capacity(levels.len());
        let mut off = 0;
        for level in levels {
            let since = crate::mem::repage_seq();
            let (lo, hi) = (level.at, level.at + level.bytes);
            let slot = crate::sections::on().then(|| crate::mem::alias_slot_current(lo, hi).or_else(|| crate::mem::bridge_aliases(lo, hi))).flatten();
            let Some(slot) = slot else {
                COUNTS[4].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let bytes = level.bytes;
            items.push(Item { level, off, alias: crate::sections::alias_of(lo, slot), since });
            off = (off + bytes).next_multiple_of(256);
        }
        if items.is_empty() {
            return None;
        }
        let Some(stage) = stage(off) else {
            COUNTS[6].fetch_add(items.len() as u64, Ordering::Relaxed);
            return None;
        };
        let buf = stage.buf;
        Some((Self { items, stage: Some(stage) }, buf))
    }

    /// Of each level left: guest address, offset in the staging buffer, whether the mirror gets it.
    pub fn places(&self) -> impl Iterator<Item = (u64, u64, bool)> + '_ {
        self.items.iter().map(|i| (i.level.at, i.off, i.level.mirrored))
    }

    /// The CPU's part, at the batch's completion before its CP effects, on the completion thread:
    /// locks only for a while (`fe2::store_fallback`), and a level it cannot store is left out, as
    /// without the switch.
    pub fn store(self) {
        self.store_and(|| {});
    }

    /// `store`; `between` runs for each level after the marks are looked at and before its words
    /// are put there (tests: the latest moment a write can come).
    fn store_and(self, between: impl Fn()) {
        if super::exec::DEVICE_LOST.load(Ordering::Relaxed) {
            return;
        }
        let Some(_readers) = crate::mem::GUEST_READERS.try_read_recursive_for(std::time::Duration::from_millis(5)) else {
            COUNTS[5].fetch_add(self.items.len() as u64, Ordering::Relaxed);
            return;
        };
        let seq = super::cp::after_batch();
        let Some(stage) = &self.stage else { return };
        let mut was = Vec::new();
        for Item { level, off, alias, since } in &self.items {
            let (a, n) = (level.at, level.bytes);
            if crate::mem::repaged_since(a, a + n, *since) {
                COUNTS[4].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            // (Newer than these texels, and perhaps in guest memory already.)
            if super::exec::pending_writes(a, n).is_some_and(|s| s > seq) {
                COUNTS[3].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            // The memory first, then the marks: a write the marks miss came after the look at the
            // memory, and `merge` finds its word changed.
            was.clear();
            was.reserve(n as usize);
            // SAFETY: the alias views map these pages while the readers' guard is held; the title's
            // racing writes are plain memory, as for every upload.
            unsafe {
                std::ptr::copy_nonoverlapping(*alias as *const u8, was.as_mut_ptr(), n as usize);
                was.set_len(n as usize);
            }
            if super::precache::take_written_for(a, n, &mut Vec::new(), None, 7).is_none() {
                COUNTS[4].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let wrote = match track::take_dirty(level.watch.0) {
                None => Vec::new(),
                Some((_, Some(parts))) => parts,
                Some((_, None)) => vec![(a, n)],
            };
            let first = a & !(PAGE - 1);
            let mut keep = vec![false; ((a + n - first).div_ceil(PAGE)) as usize];
            for (k, kept) in keep.iter_mut().enumerate() {
                let p = first + k as u64 * PAGE;
                *kept = wrote.iter().any(|&(b, m)| b < p + PAGE && p < b + m);
            }
            COUNTS[2].fetch_add(keep.iter().filter(|&&k| k).count() as u64, Ordering::Relaxed);
            between();
            // SAFETY: as above; the batch is done with its staging copy.
            unsafe { merge(*alias as *mut u8, &was, stage.ptr.add(*off as usize), level.row, level.pitch, (a & (PAGE - 1), &keep)) };
            if level.mirrored {
                super::precache::invalidate_gpu(a, n);
            } else {
                super::precache::invalidate(a, n);
            }
            COUNTS[0].fetch_add(1, Ordering::Relaxed);
            COUNTS[1].fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Puts the rows of `new` over `dst`, which held `was`: not in the pages of `keep` (`dst` lies
/// `keep.0` bytes into the first), not between the rows, and no word that is not `was`'s any more.
///
/// # Safety
/// `dst` and `new` are valid for `was.len()` bytes, `dst` for concurrent writes by the title.
unsafe fn merge(dst: *mut u8, was: &[u8], new: *const u8, row: u64, pitch: u64, keep: (u64, &[bool])) {
    #[cfg(target_arch = "x86_64")]
    let wide = is_x86_feature_detected!("cmpxchg16b");
    let end = was.len() as u64;
    let mut at = 0;
    while at < end {
        let stop = (at + row).min(end);
        let mut x = at;
        while x < stop {
            let e = ((keep.0 + x) / PAGE * PAGE + PAGE - keep.0).min(stop);
            if !keep.1[((keep.0 + x) / PAGE) as usize] {
                let (mut i, e) = (x as usize, e as usize);
                #[cfg(target_arch = "x86_64")]
                if wide {
                    // SAFETY: the caller's, and the processor has the instruction.
                    i = unsafe { merge_blocks(dst, was, new, i, e) };
                }
                merge_words(dst, was, new, i, e);
            }
            x = e;
        }
        at += pitch.max(1);
    }
}

/// `merge` of [i, e), word by word.
///
/// # Safety
/// As `merge`.
unsafe fn merge_words(dst: *mut u8, was: &[u8], new: *const u8, mut i: usize, e: usize) {
    while i < e {
        let p = dst.add(i);
        if e - i >= 4 && p as usize % 4 == 0 {
            let (o, v) = (was.as_ptr().add(i).cast::<u32>().read_unaligned(), new.add(i).cast::<u32>().read_unaligned());
            if o != v {
                let _ = AtomicU32::from_ptr(p.cast()).compare_exchange(o, v, Ordering::AcqRel, Ordering::Relaxed);
            }
            i += 4;
        } else {
            let (o, v) = (was[i], *new.add(i));
            if o != v {
                let _ = AtomicU8::from_ptr(p).compare_exchange(o, v, Ordering::AcqRel, Ordering::Relaxed);
            }
            i += 1;
        }
    }
}

/// `merge` of [i, e) by blocks of 16 bytes, each swapped as one, which takes about a third of the
/// time of its words (2 MiB: 0.6 against 2.1 ms). A block that is not `was`'s any more goes by
/// `merge_words`, so the title's words stay and their neighbours are still written. Returns where
/// the last whole block ends.
///
/// # Safety
/// As `merge`; the processor has `cmpxchg16b`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "cmpxchg16b")]
unsafe fn merge_blocks(dst: *mut u8, was: &[u8], new: *const u8, mut i: usize, e: usize) -> usize {
    let whole = (i + dst.add(i).align_offset(16)).min(e);
    merge_words(dst, was, new, i, whole);
    i = whole;
    while e - i >= 16 {
        let (o, v) = (was.as_ptr().add(i).cast::<u128>().read_unaligned(), new.add(i).cast::<u128>().read_unaligned());
        if o != v && std::arch::x86_64::cmpxchg16b(dst.add(i).cast(), o, v, Ordering::AcqRel, Ordering::Acquire) != o {
            merge_words(dst, was, new, i, i + 16);
        }
        i += 16;
    }
    i
}

/// Status part ("" with none).
pub fn line() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if c.iter().all(|&n| n == 0) {
        return String::new();
    }
    format!(
        "    linear images for the CPU by their program: {} levels carried over at their batch's completion ({} MiB), {} pages left as the CPU wrote them; left out: {} written by later work, {} remapped or unwatched, {} with the locks held, {} without staging\n",
        c[0], c[1] >> 20, c[2], c[3], c[4], c[5], c[6]
    )
}

#[test]
fn a_merge_leaves_the_cpus_pages_words_and_the_gaps() {
    // Rows of 250 bytes, 256 apart, from byte 256 of the first page (and a little later, so that
    // blocks and words begin within a row): three pages.
    #[repr(align(4096))]
    struct Mem([u8; 3 * 4096]);
    let n = 2 * 4096 + 250;
    for from in [256, 260, 262, 271] {
        let (mut mem, new) = (Mem([1; 3 * 4096]), vec![9u8; n]);
        let was = vec![1u8; n];
        // The CPU changed a word of page 0 after the look at it: it stays, its neighbours go.
        mem.0[792..796].copy_from_slice(&[7; 4]);
        unsafe { merge(mem.0.as_mut_ptr().add(from), &was, new.as_ptr(), 250, 256, (from as u64, &[false, true, false])) };
        for (i, &b) in mem.0.iter().enumerate() {
            let inside = (from..from + n).contains(&i) && (i - from) % 256 < 250;
            let want = if (792..796).contains(&i) { 7 } else if inside && i / 4096 != 1 { 9 } else { 1 };
            assert_eq!(b, want, "byte {i} from {from}");
        }
    }
}

/// The order that must not lose the CPU's bytes: program P is known from image A; it stores to B,
/// whose memory nobody was seen writing; after B's copy is recorded the CPU writes B's second page;
/// then the copy's texels arrive. On guest memory with the real write watch, the card's copy made
/// by hand. In a process of its own (the watch and the guest range are the process's).
#[cfg(target_os = "linux")]
#[test]
fn a_page_the_cpu_writes_after_the_store_survives_the_write_back() {
    const NAME: &str = "gpu::linearback::a_page_the_cpu_writes_after_the_store_survives_the_write_back";
    if std::env::var("PRISM5_LINEAR_BACK").is_err() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .envs([("PRISM5_LINEAR_BACK", "1"), ("DS_LINUX_WRITE_WATCH", "uffd"), ("DS_SECTIONS", "1"), ("DS_RESIDENT", "0")])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
        assert!(text.contains("LINEAR_BACK_KEPT") || text.contains("SKIPPED"), "{text}");
        eprintln!("{}", if text.contains("SKIP") { "LINEAR_BACK_SKIPPED: no async write watch here (a container may forbid it): run the test program outside" } else { "LINEAR_BACK_KEPT" });
        return;
    }
    crate::mem::reserve_guest_range().unwrap();
    super::resident::init_linux_faults();
    crate::platform::signals::ensure_installed().unwrap();
    let _stack = crate::platform::signals::SignalStack::new().unwrap();
    if !crate::platform::write_watch::enabled() {
        println!("LINEAR_BACK_SKIPPED");
        return;
    }
    let n = 2 * PAGE;
    let a = crate::mem::MMAP_BASE + (128 << 20);
    crate::mem::MEM.lock().map(a, 4 * PAGE, crate::mem::VmaKind::Flexible, 3, 0, 0, "linear back").unwrap();
    let b = a + n;
    let word = |at: u64| unsafe { &*(::platform::guestspace::host(at) as *const AtomicU32) };
    // (Memory never asked about counts as written: the baseline first, as a running title has.)
    super::precache::take_written_for(a, 2 * n, &mut Vec::new(), None, 7).expect("no write watch");
    let program = [0x80_0004_1d60];
    let mut c = super::exec::CpuSide::default();
    use super::exec::Goes;
    let ask = |c: &mut super::exec::CpuSide, at| c.stored(at, n, true, &program, true).0;
    assert!(matches!(ask(&mut c, a), Goes::Back) && matches!(ask(&mut c, b), Goes::Back), "first stores");
    assert!(matches!(ask(&mut c, b), Goes::Not), "nothing known of the program yet");
    word(a + 64).store(1, Ordering::Release);
    assert!(matches!(ask(&mut c, a), Goes::Back), "the CPU writes A");
    for round in 1..=50u32 {
        let Goes::Merged(watch) = ask(&mut c, b) else { panic!("round {round}: B is not merged") };
        let level = Level { at: b, bytes: n, row: PAGE, pitch: PAGE, mirrored: true, watch };
        let mut texels = vec![100 + round; n as usize / 4];
        let slot = crate::mem::bridge_aliases(b, b + n).unwrap();
        let item = Item { level, off: 0, alias: crate::sections::alias_of(b, slot), since: crate::mem::repage_seq() };
        let stage = Stage { buf: Default::default(), _mem: Default::default(), ptr: texels.as_mut_ptr().cast(), size: n };
        let back = Back { items: vec![item], stage: Some(stage) };
        // The CPU writes page 1: not at all; before the completion, its first word with the value it
        // had; so, and the marks taken by someone else meanwhile; after the look at the marks.
        let case = round % 4;
        let cpu = case != 0;
        let had = word(b + PAGE).load(Ordering::Acquire);
        if case == 1 || case == 2 {
            word(b + PAGE).store(had, Ordering::Release);
            word(b + PAGE + 8).store(7_000 + round, Ordering::Release);
        }
        if case == 2 {
            super::precache::take_written_for(b, n, &mut Vec::new(), None, 7).unwrap();
        }
        back.store_and(|| {
            if case == 3 {
                word(b + PAGE + 8).store(7_000 + round, Ordering::Release);
            }
        });
        POOL.lock().clear();
        assert_eq!(word(b).load(Ordering::Acquire), 100 + round, "round {round}: page 0 is the program's");
        if cpu {
            assert_eq!(word(b + PAGE + 8).load(Ordering::Acquire), 7_000 + round, "round {round}: what the CPU wrote is there");
            // (Its page whole where the marks told of it; the word alone where it came after them.)
            let first = if case == 3 { 100 + round } else { had };
            assert_eq!(word(b + PAGE).load(Ordering::Acquire), first, "round {round}: the rest of page 1");
            // (The title's write makes B's memory the CPU's: a fresh look for the next round.)
            assert!(matches!(ask(&mut c, b), Goes::Back));
            c = Default::default();
            assert!(matches!(ask(&mut c, a), Goes::Back) && matches!(ask(&mut c, b), Goes::Back));
            word(a + 64).store(round, Ordering::Release);
            assert!(matches!(ask(&mut c, a), Goes::Back));
        } else {
            assert_eq!(word(b + PAGE + 8).load(Ordering::Acquire), 100 + round, "round {round}: page 1 is the program's");
        }
    }
    println!("LINEAR_BACK_KEPT");
}
