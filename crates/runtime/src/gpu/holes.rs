//! Read-only buffers whose range goes on past a hole in the guest's mappings.
//!
//! A binding covers one run of mapped memory from its base (`exec::mapping_run`); past the run's
//! end it reads 0. A title's table of V#s (stride 32, a declared range of gigabytes) has
//! reserved, uncommitted 64 KiB pieces among its committed ones, and draws use slots behind
//! them: bound up to the first hole, those slots read 0, and with them the bases of the stream
//! V#s they hold. The hardware reads each page by itself. So a program meeting such a buffer
//! reads it through the guest page table from then on (`Spec::gpu_res`, from a draw-time snapshot
//! of its V#), where each page is there or not and holes read 0. The draw that found the hole
//! keeps the short binding.
//!
//! Programs are known by address and code hash: other code at the address has none of the old
//! code's bits (its first note replaces the entry), and a preparation keeps of the bits only those
//! its plan reads as buffers it doesn't write (`fitting`: the same code under another user-data
//! layout may number its resources otherwise). A note re-prepares its own program only: each
//! record of a prepared stage keeps the bits it was made with (`shaders::holes_hold`).

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Program address -> its code hash and the resources (bit n: resource n) to read through the
/// page table. (Copied once per note, `Arc::make_mut`; threads hold the copy they took.)
static FOUND: Mutex<Option<Arc<HashMap<u64, (u64, u64)>>>> = Mutex::new(None);
/// Programs in `FOUND` (none: `bits` takes no lock).
static FOUND_N: AtomicU64 = AtomicU64::new(0);
/// Programs given the page-table read, resources, stage preparations that took them, of the
/// resources those whose program read nothing else through the page table, and preparations
/// that left bits out for not fitting their plan (for the status line).
pub static HOLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Notes made (`FOUND`'s generation: each thread's copy holds while it stands).
static NOTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's copy of `FOUND` and the `NOTES` it was taken at: every stage preparation and
    /// every cut binding asks, on all threads, so the shared map's lock is taken only when a
    /// note has been made since.
    static COPY: std::cell::RefCell<(u64, Arc<HashMap<u64, (u64, u64)>>)> = std::cell::RefCell::new((0, Arc::default()));
}

/// The entry at `addr` (code hash, bits), from this thread's copy.
fn entry(addr: u64) -> Option<(u64, u64)> {
    if FOUND_N.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let n = NOTES.load(Ordering::Acquire);
    COPY.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != n {
            // (The count before the copy: a note made during it is taken in again next time.)
            *c = (n, FOUND.lock().clone().unwrap_or_default());
        }
        c.1.get(&addr).copied()
    })
}

/// Resources of program `addr` with code `hash` read through the page table (`Spec::gpu_res`).
pub fn bits(addr: u64, hash: u64) -> u64 {
    entry(addr).filter(|e| e.0 == hash).map_or(0, |e| e.1)
}

/// What a key of the stage whose program lies at `addr` takes (`shaders::prep_memo_key`): its
/// entry's bits and hash, whatever code is there now.
pub fn at(addr: u64) -> u64 {
    entry(addr).map_or(0, |e| e.1 ^ e.0)
}

/// Notes made so far: while it stands, no program's bits changed.
pub fn notes() -> u64 {
    NOTES.load(Ordering::Acquire)
}

/// Whether resource `r` of program `addr` with code `hash` is known already.
pub fn known(addr: u64, hash: u64, r: usize) -> bool {
    r >= 64 || bits(addr, hash) & (1 << r) != 0
}

/// Of the resources of a plan (true: a buffer it doesn't write), those the page-table read fits
/// (what `rdna::translate` takes as GPU-resolved).
pub fn fitting(buffers_read_only: impl IntoIterator<Item = bool>) -> u64 {
    buffers_read_only.into_iter().take(64).enumerate().fold(0, |m, (r, ok)| m | (ok as u64) << r)
}

/// Bits a preparation of program `addr` left out for not fitting its plan.
pub fn misfit(addr: u64, bits: u64) {
    if HOLES[4].fetch_add(1, Ordering::Relaxed) < 8 {
        crate::info!("gpu: program {addr:#x}: resources {bits:#x} past a hole don't fit this plan (written, not buffers, or none): read as bound");
    }
}

/// Notes resource `r` of program `addr` with code `hash` as read through the page table from its
/// next preparation on: the records of its prepared stages see the bits change and are made
/// again; other programs' stay. `paged`: the program reads other memory through the page table
/// already.
pub fn note(addr: u64, hash: u64, r: usize, paged: bool) {
    if r >= 64 {
        return;
    }
    let first = {
        let mut g = FOUND.lock();
        let m = Arc::make_mut(g.get_or_insert_with(Arc::default));
        let e = m.entry(addr).or_insert((hash, 0));
        if e.0 != hash {
            // Other code at the address: the old code's bits aren't this one's.
            *e = (hash, 0);
        }
        let first = e.1 == 0;
        if e.1 & (1 << r) != 0 {
            return;
        }
        e.1 |= 1 << r;
        NOTES.fetch_add(1, Ordering::Release);
        first
    };
    if first {
        FOUND_N.fetch_add(1, Ordering::Relaxed);
        HOLES[0].fetch_add(1, Ordering::Relaxed);
    }
    let n = HOLES[1].fetch_add(1, Ordering::Relaxed) + 1;
    if !paged {
        HOLES[3].fetch_add(1, Ordering::Relaxed);
    }
    if n <= 64 {
        crate::info!("gpu: program {addr:#x}: resource {r} goes on past a hole in the guest's mappings: read through the page table from now on{}", if paged { "" } else { " (its first read through it)" });
    }
}

/// Whether the guest has memory mapped in [`run_end`, `end`), behind the end of the mapped run a
/// binding from its base stops at (`mappings`: (start, end, usable) in address order; usable:
/// not a reservation, accessible).
pub fn mapped_behind(run_end: u64, end: u64, mappings: impl IntoIterator<Item = (u64, u64, bool)>) -> bool {
    mappings.into_iter().any(|(s, e, usable)| usable && s < end && e > run_end)
}

/// The bytes of [`base`, `base + size`) up to the end of the last usable mapping in it
/// (`mappings` as in `mapped_behind`); 0 when none is. Looked for from the end: a table's declared
/// range is gigabytes, thousands of mappings, and is asked for again at each change of any.
pub fn mapped_len(base: u64, size: u64, mappings: impl IntoIterator<Item = (u64, u64, bool), IntoIter: DoubleEndedIterator>) -> u64 {
    let end = base.saturating_add(size);
    mappings.into_iter().rev().find(|&(s, e, usable)| usable && s < end && e > base).map_or(0, |(_, e, _)| e.min(end) - base)
}

thread_local! {
    /// `mapped_extent`'s results by (base, size) while the mappings (`generation`) stand: one per
    /// table a thread binds, not only the last (a draw binds several, each a miss in turn).
    static EXTENT: std::cell::RefCell<((u64, u64), HashMap<(u64, u64), u64>)> = std::cell::RefCell::new(((u64::MAX, 0), HashMap::new()));
}

/// `mapped_extent` where nothing was kept: [times, ns waiting for the mappings' lock, ns looking,
/// mappings looked at]; the most of one [wait, look, mappings]. Diagnosis.
static EXTENT_COST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EXTENT_MOST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Status part (sums since the start).
pub fn extent_line() -> String {
    let c = EXTENT_COST.each_ref().map(|v| v.load(Ordering::Relaxed));
    let m = EXTENT_MOST.each_ref().map(|v| v.load(Ordering::Relaxed));
    format!(
        "    mapped length of a table looked up anew: {} times; waiting for the mappings' lock {} us (most {}), looking {} us (most {}), {} mappings looked at (most {})\n",
        c[0], c[1] / 1000, m[0] / 1000, c[2] / 1000, m[1] / 1000, c[3], m[2]
    )
}

/// `mapped_len` from the guest's mapping table, for the CP-write wait of a GPU-resolved buffer's
/// draw-time snapshot; kept per thread while the mappings (`generation`) stand.
pub fn mapped_extent(base: u64, size: u64, generation: (u64, u64)) -> u64 {
    if let Some(v) = EXTENT.with(|c| {
        let c = c.borrow();
        if c.0 == generation { c.1.get(&(base, size)).copied() } else { None }
    }) {
        return v;
    }
    use crate::mem::VmaKind;
    let t = std::time::Instant::now();
    let st = crate::mem::mapping_read();
    let waited = t.elapsed();
    let usable = |v: &crate::mem::Vma| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0);
    let first = st.find(base).map(usable);
    let looked = std::cell::Cell::new(0u64);
    let pieces = first.into_iter().chain(st.starting_in(base, base.saturating_add(size)).map(usable)).inspect(|_| looked.set(looked.get() + 1));
    let n = mapped_len(base, size, pieces);
    drop(st);
    let all = t.elapsed();
    for (c, v) in EXTENT_COST.iter().zip([1, waited.as_nanos() as u64, (all - waited).as_nanos() as u64, looked.get()]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    EXTENT_MOST[0].fetch_max(waited.as_nanos() as u64, Ordering::Relaxed);
    EXTENT_MOST[1].fetch_max((all - waited).as_nanos() as u64, Ordering::Relaxed);
    EXTENT_MOST[2].fetch_max(looked.get(), Ordering::Relaxed);
    EXTENT.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != generation || c.1.len() >= 4096 {
            *c = (generation, HashMap::new());
        }
        c.1.insert((base, size), n);
    });
    n
}

/// Answers about the guest's mappings by range, kept while the mappings (their generation) stand.
#[derive(Default)]
struct Kept {
    generation: (u64, u64),
    answers: HashMap<(u64, u64), bool>,
}

impl Kept {
    const MAX: usize = 4096;

    /// The answer for `range` at `generation`: the one kept, else `ask`'s.
    fn get(&mut self, generation: (u64, u64), range: (u64, u64), ask: impl FnOnce() -> bool) -> bool {
        if self.generation != generation || self.answers.len() >= Self::MAX {
            *self = Kept { generation, answers: HashMap::new() };
        }
        *self.answers.entry(range).or_insert_with(ask)
    }
}

thread_local! {
    /// `guest_mapped_behind`'s answers: a cut binding with nothing behind is never noted, and
    /// would be looked up in the mapping table at every draw that binds it.
    static BEHIND: std::cell::RefCell<Kept> = std::cell::RefCell::new(Kept::default());
}

/// `mapped_behind` from the guest's mapping table, whose `generation` was read before (a change
/// meanwhile leaves an answer kept for a generation already past).
pub fn guest_mapped_behind(run_end: u64, end: u64, generation: (u64, u64)) -> bool {
    use crate::mem::VmaKind;
    BEHIND.with(|k| {
        k.borrow_mut().get(generation, (run_end, end), || {
            let st = crate::mem::mapping_read();
            mapped_behind(run_end, end, st.starting_in(run_end, end).map(|v| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0)))
        })
    })
}

/// Status line part ("" while none).
pub fn line() -> String {
    let [p, r, n, first, misfit] = std::array::from_fn(|k| HOLES[k].load(Ordering::Relaxed));
    if r == 0 {
        return String::new();
    }
    let misfit = if misfit > 0 { format!("; {misfit} preparations left bits out that their plan doesn't read as buffers") } else { String::new() };
    format!("    buffers past a hole in the guest's mappings, read through the page table: {r} in {p} programs ({first} in programs that read nothing else through it), {n} stage preparations (front end 2's mirror off for them){misfit}\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A thread's copy of the found programs takes in a note made after it was taken, on that
    /// thread and on another that asked before.
    #[test]
    fn a_note_reaches_every_threads_copy() {
        let (a, b, h) = (0x7e57_0000_1000u64, 0x7e57_0000_2000u64, 0x77);
        note(a, h, 3, true);
        assert_eq!(bits(a, h) & (1 << 3), 1 << 3);
        let other = std::thread::spawn(move || {
            let before = bits(b, h);
            std::thread::park();
            (before, bits(b, h))
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        note(b, h, 5, false);
        other.thread().unpark();
        let (before, after) = other.join().unwrap();
        assert_eq!(before & (1 << 5), 0);
        assert_eq!(after & (1 << 5), 1 << 5);
        assert_eq!(bits(b, h) & (1 << 5), 1 << 5);
    }

    /// Other code at a program's address, which writes resource 2: none of the old code's bits.
    /// And the same code whose plan (another user-data layout) has resource 2 written: the bit
    /// doesn't fit, its preparation reads it as bound (`shaders::prepare`).
    #[test]
    fn other_code_at_the_address_has_none_of_its_bits() {
        let (addr, old, new) = (0x7e57_0000_3000u64, 0xa1d, 0xbe7);
        note(addr, old, 2, false);
        assert_eq!(bits(addr, old), 1 << 2);
        assert_eq!(bits(addr, new), 0, "other code at the address");
        assert!(!known(addr, new, 2));
        let before = notes();
        note(addr, new, 4, false);
        assert!(notes() > before);
        assert_eq!(bits(addr, new), 1 << 4, "the new code's own note");
        assert_eq!(bits(addr, old), 0, "the old code's bits went with it");
        // Resources 0..4 of a plan: 2 written, 3 an image.
        let plan = fitting([true, true, false, false, true]);
        assert_eq!(plan, 0b10011);
        assert_eq!((1u64 << 2) & plan, 0, "resource 2, now written, is left out");
        assert_eq!(bits(addr, new) & plan, 1 << 4);
    }

    /// A title's table: committed pieces with a 64 KiB reservation between them, a slot read
    /// behind it.
    #[test]
    fn memory_behind_a_hole_is_found() {
        let base = 0x87f_0000_0000u64;
        let hole = base + 0x60_0000;
        let pieces = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, base + 0x10a_0000, true)];
        let end = base + 0x40000000u64 * 32;
        // The binding stops at the hole (`exec::mapping_run`); behind it is mapped.
        assert!(mapped_behind(hole, end, pieces.iter().copied().filter(|p| p.0 >= hole)));
        // Only the reservation behind: nothing to read.
        assert!(!mapped_behind(hole, end, pieces[1..2].iter().copied()));
        // Mapped, but past the buffer's range.
        assert!(!mapped_behind(hole, hole + 0x1_0000, pieces[2..].iter().copied()));
        // No hole at all: nothing behind.
        assert!(!mapped_behind(base + 0x10a_0000, end, std::iter::empty()));
    }

    /// A 'nothing behind' is asked once while the mappings stand, and again once they changed.
    #[test]
    fn an_answer_is_kept_while_the_mappings_stand() {
        let mut k = Kept::default();
        let range = (0x87f_0060_0000u64, 0x87f_0100_0000u64);
        assert!(!k.get((1, 1), range, || false));
        assert!(!k.get((1, 1), range, || panic!("asked again")));
        assert!(k.get((1, 1), (range.0, range.1 + 0x4000), || true), "another range is its own question");
        assert!(k.get((2, 1), range, || true), "memory mapped behind it since");
        assert!(!k.get((2, 2), range, || false), "a view changed");
    }

    /// A hole that appears after the first bind (the title reserves and commits as it goes): the
    /// first binds see one run and nothing is noted; once a reservation cuts the run, a later
    /// bind finds the memory behind it. (Each frame's binds go through the clamp again: reused
    /// bindings hold within a frame, `exec::bind_gens`.)
    #[test]
    fn a_hole_that_appears_later_is_found_then() {
        let base = 0x87f_0000_0000u64;
        let end = base + 0x100_0000;
        let whole = [(base, end, true)];
        let run_end = whole[0].1;
        assert!(!mapped_behind(run_end, end, std::iter::empty()), "one run to the end: no cut");
        let hole = base + 0xa0_0000;
        let later = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, end, true)];
        assert!(mapped_behind(hole, end, later.iter().copied().filter(|p| p.0 >= hole)));
    }

    /// The CP-write wait of a table's snapshot covers its mapped memory, not its declared range.
    #[test]
    fn the_wait_covers_the_mapped_part() {
        let base = 0x87f_0000_0000u64;
        let hole = base + 0x60_0000;
        let pieces = [(base, hole, true), (hole, hole + 0x1_0000, false), (hole + 0x1_0000, base + 0x10a_0000, true), (base + 0x10a_0000, base + 0x200_0000, false)];
        assert_eq!(mapped_len(base, 0x40000000u64 * 32, pieces), 0x10a_0000);
        assert_eq!(mapped_len(base, 0x1000, pieces), 0x1000, "inside the first piece");
        assert_eq!(mapped_len(base, 1 << 30, pieces[1..2].iter().copied()), 0, "a reservation alone");
        // Of many mappings only those at the end are looked at.
        let looked = std::cell::Cell::new(0);
        let many = (0..10_000u64).map(|i| (base + i * 0x1_0000, base + (i + 1) * 0x1_0000, i < 9_998)).inspect(|_| looked.set(looked.get() + 1));
        assert_eq!(mapped_len(base, 0x40000000u64 * 32, many), 9_998 * 0x1_0000);
        assert_eq!(looked.get(), 3);
    }

    #[test]
    fn a_noted_resource_is_read_through_the_page_table() {
        let (addr, h) = (0x8000_dead_0000, 0x5eed);
        assert_eq!(bits(addr, h), 0);
        note(addr, h, 3, true);
        note(addr, h, 3, true);
        note(addr, h, 70, false);
        assert_eq!(bits(addr, h), 1 << 3);
        assert!(known(addr, h, 3) && !known(addr, h, 2));
    }
}
