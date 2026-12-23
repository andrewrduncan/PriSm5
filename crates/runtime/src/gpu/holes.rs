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
//! Programs are known by address: code replaced at the same address keeps its bits, which reads
//! right still (through the page table), only slower.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Program address -> the resources (bit n: resource n) to read through the page table.
static FOUND: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// Programs in `FOUND` (none: `bits` takes no lock).
static FOUND_N: AtomicU64 = AtomicU64::new(0);
/// Programs given the page-table read, resources, and stage preparations that took them (for
/// the status line).
pub static HOLES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Resources of program `addr` read through the page table (`Spec::gpu_res`).
pub fn bits(addr: u64) -> u64 {
    if FOUND_N.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    FOUND.lock().as_ref().and_then(|m| m.get(&addr).copied()).unwrap_or(0)
}

/// Whether resource `r` of program `addr` is known already.
pub fn known(addr: u64, r: usize) -> bool {
    r >= 64 || bits(addr) & (1 << r) != 0
}

/// Notes resource `r` of program `addr` as read through the page table from its next
/// preparation on: the switches' generation moves, so stages prepared or templated before are
/// prepared again.
pub fn note(addr: u64, r: usize) {
    if r >= 64 {
        return;
    }
    let first = {
        let mut g = FOUND.lock();
        let m = g.get_or_insert_with(HashMap::new);
        let e = m.entry(addr).or_insert(0);
        let first = *e == 0;
        if *e & (1 << r) != 0 {
            return;
        }
        *e |= 1 << r;
        first
    };
    if first {
        FOUND_N.fetch_add(1, Ordering::Relaxed);
        HOLES[0].fetch_add(1, Ordering::Relaxed);
    }
    HOLES[1].fetch_add(1, Ordering::Relaxed);
    super::tune::moved();
    if HOLES[1].load(Ordering::Relaxed) <= 16 {
        crate::info!("gpu: program {addr:#x}: resource {r} goes on past a hole in the guest's mappings: read through the page table from now on");
    }
}

/// Programs whose buffer goes on past a hole but which don't read through the page table
/// otherwise (`Output::guest_reads`): left with the short binding, logged once each (up to 16).
pub fn refused(addr: u64, r: usize) {
    static SEEN: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if seen.len() < 16 && !seen.contains(&(addr, r)) {
        seen.push((addr, r));
        crate::warn!("gpu: program {addr:#x}: resource {r} goes on past a hole in the guest's mappings, but the program reads nothing else through the page table: left bound up to the hole");
    }
}

/// Whether the guest has memory mapped in [`run_end`, `end`), behind the end of the mapped run a
/// binding from its base stops at (`mappings`: (start, end, usable) in address order; usable:
/// not a reservation, accessible).
pub fn mapped_behind(run_end: u64, end: u64, mappings: impl IntoIterator<Item = (u64, u64, bool)>) -> bool {
    mappings.into_iter().any(|(s, e, usable)| usable && s < end && e > run_end)
}

/// The bytes of [`base`, `base + size`) up to the end of the last usable mapping in it
/// (`mappings` as in `mapped_behind`); 0 when none is.
pub fn mapped_len(base: u64, size: u64, mappings: impl IntoIterator<Item = (u64, u64, bool)>) -> u64 {
    let end = base.saturating_add(size);
    mappings.into_iter().filter(|&(s, e, usable)| usable && s < end && e > base).map(|(_, e, _)| e.min(end) - base).max().unwrap_or(0)
}

thread_local! {
    /// The last `mapped_extent`: (base, size, mapping generation) -> its result.
    static EXTENT: std::cell::Cell<((u64, u64, (u64, u64)), u64)> = const { std::cell::Cell::new(((0, 0, (u64::MAX, 0)), 0)) };
}

/// `mapped_len` from the guest's mapping table, for the CP-write wait of a GPU-resolved buffer's
/// draw-time snapshot; kept per thread while the mappings (`generation`) stand.
pub fn mapped_extent(base: u64, size: u64, generation: (u64, u64)) -> u64 {
    let key = (base, size, generation);
    let (k, v) = EXTENT.with(|c| c.get());
    if k == key {
        return v;
    }
    use crate::mem::VmaKind;
    let st = crate::mem::mapping_read();
    let usable = |v: &crate::mem::Vma| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0);
    let first = st.find(base).map(usable);
    let n = mapped_len(base, size, first.into_iter().chain(st.starting_in(base, base.saturating_add(size)).map(usable)));
    drop(st);
    EXTENT.with(|c| c.set((key, n)));
    n
}

/// `mapped_behind` from the guest's mapping table.
pub fn guest_mapped_behind(run_end: u64, end: u64) -> bool {
    use crate::mem::VmaKind;
    let st = crate::mem::mapping_read();
    mapped_behind(run_end, end, st.starting_in(run_end, end).map(|v| (v.start, v.end(), v.kind != VmaKind::Reserved && v.prot != 0)))
}

/// Status line part ("" while none).
pub fn line() -> String {
    let [p, r, n] = std::array::from_fn(|k| HOLES[k].load(Ordering::Relaxed));
    if r == 0 {
        return String::new();
    }
    format!("    buffers past a hole in the guest's mappings, read through the page table: {r} in {p} programs, {n} stage preparations (front end 2's mirror off for them)\n")
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    #[test]
    fn a_noted_resource_is_read_through_the_page_table() {
        let addr = 0x8000_dead_0000;
        assert_eq!(bits(addr), 0);
        note(addr, 3);
        note(addr, 3);
        note(addr, 70);
        assert_eq!(bits(addr), 1 << 3);
        assert!(known(addr, 3) && !known(addr, 2));
    }
}
