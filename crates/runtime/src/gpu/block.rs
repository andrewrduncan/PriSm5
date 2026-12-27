//! The block programs reach by address: one sparse buffer with the mirror at its start and, at
//! fixed distances behind it (`rdna::translate::block_zero`, `block_table`), the zero page and the
//! guest page table. The driver chooses where it lies; its address alone reaches all three.
//!
//! Without a mirror (front end 2 off, or the driver makes no such buffer) the zero page and the
//! table lie in an ordinary buffer laid out like the block's end, and [`base`] is that buffer's
//! address less the mirror's span: the distances stay the same, and nothing is read between.

use super::{hal, pagetable, resident};
use rdna::translate::{block_table, block_zero};
use std::sync::OnceLock;

/// The table with what lies past its last entry (`pagetable::PAST`).
fn table_bytes() -> u64 { pagetable::bytes() + pagetable::PAST }
/// The whole block, in the size the session's is.
pub fn bytes() -> u64 {
    (block_table() + table_bytes()).next_multiple_of(LARGE_PAGE)
}
/// What a card maps by one entry where addresses and memory agree within it.
const LARGE_PAGE: u64 = 2 << 20;

/// Unbound address space behind the block's sparse buffer: a read that runs past the block's end
/// reads zeros there, as an unbound page of a sparse buffer gives, instead of faulting in whatever
/// lies behind it and losing the device. Two such faults on 2026-12-26, 179 MiB and 4.0 GiB behind
/// the page table, each took the card (and other programs' work) with it. Where those reads come
/// from is not known yet (open): the translator's own table lookups stay inside the table. Only
/// address space: no memory is bound there, ever; left out where the device has no room for it
/// (`resident::make_mirror_sized`). `DS_BLOCK_GUARD=0`: none, so that such a read faults and its
/// report names it.
pub const GUARD: u64 = 8 << 30;

/// The guard band's size this session (`GUARD`, or 0 with `DS_BLOCK_GUARD=0`).
pub fn guard() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| if std::env::var("DS_BLOCK_GUARD").ok().as_deref() == Some("0") { 0 } else { GUARD })
}

/// What lies at byte `off` of the block, `block_zero()` and up (behind the mirror), for a device
/// fault's report: the zero page, the table's entry and the guest page it is for, the feedback
/// words, the directory's entry and its guest block, the session's slots (`slots`: first place
/// and count), and past the block's end (`end`, its sparse buffer's size without the guard band)
/// how far, in the guard band (`guard` bytes) or past it, with the guest addresses an entry
/// read there would have been for: an offset computed for the table that ran past it.
pub fn place_of(off: u64, slots: Option<(u64, u32)>, end: u64, guard: u64) -> String {
    use rdna::translate::{PT_BASE, PT_DIR, PT_DIR_SHIFT, PT_FEEDBACK, PT_PAGE_SHIFT};
    let (zero, table) = (block_zero(), block_table());
    // (Taken as an entry of the table, and of the directory.)
    let as_entry = |o: u64| {
        let t = o.wrapping_sub(table);
        format!("as the table's entry it is guest page {:#x}, as the directory's guest block {:#x}", PT_BASE.wrapping_add((t / 8) << PT_PAGE_SHIFT), (t.wrapping_sub(rdna::translate::pt_dir()) / 8) << PT_DIR_SHIFT)
    };
    if off < zero {
        return format!("in the mirror +{off:#x}");
    }
    if off < table {
        return format!("in the zero page's place +{:#x}", off - zero);
    }
    let t = off - table;
    if t < rdna::translate::pt_feedback() {
        return format!("in the guest page table: the entry of guest page {:#x}", PT_BASE + ((t / 8) << PT_PAGE_SHIFT));
    }
    if t < rdna::translate::pt_dir() {
        return format!("in the guest page table's feedback words +{:#x}", t - rdna::translate::pt_feedback());
    }
    if t < table_bytes() {
        return format!("in the guest page table's directory: the entry of guest block {:#x}", ((t - rdna::translate::pt_dir()) / 8) << PT_DIR_SHIFT);
    }
    if let Some((place, n)) = slots {
        let slot = 1u64 << resident::SLOT_SHIFT;
        if off >= place && off < place + n as u64 * slot {
            return format!("in slot {} +{:#x}", (off - place) / slot, (off - place) % slot);
        }
    }
    if off < end {
        return format!("behind the guest page table, +{:#x} past its end, before the block's end", t - table_bytes());
    }
    let past = off - end;
    let band = if past < guard { "in its guard band" } else { "PAST its guard band" };
    format!("{past:#x} past the block's end ({:#x} past the guest page table's), {band}; {}", t - table_bytes(), as_entry(off))
}

#[cfg(test)]
#[test]
fn a_place_in_the_block_is_named_by_its_part() {
    use rdna::translate::{PT_BASE, PT_DIR, PT_FEEDBACK};
    let (z, t) = (block_zero(), block_table());
    let end = bytes();
    assert_eq!(place_of(0x1000, None, end, GUARD), "in the mirror +0x1000");
    assert_eq!(place_of(z + 8, None, end, GUARD), "in the zero page's place +0x8");
    assert_eq!(place_of(t + 3 * 8, None, end, GUARD), format!("in the guest page table: the entry of guest page {:#x}", PT_BASE + 0x3000));
    assert_eq!(place_of(t + rdna::translate::pt_feedback() + 16, None, end, GUARD), "in the guest page table's feedback words +0x10");
    assert_eq!(place_of(t + rdna::translate::pt_dir() + 2 * 8, None, end, GUARD), "in the guest page table's directory: the entry of guest block 0x400000");
    let slot = 1u64 << resident::SLOT_SHIFT;
    let place = end.next_multiple_of(slot);
    assert_eq!(place_of(place + slot + 4, Some((place, 4)), place + 4 * slot, GUARD), "in slot 1 +0x4");
    // A fault of 2026-12-26 (0x15_1821_4000 from the mirror in the 84 GiB block): past the end,
    // inside the guard band, named with the entries it would have been read as.
    let off = t + 0x1801_4000;
    let s = place_of(off, None, end, GUARD);
    assert!(s.starts_with(&format!("{:#x} past the block's end", off - end)) && s.contains("in its guard band") && s.contains("as the table's entry it is guest page"), "{s}");
    assert!(place_of(end + GUARD, None, end, GUARD).contains("PAST its guard band"));
    assert!(place_of(end, None, end, 0).contains("PAST its guard band"), "no guard band");
}

/// Where the zero page and the table are.
pub struct Tail {
    pub buf: hal::Buffer,
    /// The zero page's place in `buf`.
    pub at: u64,
    base: u64,
}

static TAIL: OnceLock<Result<Tail, String>> = OnceLock::new();

/// The zero page and the table, behind the mirror: where front end 2 is wanted the first call makes
/// the mirror first (`resident::make_mirror_once`). From the first call on where they lie is
/// settled, and no mirror is made any more ([`settled`]).
pub fn tail() -> Result<&'static Tail, String> {
    if super::mirror_areas::waiting() {
        return Err("mirror areas wait for the first real GPU submission".into());
    }
    TAIL.get_or_init(|| {
        // (Where front end 2 is wanted the mirror comes first, whoever asks first: a compute
        // queue's first command may need the zero page while front end 2's set-up still runs on
        // another thread, and once this has settled no mirror is made any more. Not in the
        // tests: their processes make no mirror unless one asks, as before.)
        if !cfg!(test)
            && super::fe2::wanted()
            && let Err(e) = resident::make_mirror_once(&|_| {})
        {
            crate::info!("gpu: the mirror was not made before the zero page and the page table: {e}");
        }
        if let Some((buf, _)) = resident::mirror_buffer() {
            let base = resident::mirror_address();
            crate::info!("gpu: zero page and page table behind the mirror (base {base:#x})");
            return Ok(Tail { buf, at: block_zero(), base });
        }
        if !hal::caps().device_addresses {
            return Err("no device addresses".into());
        }
        let usage = hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST | hal::BufUsage::TRANSFER_SRC;
        let (buf, _, va) = hal::device_buffer_addressed(block_table() - block_zero() + table_bytes(), usage)?;
        crate::info!("gpu: zero page and page table without a mirror, in a buffer of their own at {va:#x}");
        Ok(Tail { buf, at: 0, base: base_without_mirror(va) })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// The base with which `va` is the zero page's address. (It may wrap: only sums with the block's
/// distances are ever addresses.)
fn base_without_mirror(va: u64) -> u64 {
    va.wrapping_sub(block_zero())
}

/// The block's address: the mirror's first byte, whether or not there is a mirror (0: no tail).
pub fn base() -> u64 {
    tail().map_or(0, |t| t.base)
}

/// Whether [`tail`] has settled where the zero page and the table lie.
pub fn settled() -> bool {
    TAIL.get().is_some()
}

/// The binds behind the mirror (offset in the block, offset in their memory, bytes) and the
/// memory's size.
pub struct TailBinds {
    pub binds: [(u64, u64, u64); 2],
    pub bytes: u64,
}

/// For a block at `va` with sparse pages of `page` bytes: the table in one piece, its device address
/// and its place in memory the same within a large page; the zero page behind it in the memory.
pub fn tail_binds(va: u64, page: u64) -> TailBinds {
    let first = va.wrapping_add(block_table()) % LARGE_PAGE;
    let table = table_bytes().next_multiple_of(page);
    TailBinds { binds: [(block_table(), first, table), (block_zero(), first + table, page)], bytes: first + table + page }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The binds lie in the block behind the mirror, on whole pages, apart from each other in the
    /// block and in memory; the table's address and place agree within 2 MiB wherever the driver
    /// puts the block.
    #[test]
    fn the_table_is_bound_for_large_pages_wherever_the_block_lies() {
        for page in [64 << 10, 128 << 10, 2 << 20] {
            for va in [0, 0x2_1014_0000u64, 0xffff_8000_0020_0000, 0x7fff_0000_0000] {
                let va = va / page * page;
                let t = tail_binds(va, page);
                let [(at, off, n), (zat, zoff, zn)] = t.binds;
                assert_eq!((va.wrapping_add(at)) % LARGE_PAGE, off % LARGE_PAGE);
                assert!(at >= block_zero() && n >= table_bytes() && at + n <= bytes());
                assert!(zat >= block_zero() && zat + zn <= at);
                assert!(off + n <= zoff && zoff + zn <= t.bytes);
                for x in [at, off, n, zat, zoff, zn] {
                    assert_eq!(x % page, 0);
                }
            }
        }
    }

    /// Without a mirror the same distances from the base lead into the buffer.
    #[test]
    fn the_base_without_a_mirror_leads_to_the_same_places() {
        for va in [0x1_0000u64, 0xffff_8000_0020_0000] {
            let b = base_without_mirror(va);
            assert_eq!(b.wrapping_add(block_zero()), va);
            assert_eq!(b.wrapping_add(block_table()), va + (block_table() - block_zero()));
        }
    }
}
