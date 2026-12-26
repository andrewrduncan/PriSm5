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
const TABLE_BYTES: u64 = pagetable::BYTES + pagetable::PAST;
/// The whole block, in the size the session's is.
pub fn bytes() -> u64 {
    (block_table() + TABLE_BYTES).next_multiple_of(LARGE_PAGE)
}
/// What a card maps by one entry where addresses and memory agree within it.
const LARGE_PAGE: u64 = 2 << 20;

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
        let (buf, _, va) = hal::device_buffer_addressed(block_table() - block_zero() + TABLE_BYTES, usage)?;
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
    let table = TABLE_BYTES.next_multiple_of(page);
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
                assert!(at >= block_zero() && n >= TABLE_BYTES && at + n <= bytes());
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
