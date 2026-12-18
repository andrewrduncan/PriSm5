//! The "NAPS" layout file (`naps_pkg_layout.dat`): how the stored inner image (`pfs_image.dat`)
//! expands to the logical inner filesystem image. It says which logical ranges belong to which file
//! and, for every block, where its bytes are stored and how they were compressed. From it this
//! module builds the span table: one record per stored block, sorted by logical offset.
//!
//! Ported from Packwright.Pkg `Reader/NapsLayout.cs` and the span plan of `Reader/InnerMount.cs`
//! (Packwright, Copyright (c) 2026 itsmemac, GPL-3.0). The record formats follow the
//! LibProsperoPKG 1.2 reader by SvenGDK (GPL-3.0-or-later).

use crate::io::bad;
use std::io;

const HEADER_SIZE: usize = 16;

/// One 9-byte block record: a normal block, a run base or a terminator (bit 18 tells a run base).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BlockInfo {
    pub run_base: bool,
    // Normal block:
    pub coffset_start_mod256k: u32,
    pub terminal: bool,
    pub uoffset_start: u32,
    pub clen_even_minus1: u32,
    pub even: u8,
    pub odd: u8,
    pub kde: u8,
    pub shuffle: u8,
    // Run base:
    pub coffset_end_mod256k: u32,
    pub tweak_idx_start: u32,
    pub coffset_start256k: u32,
}

pub(crate) fn decode_block(r: &[u8]) -> BlockInfo {
    let mut le = [0u8; 16];
    le[..9].copy_from_slice(&r[..9]);
    let v = u128::from_le_bytes(le);
    let bits = |shift: u32, width: u32| ((v >> shift) & ((1u128 << width) - 1)) as u32;
    if (v >> 18) & 1 == 0 {
        BlockInfo {
            coffset_start_mod256k: bits(0, 18),
            terminal: (v >> 19) & 1 != 0,
            uoffset_start: bits(20, 18),
            clen_even_minus1: bits(38, 17),
            even: bits(55, 3) as u8,
            odd: bits(58, 3) as u8,
            kde: bits(61, 6) as u8,
            shuffle: bits(68, 4) as u8,
            ..Default::default()
        }
    } else {
        BlockInfo {
            run_base: true,
            coffset_end_mod256k: bits(0, 18),
            tweak_idx_start: bits(20, 28),
            coffset_start256k: bits(50, 22),
            ..Default::default()
        }
    }
}

/// A file record: its type (0x40: a continuation of the previous file) and logical offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileRecord {
    pub kind: u8,
    pub offset: u64,
}

/// The parsed layout. The block records stay in the layout file's bytes and are decoded as they
/// are walked (a large package has millions).
pub(crate) struct Layout<'a> {
    pub num_ublocks: usize,
    pub files: Vec<FileRecord>,
    pub u2c: Vec<(u32, [u8; 7])>,
    records: &'a [u8],
    pub shuffle_patterns: Vec<[u8; 8]>,
}

impl<'a> Layout<'a> {
    /// The number of block records.
    pub fn block_count(&self) -> usize {
        self.records.len() / 9
    }

    /// Block record `i`.
    pub fn block(&self, i: usize) -> Option<BlockInfo> {
        self.records.get(i * 9..i * 9 + 9).map(decode_block)
    }

    #[cfg(test)]
    pub fn parse(blob: &'a [u8]) -> io::Result<Layout<'a>> {
        if blob.len() < HEADER_SIZE {
            return Err(bad("its layout file is too small"));
        }
        Layout::parse_from(&blob[..HEADER_SIZE], blob, 0)
    }

    /// Where the part of the layout file this reader needs starts (past the outer-block
    /// records, which only the download stream uses), from its 16-byte header.
    pub fn needed_from(head: &[u8]) -> usize {
        HEADER_SIZE + 8 * (u64::from_le_bytes(head[8..16].try_into().unwrap()) & 0xFF_FFFF) as usize
    }

    /// Parses the layout from its header `head` and the file's bytes from offset `base` on
    /// (`base` at most `needed_from(head)`).
    pub fn parse_from(head: &[u8], file: &'a [u8], base: usize) -> io::Result<Layout<'a>> {
        if head.len() < HEADER_SIZE || base > Layout::needed_from(head) {
            return Err(bad("its layout file is too small"));
        }
        let w0 = u64::from_le_bytes(head[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(head[8..16].try_into().unwrap());
        let num_files = (w0 & 0xFF_FFFF) as usize + 1;
        let num_shuffle = ((w0 >> 28) & 0xF) as usize;
        let num_ublocks = ((w0 >> 32) & 0x7F_FFFF) as usize;
        let num_outer = (w1 & 0xFF_FFFF) as usize;
        let num_blocks = ((w1 >> 24) & 0xFF_FFFF) as usize + 2;

        // Sections in order: header, outer-block records (8 bytes), shuffle patterns (8), file
        // records (6), u2c records (10, one per 8 logical blocks), padding to 8, block records (9).
        let shuffle_start = HEADER_SIZE + 8 * num_outer - base;
        let file_start = shuffle_start + 8 * num_shuffle;
        let u2c_start = file_start + 6 * num_files;
        let u2c_count = (num_ublocks + 8) >> 3;
        let block_start = (u2c_start + 10 * u2c_count + 7) & !7;
        let blob = file;
        if block_start + 9 * num_blocks > blob.len() {
            return Err(bad("its layout file is shorter than its header says"));
        }
        let shuffle_patterns = (0..num_shuffle)
            .map(|i| blob[shuffle_start + 8 * i..shuffle_start + 8 * i + 8].try_into().unwrap())
            .collect();
        let files = (0..num_files)
            .map(|i| {
                let r = &blob[file_start + 6 * i..file_start + 6 * i + 6];
                let mut o = [0u8; 8];
                o[..5].copy_from_slice(&r[..5]);
                FileRecord { kind: r[5], offset: u64::from_le_bytes(o) }
            })
            .collect();
        let u2c = (0..u2c_count)
            .map(|i| {
                let r = &blob[u2c_start + 10 * i..u2c_start + 10 * i + 10];
                (r[0] as u32 | (r[1] as u32) << 8 | (r[2] as u32) << 16, r[3..10].try_into().unwrap())
            })
            .collect();
        let records = &blob[block_start..block_start + 9 * num_blocks];
        Ok(Layout { num_ublocks, files, u2c, records, shuffle_patterns })
    }

    /// The size of the logical inner image: the offset recorded after the last file.
    pub fn uncompressed_size(&self) -> u64 {
        self.files.last().map_or(0, |f| f.offset)
    }

    fn ublock_count(&self) -> usize {
        self.num_ublocks + 1
    }

    /// Index of the first block record of logical block `ublock` (256 KiB units).
    fn block_index_of_ublock(&self, ublock: usize) -> io::Result<usize> {
        if ublock >= self.ublock_count() {
            return Err(bad(format!("logical block {ublock} is outside the layout")));
        }
        let (base, deltas) = self.u2c.get(ublock >> 3).ok_or_else(|| bad("the layout's block index is cut short"))?;
        Ok(if ublock & 7 == 0 { *base as usize } else { *base as usize + deltas[(ublock & 7) - 1] as usize })
    }

    /// The block record that starts exactly at logical offset `position`.
    fn find_block(&self, position: u64) -> io::Result<usize> {
        let ublock = usize::try_from(position >> 18).map_err(|_| bad("a logical offset is too large"))?;
        let first = self.block_index_of_ublock(ublock)?;
        let end = if ublock + 1 < self.ublock_count() { self.block_index_of_ublock(ublock + 1)? } else { self.block_count() };
        let start = (ublock as u64) << 18;
        let found = (first..end.min(self.block_count()))
            .find(|&i| self.block(i).is_some_and(|b| !b.run_base && !b.terminal && position == start + b.uoffset_start as u64));
        if let Some(i) = found {
            return Ok(i);
        }
        Err(bad(format!("no layout block starts at logical offset 0x{position:X}")))
    }

    /// True when shuffle pattern `idx` (1-based; 0 is none) does something.
    pub fn has_shuffle(&self, idx: u8) -> io::Result<bool> {
        if idx == 0 {
            return Ok(false);
        }
        let p = self.shuffle_patterns.get(idx as usize - 1).ok_or_else(|| bad("a layout block names a missing shuffle pattern"))?;
        Ok(p.iter().any(|&b| b != 0))
    }
}

/// One stored block: the logical range it expands to and where its bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub logical: u64,
    /// Offset in the stored inner image.
    pub stored: u64,
    pub length: u32,
    pub stored_length: u32,
    /// The first 128 KiB half's compressed length (for a span over 128 KiB).
    pub even_length: u32,
    pub even: u8,
    pub odd: u8,
    /// Shuffle pattern index (already checked: nonzero here means a pattern that does something).
    pub shuffle: u8,
    pub kde: u8,
}

/// A span in 24 bytes (a large package has millions): the logical offset; the stored offset
/// (40 bits) with the first half's compressed length minus one (17 bits) above it; the length
/// minus one (18 bits), even (3), odd (3) and shuffle (4); the stored length minus one (18 bits)
/// and the predictor mode (6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedSpan {
    logical: u64,
    stored: u64,
    a: u32,
    b: u32,
}

impl PackedSpan {
    pub fn pack(s: Span) -> io::Result<PackedSpan> {
        let ok = s.stored < 1 << 40
            && (1..=0x40000).contains(&s.length)
            && (1..=0x40000).contains(&s.stored_length)
            && (1..=0x20000).contains(&s.even_length)
            && s.even < 8
            && s.odd < 8
            && s.shuffle < 16
            && s.kde < 64;
        if !ok {
            return Err(bad("a layout block has fields out of range"));
        }
        Ok(PackedSpan {
            logical: s.logical,
            stored: s.stored | ((s.even_length - 1) as u64) << 40,
            a: (s.length - 1) | (s.even as u32) << 18 | (s.odd as u32) << 21 | (s.shuffle as u32) << 24,
            b: (s.stored_length - 1) | (s.kde as u32) << 18,
        })
    }

    pub fn get(&self) -> Span {
        Span {
            logical: self.logical,
            stored: self.stored & ((1 << 40) - 1),
            length: (self.a & 0x3FFFF) + 1,
            stored_length: (self.b & 0x3FFFF) + 1,
            even_length: (self.stored >> 40) as u32 + 1,
            even: (self.a >> 18 & 7) as u8,
            odd: (self.a >> 21 & 7) as u8,
            shuffle: (self.a >> 24 & 15) as u8,
            kde: (self.b >> 18 & 63) as u8,
        }
    }

    pub fn logical(&self) -> u64 {
        self.logical
    }

    /// The logical offset just past the span.
    pub fn end(&self) -> u64 {
        self.logical + (self.a & 0x3FFFF) as u64 + 1
    }
}

/// Distance from `previous` to `next` modulo 256 KiB; an equal pair means a whole 256 KiB.
fn delta18(next: u32, previous: u32) -> u32 {
    let d = next as i64 - previous as i64;
    (if d <= 0 { d + 0x40000 } else { d }) as u32
}

/// Walks the files in order and, for each, consumes block records until its logical range is
/// covered. A span's stored position comes from the run base that precedes it (its first stored
/// block number and offset) or, for spans that follow another directly, from the previous span's end.
pub(crate) fn build_spans(layout: &Layout) -> io::Result<Vec<PackedSpan>> {
    let mut spans = Vec::with_capacity(layout.block_count());
    let (mut prev_offset, mut prev_length, mut prev_tweak) = (0u64, 0u64, 0u64);
    let mut have_prev = false;

    for f in 0..layout.files.len().saturating_sub(1) {
        let file = layout.files[f];
        let next = layout.files[f + 1].offset;
        if next < file.offset {
            return Err(bad("its layout has a file boundary that moves backwards"));
        }
        if file.kind & 0x40 != 0 {
            continue; // continuation of the previous file
        }
        let (mut position, mut remaining) = (file.offset, next - file.offset);
        let mut index = if remaining == 0 { 0 } else { layout.find_block(position)? };
        while remaining != 0 {
            let cur = layout.block(index).ok_or_else(|| bad("its layout ends inside a file"))?;
            if cur.run_base {
                index += 1;
                continue;
            }
            if cur.terminal {
                return Err(bad("its layout ends before a file does"));
            }
            let nxt = layout.block(index + 1).ok_or_else(|| bad("a layout block has no following boundary"))?;
            let boundary = if nxt.run_base { index + 2 } else { index + 1 };
            let bnd = layout.block(boundary).filter(|b| !b.run_base).ok_or_else(|| bad("its layout has an unexpected run of records"))?;

            let stored_length = delta18(if nxt.run_base { nxt.coffset_end_mod256k } else { nxt.coffset_start_mod256k }, cur.coffset_start_mod256k);
            let logical_length = delta18(bnd.uoffset_start, cur.uoffset_start);
            if logical_length as u64 > remaining {
                return Err(bad("a layout block crosses the end of its file"));
            }
            let run = if index > 0 { layout.block(index - 1).filter(|b| b.run_base) } else { None };
            let (offset, tweak) = if let Some(run) = run {
                (((run.coffset_start256k as u64) << 18) | cur.coffset_start_mod256k as u64, run.tweak_idx_start as u64)
            } else {
                if !have_prev {
                    return Err(bad("the first layout block has no run base"));
                }
                let offset = prev_offset + prev_length;
                (offset, prev_tweak + ((offset >> 16) - (prev_offset >> 16)))
            };
            let shuffle = if layout.has_shuffle(cur.shuffle)? { cur.shuffle } else { 0 };
            spans.push(PackedSpan::pack(Span {
                logical: position,
                stored: tweak * 0x10000 + (offset & 0xFFFF),
                length: logical_length,
                stored_length,
                even_length: cur.clen_even_minus1 + 1,
                even: cur.even,
                odd: cur.odd,
                shuffle,
                kde: cur.kde,
            })?);
            (prev_offset, prev_length, prev_tweak, have_prev) = (offset, stored_length as u64, tweak, true);
            position += logical_length as u64;
            remaining -= logical_length as u64;
            index += 1;
        }
    }
    // (Files come in logical order, so the spans do; a layout where they do not is damaged.)
    if spans.windows(2).any(|w| w[0].end() > w[1].logical()) {
        return Err(bad("its layout has overlapping blocks"));
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normal(coff: u32, uoff: u32, clen_m1: u32, even: u8, odd: u8, terminal: bool) -> [u8; 9] {
        let v: u128 = coff as u128
            | (terminal as u128) << 19
            | (uoff as u128) << 20
            | (clen_m1 as u128) << 38
            | (even as u128) << 55
            | (odd as u128) << 58;
        v.to_le_bytes()[..9].try_into().unwrap()
    }

    fn run_base(coff_end: u32, tweak: u32, coff256k: u32) -> [u8; 9] {
        let v: u128 = coff_end as u128 | 1 << 18 | (tweak as u128) << 20 | (coff256k as u128) << 50;
        v.to_le_bytes()[..9].try_into().unwrap()
    }

    #[test]
    fn block_records() {
        let b = decode_block(&normal(0x1234, 0x20000, 0x1FFFF, 6, 4, false));
        assert!(!b.run_base && !b.terminal);
        assert_eq!((b.coffset_start_mod256k, b.uoffset_start, b.clen_even_minus1, b.even, b.odd), (0x1234, 0x20000, 0x1FFFF, 6, 4));
        let r = decode_block(&run_base(0x3FFFF, 0xABCDEF1, 0x3FFFFF));
        assert!(r.run_base);
        assert_eq!((r.coffset_end_mod256k, r.tweak_idx_start, r.coffset_start256k), (0x3FFFF, 0xABCDEF1, 0x3FFFFF));
    }

    /// A layout with one file of 3 x 256 KiB plus a 0x1000 tail, stored as: a run base, a raw
    /// 256 KiB block, a compressed block, a block that follows it directly, then the tail.
    fn sample() -> Vec<u8> {
        let num_files = 2; // the file, then the end record
        let num_ublocks = 4usize;
        let w0: u64 = (num_files as u64 - 1) | (num_ublocks as u64) << 32;
        let blocks: Vec<[u8; 9]> = vec![
            run_base(0, 0, 0),                     // 0: run base, stored from 0
            normal(0, 0, 0x1FFFF, 0, 0, false),    // 1: logical 0, stored 0 (raw 256K)
            normal(0, 0, 0x7FFF, 6, 4, false),     // 2: logical 256K, stored 256K, 0x10000 bytes
            normal(0x10000, 0, 0xFFF, 6, 0, false), // 3: logical 512K, stored 320K, 0x8000 bytes
            normal(0x18000, 0, 0x7FF, 0, 0, false), // 4: logical 768K, 0x1000 bytes raw
            normal(0x19000, 0x1000, 0, 0, 0, true), // 5: terminator at logical 768K + 0x1000
        ];
        let w1: u64 = ((blocks.len() as u64 - 2) << 24) | 0;
        let mut v = Vec::new();
        v.extend_from_slice(&w0.to_le_bytes());
        v.extend_from_slice(&w1.to_le_bytes());
        // files
        for off in [0u64, 3 * 0x40000 + 0x1000] {
            v.extend_from_slice(&off.to_le_bytes()[..5]);
            v.push(0);
        }
        // u2c: ublock k starts at block record k+1 (record 0 is the run base for ublock 0's search)
        let u2c_count = (num_ublocks + 8) >> 3;
        for _ in 0..u2c_count {
            v.extend_from_slice(&[0, 0, 0]);
            v.extend_from_slice(&[2, 3, 4, 5, 5, 5, 5]);
        }
        while v.len() % 8 != 0 {
            v.push(0);
        }
        for b in &blocks {
            v.extend_from_slice(b);
        }
        v
    }

    #[test]
    fn span_plan() {
        let blob = sample();
        let l = Layout::parse(&blob).unwrap();
        assert_eq!(l.uncompressed_size(), 3 * 0x40000 + 0x1000);
        let s: Vec<Span> = build_spans(&l).unwrap().iter().map(|p| p.get()).collect();
        assert_eq!(s.len(), 4);
        assert_eq!((s[0].logical, s[0].stored, s[0].length, s[0].stored_length), (0, 0, 0x40000, 0x40000));
        assert_eq!((s[1].logical, s[1].stored, s[1].length, s[1].stored_length), (0x40000, 0x40000, 0x40000, 0x10000));
        assert_eq!((s[1].even, s[1].odd, s[1].even_length), (6, 4, 0x8000));
        assert_eq!((s[2].logical, s[2].stored, s[2].stored_length), (0x80000, 0x50000, 0x8000));
        assert_eq!((s[3].logical, s[3].stored, s[3].length, s[3].stored_length), (0xC0000, 0x58000, 0x1000, 0x1000));
    }

    #[test]
    fn damaged_layouts_are_errors() {
        let good = sample();
        for cut in [0, 8, 20, good.len() - 1] {
            assert!(Layout::parse(&good[..cut]).is_err());
        }
        // Every single-byte corruption parses or fails cleanly, never panics.
        for i in 0..good.len() {
            for x in [0x01u8, 0x80, 0xFF] {
                let mut b = good.clone();
                b[i] ^= x;
                if let Ok(l) = Layout::parse(&b) {
                    let _ = build_spans(&l);
                }
            }
        }
    }
}
