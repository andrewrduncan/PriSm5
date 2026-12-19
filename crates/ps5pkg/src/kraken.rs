//! Oodle Kraken decoder, for the compressed blocks of PS5 packages (PFSC containers).
//!
//! # Origin and licence
//!
//! This is a Rust port of `KrakenDecoder.cs` from Packwright's package engine
//! (`src/Packwright.Pkg/PFS/Compression/Oodle/KrakenDecoder.cs`), Copyright (c) 2026 itsmemac,
//! GPL-3.0, <https://github.com/itsmemac/Packwright>. That file is taken in adapted form from
//! LibProsperoPKG, Copyright (C) 2026 SvenGDK, GPL-3.0-or-later,
//! <https://github.com/SvenGDK/LibProsperoPKG>, which in turn contains an index-based translation of
//! the Kraken decoder in "ooz" by Powzix, GPL-3.0, <https://github.com/powzix/ooz>. Where the C# and
//! ooz disagree, this port was checked against ooz's `kraken.cpp` (see "Deviations" below).
//!
//! This file is part of PriSm5 and is distributed under the GNU General Public License, version 3
//! or (at your option) any later version.
//!
//! # Two entry points
//!
//! * [`decode_block`] decodes one PFSC block payload. PS5 packages store Kraken data *headerless*:
//!   the Oodle block/quantum/chunk headers are stripped, and what they said is carried in the
//!   container's block-boundary table instead (a flag byte per block plus the first sub-chunk's
//!   compressed size). This is the function a package reader needs; it mirrors
//!   `KrakenDecoder.DecodeBlock` and is called the way `ProsperoCompressedPfsFile.Decompress` calls
//!   it.
//! * [`decompress`] decodes a standard, self-framed Oodle Kraken stream (the framing ooz's
//!   `Kraken_Decompress` reads: 2-byte block header, 3-byte quantum header, 3-byte chunk headers).
//!   It shares every inner routine with [`decode_block`]. A PFSC block payload is **not** such a
//!   stream; passing one to [`decompress`] fails.
//!
//! # Coverage
//!
//! Like the C#, the entropy coder supports array types 0 (raw / memcpy) and 2/4 (Huffman, both
//! code-length encodings, one- and two-half 3-stream splits). Types 1 (tANS), 3 (RLE) and
//! 5 (recursive / multi-array) are reported as `Err("... unsupported ...")`. The C# notes that the
//! level-7 PS5 blocks it was checked against use only raw and Huffman arrays.
//!
//! # Safety and speed
//!
//! No `unsafe`. Every byte read of the compressed input goes through bounds-checked helpers that
//! yield 0 past the end (the same thing the C# `At`/`ReadLE32` helpers and the bit readers do), and
//! every write is bounds-checked, so malformed or truncated input gives `Err`, never a panic or an
//! out-of-bounds access. All shifts whose amount comes from the data use `wrapping_shl` /
//! `wrapping_shr`, which mask the amount by 31 exactly as C# does for `uint`/`int` shifts, and all
//! arithmetic that C# performs unchecked uses `wrapping_*`, so behaviour is identical in debug and
//! release builds. The working buffers for the four LZ streams live in a per-thread scratch area
//! that is reused across calls (about 1.3 MiB per decoding thread at most), so a block decode does
//! no heap allocation once warmed up. The Huffman core uses ooz's 6-symbols-per-round fast path
//! (the C# only has ooz's scalar tail loop).
//!
//! # Deviations from the C#
//!
//! * `CombineScaledOffsets` follows ooz (`offs = scale * offs - (u8)extra`). The C# computes
//!   `(sbyte)extra - offs * scale`, which yields forward (positive) distances and cannot be right;
//!   Packwright's own encoder never emits scaled offsets, so the C# path was never exercised.
//! * A match offset `>= 0` is rejected, as ooz does with its unsigned compare. The C# only checks
//!   that the source does not start before the window, so a non-negative offset would copy from
//!   bytes not yet written.
//! * An excess-mode chunk must end its main bitstream at the reader seam
//!   (`EXCESS_MODE_CHECKS_MAIN_SEAM`); the C# skips that check in excess mode, against its own
//!   comment, which lets truncated blocks decode to wrong data.
//! * Overlapping match copies have byte-by-byte semantics (as the C# loop), done with
//!   `copy_within` in growing non-overlapping pieces.
//! * Seeded chunks shorter than the 8-byte seed are rejected (the C# would throw).
//! * A block larger than two 128 KiB sub-chunks is rejected by [`decode_block`].
//! * The single-split Huffman case checks that the split point lies inside the array up front; the
//!   C# rejects the same input one step later in the core loop, so results are identical.
//! * Output is written straight into `dst` (no intermediate copy). On `Err`, `dst` holds garbage.

use std::cell::RefCell;

/// Decompresses one Kraken stream `src` into `dst`, whose length is the decompressed size. Err on
/// malformed input (never panic, never read or write out of bounds).
///
/// `src` must be a self-framed Oodle Kraken stream (block headers `0x?C 0x06`, quantum headers and
/// chunk headers, as read by ooz's `Kraken_Decompress`), and must be consumed exactly. For the
/// headerless block payloads inside a PS5 PFSC container use [`decode_block`].
pub fn decompress(src: &[u8], dst: &mut [u8]) -> Result<(), String> {
    with_scratch(|s| decompress_stream(s, src, dst)).map_err(|e| format!("kraken: {e}"))
}

/// Decodes one headerless PFSC block payload into `dst` (sized to the block's exact uncompressed
/// length, at most 256 KiB). Mirrors `KrakenDecoder.DecodeBlock`.
///
/// * `flags` is the block's boundary-table flag byte (bits 48..56 of the id=3 entry). Low nibble =
///   sub-chunk 0, high nibble = sub-chunk 1: bit 0 literal model (set = sub/delta, clear = raw),
///   bit 1 newLZ (clear = a single entropy array), bit 2 restart (only meaningful for sub-chunk 1:
///   decode it as its own window with its own seed).
/// * `first_chunk_comp` is sub-chunk 0's compressed size (boundary size hint + 1). It is only
///   consulted when `dst.len()` exceeds 128 KiB, i.e. when the block has two sub-chunks.
///
/// A sub-chunk whose compressed size equals its uncompressed size is a verbatim copy. A block whose
/// whole compressed size equals its uncompressed size (a stored block) must be copied by the
/// caller; passing it here also works when it is at most 128 KiB.
pub fn decode_block(
    payload: &[u8],
    flags: u8,
    first_chunk_comp: usize,
    dst: &mut [u8],
) -> Result<(), String> {
    decode_block_impl(payload, flags, first_chunk_comp, dst).map_err(|e| format!("kraken: {e}"))
}

/// Internal result type: a static message, so the hot path never allocates on error.
type R<T> = Result<T, &'static str>;

const CHUNK_MAX: usize = 0x20000; // a single newLZ chunk decodes at most 128 KiB

/// Whether an excess-mode chunk must also end its main offset bitstream exactly where the forward
/// and backward readers meet. ooz always checks this seam (it has no excess mode), and the C#'s
/// comment says the main seam is asserted, but its code skips the check in excess mode. Without
/// it, a block missing its last bitstream bytes can decode "successfully" to wrong data. Every
/// Packwright-encoded test block passes the check. If real PS5 blocks ever fail with "bitstream
/// seam mismatch", set this to `false` to get the C#'s behaviour.
const EXCESS_MODE_CHECKS_MAIN_SEAM: bool = true;
const SEED_SIZE: usize = 8;

// Boundary flag byte bits (the on-disk id=3 entry's per-chunk markers); see `decode_block`.
const CHUNK0_SUB_LIT_BIT: u8 = 0x01; // chunk0 literal model: set = sub/delta (mode 0), clear = raw (mode 1)
const CHUNK0_NEW_LZ_BIT: u8 = 0x02; // chunk0 is newLZ; clear = bare-entropy array
const CHUNK1_SUB_LIT_BIT: u8 = 0x10; // chunk1 literal model (same encoding as chunk0)
const CHUNK1_NEW_LZ_BIT: u8 = 0x20; // chunk1 is newLZ; clear = bare-entropy array
const CHUNK1_RESTART_BIT: u8 = 0x40; // chunk1 decodes at output position 0 instead of CHUNK_MAX

// =================================================================================================
//  Per-thread scratch (the C# allocates fresh arrays per call; ooz uses one scratch block)
// =================================================================================================

#[derive(Default)]
struct Scratch {
    lit: Vec<u8>,
    cmd: Vec<u8>,
    packed_offs: Vec<u8>,
    packed_offs_extra: Vec<u8>,
    packed_litlen: Vec<u8>,
    offs: Vec<i32>,
    lens: Vec<i32>,
}

fn grow<T: Copy + Default>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

fn with_scratch<T>(f: impl FnOnce(&mut Scratch) -> R<T>) -> R<T> {
    let mut f = Some(f);
    let r = SCRATCH.try_with(|cell| match cell.try_borrow_mut() {
        Ok(mut s) => (f.take().unwrap())(&mut s),
        Err(_) => (f.take().unwrap())(&mut Scratch::default()),
    });
    match r {
        Ok(v) => v,
        // Thread-local already destroyed (decoding from a TLS destructor): use a temporary.
        Err(_) => match f.take() {
            Some(f) => f(&mut Scratch::default()),
            None => Err("internal scratch error"),
        },
    }
}

// =================================================================================================
//  Bounded byte helpers (C# `At`, `ReadLE32`, `ReadLE64`, `WriteLE32`, `WriteLE64`)
// =================================================================================================

#[inline(always)]
fn at(b: &[u8], i: isize) -> u8 {
    if i >= 0 && (i as usize) < b.len() {
        b[i as usize]
    } else {
        0
    }
}

#[inline(always)]
fn read_le16(b: &[u8], i: isize) -> u32 {
    if i >= 0 && (i as usize).saturating_add(2) <= b.len() {
        let i = i as usize;
        u16::from_le_bytes([b[i], b[i + 1]]) as u32
    } else {
        at(b, i) as u32 | (at(b, i + 1) as u32) << 8
    }
}

#[inline(always)]
fn read_le32(b: &[u8], i: isize) -> u32 {
    if i >= 0 && (i as usize).saturating_add(4) <= b.len() {
        let i = i as usize;
        u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
    } else {
        let mut r = 0u32;
        for k in 0..4 {
            r |= (at(b, i + k) as u32) << (8 * k);
        }
        r
    }
}

fn read_le64(b: &[u8], i: isize) -> u64 {
    let mut r = 0u64;
    for k in 0..8 {
        r |= (at(b, i + k) as u64) << (8 * k);
    }
    r
}

fn write_le32(b: &mut [u8], i: isize, v: u32) {
    for k in 0..4isize {
        let j = i + k;
        if j >= 0 && (j as usize) < b.len() {
            b[j as usize] = (v >> (8 * k)) as u8;
        }
    }
}

fn write_le64(b: &mut [u8], i: isize, v: u64) {
    for k in 0..8isize {
        let j = i + k;
        if j >= 0 && (j as usize) < b.len() {
            b[j as usize] = (v >> (8 * k)) as u8;
        }
    }
}

#[inline(always)]
fn bsr(x: u32) -> i32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros() as i32
    }
}

#[inline(always)]
fn bsf(x: u32) -> i32 {
    if x == 0 { 0 } else { x.trailing_zeros() as i32 }
}

#[inline(always)]
fn clz(x: u32) -> i32 {
    if x == 0 { 31 } else { x.leading_zeros() as i32 }
}

// =================================================================================================
//  Kraken_Decompress / Kraken_DecodeStep / Kraken_DecodeQuantum (self-framed streams, from ooz)
// =================================================================================================

fn decompress_stream(s: &mut Scratch, src: &[u8], dst: &mut [u8]) -> R<()> {
    let mut sp = 0usize;
    let mut offset = 0usize;
    let mut uncompressed = false;
    let mut use_checksums = false;

    while offset < dst.len() {
        // Kraken_ParseHeader, at every 256 KiB boundary.
        if offset & 0x3FFFF == 0 {
            if src.len() - sp < 2 {
                return Err("truncated block header");
            }
            let b = src[sp];
            if b & 0xF != 0xC || (b >> 4) & 3 != 0 {
                return Err("bad block header");
            }
            uncompressed = (b >> 6) & 1 != 0;
            let b1 = src[sp + 1];
            use_checksums = b1 >> 7 != 0;
            if b1 & 0x7F != 6 {
                return Err("not a Kraken stream (unsupported Oodle decoder type)");
            }
            sp += 2;
        }

        let dst_left = (dst.len() - offset).min(0x40000);

        if uncompressed {
            if src.len() - sp < dst_left {
                return Err("truncated stored block");
            }
            dst[offset..offset + dst_left].copy_from_slice(&src[sp..sp + dst_left]);
            sp += dst_left;
            offset += dst_left;
            continue;
        }

        // Kraken_ParseQuantumHeader.
        if src.len() - sp < 3 {
            return Err("truncated quantum header");
        }
        let v = (src[sp] as u32) << 16 | (src[sp + 1] as u32) << 8 | src[sp + 2] as u32;
        let size = v & 0x3FFFF;
        let comp: usize;
        if size != 0x3FFFF {
            comp = size as usize + 1;
            sp += if use_checksums { 6 } else { 3 };
            if sp > src.len() {
                return Err("truncated quantum header");
            }
        } else if v >> 18 == 1 {
            // memset quantum
            if src.len() - sp < 4 {
                return Err("truncated quantum header");
            }
            let fill = src[sp + 3];
            sp += 4;
            dst[offset..offset + dst_left].fill(fill);
            offset += dst_left;
            continue;
        } else {
            return Err("bad quantum header");
        }

        if src.len() - sp < comp {
            return Err("truncated quantum");
        }
        if comp > dst_left {
            return Err("quantum larger than its output");
        }
        // (ooz's checksum is an unimplemented stub; the checksum is skipped here too.)
        if comp == dst_left {
            dst[offset..offset + dst_left].copy_from_slice(&src[sp..sp + dst_left]);
        } else {
            let n = decode_quantum(s, src, sp, sp + comp, dst, offset, offset + dst_left)?;
            if n != comp {
                return Err("quantum size mismatch");
            }
        }
        sp += comp;
        offset += dst_left;
    }
    if sp != src.len() {
        return Err("trailing bytes after stream");
    }
    Ok(())
}

fn decode_quantum(
    s: &mut Scratch,
    src: &[u8],
    mut sp: usize,
    src_end: usize,
    dst: &mut [u8],
    mut dst_pos: usize,
    dst_end: usize,
) -> R<usize> {
    let src_in = sp;
    while dst_pos < dst_end {
        let dst_count = (dst_end - dst_pos).min(CHUNK_MAX);
        if src_end - sp < 4 {
            return Err("truncated chunk header");
        }
        let chunkhdr = (src[sp] as u32) << 16 | (src[sp + 1] as u32) << 8 | src[sp + 2] as u32;
        if chunkhdr & 0x800000 == 0 {
            // Stored as entropy without any match copying.
            let (used, written) =
                decode_bytes(src, sp, src_end, &mut dst[dst_pos..dst_pos + dst_count])?;
            if written != dst_count {
                return Err("entropy chunk size mismatch");
            }
            sp += used;
        } else {
            sp += 3;
            let src_used = (chunkhdr & 0x7FFFF) as usize;
            let mode = ((chunkhdr >> 19) & 0xF) as i32;
            if src_end - sp < src_used {
                return Err("truncated chunk");
            }
            if src_used < dst_count {
                if mode > 1 {
                    return Err("bad chunk mode");
                }
                decode_chunk(
                    s,
                    src,
                    sp,
                    sp + src_used,
                    dst,
                    dst_pos,
                    dst_count,
                    dst_pos,
                    mode,
                )?;
            } else if src_used > dst_count || mode != 0 {
                return Err("bad stored chunk");
            } else {
                dst[dst_pos..dst_pos + dst_count].copy_from_slice(&src[sp..sp + dst_count]);
            }
            sp += src_used;
        }
        dst_pos += dst_count;
    }
    Ok(sp - src_in)
}

// =================================================================================================
//  DecodeBlock / DecodeSubChunk / DecodeBareEntropyBlock (headerless PFSC blocks, from the C#)
// =================================================================================================

fn decode_block_impl(src: &[u8], flags: u8, first_chunk_comp: usize, dst: &mut [u8]) -> R<()> {
    if dst.is_empty() {
        return if src.is_empty() {
            Ok(())
        } else {
            Err("data for an empty block")
        };
    }
    if dst.len() > 2 * CHUNK_MAX {
        return Err("block larger than two sub-chunks");
    }

    // Sub-chunk geometry. The size hint carries sub-chunk 0's compressed length for every block.
    let chunk0_dst = dst.len().min(CHUNK_MAX);
    let chunk1_dst = dst.len() - chunk0_dst;
    let chunk0_comp = if chunk1_dst == 0 {
        src.len()
    } else {
        first_chunk_comp
    };
    if chunk0_comp == 0 || chunk0_comp > src.len() {
        return Err("bad first sub-chunk size");
    }
    let chunk1_comp = src.len() - chunk0_comp;
    if chunk1_dst == 0 && chunk1_comp != 0 {
        return Err("trailing data after single sub-chunk");
    }

    with_scratch(|s| {
        decode_sub_chunk(
            s,
            src,
            0,
            chunk0_comp,
            dst,
            0,
            chunk0_dst,
            flags & CHUNK0_NEW_LZ_BIT != 0,
            true,
            if flags & CHUNK0_SUB_LIT_BIT != 0 {
                0
            } else {
                1
            },
        )?;
        if chunk1_dst > 0 {
            // Sub-chunk 1 normally continues the same output window (it may back-reference
            // sub-chunk 0); the restart bit makes it its own window with its own seed.
            decode_sub_chunk(
                s,
                src,
                chunk0_comp,
                chunk1_comp,
                dst,
                chunk0_dst,
                chunk1_dst,
                flags & CHUNK1_NEW_LZ_BIT != 0,
                flags & CHUNK1_RESTART_BIT != 0,
                if flags & CHUNK1_SUB_LIT_BIT != 0 {
                    0
                } else {
                    1
                },
            )?;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_sub_chunk(
    s: &mut Scratch,
    src: &[u8],
    src_start: usize,
    src_len: usize,
    dst: &mut [u8],
    dst_start: usize,
    dst_len: usize,
    lz_enable: bool,
    restart: bool,
    literal_mode: i32,
) -> R<()> {
    if src_start + src_len > src.len() || dst_start + dst_len > dst.len() {
        return Err("sub-chunk out of range");
    }
    if src_len == dst_len {
        dst[dst_start..dst_start + dst_len].copy_from_slice(&src[src_start..src_start + src_len]);
        return Ok(());
    }
    if lz_enable {
        // "offset" = position of the chunk in its window; 0 = fresh window with an 8-byte seed.
        let offset = if restart { 0 } else { dst_start };
        decode_chunk(
            s,
            src,
            src_start,
            src_start + src_len,
            dst,
            dst_start,
            dst_len,
            offset,
            literal_mode,
        )
    } else {
        decode_bare_entropy_block(
            src,
            src_start,
            src_len,
            &mut dst[dst_start..dst_start + dst_len],
        )
    }
}

/// One bare-entropy array (raw type-0 or Huffman type-2/4) that expands to exactly `out.len()`
/// bytes and must consume its whole source span.
fn decode_bare_entropy_block(
    src: &[u8],
    src_start: usize,
    src_len: usize,
    out: &mut [u8],
) -> R<()> {
    let dst_len = out.len();
    let (n, count) = decode_bytes(src, src_start, src_start + src_len, out)?;
    if n != src_len || count != dst_len {
        return Err("entropy block size mismatch");
    }
    Ok(())
}

/// Sizes of the four decoded streams of one newLZ chunk (the streams live in `Scratch`).
struct LzTable {
    lit_stream_size: usize,
    cmd_stream_size: usize,
    offs_stream_size: usize,
    len_stream_size: usize,
}

/// Decodes one newLZ chunk covering `dst[dst_start..dst_start + dst_size]`. `offset` is the
/// chunk's distance from the start of its window (`dst_start - offset` is the oldest byte a match
/// may reach); `offset == 0` means the chunk starts with an 8-byte raw seed.
#[allow(clippy::too_many_arguments)]
fn decode_chunk(
    s: &mut Scratch,
    src: &[u8],
    sp: usize,
    src_end: usize,
    dst: &mut [u8],
    dst_start: usize,
    dst_size: usize,
    offset: usize,
    literal_mode: i32,
) -> R<()> {
    if dst_size == 0
        || dst_start + dst_size > dst.len()
        || sp > src_end
        || src_end > src.len()
        || offset > dst_start
    {
        return Err("chunk out of range");
    }
    let table = read_lz_table(s, src, sp, src_end, dst, dst_start, dst_size, offset)?;
    process_lz_runs(literal_mode, dst, dst_start, dst_size, offset, s, &table)
}

// =================================================================================================
//  Kraken_ReadLzTable (+ the seed copy, the excess framing and the two-table offset mode)
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn read_lz_table(
    s: &mut Scratch,
    src: &[u8],
    mut sp: usize,
    mut src_end: usize,
    dst: &mut [u8],
    dst_start: usize,
    dst_size: usize,
    offset: usize,
) -> R<LzTable> {
    // Seeded chunk: the first 8 output bytes are a raw COPY_64 seed.
    if offset == 0 {
        if src_end - sp < SEED_SIZE || dst_size < SEED_SIZE {
            return Err("truncated seed");
        }
        dst[dst_start..dst_start + SEED_SIZE].copy_from_slice(&src[sp..sp + SEED_SIZE]);
        sp += SEED_SIZE;
    }

    // Excess framing: the post-seed control byte's 0x80 bit (ooz rejects it; the C# decodes it).
    let mut excess_flag = false;
    let mut excess_count = 0usize;
    if sp < src_end && src[sp] & 0x80 != 0 {
        let flag = src[sp];
        sp += 1;
        if flag & 0xC0 != 0x80 {
            return Err("reserved excess flag bit set");
        }
        excess_flag = true;
        excess_count = (flag & 0x3F) as usize;
        if excess_count > 0x1F {
            if sp >= src_end {
                return Err("truncated excess byte count");
            }
            excess_count += src[sp] as usize * 0x20; // continuation byte
            sp += 1;
        }
        // The trailing excess substream lives at [src_end, src_end + excess_count).
        if excess_count > src_end - sp {
            return Err("excess substream larger than chunk");
        }
        src_end -= excess_count;
    }

    let Scratch {
        lit,
        cmd,
        packed_offs,
        packed_offs_extra,
        packed_litlen,
        offs,
        lens,
    } = s;

    // Lit stream (bounded by dst_size).
    grow(lit, dst_size);
    let (n, lit_count) = decode_bytes(src, sp, src_end, &mut lit[..dst_size])?;
    sp += n;

    // Command stream (bounded by dst_size).
    grow(cmd, dst_size);
    let (n, cmd_count) = decode_bytes(src, sp, src_end, &mut cmd[..dst_size])?;
    sp += n;

    if src_end - sp < 3 {
        return Err("truncated LZ table");
    }

    let mut offs_scaling = 0i32;
    let offs_count;
    grow(packed_offs, cmd_count);
    if src[sp] & 0x80 != 0 {
        // Distances coded with two tables.
        offs_scaling = src[sp] as i32 - 127;
        sp += 1;
        let (n, c) = decode_bytes(src, sp, src_end, &mut packed_offs[..cmd_count])?;
        offs_count = c;
        sp += n;
        if offs_scaling != 1 {
            grow(packed_offs_extra, offs_count);
            let (n, extra_count) =
                decode_bytes(src, sp, src_end, &mut packed_offs_extra[..offs_count])?;
            if extra_count != offs_count {
                return Err("offset extra stream size mismatch");
            }
            sp += n;
        }
    } else {
        let (n, c) = decode_bytes(src, sp, src_end, &mut packed_offs[..cmd_count])?;
        offs_count = c;
        sp += n;
    }

    // Packed litlen stream (bounded by dst_size / 4).
    let cap = dst_size >> 2;
    grow(packed_litlen, cap);
    let (n, len_count) = decode_bytes(src, sp, src_end, &mut packed_litlen[..cap])?;
    sp += n;

    grow(offs, offs_count);
    grow(lens, len_count);
    let extra: &[u8] = if offs_scaling != 0 && offs_scaling != 1 {
        &packed_offs_extra[..offs_count]
    } else {
        &[]
    };
    unpack_offsets(
        src,
        sp,
        src_end,
        excess_flag,
        excess_count,
        &packed_offs[..offs_count],
        offs_scaling,
        extra,
        &packed_litlen[..len_count],
        &mut offs[..offs_count],
        &mut lens[..len_count],
    )?;

    Ok(LzTable {
        lit_stream_size: lit_count,
        cmd_stream_size: cmd_count,
        offs_stream_size: offs_count,
        len_stream_size: len_count,
    })
}

// =================================================================================================
//  Kraken_UnpackOffsets (dual meet-in-the-middle bit reader, traditional + scaled offsets,
//                        in-band OR excess-substream length escapes)
// =================================================================================================

#[allow(clippy::too_many_arguments)]
fn unpack_offsets(
    src: &[u8],
    bs_begin: usize,
    bs_end: usize,
    excess_flag: bool,
    excess_count: usize,
    packed_offs: &[u8],
    offs_scaling: i32,
    packed_offs_extra: &[u8],
    packed_litlen: &[u8],
    offs_stream: &mut [i32],
    len_stream: &mut [i32],
) -> R<()> {
    let mut a = BitReader::forward(src, bs_begin, bs_end);
    let mut b = BitReader::backward(src, bs_begin, bs_end);

    let u32_len_stream_size: usize = if !excess_flag {
        if b.bits < 0x2000 {
            return Err("bad length-stream count");
        }
        let mut nn = 31 - bsr(b.bits);
        b.bitpos += nn;
        b.bits = b.bits.wrapping_shl(nn as u32);
        b.refill_b();
        nn += 1;
        let v = b.bits.wrapping_shr((32 - nn) as u32).wrapping_sub(1);
        b.bitpos += nn;
        b.bits = b.bits.wrapping_shl(nn as u32);
        b.refill_b();
        v as usize
    } else {
        packed_litlen.iter().filter(|&&v| v == 255).count()
    };
    // "max count is 128kb / 256 = 512" (the C# checks this after the offsets; same outcome).
    if u32_len_stream_size > 512 {
        return Err("too many length escapes");
    }

    if offs_scaling == 0 {
        let mut i = 0;
        while i < packed_offs.len() {
            offs_stream[i] = (a.read_distance(packed_offs[i] as u32) as i32).wrapping_neg();
            i += 1;
            if i >= packed_offs.len() {
                break;
            }
            offs_stream[i] = (b.read_distance_b(packed_offs[i] as u32) as i32).wrapping_neg();
            i += 1;
        }
    } else {
        let mut i = 0;
        while i < packed_offs.len() {
            let cmd = packed_offs[i] as u32;
            if (cmd >> 3) > 26 {
                return Err("bad scaled offset code");
            }
            let off = ((8 + (cmd & 7)) << (cmd >> 3)) | a.read_more_than_24_bits((cmd >> 3) as i32);
            offs_stream[i] = 8i32.wrapping_sub(off as i32);
            i += 1;
            if i >= packed_offs.len() {
                break;
            }
            let cmd = packed_offs[i] as u32;
            if (cmd >> 3) > 26 {
                return Err("bad scaled offset code");
            }
            let off =
                ((8 + (cmd & 7)) << (cmd >> 3)) | b.read_more_than_24_bits_b((cmd >> 3) as i32);
            offs_stream[i] = 8i32.wrapping_sub(off as i32);
            i += 1;
        }
        if offs_scaling != 1 {
            combine_scaled_offsets(offs_stream, offs_scaling, packed_offs_extra);
        }
    }

    let mut u32s = [0u32; 512];
    let u32s = &mut u32s[..u32_len_stream_size];
    if excess_flag {
        // The length-escape values live in a SEPARATE dual bitstream over the trailing excess
        // substream [bs_end, bs_end + excess_count), read with the same fwd/bwd alternation.
        let mut ea = BitReader::forward(src, bs_end, bs_end + excess_count);
        let mut eb = BitReader::backward(src, bs_end, bs_end + excess_count);
        read_length_pairs(&mut ea, &mut eb, u32s)?;
        // The excess seam is allowed to differ.
    } else {
        read_length_pairs(&mut a, &mut b, u32s)?;
    }

    let a_seam = a.p - ((24 - a.bitpos as isize) >> 3);
    let b_seam = b.p + ((24 - b.bitpos as isize) >> 3);
    if a_seam != b_seam && (EXCESS_MODE_CHECKS_MAIN_SEAM || !excess_flag) {
        return Err("bitstream seam mismatch");
    }

    let mut u = 0usize;
    for (out, &p) in len_stream.iter_mut().zip(packed_litlen) {
        let mut v = p as u32;
        if v == 255 {
            if u >= u32s.len() {
                return Err("length escape stream exhausted");
            }
            v = u32s[u].wrapping_add(255);
            u += 1;
        }
        *out = (v as i32).wrapping_add(3);
    }
    if u != u32s.len() {
        return Err("unused length escapes");
    }
    Ok(())
}

fn read_length_pairs(a: &mut BitReader, b: &mut BitReader, out: &mut [u32]) -> R<()> {
    let mut i = 0;
    while i + 1 < out.len() {
        out[i] = a.read_length()?;
        out[i + 1] = b.read_length_b()?;
        i += 2;
    }
    if i < out.len() {
        out[i] = a.read_length()?;
    }
    Ok(())
}

/// ooz `CombineScaledOffsetArrays`: `offs = scale * offs - low_bits` (see module docs).
fn combine_scaled_offsets(offs: &mut [i32], scale: i32, extra: &[u8]) {
    for (o, &e) in offs.iter_mut().zip(extra) {
        *o = scale.wrapping_mul(*o).wrapping_sub(e as i32);
    }
}

// =================================================================================================
//  Kraken_DecodeBytes (dispatcher): returns (src bytes used, decoded size)
// =================================================================================================

/// Decodes one entropy array starting at `src[sp]` (not reading past `src_end`) into `out`, whose
/// length is the output cap.
fn decode_bytes(src: &[u8], mut sp: usize, src_end: usize, out: &mut [u8]) -> R<(usize, usize)> {
    let output_cap = out.len();
    let src_org = sp;
    if src_end > src.len() || sp > src_end || src_end - sp < 2 {
        return Err("truncated entropy array");
    }

    let chunk_type = (src[sp] >> 4) & 0x7;
    if chunk_type == 0 {
        let src_size;
        if src[sp] >= 0x80 {
            // memcpy-short, 12-bit length
            src_size = ((src[sp] as usize) << 8 | src[sp + 1] as usize) & 0xFFF;
            sp += 2;
        } else {
            if src_end - sp < 3 {
                return Err("truncated entropy array");
            }
            src_size =
                (src[sp] as usize) << 16 | (src[sp + 1] as usize) << 8 | src[sp + 2] as usize;
            if src_size & !0x3FFFF != 0 {
                return Err("reserved raw-array size bits set");
            }
            sp += 3;
        }
        if src_size > output_cap || src_end - sp < src_size {
            return Err("raw array too large");
        }
        out[..src_size].copy_from_slice(&src[sp..sp + src_size]);
        return Ok((sp + src_size - src_org, src_size));
    }

    // Entropy modes: the first bytes carry src_size + dst_size.
    let src_size: usize;
    let dst_size: usize;
    if src[sp] >= 0x80 {
        if src_end - sp < 3 {
            return Err("truncated entropy array");
        }
        let bits = (src[sp] as u32) << 16 | (src[sp + 1] as u32) << 8 | src[sp + 2] as u32;
        src_size = (bits & 0x3FF) as usize;
        dst_size = src_size + ((bits >> 10) & 0x3FF) as usize + 1;
        sp += 3;
    } else {
        if src_end - sp < 5 {
            return Err("truncated entropy array");
        }
        let bits = (src[sp + 1] as u32) << 24
            | (src[sp + 2] as u32) << 16
            | (src[sp + 3] as u32) << 8
            | src[sp + 4] as u32;
        src_size = (bits & 0x3FFFF) as usize;
        dst_size = ((((bits >> 18) | (src[sp] as u32) << 14) & 0x3FFFF) + 1) as usize;
        if src_size >= dst_size {
            return Err("entropy array does not compress");
        }
        sp += 5;
    }
    if src_end - sp < src_size || dst_size > output_cap {
        return Err("entropy array too large");
    }

    let used = match chunk_type {
        2 | 4 => decode_bytes_type12(
            src,
            sp,
            src_size,
            &mut out[..dst_size],
            (chunk_type >> 1) as i32,
        )?,
        1 => return Err("unsupported entropy array type 1 (tANS)"),
        3 => return Err("unsupported entropy array type 3 (RLE)"),
        5 => return Err("unsupported entropy array type 5 (recursive/multi-array)"),
        _ => return Err("invalid entropy array type"),
    };
    if used != src_size {
        return Err("entropy array size mismatch");
    }
    Ok((sp + src_size - src_org, dst_size))
}

// =================================================================================================
//  Huffman: Kraken_DecodeBytes_Type12 + code-length readers + LUT + 3-stream core
// =================================================================================================

const CODE_PREFIX_ORG: [u32; 12] = [
    0x0, 0x0, 0x2, 0x6, 0xE, 0x1E, 0x3E, 0x7E, 0xFE, 0x1FE, 0x2FE, 0x3FE,
];

fn decode_bytes_type12(
    src: &[u8],
    src_start: usize,
    src_size: usize,
    output: &mut [u8],
    typ: i32,
) -> R<usize> {
    let output_size = output.len();
    let src_end = src_start + src_size;
    let mut bits = BitReader::forward(src, src_start, src_end);

    let mut code_prefix = CODE_PREFIX_ORG;
    let mut syms = [0u8; 1280];

    let num_syms = if bits.read_bit_no_refill() == 0 {
        huff_read_code_lengths_old(&mut bits, &mut syms, &mut code_prefix)?
    } else if bits.read_bit_no_refill() == 0 {
        huff_read_code_lengths_new(&mut bits, &mut syms, &mut code_prefix)?
    } else {
        return Err("bad Huffman code-length mode");
    };
    if num_syms < 1 {
        return Err("no Huffman symbols");
    }

    let sp = bits.p - ((24 - bits.bitpos) / 8) as isize;

    if num_syms == 1 {
        // A single-symbol array carries no payload streams: the whole array is the header.
        output.fill(syms[0]);
        return Ok(src_size);
    }

    let mut lut = NewHuffLut {
        bits2len: [0; 2048],
        bits2sym: [0; 2048],
    };
    huff_make_lut(&CODE_PREFIX_ORG, &code_prefix, &mut lut, &syms)?;
    let mut rev = NewHuffLut {
        bits2len: [0; 2048],
        bits2sym: [0; 2048],
    };
    reverse_bits_array_2048(&lut.bits2len, &mut rev.bits2len);
    reverse_bits_array_2048(&lut.bits2sym, &mut rev.bits2sym);

    let src_end = src_end as isize;
    if typ == 1 {
        if sp + 3 > src_end {
            return Err("truncated Huffman streams");
        }
        let split_mid = read_le16(src, sp) as isize;
        let sp = sp + 2;
        if split_mid > src_end - sp {
            return Err("bad Huffman split");
        }
        let hr = HuffReader {
            out_off: 0,
            out_end: output_size,
            src: sp,
            src_end,
            src_mid: sp + split_mid,
            src_mid_org: sp + split_mid,
        };
        decode_bytes_core(&hr, src, output, &rev)?;
    } else {
        if sp + 6 > src_end {
            return Err("truncated Huffman streams");
        }
        let half_out = (output_size + 1) >> 1;
        let split_mid = (read_le32(src, sp) & 0xFFFFFF) as isize;
        let sp = sp + 3;
        if split_mid > src_end - sp {
            return Err("bad Huffman split");
        }
        let src_mid = sp + split_mid;
        let split_left = read_le16(src, sp) as isize;
        let sp = sp + 2;
        if src_mid - sp < split_left + 2 || src_end - src_mid < 3 {
            return Err("bad Huffman split");
        }
        let split_right = read_le16(src, src_mid) as isize;
        if src_end - (src_mid + 2) < split_right + 2 {
            return Err("bad Huffman split");
        }
        let hr1 = HuffReader {
            out_off: 0,
            out_end: half_out,
            src: sp,
            src_end: src_mid,
            src_mid: sp + split_left,
            src_mid_org: sp + split_left,
        };
        decode_bytes_core(&hr1, src, output, &rev)?;
        let hr2 = HuffReader {
            out_off: half_out,
            out_end: output_size,
            src: src_mid + 2,
            src_end,
            src_mid: src_mid + 2 + split_right,
            src_mid_org: src_mid + 2 + split_right,
        };
        decode_bytes_core(&hr2, src, output, &rev)?;
    }
    Ok(src_size)
}

struct NewHuffLut {
    bits2len: [u8; 2048],
    bits2sym: [u8; 2048],
}

fn huff_make_lut(
    prefix_org: &[u32; 12],
    prefix_cur: &[u32; 12],
    lut: &mut NewHuffLut,
    syms: &[u8; 1280],
) -> R<()> {
    let mut currslot = 0usize;
    for i in 1..11usize {
        let start = prefix_org[i] as usize;
        let count = prefix_cur[i].wrapping_sub(prefix_org[i]) as usize;
        if count != 0 {
            let stepsize = 1usize << (11 - i);
            let num_to_set = count << (11 - i);
            if currslot + num_to_set > 2048 || start + count > syms.len() {
                return Err("bad Huffman code lengths");
            }
            lut.bits2len[currslot..currslot + num_to_set].fill(i as u8);
            for (j, chunk) in lut.bits2sym[currslot..currslot + num_to_set]
                .chunks_exact_mut(stepsize)
                .enumerate()
            {
                chunk.fill(syms[start + j]);
            }
            currslot += num_to_set;
        }
    }
    let n11 = prefix_cur[11].wrapping_sub(prefix_org[11]) as usize;
    if n11 != 0 {
        let start = prefix_org[11] as usize;
        if currslot + n11 > 2048 || start + n11 > syms.len() {
            return Err("bad Huffman code lengths");
        }
        lut.bits2len[currslot..currslot + n11].fill(11);
        lut.bits2sym[currslot..currslot + n11].copy_from_slice(&syms[start..start + n11]);
        currslot += n11;
    }
    if currslot == 2048 {
        Ok(())
    } else {
        Err("incomplete Huffman code")
    }
}

/// 11-bit index reversal table, built at compile time.
const REV11: [u16; 2048] = {
    let mut t = [0u16; 2048];
    let mut i = 0;
    while i < 2048 {
        let mut v = i;
        let mut r = 0;
        let mut k = 0;
        while k < 11 {
            r = (r << 1) | (v & 1);
            v >>= 1;
            k += 1;
        }
        t[i] = r as u16;
        i += 1;
    }
    t
};

/// `output[i] = input[reverse_low_11_bits(i)]`: converts the MSB-first LUT into the LSB-first form
/// the 3-stream core reads (ooz does this with SSE shuffles).
fn reverse_bits_array_2048(input: &[u8; 2048], output: &mut [u8; 2048]) {
    for (o, &j) in output.iter_mut().zip(REV11.iter()) {
        *o = input[j as usize];
    }
}

fn huff_read_code_lengths_old(
    bits: &mut BitReader,
    syms: &mut [u8; 1280],
    code_prefix: &mut [u32; 12],
) -> R<i32> {
    if bits.read_bit_no_refill() != 0 {
        let mut sym: i32 = 0;
        let mut num_symbols: i32 = 0;
        let mut avg_bits_x4: i32 = 32;
        let forced_bits = bits.read_bits_no_refill(2) as i32;
        let thres = 1u32 << (31 - (20u32 >> forced_bits));
        let mut skip = bits.read_bit() != 0;

        loop {
            if !skip {
                // Run of zeros.
                if bits.bits & 0xFF00_0000 == 0 {
                    return Err("bad Huffman gamma code");
                }
                let nb = 2 * (clz(bits.bits) + 1);
                sym = sym.wrapping_add(bits.read_bits_no_refill(nb) as i32 - 2 + 1);
                if sym >= 256 {
                    break;
                }
            }
            skip = false;

            bits.refill();
            // Gamma value for the number of symbols.
            if bits.bits & 0xFF00_0000 == 0 {
                return Err("bad Huffman gamma code");
            }
            let nb = 2 * (clz(bits.bits) + 1);
            let mut n = bits.read_bits_no_refill(nb) as i32 - 2 + 1;
            if sym + n > 256 {
                return Err("Huffman symbol overflow");
            }
            bits.refill();
            num_symbols += n;
            loop {
                if bits.bits < thres {
                    return Err("Huffman gamma value too big");
                }
                let lz = clz(bits.bits);
                let v = (bits.read_bits_no_refill(lz + forced_bits + 1) as i32)
                    .wrapping_add((lz - 1).wrapping_shl(forced_bits as u32));
                let codelen = (-(v & 1) ^ (v >> 1)).wrapping_add((avg_bits_x4 + 2) >> 2);
                if !(1..=11).contains(&codelen) {
                    return Err("bad Huffman code length");
                }
                avg_bits_x4 = codelen + ((3 * avg_bits_x4 + 2) >> 2);
                bits.refill();
                put_sym(syms, code_prefix, codelen as usize, sym as u8)?;
                sym += 1;
                n -= 1;
                if n == 0 {
                    break;
                }
            }
            if sym == 256 {
                break;
            }
        }
        if sym == 256 && num_symbols >= 2 {
            Ok(num_symbols)
        } else {
            Err("bad Huffman symbol set")
        }
    } else {
        // Sparse symbol encoding.
        let num_symbols = bits.read_bits_no_refill(8) as i32;
        if num_symbols == 0 {
            return Err("no Huffman symbols");
        }
        if num_symbols == 1 {
            syms[0] = bits.read_bits_no_refill(8) as u8;
        } else {
            let codelen_bits = bits.read_bits_no_refill(3) as i32;
            if codelen_bits > 4 {
                return Err("bad Huffman code-length width");
            }
            for _ in 0..num_symbols {
                bits.refill();
                let sym = bits.read_bits_no_refill(8) as u8;
                let codelen = bits.read_bits_no_refill_zero(codelen_bits) as usize + 1;
                if codelen > 11 {
                    return Err("bad Huffman code length");
                }
                put_sym(syms, code_prefix, codelen, sym)?;
            }
        }
        Ok(num_symbols)
    }
}

/// `syms[code_prefix[codelen]++] = sym`, bounds-checked.
#[inline(always)]
fn put_sym(syms: &mut [u8; 1280], code_prefix: &mut [u32; 12], codelen: usize, sym: u8) -> R<()> {
    let slot = code_prefix
        .get_mut(codelen)
        .ok_or("bad Huffman code length")?;
    let dst = syms
        .get_mut(*slot as usize)
        .ok_or("Huffman symbol table overflow")?;
    *dst = sym;
    *slot += 1;
    Ok(())
}

fn huff_read_code_lengths_new(
    bits: &mut BitReader,
    syms: &mut [u8; 1280],
    code_prefix: &mut [u32; 12],
) -> R<i32> {
    let forced_bits = bits.read_bits_no_refill(2) as i32;
    let num_symbols = bits.read_bits_no_refill(8) as i32 + 1;
    let fluff = bits.read_fluff(num_symbols);

    let mut code_len = [0u8; 512 + 16];
    let mut br2 = BitReader2 {
        bitpos: (bits.bitpos - 24) & 7,
        p_end: bits.bound,
        p: bits.p - ((24 - bits.bitpos + 7) >> 3) as isize,
    };

    let total = (num_symbols + fluff) as usize;
    if total + 16 > code_len.len() {
        return Err("bad Huffman symbol count");
    }
    decode_golomb_rice_lengths(bits.buf, &mut code_len, total, &mut br2)?;
    code_len[total..total + 16].fill(0);
    decode_golomb_rice_bits(
        bits.buf,
        &mut code_len,
        num_symbols as usize,
        forced_bits,
        &mut br2,
    )?;

    // Reset the bit decoder onto br2's position.
    bits.bitpos = 24;
    bits.p = br2.p;
    bits.bits = 0;
    bits.refill();
    bits.bits = bits.bits.wrapping_shl(br2.bitpos as u32);
    bits.bitpos += br2.bitpos;

    let mut running_sum: u32 = 0x1e;
    for c in code_len.iter_mut().take(num_symbols as usize) {
        let v = *c as i32;
        let v = -(v & 1) ^ (v >> 1);
        let cl = v.wrapping_add((running_sum >> 2) as i32).wrapping_add(1);
        if !(1..=11).contains(&cl) {
            return Err("bad Huffman code length");
        }
        *c = cl as u8;
        running_sum = running_sum.wrapping_add(v as u32);
    }

    let mut range = [HuffRange { symbol: 0, num: 0 }; 128];
    let ranges = huff_convert_to_ranges(
        &mut range,
        num_symbols,
        fluff,
        &code_len,
        num_symbols as usize,
        bits,
    )?;

    let mut cp = 0usize;
    for r in &range[..ranges] {
        for sym in r.symbol..r.symbol + r.num {
            let cl = *code_len.get(cp).ok_or("bad Huffman ranges")? as usize;
            cp += 1;
            put_sym(syms, code_prefix, cl, sym as u8)?;
        }
    }
    Ok(num_symbols)
}

#[derive(Clone, Copy)]
struct HuffRange {
    symbol: i32,
    num: i32,
}

fn huff_convert_to_ranges(
    range: &mut [HuffRange; 128],
    num_symbols: i32,
    p: i32,
    symlen: &[u8],
    mut symlen_off: usize,
    bits: &mut BitReader,
) -> R<usize> {
    let num_ranges = (p >> 1) as usize;
    let mut sym_idx: i32 = 0;
    if num_ranges >= range.len() {
        return Err("too many Huffman ranges");
    }
    let sl = |i: usize| -> R<i32> { symlen.get(i).map(|&v| v as i32).ok_or("bad Huffman ranges") };

    // Start with space?
    if p & 1 != 0 {
        bits.refill();
        let v = sl(symlen_off)?;
        symlen_off += 1;
        if v >= 8 {
            return Err("bad Huffman range");
        }
        sym_idx = bits.read_bits_no_refill(v + 1) as i32 + (1 << (v + 1)) - 1;
    }
    let mut syms_used: i32 = 0;

    for r in range.iter_mut().take(num_ranges) {
        bits.refill();
        let v = sl(symlen_off)?;
        if v >= 9 {
            return Err("bad Huffman range");
        }
        let num = bits.read_bits_no_refill_zero(v) as i32 + (1 << v);
        let v = sl(symlen_off + 1)?;
        if v >= 8 {
            return Err("bad Huffman range");
        }
        let space = bits.read_bits_no_refill(v + 1) as i32 + (1 << (v + 1)) - 1;
        r.symbol = sym_idx;
        r.num = num;
        syms_used += num;
        sym_idx += num + space;
        symlen_off += 2;
    }

    if sym_idx >= 256 || syms_used >= num_symbols || sym_idx + num_symbols - syms_used > 256 {
        return Err("bad Huffman ranges");
    }
    range[num_ranges] = HuffRange {
        symbol: sym_idx,
        num: num_symbols - syms_used,
    };
    Ok(num_ranges + 1)
}

/// The three-stream Huffman reader state (positions are indices into the compressed buffer).
struct HuffReader {
    out_off: usize,
    out_end: usize,
    src: isize,
    src_end: isize,
    src_mid: isize,
    src_mid_org: isize,
}

/// 3-stream Huffman core: stream 1 forward from `src`, stream 2 backward from `src_end`, stream 3
/// forward from `src_mid`. ooz's 6-symbol fast loop, then the scalar tail the C# ports.
fn decode_bytes_core(hr: &HuffReader, buf: &[u8], outp: &mut [u8], lut: &NewHuffLut) -> R<()> {
    let b2len = &lut.bits2len;
    let b2sym = &lut.bits2sym;

    let mut src = hr.src;
    let mut src_bits: u32 = 0;
    let mut src_bitpos: i32 = 0;
    let mut src_mid = hr.src_mid;
    let mut src_mid_bits: u32 = 0;
    let mut src_mid_bitpos: i32 = 0;
    let mut src_end = hr.src_end;
    let mut src_end_bits: u32 = 0;
    let mut src_end_bitpos: i32 = 0;

    let mut dst = hr.out_off;
    let dst_end = hr.out_end;

    if dst_end > outp.len() || dst > dst_end || src < 0 || hr.src_end as usize > buf.len() {
        return Err("Huffman stream out of range");
    }
    if src > src_mid {
        return Err("bad Huffman stream split");
    }

    // Fast path (ooz): six symbols per round, refilling each stream with one 32-bit load.
    // Bounds: the loop runs only while src <= src_mid <= src_end' (src_end' = src_end - 4), so the
    // three 4-byte loads at src, src_mid and src_end' stay inside [hr.src, hr.src_end), and
    // dst + 6 <= dst_end. read_le32 is bounds-checked regardless.
    if hr.src_end - src_mid >= 4 && dst_end - dst >= 6 {
        let fast_end = dst_end - 5;
        src_end -= 4;
        while dst < fast_end && src <= src_mid && src_mid <= src_end {
            src_bits |= read_le32(buf, src).wrapping_shl(src_bitpos as u32);
            src += ((31 - src_bitpos) >> 3) as isize;

            src_end_bits |= read_le32(buf, src_end)
                .swap_bytes()
                .wrapping_shl(src_end_bitpos as u32);
            src_end -= ((31 - src_end_bitpos) >> 3) as isize;

            src_mid_bits |= read_le32(buf, src_mid).wrapping_shl(src_mid_bitpos as u32);
            src_mid += ((31 - src_mid_bitpos) >> 3) as isize;

            src_bitpos |= 0x18;
            src_end_bitpos |= 0x18;
            src_mid_bitpos |= 0x18;

            let o = &mut outp[dst..dst + 6];

            let k = (src_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_bits = src_bits.wrapping_shr(n as u32);
            src_bitpos -= n;
            o[0] = b2sym[k];

            let k = (src_end_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_end_bits = src_end_bits.wrapping_shr(n as u32);
            src_end_bitpos -= n;
            o[1] = b2sym[k];

            let k = (src_mid_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_mid_bits = src_mid_bits.wrapping_shr(n as u32);
            src_mid_bitpos -= n;
            o[2] = b2sym[k];

            let k = (src_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_bits = src_bits.wrapping_shr(n as u32);
            src_bitpos -= n;
            o[3] = b2sym[k];

            let k = (src_end_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_end_bits = src_end_bits.wrapping_shr(n as u32);
            src_end_bitpos -= n;
            o[4] = b2sym[k];

            let k = (src_mid_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            src_mid_bits = src_mid_bits.wrapping_shr(n as u32);
            src_mid_bitpos -= n;
            o[5] = b2sym[k];

            dst += 6;
        }

        // Hand whole unread bytes back to each stream.
        src -= (src_bitpos >> 3) as isize;
        src_bitpos &= 7;
        src_end += 4 + (src_end_bitpos >> 3) as isize;
        src_end_bitpos &= 7;
        src_mid -= (src_mid_bitpos >> 3) as isize;
        src_mid_bitpos &= 7;
        // The kept bits must be exactly the low `bitpos` bits (the rest were handed back).
        src_bits &= (1u32 << src_bitpos) - 1;
        src_end_bits &= (1u32 << src_end_bitpos) - 1;
        src_mid_bits &= (1u32 << src_mid_bitpos) - 1;
    }

    // Scalar tail (the C# DecodeBytesCore loop).
    loop {
        if dst >= dst_end {
            break;
        }

        if src_mid - src <= 1 {
            if src_mid - src == 1 {
                src_bits |= (at(buf, src) as u32).wrapping_shl(src_bitpos as u32);
            }
        } else {
            src_bits |= read_le16(buf, src).wrapping_shl(src_bitpos as u32);
        }
        let k = (src_bits & 0x7FF) as usize;
        let n = b2len[k] as i32;
        src_bitpos -= n;
        src_bits = src_bits.wrapping_shr(n as u32);
        outp[dst] = b2sym[k];
        dst += 1;
        src += ((7 - src_bitpos) >> 3) as isize;
        src_bitpos &= 7;

        if dst < dst_end {
            if src_end - src_mid <= 1 {
                if src_end - src_mid == 1 {
                    let byte = at(buf, src_mid) as u32;
                    src_end_bits |= byte.wrapping_shl(src_end_bitpos as u32);
                    src_mid_bits |= byte.wrapping_shl(src_mid_bitpos as u32);
                }
            } else {
                let vv = read_le16(buf, src_end - 2);
                src_end_bits |=
                    (((vv >> 8) | (vv << 8)) & 0xFFFF).wrapping_shl(src_end_bitpos as u32);
                src_mid_bits |= read_le16(buf, src_mid).wrapping_shl(src_mid_bitpos as u32);
            }
            let k = (src_end_bits & 0x7FF) as usize;
            let n = b2len[k] as i32;
            outp[dst] = b2sym[k];
            dst += 1;
            src_end_bitpos -= n;
            src_end_bits = src_end_bits.wrapping_shr(n as u32);
            src_end -= ((7 - src_end_bitpos) >> 3) as isize;
            src_end_bitpos &= 7;
            if dst < dst_end {
                let k = (src_mid_bits & 0x7FF) as usize;
                let n = b2len[k] as i32;
                outp[dst] = b2sym[k];
                dst += 1;
                src_mid_bitpos -= n;
                src_mid_bits = src_mid_bits.wrapping_shr(n as u32);
                src_mid += ((7 - src_mid_bitpos) >> 3) as isize;
                src_mid_bitpos &= 7;
            }
        }
        if src > src_mid || src_mid > src_end {
            return Err("Huffman streams overran");
        }
    }
    if src != hr.src_mid_org || src_end != src_mid {
        return Err("Huffman streams did not meet");
    }
    Ok(())
}

// =================================================================================================
//  Golomb-Rice length / bit decode (new-style Huffman code lengths)
// =================================================================================================

struct BitReader2 {
    p: isize,
    p_end: isize,
    bitpos: i32,
}

fn decode_golomb_rice_lengths(
    buf: &[u8],
    dst: &mut [u8],
    size: usize,
    br: &mut BitReader2,
) -> R<()> {
    let mut p = br.p;
    let p_end = br.p_end;
    let mut dst_pos = 0usize;
    let dst_end = size;
    if p >= p_end {
        return Err("truncated Golomb-Rice lengths");
    }

    let mut count: i32 = -br.bitpos;
    let mut v = (at(buf, p) as u32) & (255u32 >> (br.bitpos as u32 & 31));
    p += 1;
    loop {
        if v == 0 {
            count += 8;
        } else {
            let x = RICE_VAL[v as usize];
            let lo = (count as u32).wrapping_add(x & 0x0F0F_0F0F);
            write_le32(dst, dst_pos as isize, lo);
            write_le32(dst, dst_pos as isize + 4, (x >> 4) & 0x0F0F_0F0F);
            dst_pos += RICE_LEN[v as usize] as usize;
            if dst_pos >= dst_end {
                break;
            }
            count = (x >> 28) as i32;
        }
        if p >= p_end {
            return Err("truncated Golomb-Rice lengths");
        }
        v = at(buf, p) as u32;
        p += 1;
    }
    // Went too far: step back.
    if dst_pos > dst_end {
        let mut nn = dst_pos - dst_end;
        while nn != 0 {
            v &= v.wrapping_sub(1);
            nn -= 1;
        }
    }
    // Step back if the byte is not finished.
    let mut bitpos = 0;
    if v & 1 == 0 {
        p -= 1;
        let q = bsf(v);
        bitpos = 8 - q;
    }
    br.p = p;
    br.bitpos = bitpos;
    Ok(())
}

fn decode_golomb_rice_bits(
    buf: &[u8],
    dst: &mut [u8],
    size: usize,
    bitcount: i32,
    br: &mut BitReader2,
) -> R<()> {
    if bitcount == 0 {
        return Ok(());
    }
    let mut dst_pos = 0usize;
    let dst_end = size;
    let mut p = br.p;
    let bitpos = br.bitpos;

    let bits_required = bitpos as i64 + bitcount as i64 * size as i64;
    let bytes_required = (bits_required + 7) >> 3;
    if bytes_required > (br.p_end - p) as i64 {
        return Err("truncated Golomb-Rice bits");
    }
    br.p = p + (bits_required >> 3) as isize;
    br.bitpos = (bits_required & 7) as i32;

    let bak = read_le64(dst, dst_end as isize);
    let sh = |base: i32| (base - bitpos) as u32;

    match bitcount {
        1 => loop {
            let mut bits = (read_le32(buf, p).swap_bytes().wrapping_shr(sh(24)) as u8) as u64;
            p += 1;
            bits = (bits | (bits << 28)) & 0xF_0000_000F;
            bits = (bits | (bits << 14)) & 0x3_0003_0003_0003;
            bits = (bits | (bits << 7)) & 0x0101_0101_0101_0101;
            let cur = read_le64(dst, dst_pos as isize);
            write_le64(
                dst,
                dst_pos as isize,
                cur.wrapping_mul(2).wrapping_add(bits.swap_bytes()),
            );
            dst_pos += 8;
            if dst_pos >= dst_end {
                break;
            }
        },
        2 => loop {
            let mut bits = (read_le32(buf, p).swap_bytes().wrapping_shr(sh(16)) as u16) as u64;
            p += 2;
            bits = (bits | (bits << 24)) & 0xFF_0000_00FF;
            bits = (bits | (bits << 12)) & 0xF_000F_000F_000F;
            bits = (bits | (bits << 6)) & 0x0303_0303_0303_0303;
            let cur = read_le64(dst, dst_pos as isize);
            write_le64(
                dst,
                dst_pos as isize,
                cur.wrapping_mul(4).wrapping_add(bits.swap_bytes()),
            );
            dst_pos += 8;
            if dst_pos >= dst_end {
                break;
            }
        },
        _ => loop {
            // bitcount == 3 (forced bits are a 2-bit field, so 1..=3 here)
            let mut bits = (read_le32(buf, p).swap_bytes().wrapping_shr(sh(8)) & 0xFF_FFFF) as u64;
            p += 3;
            bits = (bits | (bits << 20)) & 0xFFF_0000_0FFF;
            bits = (bits | (bits << 10)) & 0x3F_003F_003F_003F;
            bits = (bits | (bits << 5)) & 0x0707_0707_0707_0707;
            let cur = read_le64(dst, dst_pos as isize);
            write_le64(
                dst,
                dst_pos as isize,
                cur.wrapping_mul(8).wrapping_add(bits.swap_bytes()),
            );
            dst_pos += 8;
            if dst_pos >= dst_end {
                break;
            }
        },
    }
    write_le64(dst, dst_end as isize, bak);
    Ok(())
}

// =================================================================================================
//  Kraken_ProcessLzRuns (Type1 = raw literals, Type0 = sub/delta literals)
// =================================================================================================

fn process_lz_runs(
    mode: i32,
    dst: &mut [u8],
    dst_start: usize,
    dst_size: usize,
    offset: usize,
    s: &Scratch,
    t: &LzTable,
) -> R<()> {
    let dst_end = dst_start + dst_size;
    let start = dst_start + if offset == 0 { SEED_SIZE } else { 0 };
    let window_start = dst_start - offset; // dst_start = dst - offset
    if start > dst_end {
        return Err("chunk shorter than its seed");
    }
    let streams = LzStreams {
        lit: &s.lit[..t.lit_stream_size],
        cmd: &s.cmd[..t.cmd_stream_size],
        offs: &s.offs[..t.offs_stream_size],
        lens: &s.lens[..t.len_stream_size],
    };
    match mode {
        1 => process_lz_runs_impl::<false>(&streams, dst, start, dst_end, window_start),
        0 => process_lz_runs_impl::<true>(&streams, dst, start, dst_end, window_start),
        _ => Err("bad literal mode"),
    }
}

struct LzStreams<'a> {
    lit: &'a [u8],
    cmd: &'a [u8],
    offs: &'a [i32],
    lens: &'a [i32],
}

/// `ProcessLzRunsType1` (`DELTA == false`) and `ProcessLzRunsType0` (`DELTA == true`). In the
/// delta model each literal is added to the byte at the last match offset behind it.
fn process_lz_runs_impl<const DELTA: bool>(
    st: &LzStreams,
    dst: &mut [u8],
    mut dst_pos: usize,
    dst_end: usize,
    window_start: usize,
) -> R<()> {
    let (lit, lens, offs) = (st.lit, st.lens, st.offs);
    let (mut len_pos, mut lit_pos, mut offs_pos) = (0usize, 0usize, 0usize);

    let mut recent = [0i32, 0, 0, -8, -8, -8, 0];
    let mut last_offset: i32 = -8;

    for &f in st.cmd {
        let f = f as u32;
        let mut litlen = (f & 3) as usize;
        let offs_index = (f >> 6) as usize;
        let matchlen = (f >> 2) & 0xF;

        if litlen == 3 {
            let v = *lens.get(len_pos).ok_or("length stream exhausted")?;
            len_pos += 1;
            litlen = v as u32 as usize;
        }
        recent[6] = offs.get(offs_pos).copied().unwrap_or(0);

        if litlen != 0 {
            if litlen > lit.len() - lit_pos || litlen > dst_end - dst_pos {
                return Err("literal run out of range");
            }
            if DELTA {
                copy_delta_literals(
                    dst,
                    dst_pos,
                    &lit[lit_pos..lit_pos + litlen],
                    last_offset,
                    window_start,
                )?;
            } else {
                dst[dst_pos..dst_pos + litlen].copy_from_slice(&lit[lit_pos..lit_pos + litlen]);
            }
            dst_pos += litlen;
            lit_pos += litlen;
        }

        let offset = recent[offs_index + 3];
        recent[offs_index + 3] = recent[offs_index + 2];
        recent[offs_index + 2] = recent[offs_index + 1];
        recent[offs_index + 1] = recent[offs_index];
        recent[3] = offset;
        last_offset = offset;

        offs_pos += ((offs_index + 1) & 4) >> 2;

        // Offsets are negative distances; ooz rejects anything reaching before the window or >= 0.
        let dist = (offset as i64).unsigned_abs() as usize;
        if offset >= 0 || dist > dst_pos - window_start {
            return Err("match offset out of range");
        }
        let copy_from = dst_pos - dist;

        let actual = if matchlen != 15 {
            matchlen as usize + 2
        } else {
            let v = *lens.get(len_pos).ok_or("length stream exhausted")?;
            len_pos += 1;
            14usize.wrapping_add(v as u32 as usize)
        };
        if actual > dst_end - dst_pos {
            return Err("match out of range");
        }
        copy_match(dst, dst_pos, copy_from, actual);
        dst_pos += actual;
    }

    if offs_pos != offs.len() || len_pos != lens.len() {
        return Err("unused offsets or lengths");
    }
    let final_len = dst_end - dst_pos;
    if final_len != lit.len() - lit_pos {
        return Err("literal stream size mismatch");
    }
    if DELTA {
        copy_delta_literals(dst, dst_pos, &lit[lit_pos..], last_offset, window_start)
    } else {
        dst[dst_pos..dst_end].copy_from_slice(&lit[lit_pos..]);
        Ok(())
    }
}

/// `dst[pos + i] = lit[i] + dst[pos + i + last_offset]` (sub/delta literals).
fn copy_delta_literals(
    dst: &mut [u8],
    pos: usize,
    lit: &[u8],
    last_offset: i32,
    window_start: usize,
) -> R<()> {
    if lit.is_empty() {
        return Ok(());
    }
    let dist = (last_offset as i64).unsigned_abs() as usize;
    // last_offset is either the initial -8 or an offset already validated against the window.
    if last_offset >= 0 || dist > pos - window_start.min(pos) || dist > pos {
        return Err("delta literal offset out of range");
    }
    if dist >= lit.len() {
        let (head, tail) = dst.split_at_mut(pos);
        let base = &head[pos - dist..pos - dist + lit.len()];
        for ((o, &l), &b) in tail[..lit.len()].iter_mut().zip(lit).zip(base) {
            *o = l.wrapping_add(b);
        }
    } else {
        for (i, &l) in lit.iter().enumerate() {
            dst[pos + i] = l.wrapping_add(dst[pos + i - dist]);
        }
    }
    Ok(())
}

/// Copies `len` bytes from `from` to `pos` (`from < pos`) with byte-by-byte forward semantics,
/// so an overlapping copy repeats the pattern, using non-overlapping `copy_within` pieces.
#[inline]
fn copy_match(dst: &mut [u8], pos: usize, from: usize, len: usize) {
    let dist = pos - from;
    if dist >= len {
        dst.copy_within(from..from + len, pos);
        return;
    }
    // The source pattern repeats with period `dist`; each piece copies from `from` and doubles the
    // available pattern, and a piece never overlaps its destination.
    let mut done = 0;
    while done < len {
        let n = (len - done).min(dist + done);
        dst.copy_within(from..from + n, pos + done);
        done += n;
    }
}

// =================================================================================================
//  RefBitReader: MSB-first bit reader (24-bit refill window), forward and backward
// =================================================================================================

struct BitReader<'a> {
    buf: &'a [u8],
    p: isize,     // current byte index
    bound: isize, // forward: high bound (exclusive); backward: low bound (inclusive)
    bits: u32,
    bitpos: i32,
}

impl<'a> BitReader<'a> {
    /// Forward reader over `[start, end)`; bytes past `end` read as 0.
    fn forward(buf: &'a [u8], start: usize, end: usize) -> Self {
        let end = end.min(buf.len());
        let mut r = BitReader {
            buf,
            p: start as isize,
            bound: end as isize,
            bits: 0,
            bitpos: 24,
        };
        r.refill();
        r
    }

    /// Backward reader over `[low, high)`, starting at `high`; bytes before `low` read as 0.
    fn backward(buf: &'a [u8], low: usize, high: usize) -> Self {
        let high = high.min(buf.len());
        let mut r = BitReader {
            buf,
            p: high as isize,
            bound: low as isize,
            bits: 0,
            bitpos: 24,
        };
        r.refill_b();
        r
    }

    /// Forward refill (C# `RefillF`; every generic `Refill()` call in the C# is on a forward reader).
    #[inline(always)]
    fn refill(&mut self) {
        while self.bitpos > 0 {
            let byte = if self.p < self.bound {
                at(self.buf, self.p)
            } else {
                0
            };
            self.bits |= (byte as u32).wrapping_shl(self.bitpos as u32);
            self.bitpos -= 8;
            self.p += 1;
        }
    }

    #[inline(always)]
    fn refill_b(&mut self) {
        while self.bitpos > 0 {
            self.p -= 1;
            let byte = if self.p >= self.bound {
                at(self.buf, self.p)
            } else {
                0
            };
            self.bits |= (byte as u32).wrapping_shl(self.bitpos as u32);
            self.bitpos -= 8;
        }
    }

    fn read_bit(&mut self) -> i32 {
        self.refill();
        self.read_bit_no_refill()
    }

    #[inline(always)]
    fn read_bit_no_refill(&mut self) -> i32 {
        let r = (self.bits >> 31) as i32;
        self.bits <<= 1;
        self.bitpos += 1;
        r
    }

    #[inline(always)]
    fn read_bits_no_refill(&mut self, n: i32) -> u32 {
        let r = self.bits.wrapping_shr((32 - n) as u32);
        self.bits = self.bits.wrapping_shl(n as u32);
        self.bitpos += n;
        r
    }

    /// `n` may be zero.
    #[inline(always)]
    fn read_bits_no_refill_zero(&mut self, n: i32) -> u32 {
        let r = (self.bits >> 1).wrapping_shr((31 - n) as u32);
        self.bits = self.bits.wrapping_shl(n as u32);
        self.bitpos += n;
        r
    }

    fn read_fluff(&mut self, num_symbols: i32) -> i32 {
        if num_symbols == 256 {
            return 0;
        }
        let mut x = 257 - num_symbols;
        if x > num_symbols {
            x = num_symbols;
        }
        x *= 2;
        let y = bsr((x - 1) as u32) + 1;
        let v = self.bits.wrapping_shr((32 - y) as u32);
        let z = (1u32 << y).wrapping_sub(x as u32);
        if (v >> 1) >= z {
            self.bits = self.bits.wrapping_shl(y as u32);
            self.bitpos += y;
            v.wrapping_sub(z) as i32
        } else {
            self.bits = self.bits.wrapping_shl((y - 1) as u32);
            self.bitpos += y - 1;
            (v >> 1) as i32
        }
    }

    fn read_more_than_24_bits(&mut self, n: i32) -> u32 {
        let rv = if n <= 24 {
            self.read_bits_no_refill_zero(n)
        } else {
            let hi = self.read_bits_no_refill(24).wrapping_shl((n - 24) as u32);
            self.refill();
            hi.wrapping_add(self.read_bits_no_refill(n - 24))
        };
        self.refill();
        rv
    }

    fn read_more_than_24_bits_b(&mut self, n: i32) -> u32 {
        let rv = if n <= 24 {
            self.read_bits_no_refill_zero(n)
        } else {
            let hi = self.read_bits_no_refill(24).wrapping_shl((n - 24) as u32);
            self.refill_b();
            hi.wrapping_add(self.read_bits_no_refill(n - 24))
        };
        self.refill_b();
        rv
    }

    /// Offset code parametrised by `v` (shared body of `ReadDistance` / `ReadDistanceB`).
    #[inline(always)]
    fn read_distance_impl<const BACKWARD: bool>(&mut self, v: u32) -> u32 {
        let rv = if v < 0xF0 {
            let n = (v >> 4) + 4;
            let w = (self.bits | 1).rotate_left(n);
            self.bitpos += n as i32;
            let m = 2u32.wrapping_shl(n).wrapping_sub(1);
            self.bits = w & !m;
            ((w & m) << 4).wrapping_add(v & 0xF).wrapping_sub(248)
        } else {
            let n = v - 0xF0 + 4;
            let w = (self.bits | 1).rotate_left(n);
            self.bitpos += n as i32;
            let m = 2u32.wrapping_shl(n).wrapping_sub(1);
            self.bits = w & !m;
            let mut r = 8_322_816u32.wrapping_add((w & m) << 12);
            if BACKWARD {
                self.refill_b()
            } else {
                self.refill()
            }
            r = r.wrapping_add(self.bits >> 20);
            self.bitpos += 12;
            self.bits <<= 12;
            r
        };
        if BACKWARD {
            self.refill_b()
        } else {
            self.refill()
        }
        rv
    }

    fn read_distance(&mut self, v: u32) -> u32 {
        self.read_distance_impl::<false>(v)
    }

    fn read_distance_b(&mut self, v: u32) -> u32 {
        self.read_distance_impl::<true>(v)
    }

    #[inline(always)]
    fn read_length_impl<const BACKWARD: bool>(&mut self) -> R<u32> {
        let mut n = 31 - bsr(self.bits);
        if n > 12 {
            return Err("bad length escape");
        }
        self.bitpos += n;
        self.bits = self.bits.wrapping_shl(n as u32);
        if BACKWARD {
            self.refill_b()
        } else {
            self.refill()
        }
        n += 7;
        self.bitpos += n;
        let v = self.bits.wrapping_shr((32 - n) as u32).wrapping_sub(64);
        self.bits = self.bits.wrapping_shl(n as u32);
        if BACKWARD {
            self.refill_b()
        } else {
            self.refill()
        }
        Ok(v)
    }

    fn read_length(&mut self) -> R<u32> {
        self.read_length_impl::<false>()
    }

    fn read_length_b(&mut self) -> R<u32> {
        self.read_length_impl::<true>()
    }
}

// =================================================================================================
//  Golomb-Rice tables (ooz kRiceCodeBits2Value / kRiceCodeBits2Len)
// =================================================================================================

static RICE_VAL: [u32; 256] = [
    0x80000000, 0x00000007, 0x10000006, 0x00000006, 0x20000005, 0x00000105, 0x10000005, 0x00000005,
    0x30000004, 0x00000204, 0x10000104, 0x00000104, 0x20000004, 0x00010004, 0x10000004, 0x00000004,
    0x40000003, 0x00000303, 0x10000203, 0x00000203, 0x20000103, 0x00010103, 0x10000103, 0x00000103,
    0x30000003, 0x00020003, 0x10010003, 0x00010003, 0x20000003, 0x01000003, 0x10000003, 0x00000003,
    0x50000002, 0x00000402, 0x10000302, 0x00000302, 0x20000202, 0x00010202, 0x10000202, 0x00000202,
    0x30000102, 0x00020102, 0x10010102, 0x00010102, 0x20000102, 0x01000102, 0x10000102, 0x00000102,
    0x40000002, 0x00030002, 0x10020002, 0x00020002, 0x20010002, 0x01010002, 0x10010002, 0x00010002,
    0x30000002, 0x02000002, 0x11000002, 0x01000002, 0x20000002, 0x00000012, 0x10000002, 0x00000002,
    0x60000001, 0x00000501, 0x10000401, 0x00000401, 0x20000301, 0x00010301, 0x10000301, 0x00000301,
    0x30000201, 0x00020201, 0x10010201, 0x00010201, 0x20000201, 0x01000201, 0x10000201, 0x00000201,
    0x40000101, 0x00030101, 0x10020101, 0x00020101, 0x20010101, 0x01010101, 0x10010101, 0x00010101,
    0x30000101, 0x02000101, 0x11000101, 0x01000101, 0x20000101, 0x00000111, 0x10000101, 0x00000101,
    0x50000001, 0x00040001, 0x10030001, 0x00030001, 0x20020001, 0x01020001, 0x10020001, 0x00020001,
    0x30010001, 0x02010001, 0x11010001, 0x01010001, 0x20010001, 0x00010011, 0x10010001, 0x00010001,
    0x40000001, 0x03000001, 0x12000001, 0x02000001, 0x21000001, 0x01000011, 0x11000001, 0x01000001,
    0x30000001, 0x00000021, 0x10000011, 0x00000011, 0x20000001, 0x00001001, 0x10000001, 0x00000001,
    0x70000000, 0x00000600, 0x10000500, 0x00000500, 0x20000400, 0x00010400, 0x10000400, 0x00000400,
    0x30000300, 0x00020300, 0x10010300, 0x00010300, 0x20000300, 0x01000300, 0x10000300, 0x00000300,
    0x40000200, 0x00030200, 0x10020200, 0x00020200, 0x20010200, 0x01010200, 0x10010200, 0x00010200,
    0x30000200, 0x02000200, 0x11000200, 0x01000200, 0x20000200, 0x00000210, 0x10000200, 0x00000200,
    0x50000100, 0x00040100, 0x10030100, 0x00030100, 0x20020100, 0x01020100, 0x10020100, 0x00020100,
    0x30010100, 0x02010100, 0x11010100, 0x01010100, 0x20010100, 0x00010110, 0x10010100, 0x00010100,
    0x40000100, 0x03000100, 0x12000100, 0x02000100, 0x21000100, 0x01000110, 0x11000100, 0x01000100,
    0x30000100, 0x00000120, 0x10000110, 0x00000110, 0x20000100, 0x00001100, 0x10000100, 0x00000100,
    0x60000000, 0x00050000, 0x10040000, 0x00040000, 0x20030000, 0x01030000, 0x10030000, 0x00030000,
    0x30020000, 0x02020000, 0x11020000, 0x01020000, 0x20020000, 0x00020010, 0x10020000, 0x00020000,
    0x40010000, 0x03010000, 0x12010000, 0x02010000, 0x21010000, 0x01010010, 0x11010000, 0x01010000,
    0x30010000, 0x00010020, 0x10010010, 0x00010010, 0x20010000, 0x00011000, 0x10010000, 0x00010000,
    0x50000000, 0x04000000, 0x13000000, 0x03000000, 0x22000000, 0x02000010, 0x12000000, 0x02000000,
    0x31000000, 0x01000020, 0x11000010, 0x01000010, 0x21000000, 0x01001000, 0x11000000, 0x01000000,
    0x40000000, 0x00000030, 0x10000020, 0x00000020, 0x20000010, 0x00001010, 0x10000010, 0x00000010,
    0x30000000, 0x00002000, 0x10001000, 0x00001000, 0x20000000, 0x00100000, 0x10000000, 0x00000000,
];

static RICE_LEN: [u8; 256] = [
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5, 2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6, 3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7, 4, 5, 5, 6, 5, 6, 6, 7, 5, 6, 6, 7, 6, 7, 7, 8,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift for the garbage tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| self.next() as u8).collect()
        }
    }

    #[test]
    fn empty() {
        let mut d = [0u8; 0];
        assert!(decompress(&[], &mut d).is_ok());
        assert!(decode_block(&[], 0, 0, &mut d).is_ok());
        assert!(decode_block(&[1], 0, 0, &mut d).is_err());
        let mut d = [0u8; 16];
        assert!(decompress(&[], &mut d).is_err());
        assert!(decode_block(&[], 0x02, 0, &mut d).is_err());
    }

    #[test]
    fn stored_stream_block_header() {
        // Block header 0x4C 0x06: low nibble C, "uncompressed" bit 6 set, decoder type 6 (Kraken).
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut src = vec![0x4C, 0x06];
        src.extend_from_slice(&data);
        let mut out = vec![0u8; data.len()];
        decompress(&src, &mut out).unwrap();
        assert_eq!(out, data);
        // Truncated by one byte, or with one trailing byte: Err.
        assert!(decompress(&src[..src.len() - 1], &mut out).is_err());
        let mut long = src.clone();
        long.push(0);
        assert!(decompress(&long, &mut out).is_err());
    }

    #[test]
    fn stored_stream_multi_block() {
        // 300000 bytes span two 256 KiB blocks; each block repeats the 2-byte header.
        let data: Vec<u8> = (0..300_000u32).map(|i| (i ^ (i >> 9)) as u8).collect();
        let mut src = vec![0x4C, 0x06];
        src.extend_from_slice(&data[..0x40000]);
        src.extend_from_slice(&[0x4C, 0x06]);
        src.extend_from_slice(&data[0x40000..]);
        let mut out = vec![0u8; data.len()];
        decompress(&src, &mut out).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn stored_quantum_and_memset_quantum() {
        // Compressed block header 0x0C 0x06, then a quantum whose compressed size equals its
        // output (stored), then a second stream: a memset quantum (0x07FFFF marker + fill byte).
        let data: Vec<u8> = (0..500u32).map(|i| (i * 31) as u8).collect();
        let mut src = vec![0x0C, 0x06];
        let size = data.len() as u32 - 1;
        src.extend_from_slice(&[(size >> 16) as u8, (size >> 8) as u8, size as u8]);
        src.extend_from_slice(&data);
        let mut out = vec![0u8; data.len()];
        decompress(&src, &mut out).unwrap();
        assert_eq!(out, data);

        let src = [0x0C, 0x06, 0x07, 0xFF, 0xFF, 0xAB];
        let mut out = vec![0u8; 777];
        decompress(&src, &mut out).unwrap();
        assert!(out.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn not_kraken_rejected() {
        let mut out = [0u8; 4];
        // Mermaid (decoder type 10) is a valid Oodle header but not Kraken.
        assert!(decompress(&[0x4C, 0x0A, 1, 2, 3, 4], &mut out).is_err());
        assert!(decompress(&[0x4D, 0x06, 1, 2, 3, 4], &mut out).is_err());
    }

    #[test]
    fn block_verbatim_and_raw_entropy() {
        // Verbatim sub-chunk: compressed length == uncompressed length.
        let data: Vec<u8> = (0..200u32).map(|i| (i * 13) as u8).collect();
        let mut out = vec![0u8; 200];
        decode_block(&data, 0, data.len(), &mut out).unwrap();
        assert_eq!(out, data);

        // Bare-entropy sub-chunk holding a type-0 raw array (3-byte length header).
        let mut src = vec![0x00, 0x00, 200];
        src.extend_from_slice(&data);
        decode_block(&src, 0, src.len(), &mut out).unwrap();
        assert_eq!(out, data);
        // memcpy-short form (2-byte header, 0x80 | 12-bit length).
        let mut src = vec![0x80, 200];
        src.extend_from_slice(&data);
        decode_block(&src, 0, src.len(), &mut out).unwrap();
        assert_eq!(out, data);
        // The array must cover the output exactly.
        let mut out_short = vec![0u8; 199];
        assert!(decode_block(&src, 0, src.len(), &mut out_short).is_err());
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn fnv1a(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
            (h ^ x as u64).wrapping_mul(0x100_0000_01b3)
        })
    }

    // Real vectors. "PW_*" are PFSC block payloads produced by Packwright's OodleKrakenEncoder
    // (Huffman arrays + excess framing) and checked with its C# KrakenDecoder. "OOZ_*" were crafted
    // to cover paths the available corpora do not (new-style Golomb-Rice Huffman code lengths with
    // the two-half split; two-table scaled offsets with delta literals and in-band length escapes)
    // and checked against ooz, the reference decoder.
    const PW_LZ_HUFF_200: &str = concat!(
        "000000ec010201008020019000305b818ee8cd10bd03653d094829a0a40c00a56d9355ec9c0ee65e6f7c00245a85",
        "aa87ca24005b514c935dfaccce73f844000019010b030701db4012db4e034207da4881808681828d8043db830000",
        "040b02030100000a04010d070000010b00022147",
    );
    const PW_LZ_HUFF_1000: &str = concat!(
        "7061636b6167652080200220006d417022d008829f533757b5b7a0f44a281d142b323f5912b204301b005f34c42c",
        "7c30cc8f9cf132b2289503ae8e7e0ca7c2cebb7999a01b0fcd7b6d077a218c952a52070b85d62ff7ff1281047d47",
        "17e1910015841c18fb04e104d8b3dba79de659e359433a0681466213d7db7e2001cc005f5026d9575857fa5d61f4",
        "1e8ce884e48dc8465225dad34bdabaaaa4badad016009f90f70a6e11e603807b77c7197d119fafcd9bdf51992ac7",
        "1b8bebce1a4c895e3891c1e69563247fba0f09c843a6a4d98bbb5d6bff699e4f22482be2a901172001b000524898",
        "2022359ab64d06532666ab4d40da1600d6b2791be6298cc1c9b29e61b7d66ffba5eff878f507a2856b2c30a56e2b",
        "cd3e73a7de5fc79b360ffc33740000b8dcc7cacebd021c4042495647b06cc318bc2800000c270309000406010100",
        "0c080320340020360231621521361e85435dc8aa0c88e240e85560fc6a110014c028e3441884710f5681795e48aa",
        "0809418909000c63cba17471143033",
    );
    const OOZ_HUFF4_NEW: &str = concat!(
        "40176c0256a11772fd7f2cc48514142e6a03420c41c1191ea01c0100620048145d46ad9a8c5d3d0a766e30c64a61",
        "137d7259be1de3f0d458eb73f495cfdb3cf586246bd5c80e0361a6be56140dc44cf7e8708b08acfdaddde941650d",
        "f34a61c4951cf683f5fa8f935f65d6ebe279b0c2ed676b99594555366318f3831199660005e7a202fb5a6a24b387",
        "95747e2aa79e06fc4186d58dfc542c1d4f93ad2449cf5049868e3d3ee9081ffa95baf3069028d390eb2322d3ec99",
        "de6474a699651ac2479d103c017d2c9923841d9f923debbd9ce535429921ad57e2b2df33001f89fe7871c25e4fcb",
        "f128546dc96e444a9fe440ccfd9a54f744cf49a7d9194a32097435d2846a123f36277c939160ee38c63c5906f9f7",
        "358739c93c96213c42a193227ee97df93dc5b8877281d8a8b6d825fc752c911921b95d125e009ff6ee465927492f",
        "649b590aa93cea5e854110b23df81c8f084a9295447277d06f8c5591ef9a4aed025b4544d9c2b06a9bea1ad3c398",
        "f6e36ecc4f65de56b45821965b6d989ac42c6b48658ce45462499c562a6e8455c77af6e86c72a70142bccf6f2abf",
        "686bb9c418a6fa6bed024522c7ff7ca2cadb92d6f12c55a9456ac5fcbeef128eec5de82f4145a56a429833d60cce",
        "7e46078cea9bb2c21d9a76460ddbb353e68a9bebf70d2349f61d3311cbec93af9874e90819f7d360ad11911e0115",
        "12336d560cdbd532d69f2b243032a4975dea5aa8e6b3d556566429846592d95582570ac417476957957723263e4e",
        "e4f75b54eb279c58eaa086a2bafea6c365bf7f9d304193ab32dd6b7ae2489d3750d5a294e6f35fc766eea57c1677",
        "9faf132c3a",
    );
    const OOZ_LZ_SCALED: &str = concat!(
        "0c0600027080026ec1c4eaf587d30aad000250a0537c6de190cab95a4d49fffd059100ad02eacbb46434d19bb1c8",
        "c7bda77f913511d3f8403e528c099aa85d45513e4c00de9d4e957d7a7ade00be41182bab51df975d5b0d4a46418b",
        "0f310a037ed2f5ea2f8b78a832aa7d083a8d726f9cbbf74ad5dc92c8b41d3ae91982b5b829b6abe7c0353438e5f7",
        "36605ad6ccd51388b750d42b37a1cde04462c908c912909eacb74be8792853a8aed32f5391cb3d3e8a415f748e98",
        "56896202a02f7c34b742b8911015c367ec12b4cd63a205365b0323f9b4d0d472243fa9cc76df4b27b4321a1b40e1",
        "cde7f92ad78faa3d93c40a13206992ba43d03d1a148ff5cee1e6ba5739bd5b0c86c420c7eee457805d3ed57274e1",
        "c5da27158d653cbcc63fb0a41c8e1a4645fede4262f9d67786e630100af63e838a70b77056a5913f2d6161f32640",
        "b75fcdaf29b953dc6da3a3c8e7f95b9b9a70808f680e859f8a116d994011cf8fb1e7b30ead75c96fd6322328ab5c",
        "b4fdbd7b5057bd7030130dd109393fd92444c348652e5fc702b02428d7d4cfbfe44ced0e725ca5defb6b51051ddf",
        "53d9a757c766b90edd265850923c058d04f128b4b9db6325aafff892825274195b850ee3b8bb35864f5d9316cbf8",
        "919e56cfcde27972e408920301ed9ee7042d26166a447d5b29e7326e8da06cc57137ab7e18cb5cb556efca688c08",
        "27693117374010175b12458eee59b20a618ee1b2a92e2f97285f1fc85db69eb743b67529d6161644fefb359bc6c7",
        "68e3ca91ac7cb7578e584a982c222d23cb958186d8f9803a6c2780bb6bafced8c394bc04c015ae95e949df398ce2",
        "1c152f2f04aad3863bbe776bc6000001ff820000010300000100000002115380",
    );

    /// (payload, flags, first_chunk_comp, uncompressed length, FNV-1a of the uncompressed bytes)
    fn pfsc_vectors() -> Vec<(Vec<u8>, u8, usize, usize, u64)> {
        vec![
            (unhex(PW_LZ_HUFF_200), 0x02, 112, 200, 0x0d67_dc54_d028_b93a),
            (
                unhex(PW_LZ_HUFF_1000),
                0x02,
                383,
                1000,
                0xa6ef_941f_2b74_6014,
            ),
            // Constant blocks: single-symbol Huffman bare-entropy sub-chunks, one or two of them,
            // and a verbatim 1-byte second sub-chunk.
            (
                unhex("200f9c0003004000"),
                0x00,
                8,
                1000,
                fnv1a(&[0u8; 1000]),
            ),
            (
                unhex("27fffc000300400000"),
                0x00,
                8,
                131_073,
                0xef0e_1f2a_a2f9_b7df,
            ),
            (
                unhex("27fffc0003004000208b7c0003004000"),
                0x00,
                8,
                140_000,
                0xed21_b89f_6cab_cca5,
            ),
        ]
    }

    #[test]
    fn pfsc_real_vectors() {
        for (payload, flags, c0, n, hash) in pfsc_vectors() {
            let mut out = vec![0xEEu8; n];
            decode_block(&payload, flags, c0, &mut out).unwrap();
            assert_eq!(fnv1a(&out), hash, "n={n}");
            // Wrong literal model or wrong sub-chunk type: Err or different bytes, never a panic.
            let _ = decode_block(&payload, flags ^ 0x01, c0, &mut out);
            let _ = decode_block(&payload, flags ^ 0x02, c0, &mut out);
        }
    }

    #[test]
    fn ooz_crafted_vectors() {
        // Two-half (type 4) Huffman array with Golomb-Rice code lengths, as a PFSC bare-entropy
        // block and inside a self-framed stream (block header, quantum header, headerless array).
        let arr = unhex(OOZ_HUFF4_NEW);
        let mut out = vec![0u8; 1500];
        decode_block(&arr, 0x00, arr.len(), &mut out).unwrap();
        assert_eq!(fnv1a(&out), 0x0edd_02b5_b0e0_a456);
        let mut stream = vec![0x0C, 0x06];
        let q = arr.len() as u32 - 1;
        stream.extend_from_slice(&[(q >> 16) as u8, (q >> 8) as u8, q as u8]);
        stream.extend_from_slice(&arr);
        out.fill(0);
        decompress(&stream, &mut out).unwrap();
        assert_eq!(fnv1a(&out), 0x0edd_02b5_b0e0_a456);

        // newLZ chunk, delta literals, scaled offsets (scale 3) and length escapes.
        let s = unhex(OOZ_LZ_SCALED);
        let mut out = vec![0u8; 700];
        decompress(&s, &mut out).unwrap();
        assert_eq!(fnv1a(&out), 0x481e_e4d0_4a3b_9ec8);
    }

    #[test]
    fn truncated_real_vectors_fail() {
        for (payload, flags, c0, n, hash) in pfsc_vectors() {
            for len in 0..payload.len() {
                if len == n {
                    continue; // that length is the verbatim-copy size
                }
                let mut out = vec![0u8; n];
                let r = decode_block(&payload[..len], flags, c0.min(len), &mut out);
                assert!(
                    r.is_err(),
                    "n={n} truncated to {len} decoded (hash {:x} vs {hash:x})",
                    fnv1a(&out)
                );
            }
        }
        let s = unhex(OOZ_LZ_SCALED);
        for len in 0..s.len() {
            let mut out = vec![0u8; 700];
            assert!(
                decompress(&s[..len], &mut out).is_err(),
                "truncated to {len}"
            );
        }
        // Output buffer of the wrong size.
        let mut out = vec![0u8; 699];
        assert!(decompress(&s, &mut out).is_err());
        let mut out = vec![0u8; 701];
        assert!(decompress(&s, &mut out).is_err());
    }

    #[test]
    fn corrupted_real_vectors_never_panic() {
        let mut rng = Rng(0x0BAD_5EED_1234_5678);
        let mut inputs: Vec<(Vec<u8>, u8, usize, usize, bool)> = pfsc_vectors()
            .into_iter()
            .map(|(p, f, c, n, _)| (p, f, c, n, false))
            .collect();
        inputs.push((unhex(OOZ_HUFF4_NEW), 0, 603, 1500, false));
        inputs.push((unhex(OOZ_LZ_SCALED), 0, 0, 700, true));
        for (src, flags, c0, n, framed) in &inputs {
            let mut out = vec![0u8; *n];
            // Every single-bit flip.
            for bit in 0..src.len() * 8 {
                let mut m = src.clone();
                m[bit / 8] ^= 1 << (bit % 8);
                let _ = if *framed {
                    decompress(&m, &mut out)
                } else {
                    decode_block(&m, *flags, *c0, &mut out)
                };
            }
            // Random multi-byte damage.
            for _ in 0..2000 {
                let mut m = src.clone();
                for _ in 0..1 + rng.next() % 4 {
                    let i = (rng.next() as usize) % m.len();
                    m[i] = rng.next() as u8;
                }
                let _ = if *framed {
                    decompress(&m, &mut out)
                } else {
                    decode_block(&m, *flags, *c0, &mut out)
                };
            }
        }
    }

    /// A newLZ chunk built by hand: seed, (optional excess control byte), four raw arrays and the
    /// dual offset bitstream.
    fn hand_built_lz(excess: bool) -> Vec<u8> {
        // One command: litlen 3 (via the length stream), matchlen 12 (field 10), new offset
        // (index 3). The new offset is read forward with ReadDistance(v = 0x03): n = 4 bits, all
        // zero, gives ((16 + 0) << 4) + 3 - 248 = 11.
        let cmd = (3u8 << 6) | (10 << 2) | 3;
        let raw = |v: &[u8]| {
            let mut a = vec![0u8, 0, v.len() as u8];
            a.extend_from_slice(v);
            a
        };
        let mut src = b"ABCDEFGH".to_vec();
        if excess {
            src.push(0x80); // excess mode, 0 excess bytes
        }
        src.extend(raw(b"xyz123456789"));
        src.extend(raw(&[cmd]));
        src.extend(raw(&[0x03]));
        src.extend(raw(&[0])); // litlen 3, stored as litlen - 3
        if excess {
            // Forward reader only (no in-band escape count, no seam check in excess mode).
            src.push(0x00);
        } else {
            // Forward byte 0x00 (4 zero bits for the distance), backward byte 0x80 (escape count:
            // gamma "1" = 0 escapes). Both readers stop at the same seam.
            src.extend_from_slice(&[0x00, 0x80]);
        }
        src
    }

    #[test]
    fn block_hand_built_lz() {
        // Output: "ABCDEFGH" (seed) + "xyz" + 12-byte match at distance 11 + 9 tail literals.
        let mut expect = b"ABCDEFGHxyz".to_vec();
        for _ in 0..12 {
            let b = expect[expect.len() - 11];
            expect.push(b);
        }
        expect.extend_from_slice(b"123456789");
        assert_eq!(expect.len(), 32);

        // Delta-literal model: literals are added to the byte 8 back (the initial last offset),
        // then to the byte 11 back (the last match offset).
        let mut delta = b"ABCDEFGH".to_vec();
        for &l in b"xyz" {
            let b = delta[delta.len() - 8];
            delta.push(l.wrapping_add(b));
        }
        for _ in 0..12 {
            let b = delta[delta.len() - 11];
            delta.push(b);
        }
        for &l in b"123456789" {
            let b = delta[delta.len() - 11];
            delta.push(l.wrapping_add(b));
        }

        for excess in [false, true] {
            let src = hand_built_lz(excess);
            let mut out = vec![0u8; 32];
            decode_block(&src, 0x02, src.len(), &mut out).unwrap();
            assert_eq!(out, expect, "raw literals, excess={excess}");
            decode_block(&src, 0x03, src.len(), &mut out).unwrap();
            assert_eq!(out, delta, "delta literals, excess={excess}");
        }

        // Every truncation of the in-band form fails cleanly (except length 32, which is the
        // verbatim-copy size).
        let src = hand_built_lz(false);
        for n in 0..src.len() {
            if n == 32 {
                continue;
            }
            let mut o = vec![0u8; 32];
            assert!(
                decode_block(&src[..n], 0x02, n, &mut o).is_err(),
                "truncated to {n}"
            );
        }
        // Every single-bit flip either fails or decodes without panicking.
        for i in 0..src.len() * 8 {
            let mut m = src.clone();
            m[i / 8] ^= 1 << (i % 8);
            let mut o = vec![0u8; 32];
            let _ = decode_block(&m, 0x02, m.len(), &mut o);
            let _ = decode_block(&m, 0x03, m.len(), &mut o);
        }
    }

    #[test]
    fn copy_match_overlap_semantics() {
        let mut d = vec![1u8, 2, 3, 0, 0, 0, 0, 0, 0, 0];
        copy_match(&mut d, 3, 0, 7);
        assert_eq!(d, [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
        let mut d = vec![9u8, 0, 0, 0, 0];
        copy_match(&mut d, 1, 0, 4);
        assert_eq!(d, [9, 9, 9, 9, 9]);
    }

    #[test]
    fn reverse_table() {
        assert_eq!(REV11[1], 0x400);
        assert_eq!(REV11[0x400], 1);
        assert_eq!(REV11[0x7FF], 0x7FF);
        assert_eq!(REV11[0b101], 0b101_0000_0000);
    }

    #[test]
    fn garbage_never_panics() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for round in 0..3000 {
            let n = (rng.next() % 600) as usize;
            let mut src = rng.bytes(n);
            // Make some inputs look like real headers so they get past the first checks.
            if round % 3 == 0 && n > 2 {
                src[0] = 0x0C;
                src[1] = 0x06;
            }
            let out_len = 1 + (rng.next() % 3000) as usize;
            let mut out = vec![0u8; out_len];
            let _ = decompress(&src, &mut out);
            let flags = rng.next() as u8;
            let _ = decode_block(&src, flags, n / 2, &mut out);
            let mut big = vec![0u8; 0x20000 + out_len];
            let _ = decode_block(&src, flags, (rng.next() as usize) % (n + 1), &mut big);
        }
    }

    #[test]
    fn huffman_shaped_garbage_never_panics() {
        // Valid-looking entropy headers (types 2 and 4, both header lengths) with random bodies,
        // to drive the code-length readers and the Huffman core on hostile input.
        let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
        for round in 0..20000 {
            let body = (rng.next() % 300) as usize + 1;
            let dst_size = body + 1 + (rng.next() % 2000) as usize;
            let ty: u8 = if round % 2 == 0 { 2 } else { 4 };
            let mut src = Vec::new();
            let d1 = (dst_size - 1) as u32;
            src.push((ty << 4) | ((d1 >> 14) & 0xF) as u8);
            let bits = (d1 << 18) | body as u32; // the high bits of d1 went into byte 0
            src.extend_from_slice(&bits.to_be_bytes());
            let mut b = rng.bytes(body);
            // Bias the first byte toward the "new" code-length mode (bits 10) or "old" (bit 0).
            if round % 4 < 2 {
                b[0] = (b[0] & 0x3F) | 0x80;
            } else {
                b[0] &= 0x7F;
            }
            src.extend_from_slice(&b);
            let mut out = vec![0u8; dst_size];
            let _ = decode_block(&src, 0x00, src.len(), &mut out);
        }
    }
}
