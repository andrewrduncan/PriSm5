//! GDeflate tile bitstreams (32 interleaved bit readers, Deflate64 symbols).
//! The archive supplies the tile extent; no DirectStorage container is needed.
use std::io;

const LANES: usize = 32;
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 3,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 16,
];

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GDeflate tile")
}
const fn distance(code: usize) -> (usize, u8) {
    if code < 4 {
        (code + 1, 0)
    } else {
        let extra = (code / 2 - 1) as u8;
        (((2 + code % 2) << extra) + 1, extra)
    }
}
fn fixed_lengths() -> [u8; 288] {
    let mut lengths = [8; 288];
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    lengths
}

/// Canonical codes, stored least significant bit first on the wire.
struct Codes {
    codes: Vec<(u32, u8)>,
    table: Vec<(u16, u8)>,
    width: u8,
}
impl Codes {
    fn new(lengths: &[u8]) -> io::Result<Self> {
        let width = lengths.iter().copied().max().unwrap_or(0);
        if width > 15 {
            return Err(invalid());
        }
        let mut counts = [0u32; 16];
        for &length in lengths {
            if length != 0 {
                counts[length as usize] += 1;
            }
        }
        let mut next = [0u32; 16];
        for len in 1..=15 {
            next[len] = (next[len - 1] + counts[len - 1]) << 1;
            if next[len] + counts[len] > 1 << len {
                return Err(invalid());
            }
        }
        let mut codes = vec![(0, 0); lengths.len()];
        let mut table = vec![(0, 0); 1 << width];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let code = next[len as usize].reverse_bits() >> (32 - len);
            next[len as usize] += 1;
            codes[symbol] = (code, len);
            for entry in (code as usize..table.len()).step_by(1 << len) {
                table[entry] = (symbol as u16, len);
            }
        }
        Ok(Self {
            codes,
            table,
            width,
        })
    }
    fn peek(&self, bits: u64) -> io::Result<(usize, u8)> {
        let (sym, len) = self.table[bits as usize & ((1 << self.width) - 1)];
        if len == 0 {
            Err(invalid())
        } else {
            Ok((sym as usize, len))
        }
    }
}

struct Reader<'a> {
    source: &'a [u8],
    next: usize,
    bits: [u64; LANES],
    count: [u8; LANES],
}
impl<'a> Reader<'a> {
    fn new(source: &'a [u8]) -> io::Result<Self> {
        let mut r = Self {
            source,
            next: 0,
            bits: [0; LANES],
            count: [0; LANES],
        };
        for lane in 0..LANES {
            r.refill(lane)?;
        }
        Ok(r)
    }
    #[inline(always)]
    fn refill(&mut self, lane: usize) -> io::Result<()> {
        if self.count[lane] < 32 {
            let word = self
                .source
                .get(self.next..self.next + 4)
                .ok_or_else(invalid)?;
            self.bits[lane] |=
                (u32::from_le_bytes(word.try_into().unwrap()) as u64) << self.count[lane];
            self.count[lane] += 32;
            self.next += 4;
        }
        Ok(())
    }
    fn take(&mut self, lane: usize, n: u8) -> io::Result<u32> {
        if n > self.count[lane] {
            return Err(invalid());
        }
        let value = (self.bits[lane] & ((1u64 << n) - 1)) as u32;
        self.bits[lane] >>= n;
        self.count[lane] -= n;
        self.refill(lane)?;
        Ok(value)
    }
    /// Symbol plus extra bits is at most 31 bits. Every active lane has at
    /// least 32 buffered bits between symbols, so the only input bound check
    /// needed here is on the next serialized refill word.
    #[inline(always)]
    fn consume_token(&mut self, lane: usize, n: u8) -> io::Result<()> {
        debug_assert!(n <= 31 && n <= self.count[lane]);
        self.bits[lane] >>= n;
        self.count[lane] -= n;
        self.refill(lane)
    }

    fn symbol(
        &mut self,
        lane: usize,
        codes: &Codes,
        extra: impl FnOnce(usize) -> io::Result<u8>,
    ) -> io::Result<(usize, usize)> {
        let (sym, len) = codes.peek(self.bits[lane])?;
        let n = extra(sym)?;
        let bits = self.take(lane, len + n)?;
        Ok((sym, (bits >> len) as usize))
    }
}

fn dynamic(r: &mut Reader<'_>) -> io::Result<(Codes, Codes)> {
    let header = r.take(0, 14)?;
    let literals = (header & 31) as usize + 257;
    let distances = ((header >> 5) & 31) as usize + 1;
    let count = ((header >> 10) & 15) as usize + 4;
    let order = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut lengths = [0u8; 19];
    for lane in 0..count {
        lengths[order[lane]] = r.take(lane, 3)? as u8;
    }
    let codes = Codes::new(&lengths)?;
    let mut lengths = Vec::new();
    while lengths.len() < literals + distances {
        for lane in 0..LANES {
            let (sym, extra) = r.symbol(lane, &codes, |s| {
                Ok(match s {
                    16 => 2,
                    17 => 3,
                    18 => 7,
                    _ => 0,
                })
            })?;
            let (length, repeat) = match sym {
                16 => (*lengths.last().ok_or_else(invalid)?, 3 + extra),
                17 => (0, 3 + extra),
                18 => (0, 11 + extra),
                _ => (sym as u8, 1),
            };
            if lengths.len() + repeat > literals + distances {
                return Err(invalid());
            }
            lengths.resize(lengths.len() + repeat, length);
            if lengths.len() == literals + distances {
                break;
            }
        }
    }
    Ok((
        Codes::new(&lengths[..literals])?,
        Codes::new(&lengths[literals..])?,
    ))
}

// A table entry fuses canonical symbol lookup, the length/distance base,
// Huffman width and extra-bit width. Fixed tables are compile-time constants:
// our archive writer emits fixed blocks, so no allocation or code construction
// is necessary on the hot path.
const MATCH: u32 = 1 << 31;
const fn token(base: usize, code_bits: u8, extra: u8, kind: u32) -> u32 {
    base as u32 | ((code_bits as u32) << 16) | ((extra as u32) << 21) | kind
}
const fn literal_token(sym: usize, bits: u8) -> u32 {
    if bits == 0 || sym > 285 {
        0
    } else if sym <= 256 {
        token(sym, bits, 0, 0)
    } else {
        token(LENGTH_BASE[sym - 257], bits, LENGTH_EXTRA[sym - 257], MATCH)
    }
}
const fn distance_token(sym: usize, bits: u8) -> u32 {
    if bits == 0 || sym >= LANES {
        0
    } else {
        let (base, extra) = distance(sym);
        token(base, bits, extra, 0)
    }
}
const fn fixed_literal_table() -> [u32; 512] {
    let mut table = [0; 512];
    let mut sym = 0;
    while sym < 288 {
        let (code, bits): (u32, u8) = if sym < 144 {
            (0x30 + sym as u32, 8)
        } else if sym < 256 {
            (0x190 + (sym - 144) as u32, 9)
        } else if sym < 280 {
            ((sym - 256) as u32, 7)
        } else {
            (0xc0 + (sym - 280) as u32, 8)
        };
        let mut at = (code.reverse_bits() >> (32 - bits)) as usize;
        while at < table.len() {
            table[at] = literal_token(sym, bits);
            at += 1 << bits;
        }
        sym += 1;
    }
    table
}
const fn fixed_distance_table() -> [u32; LANES] {
    let mut table = [0; LANES];
    let mut i = 0;
    while i < LANES {
        table[((i as u32).reverse_bits() >> 27) as usize] = distance_token(i, 5);
        i += 1;
    }
    table
}
static FIXED_LITERAL: [u32; 512] = fixed_literal_table();
static FIXED_DISTANCE: [u32; LANES] = fixed_distance_table();

/// Both ranges are in-bounds and do not overlap. For short matches, use
/// constant-width copies at the first and last positions of the range; each
/// operation compiles to word loads/stores rather than a memmove call.
#[inline(always)]
unsafe fn copy_disjoint(src: *const u8, dst: *mut u8, n: usize) {
    use std::ptr::copy_nonoverlapping;
    unsafe {
        match n {
            1 => copy_nonoverlapping(src, dst, 1),
            2..=3 => {
                copy_nonoverlapping(src, dst, 2);
                copy_nonoverlapping(src.add(n - 2), dst.add(n - 2), 2);
            }
            4..=7 => {
                copy_nonoverlapping(src, dst, 4);
                copy_nonoverlapping(src.add(n - 4), dst.add(n - 4), 4);
            }
            8..=15 => {
                copy_nonoverlapping(src, dst, 8);
                copy_nonoverlapping(src.add(n - 8), dst.add(n - 8), 8);
            }
            16..=31 => {
                copy_nonoverlapping(src, dst, 16);
                copy_nonoverlapping(src.add(n - 16), dst.add(n - 16), 16);
            }
            _ => copy_nonoverlapping(src, dst, n),
        }
    }
}

/// Copy a match after its range and distance have been validated. The
/// non-overlapping prefix is copied in one operation, then repeats are
/// expanded by doubling (instead of a dependency chain of byte copies).
#[inline]
fn copy_match(out: &mut [u8], start: usize, len: usize, dist: usize) {
    assert!(dist > 0 && dist <= start && start <= out.len() && len <= out.len() - start);
    if dist == 1 {
        let byte = out[start - 1];
        out[start..start + len].fill(byte);
        return;
    }
    let mut copied = len.min(dist);
    // The first source ends at or before the destination. Every subsequent
    // source is within the already written prefix and ends before its new
    // destination. All ranges lie inside the caller-validated tile.
    unsafe {
        let base = out.as_mut_ptr();
        copy_disjoint(base.add(start - dist), base.add(start), copied);
        while copied < len {
            let n = copied.min(len - copied);
            copy_disjoint(base.add(start), base.add(start + copied), n);
            copied += n;
        }
    }
}

#[inline(always)]
fn take_token(
    r: &mut Reader<'_>,
    lane: usize,
    table: &[u32],
    mask: usize,
) -> io::Result<(u32, usize)> {
    let bits = r.bits[lane];
    let entry = table[bits as usize & mask];
    if entry == 0 {
        return Err(invalid());
    }
    let code_bits = ((entry >> 16) & 31) as u8;
    let extra_bits = ((entry >> 21) & 31) as u8;
    let value = (entry & 65535) as usize + ((bits >> code_bits) as usize & ((1 << extra_bits) - 1));
    r.consume_token(lane, code_bits + extra_bits)?;
    Ok((entry, value))
}

#[inline(always)]
fn finish_match(
    r: &mut Reader<'_>,
    lane: usize,
    table: &[u32],
    mask: usize,
    out: &mut [u8],
    start: usize,
    len: usize,
) -> io::Result<()> {
    let (_, distance) = take_token(r, lane, table, mask)?;
    if distance == 0 || distance > start {
        return Err(invalid());
    }
    copy_match(out, start, len, distance);
    Ok(())
}

/// Decode symbols in serialized refill order. A literal can be emitted
/// immediately. A match reserves its output range and the same lane supplies
/// its distance next round, before a later match can read that range. This
/// avoids staging and replaying every literal through two 32-lane arrays.
#[inline(always)]
fn compressed(
    r: &mut Reader<'_>,
    out: &mut [u8],
    pos: &mut usize,
    lit: &[u32],
    dist: &[u32],
) -> io::Result<()> {
    let lit_mask = lit.len() - 1;
    let dist_mask = dist.len() - 1;
    // Both match offsets and lengths fit in 16 bits for a legal tile:
    // a match at position zero cannot have a preceding source.
    let mut ranges = [0u32; LANES];
    let mut position = *pos;
    let mut pending = 0u32;
    let mut lane = 0usize;
    loop {
        // Four independent lane lookups can execute together. For literal
        // groups, consume/refill in the original lane order but publish all
        // four output bytes with one checked store. A group containing a
        // match, end marker or invalid symbol follows the ordinary path.
        if lane & 3 == 0 && pending & (15u32 << lane) == 0 {
            let entries: [u32; 4] =
                std::array::from_fn(|i| lit[r.bits[lane + i] as usize & lit_mask]);
            let combined = entries[0] | entries[1] | entries[2] | entries[3];
            if combined & (MATCH | 0xff00) == 0
                && entries.iter().all(|&e| e != 0)
                && out.len() - position >= 4
            {
                for (i, entry) in entries.into_iter().enumerate() {
                    r.consume_token(lane + i, ((entry >> 16) & 31) as u8)?;
                }
                out[position..position + 4].copy_from_slice(&entries.map(|e| e as u8));
                position += 4;
                lane = (lane + 4) & (LANES - 1);
                continue;
            }
        }
        let bit = 1u32 << lane;
        if pending & bit != 0 {
            let range = ranges[lane];
            finish_match(
                r,
                lane,
                dist,
                dist_mask,
                out,
                (range >> 16) as usize,
                (range & 65535) as usize,
            )?;
            pending ^= bit;
        } else {
            // Literals have no extra bits. Avoid the variable shifts and mask
            // used by matches on this common path.
            let bits = r.bits[lane];
            let entry = lit[bits as usize & lit_mask];
            if entry == 0 {
                return Err(invalid());
            }
            let code_bits = ((entry >> 16) & 31) as u8;
            let base = (entry & 65535) as usize;
            if entry & MATCH != 0 {
                let extra_bits = ((entry >> 21) & 31) as u8;
                let value = base + ((bits >> code_bits) as usize & ((1 << extra_bits) - 1));
                if position == 0 || value > out.len() - position {
                    return Err(invalid());
                }
                r.consume_token(lane, code_bits + extra_bits)?;
                ranges[lane] = ((position as u32) << 16) | value as u32;
                pending |= bit;
                position += value;
            } else {
                r.consume_token(lane, code_bits)?;
                if base == 256 {
                    lane = (lane + 1) & (LANES - 1);
                    break;
                }
                let dst = out.get_mut(position).ok_or_else(invalid)?;
                *dst = base as u8;
                position += 1;
            }
        }
        lane = (lane + 1) & (LANES - 1);
    }
    // Previous-round copies beyond EOB precede the current round's copies.
    // Skip inactive lanes without consuming bits or disturbing refill order.
    while pending != 0 {
        let skip = pending.rotate_right(lane as u32).trailing_zeros() as usize;
        lane = (lane + skip) & (LANES - 1);
        let range = ranges[lane];
        finish_match(
            r,
            lane,
            dist,
            dist_mask,
            out,
            (range >> 16) as usize,
            (range & 65535) as usize,
        )?;
        pending &= !(1u32 << lane);
        lane = (lane + 1) & (LANES - 1);
    }
    *pos = position;
    Ok(())
}

/// Decode a full tile into the caller's exact-sized output.
pub fn decode(source: &[u8], out: &mut [u8]) -> io::Result<()> {
    if out.len() > 65536 {
        return Err(invalid());
    }
    let mut r = Reader::new(source)?;
    let mut pos = 0;
    loop {
        let header = r.take(0, 3)?;
        match header >> 1 {
            0 => {
                let count = r.take(0, 16)? as usize;
                if count > out.len() - pos {
                    return Err(invalid());
                }
                for i in 0..count {
                    out[pos + i] = r.take(i % LANES, 8)? as u8;
                }
                pos += count;
            }
            1 => compressed(&mut r, out, &mut pos, &FIXED_LITERAL, &FIXED_DISTANCE)?,
            2 => {
                let (lit, dist) = dynamic(&mut r)?;
                let lit: Vec<_> = lit
                    .table
                    .iter()
                    .map(|&(sym, bits)| literal_token(sym as usize, bits))
                    .collect();
                let dist: Vec<_> = dist
                    .table
                    .iter()
                    .map(|&(sym, bits)| distance_token(sym as usize, bits))
                    .collect();
                compressed(&mut r, out, &mut pos, &lit, &dist)?;
            }
            _ => return Err(invalid()),
        }
        if header & 1 != 0 {
            break;
        }
    }
    if pos != out.len() {
        return Err(invalid());
    }
    Ok(())
}

// Reserve each subsequent word in precisely the order the decoder refills.
// Bits can be written into previously reserved words even after another lane
// has reserved its own word.
struct Writer {
    words: Vec<u32>,
    slots: [[usize; 2]; LANES],
    used: [u8; LANES],
    available: [u8; LANES],
}
impl Writer {
    fn new() -> Self {
        Self {
            words: vec![0; LANES],
            slots: std::array::from_fn(|i| [i, 0]),
            used: [0; LANES],
            available: [32; LANES],
        }
    }
    fn put(&mut self, lane: usize, bits: u32, len: u8) {
        let shift = self.used[lane];
        self.words[self.slots[lane][0]] |= bits << shift;
        if shift + len >= 32 {
            if shift + len > 32 {
                self.words[self.slots[lane][1]] |= ((bits as u64) >> (32 - shift)) as u32;
            }
            self.slots[lane][0] = self.slots[lane][1];
        }
        self.used[lane] = (shift + len) % 32;
        self.available[lane] -= len;
        if self.available[lane] < 32 {
            self.slots[lane][1] = self.words.len();
            self.words.push(0);
            self.available[lane] += 32;
        }
    }
    fn symbol(&mut self, lane: usize, codes: &Codes, symbol: usize, extra: usize, n: u8) {
        let (code, len) = codes.codes[symbol];
        self.put(lane, code | ((extra as u32) << len), len + n);
    }
}

/// Encode a tile with fixed Huffman codes and greedy LZ matches.
pub fn encode(data: &[u8]) -> io::Result<Vec<u8>> {
    if data.len() > 65536 {
        return Err(invalid());
    }
    let lit = Codes::new(&fixed_lengths())?;
    let dist = Codes::new(&[5; 32])?;
    let mut w = Writer::new();
    w.put(0, 3, 3);
    let mut latest = vec![usize::MAX; 65536];
    let key = |p: usize| {
        ((data[p] as usize * 251 + data[p + 1] as usize) * 251 + data[p + 2] as usize) & 65535
    };
    let mut pending = [0; LANES];
    let mut pos = 0;
    let mut ended = false;
    while !ended || pending.iter().any(|&d| d != 0) {
        for lane in 0..LANES {
            let d = std::mem::take(&mut pending[lane]);
            if d != 0 {
                let code = (0..32).rev().find(|&c| distance(c).0 <= d).unwrap();
                let (base, n) = distance(code);
                w.symbol(lane, &dist, code, d - base, n);
                continue;
            }
            if ended {
                continue;
            }
            if pos == data.len() {
                w.symbol(lane, &lit, 256, 0, 0);
                ended = true;
                continue;
            }
            let mut length = 0;
            let mut d = 0;
            if pos + 3 <= data.len() {
                let prev = latest[key(pos)];
                if prev != usize::MAX {
                    d = pos - prev;
                    while pos + length < data.len() && data[prev + length] == data[pos + length] {
                        length += 1;
                    }
                }
            }
            if length >= 3 {
                // The Deflate64 extended length code represents 3..65538.
                let code = if length >= 258 {
                    28
                } else {
                    (0..28).rev().find(|&c| LENGTH_BASE[c] <= length).unwrap()
                };
                w.symbol(
                    lane,
                    &lit,
                    code + 257,
                    length - LENGTH_BASE[code],
                    LENGTH_EXTRA[code],
                );
                pending[lane] = d;
            } else {
                length = 1;
                w.symbol(lane, &lit, data[pos] as usize, 0, 0);
            }
            for p in pos..pos + length {
                if p + 3 <= data.len() {
                    latest[key(p)] = p;
                }
            }
            pos += length;
        }
    }
    Ok(w.words.into_iter().flat_map(u32::to_le_bytes).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_tables_match_canonical_codes() {
        let literals = Codes::new(&fixed_lengths()).unwrap();
        for (i, &(sym, bits)) in literals.table.iter().enumerate() {
            assert_eq!(FIXED_LITERAL[i], literal_token(sym as usize, bits));
        }
        let distances = Codes::new(&[5; LANES]).unwrap();
        for (i, &(sym, bits)) in distances.table.iter().enumerate() {
            assert_eq!(FIXED_DISTANCE[i], distance_token(sym as usize, bits));
        }
    }

    #[test]
    fn overlapping_match_expansion() {
        for distance in 1..=64 {
            for length in [1, 2, 3, 7, 16, 63, 64, 65, 257, 65536 - distance] {
                let start = distance;
                let mut got = vec![0; start + length];
                for (i, byte) in got[..start].iter_mut().enumerate() {
                    *byte = i as u8;
                }
                let mut expected = got.clone();
                for i in start..start + length {
                    expected[i] = expected[i - distance];
                }
                copy_match(&mut got, start, length, distance);
                assert_eq!(got, expected, "distance={distance}, length={length}");
            }
        }
    }

    #[test]
    fn eob_with_pending_matches() {
        let lit = Codes::new(&fixed_lengths()).unwrap();
        let dist = Codes::new(&[5; LANES]).unwrap();
        for count in 1..LANES {
            let mut w = Writer::new();
            w.put(0, 3, 3);
            let mut expected: Vec<u8> = (0..LANES as u8).collect();
            for lane in 0..LANES {
                w.symbol(lane, &lit, lane, 0, 0);
            }
            for lane in 0..count {
                let length = 3 + (lane * 73 + count * 19) % 256;
                let code = if length >= 258 { 28 } else {
                    (0..28).rev().find(|&c| LENGTH_BASE[c] <= length).unwrap()
                };
                w.symbol(lane, &lit, code + 257, length - LENGTH_BASE[code], LENGTH_EXTRA[code]);
                let distance = lane + 1;
                for _ in 0..length {
                    expected.push(expected[expected.len() - distance]);
                }
            }
            w.symbol(count, &lit, 256, 0, 0);
            for lane in 0..count {
                let d = lane + 1;
                let code = (0..LANES).rev().find(|&c| distance(c).0 <= d).unwrap();
                let (base, extra) = distance(code);
                w.symbol(lane, &dist, code, d - base, extra);
            }
            let packed: Vec<_> = w.words.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut got = vec![0; expected.len()];
            decode(&packed, &mut got).unwrap();
            assert_eq!(got, expected, "{count} pending matches at EOB");
        }
    }

    #[test]
    fn randomized_match_round_trips() {
        let mut seed = 0x971abf35u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        for size in [3, 31, 32, 33, 63, 127, 255, 258, 1023, 4097, 16385, 32769, 65535, 65536] {
            for _ in 0..5 {
                let mut input = Vec::with_capacity(size);
                while input.len() < size {
                    if input.is_empty() || next() % 3 == 0 {
                        let n = (1 + next() % 127).min(size - input.len());
                        input.extend((0..n).map(|_| next() as u8));
                    } else {
                        let distance = 1 + next() % input.len().min(32768);
                        let n = (3 + next() % 256).min(size - input.len());
                        for _ in 0..n {
                            input.push(input[input.len() - distance]);
                        }
                    }
                }
                let reference = zstd::bulk::decompress(&zstd::bulk::compress(&input, 1).unwrap(), size).unwrap();
                let mut got = vec![0; size];
                decode(&encode(&input).unwrap(), &mut got).unwrap();
                assert_eq!(got, reference, "size={size}");
            }
        }
    }

    #[test]
    fn reference_dynamic_tile() {
        let packed = include_bytes!("gdeflate-tests/reference-dynamic.tile");
        let expected: Vec<_> = (0..65536).map(|i| ((i / 64) ^ (i % 16)) as u8).collect();
        let mut decoded = vec![0; expected.len()];
        decode(packed, &mut decoded).unwrap();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn round_trip() {
        let mut seed = 42u32;
        let random: Vec<_> = (0..65536)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let texture: Vec<_> = (0..65536).map(|i| ((i / 64) ^ (i % 16)) as u8).collect();
        for data in [&[][..], &random[..1], &random, &texture, &vec![7; 65536]] {
            let packed = encode(data).unwrap();
            let mut out = vec![0; data.len()];
            decode(&packed, &mut out).unwrap();
            assert_eq!(out, data);
            assert!(decode(&packed[..packed.len() - 4], &mut out).is_err());
        }
    }
}
