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
fn distance(code: usize) -> (usize, u8) {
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

/// Decode a full tile into the caller's exact-sized output.
pub fn decode(source: &[u8], out: &mut [u8]) -> io::Result<()> {
    if out.len() > 65536 {
        return Err(invalid());
    }
    let mut r = Reader::new(source)?;
    let mut pos = 0;
    loop {
        let header = r.take(0, 3)?;
        let (lit, dist) = match header >> 1 {
            0 => {
                let count = r.take(0, 16)? as usize;
                if count > out.len() - pos {
                    return Err(invalid());
                }
                for i in 0..count {
                    out[pos + i] = r.take(i % LANES, 8)? as u8;
                }
                pos += count;
                if header & 1 != 0 {
                    break;
                }
                continue;
            }
            1 => (Codes::new(&fixed_lengths())?, Codes::new(&[5; 32])?),
            2 => dynamic(&mut r)?,
            _ => return Err(invalid()),
        };
        // Pending symbols from the preceding round. Copies obtain their
        // distance this round, then all previous symbols are emitted in order.
        let mut pending = [None; LANES];
        let mut ended = false;
        while !ended || pending.iter().any(Option::is_some) {
            let mut next = [None; LANES];
            let mut distances = [0; LANES];
            for lane in 0..LANES {
                if let Some((sym, _)) = pending[lane] {
                    if sym > 256 {
                        let (d, x) = r.symbol(lane, &dist, |d| Ok(distance(d).1))?;
                        distances[lane] = distance(d).0 + x;
                        continue;
                    }
                }
                if ended {
                    continue;
                }
                let (sym, x) = r.symbol(lane, &lit, |s| {
                    if s <= 256 {
                        Ok(0)
                    } else {
                        LENGTH_EXTRA.get(s - 257).copied().ok_or_else(invalid)
                    }
                })?;
                if sym == 256 {
                    ended = true;
                } else {
                    next[lane] = Some((
                        sym,
                        if sym < 256 {
                            1
                        } else {
                            LENGTH_BASE[sym - 257] + x
                        },
                    ));
                }
            }
            for lane in 0..LANES {
                if let Some((sym, length)) = pending[lane] {
                    if length > out.len() - pos {
                        return Err(invalid());
                    }
                    if sym < 256 {
                        out[pos] = sym as u8;
                        pos += 1;
                    } else {
                        let d = distances[lane];
                        if d == 0 || d > pos {
                            return Err(invalid());
                        }
                        for _ in 0..length {
                            out[pos] = out[pos - d];
                            pos += 1;
                        }
                    }
                }
            }
            pending = next;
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
