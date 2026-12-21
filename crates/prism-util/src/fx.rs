//! Fast non-cryptographic hashing for maps on the command processors' hot
//! paths (the image cache). Lookups compare keys, so a collision costs time
//! only; keys that stand for content (translation and pipeline hashes) keep
//! SipHash.
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);

const K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i)
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64)
    }
    /// Finished by a rotation (as rustc-hash 2 finishes, since
    /// 2026-11-01): the multiply keeps a key's trailing zero bits in the
    /// product's low bits, which hashbrown takes for a key's first
    /// bucket, so aligned addresses (guest pages, image bases, program
    /// addresses) all began probing at a few buckets.
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

pub type Map<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type Set<T> = std::collections::HashSet<T, BuildHasherDefault<FxHasher>>;

#[cfg(test)]
mod tests {
    use super::FxHasher;
    use std::hash::Hasher;

    /// Page-aligned keys reach most buckets of a table once finished
    /// (unfinished, 4,096 of them began at two of 8,192).
    #[test]
    fn aligned_keys_spread() {
        let starts = |rotate: bool| {
            let mut s = std::collections::HashSet::new();
            for i in 0..4096u64 {
                let mut h = FxHasher::default();
                h.write_u64(0x10_0000_0000 + i * 4096);
                let v = if rotate { h.0.rotate_left(26) } else { h.0 };
                s.insert(v & 8191);
            }
            s.len()
        };
        assert!(starts(false) <= 2, "{}", starts(false));
        assert!(starts(true) > 3000, "{}", starts(true));
    }
}
