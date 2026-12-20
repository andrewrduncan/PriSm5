//! A translation kept on disk: its code, entry points, pc map and stubs, in one file named by
//! a key the caller makes from what the translation depends on (the module's bytes and the
//! translator). A file that doesn't hold a whole translation under its key is not one.

use crate::translate::{Stats, Stubs, Translation};
use std::path::Path;

const MAGIC: u64 = 0x5052_534d_5243_4d31; // "1MCRMSRP"

const K: u64 = 0x9e37_79b9_7f4a_7c15;

struct Checksum {
    h: u64,
    tail: [u8; 8],
    pending: usize,
}

impl Checksum {
    fn new(len: u64, seed: u64) -> Self {
        Self { h: seed ^ len.wrapping_mul(K), tail: [0; 8], pending: 0 }
    }

    fn word(&mut self, word: u64) {
        self.h = (self.h ^ word).wrapping_mul(K).rotate_left(29);
    }

    fn update(&mut self, mut bytes: &[u8]) {
        if self.pending != 0 {
            let n = bytes.len().min(8 - self.pending);
            self.tail[self.pending..self.pending + n].copy_from_slice(&bytes[..n]);
            self.pending += n;
            bytes = &bytes[n..];
            if self.pending != 8 { return; }
            self.word(u64::from_le_bytes(self.tail));
            self.pending = 0;
        }
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.word(u64::from_le_bytes(c.try_into().unwrap()));
        }
        self.pending = chunks.remainder().len();
        self.tail[..self.pending].copy_from_slice(chunks.remainder());
    }

    fn finish(mut self) -> u64 {
        for i in 0..self.pending {
            self.word(self.tail[i] as u64);
        }
        self.h ^= self.h >> 32;
        self.h.wrapping_mul(K) ^ (self.h >> 29)
    }
}

/// A 64-bit hash of `bytes` (eight bytes a step: fast over a module or an executable).
pub fn hash(bytes: &[u8], seed: u64) -> u64 {
    let mut checksum = Checksum::new(bytes.len() as u64, seed);
    checksum.update(bytes);
    checksum.finish()
}

/// Hashes a file without retaining its contents in memory.
pub fn hash_file(path: &Path, seed: u64) -> std::io::Result<u64> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut left = file.metadata()?.len();
    let mut checksum = Checksum::new(left, seed);
    let mut buf = [0; 64 * 1024];
    while left != 0 {
        let n = left.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        checksum.update(&buf[..n]);
        left -= n as u64;
    }
    if file.read(&mut buf[..1])? != 0 { return Err(std::io::Error::other("file grew while hashing")); }
    Ok(checksum.finish())
}

fn body_len(nc: usize, ne: usize, np: usize) -> Option<usize> {
    128usize.checked_add(nc.checked_mul(4)?)?.checked_add(ne.checked_mul(12)?)?.checked_add(np.checked_mul(8)?)
}

/// Writes the same cache format through a buffered stream, avoiding a second full-size copy.
pub fn save(path: &Path, key: u64, t: &Translation) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    let size = body_len(t.code.len(), t.entries.len(), t.pcmap.len()).ok_or_else(|| std::io::Error::other("translation too large"))?;
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let result = (|| {
        let mut out = BufWriter::with_capacity(64 * 1024, std::fs::File::create(&tmp)?);
        let mut checksum = Checksum::new(size as u64, key);
        let mut write = |bytes: &[u8]| -> std::io::Result<()> {
            out.write_all(bytes)?;
            checksum.update(bytes);
            Ok(())
        };
        let s = &t.stubs;
        let st = &t.stats;
        for v in [MAGIC, key, t.blob_offset, s.dispatch as u64, s.enter as u64, s.exit as u64, s.fail as u64, s.ret_miss as u64, st.functions as u64, st.extra_regions as u64, st.instructions as u64, st.jump_tables as u64, st.untranslated_count() as u64, t.code.len() as u64, t.entries.len() as u64, t.pcmap.len() as u64] {
            write(&v.to_le_bytes())?;
        }
        for w in &t.code { write(&w.to_le_bytes())?; }
        for &(g, w) in &t.entries { write(&g.to_le_bytes())?; write(&w.to_le_bytes())?; }
        for &(w, g) in &t.pcmap { write(&w.to_le_bytes())?; write(&g.to_le_bytes())?; }
        out.write_all(&checksum.finish().to_le_bytes())?;
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() { let _ = std::fs::remove_file(&tmp); }
    result
}

fn read_hashed<const N: usize>(input: &mut impl std::io::Read, checksum: &mut Checksum) -> Option<[u8; N]> {
    let mut b = [0; N];
    input.read_exact(&mut b).ok()?;
    checksum.update(&b);
    Some(b)
}

/// The cache body is read directly into its final vectors and checked before execution.
pub fn load(path: &Path, key: u64, blob: u64) -> Option<Translation> {
    use std::io::{BufReader, Read};
    let f = std::fs::File::open(path).ok()?;
    let size = usize::try_from(f.metadata().ok()?.len()).ok()?.checked_sub(8)?;
    if size < 128 { return None; }
    let mut input = BufReader::with_capacity(64 * 1024, f);
    let mut checksum = Checksum::new(size as u64, key);
    let mut h = [0u64; 16];
    for word in &mut h { *word = u64::from_le_bytes(read_hashed(&mut input, &mut checksum)?); }
    if h[0] != MAGIC || h[1] != key || h[2] != blob { return None; }
    let stubs = Stubs { dispatch: h[3] as u32, enter: h[4] as u32, exit: h[5] as u32, fail: h[6] as u32, ret_miss: h[7] as u32 };
    let mut stats = Stats { functions: h[8] as usize, extra_regions: h[9] as usize, instructions: h[10] as usize, jump_tables: h[11] as usize, ..Default::default() };
    if h[12] > 0 { stats.untranslated.insert("(cached)".into(), (h[12] as usize, String::new())); }
    let (nc, ne, np) = (usize::try_from(h[13]).ok()?, usize::try_from(h[14]).ok()?, usize::try_from(h[15]).ok()?);
    if body_len(nc, ne, np)? != size || [h[3], h[4], h[5], h[6], h[7]].iter().any(|&w| w >= nc as u64) { return None; }
    let (mut code, mut entries, mut pcmap) = (Vec::new(), Vec::new(), Vec::new());
    code.try_reserve_exact(nc).ok()?;
    entries.try_reserve_exact(ne).ok()?;
    pcmap.try_reserve_exact(np).ok()?;
    for _ in 0..nc { code.push(u32::from_le_bytes(read_hashed(&mut input, &mut checksum)?)); }
    for _ in 0..ne {
        let g = u64::from_le_bytes(read_hashed(&mut input, &mut checksum)?);
        let w = u32::from_le_bytes(read_hashed(&mut input, &mut checksum)?);
        entries.push((g, w));
    }
    for _ in 0..np {
        let w = u32::from_le_bytes(read_hashed(&mut input, &mut checksum)?);
        let g = u32::from_le_bytes(read_hashed(&mut input, &mut checksum)?);
        pcmap.push((w, g));
    }
    let mut sum = [0; 8];
    input.read_exact(&mut sum).ok()?;
    if checksum.finish() != u64::from_le_bytes(sum) || input.read(&mut [0]).ok()? != 0 { return None; }
    if entries.iter().any(|e| e.1 as usize >= nc || e.0 >= blob) || entries.windows(2).any(|w| w[0].0 >= w[1].0) || pcmap.iter().any(|p| p.0 as usize >= nc) {
        return None;
    }
    Some(Translation { code, blob_offset: h[2], entries, stubs, stats, pcmap })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_is_independent_of_chunk_boundaries() {
        let bytes: Vec<u8> = (0..101).map(|i| i as u8).collect();
        let mut expected = 19 ^ (bytes.len() as u64).wrapping_mul(K);
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks { expected = (expected ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(K).rotate_left(29); }
        for &b in chunks.remainder() { expected = (expected ^ b as u64).wrapping_mul(K).rotate_left(29); }
        expected ^= expected >> 32;
        expected = expected.wrapping_mul(K) ^ (expected >> 29);
        for n in 1..=32 {
            let mut checksum = Checksum::new(bytes.len() as u64, 19);
            for chunk in bytes.chunks(n) { checksum.update(chunk); }
            assert_eq!(checksum.finish(), expected);
        }
    }

    #[test]
    fn a_translation_comes_back_whole() {
        let t = Translation {
            code: vec![1, 2, 3, 0xd503_201f, 0],
            blob_offset: 0x10_0000,
            entries: vec![(0x40, 2), (0x80, 3)],
            stubs: Stubs { dispatch: 0, enter: 1, exit: 2, fail: 3, ret_miss: 4 },
            stats: Stats { functions: 7, instructions: 9, ..Default::default() },
            pcmap: vec![(0, 0x40), (3, 0x80)],
        };
        let dir = std::env::temp_dir().join(format!("recomp-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.bin");
        save(&p, 42, &t).unwrap();
        assert_eq!(hash_file(&p, 9).unwrap(), hash(&std::fs::read(&p).unwrap(), 9));
        let u = load(&p, 42, 0x10_0000).unwrap();
        assert_eq!((u.code, u.blob_offset, u.entries, u.pcmap), (t.code, t.blob_offset, t.entries, t.pcmap));
        assert_eq!((u.stubs.ret_miss, u.stats.functions), (4, 7));
        assert!(load(&p, 43, 0x10_0000).is_none(), "another key");
        assert!(load(&p, 42, 0x20_0000).is_none(), "another placement");
        let mut b = std::fs::read(&p).unwrap();
        let n = b.len();
        b[200 % n] ^= 1;
        std::fs::write(&p, &b).unwrap();
        assert!(load(&p, 42, 0x10_0000).is_none(), "damaged");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
