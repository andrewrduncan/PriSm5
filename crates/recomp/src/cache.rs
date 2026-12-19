//! A translation kept on disk: its code, entry points, pc map and stubs, in one file named by
//! a key the caller makes from what the translation depends on (the module's bytes and the
//! translator). A file that doesn't hold a whole translation under its key is not one.

use crate::translate::{Stats, Stubs, Translation};
use std::path::Path;

const MAGIC: u64 = 0x5052_534d_5243_4d31; // "1MCRMSRP"

/// A 64-bit hash of `bytes` (eight bytes a step: fast over a module or an executable).
pub fn hash(bytes: &[u8], seed: u64) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(K);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ w).wrapping_mul(K).rotate_left(29);
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(K).rotate_left(29);
    }
    h ^= h >> 32;
    h.wrapping_mul(K) ^ (h >> 29)
}

/// Writes `t` under `key` to `path` (through a temporary file, so a reader sees all or none).
pub fn save(path: &Path, key: u64, t: &Translation) -> std::io::Result<()> {
    let mut b: Vec<u8> = Vec::with_capacity(4 * t.code.len() + 12 * t.entries.len() + 8 * t.pcmap.len() + 128);
    let u64s = |b: &mut Vec<u8>, v: &[u64]| v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    let s = &t.stubs;
    u64s(&mut b, &[MAGIC, key, t.blob_offset, s.dispatch as u64, s.enter as u64, s.exit as u64, s.fail as u64, s.ret_miss as u64]);
    let st = &t.stats;
    u64s(&mut b, &[st.functions as u64, st.extra_regions as u64, st.instructions as u64, st.jump_tables as u64, st.untranslated_count() as u64]);
    u64s(&mut b, &[t.code.len() as u64, t.entries.len() as u64, t.pcmap.len() as u64]);
    for w in &t.code {
        b.extend_from_slice(&w.to_le_bytes());
    }
    for &(g, w) in &t.entries {
        b.extend_from_slice(&g.to_le_bytes());
        b.extend_from_slice(&w.to_le_bytes());
    }
    for &(w, g) in &t.pcmap {
        b.extend_from_slice(&w.to_le_bytes());
        b.extend_from_slice(&g.to_le_bytes());
    }
    let h = hash(&b, key);
    b.extend_from_slice(&h.to_le_bytes());
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &b)?;
    std::fs::rename(&tmp, path)
}

/// The translation at `path` if it is one under `key`, made for a blob at `blob` (the module's
/// `translate::blob_offset`). Beyond its checksum, a file whose parts don't fit together (an
/// entry point, stub or pc-map word outside its code, entry points out of order) is not one:
/// its code is going to run.
pub fn load(path: &Path, key: u64, blob: u64) -> Option<Translation> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 8 * 17 {
        return None;
    }
    let (body, sum) = b.split_at(b.len() - 8);
    if hash(body, key) != u64::from_le_bytes(sum.try_into().ok()?) {
        return None;
    }
    let mut at = 0usize;
    let mut next = |n: usize| -> Option<&[u8]> {
        let s = body.get(at..at + n)?;
        at += n;
        Some(s)
    };
    let mut u64s = |n: usize| -> Option<Vec<u64>> { (0..n).map(|_| Some(u64::from_le_bytes(next(8)?.try_into().ok()?))).collect() };
    let h = u64s(16)?;
    if h[0] != MAGIC || h[1] != key {
        return None;
    }
    if h[2] != blob {
        return None;
    }
    let stubs = Stubs { dispatch: h[3] as u32, enter: h[4] as u32, exit: h[5] as u32, fail: h[6] as u32, ret_miss: h[7] as u32 };
    let mut stats = Stats { functions: h[8] as usize, extra_regions: h[9] as usize, instructions: h[10] as usize, jump_tables: h[11] as usize, ..Default::default() };
    if h[12] > 0 {
        stats.untranslated.insert("(cached)".into(), (h[12] as usize, String::new()));
    }
    let (nc, ne, np) = (usize::try_from(h[13]).ok()?, usize::try_from(h[14]).ok()?, usize::try_from(h[15]).ok()?);
    let rest = &body[16 * 8..];
    let want = nc.checked_mul(4)?.checked_add(ne.checked_mul(12)?)?.checked_add(np.checked_mul(8)?)?;
    if rest.len() != want || [h[3], h[4], h[5], h[6], h[7]].iter().any(|&w| w >= nc as u64) {
        return None;
    }
    let u32_at = |o: usize| u32::from_le_bytes(rest[o..o + 4].try_into().unwrap());
    let code = (0..nc).map(|k| u32_at(4 * k)).collect();
    let e0 = 4 * nc;
    let entries = (0..ne).map(|k| (u64::from_le_bytes(rest[e0 + 12 * k..e0 + 12 * k + 8].try_into().unwrap()), u32_at(e0 + 12 * k + 8))).collect();
    let p0 = e0 + 12 * ne;
    let pcmap: Vec<(u32, u32)> = (0..np).map(|k| (u32_at(p0 + 8 * k), u32_at(p0 + 8 * k + 4))).collect();
    let entries: Vec<(u64, u32)> = entries;
    if entries.iter().any(|e| e.1 as usize >= nc || e.0 >= blob) || entries.windows(2).any(|w| w[0].0 >= w[1].0) || pcmap.iter().any(|p| p.0 as usize >= nc) {
        return None;
    }
    Some(Translation { code, blob_offset: h[2], entries, stubs, stats, pcmap })
}

#[cfg(test)]
mod tests {
    use super::*;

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
