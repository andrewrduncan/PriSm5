//! Tests over a small synthetic package built here byte by byte: FIH header, outer PFS image (in
//! the clear or encrypted with the debug passcode), NAPS layout, inner PFS image (raw and
//! deduplicated-zero blocks; Kraken blocks need real data) and metadata container.

use crate::crypto::{self, DEFAULT_PASSCODE, Xts};
use crate::pfs::build::{dirent, superblock};
use crate::pfs::{DIRENT_DIR, DIRENT_FILE, PLAIN_SEED};
#[cfg(test)]
use crate::Package;
#[cfg(test)]
use std::path::PathBuf;

const BS: usize = 0x10000;
pub const CID: &str = "UP0000-TEST00001_00-SYNTHETICPACKAGE";

fn pattern(n: usize, salt: u8) -> Vec<u8> {
    (0..n).map(|i| ((i * 131 + (i >> 9) * 7) as u8) ^ salt).collect()
}

fn put(v: &mut [u8], at: usize, b: &[u8]) {
    v[at..at + b.len()].copy_from_slice(b);
}

/// The inner image's files: path, logical offset, contents.
pub struct Inner {
    pub image: Vec<u8>,
    pub files: Vec<(&'static str, usize, Vec<u8>)>,
    /// Regions (logical start, length, all zeros and stored as a stub?) the layout describes.
    regions: Vec<(usize, usize, bool)>,
}

fn inner_image(first: &'static str) -> Inner {
    let x = 0xA0000; // the metadata: superblock, inode table, listings
    let total = x + 0x40000;
    let mut img = vec![0u8; total];
    let files = vec![
        (first, 0usize, pattern(300_000, 1)),
        ("data/a.txt", 0x50000, pattern(5000, 2)),
        ("sce_sys/about.txt", 0x60000, b"about this".to_vec()),
        ("zeros.bin", 0x80000, vec![0u8; 0x20000]),
    ];
    for (_, at, data) in &files {
        put(&mut img, *at, data);
    }
    let listing = |ents: &[(u32, i32, &str)]| ents.iter().map(|&(i, k, n)| dirent(i, k, n)).collect::<Vec<Vec<u8>>>().concat();
    let root = listing(&[(0, 4, "."), (0, 5, ".."), (1, DIRENT_DIR, "uroot")]);
    let uroot = listing(&[
        (1, 4, "."),
        (0, 5, ".."),
        (2, DIRENT_FILE, first),
        (3, DIRENT_DIR, "data"),
        (5, DIRENT_DIR, "sce_sys"),
        (7, DIRENT_FILE, "zeros.bin"),
    ]);
    let data = listing(&[(3, 4, "."), (1, 5, ".."), (4, DIRENT_FILE, "a.txt")]);
    let sce = listing(&[(5, 4, "."), (1, 5, ".."), (6, DIRENT_FILE, "about.txt")]);
    let l = [(x + 0x20000, &root), (x + 0x20400, &uroot), (x + 0x20800, &data), (x + 0x20C00, &sce)];
    for (at, b) in l {
        put(&mut img, at, b);
    }
    // superblock
    put(&mut img, x, &2u64.to_le_bytes());
    put(&mut img, x + 8, &20130315u64.to_le_bytes());
    put(&mut img, x + 0x20, &(BS as u32).to_le_bytes());
    put(&mut img, x + 0x30, &8u64.to_le_bytes());
    // inodes: (mode, size, offset)
    let inodes: [(u16, u64, u64); 8] = [
        (0x416D, root.len() as u64, l[0].0 as u64),
        (0x416D, uroot.len() as u64, l[1].0 as u64),
        (0x816D, 300_000, 0),
        (0x416D, data.len() as u64, l[2].0 as u64),
        (0x816D, 5000, 0x50000),
        (0x416D, sce.len() as u64, l[3].0 as u64),
        (0x816D, 10, 0x60000),
        (0x816D, 0x20000, 0x80000),
    ];
    for (i, (mode, size, off)) in inodes.iter().enumerate() {
        let at = x + BS + i * 0xA8;
        put(&mut img, at, &mode.to_le_bytes());
        put(&mut img, at + 8, &size.to_le_bytes());
        put(&mut img, at + 0x60, &off.to_le_bytes());
    }
    Inner { image: img, files, regions: vec![(0, 0x80000, false), (0x80000, 0x20000, true), (x, 0x40000, false)] }
}

fn normal(coff: usize, uoff: usize, clen_m1: u32, even: u8, odd: u8, terminal: bool) -> [u8; 9] {
    let v: u128 = (coff & 0x3FFFF) as u128
        | (terminal as u128) << 19
        | ((uoff & 0x3FFFF) as u128) << 20
        | (clen_m1 as u128) << 38
        | (even as u128) << 55
        | (odd as u128) << 58;
    v.to_le_bytes()[..9].try_into().unwrap()
}

fn run_base(coff_end: usize, stored: usize) -> [u8; 9] {
    let v: u128 = (coff_end & 0x3FFFF) as u128 | 1 << 18 | ((stored >> 16) as u128) << 20 | ((stored >> 18) as u128) << 50;
    v.to_le_bytes()[..9].try_into().unwrap()
}

/// The stored inner image and its NAPS layout.
fn store(inner: &Inner) -> (Vec<u8>, Vec<u8>) {
    let total = inner.image.len();
    let mut stored = Vec::new();
    let mut records: Vec<[u8; 9]> = Vec::new();
    let mut starts: Vec<usize> = Vec::new(); // logical start of each record (run bases: of the next block)
    for &(start, len, zero) in &inner.regions {
        records.push(run_base(stored.len(), stored.len()));
        starts.push(start);
        let mut p = start;
        while p < start + len {
            let n = (start + len - p).min(0x40000);
            if zero {
                records.push(normal(stored.len(), p, 7, 1, 0, false));
                stored.extend_from_slice(&[0xEE; 8]);
            } else {
                records.push(normal(stored.len(), p, 0, 0, 0, false));
                stored.extend_from_slice(&inner.image[p..p + n]);
            }
            starts.push(p);
            p += n;
        }
    }
    records.push(normal(stored.len(), total, 0, 0, 0, true));
    starts.push(total);

    let file_offsets: Vec<usize> = inner.regions.iter().map(|r| r.0).chain([total]).collect();
    let num_ublocks = total.div_ceil(0x40000);
    let idx = |u: usize| starts.iter().position(|&s| s >= u << 18).unwrap_or(records.len() - 1);
    let w0: u64 = (file_offsets.len() as u64 - 1) | (num_ublocks as u64) << 32;
    let w1: u64 = (records.len() as u64 - 2) << 24;
    let mut v = Vec::new();
    v.extend_from_slice(&w0.to_le_bytes());
    v.extend_from_slice(&w1.to_le_bytes());
    for off in file_offsets {
        v.extend_from_slice(&(off as u64).to_le_bytes()[..5]);
        v.push(0);
    }
    for g in 0..(num_ublocks + 8) >> 3 {
        let base = idx(8 * g);
        v.extend_from_slice(&(base as u32).to_le_bytes()[..3]);
        for j in 1..8 {
            v.push((idx(8 * g + j) - base) as u8);
        }
    }
    while v.len() % 8 != 0 {
        v.push(0);
    }
    for r in &records {
        v.extend_from_slice(r);
    }
    (stored, v)
}

/// Builds the whole package. `encrypt`: Some((sha3, new_crypt)) encrypts the outer image.
pub fn build(encrypt: Option<(bool, bool)>) -> (Vec<u8>, Inner) {
    let param = format!(r#"{{"titleId":"TEST00001","contentId":"{CID}"}}"#).into_bytes();
    build_with(encrypt, CID, param, "eboot.bin", 0)
}

/// `build` with another content ID (36 characters), param.json, first file of the root (a game's
/// `eboot.bin`, an add-on's content) and content type.
fn build_with(encrypt: Option<(bool, bool)>, cid: &str, param: Vec<u8>, first: &'static str, content_type: u32) -> (Vec<u8>, Inner) {
    assert_eq!(cid.len(), 36);
    let inner = inner_image(first);
    let (stored, layout) = store(&inner);
    let n = stored.len().div_ceil(BS);
    let (lb, sb, it, rd, ud) = (n, n + 1, n + 2, n + 3, n + 4);
    let nblocks = n + 5;
    let mut outer = vec![0u8; nblocks * BS];
    put(&mut outer, 0, &stored);
    put(&mut outer, lb * BS, &layout);
    let seed: [u8; 16] = if encrypt.is_some() { *b"0123456789abcdef" } else { *PLAIN_SEED };
    put(&mut outer, sb * BS, &superblock(0x9, BS as u32, 4, nblocks as u64, &seed));
    // S32 inodes
    let inode = |mode: u16, size: u64, blocks: u32, db0: i32| {
        let mut b = vec![0u8; 0x2C8];
        b[0..2].copy_from_slice(&mode.to_le_bytes());
        b[8..16].copy_from_slice(&size.to_le_bytes());
        b[0x60..0x64].copy_from_slice(&blocks.to_le_bytes());
        b[0x64 + 32..0x64 + 36].copy_from_slice(&db0.to_le_bytes());
        b[0x64 + 36 + 32..0x64 + 36 + 36].copy_from_slice(&(-1i32).to_le_bytes());
        b
    };
    let root = [dirent(0, 4, "."), dirent(0, 5, ".."), dirent(1, DIRENT_DIR, "uroot")].concat();
    let uroot = [dirent(1, 4, "."), dirent(0, 5, ".."), dirent(2, DIRENT_FILE, "pfs_image.dat"), dirent(3, DIRENT_FILE, "naps_pkg_layout.dat")].concat();
    let inodes = [
        inode(0x416D, BS as u64, 1, rd as i32),
        inode(0x416D, BS as u64, 1, ud as i32),
        inode(0x816D, stored.len() as u64, n as u32, 0),
        inode(0x816D, layout.len() as u64, 1, lb as i32),
    ]
    .concat();
    put(&mut outer, it * BS, &inodes);
    put(&mut outer, rd * BS, &root);
    put(&mut outer, ud * BS, &uroot);
    if let Some((sha3, new_crypt)) = encrypt {
        let ekpfs = crypto::compute_keys(cid, DEFAULT_PASSCODE, 1, sha3).unwrap();
        let (t, d) = crypto::pfs_gen_enc_key(&ekpfs, &seed, new_crypt);
        let x = Xts::new(&t, &d);
        for (b, chunk) in outer.chunks_mut(BS).enumerate() {
            if b == sb {
                continue;
            }
            let unit = if b < n { b as u64 } else { 0x8000_0000_0000 | b as u64 };
            x.encrypt_unit(chunk, unit);
        }
    }

    // The file: FIH, outer image, metadata container.
    let pfs_offset = BS;
    let cnt_offset = pfs_offset + outer.len();
    let mut cnt = vec![0u8; 0x1000];
    put(&mut cnt, 0, &[0x7F, b'C', b'N', b'T']);
    put(&mut cnt, 0x40, cid.as_bytes());
    put(&mut cnt, 0x74, &content_type.to_be_bytes());
    let names = b"\0param.json\0icon0.png\0";
    let icon = [&b"\x89PNG\r\n\x1a\n"[..], &pattern(1000, 9)].concat();
    // the protected nptitle.dat, encrypted as a SHA-256 package would
    let npt_plain = [&b"NPTD"[..], &pattern(60, 3)].concat();
    let mut entries: Vec<(u32, u32, u32, u32, Vec<u8>)> = vec![
        (0x0200, 0, 0x4000_0000, 0, names.to_vec()),
        (0x2000, 1, 0, 0, param),
        (0x1200, 12, 0x0800_0000, 0, icon),
    ];
    let mut data_at = 0x1000u32;
    let mut table = Vec::new();
    let mut body = Vec::new();
    let npt_off = {
        let mut o = data_at;
        for e in &entries {
            o += (e.4.len() as u32).div_ceil(16) * 16;
        }
        o
    };
    let npt_row = crate::cnt::Entry { id: 0x0402, name: String::new(), flags1: 0x8000_0000, flags2: 3 << 12, offset: npt_off as u64, size: 64, name_offset: 0 };
    let npt_enc = {
        use aes::Aes128;
        use aes::cipher::{BlockEncryptMut, KeyIvInit, block_padding::NoPadding};
        use sha2::Digest;
        let seed = crypto::compute_keys(cid, DEFAULT_PASSCODE, 3, false).unwrap();
        let mut row = [0u8; 32];
        for (k, v) in [0x0402u32, 0, 0x8000_0000, 3 << 12, npt_off, 64].into_iter().enumerate() {
            row[k * 4..k * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        let digest = sha2::Sha256::digest([&row[..], &seed[..]].concat());
        let mut buf = npt_plain.clone();
        let enc = cbc::Encryptor::<Aes128>::new(digest[16..32].into(), digest[..16].into());
        enc.encrypt_padded_mut::<NoPadding>(&mut buf, 64).unwrap().to_vec()
    };
    entries.push((npt_row.id, 0, npt_row.flags1, npt_row.flags2, npt_enc));
    for (id, name, f1, f2, data) in &entries {
        let size = if *id == 0x0402 { 64 } else { data.len() as u32 };
        for v in [*id, *name, *f1, *f2, data_at, size, 0, 0] {
            table.extend_from_slice(&v.to_be_bytes());
        }
        let mut d = data.clone();
        d.resize(data.len().div_ceil(16) * 16, 0);
        body.extend_from_slice(&d);
        data_at += d.len() as u32;
    }
    put(&mut cnt, 0x10, &(entries.len() as u32).to_be_bytes());
    put(&mut cnt, 0x18, &0x600u32.to_be_bytes());
    put(&mut cnt, 0x600, &table);
    cnt.extend_from_slice(&body);

    let mut file = vec![0u8; pfs_offset];
    put(&mut file, 0, &[0x7F, b'F', b'I', b'H', 1, 0, 3, 0]);
    put(&mut file, 0x10, &(pfs_offset as u64).to_le_bytes());
    put(&mut file, 0x18, &(outer.len() as u64).to_le_bytes());
    put(&mut file, 0x20, &((pfs_offset + sb * BS) as u64).to_le_bytes());
    put(&mut file, 0x58, &(cnt_offset as u64).to_le_bytes());
    file.extend_from_slice(&outer);
    file.extend_from_slice(&cnt);
    (file, inner)
}

/// Writes the synthetic package (its outer image in the clear) to `path`; the inner image's files
/// (path from the package's root, contents), for checks. Its metadata adds `sce_sys/param.json`
/// (title id TEST00001), `sce_sys/icon0.png` and `sce_sys/nptitle.dat`.
pub fn write(path: &std::path::Path) -> std::io::Result<Vec<(String, Vec<u8>)>> {
    let (bytes, inner) = build(None);
    std::fs::write(path, bytes)?;
    Ok(inner.files.into_iter().map(|(p, _, d)| (p.to_string(), d)).collect())
}

/// Writes a synthetic add-on package to `path`: content ID `cid` (36 characters), no `eboot.bin`
/// (its first file is `dlc0.pak`), content type 0x21 (as two real DLC packages have), and a
/// param.json with `titleName` `name` and no `applicationCategoryType`; `param` false leaves
/// param.json out (the package's header still names it).
pub fn write_addon(path: &std::path::Path, cid: &str, name: &str, param: bool) -> std::io::Result<()> {
    let json = if param {
        format!(r#"{{"contentId":"{cid}","titleId":"{}","localizedParameters":{{"defaultLanguage":"en-US","en-US":{{"titleName":"{name}"}}}}}}"#, &cid[7..16])
    } else {
        String::new()
    };
    std::fs::write(path, build_with(None, cid, json.into_bytes(), "dlc0.pak", 0x21).0)
}

/// A test's file in a folder of its own, both removed at the end of the test, passed or not.
#[cfg(test)]
struct Temp(PathBuf);
#[cfg(test)]
impl std::ops::Deref for Temp {
    type Target = std::path::Path;
    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}
#[cfg(test)]
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(self.0.parent().unwrap());
    }
}
#[cfg(test)]
fn temp(name: &str, bytes: &[u8]) -> Temp {
    let dir = std::env::temp_dir().join(format!("ps5pkg-synth-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = Temp(dir.join(name));
    std::fs::write(&*p, bytes).unwrap();
    p
}

#[cfg(test)]
fn check_package(p: &Package, inner: &Inner) {
    assert_eq!(p.content_id(), CID);
    assert_eq!(p.title_id(), "TEST00001");
    let mut want: Vec<String> = inner.files.iter().map(|f| f.0.to_string()).collect();
    want.extend(["sce_sys/param.json", "sce_sys/icon0.png", "sce_sys/nptitle.dat"].map(String::from));
    want.sort();
    assert_eq!(p.files_under(0), want);
    for (path, _, data) in &inner.files {
        let n = p.lookup(path).unwrap_or_else(|| panic!("{path} not found"));
        assert!(p.is_file(n) && !p.is_dir(n));
        assert_eq!(p.file_size(n), data.len() as u64);
        assert_eq!(&p.read_all(n).unwrap(), data, "{path}");
    }
    // Case and separators as zar.rs takes them.
    assert_eq!(p.lookup("DATA\\A.TXT"), p.lookup("data/a.txt"));
    assert_eq!(p.lookup(""), Some(0));
    assert!(p.is_dir(0) && p.is_dir(p.lookup("sce_sys").unwrap()));
    assert_eq!(p.lookup("nope"), None);
    let root: Vec<(String, bool)> = p.list(0).into_iter().map(|d| (d.name, d.dir)).collect();
    assert_eq!(root, [("eboot.bin", false), ("data", true), ("sce_sys", true), ("zeros.bin", false)].map(|(a, b)| (a.to_string(), b)));
    let sce: Vec<String> = p.list(p.lookup("sce_sys").unwrap()).into_iter().map(|d| d.name).collect();
    assert_eq!(sce, ["about.txt", "param.json", "icon0.png", "nptitle.dat"]);

    // Reads at any offset, across span boundaries (eboot.bin spans 0x40000), short at the end.
    let eboot = p.lookup("eboot.bin").unwrap();
    let data = &inner.files[0].2;
    for (off, len) in [(0usize, 1usize), (0x3FFF0, 0x20), (0x3FFFF, 2), (123_456, 70_000), (299_990, 100), (300_000, 10)] {
        let mut b = vec![0u8; len];
        let n = p.read_at(eboot, off as u64, &mut b).unwrap();
        let end = (off + len).min(data.len());
        assert_eq!(n, end.saturating_sub(off));
        assert_eq!(&b[..n], &data[off.min(end)..end]);
    }
    assert!(p.read_at(0, 0, &mut [0u8; 4]).is_err());
    assert!(p.read_at(9999, 0, &mut [0u8; 4]).is_err());

    // The metadata container.
    let pj = p.read_all(p.lookup("sce_sys/param.json").unwrap()).unwrap();
    assert!(pj.starts_with(b"{\"titleId\""));
    let icon = p.read_all(p.lookup("sce_sys/icon0.png").unwrap()).unwrap();
    assert!(icon.starts_with(b"\x89PNG\r\n\x1a\n"));
    let npt = p.read_all(p.lookup("sce_sys/nptitle.dat").unwrap()).unwrap();
    assert_eq!(npt.len(), 64);
    assert!(npt.starts_with(b"NPTD"));
    assert_eq!(p.entries().len(), 4);
    assert_eq!(p.read_entry(p.entry(0x2000).unwrap()).unwrap(), pj);

    // Many threads at once.
    std::thread::scope(|s| {
        for t in 0..8u64 {
            s.spawn(move || {
                for k in 0..200u64 {
                    let off = (t * 7919 + k * 104_729) % 299_000;
                    let mut b = [0u8; 900];
                    let n = p.read_at(eboot, off, &mut b).unwrap();
                    assert_eq!(&b[..n], &data[off as usize..off as usize + n]);
                }
            });
        }
    });
}

#[test]
fn synthetic_plain_package() {
    let (bytes, inner) = build(None);
    let path = temp("plain.pkg", &bytes);
    let p = Package::open(&path).unwrap();
    assert!(!p.outer_encrypted());
    assert_eq!(p.inner_image_size(), inner.image.len() as u64);
    check_package(&p, &inner);
}

#[test]
fn synthetic_encrypted_package() {
    for combo in [(true, true), (false, false)] {
        let (bytes, inner) = build(Some(combo));
        let path = temp(&format!("enc-{}-{}.pkg", combo.0, combo.1), &bytes);
        let p = Package::open(&path).unwrap();
        assert!(p.outer_encrypted());
        check_package(&p, &inner);
        let e = Package::open_with_passcode(&path, "11111111111111111111111111111111").err().unwrap();
        assert!(e.to_string().contains("passcode"), "{e}");
    }
}

#[test]
fn cut_short_and_damaged_packages_are_errors_not_panics() {
    let (bytes, _) = build(None);
    // Cut short anywhere: an error (the container sits at the end).
    for cut in [0x100, 0x10000, bytes.len() / 2, bytes.len() - 0x800, bytes.len() - 1] {
        let path = temp("cut.pkg", &bytes[..cut]);
        assert!(Package::open(&path).is_err(), "cut at {cut}");
    }
    // Corrupt bytes in every structure: open and read fail cleanly or succeed, never panic.
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let hot: Vec<usize> = {
        // the FIH header, the layout, the outer superblock/inodes/dirs, the container, the inner metadata
        let n = bytes.len();
        let mut v: Vec<usize> = (0..0x100).collect();
        let outer_end = u64::from_le_bytes(bytes[0x58..0x60].try_into().unwrap()) as usize;
        v.extend(outer_end - 5 * BS..outer_end - 5 * BS + 0x400);
        v.extend(outer_end - 4 * BS..outer_end - 4 * BS + 0x400);
        v.extend(outer_end - 3 * BS..outer_end - 3 * BS + 0xB00);
        v.extend(outer_end - 2 * BS..outer_end);
        v.extend(outer_end..n);
        v
    };
    let path = temp("fuzz.pkg", &bytes);
    for _ in 0..600 {
        let mut b = bytes.clone();
        for _ in 0..1 + rnd() % 4 {
            let at = hot[(rnd() as usize) % hot.len()];
            b[at] ^= 1 << (rnd() % 8);
        }
        std::fs::write(&*path, &b).unwrap();
        if let Ok(p) = Package::open(&path) {
            for f in p.files_under(0) {
                let n = p.lookup(&f).unwrap();
                let _ = p.read_all(n);
            }
        }
    }
    // The inner image's metadata (superblock, inodes, listings) damaged through the stored image.
    // (Region 3 is stored after region 1's 0x80000 raw bytes and region 2's 8-byte stub.)
    let inner_meta = BS + 0x80000 + 8..BS + 0x80000 + 8 + 0x21000;
    for _ in 0..300 {
        let mut b = bytes.clone();
        let at = inner_meta.start + (rnd() as usize) % (inner_meta.end - inner_meta.start);
        b[at] ^= 1 << (rnd() % 8);
        std::fs::write(&*path, &b).unwrap();
        if let Ok(p) = Package::open(&path) {
            for f in p.files_under(0) {
                let _ = p.read_all(p.lookup(&f).unwrap());
            }
        }
    }
}
