//! The package's outer PFS image: its superblock, inodes and directories, read in place from the
//! package file (plain, or AES-XTS block by block for packages built with a passcode). The outer
//! image holds two files: the stored inner image (`pfs_image.dat`) and its layout
//! (`naps_pkg_layout.dat`).
//!
//! Ported from Packwright.Pkg `PFS/ProsperoPfsReader.cs` and `PFS/ProsperoPfsStructs.cs`
//! ("LibProsperoPkg - A library for building and inspecting PS5 packages. Copyright (C) 2026
//! SvenGDK", GPL-3.0-or-later; based on LibOrbisPkg by maxton, GPL-3.0), `Util/MemoryMapped.cs`
//! (the chunked reader) and `Reader/OuterXtsReader.cs` (Packwright, itsmemac, GPL-3.0).

use crate::crypto::Xts;
use crate::io::{Source, bad, le16, le32, le64};
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

pub(crate) const PFS_MAGIC: u64 = 20130315;
pub(crate) const PFS_VERSION: u64 = 2;
/// The outer image's block (and XTS data unit) size in the packages this reader knows.
pub(crate) const OUTER_BLOCK: u64 = 0x10000;
/// The seed of an outer image stored in the clear.
pub(crate) const PLAIN_SEED: &[u8; 16] = b"PPRPLAIN-NOAUTH!";
/// Signature-plus-pointer records in an indirect block, and inodes, are refused past these.
const MAX_BLOCKS: u64 = 100_000_000;
const MAX_INODES: u64 = 1_000_000;

const MODE_SIGNED: u16 = 0x1;
const MODE_64BIT: u16 = 0x2;

/// The fields of a PFS superblock this reader uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Superblock {
    pub mode: u16,
    pub block_size: u32,
    pub dinode_count: u64,
    pub ndblock: u64,
    pub dinode_block_count: u64,
    /// The indirect blocks of the inode table's own (signed) inode that are in use.
    pub inode_table_indirect: u64,
    pub seed: [u8; 16],
}

/// Parses a PFS superblock (0x400 bytes).
pub(crate) fn parse_superblock(b: &[u8]) -> io::Result<Superblock> {
    if b.len() < 0x400 {
        return Err(bad("an outer superblock is cut short"));
    }
    let (version, magic) = (le64(b, 0), le64(b, 8));
    if version != PFS_VERSION || magic != PFS_MAGIC {
        return Err(bad(format!("the outer image has no PFS superblock (version {version}, magic {magic})")));
    }
    // The inode table's own inode: a signed 64-bit inode at 0x40; its five indirect pointers
    // (signature, then the pointer) start 0x248 into it.
    let ib0 = 0x40 + 0x248;
    let inode_table_indirect = (0..5).filter(|i| (le64(b, ib0 + i * 40 + 32) as i64) > 0).count() as u64;
    let sb = Superblock {
        mode: le16(b, 0x1C),
        block_size: le32(b, 0x20),
        dinode_count: le64(b, 0x30),
        ndblock: le64(b, 0x38),
        dinode_block_count: le64(b, 0x40),
        inode_table_indirect,
        seed: b[0x370..0x380].try_into().unwrap(),
    };
    if !(0x1000..=0x100000).contains(&sb.block_size) || !sb.block_size.is_power_of_two() {
        return Err(bad(format!("the outer image has an implausible block size (0x{:X})", sb.block_size)));
    }
    if sb.dinode_count == 0 || sb.dinode_count > MAX_INODES || sb.dinode_block_count == 0 || sb.dinode_block_count > MAX_INODES {
        return Err(bad("the outer image has an implausible inode count"));
    }
    // (Every block checked against the count then has an offset that fits.)
    if sb.ndblock.checked_mul(sb.block_size as u64).is_none() {
        return Err(bad("the outer image has an implausible block count"));
    }
    Ok(sb)
}

/// Which inode record the image uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InodeKind {
    /// Unsigned 32-bit (0xA8 bytes).
    D32,
    /// Signed 32-bit (0x2C8 bytes): each pointer a 32-byte signature, then 4 bytes.
    S32,
    /// Signed 64-bit (0x310 bytes): each pointer a 32-byte signature, then 8 bytes.
    S64,
}

impl InodeKind {
    pub fn of(mode: u16) -> InodeKind {
        match (mode & MODE_SIGNED != 0, mode & MODE_64BIT != 0) {
            (true, true) => InodeKind::S64,
            (true, false) => InodeKind::S32,
            (false, _) => InodeKind::D32,
        }
    }
    pub fn size(self) -> usize {
        match self {
            InodeKind::D32 => 0xA8,
            InodeKind::S32 => 0x2C8,
            InodeKind::S64 => 0x310,
        }
    }
    /// Bytes of one pointer record (in the inode and in an indirect block) and the pointer's place in it.
    fn pointer(self) -> (usize, usize, bool) {
        match self {
            InodeKind::D32 => (4, 0, false),
            InodeKind::S32 => (36, 32, false),
            InodeKind::S64 => (40, 32, true),
        }
    }
}

/// The fields of an outer inode this reader uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dinode {
    pub mode: u16,
    pub flags: u32,
    pub size: u64,
    pub size_compressed: u64,
    pub blocks: u64,
    pub db: [i64; 12],
    pub ib: [i64; 5],
}

fn read_pointer(b: &[u8], at: usize, kind: InodeKind) -> i64 {
    let (_, within, wide) = kind.pointer();
    if wide { le64(b, at + within) as i64 } else { le32(b, at + within) as i32 as i64 }
}

pub(crate) fn parse_dinode(b: &[u8], kind: InodeKind) -> Dinode {
    let (stride, _, _) = kind.pointer();
    let (blocks, db0) = match kind {
        InodeKind::S64 => (le64(b, 0x60), 0x68),
        _ => (le32(b, 0x60) as u64, 0x64),
    };
    let mut db = [0i64; 12];
    let mut ib = [0i64; 5];
    for (i, v) in db.iter_mut().enumerate() {
        *v = read_pointer(b, db0 + i * stride, kind);
    }
    let ib0 = db0 + 12 * stride;
    for (i, v) in ib.iter_mut().enumerate() {
        *v = read_pointer(b, ib0 + i * stride, kind);
    }
    Dinode { mode: le16(b, 0), flags: le32(b, 4), size: le64(b, 8), size_compressed: le64(b, 0x10), blocks, db, ib }
}

/// A directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dirent {
    pub ino: u32,
    pub kind: i32,
    pub name: String,
}

pub(crate) const DIRENT_FILE: i32 = 2;
pub(crate) const DIRENT_DIR: i32 = 3;

/// The entries of a directory listing: records of (inode u32, type i32, name length i32, record
/// size i32, name), until a zero record size or the end. A record that runs past the end stops it.
pub(crate) fn parse_dirents(b: &[u8]) -> Vec<Dirent> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 0x10 <= b.len() {
        let ino = le32(b, p);
        let kind = le32(b, p + 4) as i32;
        let name_len = le32(b, p + 8) as i32;
        let ent_size = le32(b, p + 12) as i32;
        if ent_size <= 0 {
            break;
        }
        let ent_size = ent_size as usize;
        if name_len < 0 || 0x10 + name_len as usize > ent_size || p + ent_size > b.len() {
            break;
        }
        let raw = &b[p + 0x10..p + 0x10 + name_len as usize];
        let raw = &raw[..raw.iter().position(|&c| c == 0).unwrap_or(raw.len())];
        out.push(Dirent { ino, kind, name: String::from_utf8_lossy(raw).into_owned() });
        p += ent_size;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Reading the outer image

/// How an outer block is stored (packages built with a passcode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum BlockKind {
    /// File data: the XTS unit number is the block index.
    Data = 0,
    /// Filesystem metadata: the block index with bit 47 set.
    Signed = 1,
    /// The superblock: stored in the clear.
    Plain = 2,
}

const SIGNED_FLAG: u64 = 0x8000_0000_0000;
const CRYPT_CACHE: usize = 16;

/// Decrypted blocks by index, and the slot the next one replaces.
type CryptCache = (Vec<(u64, Arc<Vec<u8>>)>, usize);

struct Crypt {
    xts: Xts,
    kinds: Vec<BlockKind>,
    cache: Mutex<CryptCache>,
}

/// The outer image as stored in the package file.
pub(crate) struct OuterImage {
    src: Arc<Source>,
    base: u64,
    size: u64,
    crypt: Option<Crypt>,
}

impl OuterImage {
    pub fn plain(src: Arc<Source>, base: u64, size: u64) -> OuterImage {
        OuterImage { src, base, size, crypt: None }
    }

    pub fn encrypted(src: Arc<Source>, base: u64, size: u64, xts: Xts, kinds: Vec<BlockKind>) -> OuterImage {
        OuterImage { src, base, size, crypt: Some(Crypt { xts, kinds, cache: Mutex::new((Vec::new(), 0)) }) }
    }

    pub fn is_encrypted(&self) -> bool {
        self.crypt.is_some()
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Fills `buf` from `pos` of the outer image.
    pub fn read(&self, pos: u64, buf: &mut [u8]) -> io::Result<()> {
        if pos.checked_add(buf.len() as u64).is_none_or(|e| e > self.size) {
            return Err(bad("a read goes past the end of the outer image"));
        }
        let Some(c) = &self.crypt else {
            return self.src.read_exact_at(buf, self.base + pos);
        };
        let mut done = 0usize;
        while done < buf.len() {
            let p = pos + done as u64;
            let (block, within) = (p / OUTER_BLOCK, (p % OUTER_BLOCK) as usize);
            let take = (OUTER_BLOCK as usize - within).min(buf.len() - done);
            let data = self.block(c, block)?;
            buf[done..done + take].copy_from_slice(&data[within..within + take]);
            done += take;
        }
        Ok(())
    }

    fn block(&self, c: &Crypt, block: u64) -> io::Result<Arc<Vec<u8>>> {
        let kind = *c.kinds.get(block as usize).ok_or_else(|| bad("a read goes past the end of the outer image"))?;
        {
            let cache = c.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, d)) = cache.0.iter().find(|(b, _)| *b == block) {
                return Ok(d.clone());
            }
        }
        let mut data = vec![0u8; OUTER_BLOCK as usize];
        self.src.read_exact_at(&mut data, self.base + block * OUTER_BLOCK)?;
        match kind {
            BlockKind::Plain => {}
            BlockKind::Signed => c.xts.decrypt_unit(&mut data, SIGNED_FLAG | block),
            BlockKind::Data => c.xts.decrypt_unit(&mut data, block),
        }
        let data = Arc::new(data);
        let mut cache = c.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (slots, next) = &mut *cache;
        if slots.len() < CRYPT_CACHE {
            slots.push((block, data.clone()));
        } else {
            slots[*next] = (block, data.clone());
            *next = (*next + 1) % CRYPT_CACHE;
        }
        Ok(data)
    }
}

/// A file of the outer image: where its bytes are.
#[derive(Clone, Debug)]
pub(crate) struct OuterFile {
    pub size: u64,
    /// Byte offset of its first block (all of its bytes when `blocks` is None).
    pub offset: u64,
    pub block_size: u64,
    /// Its blocks when they do not follow one another.
    pub blocks: Option<Vec<u64>>,
}

impl OuterFile {
    /// Fills `buf` from `pos` of the file (the caller keeps within its size).
    pub fn read(&self, img: &OuterImage, pos: u64, buf: &mut [u8]) -> io::Result<()> {
        if pos.checked_add(buf.len() as u64).is_none_or(|e| e > self.size) {
            return Err(bad("a read goes past the end of a file of the outer image"));
        }
        let Some(blocks) = &self.blocks else {
            return img.read(self.offset + pos, buf);
        };
        let mut done = 0usize;
        while done < buf.len() {
            let p = pos + done as u64;
            let (i, within) = ((p / self.block_size) as usize, p % self.block_size);
            let take = ((self.block_size - within) as usize).min(buf.len() - done);
            let b = *blocks.get(i).ok_or_else(|| bad("a file of the outer image is missing blocks"))?;
            img.read(b * self.block_size + within, &mut buf[done..done + take])?;
            done += take;
        }
        Ok(())
    }
}

/// The outer filesystem: every file below `uroot`, by its path.
pub(crate) struct OuterFs {
    pub files: HashMap<String, OuterFile>,
}

/// Reads the outer filesystem whose superblock is `sb_rel` bytes into the image (a PS5 outer image
/// is "data first": its superblock sits after the file data, and block pointers count from the
/// image's start).
pub(crate) fn read_outer_fs(img: &OuterImage, sb_rel: u64) -> io::Result<OuterFs> {
    let mut head = vec![0u8; 0x400];
    img.read(sb_rel, &mut head)?;
    let sb = parse_superblock(&head)?;
    let kind = InodeKind::of(sb.mode);
    let bs = sb.block_size as u64;
    let per_block = (bs as usize) / kind.size();
    if per_block == 0 {
        return Err(bad("the outer image's blocks are too small for its inodes"));
    }
    let mut inodes = Vec::with_capacity(sb.dinode_count.min(4096) as usize);
    let table = sb_rel + bs + bs * sb.inode_table_indirect;
    let mut block = vec![0u8; bs as usize];
    for i in 0..sb.dinode_block_count {
        if inodes.len() as u64 >= sb.dinode_count {
            break;
        }
        img.read(table + bs * i, &mut block)?;
        for j in 0..per_block {
            if inodes.len() as u64 >= sb.dinode_count {
                break;
            }
            inodes.push(parse_dinode(&block[j * kind.size()..(j + 1) * kind.size()], kind));
        }
    }
    let r = Reader { img, sb: &sb, kind, inodes };
    let root = r.dir(0)?;
    let uroot = root
        .iter()
        .find(|d| d.kind == DIRENT_DIR && d.name == "uroot")
        .ok_or_else(|| bad("the outer image has no uroot directory"))?;
    let mut files = HashMap::new();
    let mut stack = vec![(uroot.ino, String::new(), 0usize)];
    let mut seen = std::collections::HashSet::new();
    while let Some((ino, path, depth)) = stack.pop() {
        if !seen.insert(ino) || depth > 64 {
            continue;
        }
        for d in r.dir(ino)? {
            if d.name.is_empty() || d.name == "." || d.name == ".." {
                continue;
            }
            let p = if path.is_empty() { d.name.clone() } else { format!("{path}/{}", d.name) };
            match d.kind {
                DIRENT_FILE => {
                    files.insert(p, r.file(d.ino)?);
                }
                DIRENT_DIR => stack.push((d.ino, p, depth + 1)),
                _ => {}
            }
        }
    }
    Ok(OuterFs { files })
}

struct Reader<'a> {
    img: &'a OuterImage,
    sb: &'a Superblock,
    kind: InodeKind,
    inodes: Vec<Dinode>,
}

impl Reader<'_> {
    fn inode(&self, ino: u32) -> io::Result<&Dinode> {
        self.inodes.get(ino as usize).ok_or_else(|| bad(format!("the outer image names a missing inode ({ino})")))
    }

    fn check_block(&self, block: i64, ino: u32) -> io::Result<u64> {
        if block < 0 || block as u64 >= self.sb.ndblock {
            return Err(bad(format!(
                "outer inode {ino} points outside the image at block {block} (block count {})",
                self.sb.ndblock
            )));
        }
        Ok(block as u64)
    }

    /// A directory's entries (its blocks follow one another from its first).
    fn dir(&self, ino: u32) -> io::Result<Vec<Dirent>> {
        let d = self.inode(ino)?;
        let start = d.db[0];
        if d.blocks < 1 || start < 1 || start as u64 > MAX_BLOCKS || d.blocks > MAX_BLOCKS || d.blocks > 4096 {
            return Err(bad(format!("outer inode {ino} is corrupt")));
        }
        let bs = self.sb.block_size as u64;
        let mut out = Vec::new();
        let mut buf = vec![0u8; bs as usize];
        for x in start as u64..start as u64 + d.blocks {
            self.check_block(x as i64, ino)?;
            self.img.read(x * bs, &mut buf)?;
            out.extend(parse_dirents(&buf));
        }
        Ok(out)
    }

    fn file(&self, ino: u32) -> io::Result<OuterFile> {
        let d = self.inode(ino)?;
        let bs = self.sb.block_size as u64;
        let mut blocks = None;
        if d.blocks > 1 && d.db[1] != -1 {
            if self.kind == InodeKind::D32 {
                return Err(bad("an unsigned outer image has a file in scattered blocks"));
            }
            if d.blocks > MAX_BLOCKS {
                return Err(bad(format!("outer inode {ino} has too many blocks")));
            }
            let n = d.blocks as usize;
            let mut list = Vec::with_capacity(n);
            for &b in d.db.iter().take(n) {
                list.push(self.check_block(b, ino)?);
            }
            for (level, &ib) in d.ib.iter().enumerate() {
                if list.len() >= n {
                    break;
                }
                self.indirect(ib, level as u32 + 1, ino, n, &mut list)?;
            }
            if list.len() != n {
                return Err(bad(format!("outer inode {ino} has {n} data blocks but only {} block pointers", list.len())));
            }
            if list.windows(2).any(|w| w[0] + 1 != w[1]) {
                blocks = Some(list);
            }
        }
        let start = self.check_block(d.db[0], ino)?;
        let f = OuterFile { size: d.size, offset: start * bs, block_size: bs, blocks };
        let span = match &f.blocks {
            Some(b) => b.len() as u64 * bs,
            None => self.sb.ndblock.saturating_sub(start) * bs,
        };
        if f.size > span || f.blocks.is_none() && f.offset + f.size > self.img.size() {
            return Err(bad(format!("outer inode {ino} reaches past the end of the image")));
        }
        Ok(f)
    }

    fn indirect(&self, block: i64, level: u32, ino: u32, n: usize, list: &mut Vec<u64>) -> io::Result<()> {
        if block == 0 {
            return Err(bad(format!("outer inode {ino} has a missing level-{level} indirect block")));
        }
        let b = self.check_block(block, ino)?;
        let bs = self.sb.block_size as usize;
        let mut buf = vec![0u8; bs];
        self.img.read(b * bs as u64, &mut buf)?;
        let (stride, _, _) = self.kind.pointer();
        for i in 0..bs / stride {
            if list.len() >= n {
                break;
            }
            let p = read_pointer(&buf, i * stride, self.kind);
            if level == 1 {
                list.push(self.check_block(p, ino)?);
            } else {
                self.indirect(p, level - 1, ino, n, list)?;
            }
        }
        Ok(())
    }
}

/// Builders of PFS structures for the synthetic test package (`testpkg`), also compiled for
/// other crates' tests with the `testpkg` feature.
#[cfg(any(test, feature = "testpkg"))]
pub(crate) mod build {
    use super::*;

    pub fn superblock(mode: u16, bs: u32, dinodes: u64, ndblock: u64, seed: &[u8; 16]) -> Vec<u8> {
        let mut b = vec![0u8; 0x400];
        b[0..8].copy_from_slice(&PFS_VERSION.to_le_bytes());
        b[8..16].copy_from_slice(&PFS_MAGIC.to_le_bytes());
        b[0x1C..0x1E].copy_from_slice(&mode.to_le_bytes());
        b[0x20..0x24].copy_from_slice(&bs.to_le_bytes());
        b[0x30..0x38].copy_from_slice(&dinodes.to_le_bytes());
        b[0x38..0x40].copy_from_slice(&ndblock.to_le_bytes());
        b[0x40..0x48].copy_from_slice(&1u64.to_le_bytes());
        b[0x370..0x380].copy_from_slice(seed);
        b
    }

    pub fn dirent(ino: u32, kind: i32, name: &str) -> Vec<u8> {
        let size = (name.len() + 17).div_ceil(8) * 8;
        let mut v = vec![0u8; size];
        v[0..4].copy_from_slice(&ino.to_le_bytes());
        v[4..8].copy_from_slice(&kind.to_le_bytes());
        v[8..12].copy_from_slice(&(name.len() as u32).to_le_bytes());
        v[12..16].copy_from_slice(&(size as u32).to_le_bytes());
        v[16..16 + name.len()].copy_from_slice(name.as_bytes());
        v
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    pub use super::build::{dirent, superblock};

    #[test]
    fn superblock_fields() {
        let mut b = superblock(0xB, 0x10000, 5, 100, PLAIN_SEED);
        // one indirect block of the inode table in use
        b[0x40 + 0x248 + 32..0x40 + 0x248 + 40].copy_from_slice(&7u64.to_le_bytes());
        let sb = parse_superblock(&b).unwrap();
        assert_eq!((sb.mode, sb.block_size, sb.dinode_count, sb.ndblock, sb.inode_table_indirect), (0xB, 0x10000, 5, 100, 1));
        assert_eq!(&sb.seed, PLAIN_SEED);
        assert_eq!(InodeKind::of(sb.mode), InodeKind::S64);
        assert_eq!(InodeKind::of(0x9), InodeKind::S32);
        assert_eq!(InodeKind::of(0x8), InodeKind::D32);
        b[8] ^= 1;
        assert!(parse_superblock(&b).is_err());
        assert!(parse_superblock(&superblock(0, 3, 1, 1, PLAIN_SEED)).is_err());
    }

    #[test]
    fn dinode_layouts() {
        let mut s32 = vec![0u8; 0x2C8];
        s32[0..2].copy_from_slice(&0x8000u16.to_le_bytes());
        s32[8..16].copy_from_slice(&12345u64.to_le_bytes());
        s32[0x60..0x64].copy_from_slice(&3u32.to_le_bytes());
        for i in 0..12 {
            let at = 0x64 + i * 36 + 32;
            s32[at..at + 4].copy_from_slice(&(i as i32 * 10 - 1).to_le_bytes());
        }
        let at = 0x64 + 12 * 36 + 32;
        s32[at..at + 4].copy_from_slice(&99i32.to_le_bytes());
        let d = parse_dinode(&s32, InodeKind::S32);
        assert_eq!((d.mode, d.size, d.blocks, d.db[0], d.db[1], d.ib[0]), (0x8000, 12345, 3, -1, 9, 99));

        let mut s64 = vec![0u8; 0x310];
        s64[0x60..0x68].copy_from_slice(&2u64.to_le_bytes());
        s64[0x68 + 32..0x68 + 40].copy_from_slice(&77u64.to_le_bytes());
        s64[0x248 + 32..0x248 + 40].copy_from_slice(&88u64.to_le_bytes());
        let d = parse_dinode(&s64, InodeKind::S64);
        assert_eq!((d.blocks, d.db[0], d.ib[0]), (2, 77, 88));

        let mut d32 = vec![0u8; 0xA8];
        d32[0x64..0x68].copy_from_slice(&5i32.to_le_bytes());
        d32[0x94..0x98].copy_from_slice(&6i32.to_le_bytes());
        let d = parse_dinode(&d32, InodeKind::D32);
        assert_eq!((d.db[0], d.ib[0]), (5, 6));
    }

    #[test]
    fn dirents() {
        let mut b = [dirent(1, 4, "."), dirent(0, 5, ".."), dirent(3, DIRENT_FILE, "pfs_image.dat"), dirent(4, DIRENT_DIR, "sub")].concat();
        b.extend_from_slice(&[0u8; 32]);
        let d = parse_dirents(&b);
        assert_eq!(d.len(), 4);
        assert_eq!(d[2], Dirent { ino: 3, kind: DIRENT_FILE, name: "pfs_image.dat".into() });
        // A record that runs past the end stops the listing instead of panicking.
        let mut cut = dirent(9, DIRENT_FILE, "longname");
        cut[12..16].copy_from_slice(&4096u32.to_le_bytes());
        assert!(parse_dirents(&cut).is_empty());
    }
}
