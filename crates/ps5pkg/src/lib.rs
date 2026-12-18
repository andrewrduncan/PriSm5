//! PS5 game packages (`.pkg`, finalized "FIH" images), read in place: open the package, list its
//! file tree, read any file at any offset. Nothing is extracted; a read decodes only the blocks
//! it touches, and many threads can read at once (positioned reads, no shared seek cursor).
//!
//! A package is a 0x10000-byte FIH header, an outer PFS image holding the stored inner image
//! (`pfs_image.dat`) and its layout (`naps_pkg_layout.dat`), then the "CNT" metadata container
//! (param.json, icons, trophies...). The inner image is a PFS filesystem whose blocks are stored
//! raw, Kraken-compressed or deduplicated; the layout says where each block is stored and which
//! logical range it expands to.
//!
//! The package's files are its inner filesystem below `uroot`, plus the metadata container's
//! title files under `sce_sys` where the inner image lacks them, so the tree is what an extracted
//! title folder holds.
//!
//! Reading: raw blocks are read straight into the caller's buffer (neighbouring ones with one
//! read); a read that covers whole compressed blocks decodes them straight into the buffer, on
//! several threads for a large read (`set_threads`); a read that takes part of a compressed block
//! keeps the decoded block in a sharded cache (`set_cache_mib`, 64 MiB by default), and when
//! such reads walk a file in order the next blocks are decoded ahead on a background thread.
//! Opening reads the headers, the layout's block records (24 bytes kept per block) and the inner
//! filesystem's metadata, nothing else.
//!
//! Supported: debug/"fake" packages whose outer image is stored in the clear (its seed
//! `PPRPLAIN-NOAUTH!`) or encrypted with a passcode (the debug passcode of 32 zeros by default).
//! Not supported: retail packages (their key is not available), patch images (LIH header), bare
//! metadata containers, and layout blocks that use the NAPS byte shuffle or a delta predictor.
//!
//! # Sources and credits
//!
//! This is a Rust port of the reading side of the package engine of **Packwright** by itsmemac
//! (<https://github.com/itsmemac/Packwright>, `src/Packwright.Pkg`, GPL-3.0), a modified version of
//! **PS5 PKG Tool** by pearlxcore (<https://github.com/pearlxcore/PS5PkgTool>, GPL-3.0). The engine
//! builds on the format work and source of **LibProsperoPKG** by SvenGDK
//! (<https://github.com/SvenGDK/LibProsperoPKG>, Copyright (C) 2026 SvenGDK, GPL-3.0-or-later),
//! which contains code derived from **LibOrbisPkg** by maxton
//! (<https://github.com/maxton/LibOrbisPkg>, GPL-3.0). The Kraken decoder (`kraken.rs`) follows the
//! "ooz" decoder by Powzix (<https://github.com/powzix/ooz>, GPL-3.0) as LibProsperoPKG translated it.
//! Each module names the files it was ported from and keeps their copyright lines.
//!
//! This crate is part of PriSm5 and is licensed GPL-3.0-or-later.

mod cnt;
mod crypto;
mod io;
// (Packages use `kraken::decode_block`, for headerless block payloads; its self-framed
// `decompress` is not needed here.)
#[allow(dead_code)]
mod kraken;
mod mount;
mod naps;
mod pfs;
/// A small synthetic package built byte by byte, for tests here and, with the `testpkg`
/// feature, for other crates' tests (`testpkg::build`, `testpkg::write`).
#[cfg(any(test, feature = "testpkg"))]
pub mod testpkg;
mod tree;

pub use cnt::Entry;
pub use crypto::DEFAULT_PASSCODE;

use crate::io::{Source, bad, unsupported};
use cnt::{CNT_HEADER_SIZE, FIH_HEADER_SIZE};
use mount::Mount;
use pfs::{BlockKind, OUTER_BLOCK, OuterFs, OuterImage, PLAIN_SEED};
use std::collections::HashMap;
use std::io as stdio;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

/// What a directory holds: a name, whether it is a directory, a file's size (0 for a directory),
/// its write time (the package file's own: the format keeps none that matter here).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub modified: Option<SystemTime>,
}

#[derive(Clone, Debug)]
enum Kind {
    Dir { children: Vec<u32> },
    /// A file of the inner image: its logical offset and size.
    File { offset: u64, size: u64 },
    /// A metadata entry shown as a file under `sce_sys` (its index in `entries`).
    Entry { index: usize, size: u64 },
}

#[derive(Clone, Debug)]
struct Node {
    name: String,
    kind: Kind,
}

/// An open package. `Send + Sync`: share it (in an `Arc`) and read from any thread.
pub struct Package {
    path: PathBuf,
    src: Arc<Source>,
    modified: Option<SystemTime>,
    format_version: u16,
    content_id: String,
    content_type: u32,
    drm_type: u32,
    content_flags: u32,
    cnt_offset: u64,
    entries: Vec<Entry>,
    passcode: String,
    publisher: bool,
    /// Protected entries shown under `sce_sys`, decrypted at open (they are small).
    decrypted: HashMap<usize, Arc<Vec<u8>>>,
    mount: Arc<Mount>,
    nodes: Vec<Node>,
    /// Every node by its path from the root (lower case, `/` between names; the root is "").
    by_path: HashMap<String, u32>,
}

/// A relative path's names, `/` or `\` between them, empty ones and `.` skipped.
fn parts(path: &str) -> impl Iterator<Item = &str> {
    path.split(['/', '\\']).filter(|p| !p.is_empty() && *p != ".")
}

/// A path's key in `by_path`: its names in lower case (ASCII letters), `/` between them.
fn key(path: &str) -> String {
    parts(path).map(|p| p.to_ascii_lowercase()).collect::<Vec<_>>().join("/")
}

fn not_a_file() -> stdio::Error {
    stdio::Error::new(stdio::ErrorKind::NotFound, "not a file in the package")
}

impl Package {
    /// Opens a package: its headers and metadata container read, its outer image opened, its
    /// inner filesystem's tree read. Errors say why a file is not usable: not a PS5 package, a
    /// retail (encrypted) package, a patch image, or a damaged or cut-short package.
    pub fn open(path: &Path) -> stdio::Result<Package> {
        Package::open_with_passcode(path, DEFAULT_PASSCODE)
    }

    /// Opens a package built with a passcode other than the debug one (32 characters).
    pub fn open_with_passcode(path: &Path, passcode: &str) -> stdio::Result<Package> {
        let (src, md) = Source::open(path)?;
        let src = Arc::new(src);
        let len = src.len();
        let mut fih = vec![0u8; FIH_HEADER_SIZE];
        if len < FIH_HEADER_SIZE as u64 {
            return Err(bad("the file is too small to be a PS5 package"));
        }
        src.read_exact_at(&mut fih, 0)?;
        let fih = cnt::parse_fih(&fih, len)?;

        let mut head = vec![0u8; CNT_HEADER_SIZE];
        src.read_exact_at(&mut head, fih.cnt_offset)?;
        let header = cnt::parse_cnt_header(&head)?;
        let (table_at, table_len) = cnt::entry_table_span(&header, fih.cnt_offset, len)?;
        let mut table = vec![0u8; table_len];
        src.read_exact_at(&mut table, table_at)?;
        let mut names = Vec::new();
        if let Some((off, size)) = cnt::name_table_of(&table) {
            names = vec![0u8; size];
            src.read_exact_at(&mut names, fih.cnt_offset + off)?;
        }
        let entries = cnt::parse_entries(&table, &names);
        // (An entry past the end of the file: the package was cut short.)
        for e in &entries {
            let stored = if e.is_encrypted() { (e.size + 15) & !15 } else { e.size };
            if fih.cnt_offset.checked_add(e.offset).and_then(|a| a.checked_add(stored)).is_none_or(|end| end > len) {
                return Err(bad(format!("metadata entry 0x{:04X} lies past the end of the file (cut short?)", e.id)));
            }
        }
        let publisher = entries.iter().any(|e| e.id == 0x0010 && e.size >= 2944);
        let content_id = header.content_id.clone();

        let (outer, fs) = open_outer(&src, &fih, &content_id, passcode)?;
        let image = fs.files.get("pfs_image.dat").cloned().ok_or_else(|| bad("it has no inner image (pfs_image.dat)"))?;
        let layout_file = fs.files.get("naps_pkg_layout.dat").cloned().ok_or_else(|| bad("it has no layout file (naps_pkg_layout.dat)"))?;
        if layout_file.size > 1 << 30 {
            return Err(bad("its layout file is implausibly large"));
        }
        // (Only from past its outer-block records, which only the download stream uses.)
        let mut head = [0u8; 16];
        if layout_file.size < 16 {
            return Err(bad("its layout file is too small"));
        }
        layout_file.read(&outer, 0, &mut head)?;
        let from = (naps::Layout::needed_from(&head) as u64).min(layout_file.size);
        let mut layout = vec![0u8; (layout_file.size - from) as usize];
        layout_file.read(&outer, from, &mut layout)?;
        let layout = naps::Layout::parse_from(&head, &layout, from as usize)?;
        let mount = Arc::new(Mount::new(outer, image, &layout)?);
        drop(layout);
        mount.start_read_ahead();
        let found = tree::read_tree(&mount)?;

        let mut p = Package {
            path: path.to_path_buf(),
            src,
            modified: md.modified().ok(),
            format_version: fih.format_version,
            content_id,
            content_type: header.content_type,
            drm_type: header.drm_type,
            content_flags: header.content_flags,
            cnt_offset: fih.cnt_offset,
            entries,
            passcode: passcode.to_string(),
            publisher,
            decrypted: HashMap::new(),
            mount,
            nodes: Vec::new(),
            by_path: HashMap::new(),
        };
        p.build_tree(found);
        p.overlay_entries();
        Ok(p)
    }

    fn build_tree(&mut self, found: Vec<tree::Found>) {
        let mut nodes = Vec::with_capacity(found.len() + 1);
        nodes.push(Node { name: String::new(), kind: Kind::Dir { children: Vec::new() } });
        let mut by_path = HashMap::with_capacity(found.len() + 1);
        by_path.insert(String::new(), 0u32);
        let mut paths: Vec<String> = vec![String::new()];
        for f in found {
            let id = nodes.len() as u32;
            let (parent, name, kind) = match f {
                tree::Found::Dir { parent, name } => (parent, name, Kind::Dir { children: Vec::new() }),
                tree::Found::File { parent, name, size, offset } => (parent, name, Kind::File { offset, size }),
            };
            if let Kind::Dir { children } = &mut nodes[parent as usize].kind {
                children.push(id);
            }
            let pp = &paths[parent as usize];
            let path = if pp.is_empty() { name.to_ascii_lowercase() } else { format!("{pp}/{}", name.to_ascii_lowercase()) };
            by_path.entry(path.clone()).or_insert(id);
            paths.push(path);
            nodes.push(Node { name, kind });
        }
        self.nodes = nodes;
        self.by_path = by_path;
    }

    /// The metadata container's title files, under `sce_sys`, where the inner image lacks them.
    fn overlay_entries(&mut self) {
        for index in 0..self.entries.len() {
            let e = &self.entries[index].clone();
            let Some(name) = e.file_name().filter(|_| !e.is_system()) else { continue };
            let path = format!("sce_sys/{name}");
            if self.lookup(&path).is_some() || self.check_entry(e).is_err() {
                continue;
            }
            let size = if e.is_encrypted() {
                match self.read_entry(e) {
                    Ok(v) => {
                        let n = v.len() as u64;
                        self.decrypted.insert(index, Arc::new(v));
                        n
                    }
                    Err(_) => continue,
                }
            } else {
                e.size
            };
            // (Its directories made as needed, then the file.)
            let mut dir = 0u32;
            let mut so_far = String::new();
            let names: Vec<String> = parts(&path).map(str::to_string).collect();
            for (k, n) in names.iter().enumerate() {
                so_far = if so_far.is_empty() { n.to_ascii_lowercase() } else { format!("{so_far}/{}", n.to_ascii_lowercase()) };
                if let Some(&existing) = self.by_path.get(&so_far) {
                    dir = existing;
                    continue;
                }
                let id = self.nodes.len() as u32;
                let kind = if k + 1 == names.len() { Kind::Entry { index, size } } else { Kind::Dir { children: Vec::new() } };
                if let Kind::Dir { children } = &mut self.nodes[dir as usize].kind {
                    children.push(id);
                } else {
                    break; // (a file where a directory should be: leave it out)
                }
                self.nodes.push(Node { name: n.clone(), kind });
                self.by_path.insert(so_far.clone(), id);
                dir = id;
            }
        }
    }

    fn check_entry(&self, e: &Entry) -> stdio::Result<u64> {
        let stored = if e.is_encrypted() { (e.size + 15) & !15 } else { e.size };
        let at = self.cnt_offset.checked_add(e.offset).ok_or_else(|| bad("a metadata entry lies past the end of the file"))?;
        if at.checked_add(stored).is_none_or(|end| end > self.src.len()) {
            return Err(bad(format!("metadata entry 0x{:04X} lies past the end of the file", e.id)));
        }
        if stored > 1 << 30 {
            return Err(bad(format!("metadata entry 0x{:04X} is too large to read into memory", e.id)));
        }
        Ok(at)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The package file's size.
    pub fn size(&self) -> u64 {
        self.src.len()
    }

    /// The package file's write time, which its entries report as theirs.
    pub fn modified(&self) -> Option<SystemTime> {
        self.modified
    }

    /// The content id from the metadata container (`UP1004-PPSA38500_00-...`).
    pub fn content_id(&self) -> &str {
        &self.content_id
    }

    /// The title id inside the content id (`PPSA38500`), "" when the content id has none.
    pub fn title_id(&self) -> &str {
        cnt::title_id_of(&self.content_id)
    }

    /// The FIH header's format version.
    pub fn format_version(&self) -> u16 {
        self.format_version
    }

    /// The metadata container's content type, DRM type and content flags, as stored.
    pub fn content_type(&self) -> u32 {
        self.content_type
    }
    pub fn drm_type(&self) -> u32 {
        self.drm_type
    }
    pub fn content_flags(&self) -> u32 {
        self.content_flags
    }

    /// True when the outer image is encrypted with the passcode (else stored in the clear).
    pub fn outer_encrypted(&self) -> bool {
        self.mount.outer_encrypted()
    }

    /// The size of the cache of decoded blocks, in MiB (default 64; 0 turns it off). Reads that
    /// take part of a compressed block keep the block here, so nearby reads do not decode it again.
    pub fn set_cache_mib(&self, mib: usize) {
        self.mount.set_cache_bytes(mib << 20);
    }

    /// How many threads decode the blocks of one large read (default: the processors, at most 8;
    /// 1: the reading thread alone).
    pub fn set_threads(&self, n: usize) {
        self.mount.set_threads(n);
    }

    /// The size of the expanded inner image.
    pub fn inner_image_size(&self) -> u64 {
        self.mount.size()
    }

    /// The node at a path from the root (`/` or `\` between names; letters' case ignored; "" is
    /// the root).
    pub fn lookup(&self, path: &str) -> Option<u32> {
        self.by_path.get(&key(path)).copied()
    }

    pub fn is_file(&self, node: u32) -> bool {
        self.nodes.get(node as usize).is_some_and(|n| !matches!(n.kind, Kind::Dir { .. }))
    }

    pub fn is_dir(&self, node: u32) -> bool {
        self.nodes.get(node as usize).is_some_and(|n| matches!(n.kind, Kind::Dir { .. }))
    }

    /// A file's size (0 for a directory).
    pub fn file_size(&self, node: u32) -> u64 {
        match self.nodes.get(node as usize).map(|n| &n.kind) {
            Some(Kind::File { size, .. } | Kind::Entry { size, .. }) => *size,
            _ => 0,
        }
    }

    /// A directory's entries, in the package's order.
    pub fn list(&self, node: u32) -> Vec<DirEntry> {
        let Some(Kind::Dir { children }) = self.nodes.get(node as usize).map(|n| &n.kind) else { return Vec::new() };
        children
            .iter()
            .map(|&c| DirEntry {
                name: self.nodes[c as usize].name.clone(),
                dir: self.is_dir(c),
                size: self.file_size(c),
                modified: self.modified,
            })
            .collect()
    }

    /// Every file under directory `node`, by its path from there (`/` between names), sorted.
    pub fn files_under(&self, node: u32) -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![(node, String::new())];
        while let Some((n, p)) = stack.pop() {
            let Some(Kind::Dir { children }) = self.nodes.get(n as usize).map(|n| &n.kind) else { continue };
            for &c in children {
                let name = &self.nodes[c as usize].name;
                let cp = if p.is_empty() { name.clone() } else { format!("{p}/{name}") };
                if self.is_dir(c) {
                    stack.push((c, cp));
                } else {
                    out.push(cp);
                }
            }
        }
        out.sort();
        out
    }

    /// Reads file `node` from `off` into `buf`; the bytes read (fewer at its end, 0 past it).
    pub fn read_at(&self, node: u32, off: u64, buf: &mut [u8]) -> stdio::Result<usize> {
        let kind = &self.nodes.get(node as usize).ok_or_else(not_a_file)?.kind;
        let size = match kind {
            Kind::File { size, .. } | Kind::Entry { size, .. } => *size,
            Kind::Dir { .. } => return Err(not_a_file()),
        };
        if off >= size {
            return Ok(0);
        }
        let n = buf.len().min((size - off) as usize);
        match kind {
            Kind::File { offset, .. } => self.mount.read(offset + off, &mut buf[..n])?,
            Kind::Entry { index, .. } => match self.decrypted.get(index) {
                Some(d) => buf[..n].copy_from_slice(&d[off as usize..off as usize + n]),
                None => {
                    let at = self.check_entry(&self.entries[*index])?;
                    self.src.read_exact_at(&mut buf[..n], at + off)?;
                }
            },
            Kind::Dir { .. } => unreachable!(),
        }
        Ok(n)
    }

    /// File `node` whole.
    pub fn read_all(&self, node: u32) -> stdio::Result<Vec<u8>> {
        if !self.is_file(node) {
            return Err(not_a_file());
        }
        if self.file_size(node) > 1 << 30 {
            return Err(stdio::Error::new(stdio::ErrorKind::InvalidData, "a file too large to read whole"));
        }
        let mut v = vec![0u8; self.file_size(node) as usize];
        let n = self.read_at(node, 0, &mut v)?;
        v.truncate(n);
        Ok(v)
    }

    /// The metadata container's entries (param.json, icons, trophies and the container's own).
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The first entry with this id (0x2000 is param.json, 0x1200 icon0.png).
    pub fn entry(&self, id: u32) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// A metadata entry's bytes, decrypted with the package's passcode when it is protected.
    pub fn read_entry(&self, e: &Entry) -> stdio::Result<Vec<u8>> {
        let at = self.check_entry(e)?;
        if !e.is_encrypted() {
            let mut v = vec![0u8; e.size as usize];
            self.src.read_exact_at(&mut v, at)?;
            return Ok(v);
        }
        let mut stored = vec![0u8; ((e.size + 15) & !15) as usize];
        self.src.read_exact_at(&mut stored, at)?;
        crypto::decrypt_entry(&stored, e, &self.content_id, &self.passcode, self.publisher)
    }
}

/// Opens the outer image: in place when its seed marks it plain, else decrypted block by block
/// with keys from the content id and the passcode. The hash (SHA-256 or SHA3-256) and key schedule
/// vary between builders, so each combination is tried until the filesystem metadata decrypts into
/// a coherent directory tree.
fn open_outer(src: &Arc<Source>, fih: &cnt::Fih, content_id: &str, passcode: &str) -> stdio::Result<(OuterImage, OuterFs)> {
    let sb_rel = fih.superblock_offset - fih.pfs_offset;
    let mut head = vec![0u8; 0x400];
    src.read_exact_at(&mut head, fih.superblock_offset)?;
    let sb = pfs::parse_superblock(&head)?;
    if &sb.seed == PLAIN_SEED {
        let img = OuterImage::plain(src.clone(), fih.pfs_offset, fih.pfs_size);
        let fs = pfs::read_outer_fs(&img, sb_rel)?;
        return Ok((img, fs));
    }

    if fih.pfs_size % OUTER_BLOCK != 0 || sb_rel == 0 || sb_rel % OUTER_BLOCK != 0 {
        return Err(bad("its outer image has an unexpected layout"));
    }
    let total = (fih.pfs_size / OUTER_BLOCK) as usize;
    let superblock = (sb_rel / OUTER_BLOCK) as usize;
    if superblock >= total {
        return Err(bad("its outer superblock lies outside the outer image"));
    }
    if passcode.len() != 32 {
        return Err(unsupported("the passcode must be 32 characters"));
    }
    for sha3 in [true, false] {
        for new_crypt in [true, false] {
            let ekpfs = crypto::compute_keys(content_id, passcode, 1, sha3)?;
            let (tweak, data) = crypto::pfs_gen_enc_key(&ekpfs, &sb.seed, new_crypt);
            // First the metadata, every block but the superblock taken as metadata.
            let mut kinds = vec![BlockKind::Signed; total];
            kinds[superblock] = BlockKind::Plain;
            let probe = OuterImage::encrypted(src.clone(), fih.pfs_offset, fih.pfs_size, crypto::Xts::new(&tweak, &data), kinds.clone());
            let Ok(fs) = pfs::read_outer_fs(&probe, sb_rel) else { continue };
            let Some(image) = fs.files.get("pfs_image.dat") else { continue };
            // The inner image's data blocks run from its start to the next file or the superblock;
            // they use the plain unit numbering.
            let start = image.offset / OUTER_BLOCK;
            let mut end = superblock as u64;
            for f in fs.files.values() {
                let first = f.offset / OUTER_BLOCK;
                if first > start && first < end {
                    end = first;
                }
            }
            for b in start..end.min(total as u64) {
                if b as usize != superblock {
                    kinds[b as usize] = BlockKind::Data;
                }
            }
            let img = OuterImage::encrypted(src.clone(), fih.pfs_offset, fih.pfs_size, crypto::Xts::new(&tweak, &data), kinds);
            let fs = pfs::read_outer_fs(&img, sb_rel)?;
            return Ok((img, fs));
        }
    }
    Err(bad(
        "its outer image could not be decrypted with this passcode (check that it is the one the package was built with)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_keys() {
        assert_eq!(key("Sce_Sys/Param.json"), "sce_sys/param.json");
        assert_eq!(key("/a//b/./c\\D"), "a/b/c/d");
        assert_eq!(key(""), "");
    }

    #[test]
    fn package_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<Package>();
    }

    #[test]
    fn not_a_package() {
        let dir = std::env::temp_dir().join(format!("ps5pkg-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("junk.pkg");
        std::fs::write(&f, vec![0x55u8; 4096]).unwrap();
        let e = Package::open(&f).err().unwrap();
        assert!(e.to_string().contains("not a PS5 package"), "{e}");
        std::fs::write(&f, [0x7F, b'F', b'I', b'H']).unwrap();
        assert!(Package::open(&f).err().unwrap().to_string().contains("too small"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
