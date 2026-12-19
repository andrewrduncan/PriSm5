//! The file tree of the inner PFS image: its superblock, inode table and directory listings,
//! read through the expanded image (only the metadata blocks it needs are decoded).
//!
//! Ported from Packwright.Pkg `Reader/InnerFileTree.cs` (Packwright, Copyright (c) 2026
//! itsmemac, GPL-3.0). The PS5 inner inode layout (size at 0x08, logical offset at 0x60) follows
//! LibProsperoPKG by SvenGDK (GPL-3.0-or-later), `ProsperoPs5InnerImageReader.ReadFileTree`.

use crate::io::{bad, le16, le32, le64};
use crate::mount::Mount;
use crate::pfs::{DIRENT_DIR, DIRENT_FILE, PFS_MAGIC, PFS_VERSION, parse_dirents};
use std::collections::HashSet;
use std::io;

const INODE_SIZE: usize = 0xA8;
const MAX_INODES: u64 = 4_000_000;
const MAX_LISTING: u64 = 64 * 1024 * 1024;
const MAX_DEPTH: usize = 128;

/// An inner inode: its mode, size and the logical offset of its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Inode {
    pub mode: u16,
    pub size: u64,
    pub offset: u64,
}

impl Inode {
    fn is_dir(&self) -> bool {
        self.mode & 0x4000 != 0
    }
}

pub(crate) fn parse_inode(b: &[u8]) -> Inode {
    Inode { mode: le16(b, 0), size: le64(b, 8), offset: le64(b, 0x60) }
}

/// The inode table's geometry from the superblock's first 0x40 bytes: (block size, inode count).
pub(crate) fn parse_inner_superblock(b: &[u8]) -> io::Result<(u64, u64)> {
    if b.len() < 0x40 || le64(b, 0) != PFS_VERSION || le64(b, 8) != PFS_MAGIC {
        return Err(bad("the inner image does not start with a PFS superblock"));
    }
    let block_size = le32(b, 0x20) as u64;
    let count = le64(b, 0x30);
    if block_size < INODE_SIZE as u64 || block_size > 0x100000 || count == 0 || count > MAX_INODES {
        return Err(bad("the inner image has an implausible superblock (block size or inode count)"));
    }
    Ok((block_size, count))
}

/// What the walk finds, in directory order: a directory or a file, by its parent's index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Found {
    Dir { parent: u32, name: String },
    File { parent: u32, name: String, size: u64, offset: u64 },
}

/// Reads the inode table and walks the tree below `uroot`. Index 0 of the result's numbering is
/// `uroot` itself (not listed); each item's parent is an index into that numbering, where item
/// `k` of the returned list is number `k + 1`.
pub(crate) fn read_tree(mount: &Mount) -> io::Result<Vec<Found>> {
    let sb_at = mount.superblock();
    let mut sb = [0u8; 0x40];
    mount.read(sb_at, &mut sb)?;
    let (bs, count) = parse_inner_superblock(&sb)?;
    // Inode records never straddle a block: each block holds bs / 0xA8 of them, then padding.
    let per_block = bs / INODE_SIZE as u64;
    let table_blocks = count.div_ceil(per_block);
    let table_len = table_blocks.checked_mul(bs).filter(|&l| l <= 1 << 31).ok_or_else(|| bad("the inner inode table is too large"))?;
    if sb_at + bs + table_len > mount.size() {
        return Err(bad("the inner inode table reaches past the end of the image"));
    }
    let mut table = vec![0u8; table_len as usize];
    mount.read(sb_at + bs, &mut table)?;
    let inodes: Vec<Inode> = (0..count)
        .map(|i| {
            let at = ((i / per_block) * bs + (i % per_block) * INODE_SIZE as u64) as usize;
            parse_inode(&table[at..at + INODE_SIZE])
        })
        .collect();
    drop(table);

    let listing = |ino: u32| -> io::Result<Vec<crate::pfs::Dirent>> {
        let d = inodes[ino as usize];
        if !d.is_dir() || d.size == 0 || d.size > MAX_LISTING {
            return Ok(Vec::new());
        }
        if d.offset.checked_add(d.size).is_none_or(|e| e > mount.size()) {
            return Err(bad(format!("inner directory inode {ino} lies past the end of the image")));
        }
        let mut b = vec![0u8; d.size as usize];
        mount.read(d.offset, &mut b)?;
        Ok(parse_dirents(&b))
    };

    // Only content at or below the super-root's "uroot" is the package's content.
    let uroot = listing(0)?
        .into_iter()
        .find(|d| d.kind == DIRENT_DIR && d.name == "uroot" && (d.ino as u64) < count)
        .ok_or_else(|| bad("the inner image has no uroot directory"))?;
    let mut out = Vec::new();
    let mut seen = HashSet::from([0u32, uroot.ino]);
    let mut stack = vec![(uroot.ino, 0u32, 0usize)];
    while let Some((ino, me, depth)) = stack.pop() {
        if depth > MAX_DEPTH {
            return Err(bad("the inner directory tree is too deep"));
        }
        let mut subdirs = Vec::new();
        for d in listing(ino)? {
            if d.name.is_empty() || d.name == "." || d.name == ".." || d.name.contains(['/', '\\']) || d.ino as u64 >= count {
                continue;
            }
            match d.kind {
                DIRENT_DIR => {
                    if !seen.insert(d.ino) {
                        continue;
                    }
                    out.push(Found::Dir { parent: me, name: d.name });
                    subdirs.push((d.ino, out.len() as u32, depth + 1));
                }
                DIRENT_FILE => {
                    let n = inodes[d.ino as usize];
                    if n.offset.checked_add(n.size).is_none_or(|e| e > mount.size()) {
                        return Err(bad(format!("inner file '{}' lies past the end of the image", d.name)));
                    }
                    out.push(Found::File { parent: me, name: d.name, size: n.size, offset: n.offset });
                }
                _ => {}
            }
            if out.len() as u64 > count {
                return Err(bad("the inner directory tree names more entries than it has inodes"));
            }
        }
        // (Depth first, each directory's subdirectories in their listing order.)
        stack.extend(subdirs.into_iter().rev());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_superblock_and_inode() {
        let mut sb = vec![0u8; 0x40];
        sb[0..8].copy_from_slice(&2u64.to_le_bytes());
        sb[8..16].copy_from_slice(&20130315u64.to_le_bytes());
        sb[0x20..0x24].copy_from_slice(&0x10000u32.to_le_bytes());
        sb[0x30..0x38].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(parse_inner_superblock(&sb).unwrap(), (0x10000, 42));
        sb[0x30..0x38].copy_from_slice(&0u64.to_le_bytes());
        assert!(parse_inner_superblock(&sb).is_err());
        assert!(parse_inner_superblock(&sb[..0x20]).is_err());

        let mut ino = vec![0u8; INODE_SIZE];
        ino[0..2].copy_from_slice(&0x41EDu16.to_le_bytes());
        ino[8..16].copy_from_slice(&0x1234u64.to_le_bytes());
        ino[0x60..0x68].copy_from_slice(&0xABCDEF0000u64.to_le_bytes());
        let i = parse_inode(&ino);
        assert!(i.is_dir());
        assert_eq!((i.size, i.offset), (0x1234, 0xABCDEF0000));
    }
}
