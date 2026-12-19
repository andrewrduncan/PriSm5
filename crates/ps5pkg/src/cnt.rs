//! The package's leading "FIH" header and its "CNT" metadata container (param.json, icons,
//! trophies and the container's own bookkeeping), as plain parsing of byte slices.
//!
//! Ported from Packwright.Pkg `Reader/PkgPackage.cs` and `Writer/PkgEntryTable.cs` (Packwright,
//! Copyright (c) 2026 itsmemac, GPL-3.0), whose format knowledge is based on LibProsperoPKG by
//! SvenGDK (GPL-3.0-or-later).

use crate::io::{bad, be16, be32, be64, le64, unsupported};
use std::io;

pub(crate) const FIH_HEADER_SIZE: usize = 0x100;
pub(crate) const CNT_HEADER_SIZE: usize = 0x5A0;
const ENTRY_RECORD_SIZE: usize = 0x20;
const ENTRY_NAMES_ID: u32 = 0x0200;

const FIH_MAGIC: [u8; 4] = [0x7F, b'F', b'I', b'H'];
const LIH_MAGIC: [u8; 4] = [0x7F, b'L', b'I', b'H'];
const CNT_MAGIC: [u8; 4] = [0x7F, b'C', b'N', b'T'];

/// What the package's FIH header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fih {
    pub format_version: u16,
    pub pfs_offset: u64,
    pub pfs_size: u64,
    pub superblock_offset: u64,
    pub cnt_offset: u64,
}

/// Reads the FIH header (the file's first 0x100 bytes). A retail package, a patch image and a bare
/// metadata container are refused with a message that says so.
pub(crate) fn parse_fih(h: &[u8], file_size: u64) -> io::Result<Fih> {
    if h.len() < FIH_HEADER_SIZE || file_size < FIH_HEADER_SIZE as u64 {
        return Err(bad("the file is too small to be a PS5 package"));
    }
    match &h[..4] {
        m if m == FIH_MAGIC => {}
        m if m == LIH_MAGIC => {
            return Err(unsupported(
                "this is a patch image (it starts with an LIH header); only full game packages are read",
            ));
        }
        m if m == CNT_MAGIC => {
            return Err(unsupported("this is a bare metadata container (no game files inside)"));
        }
        _ => return Err(bad("this is not a PS5 package (unknown header)")),
    }
    if h[5] == 0x80 {
        return Err(unsupported(
            "this is a retail package; its contents are encrypted with a key that is not available",
        ));
    }
    let fih = Fih {
        format_version: u16::from_le_bytes([h[6], h[7]]),
        pfs_offset: le64(h, 0x10),
        pfs_size: le64(h, 0x18),
        superblock_offset: le64(h, 0x20),
        cnt_offset: le64(h, 0x58),
    };
    if fih.cnt_offset == 0 || fih.cnt_offset.checked_add(CNT_HEADER_SIZE as u64).is_none_or(|e| e > file_size) {
        return Err(bad(format!(
            "it has no readable metadata container (container at 0x{:X}, file 0x{file_size:X} bytes; cut short?)",
            fih.cnt_offset
        )));
    }
    let pfs_end = fih.pfs_offset.checked_add(fih.pfs_size);
    if fih.pfs_offset == 0 || pfs_end.is_none_or(|e| e > file_size) {
        return Err(bad("its outer image lies outside the file (cut short?)"));
    }
    if fih.superblock_offset < fih.pfs_offset || fih.superblock_offset.checked_add(0x400).is_none_or(|e| Some(e) > pfs_end) {
        return Err(bad("its outer superblock lies outside the outer image"));
    }
    Ok(fih)
}

/// The metadata container's header fields this reader uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CntHeader {
    pub content_id: String,
    pub entry_count: u32,
    pub table_offset: u32,
    pub sc_entry_count: u16,
    pub drm_type: u32,
    pub content_type: u32,
    pub content_flags: u32,
    pub body_offset: u64,
    pub body_size: u64,
}

pub(crate) fn parse_cnt_header(h: &[u8]) -> io::Result<CntHeader> {
    if h.len() < CNT_HEADER_SIZE || h[..4] != CNT_MAGIC {
        return Err(bad("its metadata container has a bad signature"));
    }
    let id = &h[0x40..0x40 + 36];
    let end = id.iter().position(|&b| b == 0).unwrap_or(id.len());
    Ok(CntHeader {
        content_id: String::from_utf8_lossy(&id[..end]).into_owned(),
        entry_count: be32(h, 0x10),
        sc_entry_count: be16(h, 0x14),
        table_offset: be32(h, 0x18),
        body_offset: be64(h, 0x20),
        body_size: be64(h, 0x28),
        drm_type: be32(h, 0x70),
        content_type: be32(h, 0x74),
        content_flags: be32(h, 0x78),
    })
}

/// An entry of the package's metadata container (param.json, icons, trophies and so on).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: u32,
    /// The name from the container's name table ("" for the entries stored without one).
    pub name: String,
    pub flags1: u32,
    pub flags2: u32,
    /// Offset from the start of the metadata container.
    pub offset: u64,
    pub size: u64,
    pub(crate) name_offset: u32,
}

impl Entry {
    /// True when the entry is stored encrypted (the 0x80000000 flag) and needs the passcode.
    pub fn is_encrypted(&self) -> bool {
        self.flags1 & 0x8000_0000 != 0
    }

    /// The path below `sce_sys` this entry stands for (`param.json`, `icon0.png`,
    /// `trophy2/trophy00.ucp`...), when it is a file of the title.
    pub fn file_name(&self) -> Option<String> {
        file_name_of(self.id)
    }

    /// True for the container's own bookkeeping (digests, keys, the name table), which is not a
    /// file of the title.
    pub fn is_system(&self) -> bool {
        matches!(self.id, 0x0001 | 0x0010 | 0x0020 | 0x0080 | 0x0100 | 0x0200 | 0x040A)
    }
}

/// The entry table (`count` records of 0x20 bytes) and the name table's bytes as entries.
pub(crate) fn parse_entries(table: &[u8], names: &[u8]) -> Vec<Entry> {
    table
        .chunks_exact(ENTRY_RECORD_SIZE)
        .map(|r| {
            let name_offset = be32(r, 4);
            let name = if name_offset > 0 && (name_offset as usize) < names.len() {
                let s = &names[name_offset as usize..];
                let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                String::from_utf8_lossy(&s[..end]).into_owned()
            } else {
                String::new()
            };
            Entry {
                id: be32(r, 0),
                name,
                flags1: be32(r, 8),
                flags2: be32(r, 12),
                offset: be32(r, 16) as u64,
                size: be32(r, 20) as u64,
                name_offset,
            }
        })
        .collect()
}

/// Where the entry table lies and how big it is, after its count is checked against the file.
pub(crate) fn entry_table_span(h: &CntHeader, cnt_offset: u64, file_size: u64) -> io::Result<(u64, usize)> {
    let at = cnt_offset + h.table_offset as u64;
    let room = file_size.saturating_sub(at) / ENTRY_RECORD_SIZE as u64;
    if h.entry_count > 0x10000 || h.entry_count as u64 > room {
        return Err(bad("its metadata entry table is malformed"));
    }
    Ok((at, h.entry_count as usize * ENTRY_RECORD_SIZE))
}

/// The name table entry (id 0x0200) in a raw table, as (offset, size), when it has a sane size.
pub(crate) fn name_table_of(table: &[u8]) -> Option<(u64, usize)> {
    table
        .chunks_exact(ENTRY_RECORD_SIZE)
        .rev()
        .filter(|r| be32(r, 0) == ENTRY_NAMES_ID)
        .map(|r| (be32(r, 16) as u64, be32(r, 20) as usize))
        .find(|&(_, s)| s > 0 && s < 16 * 1024 * 1024)
}

/// The title id inside a content id (`UP1004-PPSA38500_00-...` gives `PPSA38500`).
pub(crate) fn title_id_of(content_id: &str) -> &str {
    let b = content_id.as_bytes();
    if b.len() >= 16 && b[6] == b'-' && b[7..16].iter().all(|c| c.is_ascii_alphanumeric()) {
        &content_id[7..16]
    } else {
        ""
    }
}

/// The path below `sce_sys` of a metadata entry id (after the table in Packwright's
/// `PkgEntryTable`, which follows LibProsperoPKG).
pub(crate) fn file_name_of(id: u32) -> Option<String> {
    let fixed = match id {
        0x0400 => "license.dat",
        0x0401 => "license.info",
        0x0402 => "nptitle.dat",
        0x0403 => "npbind.dat",
        0x0404 => "selfinfo.dat",
        0x0406 => "imageinfo.dat",
        0x0407 => "target-deltainfo.dat",
        0x0408 => "origin-deltainfo.dat",
        0x0409 => "psreserved.dat",
        0x1000 => "param.sfo",
        0x1001 => "playgo-chunk.dat",
        0x1002 => "playgo-chunk.sha",
        0x1003 => "playgo-manifest.xml",
        0x1004 => "pronunciation.xml",
        0x1005 => "pronunciation.sig",
        0x1006 => "pic1.png",
        0x1007 => "pubtoolinfo.dat",
        0x1008 => "app/playgo-chunk.dat",
        0x1009 => "app/playgo-chunk.sha",
        0x100A => "app/playgo-manifest.xml",
        0x100B => "shareparam.json",
        0x100C => "shareoverlayimage.png",
        0x100D => "save_data.png",
        0x100E => "shareprivacyguardimage.png",
        0x1200 => "icon0.png",
        0x1220 => "pic0.png",
        0x1240 => "snd0.at9",
        0x1260 => "changeinfo/changeinfo.xml",
        0x1280 => "icon0.dds",
        0x12A0 => "pic0.dds",
        0x12C0 => "pic1.dds",
        0x1480 => "trophy2/trophy00.ucp",
        0x14A0 => "uds/uds00.ucp",
        0x2000 => "param.json",
        0x2010 => "playgo-hash-table.dat",
        0x2011 => "playgo-ficm.dat",
        0x2020 => "uds/npbind.dat",
        0x2021 => "trophy2/npbind.dat",
        0x2040 => "pic2.png",
        0x2060 => "pic2.dds",
        0x3000 => "playgo-scenario.json",
        _ => "",
    };
    if !fixed.is_empty() {
        return Some(fixed.to_string());
    }
    match id {
        0x1201..=0x121F => Some(format!("icon0_{:02}.png", id - 0x1201)),
        0x1241..=0x125F => Some(format!("pic1_{:02}.png", id - 0x1241)),
        0x1261..=0x127F => Some(format!("changeinfo/changeinfo_{:02}.xml", id - 0x1261)),
        0x1281..=0x129F => Some(format!("icon0_{:02}.dds", id - 0x1281)),
        0x12C1..=0x12DF => Some(format!("pic1_{:02}.dds", id - 0x12C1)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fih(byte5: u8) -> Vec<u8> {
        let mut h = vec![0u8; 0x100];
        h[..4].copy_from_slice(&FIH_MAGIC);
        h[5] = byte5;
        h[6] = 3;
        h[0x10..0x18].copy_from_slice(&0x10000u64.to_le_bytes());
        h[0x18..0x20].copy_from_slice(&0x100000u64.to_le_bytes());
        h[0x20..0x28].copy_from_slice(&0xF0000u64.to_le_bytes());
        h[0x58..0x60].copy_from_slice(&0x110000u64.to_le_bytes());
        h
    }

    #[test]
    fn fih_fields() {
        let f = parse_fih(&fih(0), 0x200000).unwrap();
        assert_eq!(f, Fih { format_version: 3, pfs_offset: 0x10000, pfs_size: 0x100000, superblock_offset: 0xF0000, cnt_offset: 0x110000 });
    }

    #[test]
    fn fih_refusals() {
        assert_eq!(parse_fih(&fih(0x80), 0x200000).unwrap_err().kind(), io::ErrorKind::Unsupported);
        let mut lih = fih(0);
        lih[..4].copy_from_slice(&LIH_MAGIC);
        let e = parse_fih(&lih, 0x200000).unwrap_err();
        assert!(e.to_string().contains("patch image"), "{e}");
        let mut junk = fih(0);
        junk[0] = 0;
        assert_eq!(parse_fih(&junk, 0x200000).unwrap_err().kind(), io::ErrorKind::InvalidData);
        // The container past the end of the file: a cut-short package.
        assert!(parse_fih(&fih(0), 0x110100).unwrap_err().to_string().contains("cut short"));
        assert!(parse_fih(&fih(0)[..0x80], 0x200000).is_err());
    }

    #[test]
    fn cnt_header_and_entries() {
        let mut h = vec![0u8; CNT_HEADER_SIZE];
        h[..4].copy_from_slice(&CNT_MAGIC);
        h[0x10..0x14].copy_from_slice(&3u32.to_be_bytes());
        h[0x18..0x1C].copy_from_slice(&0x2000u32.to_be_bytes());
        let cid = b"UP1004-PPSA38500_00-GTAVIGAME0000000";
        h[0x40..0x40 + 36].copy_from_slice(cid);
        let c = parse_cnt_header(&h).unwrap();
        assert_eq!(c.content_id, std::str::from_utf8(cid).unwrap());
        assert_eq!(title_id_of(&c.content_id), "PPSA38500");
        assert_eq!((c.entry_count, c.table_offset), (3, 0x2000));
        assert!(entry_table_span(&c, 0x1000, 0x1000 + 0x2000 + 0x60).is_ok());
        assert!(entry_table_span(&c, 0x1000, 0x1000 + 0x2000 + 0x40).is_err());

        let mut t = vec![0u8; 0x60];
        let rec = |t: &mut [u8], i: usize, id: u32, no: u32, f1: u32, f2: u32, off: u32, sz: u32| {
            let r = &mut t[i * 0x20..];
            for (k, v) in [id, no, f1, f2, off, sz].into_iter().enumerate() {
                r[k * 4..k * 4 + 4].copy_from_slice(&v.to_be_bytes());
            }
        };
        rec(&mut t, 0, 0x0200, 0, 0x4000_0000, 0, 0x800, 32);
        rec(&mut t, 1, 0x2000, 1, 0, 0, 0x900, 100);
        rec(&mut t, 2, 0x0402, 0, 0x8000_0000, 3 << 12, 0xA00, 0x100);
        assert_eq!(name_table_of(&t), Some((0x800, 32)));
        let names = b"\0param.json\0";
        let e = parse_entries(&t, names);
        assert_eq!(e[1].name, "param.json");
        assert_eq!(e[1].file_name().as_deref(), Some("param.json"));
        assert!(!e[1].is_encrypted() && e[2].is_encrypted() && e[0].is_system());
        assert_eq!(e[2].file_name().as_deref(), Some("nptitle.dat"));
        assert_eq!(e[2].name, "");
    }

    #[test]
    fn entry_names() {
        assert_eq!(file_name_of(0x1200).as_deref(), Some("icon0.png"));
        assert_eq!(file_name_of(0x1203).as_deref(), Some("icon0_02.png"));
        assert_eq!(file_name_of(0x1262).as_deref(), Some("changeinfo/changeinfo_01.xml"));
        assert_eq!(file_name_of(0x0001), None);
        assert_eq!(title_id_of("short"), "");
    }
}
