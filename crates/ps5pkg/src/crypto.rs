//! Key derivation and decryption for packages built with a passcode (debug packages use the
//! public passcode of 32 zeros): the outer image's AES-XTS keys and the protected metadata entries.
//!
//! Ported from Packwright.Pkg `Util/Crypto.cs`, `Util/XtsBlockTransform.cs` and
//! `Reader/PkgEntryCipher.cs`. The first two carry: "LibProsperoPkg - A library for building and
//! inspecting PS5 packages. Copyright (C) 2026 SvenGDK" (GPL-3.0-or-later), with code derived from
//! LibOrbisPkg by maxton (GPL-3.0). The primitives are the RustCrypto crates (aes, xts-mode, cbc,
//! hmac, sha2, sha3); nothing here is hand-rolled cryptography.

use crate::cnt::Entry;
use crate::io::{bad, unsupported};
use aes::Aes128;
use aes::cipher::{BlockDecryptMut, KeyInit, KeyIvInit, block_padding::NoPadding};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use sha3::Sha3_256;
use std::io;
use xts_mode::{Xts128, get_tweak_default};

/// The passcode of debug packages.
pub const DEFAULT_PASSCODE: &str = "00000000000000000000000000000000";

fn hash(sha3: bool, data: &[u8]) -> [u8; 32] {
    if sha3 { Sha3_256::digest(data).into() } else { Sha256::digest(data).into() }
}

fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(key).expect("HMAC takes any key length");
    for p in parts {
        m.update(p);
    }
    m.finalize().into_bytes().into()
}

/// A package key: H( H(index, 4 bytes big-endian) || H(content id padded to 48 with zeros) ||
/// passcode ), H being SHA3-256 or SHA-256 (index 1 is the EKPFS, the outer image's key).
pub(crate) fn compute_keys(content_id: &str, passcode: &str, index: u32, sha3: bool) -> io::Result<[u8; 32]> {
    if content_id.len() != 36 {
        return Err(bad("it has no usable content id to derive its keys from"));
    }
    if passcode.len() != 32 {
        return Err(unsupported("the passcode must be 32 characters"));
    }
    let mut cid = [0u8; 48];
    cid[..36].copy_from_slice(content_id.as_bytes());
    let mut data = [0u8; 96];
    data[..32].copy_from_slice(&hash(sha3, &index.to_be_bytes()));
    data[32..64].copy_from_slice(&hash(sha3, &cid));
    data[64..].copy_from_slice(passcode.as_bytes());
    Ok(hash(sha3, &data))
}

/// The (tweak key, data key) pair of a PFS image from its EKPFS and its superblock seed.
pub(crate) fn pfs_gen_enc_key(ekpfs: &[u8], seed: &[u8], new_crypt: bool) -> ([u8; 16], [u8; 16]) {
    let derived;
    let key: &[u8] = if new_crypt {
        derived = hmac_sha256(ekpfs, &[seed]);
        &derived
    } else {
        ekpfs
    };
    let enc = hmac_sha256(key, &[&1u32.to_le_bytes(), seed]);
    (enc[..16].try_into().unwrap(), enc[16..].try_into().unwrap())
}

/// AES-XTS-128 over whole data units (the outer image's 64 KiB blocks), the unit number as the tweak.
pub(crate) struct Xts(Xts128<Aes128>);

impl Xts {
    pub fn new(tweak_key: &[u8; 16], data_key: &[u8; 16]) -> Xts {
        Xts(Xts128::new(Aes128::new(data_key.into()), Aes128::new(tweak_key.into())))
    }

    /// Decrypts one data unit in place; `unit` is its number (little-endian in the tweak).
    pub fn decrypt_unit(&self, buf: &mut [u8], unit: u64) {
        self.0.decrypt_sector(buf, get_tweak_default(unit as u128));
    }

    #[cfg(any(test, feature = "testpkg"))]
    pub fn encrypt_unit(&self, buf: &mut [u8], unit: u64) {
        self.0.encrypt_sector(buf, get_tweak_default(unit as u128));
    }
}

/// Decrypts a protected metadata entry (`stored` is its bytes rounded up to 16). The key and IV
/// come from a digest of the entry's own table row plus a key seed from the content id and the
/// passcode. Publisher-profile packages hash with SHA3-256, the rest with SHA-256; an entry's known
/// magic picks the profile, otherwise `prefer_publisher` does.
pub(crate) fn decrypt_entry(stored: &[u8], e: &Entry, content_id: &str, passcode: &str, prefer_publisher: bool) -> io::Result<Vec<u8>> {
    if stored.len() < 16 || stored.len() % 16 != 0 || (e.size as usize) > stored.len() {
        return Err(bad(format!("metadata entry 0x{:04X} has an invalid stored length", e.id)));
    }
    let key_index = (e.flags2 >> 12) & 0xF;
    let mut row = [0u8; 32];
    let off = u32::try_from(e.offset).map_err(|_| bad("a metadata entry offset is too large"))?;
    let size = u32::try_from(e.size).map_err(|_| bad("a metadata entry size is too large"))?;
    for (k, v) in [e.id, e.name_offset, e.flags1, e.flags2, off, size].into_iter().enumerate() {
        row[k * 4..k * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    for publisher in [prefer_publisher, !prefer_publisher] {
        let seed = compute_keys(content_id, passcode, key_index, publisher)?;
        let mut data = [0u8; 64];
        data[..32].copy_from_slice(&row);
        data[32..].copy_from_slice(&seed);
        let digest = hash(publisher, &data);
        let mut plain = stored.to_vec();
        let dec = cbc::Decryptor::<Aes128>::new(digest[16..32].into(), digest[..16].into());
        if dec.decrypt_padded_mut::<NoPadding>(&mut plain).is_err() {
            continue;
        }
        match known_magic(e.id, &plain) {
            Some(false) => continue,
            _ => {
                plain.truncate(e.size as usize);
                return Ok(plain);
            }
        }
    }
    Err(bad(format!(
        "metadata entry 0x{:04X} could not be decrypted with this passcode (or it uses a protection scheme this reader does not support)",
        e.id
    )))
}

/// Some(true/false) when the entry has a known leading magic, None when it has none.
fn known_magic(id: u32, plain: &[u8]) -> Option<bool> {
    match id {
        0x0402 => Some(plain.starts_with(b"NPTD")),
        0x0403 | 0x2020 | 0x2021 => Some(plain.starts_with(&[0xD2, 0x94, 0xA0, 0x18])),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::cipher::{BlockEncrypt, BlockEncryptMut, generic_array::GenericArray};

    /// The C# XtsBlockTransform, transcribed (AES-ECB per 16 bytes, the tweak multiplied by x in
    /// GF(2^128) after each), to show the xts-mode crate numbers and chains units the same way.
    fn reference_xts(data_key: &[u8; 16], tweak_key: &[u8; 16], sector: &mut [u8], unit: u64, encrypt: bool) {
        use aes::cipher::BlockDecrypt;
        let c = Aes128::new(data_key.into());
        let t = Aes128::new(tweak_key.into());
        let mut tw = [0u8; 16];
        tw[..8].copy_from_slice(&unit.to_le_bytes());
        let mut b = GenericArray::clone_from_slice(&tw);
        t.encrypt_block(&mut b);
        let mut et: [u8; 16] = b.into();
        for chunk in sector.chunks_mut(16) {
            let mut x = [0u8; 16];
            for i in 0..16 {
                x[i] = chunk[i] ^ et[i];
            }
            let mut g = GenericArray::clone_from_slice(&x);
            if encrypt { c.encrypt_block(&mut g) } else { c.decrypt_block(&mut g) }
            for i in 0..16 {
                chunk[i] = g[i] ^ et[i];
            }
            let mut fb = 0u8;
            for e in et.iter_mut() {
                let tmp = *e;
                *e = (*e << 1) | fb;
                fb = tmp >> 7;
            }
            if fb != 0 {
                et[0] ^= 0x87;
            }
        }
    }

    #[test]
    fn xts_matches_the_reference_transform() {
        let (dk, tk) = ([0x11u8; 16], [0x22u8; 16]);
        let plain: Vec<u8> = (0..0x10000u32).map(|i| (i * 7 + 3) as u8).collect();
        for unit in [0u64, 5, 0x8000_0000_0005] {
            let mut a = plain.clone();
            reference_xts(&dk, &tk, &mut a, unit, true);
            let x = Xts::new(&tk, &dk);
            let mut b = plain.clone();
            x.encrypt_unit(&mut b, unit);
            assert_eq!(a, b);
            x.decrypt_unit(&mut b, unit);
            assert_eq!(b, plain);
        }
    }

    #[test]
    fn key_derivation_shapes() {
        let cid = "UP0000-TEST00000_00-0000000000000000";
        let a = compute_keys(cid, DEFAULT_PASSCODE, 1, true).unwrap();
        let b = compute_keys(cid, DEFAULT_PASSCODE, 1, false).unwrap();
        assert_ne!(a, b);
        assert!(compute_keys("short", DEFAULT_PASSCODE, 1, true).is_err());
        assert!(compute_keys(cid, "0", 1, true).is_err());
        let (t1, d1) = pfs_gen_enc_key(&a, b"PPRPLAIN-NOAUTH!", false);
        let (t2, d2) = pfs_gen_enc_key(&a, b"PPRPLAIN-NOAUTH!", true);
        assert_ne!((t1, d1), (t2, d2));
        // The data-key half is the HMAC's second half.
        let full = hmac_sha256(&a, &[&1u32.to_le_bytes(), b"PPRPLAIN-NOAUTH!"]);
        assert_eq!(&full[..16], &t1);
        assert_eq!(&full[16..], &d1);
    }

    #[test]
    fn entry_round_trip() {
        let cid = "UP0000-TEST00000_00-0000000000000000";
        let e = Entry { id: 0x0402, name: String::new(), flags1: 0x8000_0000, flags2: 3 << 12, offset: 0x1000, size: 20, name_offset: 0 };
        // Encrypt as a SHA-256 (non-publisher) package would.
        let seed = compute_keys(cid, DEFAULT_PASSCODE, 3, false).unwrap();
        let mut row = [0u8; 32];
        for (k, v) in [e.id, 0, e.flags1, e.flags2, 0x1000, 20].into_iter().enumerate() {
            row[k * 4..k * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        let digest = hash(false, &[&row[..], &seed[..]].concat());
        let mut buf = [0u8; 32];
        buf[..20].copy_from_slice(b"NPTD and some more..");
        let enc = cbc::Encryptor::<Aes128>::new(digest[16..32].into(), digest[..16].into());
        let ct = enc.encrypt_padded_mut::<NoPadding>(&mut buf, 32).unwrap().to_vec();
        // Preferring the publisher profile first still finds it through the magic.
        let p = decrypt_entry(&ct, &e, cid, DEFAULT_PASSCODE, true).unwrap();
        assert_eq!(&p, b"NPTD and some more..");
        assert!(decrypt_entry(&ct, &e, cid, "11111111111111111111111111111111", true).is_err());
    }
}
