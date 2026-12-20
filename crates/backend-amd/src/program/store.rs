//! The on-disk native program store (DESIGN.md §4.1/§4.2, `cache.rs` in the layout): lifted host code
//! kept across runs so a second run of a title starts warm, plus the quarantine list of programs pinned
//! off native.
//!
//! An entry is keyed by everything that decides the host code: the guest code itself, stage, wave size,
//! host gfx level, re-encoder version, the ACO bridge's build id, guest load address, RSRC1/2,
//! the exact prepared instruction words and listing, decoder identity, and graphics draw-state
//! extra bytes. The file name is a hash of that key. The entry holds the full key, the guest code bytes
//! included, and a hit is taken only when all of it matches, so hash quality never decides correctness:
//! a collision or a stale entry is a miss. Entries are written to a temporary file and renamed into
//! place, so readers never see a partial entry, and a damaged entry (bad magic, length or checksum) is
//! counted, removed and treated as a miss.
//!
//! The directory is `DS_NATIVE_STORE`, else `$XDG_CACHE_HOME/prism5/native-programs`, else
//! `~/.cache/prism5/native-programs`. `DS_NATIVE_STORE=off` turns the store off (every lookup misses,
//! nothing is written). `DS_NATIVE_STORE_VERIFY=1` independently lifts every hit and
//! refuses and quarantines a mismatch in code, VGPR requirements or graphics ABI metadata.

use super::aco::{AttributeRing, Lifted};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Bumped when the entry layout changes; old entries then miss and are rewritten.
const FORMAT: u32 = 2;
// Graphics entries carry attribute-ring ABI metadata; keep compute files at format 2.
const FORMAT_GRAPHICS: u32 = 3;
const MAGIC: &[u8; 8] = b"P5NPROG\0";

/// Program stage, as the store records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Stage {
    Compute = 0,
    /// NGG (VS/ES as primitive shader).
    Geometry = 1,
    Pixel = 2,
    Hull = 3,
}

/// Everything that decides a lift's output.
///
/// The current graphics lift takes stage, wave, guest user SGPR count (from
/// RSRC2), host gfx, and the exact listing. It does not take interpolation or
/// export context registers: SPI_PS_INPUT_ENA/ADDR, SPI_PS_INPUT_CNTL,
/// SPI_SHADER_COL_FORMAT/Z_FORMAT and NGG passthrough configuration are applied
/// by the draw re-emitter. They must match the guest shader ABI at submission.
/// If a future lift specializes on these registers, include its exact input
/// state here (or encode that specialization in `listing` before lifting).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    /// The guest program's bytes (to its end as the re-encoder found it).
    pub code: Vec<u8>,
    /// Guest address used when folding GETPC and launch allocation/float mode.
    pub code_base: u64,
    pub rsrc1: u32,
    /// Exact output of the admitted common rewrite, including the selected
    /// descriptor conversion and all scratch register assignments.
    pub common_words: Vec<u32>,
    /// Exact assembler input and identity of the decoder that produced it.
    pub listing: String,
    pub decoder: String,
    pub stage: Stage,
    pub wave: u8,
    /// Host gfx number (`aco::gfx_number`).
    pub gfx: u32,
    /// Re-encoder version (`rdna::reenc` output format and rules).
    pub reenc: u32,
    /// The ACO bridge's build id.
    pub bridge: String,
    /// Lift flags and compute RSRC2 (`aco::Bridge::lift` inputs).
    pub flags: u32,
    pub rsrc2: u32,
    /// Anything else the lift's output depends on (descriptor classes and formats, a graphics
    /// stage's interface), as the preparer encodes it.
    pub extra: Vec<u8>,
}

impl Key {
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.code.len() + self.common_words.len() * 4 + self.listing.len() + self.decoder.len() + self.bridge.len());
        b.extend_from_slice(&[self.stage as u8, self.wave]);
        for v in [self.gfx, self.reenc, self.flags, self.rsrc1, self.rsrc2] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.code_base.to_le_bytes());
        b.extend_from_slice(&(self.bridge.len() as u32).to_le_bytes());
        b.extend_from_slice(self.bridge.as_bytes());
        b.extend_from_slice(&(self.decoder.len() as u32).to_le_bytes());
        b.extend_from_slice(self.decoder.as_bytes());
        b.extend_from_slice(&(self.listing.len() as u32).to_le_bytes());
        b.extend_from_slice(self.listing.as_bytes());
        b.extend_from_slice(&(self.common_words.len() as u32).to_le_bytes());
        for &word in &self.common_words {
            b.extend_from_slice(&word.to_le_bytes());
        }
        b.extend_from_slice(&(self.code.len() as u32).to_le_bytes());
        b.extend_from_slice(&self.code);
        // Keep the established compute key bytes identical when no extension
        // was supplied. Graphics callers supply canonical graphics_extra.
        if !self.extra.is_empty() {
            b.extend_from_slice(&(self.extra.len() as u32).to_le_bytes());
            b.extend_from_slice(&self.extra);
        }
        b
    }

    /// 128-bit name of the entry (two seeded FNV-1a passes with a final mix).
    pub fn id(&self) -> String {
        let e = self.encode();
        format!("{:016x}{:016x}", hash64(&e, 0xcbf2_9ce4_8422_2325), hash64(&e, 0x8422_2325_cbf2_9ce4))
    }
}

fn hash64(b: &[u8], seed: u64) -> u64 {
    let mut h = seed;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[derive(Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    damaged: AtomicU64,
    write_errors: AtomicU64,
    hit_us: AtomicU64,
    lift_us: AtomicU64,
}

pub struct Store {
    dir: Option<PathBuf>,
    verify_hits: bool,
    quarantine: Mutex<HashMap<String, String>>,
    c: Counters,
}

/// How `get_or_lift` got its program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Store,
    Lifted,
}

impl Store {
    /// The default directory (see the module comment), or None when the store is off.
    pub fn default_dir() -> Option<PathBuf> {
        match std::env::var("DS_NATIVE_STORE") {
            Ok(v) if v == "off" || v == "0" => None,
            Ok(v) if !v.is_empty() => Some(PathBuf::from(v)),
            _ => {
                let base = std::env::var("XDG_CACHE_HOME")
                    .ok()
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .or_else(|| std::env::var("HOME").ok().map(|h| Path::new(&h).join(".cache")))?;
                Some(base.join("prism5").join("native-programs"))
            }
        }
    }

    /// Opens (creating) the store at `dir`; None gives a store that is off. A directory that cannot be
    /// created turns the store off too (the run goes on, colder).
    pub fn open(dir: Option<PathBuf>) -> Store {
        let dir = dir.filter(|d| fs::create_dir_all(d).is_ok());
        let mut q = HashMap::new();
        if let Some(d) = &dir {
            if let Ok(s) = fs::read_to_string(d.join("quarantine.txt")) {
                for l in s.lines() {
                    if let Some((id, why)) = l.split_once(' ') {
                        q.insert(id.to_string(), why.to_string());
                    }
                }
            }
        }
        Store { dir, verify_hits: std::env::var("DS_NATIVE_STORE_VERIFY").as_deref() == Ok("1"), quarantine: Mutex::new(q), c: Counters::default() }
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    fn path(&self, id: &str) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(&id[..2]).join(format!("{id}.prog")))
    }

    /// The stored program for `key`, if a whole, matching entry exists.
    pub fn get(&self, key: &Key) -> Option<Lifted> {
        let id = key.id();
        let p = self.path(&id)?;
        let b = fs::read(&p).ok()?;
        match decode(&b, key) {
            Ok(Some(l)) => Some(l),
            Ok(None) => None,
            Err(()) => {
                self.c.damaged.fetch_add(1, Ordering::Relaxed);
                let _ = fs::remove_file(&p);
                None
            }
        }
    }

    /// Stores `prog` for `key` (atomic replace). Errors are counted, not returned: the store is a cache.
    pub fn put(&self, key: &Key, prog: &Lifted) {
        let id = key.id();
        let Some(p) = self.path(&id) else { return };
        let ok = (|| -> std::io::Result<()> {
            fs::create_dir_all(p.parent().unwrap())?;
            static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
            let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let tmp = p.with_extension(format!("tmp{}-{serial}", std::process::id()));
            let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            let result = (|| {
                f.write_all(&encode(key, prog))?;
                f.sync_data()?;
                fs::rename(&tmp, &p)
            })();
            if result.is_err() { let _ = fs::remove_file(&tmp); }
            result
        })();
        match ok {
            Ok(()) => self.c.writes.fetch_add(1, Ordering::Relaxed),
            Err(_) => self.c.write_errors.fetch_add(1, Ordering::Relaxed),
        };
    }

    /// The program for `key`: from the store, else from `lift` (then stored). Returns where it came
    /// from and the microseconds that took. Lift errors are not stored (refusals are re-tried each run:
    /// a newer bridge may admit them, and its build id is in the key anyway).
    pub fn get_or_lift(
        &self,
        key: &Key,
        lift: impl FnOnce() -> Result<Lifted, String>,
    ) -> Result<(Lifted, Source, u64), String> {
        if let Some(reason) = self.quarantined(key) {
            return Err(format!("native program {} is quarantined: {reason}", key.id()));
        }
        let t = Instant::now();
        if let Some(l) = self.get(key) {
            let us = t.elapsed().as_micros() as u64;
            self.c.hits.fetch_add(1, Ordering::Relaxed);
            self.c.hit_us.fetch_add(us, Ordering::Relaxed);
            if self.verify_hits {
                let fresh = lift()?;
                if fresh.code != l.code || fresh.vgprs != l.vgprs || fresh.attribute_ring != l.attribute_ring {
                    let reason = "fresh lift differs from stored native program";
                    self.quarantine(key, reason);
                    return Err(format!("native program {}: {reason}", key.id()));
                }
                eprintln!("native store verified {} against fresh lift", key.id());
            }
            return Ok((l, Source::Store, us));
        }
        self.c.misses.fetch_add(1, Ordering::Relaxed);
        let l = lift()?;
        let us = t.elapsed().as_micros() as u64;
        self.c.lift_us.fetch_add(us, Ordering::Relaxed);
        self.put(key, &l);
        Ok((l, Source::Lifted, us))
    }

    /// The reason `key` is pinned off native, if it is.
    pub fn quarantined(&self, key: &Key) -> Option<String> {
        self.quarantine.lock().unwrap().get(&key.id()).cloned()
    }

    /// Pins `key` off native with `reason` (kept across runs; appended to quarantine.txt).
    pub fn quarantine(&self, key: &Key, reason: &str) {
        let id = key.id();
        let reason = reason.replace('\n', " ");
        let mut q = self.quarantine.lock().unwrap();
        if q.insert(id.clone(), reason.clone()).is_none() {
            if let Some(d) = &self.dir {
                if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(d.join("quarantine.txt")) {
                    let _ = writeln!(f, "{id} {reason}");
                }
            }
        }
    }

    /// One status line: hits/misses with the time each took in total, writes, damaged entries,
    /// quarantined programs.
    pub fn status(&self) -> String {
        let c = &self.c;
        let (h, m) = (c.hits.load(Ordering::Relaxed), c.misses.load(Ordering::Relaxed));
        let avg = |us: u64, n: u64| us.checked_div(n).unwrap_or(0);
        format!(
            "program store {}: {h} hits ({} us avg), {m} lifted ({} us avg), {} written, {} write errors, {} damaged, {} quarantined",
            self.dir.as_ref().map_or("off".into(), |d| d.display().to_string()),
            avg(c.hit_us.load(Ordering::Relaxed), h),
            avg(c.lift_us.load(Ordering::Relaxed), m),
            c.writes.load(Ordering::Relaxed),
            c.write_errors.load(Ordering::Relaxed),
            c.damaged.load(Ordering::Relaxed),
            self.quarantine.lock().unwrap().len(),
        )
    }
}

// Entry: MAGIC, FORMAT, key length, key bytes, vgprs, code dwords, code, log length, log, checksum of
// everything before it. Graphics format 3 appends the attribute-ring metadata before the checksum.
fn encode(key: &Key, p: &Lifted) -> Vec<u8> {
    let k = key.encode();
    let mut b = Vec::with_capacity(32 + k.len() + p.code.len() * 4 + p.log.len());
    b.extend_from_slice(MAGIC);
    let format = if key.stage == Stage::Compute { FORMAT } else { FORMAT_GRAPHICS };
    b.extend_from_slice(&format.to_le_bytes());
    b.extend_from_slice(&(k.len() as u32).to_le_bytes());
    b.extend_from_slice(&k);
    b.extend_from_slice(&p.vgprs.to_le_bytes());
    b.extend_from_slice(&(p.code.len() as u32).to_le_bytes());
    for w in &p.code {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&(p.log.len() as u32).to_le_bytes());
    b.extend_from_slice(p.log.as_bytes());
    if format == FORMAT_GRAPHICS {
        let fields = p.attribute_ring.map_or([u32::MAX, 0, 0], |ring| [ring.user_sgpr, ring.host_user_sgprs, ring.param_exports]);
        for field in fields {
            b.extend_from_slice(&field.to_le_bytes());
        }
    }
    let sum = hash64(&b, 0x5eed);
    b.extend_from_slice(&sum.to_le_bytes());
    b
}

/// Ok(Some) a matching entry, Ok(None) a whole entry for another key or format, Err a damaged one.
fn decode(b: &[u8], key: &Key) -> Result<Option<Lifted>, ()> {
    if b.len() < 8 + 4 + 4 + 8 || &b[..8] != MAGIC {
        return Err(());
    }
    let (body, sum) = b.split_at(b.len() - 8);
    if hash64(body, 0x5eed).to_le_bytes() != sum {
        return Err(());
    }
    let mut at = 8;
    let u32_at = |at: &mut usize| -> Result<u32, ()> {
        let v = body.get(*at..*at + 4).ok_or(())?;
        *at += 4;
        Ok(u32::from_le_bytes(v.try_into().unwrap()))
    };
    let format = if key.stage == Stage::Compute { FORMAT } else { FORMAT_GRAPHICS };
    if u32_at(&mut at)? != format {
        return Ok(None);
    }
    let kl = u32_at(&mut at)? as usize;
    let k = body.get(at..at + kl).ok_or(())?;
    at += kl;
    if k != key.encode().as_slice() {
        return Ok(None);
    }
    let vgprs = u32_at(&mut at)?;
    let n = u32_at(&mut at)? as usize;
    let code = body.get(at..at + n * 4).ok_or(())?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    at += n * 4;
    let ll = u32_at(&mut at)? as usize;
    let log = String::from_utf8_lossy(body.get(at..at + ll).ok_or(())?).into_owned();
    at += ll;
    let attribute_ring = if format == FORMAT_GRAPHICS {
        let user_sgpr = u32_at(&mut at)?;
        let host_user_sgprs = u32_at(&mut at)?;
        let param_exports = u32_at(&mut at)?;
        let guest_user_sgprs = ((key.rsrc2 >> 1) & 31) | (((key.rsrc2 >> 27) & 1) << 5);
        match user_sgpr {
            u32::MAX if host_user_sgprs == 0 && param_exports == 0 => None,
            0..=28 if key.stage == Stage::Geometry && user_sgpr == guest_user_sgprs.next_multiple_of(4) &&
                host_user_sgprs == user_sgpr + 4 && (1..=32).contains(&param_exports) =>
                Some(AttributeRing { user_sgpr, host_user_sgprs, param_exports }),
            _ => return Err(()),
        }
    } else {
        None
    };
    if at != body.len() {
        return Err(());
    }
    Ok(Some(Lifted { code, vgprs, log, attribute_ring }))
}

/// Guest registers outside the code that a graphics lift's output can depend on, by stage (R2
/// 18:17Z point 4). Pixel: which interpolants arrive in which VGPRs (SPI_PS_INPUT_ENA/ADDR,
/// SPI_PS_IN_CONTROL, SPI_BARYC_CNTL), per-attribute modes (SPI_PS_INPUT_CNTL_0..31: FP16, flat,
/// defaults), and the export formats and masks (SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT,
/// CB_SHADER_MASK, DB_SHADER_CONTROL). Geometry (NGG): the NGG mode and subgroup sizes
/// (VGT_SHADER_STAGES_EN, GE_CNTL, VGT_GS_ONCHIP_CNTL, GE_MAX_OUTPUT_PER_SUBGROUP, GE_NGG_SUBGRP_CNTL;
/// passthrough or not decides what v0 holds), and the outputs (SPI_VS_OUT_CONFIG,
/// SPI_SHADER_IDX_FORMAT, SPI_SHADER_POS_FORMAT, PA_CL_VS_OUT_CNTL, VGT_PRIMITIVEID_EN).
pub fn graphics_key_regs(stage: Stage) -> &'static [u32] {
    const PS: [u32; 41] = {
        let mut r = [0u32; 41];
        let fixed = [0x286cc, 0x286d0, 0x286d8, 0x286e0, 0x28710, 0x28714, 0x2823c, 0x2880c, 0x28644];
        let mut i = 0;
        while i < fixed.len() {
            r[i] = fixed[i];
            i += 1;
        }
        let mut k = 1;
        while k < 32 {
            r[8 + k] = 0x28644 + 4 * k as u32; // SPI_PS_INPUT_CNTL_1..31 (CNTL_0 is in `fixed`)
            k += 1;
        }
        r
    };
    const NGG: [u32; 10] = [0x28b54, 0x3096c, 0x28a44, 0x287fc, 0x28b4c, 0x286c4, 0x28708, 0x2870c, 0x2881c, 0x28a84];
    match stage {
        Stage::Pixel => &PS,
        Stage::Geometry => &NGG,
        Stage::Compute | Stage::Hull => &[],
    }
}

/// The canonical `Key::extra` bytes for a graphics lift: a version byte, then (address, value)
/// of every [`graphics_key_regs`] register as read from the draw's guest state, little-endian.
pub fn graphics_extra(stage: Stage, read: impl Fn(u32) -> u32) -> Vec<u8> {
    let mut out = vec![1u8];
    for &a in graphics_key_regs(stage) {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&read(a).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_key_registers() {
        let ps = graphics_key_regs(Stage::Pixel);
        let mut sorted = ps.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), ps.len(), "no duplicates");
        assert!(ps.contains(&0x286c0) && ps.contains(&0x28644) && ps.contains(&0x28714));
        let a = graphics_extra(Stage::Geometry, |r| if r == 0x28b54 { 0x0200_2000 } else { 0 });
        let b = graphics_extra(Stage::Geometry, |r| if r == 0x28b54 { 0x0000_2000 } else { 0 });
        assert_ne!(a, b, "passthrough and non-passthrough NGG key differently");
        assert_eq!(a.len(), 1 + 8 * 10);
    }

    fn key(code: &[u8]) -> Key {
        Key { code: code.to_vec(), code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, common_words: vec![1, 2, 3], listing: "s_endpgm".into(), decoder: "test-llvm".into(), stage: Stage::Compute, wave: 64, gfx: 1150, reenc: 3, bridge: "b1".into(), flags: 1, rsrc2: 0x8c, extra: Vec::new() }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("p5-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn prog() -> Lifted {
        Lifted { code: vec![0xbfb00000, 1, 2], vgprs: 24, log: "ok".into(), attribute_ring: None }
    }

    #[test]
    fn graphics_attribute_ring_roundtrips_without_changing_compute_format() {
        let compute = key(&[1, 2, 3]);
        let bytes = encode(&compute, &prog());
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), FORMAT);
        assert_eq!(decode(&bytes, &compute).unwrap().unwrap().attribute_ring, None);
        let mut graphics = compute;
        graphics.stage = Stage::Geometry;
        let mut lifted = prog();
        lifted.attribute_ring = Some(AttributeRing { user_sgpr: 8, host_user_sgprs: 12, param_exports: 3 });
        let bytes = encode(&graphics, &lifted);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), FORMAT_GRAPHICS);
        let stored = decode(&bytes, &graphics).unwrap().unwrap();
        assert_eq!(stored.code, lifted.code);
        assert_eq!(stored.attribute_ring, lifted.attribute_ring);
        lifted.attribute_ring.as_mut().unwrap().host_user_sgprs = 10;
        assert!(decode(&encode(&graphics, &lifted), &graphics).is_err());
    }

    #[test]
    fn concurrent_writes_keep_a_complete_entry() {
        let d = dir("concurrent");
        let store = Store::open(Some(d.clone()));
        let k = key(b"same-shader");
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| store.put(&k, &prog()));
            }
        });
        assert_eq!(store.get(&k).unwrap().code, prog().code);
        assert_eq!(store.c.write_errors.load(Ordering::Relaxed), 0);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn second_open_is_warm_and_every_key_field_counts() {
        let d = dir("warm");
        let s = Store::open(Some(d.clone()));
        let k = key(b"\x01\x02\x03\x04");
        let (_, src, _) = s.get_or_lift(&k, || Ok(prog())).unwrap();
        assert_eq!(src, Source::Lifted);
        let s2 = Store::open(Some(d.clone()));
        let (l, src, _) = s2.get_or_lift(&k, || panic!("must not lift")).unwrap();
        assert_eq!(src, Source::Store);
        assert_eq!((l.code, l.vgprs, l.log.as_str()), (prog().code, 24, "ok"));
        let mut other = k.clone();
        other.bridge = "b2".into();
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.code[0] ^= 1;
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.code_base += 256;
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.rsrc1 ^= 1;
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.common_words[0] ^= 1;
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.listing.push_str("\ns_nop 0");
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.decoder.push('2');
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.wave = 32;
        assert!(s2.get(&other).is_none());
        let mut other = k.clone();
        other.extra = vec![1];
        assert!(s2.get(&other).is_none());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn verified_hit_rejects_an_independent_lift_mismatch() {
        let d = dir("verify");
        let mut s = Store::open(Some(d.clone()));
        s.verify_hits = true;
        let k = key(b"same guest code");
        s.put(&k, &prog());
        assert_eq!(s.get_or_lift(&k, || Ok(prog())).unwrap().1, Source::Store);
        let mut other = prog();
        other.code[0] ^= 1;
        assert!(s.get_or_lift(&k, || Ok(other)).is_err());
        assert!(s.quarantined(&k).is_some());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn verified_graphics_hit_checks_attribute_ring_metadata() {
        let d = dir("verify-graphics");
        let mut s = Store::open(Some(d.clone()));
        s.verify_hits = true;
        let mut k = key(b"same graphics code");
        k.stage = Stage::Geometry;
        k.extra = graphics_extra(Stage::Geometry, |_| 0);
        let mut original = prog();
        original.attribute_ring = Some(AttributeRing { user_sgpr: 8, host_user_sgprs: 12, param_exports: 1 });
        s.put(&k, &original);
        let mut other = original.clone();
        other.attribute_ring.as_mut().unwrap().param_exports = 2;
        assert!(s.get_or_lift(&k, || Ok(other)).is_err());
        assert!(s.quarantined(&k).is_some());
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn damaged_entry_is_a_miss_and_removed() {
        let d = dir("damaged");
        let s = Store::open(Some(d.clone()));
        let k = key(b"abcd");
        s.put(&k, &prog());
        let p = s.path(&k.id()).unwrap();
        let mut b = fs::read(&p).unwrap();
        let n = b.len();
        b[n / 2] ^= 0xff;
        fs::write(&p, b).unwrap();
        assert!(s.get(&k).is_none());
        assert!(!p.exists());
        assert!(s.status().contains("1 damaged"), "{}", s.status());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn refusals_are_not_stored_and_quarantine_persists() {
        let d = dir("quar");
        let s = Store::open(Some(d.clone()));
        let k = key(b"zz");
        assert!(s.get_or_lift(&k, || Err("refused".into())).is_err());
        assert!(s.get(&k).is_none());
        s.quarantine(&k, "fault in\nlist 3");
        let s2 = Store::open(Some(d.clone()));
        assert_eq!(s2.quarantined(&k).as_deref(), Some("fault in list 3"));
        assert!(s2.get_or_lift(&k, || panic!("quarantined program must not lift")).is_err());
        assert!(s2.quarantined(&key(b"yy")).is_none());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn off_store_always_lifts() {
        let s = Store::open(None);
        let k = key(b"q");
        assert_eq!(s.get_or_lift(&k, || Ok(prog())).unwrap().1, Source::Lifted);
        assert_eq!(s.get_or_lift(&k, || Ok(prog())).unwrap().1, Source::Lifted);
    }
}
