//! The Metal pipeline store: what makes pipelines slow to build, kept across runs.
//!
//! - **MSL** (`to_msl`): SPIRV-Cross's output per SPIR-V stage, in memory and as a file per stage
//!   (`msl/<key>`), keyed by a hash of the SPIR-V and the conversion options. With Metal's own
//!   compiler cache warm, SPIRV-Cross is most of a pipeline's build time (measured on the title's
//!   compute stages: about 21 ms of 24).
//! - **GPU binaries** (`compute_pipeline`, `render_pipeline`, `mesh_pipeline`): an
//!   `MTLBinaryArchive` (`pipelines.archive`). A pipeline is looked up there first
//!   (`FailOnBinaryArchiveMiss`); a miss is compiled and added. This is what a cold Metal compiler
//!   cache (a new OS build, an evicted cache) would otherwise recompile: about 0.6 s a stage.
//! - **The keys built** (`keys`): the core's pipeline keys (`cache_key`s of `build_compute` and
//!   `build_graphics`, by kind as `gpu::pcache` names them), so `pcache::stored_cheap` can answer.
//!
//! Libraries are still made from MSL each run: kernels cannot be serialized as libraries at run
//! time (dynamic libraries hold no kernels), and Metal's compiler cache makes a library from the
//! same source in about 2 ms.
//!
//! **Validity.** The store lives in `<dir>/metal-<schema>-<identity>`: `hal::Identity`'s cache id
//! (the GPU and the OS build) and `SCHEMA` (this format and the MSL conversion). A store of another
//! identity or schema is not read, and is removed when this one is opened.
//!
//! **Writes** never wait on a draw or a pipeline build: files are written by a writer thread every
//! two seconds (and by `flush`), each to a temporary file renamed over the old one, so a crash
//! mid-write leaves the previous file. Unreadable files are ignored (and replaced).

use super::backend::{Metal, device};
use super::shader::{self, ImageDimKind, ImageShape, Msl, SampleKind, Slot, SlotKind, Stage};
use crate::gpu::hal::Backend;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice, MTLFunction, MTLMeshRenderPipelineDescriptor, MTLPipelineOption,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Mtl<P> = Retained<ProtocolObject<P>>;

/// The store's format and the MSL conversion's: a change makes older stores unread.
pub const SCHEMA: u32 = 2;

/// Counters: MSL from memory, from its file, converted; pipelines from the archive, compiled
/// (and added); files written, write failures; unreadable files ignored.
pub static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub const MSL_MEM: usize = 0;
pub const MSL_FILE: usize = 1;
pub const MSL_MADE: usize = 2;
pub const ARCHIVE_HIT: usize = 3;
pub const ARCHIVE_MISS: usize = 4;
pub const WRITTEN: usize = 5;
pub const WRITE_FAILS: usize = 6;
pub const BAD_FILES: usize = 7;

/// A stable 64-bit hash of words (the same across runs and builds).
pub fn hash(parts: &[&[u32]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ SCHEMA as u64;
    for p in parts {
        h = (h ^ p.len() as u64).wrapping_mul(0x100_0000_01b3).rotate_left(17);
        for &w in p.iter() {
            h = (h ^ w as u64).wrapping_mul(0x100_0000_01b3);
            h ^= h >> 29;
        }
    }
    h
}

// ---- MSL files -----------------------------------------------------------------------------------

const MAGIC: &[u8; 8] = b"RXMSL\0\0\x01";

fn encode_msl(m: &Msl) -> Vec<u8> {
    let mut b = Vec::with_capacity(m.source.len() + 256);
    b.extend_from_slice(MAGIC);
    let u = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
    u(&mut b, SCHEMA);
    u(&mut b, m.stage as u32);
    u(&mut b, m.push_constants as u32);
    for v in m.local_size {
        u(&mut b, v);
    }
    u(&mut b, m.layout.size);
    u(&mut b, m.layout.slots.len() as u32);
    for s in &m.layout.slots {
        u(&mut b, s.binding);
        u(&mut b, s.spirv_binding);
        u(&mut b, s.kind as u32);
        u(&mut b, s.count);
        u(&mut b, s.offset);
        let img = s.image.map_or(0, |i| 1 | (i.dim as u32) << 1 | (i.sample as u32) << 8);
        u(&mut b, img);
    }
    u(&mut b, m.entry.len() as u32);
    b.extend_from_slice(m.entry.as_bytes());
    u(&mut b, m.source.len() as u32);
    b.extend_from_slice(m.source.as_bytes());
    let check = hash(&[&b.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |a, (i, x)| a | (*x as u32) << (i * 8))).collect::<Vec<_>>()]);
    b.extend_from_slice(&check.to_le_bytes());
    b
}

fn decode_msl(b: &[u8]) -> Option<Msl> {
    if b.len() < 16 || &b[..8] != MAGIC {
        return None;
    }
    let (body, check) = b.split_at(b.len() - 8);
    let want = hash(&[&body.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |a, (i, x)| a | (*x as u32) << (i * 8))).collect::<Vec<_>>()]);
    if u64::from_le_bytes(check.try_into().ok()?) != want {
        return None;
    }
    let mut at = 8;
    let mut u = || -> Option<u32> {
        let v = u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?);
        at += 4;
        Some(v)
    };
    if u()? != SCHEMA {
        return None;
    }
    let stage = match u()? {
        0 => Stage::Vertex,
        1 => Stage::Fragment,
        2 => Stage::Compute,
        3 => Stage::Mesh,
        _ => return None,
    };
    let push_constants = u()? != 0;
    let local_size = [u()?, u()?, u()?];
    let size = u()?;
    let n = u()?;
    let mut slots = Vec::with_capacity(n.min(4096) as usize);
    for _ in 0..n {
        let binding = u()?;
        let spirv_binding = u()?;
        let kind = match u()? {
            0 => SlotKind::Buffer,
            1 => SlotKind::UniformBuffer,
            2 => SlotKind::Texture,
            3 => SlotKind::StorageTexture,
            4 => SlotKind::Sampler,
            _ => return None,
        };
        let count = u()?;
        let offset = u()?;
        let img = u()?;
        let image = if img & 1 == 0 {
            None
        } else {
            let dim = match (img >> 1) & 0x7f {
                0 => ImageDimKind::D1,
                1 => ImageDimKind::D2,
                2 => ImageDimKind::D2Array,
                3 => ImageDimKind::D3,
                4 => ImageDimKind::Cube,
                5 => ImageDimKind::CubeArray,
                _ => return None,
            };
            let sample = match img >> 8 {
                0 => SampleKind::Float,
                1 => SampleKind::Uint,
                2 => SampleKind::Sint,
                _ => return None,
            };
            Some(ImageShape { dim, sample })
        };
        slots.push(Slot { binding, spirv_binding, kind, image, count, offset });
    }
    let elen = u()? as usize;
    let entry_at = at;
    at += elen;
    let entry = String::from_utf8(body.get(entry_at..at)?.to_vec()).ok()?;
    let slen = u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?) as usize;
    let source = String::from_utf8(body.get(at + 4..at + 4 + slen)?.to_vec()).ok()?;
    Some(Msl { source, stage, entry, layout: shader::Layout { slots, size }, push_constants, local_size })
}

// ---- the store -----------------------------------------------------------------------------------

struct Archive(Mtl<dyn MTLBinaryArchive>);
unsafe impl Send for Archive {}
unsafe impl Sync for Archive {}

/// A pipeline store in a directory (one per process in the backend: `global`).
pub struct Store {
    dir: Option<PathBuf>,
    read_only: bool,
    archive: Archive,
    /// Serializations of the archive, one at a time, and additions against them.
    archive_lock: Mutex<()>,
    archive_dirty: AtomicBool,
    msl: Mutex<HashMap<u64, Arc<Msl>>>,
    /// MSL files to write: (key, file contents).
    msl_pending: Mutex<Vec<(u64, Vec<u8>)>>,
    keys: Mutex<HashSet<(u8, u64)>>,
    keys_dirty: AtomicBool,
    /// This store's own counts (`STATS` sums every store's).
    pub counts: [AtomicU64; 8],
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

fn url(p: &Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

impl Store {
    /// The store in `<root>/metal-<schema>-<identity>` (None: in memory only). Other stores under
    /// `root` are removed unless `read_only`.
    pub fn open(root: Option<&Path>, read_only: bool) -> Store {
        let dir = root.map(|r| {
            let id = Metal::identity();
            let name = format!("metal-{SCHEMA}-{}", id.cache_uuid.iter().map(|b| format!("{b:02x}")).collect::<String>());
            if !read_only {
                if let Ok(rd) = std::fs::read_dir(r) {
                    for e in rd.flatten() {
                        let n = e.file_name().to_string_lossy().to_string();
                        if n.starts_with("metal-") && n != name {
                            crate::info!("metal pipeline store: removing {n} (another OS build, GPU or format)");
                            let _ = std::fs::remove_dir_all(e.path());
                        }
                    }
                }
                let _ = std::fs::create_dir_all(r.join(&name).join("msl"));
            }
            r.join(name)
        });
        let mut bad = 0u64;
        let dev = &device().dev;
        let new_archive = |from: Option<&Path>| {
            let d = MTLBinaryArchiveDescriptor::new();
            if let Some(p) = from {
                d.setUrl(Some(&url(p)));
            }
            dev.newBinaryArchiveWithDescriptor_error(&d)
        };
        let path = dir.as_ref().map(|d| d.join("pipelines.archive"));
        let archive = match path.as_deref().filter(|p| p.exists()) {
            Some(p) => match new_archive(Some(p)) {
                Ok(a) => a,
                Err(e) => {
                    crate::warn!("metal pipeline store: {} unreadable ({}); starting a new one", p.display(), e.localizedDescription());
                    bad += 1;
                    if !read_only {
                        let _ = std::fs::remove_file(p);
                    }
                    new_archive(None).expect("Metal: binary archive")
                }
            },
            None => new_archive(None).expect("Metal: binary archive"),
        };
        let mut keys = HashSet::new();
        if let Some(d) = &dir {
            if let Ok(b) = std::fs::read(d.join("keys")) {
                // (kind byte, key) records; a torn or foreign file reads as no keys.
                if b.len() % 9 == 0 {
                    for r in b.chunks_exact(9) {
                        keys.insert((r[0], u64::from_le_bytes(r[1..].try_into().unwrap())));
                    }
                } else {
                    bad += 1;
                }
            }
        }
        Store {
            dir,
            read_only,
            archive: Archive(archive),
            archive_lock: Mutex::new(()),
            archive_dirty: AtomicBool::new(false),
            msl: Mutex::new(HashMap::new()),
            msl_pending: Mutex::new(Vec::new()),
            keys: Mutex::new(keys),
            keys_dirty: AtomicBool::new(false),
            counts: [const { AtomicU64::new(0) }; 8],
        }
        .counted(BAD_FILES, bad)
    }

    fn count(&self, i: usize, n: u64) -> u64 {
        STATS[i].fetch_add(n, Ordering::Relaxed);
        self.counts[i].fetch_add(n, Ordering::Relaxed)
    }

    fn counted(self, i: usize, n: u64) -> Store {
        self.count(i, n);
        self
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The MSL of a SPIR-V stage (`shader::to_msl_with`), from memory, its file, or converted.
    pub fn to_msl(&self, words: &[u32], dispatch_base: bool) -> Result<Arc<Msl>, String> {
        let key = hash(&[words, &[dispatch_base as u32, shader::MSL_VERSION.0, shader::MSL_VERSION.1]]);
        if let Some(m) = self.msl.lock().unwrap().get(&key) {
            self.count(MSL_MEM, 1);
            return Ok(m.clone());
        }
        if let Some(d) = &self.dir {
            if let Ok(b) = std::fs::read(d.join("msl").join(format!("{key:016x}"))) {
                match decode_msl(&b) {
                    Some(m) => {
                        self.count(MSL_FILE, 1);
                        let m = Arc::new(m);
                        self.msl.lock().unwrap().insert(key, m.clone());
                        return Ok(m);
                    }
                    None => {
                        self.count(BAD_FILES, 1);
                    }
                }
            }
        }
        let m = Arc::new(shader::to_msl_with(words, dispatch_base)?);
        self.count(MSL_MADE, 1);
        if self.dir.is_some() && !self.read_only {
            self.msl_pending.lock().unwrap().push((key, encode_msl(&m)));
        }
        self.msl.lock().unwrap().insert(key, m.clone());
        Ok(m)
    }

    fn archives(&self) -> Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>> {
        NSArray::from_retained_slice(&[self.archive.0.clone()])
    }

    /// A pipeline from the archive (`lookup` with `FailOnBinaryArchiveMiss`), else compiled
    /// (`make`) and its binaries added (`add`).
    fn pipeline<T>(&self, lookup: impl Fn(MTLPipelineOption) -> Result<T, String>, add: impl Fn(&ProtocolObject<dyn MTLBinaryArchive>) -> bool) -> Result<T, String> {
        if let Ok(p) = lookup(MTLPipelineOption::FailOnBinaryArchiveMiss) {
            self.count(ARCHIVE_HIT, 1);
            return Ok(p);
        }
        let p = lookup(MTLPipelineOption::None)?;
        self.count(ARCHIVE_MISS, 1);
        if !self.read_only {
            let _g = self.archive_lock.lock().unwrap();
            if add(&self.archive.0) {
                self.archive_dirty.store(true, Ordering::Release);
            }
        }
        Ok(p)
    }

    pub fn compute_pipeline(&self, f: &ProtocolObject<dyn MTLFunction>) -> Result<Mtl<dyn MTLComputePipelineState>, String> {
        let d = MTLComputePipelineDescriptor::new();
        d.setComputeFunction(Some(f));
        d.setBinaryArchives(Some(&self.archives()));
        self.pipeline(
            |o| device().dev.newComputePipelineStateWithDescriptor_options_reflection_error(&d, o, None).map_err(|e| format!("compute pipeline: {}", e.localizedDescription())),
            |a| a.addComputePipelineFunctionsWithDescriptor_error(&d).is_ok(),
        )
    }

    pub fn render_pipeline(&self, d: &MTLRenderPipelineDescriptor) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
        d.setBinaryArchives(Some(&self.archives()));
        self.pipeline(
            |o| device().dev.newRenderPipelineStateWithDescriptor_options_reflection_error(d, o, None).map_err(|e| format!("render pipeline: {}", e.localizedDescription())),
            // (Not a pipeline without a fragment function (depth-only passes): the archiver
            // cannot write one ("expecting 'fragment' stage in pipeline no. N"), and once one is
            // in the archive every later write of it fails, so nothing compiled after it was
            // kept: 1,254 pipelines compiled in a 2026-12-08 play session, freezes of up to 22 s
            // on first visits each run. These compile every run instead.)
            |a| d.fragmentFunction().is_some() && a.addRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
        )
    }

    pub fn mesh_pipeline(&self, d: &MTLMeshRenderPipelineDescriptor) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
        d.setBinaryArchives(Some(&self.archives()));
        self.pipeline(
            |o| device().dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, o, None).map_err(|e| format!("render pipeline: {}", e.localizedDescription())),
            |a| d.fragmentFunction().is_some() && a.addMeshRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
        )
    }

    /// The core built pipeline `key` of `kind` (`gpu::pcache`'s kinds: 'c' compute, 'g' graphics).
    pub fn note(&self, kind: char, key: u64) {
        if self.keys.lock().unwrap().insert((kind as u8, key)) {
            self.keys_dirty.store(true, Ordering::Release);
        }
    }

    pub fn has(&self, kind: char, key: u64) -> bool {
        self.keys.lock().unwrap().contains(&(kind as u8, key))
    }

    /// Writes what changed: new MSL files, the keys, the archive.
    pub fn flush(&self) {
        let Some(dir) = self.dir.as_deref().filter(|_| !self.read_only) else { return };
        let fail = |what: &str, e: std::io::Error| {
            if self.count(WRITE_FAILS, 1) < 4 {
                crate::warn!("metal pipeline store: writing {what}: {e}");
            }
        };
        let pending = std::mem::take(&mut *self.msl_pending.lock().unwrap());
        for (key, bytes) in pending {
            match write_atomic(&dir.join("msl").join(format!("{key:016x}")), &bytes) {
                Ok(()) => self.count(WRITTEN, 1),
                Err(e) => {
                    fail("an MSL file", e);
                    0
                }
            };
        }
        if self.keys_dirty.swap(false, Ordering::AcqRel) {
            let mut b = Vec::new();
            for (k, v) in self.keys.lock().unwrap().iter() {
                b.push(*k);
                b.extend_from_slice(&v.to_le_bytes());
            }
            if let Err(e) = write_atomic(&dir.join("keys"), &b) {
                self.keys_dirty.store(true, Ordering::Release);
                fail("the keys", e);
            }
        }
        if self.archive_dirty.swap(false, Ordering::AcqRel) {
            let _g = self.archive_lock.lock().unwrap();
            let (path, tmp) = (dir.join("pipelines.archive"), dir.join("pipelines.archive.tmp"));
            let r = self.archive.0.serializeToURL_error(&url(&tmp)).map_err(|e| std::io::Error::other(e.localizedDescription().to_string())).and_then(|_| std::fs::rename(&tmp, &path));
            match r {
                Ok(()) => {
                    self.count(WRITTEN, 1);
                }
                Err(e) => {
                    self.archive_dirty.store(true, Ordering::Release);
                    fail("the pipeline archive", e);
                }
            }
        }
    }
}

// ---- the process's store ------------------------------------------------------------------------

static DIR: OnceLock<PathBuf> = OnceLock::new();
static READ_ONLY: AtomicBool = AtomicBool::new(false);
static GLOBAL: OnceLock<Arc<Store>> = OnceLock::new();

/// Where the store goes (`gpu::pcache::set_dir`); opened when the first pipeline is built (the
/// device's identity names it).
pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

pub fn set_read_only() {
    READ_ONLY.store(true, Ordering::Relaxed);
}

/// Writes what the store holds now, if it was opened (process exit: the writer thread's last
/// two seconds would otherwise wait for the next run).
pub fn flush_if_open() {
    if let Some(s) = GLOBAL.get() {
        s.flush();
    }
}

/// The process's store (in memory only before `set_dir`), and its writer thread.
pub fn global() -> &'static Store {
    GLOBAL.get_or_init(|| {
        let s = Arc::new(Store::open(DIR.get().map(|d| d.as_path()), READ_ONLY.load(Ordering::Relaxed)));
        if let Some(d) = s.dir() {
            crate::info!("metal pipeline store: {}", d.display());
            let w = s.clone();
            let _ = std::thread::Builder::new().name("metal-store".into()).spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    w.flush();
                }
            });
        }
        s
    })
}

/// Whether the store holds pipeline `key` of `kind` (before the store opens: no).
pub fn stored(kind: char, key: u64) -> bool {
    GLOBAL.get().is_some_and(|s| s.has(kind, key))
}

/// The store's status line.
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    metal pipeline store: MSL {} from memory, {} from files, {} converted; pipelines {} from the archive, {} compiled; {} files written, {} write failures, {} unreadable files ignored\n",
        s[MSL_MEM], s[MSL_FILE], s[MSL_MADE], s[ARCHIVE_HIT], s[ARCHIVE_MISS], s[WRITTEN], s[WRITE_FAILS], s[BAD_FILES]
    )
}

#[cfg(test)]
mod tests;
