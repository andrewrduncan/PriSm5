//! The Metal pipeline store: what makes pipelines slow to build, kept across runs.
//!
//! - **MSL** (`to_msl`): SPIRV-Cross's output per SPIR-V stage, in memory and as a file per stage
//!   (`msl/<key>`), keyed by a hash of the SPIR-V and the conversion options. With Metal's own
//!   compiler cache warm, SPIRV-Cross is most of a pipeline's build time (measured on the title's
//!   compute stages: about 21 ms of 24).
//! - **GPU binaries** (`compute_pipeline`, `render_pipeline`, `mesh_pipeline`): `MTLBinaryArchive`
//!   files (segments, `Segments`) and an `index` of which segment holds each pipeline (by a hash
//!   of its MSL and state, `hash_bytes`). A pipeline is looked up in its segment first
//!   (`FailOnBinaryArchiveMiss`); a miss is compiled and added. This is what a cold Metal compiler
//!   cache (a new OS build, an evicted cache) would otherwise recompile: about 0.6 s a stage.
//!   Only the segments in use are open, and only a few at a time (`OPEN_BUDGET`): Metal reads a
//!   whole archive into memory when it opens one, and opening every segment at start cost 4 GiB
//!   of memory for a 6.3 GB store (2026-12-10, 219 segments, 534 of ~21,000 pipelines used).
//! - **The keys built** (`keys`): the core's pipeline keys (`cache_key`s of `build_compute` and
//!   `build_graphics`, by kind as `gpu::pcache` names them), so `pcache::stored_cheap` can answer.
//!
//! - **Libraries** (`library`): the compiled form of an MSL source that took long to compile
//!   (`LIB_SLOW_MS`), a file per source (`lib/<key>`). A pipeline is looked up by its function, so
//!   its library is needed even when the archive holds it. Metal's compiler cache makes one again
//!   in about 2 ms while it holds the source; without it the 5 MB sources of GTA VI's ray programs
//!   took 11-12 s each, every run (2026-12-26). Metal writes them with a method it does not
//!   document (`serializeToURL:error:`): asked for first, and without it nothing is saved.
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
use objc2_foundation::{NSArray, NSCopying, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice, MTLFunction, MTLLibrary, MTLMeshRenderPipelineDescriptor, MTLPipelineOption,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Mtl<P> = Retained<ProtocolObject<P>>;

/// The store's format and the MSL conversion's: a change makes older stores unread.
/// 3: pipelines indexed by segment (segments of schema 2 have no index).
pub const SCHEMA: u32 = 3;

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

/// A stable 64-bit hash of bytes (the same across runs and builds): a pipeline's key in the index.
pub fn hash_bytes(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ SCHEMA as u64;
    for p in parts {
        h = (h ^ p.len() as u64).wrapping_mul(0x100_0000_01b3).rotate_left(17);
        for &b in p.iter() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        h ^= h >> 29;
    }
    h
}

// ---- MSL files -----------------------------------------------------------------------------------

const MAGIC: &[u8; 8] = b"RXMSL\0\0\x01";
/// A file of `msl_pair`: the keys of its two MSL files, or `!` and why there are none.
const PAIR: &[u8] = b"RXPAIR\0\x01";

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

/// The archive files (segments): `pipelines.archive`, then `pipelines.<n>.archive`. Pipelines
/// are looked up in all of them. Each is written once, from a new archive, and never again: an
/// archive serialized, added to and serialized again fails to write more often than not ("missing
/// 'vertex' stage" / "expecting 'fragment' stage in pipeline no. N", 2026-12-08, with pipelines
/// that write fine on their own and together in a new archive), and while it did, nothing compiled
/// was kept: 1,254 pipelines compiled in one play session, first-visit freezes of up to 22 s,
/// every run.
///
/// Segments are opened when a pipeline they hold is looked up, and closed (least recently used
/// first) once the open ones' files pass `OPEN_BUDGET`. A segment the index does not name (written
/// before a crash, or every pipeline of it written again in a later one) is removed at open.
struct Segments {
    /// The segment files, by number.
    files: HashMap<u32, PathBuf>,
    /// Which segment holds each pipeline (pipeline key, `hash_bytes`).
    index: HashMap<u64, u32>,
    index_dirty: bool,
    /// The open segments, least recently used first, with their file sizes.
    open: Vec<(u32, Mtl<dyn MTLBinaryArchive>, u64)>,
    next: u32,
}

/// The open segments' files at most (one is kept open whatever its size).
const OPEN_BUDGET: u64 = 256 << 20;

/// Segments opened (`status`).
static SEGMENTS_OPENED: AtomicU64 = AtomicU64::new(0);
unsafe impl Send for Segments {}

fn segment_path(dir: &Path, n: u32) -> PathBuf {
    if n == 0 { dir.join("pipelines.archive") } else { dir.join(format!("pipelines.{n}.archive")) }
}

/// The segment number of an archive file's name.
fn segment_number(name: &str) -> Option<u32> {
    if name == "pipelines.archive" {
        return Some(0);
    }
    name.strip_prefix("pipelines.")?.strip_suffix(".archive")?.parse().ok().filter(|&n| n > 0)
}

/// A pipeline added to the archive since it was last written (a copy of its descriptor), kept
/// so a failed write can find the pipelines the archiver cannot pack and leave them out.
enum Added {
    Compute(Retained<MTLComputePipelineDescriptor>),
    Render(Retained<MTLRenderPipelineDescriptor>),
    Mesh(Retained<MTLMeshRenderPipelineDescriptor>),
}
unsafe impl Send for Added {}

impl Added {
    fn add_to(&self, a: &ProtocolObject<dyn MTLBinaryArchive>) -> bool {
        match self {
            Added::Compute(d) => a.addComputePipelineFunctionsWithDescriptor_error(d).is_ok(),
            Added::Render(d) => a.addRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
            Added::Mesh(d) => a.addMeshRenderPipelineFunctionsWithDescriptor_error(d).is_ok(),
        }
    }

    /// Its functions' names (for the log).
    fn names(&self) -> String {
        let n = |f: Option<Mtl<dyn MTLFunction>>| f.map_or("-".to_string(), |f| f.name().to_string());
        match self {
            Added::Compute(d) => format!("compute {}", n(d.computeFunction())),
            Added::Render(d) => format!("render vs {} fs {}", n(d.vertexFunction()), n(d.fragmentFunction())),
            Added::Mesh(d) => format!("mesh os {} ms {} fs {}", n(d.objectFunction()), n(d.meshFunction()), n(d.fragmentFunction())),
        }
    }
}

/// `DS_MSL_MAP_MIB=<n>`: the in-memory MSL map holds at most n MiB of source, the least recently
/// used dropped past it (to three quarters of it). A dropped stage comes back from its file, or is
/// converted again (deterministic), at its next pipeline: the same MSL either way. Default 32 MiB;
/// `DS_MSL_MAP_MIB=0` keeps all of it all session (191 MB of the heap in play, 2026-12-11).
fn msl_map_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| Some(std::env::var("DS_MSL_MAP_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(32)).filter(|&m| m > 0).map(|m| m << 20))
}

/// MSL by key, with use ticks for `msl_map_cap`.
#[derive(Default)]
struct MslMap {
    map: HashMap<u64, (Arc<Msl>, u64)>,
    tick: u64,
    bytes: u64,
}

/// MSL map: [entries dropped, bytes dropped].
pub(crate) static MSL_DROPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl MslMap {
    fn get(&mut self, key: u64) -> Option<Arc<Msl>> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(&key).map(|e| {
            e.1 = t;
            e.0.clone()
        })
    }

    fn insert(&mut self, key: u64, m: Arc<Msl>) {
        self.tick += 1;
        let size = m.source.len() as u64;
        if let Some(old) = self.map.insert(key, (m, self.tick)) {
            self.bytes -= old.0.source.len() as u64;
        }
        self.bytes += size;
        let Some(cap) = msl_map_cap() else { return };
        if self.bytes <= cap {
            return;
        }
        let mut by_age: Vec<(u64, u64)> = self.map.iter().map(|(k, e)| (e.1, *k)).collect();
        by_age.sort_unstable();
        for (_, k) in by_age {
            if self.bytes <= cap / 4 * 3 || k == key {
                break;
            }
            if let Some(e) = self.map.remove(&k) {
                let b = e.0.source.len() as u64;
                self.bytes -= b;
                MSL_DROPPED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                MSL_DROPPED[1].fetch_add(b, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

/// A pipeline store in a directory (one per process in the backend: `global`).
pub struct Store {
    dir: Option<PathBuf>,
    read_only: bool,
    /// The archive segments.
    archive: Mutex<Segments>,
    /// The pipelines added since the archive was last written, with their keys. Held while
    /// adding; a write holds it only to take them.
    added: Mutex<Vec<(u64, Added)>>,
    /// Writes, one at a time.
    write_lock: Mutex<()>,
    /// When the oldest pipeline not yet written was added.
    first_added: Mutex<Option<std::time::Instant>>,
    archive_dirty: AtomicBool,
    msl: Mutex<MslMap>,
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

/// Libraries whose source took this long to compile are saved: Metal's own cache makes the small
/// ones again in about 2 ms.
const LIB_SLOW_MS: u64 = if cfg!(test) { 0 } else { 100 };

/// Libraries taken from their files, compiled, and the milliseconds compiling took.
static LIBS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Writes `l`'s compiled form to `to`; false where this Metal has no such method, or it failed.
fn write_library(l: &ProtocolObject<dyn MTLLibrary>, to: &Path) -> bool {
    use objc2::runtime::{AnyObject, Bool, NSObjectProtocol};
    let sel = objc2::sel!(serializeToURL:error:);
    if !l.respondsToSelector(sel) {
        return false;
    }
    let to = url(to);
    let mut err: *mut AnyObject = std::ptr::null_mut();
    // SAFETY: the library has the method; it takes the URL and where to leave an autoreleased
    // error, and returns whether it wrote the file.
    let ok: Bool = unsafe { objc2::msg_send![l, serializeToURL: &*to, error: &mut err] };
    ok.as_bool()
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
                let _ = std::fs::create_dir_all(r.join(&name).join("lib"));
            }
            r.join(name)
        });
        let mut bad = 0u64;
        let mut files = HashMap::new();
        let mut index = HashMap::new();
        let mut next = 0;
        if let Some(d) = &dir {
            files = std::fs::read_dir(d)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| Some((segment_number(&e.file_name().to_string_lossy())?, e.path())))
                .collect();
            next = files.keys().max().map_or(0, |n| n + 1);
            if let Ok(b) = std::fs::read(d.join("index")) {
                // (key, segment) records; a torn or foreign file reads as none.
                if b.len() % 12 == 0 {
                    for r in b.chunks_exact(12) {
                        let seg = u32::from_le_bytes(r[8..].try_into().unwrap());
                        if files.contains_key(&seg) {
                            index.insert(u64::from_le_bytes(r[..8].try_into().unwrap()), seg);
                        }
                    }
                } else {
                    bad += 1;
                }
            }
            let used: HashSet<u32> = index.values().copied().collect();
            files.retain(|n, p| {
                let keep = used.contains(n);
                if !keep {
                    bad += 1;
                    if !read_only {
                        let _ = std::fs::remove_file(p);
                    }
                }
                keep
            });
        }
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
            archive: Mutex::new(Segments { files, index, index_dirty: false, open: Vec::new(), next }),
            first_added: Mutex::new(None),
            added: Mutex::new(Vec::new()),
            write_lock: Mutex::new(()),
            archive_dirty: AtomicBool::new(false),
            msl: Mutex::new(MslMap::default()),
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

    /// The programs `refuse` was told of: in how many sessions, and the last error. (The store is
    /// one OS build's and GPU's: another compiler tries them again.)
    pub fn refusals(&self) -> std::collections::BTreeMap<u64, (u32, String)> {
        let mut out = std::collections::BTreeMap::new();
        let text = self.dir.as_ref().and_then(|d| std::fs::read_to_string(d.join("refused")).ok()).unwrap_or_default();
        for (key, error) in text.lines().filter_map(|l| l.split_once(' ')).filter_map(|(k, e)| Some((u64::from_str_radix(k, 16).ok()?, e))) {
            let r: &mut (u32, String) = out.entry(key).or_default();
            *r = (r.0 + 1, error.to_string());
        }
        out
    }

    /// Notes that the compiler gave up on program `key` in this session (once a session).
    pub fn refuse(&self, key: u64, error: &str) {
        use std::io::Write;
        let Some(d) = self.dir.as_ref().filter(|_| !self.read_only) else { return };
        let line = format!("{key:016x} {}\n", error.split_whitespace().collect::<Vec<_>>().join(" "));
        let r = std::fs::OpenOptions::new().create(true).append(true).open(d.join("refused")).and_then(|mut f| f.write_all(line.as_bytes()));
        if let Err(e) = r {
            crate::warn!("metal pipeline store: refused programs not noted: {e}");
        }
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    fn msl_key(words: &[u32], dispatch_base: bool) -> u64 {
        hash(&[words, &[dispatch_base as u32, shader::MSL_VERSION.0, shader::MSL_VERSION.1, shader::msl_variant(words)]])
    }

    /// Whether `to_msl` has these words' MSL already, in memory or as a file.
    pub fn has_msl(&self, words: &[u32], dispatch_base: bool) -> bool {
        let key = Self::msl_key(words, dispatch_base);
        self.msl.lock().unwrap().get(key).is_some() || self.dir.as_ref().is_some_and(|d| d.join("msl").join(format!("{key:016x}")).exists())
    }

    /// Whether the compute program of `source` needs no compiler: its library is a file and its
    /// pipeline in the archive.
    pub fn holds(&self, source: &str, entry: &str) -> bool {
        !archive_off()
            && self.archive.lock().unwrap().index.contains_key(&hash_bytes(&[source.as_bytes(), entry.as_bytes()]))
            && self.dir.as_ref().is_some_and(|d| d.join("lib").join(format!("{:016x}", hash_bytes(&[source.as_bytes()]))).exists())
    }

    /// The MSL of a SPIR-V stage (`shader::to_msl_with`), from memory, its file, or converted.
    pub fn to_msl(&self, words: &[u32], dispatch_base: bool) -> Result<Arc<Msl>, String> {
        let key = Self::msl_key(words, dispatch_base);
        if let Some(m) = self.kept_msl(key) {
            return Ok(m);
        }
        let m = Arc::new(shader::to_msl_with(words, dispatch_base)?);
        self.count(MSL_MADE, 1);
        if self.dir.is_some() && !self.read_only {
            self.msl_pending.lock().unwrap().push((key, encode_msl(&m)));
        }
        self.msl.lock().unwrap().insert(key, m.clone());
        Ok(m)
    }

    /// The MSL kept as `key`, from memory or its file.
    fn kept_msl(&self, key: u64) -> Option<Arc<Msl>> {
        if let Some(m) = self.msl.lock().unwrap().get(key) {
            self.count(MSL_MEM, 1);
            return Some(m);
        }
        if let Some(d) = &self.dir {
            if let Ok(b) = std::fs::read(d.join("msl").join(format!("{key:016x}"))) {
                match decode_msl(&b) {
                    Some(m) => {
                        self.count(MSL_FILE, 1);
                        let m = Arc::new(m);
                        self.msl.lock().unwrap().insert(key, m.clone());
                        return Some(m);
                    }
                    None => {
                        self.count(BAD_FILES, 1);
                    }
                }
            }
        }
        None
    }

    /// The MSL of two stages that `make` rewrites from others, or its refusal: made once and found
    /// again in later sessions by `from`, a hash of all the answer follows from (the rewriting
    /// code's own too).
    pub fn msl_pair(&self, from: u64, make: impl FnOnce() -> Result<(Vec<u32>, Vec<u32>), String>) -> Result<(Msl, Msl), String> {
        let read = self.dir.as_ref().and_then(|d| std::fs::read(d.join("msl").join(format!("{from:016x}"))).ok());
        if let Some(b) = read.as_deref().and_then(|b| b.strip_prefix(PAIR)) {
            if let Some(e) = b.strip_prefix(b"!") {
                return Err(String::from_utf8_lossy(e).into_owned());
            }
            if let Ok(keys) = <[u8; 16]>::try_from(b) {
                let [v, f] = [0, 8].map(|at| self.kept_msl(u64::from_le_bytes(keys[at..at + 8].try_into().unwrap())));
                if let (Some(v), Some(f)) = (v, f) {
                    return Ok(((*v).clone(), (*f).clone()));
                }
            }
        }
        let keep = |b: &[u8]| {
            if self.dir.is_some() && !self.read_only {
                self.msl_pending.lock().unwrap().push((from, [PAIR, b].concat()));
            }
        };
        match make() {
            Ok((v, f)) => {
                let made = (self.to_msl(&v, false)?, self.to_msl(&f, false)?);
                keep(&[Self::msl_key(&v, false).to_le_bytes(), Self::msl_key(&f, false).to_le_bytes()].concat());
                Ok(((*made.0).clone(), (*made.1).clone()))
            }
            Err(e) => {
                keep(&[b"!", e.as_bytes()].concat());
                Err(e)
            }
        }
    }

    /// The library of `source` (`entry` one of its functions): from its file, else compiled with
    /// `options` (which follow from the source) and saved if that took `LIB_SLOW_MS`.
    pub fn library(&self, source: &str, entry: &str, options: &MTLCompileOptions) -> Result<Mtl<dyn MTLLibrary>, String> {
        let dev = &device().dev;
        let file = self.dir.as_ref().map(|d| d.join("lib").join(format!("{:016x}", hash_bytes(&[source.as_bytes()]))));
        if let Some(f) = file.as_ref().filter(|f| f.exists()) {
            match dev.newLibraryWithURL_error(&url(f)) {
                Ok(l) if l.newFunctionWithName(&NSString::from_str(entry)).is_some() => {
                    LIBS[0].fetch_add(1, Ordering::Relaxed);
                    return Ok(l);
                }
                _ => {
                    self.count(BAD_FILES, 1);
                }
            }
        }
        let t = std::time::Instant::now();
        let _building = crate::gpu::pcache::from_source();
        let l = dev.newLibraryWithSource_options_error(&NSString::from_str(source), Some(options)).map_err(|e| e.localizedDescription().to_string())?;
        let ms = t.elapsed().as_millis() as u64;
        LIBS[1].fetch_add(1, Ordering::Relaxed);
        LIBS[2].fetch_add(ms, Ordering::Relaxed);
        if let Some(f) = file.filter(|_| !self.read_only && ms >= LIB_SLOW_MS) {
            // (A name of its own: two threads may compile the same source.)
            static N: AtomicU64 = AtomicU64::new(0);
            let tmp = f.with_extension(format!("{}.tmp", N.fetch_add(1, Ordering::Relaxed)));
            if write_library(&l, &tmp) && std::fs::rename(&tmp, &f).is_ok() {
                self.count(WRITTEN, 1);
            } else {
                let _ = std::fs::remove_file(&tmp);
                self.count(WRITE_FAILS, 1);
            }
        }
        Ok(l)
    }

    /// Segment `n`, opened if it is not (closing the least recently used past `OPEN_BUDGET`).
    /// An unreadable one is removed, with its index entries.
    fn segment(&self, n: u32) -> Option<Mtl<dyn MTLBinaryArchive>> {
        let path = {
            let mut segs = self.archive.lock().unwrap();
            if let Some(i) = segs.open.iter().position(|o| o.0 == n) {
                let o = segs.open.remove(i);
                let a = o.1.clone();
                segs.open.push(o);
                return Some(a);
            }
            segs.files.get(&n)?.clone()
        };
        // Opened without the lock: other pipelines' lookups go on meanwhile.
        let opened = Self::new_archive(Some(&path));
        let mut segs = self.archive.lock().unwrap();
        match opened {
            Ok(a) => {
                SEGMENTS_OPENED.fetch_add(1, Ordering::Relaxed);
                if !segs.open.iter().any(|o| o.0 == n) {
                    let size = std::fs::metadata(&path).map_or(0, |m| m.len());
                    segs.open.push((n, a.clone(), size));
                    while segs.open.len() > 1 && segs.open.iter().map(|o| o.2).sum::<u64>() > OPEN_BUDGET {
                        segs.open.remove(0);
                    }
                }
                Some(a)
            }
            // (Not the file's fault: no descriptor left to open it with, as GTA VI ran out of
            // them on 2026-12-26 and good segments were removed for it. It stays.)
            Err(e) if std::fs::File::open(&path).is_err_and(|o| o.kind() != std::io::ErrorKind::NotFound) => {
                crate::warn!("metal pipeline store: {} not opened ({e}); kept", path.display());
                None
            }
            Err(e) => {
                crate::warn!("metal pipeline store: {} unreadable ({e}); ignored", path.display());
                self.count(BAD_FILES, 1);
                segs.files.remove(&n);
                segs.index.retain(|_, s| *s != n);
                segs.index_dirty = true;
                if !self.read_only {
                    let _ = std::fs::remove_file(&path);
                }
                None
            }
        }
    }

    fn new_archive(from: Option<&Path>) -> Result<Mtl<dyn MTLBinaryArchive>, String> {
        let d = MTLBinaryArchiveDescriptor::new();
        if let Some(p) = from {
            d.setUrl(Some(&url(p)));
        }
        device().dev.newBinaryArchiveWithDescriptor_error(&d).map_err(|e| e.localizedDescription().to_string())
    }

    fn serialize(a: &ProtocolObject<dyn MTLBinaryArchive>, to: &Path) -> Result<(), String> {
        a.serializeToURL_error(&url(to)).map_err(|e| e.localizedDescription().to_string())
    }

    /// Pipeline `key` from its segment (`attach`ed to the descriptor, `lookup` with
    /// `FailOnBinaryArchiveMiss`), else compiled (no archive attached) and its binaries added.
    fn pipeline<T>(
        &self,
        key: u64,
        attach: impl Fn(&NSArray<ProtocolObject<dyn MTLBinaryArchive>>),
        lookup: impl Fn(MTLPipelineOption) -> Result<T, String>,
        added: impl Fn() -> Added,
    ) -> Result<T, String> {
        let none = NSArray::from_retained_slice(&[]);
        // DS_METAL_ARCHIVE=0: neither looked up nor added (every pipeline compiled). (Metal's
        // shader validation, MTL_SHADER_VALIDATION=1, crashes loading an archive's blocks.)
        if archive_off() {
            attach(&none);
            self.count(ARCHIVE_MISS, 1);
            return lookup(MTLPipelineOption::None);
        }
        let seg = self.archive.lock().unwrap().index.get(&key).copied();
        if let Some(a) = seg.and_then(|n| self.segment(n)) {
            attach(&NSArray::from_retained_slice(&[a]));
            let found = lookup(MTLPipelineOption::FailOnBinaryArchiveMiss);
            attach(&none);
            if let Ok(p) = found {
                self.count(ARCHIVE_HIT, 1);
                return Ok(p);
            }
        }
        attach(&none);
        let building = crate::gpu::pcache::from_source();
        let p = lookup(MTLPipelineOption::None)?;
        drop(building);
        self.count(ARCHIVE_MISS, 1);
        if !self.read_only && self.dir.is_some() {
            self.added.lock().unwrap().push((key, added()));
            self.first_added.lock().unwrap().get_or_insert_with(std::time::Instant::now);
            self.archive_dirty.store(true, Ordering::Release);
        }
        Ok(p)
    }

    /// `key`: the pipeline's (`hash_bytes` of everything that makes it: MSL, entry, state).
    pub fn compute_pipeline(&self, key: u64, f: &ProtocolObject<dyn MTLFunction>) -> Result<Mtl<dyn MTLComputePipelineState>, String> {
        let d = MTLComputePipelineDescriptor::new();
        d.setComputeFunction(Some(f));
        self.pipeline(
            key,
            |a| d.setBinaryArchives(Some(a)),
            |o| device().dev.newComputePipelineStateWithDescriptor_options_reflection_error(&d, o, None).map_err(|e| format!("compute pipeline: {}", e.localizedDescription())),
            || Added::Compute(d.copy()),
        )
    }

    pub fn render_pipeline(&self, key: u64, d: &MTLRenderPipelineDescriptor) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
        self.pipeline(
            key,
            |a| d.setBinaryArchives(Some(a)),
            |o| device().dev.newRenderPipelineStateWithDescriptor_options_reflection_error(d, o, None).map_err(|e| format!("render pipeline: {}", e.localizedDescription())),
            || Added::Render(d.copy()),
        )
    }

    pub fn mesh_pipeline(&self, key: u64, d: &MTLMeshRenderPipelineDescriptor) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
        self.pipeline(
            key,
            |a| d.setBinaryArchives(Some(a)),
            |o| device().dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, o, None).map_err(|e| format!("render pipeline: {}", e.localizedDescription())),
            || Added::Mesh(d.copy()),
        )
    }

    /// The core built pipeline `key` of `kind` (`gpu::pcache`'s kinds: 'c' compute, 'g' graphics; 'G':
    /// this backend's own key of a graphics pipeline, `render::compile`).
    pub fn note(&self, kind: char, key: u64) {
        if self.keys.lock().unwrap().insert((kind as u8, made_by(key, rdna::SOURCE_HASH))) {
            self.keys_dirty.store(true, Ordering::Release);
        }
    }

    pub fn has(&self, kind: char, key: u64) -> bool {
        self.keys.lock().unwrap().contains(&(kind as u8, made_by(key, rdna::SOURCE_HASH)))
    }

    /// Writes what changed: new MSL files, the keys, the pipelines compiled.
    pub fn flush(&self) {
        self.flush_when(true);
    }

    /// The writer thread's: pipelines are written as a segment once there are enough of them or
    /// the oldest has waited long enough (each write is a new file, `Segments`).
    fn flush_when(&self, force: bool) {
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
        let due = force || self.added.lock().unwrap().len() >= 128 || self.first_added.lock().unwrap().is_some_and(|t| t.elapsed().as_secs() >= 30);
        if due && self.archive_dirty.swap(false, Ordering::AcqRel) {
            if let Err(e) = self.write_archive(dir) {
                self.archive_dirty.store(true, Ordering::Release);
                fail("the pipeline archive", e);
            }
        }
        // (After the segments it names.)
        let index = {
            let mut segs = self.archive.lock().unwrap();
            std::mem::take(&mut segs.index_dirty).then(|| {
                let mut b = Vec::with_capacity(segs.index.len() * 12);
                for (k, n) in &segs.index {
                    b.extend_from_slice(&k.to_le_bytes());
                    b.extend_from_slice(&n.to_le_bytes());
                }
                b
            })
        };
        if let Some(b) = index {
            if let Err(e) = write_atomic(&dir.join("index"), &b) {
                self.archive.lock().unwrap().index_dirty = true;
                fail("the pipeline index", e);
            }
        }
    }

    /// Writes the pipelines added since the last write as new segments: all together in one if
    /// it writes, else split in halves until each part does; one that cannot be written even
    /// alone is left out (and compiled again next run).
    fn write_archive(&self, dir: &Path) -> std::io::Result<()> {
        let _w = self.write_lock.lock().unwrap();
        let tried: Vec<(u64, Added)> = {
            let mut list = self.added.lock().unwrap();
            *self.first_added.lock().unwrap() = None;
            std::mem::take(&mut *list)
        };
        let tmp = dir.join("pipelines.tmp");
        let mut left_out = 0;
        let mut groups: Vec<&[(u64, Added)]> = vec![&tried];
        while let Some(g) = groups.pop() {
            if g.is_empty() {
                continue;
            }
            // (The archive written is not kept open: a lookup opens the segment if it is needed.)
            let written = Self::new_archive(None).ok().is_some_and(|a| g.iter().all(|x| x.1.add_to(&a)) && Self::serialize(&a, &tmp).is_ok());
            match written {
                true => {
                    let mut segs = self.archive.lock().unwrap();
                    let n = segs.next;
                    let p = segment_path(dir, n);
                    std::fs::rename(&tmp, &p)?;
                    segs.next += 1;
                    segs.files.insert(n, p);
                    for (k, _) in g {
                        segs.index.insert(*k, n);
                    }
                    segs.index_dirty = true;
                    self.count(WRITTEN, 1);
                }
                false if g.len() == 1 => {
                    left_out += 1;
                    crate::warn!("metal pipeline store: leaving out a pipeline the archiver cannot write ({})", g[0].1.names());
                }
                false => {
                    let (a, b) = g.split_at(g.len() / 2);
                    groups.push(b);
                    groups.push(a);
                }
            }
        }
        let segs = self.archive.lock().unwrap().files.len();
        crate::info!("metal pipeline store: {} pipelines written, {left_out} left out; {segs} archive segments", tried.len() - left_out);
        Ok(())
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
                    w.flush_when(false);
                }
            });
        }
        s
    })
}

/// The record of pipeline `key` built from this translator's output (`rdna::SOURCE_HASH`). The
/// core's keys name what is translated, not by which translator: after a change of it the store
/// said it held pipelines it had to build anew, and the frame waited for each, 15-30 s for GTA VI's
/// large programs, which are otherwise built beside the game (`tune async_big`; 2026-12-27).
fn made_by(key: u64, translator: &str) -> u64 {
    hash_bytes(&[&key.to_le_bytes(), translator.as_bytes()])
}

/// Whether the store holds pipeline `key` of `kind` (before the store opens: no).
pub fn stored(kind: char, key: u64) -> bool {
    GLOBAL.get().is_some_and(|s| s.has(kind, key))
}

/// The store's status line.
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!(
        "    metal pipeline store: MSL {} from memory, {} from files, {} converted; pipelines {} from the archive ({} segments opened), {} compiled; {} files written, {} write failures, {} unusable files ignored; libraries {} from files, {} compiled in {} ms\n",
        s[MSL_MEM], s[MSL_FILE], s[MSL_MADE], s[ARCHIVE_HIT], SEGMENTS_OPENED.load(Ordering::Relaxed), s[ARCHIVE_MISS], s[WRITTEN], s[WRITE_FAILS], s[BAD_FILES],
        LIBS[0].load(Ordering::Relaxed), LIBS[1].load(Ordering::Relaxed), LIBS[2].load(Ordering::Relaxed)
    )
}

#[cfg(test)]
mod tests;

/// `DS_METAL_ARCHIVE=0`: no binary archive looked up, added to or attached (every pipeline
/// compiled from its MSL).
fn archive_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var("DS_METAL_ARCHIVE").is_ok_and(|v| v == "0"))
}
