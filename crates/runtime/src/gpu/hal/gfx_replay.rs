//! Bounded recordings of resolved Vulkan pipeline inputs. Legacy G recipes
//! describe draws and cannot establish a particular Vulkan creation contract.

use super::{BindingDesc, BlendState, Format, GfxBuild, GfxStage, PushRange, StageKind, Topology};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{OnceLock, mpsc};
use std::time::{Duration, Instant};

const SCHEMA: u32 = 2;
const ENGINE: &str = env!("PRISM5_GFX_CONTRACT");
const MAX_FILES: usize = 128;
const MAX_DISK: u64 = 256 << 20;
const MAX_PENDING: usize = 4;
const MIN_SOURCE: Duration = Duration::from_millis(100);
const MAX_RECORD: u64 = 12 << 20;
const MAX_JSON: usize = 48 << 20;
const MAX_WORDS: usize = 2 << 20;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Contract {
    pub fingerprint: u64,
    pub module_hashes: Vec<u64>,
    pub stage_subgroups: Vec<u32>,
    pub layout_flags: u32,
    pub create_flags: u32,
    pub color_formats: Vec<i32>,
    pub depth_stencil_formats: [i32; 2],
    pub topology: i32,
    pub polygon_mode: i32,
    pub depth_clamp: bool,
    pub range_clamp: bool,
    pub sample_count: u32,
    pub vertex_input: [u32; 2],
    pub dynamic_states: Vec<i32>,
    pub blend: Vec<[u32; 8]>,
}

impl Contract {
    pub(super) fn require_match(&self, key: u64, actual: &Self) -> Result<(), String> {
        if actual == self {
            Ok(())
        } else {
            Err(format!("g{key:016x}: creation contract changed: recorded {self:?}; actual {actual:?}"))
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Stage {
    kind: StageKind,
    spirv: Vec<u32>,
    name: String,
}

#[derive(Serialize, Deserialize)]
struct Record {
    schema: u32,
    translator: String,
    engine: String,
    source_ns: u64,
    driver: u64,
    cache_uuid: [u8; 16],
    contract: Contract,
    stages: Vec<Stage>,
    bindings: Vec<BindingDesc>,
    push_mode: bool,
    push_constants: Vec<PushRange>,
    topology_class: Topology,
    patches: bool,
    depth_clamp: bool,
    viewport_clamp: bool,
    fill: u8,
    colors: Vec<i32>,
    blend: Vec<BlendState>,
    depth: i32,
    cache_key: u64,
    code_fingerprint: u64,
}

impl Record {
    fn new(b: &GfxBuild<'_>, contract: Contract, id: super::Identity, elapsed: Duration) -> Self {
        Self {
            schema: SCHEMA,
            translator: rdna::SOURCE_HASH.into(),
            engine: ENGINE.into(),
            source_ns: elapsed.as_nanos() as u64,
            driver: id.driver,
            cache_uuid: id.cache_uuid,
            contract,
            stages: b.stages.iter().map(|s| Stage { kind: s.kind, spirv: s.spirv.to_vec(), name: s.name.clone() }).collect(),
            bindings: b.bindings.to_vec(),
            push_mode: b.push_mode,
            push_constants: b.push_constants.to_vec(),
            topology_class: b.topology_class,
            patches: b.patches,
            depth_clamp: b.depth_clamp,
            viewport_clamp: b.viewport_clamp,
            fill: b.fill,
            colors: b.colors.iter().map(|f| f.as_raw()).collect(),
            blend: b.blend.to_vec(),
            depth: b.depth.as_raw(),
            cache_key: b.cache_key,
            code_fingerprint: b.code_fingerprint,
        }
    }

    fn with_build<T>(&self, f: impl FnOnce(&GfxBuild<'_>) -> T) -> T {
        let stages: Vec<_> = self.stages.iter().map(|s| GfxStage { kind: s.kind, spirv: &s.spirv, name: s.name.clone() }).collect();
        let colors: Vec<_> = self.colors.iter().copied().map(Format::from_raw).collect();
        f(&GfxBuild {
            stages: &stages,
            bindings: &self.bindings,
            push_mode: self.push_mode,
            push_constants: &self.push_constants,
            topology_class: self.topology_class,
            patches: self.patches,
            depth_clamp: self.depth_clamp,
            viewport_clamp: self.viewport_clamp,
            fill: self.fill,
            colors: &colors,
            blend: &self.blend,
            depth: Format::from_raw(self.depth),
            cache_key: self.cache_key,
            code_fingerprint: self.code_fingerprint,
            describe: &|| format!("recorded graphics pipeline g{:016x}", self.cache_key),
        })
    }
}

struct Recorder {
    dir: PathBuf,
    send: mpsc::SyncSender<(PathBuf, Record)>,
    _exclusive: File,
}
static RECORDER: OnceLock<Recorder> = OnceLock::new();
static PENDING: AtomicUsize = AtomicUsize::new(0);
static FULL: AtomicBool = AtomicBool::new(false);
static ELIGIBLE: AtomicU32 = AtomicU32::new(0);
static SAVED: AtomicU32 = AtomicU32::new(0);
static EXISTING: AtomicU32 = AtomicU32::new(0);
static QUEUE_DROPS: AtomicU32 = AtomicU32::new(0);
static REJECTED: AtomicU32 = AtomicU32::new(0);

fn directory(shaders: &Path) -> Result<PathBuf, String> {
    if !super::ready() {
        return Err("graphics replay requires an initialized Vulkan device".into());
    }
    let id = super::identity();
    if id.name.is_empty() {
        return Err("graphics replay requires an initialized Vulkan device".into());
    }
    let uuid: String = id.cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    let name = format!("{SCHEMA}-{ENGINE}-{}-{:016x}-{uuid}", rdna::SOURCE_HASH, id.driver);
    crate::platform::files::output_path(&shaders.join("graphics-replay").join(name), &[]).map_err(|e| e.to_string())
}

fn lock_directory(dir: &Path) -> Result<File, String> {
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .custom_flags(libc::O_NOFOLLOW).open(dir.join("capture.lock")).map_err(|e| e.to_string())?;
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(format!("graphics captures already in use: {}", std::io::Error::last_os_error()));
    }
    Ok(file)
}

pub(crate) fn enable(shaders: &Path) -> Result<(), String> {
    if std::env::var("DS_CAPTURE_GFX_PREBUILD").as_deref() != Ok("1") {
        return Ok(());
    }
    let dir = directory(shaders)?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let exclusive = lock_directory(&dir)?;
    let mut count = 0;
    let mut bytes = 0u64;
    for path in files(&dir)? {
        bytes = bytes.saturating_add(path.metadata().map_or(MAX_DISK, |m| m.len()));
        count += 1;
    }
    FULL.store(count >= MAX_FILES || bytes >= MAX_DISK, Ordering::Relaxed);
    let (send, receive) = mpsc::sync_channel::<(PathBuf, Record)>(MAX_PENDING);
    std::thread::Builder::new().name("gfx-replay-write".into()).spawn(move || {
        while let Ok((path, record)) = receive.recv() {
            let result = (|| -> Result<(), String> {
                if path.exists() {
                    EXISTING.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                if count >= MAX_FILES || bytes >= MAX_DISK {
                    return Err("graphics replay directory budget".into());
                }
                let saved = encode(&record)?;
                let len = saved.len() as u64;
                if len > MAX_RECORD || bytes.saturating_add(len) > MAX_DISK {
                    return Err("graphics replay record exceeds remaining disk budget".into());
                }
                let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
                if let Err(e) = std::fs::write(&tmp, &saved).and_then(|_| std::fs::rename(&tmp, &path)) {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e.to_string());
                }
                bytes += len;
                count += 1;
                SAVED.fetch_add(1, Ordering::Relaxed);
                crate::info!("graphics replay captured g{:016x}/{:016x}: {len} bytes, source {:.2} ms",
                    record.cache_key, record.contract.fingerprint, record.source_ns as f64 / 1e6);
                Ok(())
            })();
            if count >= MAX_FILES || bytes >= MAX_DISK {
                FULL.store(true, Ordering::Relaxed);
            }
            if let Err(e) = result {
                if REJECTED.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("graphics replay capture: {e}");
                }
            }
            PENDING.fetch_sub(1, Ordering::AcqRel);
        }
    }).map_err(|e| e.to_string())?;
    RECORDER.set(Recorder { dir, send, _exclusive: exclusive }).map_err(|_| "graphics replay capture already enabled".into())
}

pub(super) fn enabled() -> bool {
    RECORDER.get().is_some()
}

pub(super) fn qualifies(elapsed: Duration) -> bool {
    elapsed >= MIN_SOURCE
}

pub(super) fn capture(b: &GfxBuild<'_>, contract: Contract, elapsed: Duration) {
    let Some(recorder) = RECORDER.get() else { return };
    ELIGIBLE.fetch_add(1, Ordering::Relaxed);
    let path = recorder.dir.join(format!("g{:016x}.{:016x}.gfr", b.cache_key, contract.fingerprint));
    if path.exists() {
        EXISTING.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if FULL.load(Ordering::Relaxed) || b.stages.iter().map(|s| s.spirv.len()).sum::<usize>() > MAX_WORDS {
        REJECTED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // Reserve before copying SPIR-V so queued and in-flight records share one memory bound.
    if PENDING.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |count| {
        (count < MAX_PENDING).then_some(count + 1)
    }).is_err() {
        QUEUE_DROPS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if recorder.send.try_send((path, Record::new(b, contract, super::identity(), elapsed))).is_err() {
        QUEUE_DROPS.fetch_add(1, Ordering::Relaxed);
        PENDING.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) fn flush() {
    if !enabled() {
        return;
    }
    let began = Instant::now();
    while PENDING.load(Ordering::Acquire) != 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let pending = PENDING.load(Ordering::Acquire);
    crate::info!("graphics replay: {} eligible, {} saved, {} already captured, {} queue drops, {} rejected, {pending} pending, disk cap {}",
        ELIGIBLE.load(Ordering::Relaxed), SAVED.load(Ordering::Relaxed), EXISTING.load(Ordering::Relaxed),
        QUEUE_DROPS.load(Ordering::Relaxed), REJECTED.load(Ordering::Relaxed), FULL.load(Ordering::Relaxed));
}

fn files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let read = match std::fs::read_dir(dir) {
        Ok(read) => read,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(files),
        Err(e) => return Err(e.to_string()),
    };
    for entry in read {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.path().extension().is_some_and(|e| e == "gfr") && entry.file_type().is_ok_and(|t| t.is_file()) {
            files.push(entry.path());
        }
    }
    files.sort_unstable();
    Ok(files)
}

pub(crate) struct ReplaySet {
    pub(crate) records: Vec<PathBuf>,
    _exclusive: Option<File>,
}

impl ReplaySet {
    /// Resume just after the last examined record. The filename remains a
    /// stable position if records are added or removed between passes.
    pub(crate) fn repair_start(&self) -> usize {
        let Some(dir) = self.records.first().and_then(|path| path.parent()) else { return 0 };
        let Ok(file) = OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(dir.join("repair-cursor")) else { return 0 };
        let mut last = Vec::new();
        if file.take(256).read_to_end(&mut last).is_err() || last.len() == 256 {
            return 0;
        }
        use std::os::unix::ffi::OsStrExt;
        self.records.partition_point(|path| path.file_name().unwrap_or_default().as_bytes() <= last.as_slice())
            % self.records.len()
    }

    pub(crate) fn checkpoint_repair(&self, path: &Path) -> Result<(), String> {
        use std::os::unix::ffi::OsStrExt;
        let name = path.file_name().ok_or("graphics record has no filename")?;
        crate::platform::prepare::atomic_write(&path.with_file_name("repair-cursor"), name.as_bytes())
    }
}

pub(crate) fn work(shaders: &Path) -> Result<ReplaySet, String> {
    let dir = directory(shaders)?;
    if !dir.exists() {
        return Ok(ReplaySet { records: Vec::new(), _exclusive: None });
    }
    let exclusive = lock_directory(&dir)?;
    let records = files(&dir)?;
    if records.len() > MAX_FILES {
        return Err("graphics replay directory exceeds its file count limit".into());
    }
    Ok(ReplaySet { records, _exclusive: Some(exclusive) })
}

fn encode(record: &Record) -> Result<Vec<u8>, String> {
    let json = serde_json::to_vec(record).map_err(|e| e.to_string())?;
    if json.len() > MAX_JSON {
        return Err("graphics capture exceeds uncompressed size limit".into());
    }
    Ok(miniz_oxide::deflate::compress_to_vec(&json, 1))
}

fn decode(compressed: &[u8]) -> Result<Record, String> {
    if compressed.len() as u64 > MAX_RECORD {
        return Err("graphics replay file exceeds size limit".into());
    }
    let json = miniz_oxide::inflate::decompress_to_vec_with_limit(compressed, MAX_JSON).map_err(|e| format!("{:?}", e.status))?;
    serde_json::from_slice(&json).map_err(|e| e.to_string())
}

fn read(path: &Path) -> Result<Record, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut compressed = Vec::new();
    file.take(MAX_RECORD + 1).read_to_end(&mut compressed).map_err(|e| e.to_string())?;
    decode(&compressed)
}

#[cfg(test)]
#[test]
fn incremental_cursor_resumes_past_the_last_name_and_wraps() {
    let dir = std::env::temp_dir().join(format!("prism5-gfx-cursor-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let mut captures = ReplaySet {
        records: ["g1.gfr", "g2.gfr", "g3.gfr"].map(|name| dir.join(name)).to_vec(),
        _exclusive: Some(lock_directory(&dir).unwrap()),
    };
    assert_eq!(captures.repair_start(), 0);
    captures.checkpoint_repair(&captures.records[1]).unwrap();
    assert_eq!(captures.repair_start(), 2);
    captures.records.remove(1);
    assert_eq!(captures.repair_start(), 1, "the saved record can disappear between runs");
    captures.checkpoint_repair(&captures.records[1]).unwrap();
    assert_eq!(captures.repair_start(), 0, "the next pass wraps to earlier records");
    drop(captures);
    std::fs::remove_dir_all(dir).unwrap();
}

pub(crate) enum Replay {
    Stored,
    Replayed,
    Quarantined,
}

pub(crate) fn replay(path: &Path, missing_only: bool, before_create: impl FnOnce() -> Result<(), String>) -> Result<Replay, String> {
    use crate::gpu::pcache;
    let record = read(path)?;
    let label = format!("g{:016x}.{:016x}.gfr", record.cache_key, record.contract.fingerprint);
    if path.file_name().and_then(|name| name.to_str()) != Some(label.as_str()) {
        return Err("graphics capture filename disagrees with its recorded pipeline identity".into());
    }
    let id = super::identity();
    if record.schema != SCHEMA || record.translator != rdna::SOURCE_HASH || record.engine != ENGINE
        || record.driver != id.driver || record.cache_uuid != id.cache_uuid
    {
        return Err("graphics replay device or translator profile changed".into());
    }
    if !qualifies(Duration::from_nanos(record.source_ns)) || record.stages.is_empty() || record.stages.len() > 5
        || record.stages.iter().any(|stage| stage.spirv.first() != Some(&0x0723_0203))
        || record.stages.iter().map(|stage| stage.spirv.len()).sum::<usize>() > MAX_WORDS
        || record.colors.len() > 8 || record.colors.len() != record.blend.len()
        || record.bindings.len() > 512 || record.push_constants.len() > 4
    {
        return Err("graphics replay input exceeded limits".into());
    }
    let _lock = pcache::lock_prebuild_key(record.cache_key);
    if pcache::crashed_skip('g', record.cache_key) {
        return Ok(Replay::Quarantined);
    }
    if missing_only && pcache::exact_graphics_prebuild_entry(record.cache_key, record.contract.fingerprint)? {
        return Ok(Replay::Stored);
    }
    before_create()?;
    record.with_build(|b| super::vulkan_gpu::replay_graphics(b, &record.contract))?;
    if missing_only && !pcache::exact_graphics_prebuild_entry(record.cache_key, record.contract.fingerprint)? {
        return Err("graphics pipeline created without a persisted binary".into());
    }
    Ok(Replay::Replayed)
}

#[cfg(test)]
#[test]
fn recorded_build_preserves_the_live_identity_and_bound_state() {
    use super::{BlendFactor, BlendOp};

    let code = [0x0723_0203, 0x0001_0000];
    let stages = [
        GfxStage { kind: StageKind::Vertex, spirv: &code, name: "vertex witness".into() },
        GfxStage { kind: StageKind::Fragment, spirv: &code, name: "fragment witness".into() },
    ];
    let bindings = [BindingDesc {
        binding: 7, kind: super::DescKind::StorageBuffer, count: 3, stages: super::ShaderStages::FRAGMENT,
    }];
    let ranges = [PushRange { stages: super::ShaderStages::FRAGMENT, offset: 4, size: 4 }];
    let blend = [BlendState { enable: true, src_color: BlendFactor::SrcAlpha, dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Add, src_alpha: BlendFactor::One, dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Add, write_mask: 1 }];
    let b = GfxBuild {
        stages: &stages, bindings: &bindings, push_mode: true, push_constants: &ranges,
        topology_class: Topology::TriangleList, patches: false, depth_clamp: true, viewport_clamp: false,
        fill: 1, colors: &[Format::R8_UNORM], blend: &blend, depth: Format::UNDEFINED,
        cache_key: 0x278c_7bf0_cd31_0b10, code_fingerprint: 21, describe: &|| "witness".into(),
    };
    let contract = Contract {
        fingerprint: 0x01cc_21c8_543e_afd1, module_hashes: vec![97, 97], stage_subgroups: vec![0, 32],
        layout_flags: 1, create_flags: 0, color_formats: vec![Format::R8_UNORM.as_raw()],
        depth_stencil_formats: [0, 0], topology: 3, polygon_mode: 1, depth_clamp: true,
        range_clamp: false, sample_count: 1, vertex_input: [0, 0], dynamic_states: vec![0, 1], blend: Vec::new(),
    };
    let recorded = Record::new(&b, contract, super::Identity::default(), MIN_SOURCE);
    let bytes = encode(&recorded).unwrap();
    let mut read = decode(&bytes).unwrap();
    read.with_build(|replay| {
        assert_eq!(replay.cache_key, b.cache_key);
        assert_eq!(replay.code_fingerprint, b.code_fingerprint);
        assert_eq!(replay.colors, b.colors);
        assert_eq!(replay.blend, b.blend);
        assert_eq!(replay.bindings, b.bindings);
        assert_eq!(replay.push_constants, b.push_constants);
        assert_eq!(replay.stages[0].spirv, b.stages[0].spirv);
        assert_eq!(replay.stages[0].kind, b.stages[0].kind);
        assert_eq!(replay.topology_class, b.topology_class);
        assert_eq!((replay.push_mode, replay.fill, replay.depth_clamp), (true, 1, true));
    });
    assert!(!qualifies(MIN_SOURCE - Duration::from_nanos(1)));
    assert!(qualifies(Duration::from_nanos(read.source_ns)));
    assert_eq!(read.contract.fingerprint, 0x01cc_21c8_543e_afd1);
    assert_eq!(read.contract.stage_subgroups, [0, 32]);
    assert!(recorded.contract.require_match(b.cache_key, &read.contract).is_ok());
    read.contract.color_formats[0] = Format::UNDEFINED.as_raw();
    assert!(recorded.contract.require_match(b.cache_key, &read.contract).is_err());
}
