//! The native backend behind `gpu_backend::Backend` (ARCH-SPEC M7; DESIGN.md §5, §6).
//!
//! Work lists from the front end become host PM4 on backend-amd's own queues (`submit::Queues`):
//! compute dispatches with their programs re-encoded and lifted through the ACO bridge, labels,
//! waits, memory writes, barriers and completion items. Guest memory is the GPU's memory: the VM
//! manager maps it at the guest addresses, so a label the GPU writes is in guest memory when its
//! ticket completes and nothing is ever copied back (`make_current`, `host_wrote` do nothing).
//!
//! Until M7a there is one backend per process (ARCH-SPEC §13). Work the native path cannot run (a
//! draw, an indirect dispatch, a program the re-encoder or the bridge refuses) is not run another
//! way: the backend refuses, once, through `NativeHost::refuse`, which stops the run with the
//! reason. The program store keeps the refused program's reason (quarantine), so the runtime can
//! choose Vulkan at the next start.
use crate::device::{Device, GfxLevel};
use crate::pm4::{Cmp, Dispatch};
use crate::program::{aco, store};
use crate::queue::{Engine, GpuBuf, QueueError};
use crate::submit::{self, Entry, Item, Queues, When};
use crate::sync::{self, MAX_QUEUES};
use crate::vm::kernel::SectionFiles;
use crate::vm::table::Section;
use crate::vm::VmManager;
use gpu_backend::*;
use guest_gpu::ir::{Dispatch as GuestDispatch, Frame, Memory, Op, Release, Sync as GuestSync};
use guest_gpu::pm4::DispatchIndirectAddress;
use guest_gpu::registers::Bank;
use rdna::analysis::{Prov, Ptr, ResKind, ScalarLoad};
use rdna::reenc::{self, ComputeLaunch, ComputePlan, DescriptorSnapshots, Descriptors, NativeGfx};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

mod host_images;
mod image_sources;
pub use image_sources::{ComputeImageSources, ComputeImageUse};
pub use host_images::{HostComputeCompletion, HostComputeImage, HostComputeProgram,
    PreparedHostComputeDispatch, QueuedHostComputeError, SubmittedHostCompute};

/// Classify a guest code or descriptor source as CPU-current, with no pending
/// GPU writer or unsynchronized GPU write. Refuse on doubt; this callback must
/// not wait or make_current. Code uses the entire discovered program extent,
/// descriptor sources use individual dwords.
pub type DescriptorRead<'a> = dyn FnMut(u64, u64) -> Result<(), String> + 'a;

/// What the backend needs from the process it runs in.
pub trait NativeHost: Send + Sync {
    /// A guest dword (None: not mapped readable).
    fn read_u32(&self, va: u64) -> Option<u32>;
    /// Runs `f` with a dword reader over guest memory that stays valid for the whole call (one
    /// lock for many reads). The reader returns None for what is not mapped readable.
    fn read_with(&self, f: &mut dyn FnMut(&dyn Fn(u64) -> Option<u32>)) {
        f(&|va| self.read_u32(va))
    }
    /// The guest program at `code_base`, to its end.
    fn program(&self, code_base: u64) -> Option<Arc<[u32]>>;
    /// Exact current code identity; hosts may avoid an allocation on a match.
    fn program_matches(&self, code_base: u64, expected: &[u32]) -> bool {
        self.program(code_base).is_some_and(|words| words.as_ref() == expected)
    }
    /// Shows a display buffer the GPU has finished writing (Vulkan's present).
    fn present(&self, flip: &FlipItem) -> PresentResult;
    fn budget(&self) -> MemBudget;
    /// Stops the run: the title needs something the native backend does not do.
    fn refuse(&self, reason: &str) -> !;
}

/// Shader-bank indices (register address - 0xB000) / 4 of the compute registers.
pub mod sh {
    const fn at(addr: u32) -> usize {
        ((addr - 0xB000) / 4) as usize
    }
    pub const NUM_THREAD_X: usize = at(0xB81C);
    pub const PGM_LO: usize = at(0xB830);
    pub const PGM_RSRC1: usize = at(0xB848);
    pub const PGM_RSRC2: usize = at(0xB84C);
    pub const USER_DATA_0: usize = at(0xB900);
}

const REENC_VERSION: u32 = 1;
/// Compute lanes besides the graphics one.
const COMPUTE_LANES: usize = 8;
/// The borrowed graphics diagnostic has a ticket namespace outside backend lanes.
pub const GRAPHICS_DIAGNOSTIC_QUEUE: sync::QueueId = sync::QueueId((MAX_QUEUES - 1) as u8);
const _: () = assert!(COMPUTE_LANES < GRAPHICS_DIAGNOSTIC_QUEUE.0 as usize);
const CODE_BLOCK: u64 = 4 << 20;
/// Tail padding after a placed program (instruction prefetch past the end).
const CODE_PAD: u64 = 8 << 10;

/// The guest ranges a dispatch reads and writes (ARCH-SPEC §15 (2)), from its buffers'
/// descriptors and its global bases' constant extents; a set is None when the program reaches
/// memory through something whose extent is not declared (an image, a raw pointer, a V# only
/// known in part). The program's descriptors are part of its id, so they are its dispatch's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Access {
    pub reads: Option<Vec<(u64, u64)>>,
    pub writes: Option<Vec<(u64, u64)>>,
}

impl Access {
    /// Adds `other`'s ranges (an unknown set stays unknown).
    pub fn add(&mut self, other: &Access) {
        for (mine, theirs) in [(&mut self.reads, &other.reads), (&mut self.writes, &other.writes)] {
            match (mine.as_mut(), theirs) {
                (Some(m), Some(t)) => m.extend_from_slice(t),
                _ => *mine = None,
            }
        }
    }
}

struct PlanInfo {
    id: u64,
    words: Arc<[u32]>,
    plan: Result<ComputePlan<'static>, String>,
    bounded_buffers: Vec<BufferProof>,
    scalar_loads: Option<Vec<ScalarLoad>>,
}

struct Placed {
    va: u64,
    vgprs: u32,
    /// What the dispatch reads and writes of guest memory.
    access: Access,
}

/// Lifted programs in executable memory, by exact guest code/launch and descriptor rewrite class.
#[derive(Default)]
struct Code {
    blocks: Vec<GpuBuf>,
    used: u64,
    // Exact class vectors, keyed by the analysis's unique code/launch identity.
    // Only the executable placement is cached; Access belongs to each dispatch.
    programs: HashMap<(u64, Vec<u32>), Result<(u64, u32), String>>,
    /// The latest analysis at each guest launch, reused only after exact code comparison.
    plans: HashMap<(u64, u32, u32, u8), Arc<PlanInfo>>,
    next_plan: u64,
    class_hits: u64,
    class_us: u64,
    unknown_access_causes: HashSet<(u64, &'static str, &'static str)>,
    /// Placed host code by its bytes' hash: programs that differ only in what their descriptors
    /// say (not in their code) share one copy.
    placed: HashMap<u64, Vec<(Arc<[u32]>, u64)>>,
    /// [new program ids, lifted (store misses), store hits, placements shared, us preparing
    /// new program ids, us of it in reenc::prepare, already placed by store key]
    stats: [u64; 7],
    /// Placed code by store key id (the host program a key lifts to), so a new program id
    /// whose key is known needs no store read: (va, VGPRs).
    by_key: HashMap<String, (u64, u32)>,
}

/// Hardware qualifications for Access bounds. The gfx1201 probe establishes
/// scalar and untyped bounds. Typed Access retains its existing gfx11.5 gate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferBounds {
    Unqualified,
    Gfx11_5,
    Gfx1201,
}

impl BufferBounds {
    fn for_device(gfx: GfxLevel, device_id: u32) -> Self {
        match (gfx, device_id) {
            (GfxLevel::Gfx11_5, _) => Self::Gfx11_5,
            (GfxLevel::Gfx12, 0x7550) => Self::Gfx1201,
            _ => Self::Unqualified,
        }
    }
}

fn plan_for(cache: &Mutex<Code>, host: &dyn NativeHost, launch: ComputeLaunch, bounds: BufferBounds) -> Result<Arc<PlanInfo>, String> {
    let key = (launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave);
    let cached = cache.lock().unwrap().plans.get(&key).cloned();
    if let Some(info) = cached {
        if host.program_matches(launch.code_base, &info.words) {
            return Ok(info);
        }
    }
    let words = host.program(launch.code_base)
        .ok_or_else(|| format!("compute program at {:#x} is not readable", launch.code_base))?;
    let plan = ComputePlan::from_owned(words.to_vec(), launch).map_err(|e| e.0);
    let (bounded_buffers, scalar_loads) = plan.as_ref().ok().and_then(|plan| {
        rdna::decode_words(&words).ok().map(|code| {
            let analysis = plan.resources();
            (bounded_buffer_uses(analysis, &code, bounds), scalar_read_uses(analysis, &code))
        })
    }).unwrap_or_default();
    let mut code = cache.lock().unwrap();
    // Another queue may have analyzed this exact launch while we read it.
    if let Some(info) = code.plans.get(&key).filter(|info| info.words == words) {
        return Ok(info.clone());
    }
    let id = code.next_plan;
    code.next_plan = id.checked_add(1).expect("native plan id exhausted");
    let info = Arc::new(PlanInfo { id, words, plan, bounded_buffers, scalar_loads });
    code.plans.insert(key, info.clone());
    drop(code);
    // Diagnostic join from a Composite admission's process-local plan id to
    // the guest code identity across runs. Never use the hash for admission.
    if audit_programs() {
        let mut hash = Fnv::new();
        hash.add(&info.words);
        eprintln!("native plan audit: id {} hash {:016x} words {} base {:#x} rsrc1 {:#x} rsrc2 {:#x} wave {}",
            info.id, hash.0, info.words.len(), launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave);
        // DS_NATIVE_AUDIT_DIR: each new plan's code words, little-endian, as
        // <dir>/<base>-<hash>.guest.bin (a refused program's words for offline analysis).
        if let Some(dir) = std::env::var_os("DS_NATIVE_AUDIT_DIR") {
            let path = std::path::Path::new(&dir).join(format!("{:x}-{:016x}.guest.bin", launch.code_base, hash.0));
            let bytes: Vec<u8> = info.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, bytes)) {
                eprintln!("native plan audit: id {} not written to {}: {e}", info.id, path.display());
            }
        }
    }
    Ok(info)
}


fn audit_programs() -> bool {
    static AUDIT: OnceLock<bool> = OnceLock::new();
    *AUDIT.get_or_init(|| std::env::var("DS_NATIVE_AUDIT_PROGRAMS").as_deref() == Ok("1"))
}

fn audit_unknown_access(code: &mut Code, id: u64, resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>], bounded_buffers: &[BufferProof], scalar_unknown: bool) {
    if scalar_unknown {
        let cause = "scalar load address or width is unproved";
        if code.unknown_access_causes.insert((id, "read", cause)) {
            eprintln!("native unknown read audit: id {id} cause {cause}");
        }
    }
    for (index, r) in resources.iter().enumerate() {
        if r.kind == ResKind::Sampler { continue; }
        let d = descriptors.get(index).and_then(|d| d.as_deref());
        if let Err(cause) = resource_extent(r, d, buffer_proof(bounded_buffers, index)) {
            for (direction, access) in [("read", r.read || r.kind != ResKind::Buffer), ("write", r.written)] {
                if access && code.unknown_access_causes.insert((id, direction, cause)) {
                    eprintln!("native unknown {direction} audit: id {id} cause {cause}");
                }
            }
        }
    }
}


pub struct NativeBackend {
    caps: Caps,
    dev: Arc<Device>,
    gfx: GfxLevel,
    bridge: &'static aco::Bridge,
    store: store::Store,
    queues: Queues,
    /// Other APIs' timelines imported for GPU-side waits.
    imported: Mutex<Vec<crate::queue::ImportedSyncobj>>,
    host: Arc<dyn NativeHost>,
    /// Guest queue -> lane, in order of first use (lane 0 is graphics).
    lanes: Mutex<Vec<QueueId>>,
    sink: Arc<SinkAdapter>,
    code: Mutex<Code>,
    /// Diagnostic: prepare every snapshot to isolate descriptor-class placement reuse.
    bypass_descriptor_class: bool,
    refused: OnceLock<String>,
    /// What happened to the work in flight at the refusal.
    drained: OnceLock<String>,
    lists: AtomicU64,
    dispatches: AtomicU64,
}

/// Lane numbers back to guest queues for the front end's sink.
struct SinkAdapter {
    lanes: RwLock<Vec<QueueId>>,
    sink: RwLock<Option<Arc<dyn CompletionSink>>>,
}

impl submit::CompletionSink for SinkAdapter {
    fn reached(&self, q: sync::QueueId, item_seq: u64) {
        let queue = self.lanes.read().unwrap().get(q.0 as usize).copied();
        if let (Some(queue), Some(sink)) = (queue, self.sink.read().unwrap().clone()) {
            sink.reached(queue, item_seq);
        }
    }
}

/// Section numbers as the VM manager knows them.
pub fn section(b: Backing) -> Section {
    Section(match b {
        Backing::Direct => 0,
        Backing::Anonymous => 1,
    })
}

impl NativeBackend {
    /// Opens the native backend on the AMD device RADV holds (`render_minor`), with guest memory
    /// `guest` (start, end). Fails with the reason when this host cannot run it: not an admitted
    /// gfx level, no ACO bridge, the bridge's self-test, the VM reservation.
    pub fn open(render_minor: i64, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>) -> Result<NativeBackend, String> {
        let dev = Arc::new(Device::open(render_minor)?);
        let gfx = dev.info.gfx.filter(|g| g.admitted()).ok_or_else(|| format!("host gfx level {:?} is not admitted", dev.info.gfx))?;
        if !matches!(gfx, GfxLevel::Gfx11 | GfxLevel::Gfx11_5 | GfxLevel::Gfx12) {
            return Err(format!("native programs need gfx11 or gfx12, the host is {gfx:?}"));
        }
        let bridge = aco::bridge().map_err(|e| format!("ACO bridge: {e}"))?;
        bridge.self_test(gfx).map_err(|e| format!("ACO bridge self-test: {e}"))?;
        let vm = Arc::new(VmManager::new(dev.clone(), files, guest)?);
        let rings = dev.info.compute_rings.max(1);
        let mut engines = vec![Engine::Gfx];
        engines.extend((0..COMPUTE_LANES as u32).map(|i| Engine::Compute { ring: i % rings }));
        let queues = Queues::new(&dev, vm, &engines)?;
        let sink = Arc::new(SinkAdapter { lanes: RwLock::new(vec![QueueId(0)]), sink: RwLock::new(None) });
        queues.set_sink(sink.clone());
        let reader = host.clone();
        queues.set_guest_reader(Arc::new(move |va| reader.read_u32(va)));
        let caps = Caps {
            backend: BackendKind::Native,
            device: format!("{:?} (device {:#06x})", gfx, dev.info.device_id),
            gfx_level: Some(aco::gfx_number(gfx)),
            profile: "amd".into(),
            available: true,
            work_lists: true,
        };
        Ok(NativeBackend {
            caps,
            dev,
            gfx,
            bridge,
            store: store::Store::open(store::Store::default_dir()),
            queues,
            imported: Mutex::new(Vec::new()),
            host,
            lanes: Mutex::new(vec![QueueId(0)]),
            sink,
            code: Mutex::new(Code::default()),
            bypass_descriptor_class: std::env::var("DS_NATIVE_BYPASS_DESCRIPTOR_CLASS").as_deref() == Ok("1"),
            refused: OnceLock::new(),
            drained: OnceLock::new(),
            lists: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
        })
    }

    /// The lane of a guest queue: graphics is lane 0, each compute queue gets the next lane.
    fn lane(&self, q: QueueId) -> sync::QueueId {
        let mut lanes = self.lanes.lock().unwrap();
        if let Some(i) = lanes.iter().position(|&l| l == q) {
            return sync::QueueId(i as u8);
        }
        if lanes.len() > COMPUTE_LANES || lanes.len() >= MAX_QUEUES {
            drop(lanes);
            self.refuse(&format!("more than {COMPUTE_LANES} guest compute queues"));
        }
        lanes.push(q);
        *self.sink.lanes.write().unwrap() = lanes.clone();
        sync::QueueId(lanes.len() as u8 - 1)
    }

    fn known_lane(&self, q: QueueId) -> Option<sync::QueueId> {
        self.lanes.lock().unwrap().iter().position(|&l| l == q).map(|i| sync::QueueId(i as u8))
    }

    /// The first refusal stops the run; a queue refusing meanwhile waits for that.
    fn refuse(&self, reason: &str) -> ! {
        if self.refused.set(reason.to_owned()).is_err() {
            loop {
                std::thread::park();
            }
        }
        // Work already submitted finishes first (or is reported stuck): nothing is left running
        // on the GPU over guest memory the exit tears down.
        let t0 = Instant::now();
        let submitted = self.queues.submitted();
        for i in 0..self.lanes.lock().unwrap().len() {
            let lane = sync::QueueId(i as u8);
            let seq = submitted.seq(lane);
            if seq > 0 {
                let left = Duration::from_secs(2).saturating_sub(t0.elapsed());
                let _ = self.queues.wait(sync::Ticket { queue: lane, seq }, left);
            }
        }
        let completed = self.queues.completed();
        let stuck: Vec<String> = (0..MAX_QUEUES as u8)
            .map(sync::QueueId)
            .filter(|&l| submitted.seq(l) > completed.seq(l).max(self.queues.point(l)))
            .map(|l| format!("lane {} ({} of {})", l.0, self.queues.point(l), submitted.seq(l)))
            .collect();
        let _ = self.drained.set(if stuck.is_empty() {
            format!("all submitted work completed ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3)
        } else {
            format!("work still running after 2 s on {}", stuck.join(", "))
        });
        self.host.refuse(reason)
    }

    /// A mapping made before the backend existed (the runtime's snapshot at selection).
    pub fn map_existing(&self, start: u64, size: u64, backing: Backing, offset: u64) {
        self.queues.vm().mapped(start, size, Some((section(backing), offset)), || sync::TicketSet::EMPTY);
    }

    /// The diagnostic graphics queue uses the same mappings as native compute.
    pub fn graphics_diagnostic_vm(&self) -> (Arc<Device>, Arc<VmManager>) {
        (self.dev.clone(), self.queues.vm().clone())
    }

    fn submitted(&self) -> sync::TicketSet {
        self.queues.submitted()
    }

    /// The host program for the dispatch, placed in executable memory.
    fn program(&self, code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8, user: &[u32], before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<(Arc<Placed>, u64), String> {
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
        let info = plan_for(&self.code, self.host.as_ref(), launch, BufferBounds::for_device(self.gfx, self.dev.info.device_id))?;
        // A code snapshot also comes from guest memory. The host discovers the
        // extent while reading it; verify that complete extent before using the
        // analysis or placement. The caller excludes writer/mapping changes
        // over both the discovery read and this current-only classification.
        if let Some(classify) = before_read.as_mut() {
            let size = (info.words.len() as u64).checked_mul(4).ok_or("guest code extent overflows")?;
            if size == 0 || code_base.checked_add(size).is_none() {
                return Err("invalid guest code source extent".into());
            }
            classify(code_base, size).map_err(|reason| format!("guest code source {code_base:#x}+{size:#x}: {reason}"))?;
        }
        let plan = info.plan.as_ref().map_err(Clone::clone)?;
        let resources = &plan.resources().resources;
        // Read the current descriptors even when code and rewrite class match.
        let (descriptors, source_reads, scalar_reads, _) = descriptor_snapshot(self.host.as_ref(), resources, info.scalar_loads.as_deref(), user, code_base, before_read)?;
        let mut access = access(resources, &descriptors, &info.bounded_buffers);
        let scalar_unknown = scalar_reads.is_none();
        if let Some(scalar) = scalar_reads {
            if let Some(reads) = &mut access.reads {
                reads.extend(source_reads);
                reads.extend(scalar);
            }
        } else {
            access.reads = None;
        }
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        for (i, (r, d)) in resources.iter().zip(&descriptors).enumerate() {
            let Some(d) = d else { continue };
            match r.kind {
                ResKind::Buffer => buffers[i] = d.as_slice().try_into().ok(),
                ResKind::Sampler => samplers[i] = d.as_slice().try_into().ok(),
                ResKind::Image => images[i] = d.as_slice().try_into().ok(),
                _ => {}
            }
        }
        let snapshot = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        let t_class = Instant::now();
        let class = reenc::descriptor_class(plan, &snapshot).map_err(|e| e.0);
        let elapsed = t_class.elapsed().as_micros() as u64;
        let key = (info.id, class?);
        {
            let mut code = self.code.lock().unwrap();
            code.class_us += elapsed;
            if !self.bypass_descriptor_class && let Some(placed) = code.programs.get(&key).cloned() {
                code.class_hits += 1;
                let (va, vgprs) = placed?;
                if (access.reads.is_none() || access.writes.is_none()) && audit_programs() {
                    audit_unknown_access(&mut code, info.id, resources, &descriptors, &info.bounded_buffers, scalar_unknown);
                }
                return Ok((Arc::new(Placed { va, vgprs, access }), info.id));
            }
        }
        let t_new = Instant::now();
        let t_prep = Instant::now();
        let prepared = reenc::prepare(plan, Descriptors::Guest(snapshot)).map_err(|e| e.0);
        self.code.lock().unwrap().stats[5] += t_prep.elapsed().as_micros() as u64;
        let placed = prepared.and_then(|prepared| {
            self.place_compute_program(plan.words(), launch, prepared, Access::default())
                .map(|p| (p.va, p.vgprs))
        });
        let mut code = self.code.lock().unwrap();
        code.stats[4] += t_new.elapsed().as_micros() as u64;
        code.programs.insert(key, placed.clone());
        if placed.is_ok() && (access.reads.is_none() || access.writes.is_none()) && audit_programs() {
            audit_unknown_access(&mut code, info.id, resources, &descriptors, &info.bounded_buffers, scalar_unknown);
        }
        drop(code);
        let (va, vgprs) = placed?;
        Ok((Arc::new(Placed { va, vgprs, access }), info.id))
    }

    fn place(&self, lifted: &aco::Lifted, access: Access) -> Result<Placed, String> {
        let bytes: Vec<u8> = lifted.code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let need = (bytes.len() as u64 + CODE_PAD).next_multiple_of(256);
        if need > CODE_BLOCK {
            return Err(format!("program of {} bytes is larger than a code block", bytes.len()));
        }
        let mut h = Fnv::new();
        h.add(&lifted.code);
        let hash = h.0;
        let mut code = self.code.lock().unwrap();
        if let Some(&(_, va)) = code.placed.get(&hash).and_then(|v| v.iter().find(|(c, _)| **c == *lifted.code)) {
            code.stats[3] += 1;
            return Ok(Placed { va, vgprs: lifted.vgprs.max(1), access });
        }
        if code.blocks.is_empty() || code.used + need > CODE_BLOCK {
            code.blocks.push(GpuBuf::shader_data(&self.dev, CODE_BLOCK, true)?);
            code.used = 0;
        }
        let at = code.used;
        code.used += need;
        let block = code.blocks.last().unwrap();
        block.write(at, &bytes);
        let va = block.va + at;
        code.placed.entry(hash).or_default().push((lifted.code.as_slice().into(), va));
        Ok(Placed { va, vgprs: lifted.vgprs.max(1), access })
    }

    /// The list's work as backend-amd items, or why the native path cannot run it.
    fn translate(&self, lane: sync::QueueId, list: &WorkList, access: &mut Access, before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<Vec<Entry>, String> {
        let items: HashMap<u32, u64> = list.items().iter().copied().collect();
        let mut out = Vec::with_capacity(list.work().len());
        let mut ordering_writes = Vec::new();
        for (index, work) in list.work().iter().enumerate() {
            let item = items.get(&(index as u32)).copied();
            let at = work.node.source.address;
            let entry = |item: Item| Entry { item_seq: 0, item };
            match work.node.op {
                Op::State(_) | Op::Marker(_) | Op::Nop | Op::Sync(GuestSync::PfpSyncMe) => {}
                Op::Frame(Frame::WaitSafe { .. } | Frame::Workload) => {}
                Op::Control(guest_gpu::ir::Control::Rewind { .. }) => {}
                Op::Frame(Frame::Flip { .. }) => {
                    if let Some(seq) = item {
                        out.push(Entry { item_seq: seq, item: Item::Notify });
                    }
                }
                Op::Sync(GuestSync::Event { counters: None, .. } | GuestSync::Acquire { .. }) => out.push(entry(Item::Barrier)),
                Op::Release(r) => {
                    self.release(&mut out, r, item, at)?;
                    if before_read.is_some() && r.data_kind() != 0 {
                        ordering_writes.push((r.address, if r.data_kind() == 1 { 4 } else { 8 }));
                    }
                }
                Op::Wait(w) => {
                    // A memory wait in a list was found satisfied before the list was sealed
                    // (`walk`): on the GPU it passes at once; it stays as the ordering point.
                    if !w.at.compares_memory() {
                        return Err(format!("{at:#x}: register wait"));
                    }
                    let (reference, mask) = narrow(w.at.wide, w.test.reference, w.test.mask).ok_or_else(|| format!("{at:#x}: 64-bit wait beyond the low dword"))?;
                    let cmp = cmp(w.test.function).ok_or_else(|| format!("{at:#x}: wait function {}", w.test.function))?;
                    let high = w.at.wide && w.test.mask & 0xffff_ffff == 0;
                    let addr = w.at.address + if high { 4 } else { 0 };
                    out.push(entry(Item::LabelWait { va: addr, reference, mask, cmp, writer: Some(sync::Ticket { queue: lane, seq: 0 }) }));
                }
                Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, address, .. }) => {
                    let body = list.body(work);
                    if before_read.is_some() {
                        ordering_writes.push((address, 4 * body.len() as u64));
                    }
                    out.push(entry(Item::WriteData { va: address, data: body.to_vec() }));
                }
                Op::Memory(Memory::Dma(dma)) if lane == sync::QueueId(0) && before_read.is_some() => {
                    let dma = CpDma::from_guest(dma).ok_or_else(|| format!("{at:#x}: unsupported CP DMA"))?;
                    let (dst, bytes) = dma.write_range();
                    access.add(&Access {
                        reads: Some(dma.read_range().into_iter().collect()),
                        writes: Some(vec![(dst, bytes)]),
                    });
                    out.push(entry(Item::Barrier));
                    out.push(entry(dma.item()));
                }
                Op::Dispatch(d @ (GuestDispatch::Direct { .. } | GuestDispatch::Indirect { .. })) => {
                    let r = |i: usize| list.register(work.state, Bank::Shader, i);
                    let mut sources = Vec::new();
                    let (p, rsrc1, rsrc2, wave, user, _) = if let Some(classify) = before_read.as_mut() {
                        let mut check = |va, size| {
                            descriptor_source_disjoint(va, size, access.writes.as_deref(), &ordering_writes)?;
                            classify(va, size)?;
                            sources.push((va, size));
                            Ok(())
                        };
                        self.dispatch_program(list, index, &mut Some(&mut check))?
                    } else {
                        self.dispatch_program(list, index, &mut None)?
                    };
                    for (va, size) in sources {
                        descriptor_source_disjoint(va, size, p.access.writes.as_deref(), &[])?;
                    }
                    access.add(&p.access);
                    let granule = if wave == 32 { 8 } else { 4 };
                    let (groups, initiator, args) = match d {
                        GuestDispatch::Direct { groups, initiator } => (groups, initiator, None),
                        GuestDispatch::Indirect { arguments, initiator } => {
                            let args = indirect_args(list, work.state, arguments);
                            access.add(&Access { reads: Some(vec![(args, 12)]), writes: Some(Vec::new()) });
                            ([0; 3], initiator, Some(args))
                        }
                    };
                    let d = Dispatch {
                        code_va: p.va,
                        rsrc1: (rsrc1 & !0x3f) | ((rsrc1 & 0x3f).max((p.vgprs - 1) / granule)),
                        rsrc2,
                        rsrc3: 0,
                        threads: [r(sh::NUM_THREAD_X), r(sh::NUM_THREAD_X + 1), r(sh::NUM_THREAD_X + 2)],
                        groups,
                        tmpring: 0,
                        user,
                        initiator,
                    };
                    out.push(entry(match args {
                        None => Item::Dispatch(d),
                        Some(args) => Item::DispatchIndirect { d, args },
                    }));
                    self.dispatches.fetch_add(1, Ordering::Relaxed);
                }
                op => return Err(format!("{at:#x}: {}", unsupported(&op))),
            }
        }
        Ok(out)
    }

    /// The placed program of dispatch `index` of `list` and its launch registers.
    fn dispatch_program(&self, list: &WorkList, index: usize, before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<(Arc<Placed>, u32, u32, u8, Vec<u32>, u64), String> {
        let work = &list.work()[index];
        let at = work.node.source.address;
        let (Op::Dispatch(GuestDispatch::Direct { initiator, .. }) | Op::Dispatch(GuestDispatch::Indirect { initiator, .. })) = work.node.op else { return Err(format!("{at:#x}: not a dispatch")) };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
        if rsrc2 & 1 != 0 {
            return Err(format!("{at:#x}: compute program {code_base:#x} uses scratch"));
        }
        let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
        let n_user = ((rsrc2 >> 1) & 31) as usize;
        let user: Vec<u32> = (0..n_user).map(|i| r(sh::USER_DATA_0 + i)).collect();
        let (p, id) = self.program(code_base, rsrc1, rsrc2, wave, &user, before_read).map_err(|e| format!("{at:#x}: compute program {code_base:#x}: {e}"))?;
        Ok((p, rsrc1, rsrc2, wave, user, id))
    }

    /// The guest launch registers of dispatch `index`, for diagnostics. The
    /// exact current code identity is returned by `admit_dispatch_identity`.
    pub fn dispatch_key(list: &WorkList, index: usize) -> Option<(u64, u32, u32, u8)> {
        let work = &list.work()[index];
        let (Op::Dispatch(GuestDispatch::Direct { initiator, .. }) | Op::Dispatch(GuestDispatch::Indirect { initiator, .. })) = work.node.op else { return None };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        Some((code_base, r(sh::PGM_RSRC1), r(sh::PGM_RSRC2), if initiator & 0x8000 != 0 { 32 } else { 64 }))
    }

    /// Whether dispatch `index` of `list` can run natively (Err with the reason when not), and
    /// what it reads and writes.
    pub fn admit_dispatch(&self, list: &WorkList, index: usize) -> Result<Access, String> {
        self.admit_dispatch_identity(list, index).map(|(_, access)| access)
    }

    /// Fresh code identity, descriptor admission and access for this dispatch.
    /// The id is unique to the exact code bytes and launch in this backend.
    pub fn admit_dispatch_identity(&self, list: &WorkList, index: usize) -> Result<(u64, Access), String> {
        let (p, _, _, _, _, id) = self.dispatch_program(list, index, &mut None)?;
        Ok((id, p.access.clone()))
    }

    /// Composite admission with a callback that verifies each descriptor source
    /// before reading it and the discovered code source before using it. A
    /// rejected source refuses native dispatch. The caller excludes mapping and
    /// writer changes throughout the snapshot, including code discovery.
    pub fn admit_dispatch_identity_with_descriptor_reads(&self, list: &WorkList, index: usize, before_read: &mut DescriptorRead<'_>) -> Result<(u64, Access), String> {
        let (p, _, _, _, _, id) = self.dispatch_program(list, index, &mut Some(before_read))?;
        Ok((id, p.access.clone()))
    }

    /// Imports another API's timeline (a Vulkan timeline semaphore exported as an opaque fd; the
    /// caller keeps and closes `fd`) for `try_submit_after`; kept for the process.
    pub fn import_timeline(&self, fd: std::os::fd::RawFd) -> Result<u32, String> {
        let s = crate::queue::ImportedSyncobj::import(&self.dev, fd)?;
        let h = s.handle;
        self.imported.lock().unwrap().push(s);
        Ok(h)
    }

    /// Guest queue `q`'s timeline as an fd (its tickets' seqs are its points; the caller owns
    /// and closes the fd): what another API imports to wait on native work GPU-side.
    pub fn timeline_fd(&self, q: QueueId) -> Result<std::os::fd::RawFd, String> {
        self.queues.export_fd(self.lane(q))
    }

    /// Runs `list` on queue `q`, or says why the native path cannot (nothing submitted then).
    pub fn try_submit(&self, q: QueueId, list: &WorkList) -> Result<Ticket, String> {
        self.try_submit_with(q, list, &mut |_| Ok(()))
    }

    /// `try_submit`, calling `before` with what the list's dispatches read and write once it is
    /// translated and before it is submitted: an Err from it refuses the list (nothing submitted).
    pub fn try_submit_with(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>) -> Result<Ticket, String> {
        self.try_submit_after(q, list, before, &[])
    }

    /// `try_submit_with`, the list waiting GPU-side for `after`: (handle from
    /// [`Self::import_timeline`], timeline point).
    pub fn try_submit_after(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)]) -> Result<Ticket, String> {
        let result = self.try_submit_after_inner(q, list, before, after, &mut None)?;
        Ok(result.unwrap_or_else(|error| self.refuse(&format!("native submit failed: {error:?}"))))
    }

    /// Composite submission: classify the descriptor sources again before the final snapshot.
    /// The caller excludes mapping/writer changes during the reads and through the submission.
    /// The outer error precedes publication; the inner error requires terminal handling.
    pub fn try_submit_after_with_descriptor_reads(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], before_read: &mut DescriptorRead<'_>) -> Result<Result<Ticket, QueueError>, String> {
        self.try_submit_after_inner(q, list, before, after, &mut Some(before_read))
    }

    fn try_submit_after_inner(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<Result<Ticket, QueueError>, String> {
        let lane = self.lane(q);
        let mut access = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        let entries = self.translate(lane, list, &mut access, before_read)?;
        if before_read.is_some() {
            // A memory-backed PM4 wait reads the same guest VM as the shader.
            // Include it in the caller's currentness and mapping receipt.
            if let Some(reads) = &mut access.reads {
                reads.extend(entries.iter().filter_map(|entry| match &entry.item {
                    Item::LabelWait { va, .. } => Some((*va, 4)),
                    _ => None,
                }));
            }
        }
        before(&access)?;
        let cache = crate::pm4::CacheInvalidate::CONSERVATIVE;
        let result = if before_read.is_some() {
            let (Some(mut spans), Some(writes)) = (access.reads, access.writes) else {
                return Err("native BO list requires complete access".into());
            };
            spans.extend(writes);
            // The Composite caller includes ordering writes in its mapping receipt.
            // The real encoded width is also needed in the selected BO list.
            spans.extend(entries.iter().filter_map(|entry| match &entry.item {
                Item::WriteData { va, data } => Some((*va, data.len() as u64 * 4)),
                Item::LabelWrite { va, wide, .. } => Some((*va, if *wide { 8 } else { 4 })),
                Item::Timestamp { va } => Some((*va, 8)),
                _ => None,
            }));
            self.queues.submit_after_access(lane, &entries, cache, after, &spans)?
        } else {
            self.queues.submit_after(lane, &entries, cache, after)
        };
        self.lists.fetch_add(1, Ordering::Relaxed);
        Ok(result.map(|ticket| Ticket { queue: q, seq: ticket.seq }))
    }

    fn release(&self, out: &mut Vec<Entry>, r: Release, item: Option<u64>, at: u64) -> Result<(), String> {
        let value = match r.data_kind() {
            0 => None,
            1 => Some((r.data & 0xffff_ffff, false)),
            2 => Some((r.data, true)),
            3 => {
                out.push(Entry { item_seq: 0, item: Item::Timestamp { va: r.address } });
                if let Some(seq) = item {
                    out.push(Entry { item_seq: seq, item: Item::Notify });
                }
                return Ok(());
            }
            k => return Err(format!("{at:#x}: RELEASE_MEM data kind {k}")),
        };
        match (value, item) {
            (Some((value, wide)), item) => out.push(Entry {
                item_seq: item.unwrap_or(0),
                item: Item::LabelWrite { va: r.address, value, wide, when: When::EndOfPipe, cpu_visible: item.is_some() },
            }),
            (None, Some(seq)) => {
                out.push(Entry { item_seq: 0, item: Item::Barrier });
                out.push(Entry { item_seq: seq, item: Item::Notify });
            }
            (None, None) => out.push(Entry { item_seq: 0, item: Item::Barrier }),
        }
        Ok(())
    }

    fn ticket(&self, t: Ticket) -> Option<sync::Ticket> {
        Some(sync::Ticket { queue: self.known_lane(t.queue)?, seq: t.seq })
    }
}

/// Contiguous, dword-aligned CP DMA supported by the graphics ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpDma {
    dst: u64,
    bytes: u64,
    source: DmaSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DmaSource {
    Memory(u64),
    Immediate(u32),
}

#[test]
fn cp_dma_distinguishes_exact_reads_from_fill_data() {
    let copy = guest_gpu::ir::Dma { control: (3 << 29) | (3 << 20), command: 0x80, from: 0x1000, to: 0x2000 };
    let cp = CpDma::from_guest(copy).unwrap();
    assert_eq!(cp.read_range(), Some((0x1000, 0x80)));
    assert_eq!(cp.write_range(), (0x2000, 0x80));
    assert!(matches!(cp.item(), Item::DmaCopy { src: 0x1000, dst: 0x2000, bytes: 0x80 }));
    let fill = guest_gpu::ir::Dma { control: 2 << 29, from: 0xfeed_beef, ..copy };
    let cp = CpDma::from_guest(fill).unwrap();
    assert_eq!(cp.read_range(), None);
    assert!(matches!(cp.item(), Item::DmaFill { dst: 0x2000, bytes: 0x80, value: 0xfeed_beef }));
    for refused in [
        guest_gpu::ir::Dma { to: 0x107c, ..copy },
        guest_gpu::ir::Dma { to: u64::MAX - 3, ..copy },
        guest_gpu::ir::Dma { command: 0x81, ..copy },
        guest_gpu::ir::Dma { command: (1 << 29) | 4, ..copy },
        guest_gpu::ir::Dma { control: 1 << 20, ..copy },
    ] {
        assert_eq!(CpDma::from_guest(refused), None);
    }
}

impl CpDma {
    pub fn from_guest(dma: guest_gpu::ir::Dma) -> Option<Self> {
        let bytes = dma.bytes();
        if !matches!(dma.destination(), 0 | 3) || dma.to_register() || dma.to_fixed()
            || dma.from_register() || dma.from_fixed() || bytes == 0 || bytes & 3 != 0
            || dma.to & 3 != 0
        {
            return None;
        }
        let dst_end = dma.to.checked_add(bytes)?;
        let source = match dma.source() {
            2 => DmaSource::Immediate(dma.from as u32),
            0 | 3 if dma.from & 3 == 0 => {
                let src_end = dma.from.checked_add(bytes)?;
                if dma.from < dst_end && dma.to < src_end {
                    return None;
                }
                DmaSource::Memory(dma.from)
            }
            _ => return None,
        };
        Some(Self { dst: dma.to, bytes, source })
    }

    fn read_range(self) -> Option<(u64, u64)> {
        match self.source {
            DmaSource::Memory(src) => Some((src, self.bytes)),
            DmaSource::Immediate(_) => None,
        }
    }

    fn write_range(self) -> (u64, u64) {
        (self.dst, self.bytes)
    }

    fn item(self) -> Item {
        match self.source {
            DmaSource::Memory(src) => Item::DmaCopy { src, dst: self.dst, bytes: self.bytes },
            DmaSource::Immediate(value) => Item::DmaFill { dst: self.dst, bytes: self.bytes, value },
        }
    }
}

/// The ranges written buffers cover, from their V#s (base, stride, records); None when anything
/// written is not a buffer with a known V#, or a range is empty or implausible.
/// The scalar payload ranges must be known from every executed memory
/// instruction, not just from descriptor source dwords. Unsupported SMEM
/// (including scalar stores) leaves the raw read set unknown, refusing the
/// whole native dispatch. The cached values are address expressions only.
fn scalar_read_uses(plan: &rdna::analysis::Plan, code: &[rdna::Inst]) -> Option<Vec<ScalarLoad>> {
    code.iter().filter(|instruction| instruction.enc == rdna::Enc::Smem && !scalar_buffer_load(instruction, plan))
        .map(|instruction| plain_scalar_load(instruction, plan).ok().cloned()).collect()
}

/// An s_buffer_load through a V# the plan resolved as a buffer resource. What
/// it reads is that resource's extent (`buffer_instruction_use` and
/// `resource_extent` decide it); any other SMEM needs `plain_scalar_load`.
fn scalar_buffer_load(instruction: &rdna::Inst, plan: &rdna::analysis::Plan) -> bool {
    instruction.base_name().is_some_and(|name| name.starts_with("s_buffer_load_dword"))
        && plan.inst_res.get(&instruction.pc).and_then(|&(index, _)| plan.resources.get(index))
            .is_some_and(|r| r.kind == ResKind::Buffer)
}

fn plain_scalar_load<'a>(instruction: &rdna::Inst, analysis: &'a rdna::analysis::Plan) -> Result<&'a ScalarLoad, String> {
    let width = match instruction.base_name() {
        Some("s_load_dword") => 1,
        Some("s_load_dwordx2") => 2,
        Some("s_load_dwordx4") => 4,
        Some("s_load_dwordx8") => 8,
        Some("s_load_dwordx16") => 16,
        _ => return Err("native compute has an unproved scalar instruction".into()),
    };
    let offset = instruction.smem_offset();
    // Initial proof covers the captured plain immediate loads, no register
    // offset, pointer bias, negative displacement or cache-policy modifiers.
    if offset < 0 || offset % 4 != 0 || instruction.smem_soffset() != rdna::OP_NULL || rdna::bits(instruction.w0, 13, 5) != 0 {
        return Err("native compute scalar instruction has an unproved offset or flags".into());
    }
    let load = analysis.inst_load.get(&instruction.pc).and_then(|&index| analysis.loads.get(index))
        .ok_or("native compute scalar load has no resolved range")?;
    if load.dwords != width || load.offset != offset as u32 {
        return Err("native compute scalar load range differs from its instruction".into());
    }
    Ok(load)
}

/// Per buffer resource, once per exact code plan: every instruction form that
/// uses it, each with a hardware-checked bound. Any unproved use makes the
/// whole resource unproved (with the first such use's reason).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufferProof {
    Unproved(&'static str),
    Uses(BufferUses),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BufferUses {
    /// Unindexed plain MUBUF: requires a raw (OOB_SELECT 3, stride 0) V#.
    raw: bool,
    /// Indexed (idxen) MUBUF: requires a structured (OOB_SELECT 0, stride > 0) V#.
    structured: bool,
    /// s_buffer_load: bounded by max(stride, 1) * NUM_RECORDS whatever its offsets.
    scalar: bool,
    /// Largest constant SOFFSET of the structured uses: mode 0 adds it outside the check.
    soffset: u32,
    /// A structured use is typed (format_x): its V# format decides the component size.
    typed: bool,
    /// The end (from the V# base) of the unindexed, unoffset uses' footprint: at
    /// base + constant SOFFSET + immediate offset whatever the V#'s mode or stride (a range
    /// check may drop such an access but cannot move it). 0: none.
    fixed_end: u32,
    /// A fixed use is typed (format_x): its V# format decides the component size.
    fixed_typed: bool,
}

#[cfg(test)]
const RAW: BufferProof = BufferProof::Uses(BufferUses { raw: true, structured: false, scalar: false, soffset: 0, typed: false, fixed_end: 0, fixed_typed: false });
#[cfg(test)]
const NONE: BufferProof = BufferProof::Unproved("buffer instruction addressing is unproved");

enum BufferUse {
    Raw,
    Structured { soffset: u32, typed: bool },
    /// Unindexed and unoffset: `[soffset + offset, end)` past the V# base.
    Fixed { end: u32, typed: bool },
    Scalar,
}

fn buffer_proof(proofs: &[BufferProof], index: usize) -> BufferProof {
    proofs.get(index).copied().unwrap_or(BufferProof::Unproved("buffer instruction addressing is unproved"))
}

fn bounded_buffer_uses(plan: &rdna::analysis::Plan, code: &[rdna::Inst], bounds: BufferBounds) -> Vec<BufferProof> {
    let mut proofs: Vec<Option<BufferProof>> = vec![None; plan.resources.len()];
    for instruction in code {
        let Some(&(index, _)) = plan.inst_res.get(&instruction.pc) else { continue; };
        if plan.resources.get(index).is_none_or(|r| r.kind != ResKind::Buffer) { continue; }
        let proof = &mut proofs[index];
        let BufferProof::Uses(mut uses) = proof.unwrap_or(BufferProof::Uses(BufferUses::default())) else { continue; };
        *proof = Some(match buffer_instruction_use(instruction, bounds) {
            Ok(BufferUse::Raw) => { uses.raw = true; BufferProof::Uses(uses) }
            Ok(BufferUse::Structured { soffset, typed }) => {
                uses.structured = true;
                uses.typed |= typed;
                uses.soffset = uses.soffset.max(soffset);
                BufferProof::Uses(uses)
            }
            Ok(BufferUse::Fixed { end, typed }) => {
                uses.fixed_end = uses.fixed_end.max(end);
                uses.fixed_typed |= typed;
                BufferProof::Uses(uses)
            }
            Ok(BufferUse::Scalar) => { uses.scalar = true; BufferProof::Uses(uses) }
            Err(reason) => BufferProof::Unproved(reason),
        });
    }
    proofs.into_iter().map(|proof| proof.unwrap_or(BufferProof::Unproved("buffer instruction addressing is unproved"))).collect()
}

/// Untyped loads/stores whose every component the hardware range-checks.
fn plain_buffer_access(name: &str) -> bool {
    matches!(name,
        "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx3" | "buffer_load_dwordx4"
        | "buffer_store_dword" | "buffer_store_dwordx2" | "buffer_store_dwordx3" | "buffer_store_dwordx4"
        | "buffer_load_sbyte" | "buffer_load_ubyte" | "buffer_load_sshort" | "buffer_load_ushort"
        | "buffer_load_sbyte_d16" | "buffer_load_sbyte_d16_hi"
        | "buffer_load_ubyte_d16" | "buffer_load_ubyte_d16_hi"
        | "buffer_load_short_d16" | "buffer_load_short_d16_hi"
        | "buffer_store_byte" | "buffer_store_byte_d16_hi"
        | "buffer_store_short" | "buffer_store_short_d16_hi")
}

/// Dword atomics: one 32-bit memory word (cmpswap's second VGPR is the
/// comparand). Probed in raw and structured modes (add, umax, cmpswap).
fn dword_buffer_atomic(name: &str) -> bool {
    matches!(name,
        "buffer_atomic_add" | "buffer_atomic_sub" | "buffer_atomic_smin" | "buffer_atomic_umin"
        | "buffer_atomic_smax" | "buffer_atomic_umax" | "buffer_atomic_and" | "buffer_atomic_or"
        | "buffer_atomic_xor" | "buffer_atomic_inc" | "buffer_atomic_dec" | "buffer_atomic_swap"
        | "buffer_atomic_cmpswap")
}

/// Single-component typed loads/stores (at most 4 bytes), admitted only in
/// structured mode, where the probes checked them. Multi-component typed
/// forms need their own straddle probe: the typed path might check only the
/// element's start against the stride.
fn structured_buffer_access(name: &str) -> bool {
    plain_buffer_access(name) || dword_buffer_atomic(name)
        || matches!(name, "buffer_load_format_x" | "buffer_store_format_x")
}

/// The bound one instruction's addressing has, from its encoding alone.
/// Hardware evidence (gfx1151; gfx1201 probes 62bf6626 and ee37e39b):
/// raw mode 3 includes SOFFSET and checks each component (probe 62bf6626, AMD
/// RDNA3/4 ISA §9.4.1); structured mode 0 checks index < NUM_RECORDS and
/// VGPR+immediate offset < stride per component but adds SOFFSET outside the
/// check (probes 220ca985 + ee37e39b, GTASPEED b1bf8137 E2); s_buffer_load
/// checks immediate+SGPR offset against max(stride, 1) * NUM_RECORDS.
fn buffer_instruction_use(instruction: &rdna::Inst, bounds: BufferBounds) -> Result<BufferUse, &'static str> {
    let name = instruction.base_name().unwrap_or("");
    match instruction.enc {
        rdna::Enc::Smem if name.starts_with("s_buffer_load_dword") => {
            if bounds == BufferBounds::Unqualified { return Err("scalar buffer bound is unproved on this host"); }
            if instruction.smem_offset() < 0 { return Err("scalar buffer offset is negative"); }
            Ok(BufferUse::Scalar)
        }
        rdna::Enc::Mubuf if !instruction.buf_idxen() && plain_buffer_access(name) => Ok(BufferUse::Raw),
        rdna::Enc::Mubuf if !instruction.buf_idxen() && dword_buffer_atomic(name) => {
            if bounds == BufferBounds::Unqualified { return Err("raw buffer atomic bound is unproved on this host"); }
            Ok(BufferUse::Raw)
        }
        rdna::Enc::Mubuf if instruction.buf_idxen() && structured_buffer_access(name) => {
            let typed = name.contains("_format_");
            if bounds == BufferBounds::Unqualified || (typed && bounds != BufferBounds::Gfx11_5) {
                return Err("structured buffer bound is unproved on this host");
            }
            let soffset = match instruction.buf_soffset() {
                rdna::OP_NULL => 0,
                k @ 128..=192 => u32::from(k) - 128,
                _ => return Err("structured buffer scalar offset is unproved"),
            };
            Ok(BufferUse::Structured { soffset, typed })
        }
        // A single-component typed access with neither index nor VGPR offset (an indirect
        // argument writer's first word, DeS 0x308a93f00): one component at a constant address.
        // Untyped forms take the raw path above.
        rdna::Enc::Mubuf if !instruction.buf_idxen() && !instruction.buf_offen() && matches!(name, "buffer_load_format_x" | "buffer_store_format_x") => {
            // (Its address needs no range check, but the typed forms are admitted only where
            // the typed probes ran.)
            if bounds != BufferBounds::Gfx11_5 { return Err("fixed typed buffer access is unproved on this host"); }
            let soffset = match instruction.buf_soffset() {
                rdna::OP_NULL => 0,
                k @ 128..=192 => u32::from(k) - 128,
                _ => return Err("fixed buffer scalar offset is unproved"),
            };
            // (A component of at most 4 bytes: the typed rule in `resource_extent` admits only
            // single 32-bit formats.)
            Ok(BufferUse::Fixed { end: soffset + instruction.buf_offset() + 4, typed: true })
        }
        _ => Err("buffer instruction addressing is unproved"),
    }
}

/// A conservative raw extent or the reason that it cannot be declared from this snapshot.
fn resource_extent(r: &rdna::analysis::Resource, d: Option<&[u32]>, proof: BufferProof) -> Result<(u64, u64), &'static str> {
    match (r.kind, d) {
        (ResKind::Buffer, _) if r.runtime || r.open || r.picked => Err("buffer resource is dynamic or open"),
        (ResKind::Buffer, Some(&[w0, w1, w2, w3])) => {
            let uses = match proof {
                BufferProof::Uses(uses) => uses,
                BufferProof::Unproved(reason) => return Err(reason),
            };
            if w1 & (3 << 30) != 0 || w3 & ((1 << 23) | (3 << 30)) != 0 { return Err("buffer swizzle, ADD_TID or type is unproved"); }
            let stride = u64::from((w1 >> 16) & 0x3fff);
            let mode = (w3 >> 28) & 3;
            if (w3 >> 12) & 0x7f == 0 { return Err("buffer format is unproved"); }
            let base = w0 as u64 | ((w1 & 0xffff) as u64) << 32;
            let records = u64::from(w2);
            if base == 0 { return Err("buffer base is null"); }
            if records == 0 { return Err("buffer extent is zero"); }
            // Raw mode 3 subtracts SGPR_offset from NUM_RECORDS and checks the
            // payload, so every raw and scalar access is in [base, base + records).
            // Structured mode 0 keeps each component of element `index` in
            // [index * stride, (index + 1) * stride) past base + SOFFSET.
            // Typed components: only single 32-bit formats are hardware-proven: a typed 16-bit
            // store at offset == stride hung the gfx1151 compute ring (probe 9a11eb75), so
            // narrower formats wait for that classification.
            if uses.typed || uses.fixed_typed {
                match rdna::format::gfx10(((w3 >> 12) & 0x7f) as u16) {
                    Some(format) if !format.block && format.bits == [32, 0, 0, 0] => {}
                    // R2 11:40Z: loads too, to keep one simple rule.
                    Some(format) if !format.block && format.bits[0] != 0 && format.bits[0] < 32 => {
                        return Err("typed sub-dword store (gfx1151 OOB hang risk)");
                    }
                    _ => return Err("structured typed buffer format is unproved"),
                }
            }
            let fixed = u64::from(uses.fixed_end);
            let bytes = if uses.raw && uses.structured {
                return Err("buffer is used both raw and structured");
            } else if uses.structured {
                if mode != 0 { return Err("structured buffer OOB mode is unproved"); }
                if stride == 0 { return Err("structured buffer stride is zero"); }
                // A typed component starts at most at the last valid byte; the
                // dword tail covers it for elements of at most 4 bytes.
                (stride * records + u64::from(uses.soffset)).max(fixed)
            } else if uses.raw {
                if mode != 3 { return Err("buffer OOB mode is unproved"); }
                if stride != 0 { return Err("buffer stride is unproved"); }
                records.max(fixed)
            } else if uses.scalar {
                match (mode, stride) {
                    (3, 0) => records.max(fixed),
                    (0, stride) if stride != 0 => (stride * records).max(fixed),
                    (1 | 2, _) => return Err("buffer OOB mode is unproved"),
                    _ => return Err("buffer stride is unproved"),
                }
            } else if fixed != 0 {
                // Only fixed uses: their exact footprint, whatever the mode and stride.
                fixed
            } else {
                return Err("buffer instruction addressing is unproved");
            };
            // Allow for a dword component starting at the last in-range
            // byte until both generations prove full-width range checking.
            Ok((base, bytes + u64::from(u32::BITS / 8 - 1)))
        }
        (ResKind::Buffer, _) => Err("buffer descriptor is unresolved"),
        (ResKind::Global, _) if r.written => Err("global write extent is unproved"),
        (ResKind::Global, Some(&[lo, hi])) => r.extent.map(|n| (lo as u64 | (hi as u64) << 32, n as u64)).ok_or("global read extent is unproved"),
        (ResKind::Global, _) => Err("global pointer is unresolved"),
        (ResKind::Image, _) => Err("image backing has no raw extent"),
        (ResKind::ImageTable, _) => Err("image descriptor table has no raw extent"),
        (ResKind::Sampler, _) => Err("sampler has no raw extent"),
    }
}

fn access(resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>], bounded_buffers: &[BufferProof]) -> Access {
    let (mut reads, mut writes) = (Some(Vec::new()), Some(Vec::new()));
    for (index, r) in resources.iter().enumerate() {
        if r.kind == ResKind::Sampler { continue; }
        let d = descriptors.get(index).and_then(|d| d.as_deref());
        let extent = resource_extent(r, d, buffer_proof(bounded_buffers, index)).ok();
        let reading = r.read || !matches!(r.kind, ResKind::Buffer);
        for (set, yes) in [(&mut reads, reading), (&mut writes, r.written)] {
            if yes {
                match extent {
                    Some(e) => {
                        if let Some(v) = set.as_mut() {
                            v.push(e)
                        }
                    }
                    None => *set = None,
                }
            }
        }
    }
    Access { reads, writes }
}

/// The guest VA of an indirect dispatch's three group counts.
fn indirect_args(list: &WorkList, state: guest_gpu::worklist::StateId, arguments: DispatchIndirectAddress) -> u64 {
    match arguments {
        DispatchIndirectAddress::Absolute(a) => a,
        DispatchIndirectAddress::Offset(o) => list.control(state).dispatch_indirect_base + o as u64,
    }
}

/// A CPU descriptor snapshot must not depend on guest writes that will only
/// execute after this native piece is submitted. Also reject a dispatch that
/// can overwrite its own dynamic descriptor sources during execution.
fn descriptor_source_disjoint(va: u64, size: u64, writes: Option<&[(u64, u64)]>, ordering_writes: &[(u64, u64)]) -> Result<(), String> {
    let end = va.checked_add(size).ok_or("descriptor source range overflows")?;
    let writes = writes.ok_or("descriptor source may overlap unknown native writes")?;
    for &(start, len) in writes.iter().chain(ordering_writes) {
        let write_end = start.checked_add(len).ok_or("native write range overflows")?;
        if len != 0 && size != 0 && start < end && va < write_end {
            return Err(format!("descriptor source {va:#x}+{size:#x} overlaps native piece write {start:#x}+{len:#x}"));
        }
    }
    Ok(())
}

/// Resolve descriptor provenance and collect the exact source dwords, including pointer loads.
type DescriptorSnapshot = (Vec<Option<Vec<u32>>>, Vec<(u64, u64)>, Option<Vec<(u64, u64)>>, HashMap<u64, Option<u32>>);

fn descriptor_snapshot(host: &dyn NativeHost, resources: &[rdna::analysis::Resource], scalar_loads: Option<&[ScalarLoad]>, user: &[u32], code_base: u64, before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<DescriptorSnapshot, String> {
    let mut sources = Vec::new();
    let mut values = HashMap::new();
    let mut resolve = |read: &mut dyn FnMut(u64) -> Option<u32>| {
        let mut tracked = |va: u64| {
            if let Some(value) = values.get(&va) {
                return *value;
            }
            va.checked_add(4)?;
            let value = read(va);
            sources.push((va, 4));
            values.insert(va, value);
            value
        };
        let descriptors = resources.iter().map(|r| r.dwords.iter().map(|p| word(&mut tracked, p, user, code_base)).collect::<Option<Vec<u32>>>()).collect::<Vec<_>>();
        // Evaluate only pointers using the same source-current callback. Do
        // not fetch ordinary scalar payloads on the CPU: Composite orders and
        // makes their complete ranges current before native GPU execution.
        let scalar_reads = scalar_loads.and_then(|loads| {
            let mut ranges = Vec::with_capacity(loads.len());
            for load in loads {
                let base = ptr(&mut tracked, &load.ptr, user, code_base)?.checked_add(u64::from(load.offset))?;
                let size = u64::from(load.dwords) * 4;
                if base == 0 || base % 4 != 0 || size == 0 || base.checked_add(size).is_none() { return None; }
                ranges.push((base, size));
            }
            Some(ranges)
        });
        (descriptors, scalar_reads)
    };
    let (descriptors, scalar_reads) = if let Some(before) = before_read.as_mut() {
        // The callback classifies under the caller's exclusion, outside the host's mapping
        // guard. No waits or make_current are permitted; each CPU read takes its normal guard.
        let mut error = None;
        let ds = resolve(&mut |va| {
            if error.is_some() {
                return None;
            }
            if let Err(reason) = before(va, 4) {
                error = Some(format!("descriptor source {va:#x}+4: {reason}"));
                return None;
            }
            host.read_u32(va)
        });
        if let Some(error) = error {
            return Err(error);
        }
        if ds.0.iter().any(Option::is_none) {
            return Err("descriptor source provenance unresolved or unreadable".into());
        }
        ds
    } else {
        let mut ds = (Vec::new(), None);
        host.read_with(&mut |read| ds = resolve(&mut |va| read(va)));
        ds
    };
    Ok((descriptors, sources, scalar_reads, values))
}

/// A descriptor dword from its provenance (None: one this does not evaluate, or unreadable).
fn word(read: &mut dyn FnMut(u64) -> Option<u32>, p: &Prov, user: &[u32], code_base: u64) -> Option<u32> {
    match p {
        Prov::Const(c) => Some(*c),
        Prov::User(i) => user.get(*i as usize).copied(),
        Prov::Mem(q, off) => {
            let va = ptr(read, q, user, code_base)?.checked_add(*off as u64)?;
            read(va)
        }
        Prov::PtrLo(q, b) => Some(ptr(read, q, user, code_base)?.checked_add(*b as u64)? as u32),
        Prov::PtrHi(q, b) => Some((ptr(read, q, user, code_base)?.checked_add(*b as u64)? >> 32) as u32),
        _ => None,
    }
}

fn ptr(read: &mut dyn FnMut(u64) -> Option<u32>, p: &Ptr, user: &[u32], code_base: u64) -> Option<u64> {
    let u = |i: u16| user.get(i as usize).copied();
    match p {
        Ptr::User(i) => Some(u(*i)? as u64 | (u(i.checked_add(1)?)? as u64) << 32),
        Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
            let b = ptr(read, inner, user, code_base)?.checked_add(*off as u64)?;
            let v = read(b)? as u64 | (read(b.checked_add(4)?)? as u64) << 32;
            Some(if matches!(p, Ptr::Base(..)) { v & 0xFFFF_FFFF_FFFF } else { v })
        }
        Ptr::Pair(lo, hi, clear) => Some((u(*lo)? & !clear) as u64 | (u(*hi)? as u64 & 0xFFFF) << 32),
        Ptr::Pc(o) => code_base.checked_add(*o),
    }
}

fn unsupported(op: &Op) -> &'static str {
    match op {
        Op::Draw(_) => "draws (native graphics outside the Vulkan process is not built; DS_NATIVE_GFX runs it inside)",
        Op::Dispatch(_) => "indirect dispatch",
        Op::Memory(Memory::Write { .. }) => "WRITE_DATA to a register, GDS or one fixed address",
        Op::Memory(Memory::Copy { .. }) => "COPY_DATA",
        Op::Memory(Memory::Dma(_)) => "DMA_DATA",
        Op::Memory(Memory::LodStats { .. }) => "texture streaming feedback",
        Op::Sync(_) => "occlusion counter dump",
        Op::Control(_) => "predication",
        Op::Unmodelled => "a packet nothing models yet",
        Op::Unknown { .. } => "an unknown packet",
        _ => "this packet",
    }
}

/// A 64-bit wait as a 32-bit one on the half its mask tests.
fn narrow(wide: bool, reference: u64, mask: u64) -> Option<(u32, u32)> {
    match (wide, mask >> 32, mask & 0xffff_ffff) {
        (false, _, m) => Some((reference as u32, m as u32)),
        (true, 0, m) => Some((reference as u32, m as u32)),
        (true, h, 0) => Some(((reference >> 32) as u32, h as u32)),
        _ => None,
    }
}

fn cmp(function: u32) -> Option<Cmp> {
    Some(match function {
        0 => Cmp::Always,
        1 => Cmp::Less,
        2 => Cmp::LessEqual,
        3 => Cmp::Equal,
        4 => Cmp::NotEqual,
        5 => Cmp::GreaterEqual,
        6 => Cmp::Greater,
        _ => return None,
    })
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn add(&mut self, words: &[u32]) {
        for w in words {
            for b in w.to_le_bytes() {
                self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
}

impl Backend for NativeBackend {
    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "GPU backend: native AMD, {}, ACO bridge {}", self.caps.device, self.bridge.build_id);
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.sink.sink.write().unwrap() = Some(sink);
    }

    fn prepare(&self, _p: &ProgramRef, _why: Prepare) -> ProgramStatus {
        // A compute program is prepared with its dispatch's descriptors (`program`).
        ProgramStatus::Pending
    }

    fn mapped(&self, ev: &MapEvent<'_>) {
        let Some((b, off)) = ev.backing else { return };
        self.queues.vm().mapped(ev.range.start, ev.range.size, Some((section(b), off)), || self.submitted());
    }

    fn unmapping(&self, ev: &UnmapEvent<'_>) {
        let r = ev.mapping.range;
        self.queues.vm().unmapping(r.start, r.size, || self.submitted());
    }

    fn host_wrote(&self, _range: GuestRange) {}

    fn gpu_wrote(&self, _ranges: &[GuestRange], _source: &'static dyn Backend, by: &TicketSet) -> TicketSet { by.clone() }

    fn begin_submission(&self, _q: QueueId, _index: u64, _submitted_at: Instant) {}

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        self.try_submit(q, &list).unwrap_or_else(|e| self.refuse(&e))
    }

    fn satisfied(&self, _q: QueueId, cond: &WaitCond) -> bool {
        if !cond.at.compares_memory() {
            return false;
        }
        let a = cond.at.address;
        let lo = self.host.read_u32(a);
        let value = if cond.at.wide { lo.zip(self.host.read_u32(a + 4)).map(|(l, h)| l as u64 | (h as u64) << 32) } else { lo.map(u64::from) };
        value.is_some_and(|v| cond.test.satisfied(v))
    }

    fn pending_writer(&self, _range: GuestRange) -> Option<TicketSet> {
        // What a program writes is not known: all work not yet complete may write the range.
        let (submitted, completed) = (self.queues.submitted(), self.queues.completed());
        let lanes = self.lanes.lock().unwrap().clone();
        let mut set = TicketSet::default();
        for (i, &q) in lanes.iter().enumerate() {
            let s = submitted.seq(sync::QueueId(i as u8));
            if s > completed.seq(sync::QueueId(i as u8)) {
                set.insert(Ticket { queue: q, seq: s });
            }
        }
        (!set.tickets().is_empty()).then_some(set)
    }

    fn make_current(&self, _q: QueueId, _range: GuestRange, _commands: bool) {}

    fn done(&self, t: Ticket) -> bool {
        t.seq == 0 || self.ticket(t).map_or(true, |t| self.queues.done(t))
    }

    fn wait(&self, t: Ticket, timeout: Duration) -> WaitResult {
        let Some(at) = self.ticket(t).filter(|_| t.seq != 0) else { return WaitResult::Complete };
        match self.queues.wait(at, timeout) {
            Ok(true) if self.queues.device_lost().is_some() => WaitResult::Failed,
            Ok(true) => WaitResult::Complete,
            Ok(false) => WaitResult::Timeout,
            Err(_) => WaitResult::Failed,
        }
    }

    fn present(&self, flip: &FlipItem, after: Ticket) -> PresentResult {
        if !self.done(after) {
            return PresentResult::Deferred;
        }
        self.host.present(flip)
    }

    fn budget(&self) -> MemBudget {
        self.host.budget()
    }

    fn device_lost(&self) -> Option<LostInfo> {
        self.queues.device_lost().map(|e| LostInfo { reason: format!("native queue: {e:?}") })
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let code = self.code.lock().unwrap();
        let refused = code.programs.values().filter(|p| p.is_err()).count();
        let _ = write!(
            out,
            "native: {} lists, {} dispatches, {} descriptor classes ({} refused), {} KiB code; {} class hits ({} ms class proof), program ids made {} ({} ms, {} ms preparing): placed already {}, lifted {}, from the store {}, code shared {}; ",
            self.lists.load(Ordering::Relaxed),
            self.dispatches.load(Ordering::Relaxed),
            code.programs.len(),
            refused,
            (code.blocks.len().saturating_sub(1) as u64 * CODE_BLOCK + code.used) >> 10,
            code.class_hits,
            code.class_us / 1000,
            code.stats[0],
            code.stats[4] / 1000,
            code.stats[5] / 1000,
            code.stats[6],
            code.stats[1],
            code.stats[2],
            code.stats[3]
        );
        drop(code);
        if let Some(r) = self.refused.get() {
            let _ = write!(out, "refused: {r} ({}); ", self.drained.get().map_or("", |d| d.as_str()));
        }
        self.queues.status(out);
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn descriptor_source_refuses_native_piece_write_dependencies() {
        let writes = [(0x1000, 16)];
        let ordering = [(0x2000, 8)];
        assert!(descriptor_source_disjoint(0x100c, 4, Some(&writes), &ordering).is_err());
        assert!(descriptor_source_disjoint(0x2004, 4, Some(&writes), &ordering).is_err());
        assert!(descriptor_source_disjoint(0x1010, 4, Some(&writes), &ordering).is_ok());
        assert!(descriptor_source_disjoint(0x1ffc, 4, Some(&writes), &ordering).is_ok());
        assert!(descriptor_source_disjoint(0x3000, 4, None, &[]).is_err());
        assert!(descriptor_source_disjoint(u64::MAX - 1, 4, Some(&[]), &[]).is_err());
        assert!(descriptor_source_disjoint(0x3000, 4, Some(&[(u64::MAX - 1, 4)]), &[]).is_err());
    }

    struct PlanHost(Mutex<Arc<[u32]>>);

    impl NativeHost for PlanHost {
        fn read_u32(&self, _: u64) -> Option<u32> { None }
        fn program(&self, _: u64) -> Option<Arc<[u32]>> { Some(self.0.lock().unwrap().clone()) }
        fn present(&self, _: &FlipItem) -> PresentResult { PresentResult::Failed }
        fn budget(&self) -> MemBudget { MemBudget::default() }
        fn refuse(&self, reason: &str) -> ! { panic!("unexpected refusal: {reason}") }
    }

    fn launch() -> ComputeLaunch {
        ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c0000, rsrc2: 0x10, wave: 64, host: NativeGfx::Gfx11 }
    }

    fn buffer_code() -> Vec<u32> {
        use rdna::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false);
        a.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, true, false);
        a.end();
        a.words()
    }

    #[test]
    fn cached_compute_plan_compares_current_words_and_launch() {
        let original = buffer_code();
        let host = PlanHost(Mutex::new(original.clone().into()));
        let cache = Mutex::new(Code::default());
        let first = plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap();
        assert!(first.plan.is_ok());
        assert!(Arc::ptr_eq(&first, &plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap()));
        *host.0.lock().unwrap() = vec![0xbf810000].into();
        let changed = plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap();
        assert_ne!(first.id, changed.id);
        *host.0.lock().unwrap() = original.into();
        let restored = plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap();
        assert_ne!(first.id, restored.id);
        assert_eq!(first.words, restored.words);
        let wave32 = plan_for(&cache, &host, ComputeLaunch { wave: 32, ..launch() }, BufferBounds::Gfx11_5).unwrap();
        assert_ne!(restored.id, wave32.id);
    }

    #[test]
    fn concurrent_compute_plan_miss_shares_identity() {
        let host = PlanHost(Mutex::new(buffer_code().into()));
        let cache = Mutex::new(Code::default());
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let worker = || {
                barrier.wait();
                plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap()
            };
            let a = scope.spawn(worker);
            let b = scope.spawn(worker);
            assert!(Arc::ptr_eq(&a.join().unwrap(), &b.join().unwrap()));
        });
        assert_eq!(cache.lock().unwrap().next_plan, 1);
    }

    #[test]
    fn compute_class_reuses_placement_and_refreshes_access_ranges() {
        let host = PlanHost(Mutex::new(buffer_code().into()));
        let cache = Mutex::new(Code::default());
        let info = plan_for(&cache, &host, launch(), BufferBounds::Gfx11_5).unwrap();
        let plan = info.plan.as_ref().unwrap();
        let resources = &plan.resources().resources;
        let buffers = |base, size| vec![Some(rdna::conformance::raw_buffer(base, size)); resources.len()];
        let a = buffers(0x1000, 64);
        let b = buffers(0x5000, 128);
        let class = |d| reenc::descriptor_class(plan, &DescriptorSnapshots { buffers: d, ..Default::default() }).unwrap();
        let a_key = (info.id, class(&a));
        let b_key = (info.id, class(&b));
        assert_eq!(a_key, b_key);
        cache.lock().unwrap().programs.insert(a_key, Ok((0x6000, 8)));
        assert_eq!(cache.lock().unwrap().programs.get(&b_key).unwrap().as_ref().unwrap(), &(0x6000, 8));
        let snapshot = |d: Vec<Option<[u32; 4]>>| d.into_iter().map(|d| d.map(|r| r.to_vec())).collect::<Vec<_>>();
        let aa = access(resources, &snapshot(a), &info.bounded_buffers);
        let ba = access(resources, &snapshot(b), &info.bounded_buffers);
        assert_eq!(aa.reads, Some(vec![(0x1000, 67)]));
        assert_eq!(aa.writes, Some(vec![(0x1000, 67)]));
        assert_eq!(ba.reads, Some(vec![(0x5000, 131)]));
        assert_eq!(ba.writes, Some(vec![(0x5000, 131)]));
    }

    #[test]
    fn descriptor_sources_are_made_current_before_nested_pointer_reads() {
        use rdna::analysis::Shared;
        struct ReadHost(Mutex<HashMap<u64, u32>>);
        impl NativeHost for ReadHost {
            fn read_u32(&self, va: u64) -> Option<u32> { Some(self.0.lock().unwrap()[&va]) }
            fn read_with(&self, _: &mut dyn FnMut(&dyn Fn(u64) -> Option<u32>)) { panic!("pre-read callback must run outside read_with") }
            fn program(&self, _: u64) -> Option<Arc<[u32]>> { None }
            fn present(&self, _: &FlipItem) -> PresentResult { PresentResult::Failed }
            fn budget(&self) -> MemBudget { MemBudget::default() }
            fn refuse(&self, reason: &str) -> ! { panic!("unexpected refusal: {reason}") }
        }
        let words = buffer_code();
        let plan = ComputePlan::new(&words, launch()).unwrap();
        let mut resource = plan.resources().resources[0].clone();
        let pointer = Ptr::Mem(Shared::new(Ptr::User(0)), 8);
        let base = Ptr::Base(Shared::new(Ptr::User(0)), 16);
        resource.dwords = vec![Prov::Mem(pointer.clone(), 0), Prov::Mem(pointer, 4), Prov::PtrLo(base.clone(), 4), Prov::PtrHi(base, 4)];
        let guest = HashMap::from([(0x1008, 0x2000), (0x100c, 0), (0x2000, 7), (0x2004, 9), (0x1010, 0x3000), (0x1014, 0x1234_0000), (0x1018, 0x4000), (0x101c, 0)]);
        let host = ReadHost(Mutex::new(HashMap::new()));
        let mut calls = Vec::new();
        let mut current = |va, size| {
            assert_eq!(size, 4);
            calls.push((va, size));
            host.0.lock().unwrap().insert(va, guest[&va]);
            Ok(())
        };
        let (descriptors, sources, scalar_reads, values) = descriptor_snapshot(&host, &[resource.clone()], Some(&[
            ScalarLoad { ptr: Ptr::User(0), offset: 0x40, dwords: 4 },
            ScalarLoad { ptr: Ptr::Mem(Shared::new(Ptr::User(0)), 24), offset: 0x20, dwords: 8 },
        ]), &[0x1000, 0], 0, &mut Some(&mut current)).unwrap();
        assert_eq!(scalar_reads, Some(vec![(0x1040, 16), (0x4020, 32)]));
        assert_eq!(descriptors, vec![Some(vec![7, 9, 0x3004, 0])]);
        assert_eq!(sources, vec![(0x1008, 4), (0x100c, 4), (0x2000, 4), (0x2004, 4), (0x1010, 4), (0x1014, 4), (0x1018, 4), (0x101c, 4)]);
        assert_eq!(calls, sources);
        assert_eq!(values, guest.iter().map(|(&address, &word)| (address, Some(word))).collect());
        host.0.lock().unwrap().clear();
        let mut reject = |va, _| {
            if va == 0x2000 { return Err("GPU-owned image".into()); }
            host.0.lock().unwrap().insert(va, guest[&va]);
            Ok(())
        };
        let error = descriptor_snapshot(&host, &[resource], Some(&[]), &[0x1000, 0], 0, &mut Some(&mut reject)).unwrap_err();
        assert!(error.contains("descriptor source 0x2000+4: GPU-owned image"));
        assert!(!host.0.lock().unwrap().contains_key(&0x2000));
    }

    #[test]
    fn wide_waits_narrow_to_the_tested_half() {
        assert_eq!(narrow(false, 5, 0xffff_ffff), Some((5, 0xffff_ffff)));
        assert_eq!(narrow(true, 7, 0xffff_ffff), Some((7, 0xffff_ffff)));
        assert_eq!(narrow(true, 9 << 32, 0xff << 32), Some((9, 0xff)));
        assert_eq!(narrow(true, 1, u64::MAX), None);
    }

    #[test]
    fn wait_functions() {
        assert_eq!(cmp(3), Some(Cmp::Equal));
        assert_eq!(cmp(7), None);
    }
}

#[cfg(test)]
mod access_tests {
    use super::*;
    use rdna::analysis::{Resource, TableLayout};

    fn res(kind: ResKind, read: bool, written: bool) -> Resource {
        Resource {
            kind,
            dwords: Vec::new(),
            written,
            read,
            formatted: false,
            atomic: false,
            table: None,
            extent: None,
            layout: TableLayout::default(),
            dim: 0,
            runtime: false,
            open: false,
            picked: false,
        }
    }

    #[test]
    fn buffers_declare_their_extents() {
        // A raw buffer of 0x100 bytes at 0x1_2345_6000, read; a strided one (16 x 8) written.
        let raw = Some(vec![0x2345_6000, 0x1, 0x100, 0x30014204]);
        let strided = Some(vec![0x8000_0000, 0x2 | 16 << 16, 8, 0x30014204]);
        let a = access(&[res(ResKind::Buffer, true, false), res(ResKind::Buffer, false, true), res(ResKind::Sampler, false, false)], &[raw, strided, None], &[RAW, RAW, NONE]);
        assert_eq!(a.reads, Some(vec![(0x1_2345_6000, 0x103)]));
        assert_eq!(a.writes, None);
    }

    #[test]
    fn every_use_of_a_buffer_must_have_bounded_addressing() {
        use rdna::asm::{Asm, Src::I};
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c0000, rsrc2: 0x10, wave: 64, host: NativeGfx::Gfx11 };
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        assert_eq!(bounded_buffer_uses(plan.resources(), &code, BufferBounds::Gfx11_5), [RAW]);
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false);
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, false, true);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        let both = BufferProof::Uses(BufferUses { raw: true, structured: true, scalar: false, soffset: 0, typed: false, fixed_end: 0, fixed_typed: false });
        assert_eq!(bounded_buffer_uses(plan.resources(), &code, BufferBounds::Gfx11_5), [both]);
        let raw = [Some(rdna::conformance::raw_buffer(0x1000, 64).to_vec())];
        assert_eq!(access(&plan.resources().resources, &raw, &[both]).writes, None);
        let structured = [Some(vec![0x1000, 16 << 16, 4, 0x00014204])];
        assert_eq!(access(&plan.resources().resources, &structured, &[both]).writes, None);
        assert_eq!(resource_extent(&plan.resources().resources[0], structured[0].as_deref(), both), Err("buffer is used both raw and structured"));
        assert_eq!(bounded_buffer_uses(plan.resources(), &code, BufferBounds::Unqualified), [BufferProof::Unproved("structured buffer bound is unproved on this host")]);

        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        assert_eq!(bounded_buffer_uses(plan.resources(), &code, BufferBounds::Gfx11_5), [NONE]);
    }

    /// An indirect argument writer (DeS 0x308a93f00): a typed store with neither index nor
    /// VGPR offset, then indexed ones, through one structured V#.
    #[test]
    fn unindexed_unoffset_typed_uses_are_fixed() {
        use rdna::asm::Src::{I, S};
        let fixed = |end| BufferProof::Uses(BufferUses { raw: false, structured: false, scalar: false, soffset: 0, typed: false, fixed_end: end, fixed_typed: true });
        let (uses, _, plan) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, false, false), NativeGfx::Gfx11);
        assert_eq!(uses, [fixed(4)]);
        let buffer = &plan.resources().resources[0];
        // R32_UINT (format 20), structured stride 4, 5 records: one dword at the base, whatever the mode.
        let structured = [0x1000, 4 << 16, 5, 20 << 12];
        assert_eq!(resource_extent(buffer, Some(&structured), uses[0]), Ok((0x1000, 4 + 3)));
        let raw = [0x1000, 0, 64, 20 << 12 | 3 << 28];
        assert_eq!(resource_extent(buffer, Some(&raw), uses[0]), Ok((0x1000, 4 + 3)));
        // A 16-bit format keeps the gfx1151 hang rule.
        let r16 = [0x1000, 4 << 16, 5, 13 << 12];
        assert_eq!(resource_extent(buffer, Some(&r16), uses[0]), Err("typed sub-dword store (gfx1151 OOB hang risk)"));
        // A constant SOFFSET and immediate offset move it.
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_load_format_x", 4, 0, 0, I(8), 12, false, false), NativeGfx::Gfx11);
        assert_eq!(uses, [fixed(8 + 12 + 4)]);
        // An SGPR SOFFSET, a VGPR offset or another host: unproved.
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, S(8), 0, false, false), NativeGfx::Gfx11);
        assert_eq!(uses, [BufferProof::Unproved("fixed buffer scalar offset is unproved")]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, true, false), NativeGfx::Gfx11);
        assert_eq!(uses, [NONE]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, false, false), NativeGfx::Gfx12);
        assert_eq!(uses, [BufferProof::Unproved("fixed typed buffer access is unproved on this host")]);
        // With indexed uses of the same V#: the structured extent, which holds element 0.
        let (uses, _, plan) = proofs(|a| {
            a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, false, false);
            a.mubuf("buffer_store_format_x", 5, 1, 0, I(0), 0, false, true);
        }, NativeGfx::Gfx11);
        let both = BufferProof::Uses(BufferUses { raw: false, structured: true, scalar: false, soffset: 0, typed: true, fixed_end: 4, fixed_typed: true });
        assert_eq!(uses, [both]);
        assert_eq!(resource_extent(&plan.resources().resources[0], Some(&structured), both), Ok((0x1000, 4 * 5 + 3)));
    }

    /// s_buffer_load_dword s8, s[0:3], offset (+ an SGPR offset).
    fn scalar_buffer_load(offset: u32, soffset: Option<u32>) -> [u32; 2] {
        [0xf400_0000 | 8 << 18 | 8 << 6, soffset.unwrap_or(125) << 25 | offset]
    }

    fn proofs(build: impl FnOnce(&mut rdna::asm::Asm), host: NativeGfx) -> (Vec<BufferProof>, Option<Vec<ScalarLoad>>, ComputePlan<'static>) {
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c0000, rsrc2: 0x10, wave: 64, host };
        let mut a = rdna::asm::Asm::new();
        build(&mut a);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::from_owned(words, launch).unwrap();
        let bounds = if host == NativeGfx::Gfx11 { BufferBounds::Gfx11_5 } else { BufferBounds::Unqualified };
        (bounded_buffer_uses(plan.resources(), &code, bounds), scalar_read_uses(plan.resources(), &code), plan)
    }

    #[test]
    fn gfx1201_access_qualifies_probed_buffer_bounds() {
        use rdna::asm::{Asm, Src::{I, S}};

        let bounds = BufferBounds::for_device(GfxLevel::Gfx12, 0x7550);
        let other = BufferBounds::for_device(GfxLevel::Gfx12, 0x7480);
        assert!(other == BufferBounds::Unqualified);
        let analyze = |mut asm: Asm| {
            asm.end();
            let host = PlanHost(Mutex::new(asm.words().into()));
            let launch = ComputeLaunch { host: NativeGfx::Gfx12, ..launch() };
            plan_for(&Mutex::new(Code::default()), &host, launch, bounds).unwrap()
        };
        let raw = Some(vec![0x1000, 0, 64, 0x30014204]);
        let structured = Some(vec![0x1000, 16 << 16, 4, 0x00014204]);

        let mut asm = Asm::new();
        asm.raw(&scalar_buffer_load(0x10, None));
        let info = analyze(asm);
        let resources = &info.plan.as_ref().unwrap().resources().resources;
        for descriptor in [raw.clone(), structured.clone()] {
            assert_eq!(access(resources, &[descriptor], &info.bounded_buffers).reads, Some(vec![(0x1000, 67)]));
        }

        for (name, indexed, descriptor, offset, bytes) in [
            ("buffer_store_dwordx4", true, structured.clone(), 16, 83),
            ("buffer_atomic_add", true, structured.clone(), 16, 83),
            ("buffer_atomic_add", false, raw, 0, 67),
        ] {
            let mut asm = Asm::new();
            asm.mubuf(name, 4, 0, 0, I(offset), 0, true, indexed);
            let info = analyze(asm);
            let resources = &info.plan.as_ref().unwrap().resources().resources;
            assert_eq!(access(resources, &[descriptor], &info.bounded_buffers).writes, Some(vec![(0x1000, bytes)]), "{name}");
        }

        for (name, indexed, soffset, reason) in [
            ("buffer_store_format_x", true, I(0), "structured buffer bound is unproved on this host"),
            ("buffer_store_format_x", false, I(0), "fixed typed buffer access is unproved on this host"),
            ("buffer_store_format_xy", true, I(0), "buffer instruction addressing is unproved"),
            ("buffer_store_dword", true, S(8), "structured buffer scalar offset is unproved"),
        ] {
            let mut asm = Asm::new();
            asm.mubuf(name, 4, 0, 0, soffset, 0, indexed, indexed);
            assert_eq!(analyze(asm).bounded_buffers, [BufferProof::Unproved(reason)], "{name}");
        }
    }

    #[test]
    fn structured_buffers_extend_by_their_constant_scalar_offset() {
        use rdna::asm::Src::{I, S};
        let structured = |soffset| BufferProof::Uses(BufferUses { raw: false, structured: true, scalar: false, soffset, typed: false, fixed_end: 0, fixed_typed: false });
        for name in ["buffer_store_dword", "buffer_load_dwordx4", "buffer_load_format_x", "buffer_store_format_x", "buffer_atomic_add", "buffer_atomic_cmpswap"] {
            let typed = name.contains("_format_");
            let structured = |soffset| BufferProof::Uses(BufferUses { raw: false, structured: true, scalar: false, soffset, typed, fixed_end: 0, fixed_typed: false });
            let (uses, _, _) = proofs(|a| a.mubuf(name, 4, 0, 0, I(16), 0, true, true), NativeGfx::Gfx11);
            assert_eq!(uses, [structured(16)], "{name}");
            let (uses, _, _) = proofs(|a| a.mubuf(name, 4, 0, 0, I(0), 12, false, true), NativeGfx::Gfx11);
            assert_eq!(uses, [structured(0)], "{name}");
            let (uses, _, _) = proofs(|a| a.mubuf(name, 4, 0, 0, I(0), 0, true, true), NativeGfx::Gfx12);
            assert_eq!(uses, [BufferProof::Unproved("structured buffer bound is unproved on this host")], "{name}");
        }
        // The largest constant SOFFSET of all structured uses counts.
        let (uses, _, plan) = proofs(|a| {
            a.mubuf("buffer_load_dword", 4, 0, 0, I(4), 0, true, true);
            a.mubuf("buffer_store_dword", 4, 0, 0, I(32), 0, true, true);
        }, NativeGfx::Gfx11);
        assert_eq!(uses, [structured(32)]);
        let buffer = &plan.resources().resources[0];
        assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, 0x00014204]), uses[0]), Ok((0x1000, 64 + 32 + 3)));
        assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, 0x30014204]), uses[0]), Err("structured buffer OOB mode is unproved"));
        assert_eq!(resource_extent(buffer, Some(&[0x1000, 0, 4, 0x00014204]), uses[0]), Err("structured buffer stride is zero"));
        assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, 0x00000204]), uses[0]), Err("buffer format is unproved"));
        assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16 | 1 << 31, 4, 0x00014204]), uses[0]), Err("buffer swizzle, ADD_TID or type is unproved"));
        let a = access(&plan.resources().resources, &[Some(vec![0x1000, 16 << 16, 4, 0x00014204])], &uses);
        assert_eq!((a.reads, a.writes), (Some(vec![(0x1000, 99)]), Some(vec![(0x1000, 99)])));
        // Typed: the V# format's element must be a known non-block format of at most 4 bytes.
        let (uses, _, plan) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, true, true), NativeGfx::Gfx11);
        let buffer = &plan.resources().resources[0];
        for format in [20u32, 21, 22] {
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, format << 12 | 0x204]), uses[0]), Ok((0x1000, 67)), "{format}");
        }
        // 8_UINT (5), 16_UINT (11), 16_16_FLOAT (29), 32_32_UINT (62), 16_16_16_16_UNORM (65),
        // 32_32_32_32_FLOAT (77) and an unknown id refuse.
        for format in [5u32, 11, 29, 65] {
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, format << 12 | 0x204]), uses[0]), Err("typed sub-dword store (gfx1151 OOB hang risk)"), "{format}");
        }
        for format in [62u32, 77, 80] {
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, format << 12 | 0x204]), uses[0]), Err("structured typed buffer format is unproved"), "{format}");
        }
        // A register or negative inline SOFFSET has no constant bound.
        for soffset in [S(8), I(-4)] {
            let (uses, _, _) = proofs(|a| a.mubuf("buffer_load_dword", 4, 0, 0, soffset, 0, true, true), NativeGfx::Gfx11);
            assert_eq!(uses, [BufferProof::Unproved("structured buffer scalar offset is unproved")]);
        }
        // Typed and d16-format uses stay unproved without an index; raw dword atomics are bounded.
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_store_format_x", 4, 0, 0, I(0), 0, true, false), NativeGfx::Gfx11);
        assert_eq!(uses, [NONE]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_load_format_d16_x", 4, 0, 0, I(0), 0, true, true), NativeGfx::Gfx11);
        assert_eq!(uses, [NONE]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_atomic_add", 4, 0, 0, S(8), 0, true, false), NativeGfx::Gfx11);
        assert_eq!(uses, [RAW]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_atomic_add", 4, 0, 0, I(0), 0, true, false), NativeGfx::Gfx12);
        assert_eq!(uses, [BufferProof::Unproved("raw buffer atomic bound is unproved on this host")]);
        let (uses, _, _) = proofs(|a| a.mubuf("buffer_atomic_add_x2", 4, 0, 0, I(0), 0, true, true), NativeGfx::Gfx11);
        assert_eq!(uses, [NONE]);
        // Multi-component typed forms have no straddle evidence yet.
        for name in ["buffer_load_format_xy", "buffer_load_format_xyzw", "buffer_store_format_xyz", "buffer_store_format_xyzw"] {
            let (uses, _, _) = proofs(|a| a.mubuf(name, 4, 0, 0, I(0), 0, true, true), NativeGfx::Gfx11);
            assert_eq!(uses, [NONE], "{name}");
        }
    }

    #[test]
    fn scalar_buffer_loads_read_their_descriptor_extent() {
        use rdna::asm::Src::I;
        let scalar = BufferProof::Uses(BufferUses { raw: false, structured: false, scalar: true, soffset: 0, typed: false, fixed_end: 0, fixed_typed: false });
        for soffset in [None, Some(9)] {
            let (uses, loads, plan) = proofs(|a| a.raw(&scalar_buffer_load(0x10, soffset)), NativeGfx::Gfx11);
            assert_eq!(uses, [scalar]);
            // Covered by the resource extent, not by a scalar payload range.
            assert_eq!(loads, Some(Vec::new()));
            let buffer = &plan.resources().resources[0];
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 0, 64, 0x30014204]), scalar), Ok((0x1000, 67)));
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, 0x00014204]), scalar), Ok((0x1000, 67)));
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 16 << 16, 4, 0x30014204]), scalar), Err("buffer stride is unproved"));
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 0, 64, 0x00014204]), scalar), Err("buffer stride is unproved"));
            assert_eq!(resource_extent(buffer, Some(&[0x1000, 0, 64, 0x10014204]), scalar), Err("buffer OOB mode is unproved"));
            let (uses, _, _) = proofs(|a| a.raw(&scalar_buffer_load(0x10, soffset)), NativeGfx::Gfx12);
            assert_eq!(uses, [BufferProof::Unproved("scalar buffer bound is unproved on this host")]);
        }
        // A negative immediate offset is not admitted.
        let (uses, _, _) = proofs(|a| a.raw(&scalar_buffer_load(0x1f_fffc, None)), NativeGfx::Gfx11);
        assert_eq!(uses, [BufferProof::Unproved("scalar buffer offset is negative")]);
        // Scalar and structured uses of one V#: the structured span with its SOFFSET.
        let (uses, loads, plan) = proofs(|a| {
            a.raw(&scalar_buffer_load(0x10, None));
            a.mubuf("buffer_store_dword", 4, 0, 0, I(8), 0, true, true);
        }, NativeGfx::Gfx11);
        assert_eq!(plan.resources().resources.len(), 1);
        assert_eq!(uses, [BufferProof::Uses(BufferUses { raw: false, structured: true, scalar: true, soffset: 8, typed: false, fixed_end: 0, fixed_typed: false })]);
        assert_eq!(loads, Some(Vec::new()));
        let a = access(&plan.resources().resources, &[Some(vec![0x1000, 16 << 16, 4, 0x00014204])], &uses);
        assert_eq!((a.reads, a.writes), (Some(vec![(0x1000, 75)]), Some(vec![(0x1000, 75)])));
    }

    #[test]
    fn unaligned_raw_tail_is_in_both_access_sets() {
        let buffer = res(ResKind::Buffer, true, true);
        for count in [61, 62, 63, 64, u32::MAX] {
            let view = Some(vec![0x1000, 0, count, 0x30014204]);
            let a = access(std::slice::from_ref(&buffer), &[view], &[RAW]);
            let extent = Some(vec![(0x1000, u64::from(count) + 3)]);
            assert_eq!(a.reads, extent);
            assert_eq!(a.writes, extent);
        }
    }

    #[test]
    fn unknown_raw_read_causes_match_extent_admission() {
        let buffer = res(ResKind::Buffer, true, false);
        let view = [0x1000, 0, 64, 0x30014204];
        assert_eq!(resource_extent(&buffer, Some(&view), RAW), Ok((0x1000, 67)));
        assert_eq!(resource_extent(&buffer, Some(&view), NONE), Err("buffer instruction addressing is unproved"));
        assert_eq!(resource_extent(&buffer, None, RAW), Err("buffer descriptor is unresolved"));
        assert_eq!(resource_extent(&buffer, Some(&[0, 0, 16, 0x30014204]), RAW), Err("buffer base is null"));
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 0, 0x30014204]), RAW), Err("buffer extent is zero"));
        for flags in [0x00014204, 0x10014204, 0x20014204] {
            assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 64, flags]), RAW), Err("buffer OOB mode is unproved"));
        }
        for flags in [1 << 30, 1 << 31] {
            assert_eq!(resource_extent(&buffer, Some(&[0x1000, flags, 64, 0x30014204]), RAW), Err("buffer swizzle, ADD_TID or type is unproved"));
        }
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 64, 0x30814204]), RAW), Err("buffer swizzle, ADD_TID or type is unproved"));
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 16 << 16, 64, 0x30014204]), RAW), Err("buffer stride is unproved"));
        let mut global = res(ResKind::Global, true, false);
        assert_eq!(resource_extent(&global, Some(&[0x5000, 3]), NONE), Err("global read extent is unproved"));
        global.extent = Some(32);
        assert_eq!(resource_extent(&global, Some(&[0x5000, 3]), NONE), Ok((0x3_0000_5000, 32)));
    }

    #[test]
    fn undeclared_extents_make_the_set_unknown() {
        let v = Some(vec![0x1000, 0, 0x40, 0x30014204]);
        // An open V# (NUM_RECORDS from earlier GPU work) is not its descriptor's extent.
        let mut open = res(ResKind::Buffer, false, true);
        open.open = true;
        let a = access(&[res(ResKind::Buffer, true, false), open], &[v.clone(), v.clone()], &[RAW, RAW]);
        assert_eq!((a.reads.is_some(), a.writes), (true, None));
        // A storage image: both unknown. An unreadable descriptor: unknown.
        let a = access(&[res(ResKind::Image, true, true)], &[Some(vec![0; 8])], &[NONE]);
        assert_eq!((a.reads, a.writes), (None, None));
        let a = access(&[res(ResKind::Buffer, true, false)], &[None], &[RAW]);
        assert_eq!((a.reads, a.writes), (None, Some(Vec::new())));
        // A global base with a constant extent is a declared read.
        let mut g = res(ResKind::Global, true, false);
        g.extent = Some(0x20);
        let a = access(&[g], &[Some(vec![0x5000, 0x3])], &[NONE]);
        assert_eq!(a.reads, Some(vec![(0x3_0000_5000, 0x20)]));
    }
}
