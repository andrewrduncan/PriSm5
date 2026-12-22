//! The native backend behind `gpu_backend::Backend` (ARCH-SPEC M7; DESIGN.md §5, §6).
//!
//! Work lists from the front end become host PM4 on backend-amd's own queues (`submit::Queues`):
//! compute dispatches with their programs re-encoded and lifted through the ACO bridge, labels,
//! waits, memory writes, barriers and completion items. Guest memory is the GPU's memory: the VM
//! manager maps it at the guest addresses, so a label the GPU writes is in guest memory when its
//! ticket completes and there is no copyback.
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
use guest_gpu::ir::{Dispatch as GuestDispatch, Frame, Marker, Memory, Op, Release, Sync as GuestSync};
use guest_gpu::pm4::DispatchIndirectAddress;
use guest_gpu::registers::Bank;
use guest_gpu::worklist::SubmittedWait;
use rdna::analysis::{Prov, Ptr, ResKind, ScalarLoad};
use rdna::reenc::{self, ComputeLaunch, ComputePlan, DescriptorSnapshots, Descriptors, NativeGfx};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

mod cp;
mod stream;
mod movie;
mod submitted_wait;
mod label_audit;
mod host_images;
mod native_table;
pub(crate) use native_table::reuse_enabled;
mod table_recipes;
mod draw;
// (Not wired yet: ARCH joins draws in the submit path by it.)
#[cfg_attr(not(test), allow(dead_code))]
mod draw_run;
mod colour_dcc;
mod depth;
mod page_owner;
pub use host_images::{HostComputeCompletion, HostComputeImage, HostComputeProgram};

struct PreparedWait {
    entry: usize,
    condition: WaitCond,
    writer: Ticket,
}

const BINK_GPU_MARKER: [u32; 2] = [u32::from_le_bytes(*b"Bink"), u32::from_le_bytes(*b"GPU\0")];

fn movie_marker(depth: &mut usize, marker: Marker, body: &[u32]) {
    match marker {
        Marker::Push { .. } if *depth != 0 => *depth += 1,
        Marker::Push { .. } if body.starts_with(&BINK_GPU_MARKER) => *depth = 1,
        Marker::Pop => *depth = depth.saturating_sub(1),
        Marker::Push { .. } | Marker::Set { .. } => {}
    }
}

type CpuWait<'a> = dyn FnMut(&WaitCond) -> bool + 'a;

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
    /// The registration number of the shader object whose program starts at `code_base`: a new
    /// one each time a shader is created there (None: not a registered program).
    fn program_registration(&self, _code_base: u64) -> Option<u64> { None }
    /// Shows a display buffer the GPU has finished writing (Vulkan's present).
    fn present(&self, flip: &FlipItem) -> PresentResult;
    /// The registered display buffers' addresses (the presenter reads them linearly); None
    /// when they cannot be known now (the video port stayed busy), which is not "none".
    fn display_buffers(&self) -> Option<Arc<[u64]>> {
        Some(Arc::from([]))
    }
    /// Whether `va` starts a registered display buffer, as far as is known (diagnostics only:
    /// a target decision takes `display_buffers` and refuses when unknown).
    fn is_display_buffer(&self, va: u64) -> bool {
        self.display_buffers().is_some_and(|d| d.contains(&va))
    }
    fn budget(&self) -> MemBudget;
    /// Stops the run: the title needs something the native backend does not do.
    fn refuse(&self, reason: &str) -> !;
    /// Runs `f` with guest bytes `[va, va + len)` (None: not all mapped readable), stable for
    /// the call as far as the host's mapping is concerned.
    fn with_guest_bytes(&self, _va: u64, _len: u64, f: &mut dyn FnMut(Option<&[u8]>)) {
        f(None)
    }
    /// New watch token and, only with uninterrupted tracking, every dirty
    /// page since the prior token. An empty list proves the range clean.
    fn shadow_scan(&self, _va: u64, _len: u64, _token: Option<u64>) -> Option<(u64, Option<Vec<u64>>)> { None }
    /// A copy of guest bytes `[va, va + len)` with unreadable pages (reserved, not yet
    /// committed: partly resident streamed textures) as zeros; None if nothing is readable.
    fn copy_guest_bytes_sparse(&self, _va: u64, _len: u64) -> Option<Vec<u8>> {
        None
    }
    /// The readable spans of `[va, va + len)` (offset from `va`, bytes), given to `f` while
    /// they stay mapped; `f` gets None if nothing is readable.
    fn with_guest_spans(&self, _va: u64, _len: u64, f: &mut dyn FnMut(Option<&[(u64, &[u8])]>)) {
        f(None)
    }
    /// As `with_guest_bytes`, writable (None: not all mapped writable).
    fn with_guest_bytes_mut(&self, _va: u64, _len: u64, f: &mut dyn FnMut(Option<&mut [u8]>)) {
        f(None)
    }
}

/// Shader-bank indices (register address - 0xB000) / 4 of the compute registers.
mod sh {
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
    /// `ComputePlan::gfx12_scalar_offset_veto` of `plan`.
    scalar_veto: Option<u32>,
    id: u64,
    words: Arc<[u32]>,
    plan: Result<ComputePlan<'static>, String>,
    bounded_buffers: Vec<bool>,
    /// Per resource: every use indexes its records and adds no run-time offset outside the check.
    indexed_buffers: Vec<bool>,
    /// It may write memory through something the analysis ties to no resource (`stray_write`).
    stray_writes: bool,
    scalar_loads: Option<Vec<ScalarLoad>>,
}

/// Prepared from current guest words for one dispatch only. The in-place
/// attempt and its immediate table fallback consume the same resource indices.
/// Never retained across a write-back, another dispatch, or a classification.
struct DispatchInputs {
    info: Arc<PlanInfo>,
    descriptors: Vec<Option<Vec<u32>>>,
    buffers: Vec<Option<[u32; 4]>>,
    samplers: Vec<Option<[u32; 4]>>,
    images: Vec<Option<[u32; 8]>>,
}

impl DispatchInputs {
    fn decode(info: Arc<PlanInfo>, descriptors: Vec<Option<Vec<u32>>>) -> Result<Self, String> {
        let resources = &info.plan.as_ref().map_err(Clone::clone)?.resources().resources;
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
        Ok(Self { info, descriptors, buffers, samplers, images })
    }

    fn for_table(saved: Option<Self>, code: &Mutex<Code>, host: &dyn NativeHost, launch: ComputeLaunch, user: &[u32]) -> Result<Self, String> {
        if let Some(inputs) = saved {
            return Ok(inputs);
        }
        // An early refusal can precede descriptor capture.
        let info = plan_for(code, host, launch)?;
        let plan = info.plan.as_ref().map_err(Clone::clone)?;
        let (raw, _, _) = descriptor_snapshot(host, &plan.resources().resources, info.scalar_loads.as_deref(), user, launch.code_base, &mut None)?;
        Self::decode(info, raw)
    }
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
    retries: Retries,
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

impl Code {
    /// Launch `key`'s plan while it is still plan `id`: another queue may have analysed newer code
    /// at that address since `id` was placed, whose writes are not the placed program's.
    fn same_plan(&self, key: &(u64, u32, u32, u8), id: u64) -> Option<Arc<PlanInfo>> {
        self.plans.get(key).filter(|info| info.id == id).cloned()
    }
}

fn plan_for(cache: &Mutex<Code>, host: &dyn NativeHost, launch: ComputeLaunch) -> Result<Arc<PlanInfo>, String> {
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
    let (bounded_buffers, indexed_buffers, scalar_loads, stray_writes) = plan.as_ref().ok().and_then(|plan| {
        rdna::decode_words(&words).ok().map(|code| {
            let analysis = plan.resources();
            (bounded_buffer_uses(analysis, &code), indexed_buffer_uses(analysis, &code), scalar_read_uses(analysis, &code), code.iter().any(|i| stray_write(analysis, i)))
        })
    }).unwrap_or((Vec::new(), Vec::new(), None, true));
    let mut code = cache.lock().unwrap();
    // Another queue may have analyzed this exact launch while we read it.
    if let Some(info) = code.plans.get(&key).filter(|info| info.words == words) {
        return Ok(info.clone());
    }
    let id = code.next_plan;
    code.next_plan = id.checked_add(1).expect("native plan id exhausted");
    // (The GFX12 scalar offset veto, once per plan: a code walk not to repeat each dispatch.)
    let scalar_veto = plan.as_ref().ok().and_then(|p| p.gfx12_scalar_offset_veto());
    let info = Arc::new(PlanInfo { id, words, plan, bounded_buffers, indexed_buffers, scalar_loads, stray_writes, scalar_veto });
    code.plans.insert(key, info.clone());
    drop(code);
    // (Its image-table classes from earlier runs, prepared ahead: B4.)
    if info.plan.is_ok() {
        table_recipes::code_seen(&info.words, launch);
    }
    // Diagnostic join from a Composite admission's process-local plan id to
    // the guest code identity across runs. Never use the hash for admission.
    if audit_programs() {
        let mut hash = Fnv::new();
        hash.add(&info.words);
        eprintln!("native plan audit: id {} hash {:016x} words {} base {:#x} rsrc1 {:#x} rsrc2 {:#x} wave {}",
            info.id, hash.0, info.words.len(), launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave);
    }
    Ok(info)
}


fn audit_programs() -> bool {
    static AUDIT: OnceLock<bool> = OnceLock::new();
    *AUDIT.get_or_init(|| std::env::var("DS_NATIVE_AUDIT_PROGRAMS").as_deref() == Ok("1"))
}

fn audit_unknown_access(code: &mut Code, id: u64, resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>], bounded_buffers: &[bool], scalar_unknown: bool) {
    if scalar_unknown {
        let cause = "scalar load address or width is unproved";
        if code.unknown_access_causes.insert((id, "read", cause)) {
            eprintln!("native unknown read audit: id {id} cause {cause}");
        }
    }
    for (index, r) in resources.iter().enumerate() {
        if r.kind == ResKind::Sampler { continue; }
        let d = descriptors.get(index).and_then(|d| d.as_deref());
        if let Err(cause) = resource_extent(r, d, bounded_buffers.get(index).copied().unwrap_or(false)) {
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
    /// Standalone (overhaul): work nodes the engine cannot run yet, skipped and counted by
    /// reason class instead of ending the run.
    skipped: Skipped,
    /// Host image-table compute over native shadows (`native_table`).
    table: Mutex<native_table::TableState>,
    /// The guest pages under written shadows as last seen (its own lock: write-backs run
    /// outside the table's).
    seen_pages: Mutex<native_table::SeenPages>,
    /// Their CPU write watch tokens by range (DS_NATIVE_SEEN_WHO).
    seen_tokens: Mutex<HashMap<(u64, u64), u64>>,
    /// Native draws (standalone).
    graphics: draw::Gfx,
    cp_predicates: Mutex<[cp::Predicate; MAX_QUEUES]>,
    submitted_labels: Mutex<submitted_wait::SubmittedLabels>,
}

/// Standalone CPU time by node kind (count, total), printed with the skip table.
type Timings = std::collections::BTreeMap<&'static str, (u64, Duration)>;
static TIMES: Mutex<Timings> = Mutex::new(std::collections::BTreeMap::new());

thread_local! {
    /// The T# bases a dispatch's last "shadowed" refusal named (its table fallback's retry).
    static SHADOWED_BASES: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// The guest ranges the shaders of the list being translated on this thread write, for later
    /// command reads: written shadows by their guest range, which `Access` leaves unknown (its
    /// ranges are also bound and ordered as GPU memory). None: not all known.
    static SHADER_WRITES: std::cell::RefCell<Option<Vec<(u64, u64)>>> = const { std::cell::RefCell::new(None) };
}

/// A retry can be skipped only for the same plan (exact launch and
/// program words) and the same resolved resource words. The plan fixes
/// resource order and widths. Never use this key as a descriptor source.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RetryKey(u64, Vec<u32>);

impl RetryKey {
    fn from_inputs(inputs: &DispatchInputs) -> Option<Self> {
        let mut words = Vec::new();
        for d in &inputs.descriptors {
            let d = d.as_ref()?;
            words.push(u32::try_from(d.len()).ok()?);
            words.extend_from_slice(d);
        }
        Some(Self(inputs.info.id, words))
    }
}

/// Per backend. Eviction costs an extra retry, never an extra refusal.
#[derive(Default)]
struct Retries(HashMap<RetryKey, u32>);

impl Retries {
    const TRIES: u32 = 4;
    const AGAIN_AFTER: u32 = 1024;

    fn worth_a_flush(&mut self, program: &RetryKey) -> bool {
        let Some(refused) = self.0.get_mut(program).filter(|n| **n >= Self::TRIES) else { return true };
        *refused += 1;
        if *refused < Self::AGAIN_AFTER {
            return false;
        }
        *refused = Self::TRIES - 1;
        true
    }

    // Only immutable layout refusals after confirmed publication count.
    // A transient failure breaks the consecutive run, just like success.
    fn note(&mut self, program: RetryKey, published: bool, encoded: bool, impossible_layout: bool) {
        if !published || encoded || !impossible_layout {
            self.0.remove(&program);
        } else {
            if self.0.len() >= 4096 && !self.0.contains_key(&program) {
                self.0.clear();
            }
            *self.0.entry(program).or_default() += 1;
        }
    }
}

#[test]
fn failed_or_pending_publications_do_not_mute_the_first_encodable_retry() {
    let program = RetryKey(17, vec![4, 0x2400, 0, 8, 9]);
    for (published, stable) in [(false, true), (false, false), (true, false)] {
        let mut retries = Retries::default();
        let mut encoded = 0;
        for attempt in 0..=Retries::TRIES {
            assert!(retries.worth_a_flush(&program), "retry {attempt} was incorrectly suppressed");
            let success = attempt == Retries::TRIES;
            if success { encoded += 1; }
            retries.note(program.clone(), success || published, success, !success && stable);
        }
        assert_eq!(encoded, 1);
        assert!(retries.0.is_empty());
    }
}

#[test]
fn a_program_refused_after_every_write_back_stops_asking_for_one() {
    let (mut r, program, other) = (Retries::default(), RetryKey(1, vec![]), RetryKey(2, vec![]));
    for _ in 0..Retries::TRIES {
        assert!(r.worth_a_flush(&program));
        r.note(program.clone(), true, false, true);
    }
    assert!(!r.worth_a_flush(&program));
    assert!(r.worth_a_flush(&other));
    // Asked again after a while, and refused at once if that fails too.
    let mut asked = 0;
    for _ in 0..Retries::AGAIN_AFTER {
        if r.worth_a_flush(&program) {
            asked += 1;
            r.note(program.clone(), true, false, true);
        }
    }
    assert_eq!(asked, 1);
    // A success clears it.
    r.note(program.clone(), true, true, false);
    assert!(r.worth_a_flush(&program));
}

/// What the list being translated on this thread writes before its next node (`out`: its entries so
/// far). None: not all known.
fn writes_so_far(out: &[Entry]) -> Option<Vec<(u64, u64)>> {
    // (Cloned and rescanned per dispatch: quadratic in a long list. Timed to see whether it matters.)
    let t0 = Instant::now();
    let all = SHADER_WRITES.with(|w| w.borrow().clone()).map(|mut all| {
        all.extend(out.iter().filter_map(|e| e.item.cp_access().1));
        all
    });
    time("dispatch: writes so far", t0.elapsed());
    all
}

fn note_shader_writes(writes: Option<&[(u64, u64)]>) {
    SHADER_WRITES.with(|w| {
        let mut w = w.borrow_mut();
        match (w.as_mut(), writes) {
            (Some(all), Some(new)) => new.iter().for_each(|r| if !all.contains(r) { all.push(*r) }),
            _ => *w = None,
        }
    });
}

/// Guest programs by the address of their host code, for the timeline's names (only with
/// `DS_NATIVE_IB_TIMES=1`).
static HOST_CODE: Mutex<std::collections::BTreeMap<u64, (u64, &'static str)>> = Mutex::new(std::collections::BTreeMap::new());

pub(crate) fn note_host_code(host: u64, guest: u64, path: &'static str) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_NATIVE_IB_TIMES").as_deref() == Ok("1")) {
        HOST_CODE.lock().unwrap().insert(host, (guest, path));
    }
}

fn guest_program(host: u64) -> String {
    HOST_CODE.lock().unwrap().get(&host).map_or_else(|| format!("host {host:#x}"), |(guest, path)| format!("{path} {guest:#x}"))
}

/// Puts a step that just ended on the runtime's timeline.
pub type StepSink = fn(name: &str, took: Duration);
static STEPS: OnceLock<StepSink> = OnceLock::new();

pub fn set_step_sink(sink: StepSink) {
    let _ = STEPS.set(sink);
    let _ = SUBMIT_DETAIL.set(std::env::var("DS_NATIVE_SUBMIT_DETAIL").as_deref() == Ok("1"));
}

/// Shorter steps stay off the timeline.
const STEP_MIN: Duration = Duration::from_micros(150);

// The timeline sink is installed at capture start. Keep fine-grained
// callbacks local to the graphics walker and restore the old policy on
// every exit, including a refused list or a nested submit.
static SUBMIT_DETAIL: OnceLock<bool> = OnceLock::new();
thread_local! { static FINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

struct SubmitDetail(bool, Instant);
impl SubmitDetail {
    fn start() -> Self {
        Self(FINE.with(|f| f.replace(true)), Instant::now())
    }
    fn lap(&mut self, name: &str) {
        step(name, self.1.elapsed());
        self.1 = Instant::now();
    }
}
impl Drop for SubmitDetail {
    fn drop(&mut self) {
        FINE.with(|f| f.set(self.0));
    }
}

fn show_step(d: Duration) -> bool {
    d >= STEP_MIN || (d >= Duration::from_micros(3) && FINE.with(|f| f.get()))
}

#[test]
fn short_steps_only_inside_scoped_graphics_detail() {
    let d = Duration::from_micros(3);
    assert!(!show_step(d));
    {
        let _outer = SubmitDetail::start();
        drop(SubmitDetail::start());
        assert!(show_step(d));
        assert!(!show_step(Duration::from_micros(2)));
        assert!(!std::thread::spawn(move || show_step(d)).join().unwrap());
    }
    assert!(!show_step(d));
    assert!(show_step(STEP_MIN));
}

fn step(name: &str, d: Duration) {
    if let Some(sink) = STEPS.get() && show_step(d) {
        sink(name, d);
    }
}

pub(crate) fn time(kind: &'static str, d: Duration) {
    step(kind, d);
    let mut t = TIMES.lock().unwrap();
    let e = t.entry(kind).or_insert((0, Duration::ZERO));
    e.0 += 1;
    e.1 += d;
}

// Optional cumulative snapshots from a chosen flip. A slow transition
// can take longer than a run's remaining time to reach the next 300.
fn report_window(spec: &str) -> Option<(u64, u64)> {
    let (start, period) = spec.split_once(':')?;
    let start = start.parse().ok()?;
    let period = period.parse().ok()?;
    (period != 0).then_some((start, period))
}

fn report_due(n: u64, window: Option<(u64, u64)>) -> bool {
    n % 300 == 0 || window.is_some_and(|(start, period)| n >= start && (n - start) % period == 0)
}

#[test]
fn slow_report_preserves_the_default_and_handles_invalid_periods() {
    assert_eq!(report_window("7:0"), None);
    assert_eq!(report_window("7:"), None);
    assert_eq!(report_window("7"), None);
    assert!(!report_due(7, None));
    let window = report_window("297:2");
    let flips: Vec<_> = (290..303).filter(|&n| report_due(n, window)).collect();
    assert_eq!(flips, [297, 299, 300, 301]);
    assert!(report_due(300, None));
}

/// The skip table of the standalone native backend: reason class -> (nodes, first example).
#[derive(Default)]
pub struct Skipped {
    rows: Mutex<HashMap<String, (u64, String)>>,
    flips: AtomicU64,
    report_start: OnceLock<Instant>,
    total: AtomicU64,
    unbound_colours: AtomicU64,
}

impl Skipped {
    fn note(&self, reason: &str) {
        self.total.fetch_add(1, Ordering::Relaxed);
        self.note_row(reason);
    }

    fn note_unbound_colour(&self, reason: &str) {
        self.unbound_colours.fetch_add(1, Ordering::Relaxed);
        self.note_row(reason);
    }

    fn note_row(&self, reason: &str) {
        let class = skip_class(reason);
        let mut rows = self.rows.lock().unwrap();
        let first = rows.len() < 256 && !rows.contains_key(&class);
        let row = rows.entry(class).or_insert_with(|| (0, reason.to_owned()));
        row.0 += 1;
        if first {
            eprintln!("native skip (new kind): {reason}");
        }
    }

    fn flip(&self) {
        let n = self.flips.fetch_add(1, Ordering::Relaxed) + 1;
        static WINDOW: OnceLock<Option<(u64, u64)>> = OnceLock::new();
        let window = *WINDOW.get_or_init(|| report_window(&std::env::var("DS_NATIVE_REPORT_AT").ok()?));
        let start = window.map(|_| self.report_start.get_or_init(Instant::now));
        if report_due(n, window) {
            if let Some(start) = start {
                eprintln!("native flip {n} elapsed since first flip {} us", start.elapsed().as_micros());
            }
            let mut s = String::new();
            self.table(&mut s);
            eprintln!("native flip {n}: {s}");
            let t = TIMES.lock().unwrap().clone();
            let mut v: Vec<_> = t.iter().collect();
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let line: Vec<String> = v.iter().map(|(k, (c, d))| format!("{k} {c} in {:.0} ms ({:.1} ms/flip, {:.0} us each)", d.as_secs_f64() * 1e3, d.as_secs_f64() * 1e3 / n as f64, d.as_secs_f64() * 1e6 / (*c).max(1) as f64)).collect();
            eprintln!("native flip {n} CPU time: {}", line.join("; "));
        }
    }

    fn table(&self, out: &mut String) {
        // (Skip table; CPU timings print beside it.)
        use std::fmt::Write;
        let flips = self.flips.load(Ordering::Relaxed).max(1);
        let rows = self.rows.lock().unwrap();
        let mut v: Vec<_> = rows.iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let total = self.total.load(Ordering::Relaxed);
        let colours = self.unbound_colours.load(Ordering::Relaxed);
        let _ = write!(out, "skipped {total} nodes ({:.1} per flip), {colours} unbound colour slots ({:.1} per flip), in {} kinds:",
            total as f64 / flips as f64, colours as f64 / flips as f64, v.len());
        for (class, (n, first)) in v.iter().take(32) {
            let _ = write!(out, "\n    {n:>9} ({:.2}/flip) {class}  [first: {first}]", *n as f64 / flips as f64);
        }
    }
}

/// A skip reason without its addresses and numbers, but those that name an image's kind (after
/// "type", "dimension", "sw" and "format"): a volume and an array are not one class.
fn skip_class(reason: &str) -> String {
    let mut kind = false;
    reason
        .split(' ')
        .filter(|w| {
            let number = w.trim_end_matches([':', ',', ')']);
            let keep = kind && number.parse::<u16>().is_ok()
                || !(w.starts_with("0x") || number.starts_with("0x") || w.trim_end_matches([':', ',']).parse::<i64>().is_ok());
            kind = matches!(w.trim_start_matches('('), "type" | "dimension" | "sw" | "format");
            keep
        })
        .collect::<Vec<_>>()
        .join(" ")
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

/// Translate the importer's section offset and byte length to the memory
/// manager's half-open section range. A guest VA would miss already-unmapped pins.
fn backing_pin(section: Section, start: u64, len: u64) -> Option<(Backing, u64, u64)> {
    let backing = match section.0 {
        0 => Backing::Direct,
        1 => Backing::Anonymous,
        _ => return None,
    };
    let end = start.checked_add(len)?;
    (start < end).then_some((backing, start, end))
}

impl NativeBackend {
    /// Opens the native backend on the AMD device RADV holds (`render_minor`), with guest memory
    /// `guest` (start, end). Fails with the reason when this host cannot run it: not an admitted
    /// gfx level, no ACO bridge, the bridge's self-test, the VM reservation.
    pub fn open(render_minor: i64, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>) -> Result<NativeBackend, String> {
        Self::open_on_device(Device::open(render_minor)?, files, guest, host, false)
    }

    /// Standalone guest work on the current render node while the presenter
    /// still supplies the device during backend separation.
    pub fn open_standalone(render_minor: i64, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>) -> Result<Self, String> {
        Self::open_on_device(Device::open(render_minor)?, files, guest, host, true)
    }

    /// Starts the standalone backend on a DRM client owned by native.
    pub fn open_owned(render_minor: i64, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>) -> Result<NativeBackend, String> {
        Self::open_on_device(Device::open_owned(render_minor)?, files, guest, host, true)
    }

    fn open_on_device(dev: Device, files: Arc<dyn SectionFiles>, guest: (u64, u64), host: Arc<dyn NativeHost>, standalone: bool) -> Result<NativeBackend, String> {
        let dev = Arc::new(dev);
        let gfx = dev.info.gfx.filter(|g| g.admitted()).ok_or_else(|| format!("host gfx level {:?} is not admitted", dev.info.gfx))?;
        if !matches!(gfx, GfxLevel::Gfx11 | GfxLevel::Gfx11_5 | GfxLevel::Gfx12) {
            return Err(format!("native programs need gfx11 or gfx12, the host is {gfx:?}"));
        }
        let bridge = aco::bridge().map_err(|e| format!("ACO bridge: {e}"))?;
        bridge.self_test(gfx).map_err(|e| format!("ACO bridge self-test: {e}"))?;
        let vm = Arc::new(if standalone {
            VmManager::new_standalone(dev.clone(), files, guest)?
        } else {
            VmManager::new(dev.clone(), files, guest)?
        });
        let rings = dev.info.compute_rings.max(1);
        let mut engines = vec![Engine::Gfx];
        engines.extend((0..COMPUTE_LANES as u32).map(|i| Engine::Compute { ring: i % rings }));
        let index_vm = Arc::downgrade(&vm);
        let label_vm = vm.clone();
        let queues = Queues::new(&dev, vm, &engines)?;
        let sink = Arc::new(SinkAdapter { lanes: RwLock::new(vec![QueueId(0)]), sink: RwLock::new(None) });
        queues.set_sink(sink.clone());
        let reader = host.clone();
        queues.set_guest_reader(Arc::new(move |va| reader.read_u32(va)));
        // (Rig R1: what a stalled IB's labels hold at the dump, and their pages' VM state.)
        crate::watchdog::set_index_probe(Box::new(move |va, len| index_vm.upgrade()?.try_gpu_live(va, len)));
        let label_host = host.clone();
        crate::watchdog::set_label_reader(Box::new(move |va| {
            let value = label_host.read_u32(va).map_or("unreadable".to_string(), |v| format!("{v:#010x}"));
            let page = va & !0xfff;
            format!("memory {value}; native VM page {page:#x}: gpu_live {}, unaliased {}, unbacked {:x?}",
                label_vm.gpu_live(page, 0x1000), label_vm.unaliased(va, 4), label_vm.unbacked_in(page, 0x1000))
        }));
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
            skipped: Skipped::default(),
            table: Mutex::default(),
            seen_pages: Mutex::default(),
            seen_tokens: Mutex::default(),
            graphics: draw::Gfx::default(),
            cp_predicates: Mutex::new([cp::Predicate::Off; MAX_QUEUES]),
            submitted_labels: Mutex::default(),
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

    /// The whole process runs on this backend (no Vulkan guest work): guest memory and images
    /// are native-owned, so guest image layouts pass through unchanged (`rdna::reenc::set_native_owned`).
    pub fn set_standalone(&self) {
        rdna::reenc::set_native_owned(true);
    }

    /// A mapping made before the backend existed (the runtime's snapshot at selection).
    pub fn map_existing(&self, start: u64, size: u64, backing: Backing, offset: u64) {
        let started = Instant::now();
        self.queues.vm().mapped(start, size, Some((section(backing), offset)), || sync::TicketSet::EMPTY);
        time("VM: initial map", started.elapsed());
    }

    fn submitted(&self) -> sync::TicketSet {
        self.queues.submitted()
    }

    /// The host program for the dispatch, placed in executable memory.
    fn program(&self, code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8, user: &[u32], before_read: &mut Option<&mut DescriptorRead<'_>>, saved: &mut Option<DispatchInputs>) -> Result<(Arc<Placed>, u64), String> {
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = ComputeLaunch { code_base, rsrc1, rsrc2, wave, host };
        let t0 = Instant::now();
        table_recipes::watch(&self.host);
        let info = plan_for(&self.code, self.host.as_ref(), launch);
        time("program: plan", t0.elapsed());
        let info = info?;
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
        let t0 = Instant::now();
        let snap = descriptor_snapshot(self.host.as_ref(), resources, info.scalar_loads.as_deref(), user, code_base, before_read);
        time("program: snapshot", t0.elapsed());
        let (descriptors, source_reads, scalar_reads) = snap?;
        let t_rest = Instant::now();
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
        let DispatchInputs { buffers, samplers, images, descriptors, .. } =
            &*saved.insert(DispatchInputs::decode(info.clone(), descriptors)?);
        // A view whose bytes are newest in a written native shadow reads that shadow (the image
        // table path), before any cached in-place program is reused.
        if let Some(i) = images.iter().position(|w| w.as_ref().is_some_and(|w| reenc::shadowed(reenc::tsharp_base(w)))) {
            let bases = images.iter().flatten().map(|w| reenc::tsharp_base(w)).filter(|&b| reenc::shadowed(b)).collect();
            SHADOWED_BASES.with(|s| *s.borrow_mut() = bases);
            return Err(format!("T# {i} requires a nontrivial host image layout (shadowed by a written native shadow)"));
        }
        if host == NativeGfx::Gfx11 && reenc::native_owned() {
            // Hang guard D4 (R2 20:04): a passed-through T# touches its whole host-computed extent;
            // it joins the node's reads, which the standalone loop checks against the live VM.
            let extents = texture_extents(images).map_err(|(i, why)| format!("T# {i} extent: {why} (hang guard)"))?;
            if let Some(reads) = &mut access.reads {
                reads.extend(extents);
            }
        }
        let snapshot = DescriptorSnapshots { buffers, samplers, images, ..Default::default() };
        time("program: access+extents", t_rest.elapsed());
        let t_class = Instant::now();
        let class = reenc::descriptor_class(plan, &snapshot).map_err(|e| e.0);
        time("program: class", t_class.elapsed());
        let elapsed = t_class.elapsed().as_micros() as u64;
        let key = (info.id, class?);
        {
            let mut code = self.code.lock().unwrap();
            code.class_us += elapsed;
            if !self.bypass_descriptor_class && let Some(placed) = code.programs.get(&key).cloned() {
                code.class_hits += 1;
                let (va, vgprs) = placed?;
                if (access.reads.is_none() || access.writes.is_none()) && audit_programs() {
                    audit_unknown_access(&mut code, info.id, resources, descriptors, &info.bounded_buffers, scalar_unknown);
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
            audit_unknown_access(&mut code, info.id, resources, descriptors, &info.bounded_buffers, scalar_unknown);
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
    fn translate(&self, lane: sync::QueueId, list: &WorkList, access: &mut Access, before_read: &mut Option<&mut DescriptorRead<'_>>, waits: &mut Vec<PreparedWait>, refused: &mut native_table::RefusedKeeps) -> Result<Vec<Entry>, String> {
        // Builder::item guarantees strictly increasing indices, including on slices.
        let mut items = list.items().iter().copied().peekable();
        let mut out = Vec::with_capacity(list.work().len());
        let mut ordering_writes = Vec::new();
        // Standalone (no Composite caller): a node the engine cannot run is skipped and counted;
        // its completion item is still reached, so nothing waits on it forever.
        let standalone = before_read.is_none();
        static TRACE_MOVIE: OnceLock<bool> = OnceLock::new();
        let trace_movie = standalone && *TRACE_MOVIE.get_or_init(|| {
            std::env::var("DS_NATIVE_BINK_TRACE").as_deref() == Ok("1")
        });
        let mut movie_depth = 0;
        native_table::PENDING.with(|p| p.borrow_mut().clear());
        draw::refuse_node_rendered();
        depth::refuse_node_depth();
        native_table::start_list_private();
        SHADER_WRITES.with(|w| *w.borrow_mut() = Some(Vec::new()));
        let mut previous_acquire = None;
        let fold = standalone && stream::enabled();
        let mut receipts = list.submitted_waits().iter().peekable();
        for (index, work) in list.work().iter().enumerate() {
            if trace_movie && let Op::Marker(marker) = work.node.op {
                movie_marker(&mut movie_depth, marker, list.body(work));
            }
            if receipts.peek().is_some_and(|(at, _)| *at as usize == index) {
                let &(_, SubmittedWait { queue, seq }) = receipts.next().unwrap();
                let Op::Wait(condition) = work.node.op else { unreachable!("writer receipt on non-wait node") };
                waits.push(PreparedWait { entry: out.len(), condition, writer: Ticket { queue: QueueId(queue), seq } });
            }
            let item = items.next_if(|&(at, _)| at as usize == index).map(|(_, seq)| seq);
            // Register state is already folded by Builder. Only identical acquisitions
            // adjacent in the work stream may share the first barrier. Even a skipped
            // node, an event or a CPU-resolved wait terminates the pair.
            let acquire = if fold && item.is_none() { stream::acquire(list, index) } else { None };
            if acquire.is_some() && previous_acquire == acquire { continue; }
            previous_acquire = None;
            let mark = out.len();
            let keep_start = native_table::PENDING.with(|p| p.borrow().len());
            let spans_mark = (access.reads.as_ref().map(Vec::len), access.writes.as_ref().map(Vec::len));
            let t0 = Instant::now();
            let mut result = self.translate_node(lane, list, index, work, item, access, before_read, &mut out, &mut ordering_writes);
            if standalone {
                let kind = match &work.node.op {
                    Op::Draw(_) => "draw",
                    Op::Dispatch(_) => "dispatch",
                    Op::Memory(Memory::Dma(_)) => "other: DMA",
                    Op::Memory(Memory::Write { .. }) => "other: write",
                    Op::Memory(Memory::Copy { .. }) => "other: copy",
                    Op::Sync(_) => "other: sync",
                    Op::Wait(_) => "other: wait",
                    Op::Release(_) => "other: release",
                    Op::Frame(_) => "other: frame",
                    Op::Marker(_) => "other: marker",
                    Op::Control(_) => "other: control",
                    _ => "other: misc",
                };
                time(if result.is_ok() { kind } else { "skipped node" }, t0.elapsed());
            }
            if standalone && result.is_ok() {
                // Hang guard D4: what the node reads, writes or waits on must be live in the VM.
                let vm = self.queues.vm();
                let new = |v: &Option<Vec<(u64, u64)>>, m: Option<usize>| v.as_ref().map_or(&[][..], |v| &v[m.unwrap_or(v.len()).min(v.len())..]).to_vec();
                let mut spans = new(&access.reads, spans_mark.0);
                spans.extend(new(&access.writes, spans_mark.1));
                spans.extend(out[mark..].iter().filter_map(|e| item_span(&e.item)));
                if let Some((a, n)) = outside_vm(&spans, |a, n| vm.gpu_live(a, n)) {
                    for (v, m) in [(&mut access.reads, spans_mark.0), (&mut access.writes, spans_mark.1)] {
                        if let (Some(v), Some(m)) = (v.as_mut(), m) {
                            v.truncate(m);
                        }
                    }
                    result = Err(format!("{:#x}: {a:#x}+{n:#x} is outside the live GPU VM (hang guard)", work.node.source.address));
                }
            }
            if standalone {
                writer_log(work.node.source.address, &result, access.writes.as_ref().map(|w| &w[spans_mark.1.unwrap_or(w.len()).min(w.len())..]));
            }
            if movie_depth != 0 && matches!(work.node.op, Op::Dispatch(_) | Op::Draw(_)) {
                let at = work.node.source.address;
                let outcome = result.as_ref().err().map_or("encoded", String::as_str);
                if let Some((code, _, _, _)) = Self::dispatch_key(list, index) {
                    eprintln!("native BinkGPU lane {} packet {at:#x} CS {code:#x}: {outcome}", lane.0);
                } else {
                    let sh = |i| u64::from(list.register(work.state, Bank::Shader, i));
                    let ps = (sh(8) | (sh(9) & 0xff) << 32) << 8;
                    eprintln!("native BinkGPU lane {} packet {at:#x} PS {ps:#x}: {outcome}", lane.0);
                }
            }
            match &result {
                Ok(()) => self.commit_node_writes(keep_start),
                Err(_) => native_table::refuse_node_writes(keep_start),
            }
            match result {
                Ok(()) => previous_acquire = acquire,
                Err(e) if standalone => {
                    out.truncate(mark);
                    // The VM guard can veto a draw after it has built a
                    // texture table. Retain its BOs but do not renew its age.
                    refused.record(keep_start, native_table::PENDING.with(|p| p.borrow().len()));
                    label_audit::skipped(lane, work.node.source.address, &work.node.op);
                    self.skipped.note(&e);
                    if let Some(seq) = item {
                        out.push(Entry { item_seq: 0, item: Item::Barrier });
                        out.push(Entry { item_seq: seq, item: Item::Notify });
                    }
                }
                Err(e) => return Err(e),
            }
            if standalone && matches!(work.node.op, Op::Frame(Frame::Flip { .. })) {
                self.skipped.flip();
                self.table_flip();
                self.dump_private_targets(self.skipped.flips.load(Ordering::Relaxed));
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_node(&self, lane: sync::QueueId, list: &WorkList, index: usize, work: &guest_gpu::worklist::Work, item: Option<u64>, access: &mut Access, before_read: &mut Option<&mut DescriptorRead<'_>>, out: &mut Vec<Entry>, ordering_writes: &mut Vec<(u64, u64)>) -> Result<(), String> {
        {
            let at = work.node.source.address;
            let first = out.len();
            if before_read.is_none() && self.append_cp(lane, list, work, item, out)? {
                for entry in &out[first..] {
                    let (read, write) = entry.item.cp_access();
                    if let Some((va, bytes)) = write {
                        let value = if let Item::DmaFill { value, .. } = &entry.item { Some(*value) } else { None };
                        self.log_dumped_fill(work.node.source.address, &entry.item);
                        self.gfx12_depth_written(va, bytes, value);
                    }
                    if let Some(reads) = &mut access.reads {
                        reads.extend(read);
                    }
                    if let Some(writes) = &mut access.writes {
                        writes.extend(write);
                    }
                }
                return Ok(());
            }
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
                    self.release(out, r, item, at)?;
                    if before_read.is_some() && r.data_kind() != 0 {
                        ordering_writes.push((r.address, if r.data_kind() == 1 { 4 } else { 8 }));
                    }
                }
                Op::Wait(w) => {
                    // A memory wait in a list was either found satisfied on the CPU before the
                    // list was sealed (`walk`), or is satisfied by this list's own label write
                    // (`Host::in_list_waits`): poll on the ring only in that proved case, so a
                    // skipped release can never leave an unbounded poll; else order with a barrier.
                    if !w.at.compares_memory() {
                        return Err(format!("{at:#x}: register wait"));
                    }
                    narrow(w.at.wide, w.test.reference, w.test.mask).ok_or_else(|| format!("{at:#x}: 64-bit wait beyond the low dword"))?;
                    cmp(w.test.function).ok_or_else(|| format!("{at:#x}: wait function {}", w.test.function))?;
                    out.push(entry(cp::in_list_label(out, w, lane).unwrap_or(Item::CpBarrier { instruction: false })));
                }
                Op::Memory(Memory::Write { destination: 1 | 2 | 5, fixed_address: false, address, .. }) => {
                    let body = list.body(work);
                    if before_read.is_some() {
                        ordering_writes.push((address, 4 * body.len() as u64));
                    }
                    out.push(entry(Item::WriteData { va: address, data: body.to_vec() }));
                }
                Op::Dispatch(d @ (GuestDispatch::Direct { .. } | GuestDispatch::Indirect { .. })) => {
                    // A direct dispatch of no groups runs nothing: no program, no table, no packet
                    // (REUSE-MAP S44; the list's own completion stays where it was).
                    if let GuestDispatch::Direct { groups, .. } = d {
                        if groups.contains(&0) {
                            time("dispatch: zero groups", Duration::ZERO);
                            return Ok(());
                        }
                    }
                    let r = |i: usize| list.register(work.state, Bank::Shader, i);
                    // Code every GFX12 preparation refuses (its scalar buffer offsets), known from
                    // its analysed plan on the current words: refused before any descriptor
                    // snapshot, shadow or table work (CODEX 04:15 rows 1, 4 and 7).
                    if let Some(pc) = self.scalar_offset_veto(list, index) {
                        time("dispatch: scalar offset veto", Duration::ZERO);
                        let code = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
                        return Err(format!("{:#x}: compute program {code:#x}: {pc:#x}: guest scalar buffer layout is unproved (unaligned or register offset)", work.node.source.address));
                    }
                    // (Programs the image table took after an in-place refusal go to it first:
                    // its table places in-place views itself. Refused there, the usual order.)
                    let table_key = ((r(sh::PGM_LO) as u64) | (r(sh::PGM_LO + 1) as u64 & 0xff) << 32, r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
                    if before_read.is_none() && TABLE_FIRST.lock().unwrap().as_ref().is_some_and(|set| set.contains(&table_key)) {
                        let t0 = Instant::now();
                        let item = self.table_dispatch(list, index, &writes_so_far(out), None);
                        time(if item.is_ok() { "dispatch: image table first" } else { "dispatch: image table first refused" }, t0.elapsed());
                        match item {
                            Ok((item, table_access, writes)) => {
                                access.add(&table_access);
                                note_shader_writes(writes.as_deref());
                                for &(va, bytes) in writes.iter().flatten() {
                                    self.gfx12_depth_written(va, bytes, None);
                                }
                                out.push(entry(item));
                                self.dispatches.fetch_add(1, Ordering::Relaxed);
                                return Ok(());
                            }
                            Err(_) => {
                                if let Some(set) = TABLE_FIRST.lock().unwrap().as_mut() {
                                    set.remove(&table_key);
                                }
                            }
                        }
                    }
                    let mut sources = Vec::new();
                    let (p, rsrc1, rsrc2, wave, user, id) = if let Some(classify) = before_read.as_mut() {
                        let mut check = |va, size| {
                            descriptor_source_disjoint(va, size, access.writes.as_deref(), ordering_writes)?;
                            classify(va, size)?;
                            sources.push((va, size));
                            Ok(())
                        };
                        self.dispatch_program(list, index, &mut Some(&mut check))?
                    } else {
                        let t0 = Instant::now();
                        let mut inputs = None;
                        let first = self.dispatch_program_with_inputs(list, index, &mut None, &mut inputs);
                        time(if first.is_ok() { "dispatch: program" } else { "dispatch: program refused" }, t0.elapsed());
                        match first {
                            Ok(p) => p,
                            // Standalone: an image view the host cannot use in place goes
                            // through a native shadow and the host image table.
                            Err(e) if e.contains("T#") || e.contains("image") => {
                                let t0 = Instant::now();
                                let retry = if e.contains("shadowed by a written native shadow") {
                                    inputs.as_ref().and_then(RetryKey::from_inputs)
                                } else { None };
                                let item = self.table_dispatch(list, index, &writes_so_far(out), inputs);
                                time(if item.is_ok() { "dispatch: image table" } else { "dispatch: image table refused" }, t0.elapsed());
                                match item {
                                    Ok((item, table_access, writes)) => {
                                        let mut first = TABLE_FIRST.lock().unwrap();
                                        let first = first.get_or_insert_with(Default::default);
                                        if first.len() < 65536 {
                                            first.insert(table_key);
                                        }
                                        access.add(&table_access);
                                        note_shader_writes(writes.as_deref());
                                        for &(va, bytes) in writes.iter().flatten() {
                                            self.gfx12_depth_written(va, bytes, None);
                                        }
                                        out.push(entry(item));
                                        self.dispatches.fetch_add(1, Ordering::Relaxed);
                                        return Ok(());
                                    }
                                    // Both GFX12 lowering paths use the same scalar-offset proof.
                                    // A write-back can change image bytes, but cannot change the
                                    // scalar instructions that failed that proof.
                                    Err(t) if self.gfx.is_gfx12()
                                        && t.ends_with("guest scalar buffer layout is unproved (unaligned or register offset)") =>
                                    {
                                        return Err(format!("{e}; image table: {t}"));
                                    }
                                    // Only a written shadow kept it off the in-place path, and the
                                    // table cannot take it: that shadow's writers finish and it goes
                                    // back to the guest's bytes; then the in-place program reads them.
                                    // The in-place program would refuse its scalar offsets after the
                                    // write-back too (code only, checked on the current words):
                                    // no flush and retry for it (CODEX 04:15, 4.1 ms a movie flip).
                                    Err(t) if e.contains("shadowed by a written native shadow")
                                        && let Some(pc) = self.scalar_offset_veto(list, index) =>
                                    {
                                        SHADOWED_BASES.with(|s| s.borrow_mut().clear());
                                        time("dispatch: scalar offset veto before write-back", Duration::ZERO);
                                        return Err(format!("{e}; image table: {t}; in place: {pc:#x}: guest scalar buffer layout is unproved (unaligned or register offset)"));
                                    }
                                    // (Nor for a program the retry has refused every time so far.)
                                    Err(t) if e.contains("shadowed by a written native shadow")
                                        && retry.as_ref().is_some_and(|key| !self.code.lock().unwrap().retries.worth_a_flush(key)) =>
                                    {
                                        SHADOWED_BASES.with(|s| s.borrow_mut().clear());
                                        time("dispatch: in place refused before write-back", Duration::ZERO);
                                        return Err(format!("{e}; image table: {t}; in place: refused after each earlier write-back"));
                                    }
                                    Err(t) if e.contains("shadowed by a written native shadow") => {
                                        let t0 = Instant::now();
                                        let bases = SHADOWED_BASES.with(|s| std::mem::take(&mut *s.borrow_mut()));
                                        let published = self.table_flush_shadowed(&bases);
                                        let mut refreshed = None;
                                        let again = self.dispatch_program_with_inputs(list, index, &mut None, &mut refreshed);
                                        time(if again.is_ok() { "dispatch: in place after write-back" } else { "dispatch: in place after write-back refused" }, t0.elapsed());
                                        // A provisional snapshot cannot prove an in-place
                                        // refusal. Require the same launch and descriptor words
                                        // after publication and a layout that can never work
                                        // in place, even if its ownership or backing changes.
                                        if let Some(key) = retry {
                                            let stable = published && again.is_err() && refreshed.as_ref().is_some_and(|fresh| {
                                                RetryKey::from_inputs(fresh).as_ref() == Some(&key)
                                                    && fresh.info.plan.as_ref().is_ok_and(|p| p.impossible_image_layout(&fresh.images))
                                                    && fresh.images.iter().flatten().all(|w| !reenc::shadowed(reenc::tsharp_base(w)))
                                            });
                                            self.code.lock().unwrap().retries.note(key, published, again.is_ok(), stable);
                                        }
                                        again.map_err(|again| format!("{e}; image table: {t}; after write-back: {again}"))?
                                    }
                                    Err(t) => return Err(format!("{e}; image table: {t}")),
                                }
                            }
                            Err(e) => return Err(e),
                        }
                    };
                    for (va, size) in sources {
                        descriptor_source_disjoint(va, size, p.access.writes.as_deref(), &[])?;
                    }
                    access.add(&p.access);
                    let before = writes_so_far(out);
                    let writes = Self::dispatch_key(list, index).and_then(|key| {
                        let info = self.code.lock().unwrap().same_plan(&key, id)?;
                        let plan = info.plan.as_ref().ok()?;
                        launch_writes(&plan.resources().resources, info.stray_writes, &info.bounded_buffers, &info.indexed_buffers, &user, key.0, None,
                            &mut |va| self.settled_word(va, &before))
                    });
                    note_shader_writes(writes.as_deref());
                    for &(va, bytes) in writes.iter().flatten() {
                        self.gfx12_depth_written(va, bytes, None);
                    }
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
                    if let Some(key) = Self::dispatch_key(list, index) {
                        note_host_code(d.code_va, key.0, "in-place");
                    }
                    out.push(entry(match args {
                        None => Item::Dispatch(d),
                        Some(args) => Item::DispatchIndirect { d, args },
                    }));
                    self.dispatches.fetch_add(1, Ordering::Relaxed);
                }
                Op::Draw(d) if before_read.is_none() => {
                    let (item, writes) = self.draw(list, work, d, lane)?;
                    access.add(&writes);
                    // A GFX12 draw binds colour targets only, all in its ranges, and refuses stages
                    // that store. Others also write depth, stencil and metadata: unknown.
                    let known = writes.writes.as_deref().filter(|_| self.gfx.is_gfx12());
                    if known.is_none() {
                        time("writes unknown: draw", Duration::ZERO);
                    }
                    note_shader_writes(known);
                    out.push(entry(item));
                }
                op => return Err(format!("{at:#x}: {}{}", unsupported(&op), packet_name(&op, work.node.opcode()))),
            }
        }
        Ok(())
    }

    /// The guest dword at `va`, if the GPU will read the same for the node being translated: no
    /// list still running may write it, nor this list before the node (`before`), no written
    /// shadow holds a newer one, and no other address reaches it. All of that is tested before the
    /// read: a writer that finished in between would leave the old word with nothing pending.
    fn settled_word(&self, va: u64, before: &Option<Vec<(u64, u64)>>) -> Option<u32> {
        // A V# can require four adjacent words. Reuse only the VM's uniqueness
        // proof, never a descriptor value or a pending-writer result.
        // (One lookup of the word's page, not a scan of every VM interval: 899 → 37 ms a flip in a
        // level. `DS_NATIVE_DIAG_OFF=descriptor-pages` goes back to the scan.)
        let end = va.checked_add(4)?;
        settled(va, before, || {
            let unique = if crate::watchdog::diag_off("descriptor-pages") {
                self.queues.vm().unaliased(va, 4)
            } else {
                self.queues.vm().unique_load_source(va, 4)
            };
            unique && !rdna::reenc::shadowed_overlap(va, end)
        },
            &|| self.pending_command_writer(GuestRange { start: va, size: 4 }).is_some(), &|| self.host.read_u32(va))
    }

    /// The placed program of dispatch `index` of `list` and its launch registers.
    fn dispatch_program(&self, list: &WorkList, index: usize, before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<(Arc<Placed>, u32, u32, u8, Vec<u32>, u64), String> {
        self.dispatch_program_with_inputs(list, index, before_read, &mut None)
    }

    fn dispatch_program_with_inputs(&self, list: &WorkList, index: usize, before_read: &mut Option<&mut DescriptorRead<'_>>, saved: &mut Option<DispatchInputs>) -> Result<(Arc<Placed>, u32, u32, u8, Vec<u32>, u64), String> {
        let work = &list.work()[index];
        let at = work.node.source.address;
        let (Op::Dispatch(GuestDispatch::Direct { initiator, .. }) | Op::Dispatch(GuestDispatch::Indirect { initiator, .. })) = work.node.op else { return Err(format!("{at:#x}: not a dispatch")) };
        let r = |i: usize| list.register(work.state, Bank::Shader, i);
        let code_base = (r(sh::PGM_LO) as u64) << 8 | (r(sh::PGM_LO + 1) as u64 & 0xff) << 40;
        let (rsrc1, rsrc2) = (r(sh::PGM_RSRC1), r(sh::PGM_RSRC2));
        if rsrc2 & 1 != 0 {
            return Err(format!("{at:#x}: compute program {code_base:#x} uses scratch"));
        }
        if crate::watchdog::diag_off("dispatches") {
            return Err(format!("{at:#x}: refused by DS_NATIVE_DIAG_OFF"));
        }
        // DIAGNOSTIC (rig crash split, not for production): DS_ARCH_DIAG_REFUSE=0x30892a100,...
        // refuses dispatches of the named guest compute programs.
        static REFUSE: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        if REFUSE.get_or_init(|| std::env::var("DS_ARCH_DIAG_REFUSE").unwrap_or_default().split(',')
            .filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()).contains(&code_base)
        {
            return Err(format!("{at:#x}: compute program {code_base:#x} refused by DS_ARCH_DIAG_REFUSE"));
        }
        let wave = if initiator & 0x8000 != 0 { 32 } else { 64 };
        let n_user = ((rsrc2 >> 1) & 31) as usize;
        let user: Vec<u32> = (0..n_user).map(|i| r(sh::USER_DATA_0 + i)).collect();
        let (p, id) = self.program(code_base, rsrc1, rsrc2, wave, &user, before_read, saved).map_err(|e| format!("{at:#x}: compute program {code_base:#x}: {e}"))?;
        Ok((p, rsrc1, rsrc2, wave, user, id))
    }

    /// The guest launch registers of dispatch `index`, for diagnostics. The
    /// exact current code identity is returned by `admit_dispatch_identity`.
    /// `ComputePlan::gfx12_scalar_offset_veto` of dispatch `index`'s analysed program, when its
    /// plan is cached and its words are the current code at its address.
    fn scalar_offset_veto(&self, list: &WorkList, index: usize) -> Option<u32> {
        let key = Self::dispatch_key(list, index)?;
        let (pc, words) = {
            let code = self.code.lock().unwrap();
            let info = code.plans.get(&key)?;
            (info.scalar_veto?, info.words.clone())
        };
        self.host.program_matches(key.0, &words).then_some(pc)
    }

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
        let result = self.try_submit_after_inner(q, list, before, after, &mut None, None)?;
        Ok(result.unwrap_or_else(|error| self.refuse(&format!("native submit failed: {error:?}"))))
    }

    /// Composite submission: classify the descriptor sources again before the final snapshot.
    /// The caller excludes mapping/writer changes during the reads and through the submission.
    /// The outer error precedes publication; the inner error requires terminal handling.
    pub fn try_submit_after_with_descriptor_reads(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], before_read: &mut DescriptorRead<'_>) -> Result<Result<Ticket, QueueError>, String> {
        self.try_submit_after_inner(q, list, before, after, &mut Some(before_read), None)
    }

    fn try_submit_after_inner(&self, q: QueueId, list: &WorkList, before: &mut dyn FnMut(&Access) -> Result<(), String>, after: &[(u32, u64)], before_read: &mut Option<&mut DescriptorRead<'_>>, cpu_wait: Option<&mut CpuWait<'_>>) -> Result<Result<Ticket, QueueError>, String> {
        let mut detail = (q.0 == 0 && SUBMIT_DETAIL.get() == Some(&true)).then(SubmitDetail::start);
        let lane = self.lane(q);
        let mut access = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        let mut waits = Vec::new();
        let mut refused = native_table::RefusedKeeps::default();
        let entries = self.translate(lane, list, &mut access, before_read, &mut waits, &mut refused)?;
        if let Some(d) = &mut detail { d.lap("gfx: translate"); }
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
        // (Known GPU writes, ordered against the native shadows of those bytes.)
        // (CP destinations and sources stay known when a shader's are not: CODEXDEV 01:50.)
        // (A private colour target's span is ordered, not written into the guest's bytes. Only
        // the shader writes are filtered: a CP write of the same span is real, CODEX 07:54.)
        let mut known_writes = Self::list_raw_writes(access.writes.as_deref().unwrap_or(&[]));
        known_writes.extend(entries.iter().filter_map(|entry| entry.item.cp_access().1));
        self.table_before_writes(&known_writes);
        if let Some(d) = &mut detail { d.lap("gfx: before writes"); }
        // (Known GPU reads of bytes a dirty shadow holds newer read them after its write-back.)
        let reads: Vec<(u64, u64)> = access.reads.as_deref().unwrap_or(&[]).iter().copied()
            .chain(entries.iter().filter_map(|entry| entry.item.cp_access().0))
            .map(|(va, n)| (va, va.saturating_add(n))).collect();
        self.table_make_current_all(&reads);
        if let Some(d) = &mut detail { d.lap("gfx: make current"); }
        // (For later command reads: what this list's shaders may write.)
        let shader_writes = SHADER_WRITES.with(|w| w.borrow_mut().take());
        if entries.iter().any(|e| matches!(e.item, Item::Raw(_) | Item::Dispatch(_) | Item::DispatchIndirect { .. })) {
            time(if shader_writes.is_some() { "list: shader writes known" } else { "list: shader writes unknown" }, Duration::ZERO);
        }
        let cache = crate::pm4::CacheInvalidate::CONSERVATIVE;
        let result = if before_read.is_some() {
            if !waits.is_empty() {
                return Err("native submitted-writer receipt requires the standalone backend".into());
            }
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
            let t0 = Instant::now();
            // A genuinely empty translation needs only prior lane completion.
            // Keep the common list accounting and table retirement below. Do
            // not record a duplicate sequence in the label writer history.
            let prior = if empty_translation(&entries, &waits, after, list.items(), &access, shader_writes.as_deref())
                && native_table::PENDING.with(|p| p.borrow().is_empty())
            {
                self.queues.previous_submission(lane)
            } else {
                None
            };
            let result = if let Some(ticket) = prior {
                time("submit: reused empty", t0.elapsed());
                Ok(ticket)
            } else {
                self.submit_with_label_dependencies(q, lane, &entries, &waits, shader_writes, cache, after, cpu_wait)
            };
            let elapsed = t0.elapsed();
            time("queue submit", elapsed);
            if let Some(kind) = light_submit(&entries, &waits, after) {
                time(kind, elapsed);
            }
            result
        };
        if let Some(d) = &mut detail { d.lap("gfx: issue"); }
        self.lists.fetch_add(1, Ordering::Relaxed);
        self.table_submitted(result.as_ref().ok().copied(), &refused);
        if let Some(d) = &mut detail { d.lap("gfx: table submitted"); }
        Ok(result.map(|ticket| Ticket { queue: q, seq: ticket.seq }))
    }

    fn submit_with_label_dependencies(
        &self, q: QueueId, lane: sync::QueueId, entries: &[Entry], waits: &[PreparedWait], shader_writes: Option<Vec<(u64, u64)>>,
        cache: crate::pm4::CacheInvalidate, after: &[(u32, u64)], mut cpu_wait: Option<&mut CpuWait<'_>>,
    ) -> Result<sync::Ticket, QueueError> {
        let mut start = 0;
        let mut last = sync::Ticket { queue: lane, seq: 0 };
        let mut dependencies = after.to_vec();
        let lock_start = Instant::now();
        let mut labels = self.submitted_labels.lock().unwrap();
        let held_up = lock_start.elapsed();
        if held_up.as_micros() >= 10 { time("submit: label lock >=10us", held_up); }
        for wait in waits {
            if labels.valid(q, &wait.condition, wait.writer) {
                let writer = self.ticket(wait.writer).ok_or_else(|| QueueError::Submit("native label writer queue disappeared".into()))?;
                let (syncobj, point) = self.queues.submitted_dependency(writer).map_err(QueueError::Submit)?;
                match dependencies.iter_mut().find(|(handle, _)| *handle == syncobj) {
                    Some((_, existing)) => *existing = (*existing).max(point),
                    None => dependencies.push((syncobj, point)),
                }
                continue;
            }
            if start < wait.entry || !dependencies.is_empty() {
                last = self.submit_label_batch(q, lane, &entries[start..wait.entry], shader_writes.clone(), cache, &dependencies, &mut labels)?;
                dependencies.clear();
            }
            // This is the original CPU seal boundary. Release the proof lock so another
            // front end or a host memory write can satisfy the comparison while we wait.
            drop(labels);
            let cpu_wait = cpu_wait.as_deref_mut().ok_or_else(|| QueueError::Submit("stale label receipt needs the guest CPU wait path".into()))?;
            if !cpu_wait(&wait.condition) {
                return Ok(last);
            }
            start = wait.entry;
            labels = self.submitted_labels.lock().unwrap();
        }
        self.submit_label_batch(q, lane, &entries[start..], shader_writes, cache, &dependencies, &mut labels)
    }

    fn submit_label_batch(
        &self, q: QueueId, lane: sync::QueueId, entries: &[Entry], shader_writes: Option<Vec<(u64, u64)>>, cache: crate::pm4::CacheInvalidate,
        dependencies: &[(u32, u64)], labels: &mut submitted_wait::SubmittedLabels,
    ) -> Result<sync::Ticket, QueueError> {
        let completed = self.queues.completed();
        let result = self.queues.submit_after(lane, entries, cache, dependencies);
        match result {
            Ok(ticket) => {
                label_audit::submitted(ticket, entries);
                labels.record(q, ticket, completed, submitted_wait::writes(entries), shader_writes);
            }
            Err(_) => labels.submit_failed(),
        }
        result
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

/// The ranges written buffers cover, from their V#s (base, stride, records); None when anything
/// written is not a buffer with a known V#, or a range is empty or implausible.
/// The scalar payload ranges must be known from every executed memory
/// instruction, not just from descriptor source dwords. Unsupported SMEM
/// (including scalar stores) leaves the raw read set unknown, refusing the
/// whole native dispatch. The cached values are address expressions only.
fn scalar_read_uses(plan: &rdna::analysis::Plan, code: &[rdna::Inst]) -> Option<Vec<ScalarLoad>> {
    code.iter().filter(|instruction| instruction.enc == rdna::Enc::Smem)
        .map(|instruction| plain_scalar_load(instruction, plan).ok().cloned()).collect()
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


/// Static proof, once per exact code plan. Only unindexed plain vector
/// buffer loads/stores are qualified; any other instruction using a V#
/// makes that resource unproved, even if its other uses were bounded.
fn bounded_buffer_uses(plan: &rdna::analysis::Plan, code: &[rdna::Inst]) -> Vec<bool> {
    let mut bounded = vec![None; plan.resources.len()];
    for instruction in code {
        let Some(&(index, _)) = plan.inst_res.get(&instruction.pc) else { continue; };
        if plan.resources.get(index).is_none_or(|r| r.kind != ResKind::Buffer) { continue; }
        // Any vector buffer access without an index: raw mode 3 drops one whose offset, SOFFSET
        // and payload pass NUM_RECORDS, typed, atomic or plain alike (rdna::emu
        // `plain_vector_oob`, probed on gfx1011 and gfx1036).
        let plain = matches!(instruction.enc, rdna::Enc::Mubuf | rdna::Enc::Mtbuf) && !instruction.buf_idxen();
        bounded[index] = Some(bounded[index].unwrap_or(true) && plain);
    }
    bounded.into_iter().map(|proof| proof.unwrap_or(false)).collect()
}

/// A conservative raw extent or the reason that it cannot be declared from this snapshot.
fn resource_extent(r: &rdna::analysis::Resource, d: Option<&[u32]>, bounded_buffer: bool) -> Result<(u64, u64), &'static str> {
    match (r.kind, d) {
        (ResKind::Buffer, _) if r.runtime || r.open || r.picked => Err("buffer resource is dynamic or open"),
        (ResKind::Buffer, Some(&[w0, w1, w2, w3])) => {
            if !bounded_buffer { return Err("buffer instruction addressing is unproved"); }
            if w1 & (3 << 30) != 0 || w3 & ((1 << 23) | (3 << 30)) != 0 { return Err("buffer swizzle, ADD_TID or type is unproved"); }
            if (w1 >> 16) & 0x3fff != 0 { return Err("buffer stride is unproved"); }
            if (w3 >> 28) & 3 != 3 { return Err("buffer OOB mode is unproved"); }
            if (w3 >> 12) & 0x7f == 0 { return Err("buffer format is unproved"); }
            // AMD RDNA3/RDNA4 ISA guides §9.4.1, tables 46/56: raw mode 3
            // subtracts SGPR_offset from NUM_RECORDS and checks the payload
            // (per component for untyped multi-dword memory operations).
            // No indexed/stride or swizzled addressing.
            let base = w0 as u64 | ((w1 & 0xffff) as u64) << 32;
            let bytes = w2 as u64;
            if base == 0 { return Err("buffer base is null"); }
            if bytes == 0 { return Err("buffer extent is zero"); }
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

/// DS_NATIVE_WRITER_LOG=0x<va>: name each node whose known writes cover `va`, and each
/// skipped node (whose writes are unknown) in the same flip, to find who should write a surface.
fn writer_log(at: u64, result: &Result<(), String>, writes: Option<&[(u64, u64)]>) {
    static TARGET: OnceLock<Option<u64>> = OnceLock::new();
    let Some(va) = *TARGET.get_or_init(|| std::env::var("DS_NATIVE_WRITER_LOG").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) else { return };
    static SEEN: OnceLock<Mutex<std::collections::HashSet<(u64, bool)>>> = OnceLock::new();
    let covers = writes.map(|w| w.iter().any(|&(a, n)| a <= va && va < a + n));
    let line = match (result, covers) {
        (Ok(()), Some(true)) => format!("native writer of {va:#x}: {at:#x} (emitted)"),
        (Ok(()), None) => format!("native writer of {va:#x}?: {at:#x} (emitted, writes unknown)"),
        (Err(e), _) => format!("native writer of {va:#x}?: {at:#x} skipped: {}", e.chars().take(200).collect::<String>()),
        _ => return,
    };
    if SEEN.get_or_init(Default::default).lock().unwrap().insert((at, result.is_ok())) {
        eprintln!("{line}");
    }
}

/// Count candidates separately from work that carries ordering dependencies.
/// The elapsed times are subsets of "queue submit". Barriers still execute.
// The next IB still begins with its own conservative acquire. Never
// discard an explicit barrier, a dependency or an unknown access set.
fn empty_translation(
    entries: &[Entry], waits: &[PreparedWait], after: &[(u32, u64)], items: &[(u32, u64)],
    access: &Access, shaders: Option<&[(u64, u64)]>,
) -> bool {
    entries.is_empty() && waits.is_empty() && after.is_empty() && items.is_empty()
        && matches!(access.reads.as_deref(), Some([]))
        && matches!(access.writes.as_deref(), Some([]))
        && matches!(shaders, Some([]))
}

fn light_submit(entries: &[Entry], waits: &[PreparedWait], after: &[(u32, u64)]) -> Option<&'static str> {
    if !waits.is_empty() || !after.is_empty() { return None; }
    if entries.is_empty() { return Some("submit: empty"); }
    entries.iter().all(|e| matches!(e.item, Item::Barrier | Item::CpBarrier { .. } | Item::PfpSyncMe))
        .then_some("submit: barriers only")
}

/// Per resource, whether every use of the buffer is a vector access with a constant SOFFSET,
/// which is added outside the bounds check: in a buffer of records (`record_extent`: OOB_SELECT 0)
/// the index (0 without IDXEN) and the payload's end within STRIDE are checked, so the records'
/// bytes are then all it reaches.
fn indexed_buffer_uses(plan: &rdna::analysis::Plan, code: &[rdna::Inst]) -> Vec<bool> {
    let mut indexed = vec![None; plan.resources.len()];
    for i in code {
        let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(all) = indexed.get_mut(r) else { continue };
        // (Inline constants 0..=64, and the null register, which reads as 0.)
        let offset = i.buf_soffset();
        // (Without IDXEN the index is 0: OOB_SELECT 0 still drops a payload past STRIDE, rdna::emu
        // `plain_vector_oob`, probed on gfx1011 and gfx1036.)
        let ok = matches!(i.enc, rdna::Enc::Mubuf | rdna::Enc::Mtbuf)
            && ((128..=192).contains(&offset) || offset == rdna::OP_NULL);
        *all = Some(all.unwrap_or(true) && ok);
    }
    indexed.into_iter().map(|all| all.unwrap_or(false)).collect()
}

/// The bytes a buffer of records reaches through `indexed_buffer_uses`. OOB_SELECT 0 drops an access
/// whose index is not below NUM_RECORDS or whose payload ends past STRIDE (Mesa ac_descriptors.c;
/// probed on gfx10, `rdna::emu`), so only the constant SOFFSET (at most 64) and a payload (at most
/// 16) can pass the last record.
fn record_extent(d: &[u32]) -> Option<(u64, u64)> {
    let &[w0, w1, records, w3] = d else { return None };
    let stride = u64::from((w1 >> 16) & 0x3fff);
    // Swizzled, ADD_TID, not a buffer, another bounds mode, or no format.
    if w1 >> 30 != 0 || w3 & (1 << 23 | 3 << 30 | 3 << 28) != 0 || (w3 >> 12) & 0x7f == 0 || stride == 0 {
        return None;
    }
    let base = u64::from(w0) | u64::from(w1 & 0xffff) << 32;
    let bytes = stride * u64::from(records) + 64 + 16;
    (base != 0 && base.checked_add(bytes).is_some()).then_some((base, bytes))
}

/// Use the same instruction and descriptor bounds before and after a seal.
/// The caller separately proves where the descriptor words came from.
fn write_extent(
    res: &rdna::analysis::Resource, words: &[u32], bounded: bool, indexed: bool,
) -> Result<(u64, u64), &'static str> {
    resource_extent(res, Some(words), bounded).or_else(|why| {
        if indexed && res.kind == ResKind::Buffer && !res.runtime && !res.open && !res.picked {
            record_extent(words).ok_or(why)
        } else {
            Err(why)
        }
    })
}

/// `settled_word`'s tests, then the read.
fn settled(va: u64, before: &Option<Vec<(u64, u64)>>, own: impl FnOnce() -> bool, pending: &dyn Fn() -> bool, read: &dyn Fn() -> Option<u32>) -> Option<u32> {
    let disjoint = before.as_ref()?.iter().all(|&(a, n)| a >= va.saturating_add(4) || va >= a.saturating_add(n));
    (disjoint && own() && !pending()).then(read).flatten()
}

/// Whether `i` may write memory that no written resource of `plan` stands for: a store or atomic the
/// analysis did not resolve, a scalar store, GDS (append, ordered count), or an unknown instruction.
fn stray_write(plan: &rdna::analysis::Plan, i: &rdna::Inst) -> bool {
    let Some(name) = i.base_name() else { return true };
    if i.enc == rdna::Enc::Ds {
        // (LDS is not guest memory.)
        return rdna::bits(i.w0, 17, 1) != 0 || ["append", "consume", "ordered", "gws"].iter().any(|n| name.contains(n));
    }
    (name.contains("store") || name.contains("atomic"))
        && !plan.inst_res.get(&i.pc).and_then(|&(r, _)| plan.resources.get(r)).is_some_and(|r| r.written || r.atomic)
}

/// The guest ranges a dispatch writes through buffers, for a later command read to be cleared
/// against. The GPU reads a V# in guest memory again, so
/// `read` gives a word only when nothing before the dispatch may still write it (`settled_word`),
/// and the dispatch itself must not write one either. Its written images are the caller's (`images`: their ranges,
/// None when a view's is not known). None: something it writes has no known extent.
fn launch_writes(resources: &[rdna::analysis::Resource], stray: bool, bounded: &[bool], indexed: &[bool], user: &[u32], base: u64, images: Option<Vec<(u64, u64)>>, read: &mut dyn FnMut(u64) -> Option<u32>) -> Option<Vec<(u64, u64)>> {
    // Capture the proof separately from descriptor translation on either path.
    struct ProofTimer(Instant);
    impl Drop for ProofTimer {
        fn drop(&mut self) { step("dispatch: launch write proof", self.0.elapsed()); }
    }
    let _timer = (SUBMIT_DETAIL.get() == Some(&true)).then(|| ProofTimer(Instant::now()));
    let unknown = |why: &'static str| {
        time(why, Duration::ZERO);
        None
    };
    if stray {
        return unknown("writes unknown: store without a resource");
    }
    let mut sources: Vec<(u64, u64)> = Vec::new();
    let mut all = Vec::new();
    let mut has_image = false;
    for (i, res) in resources.iter().enumerate().filter(|(_, res)| res.written || res.atomic) {
        match res.kind {
            ResKind::Image => {
                has_image = true;
                continue;
            }
            ResKind::ImageTable => return unknown("writes unknown: image picked from a table"),
            _ => {}
        }
        if res.runtime || res.open || res.picked {
            return unknown("writes unknown: buffer picked at run time");
        }
        let words: Option<Vec<u32>> = res.dwords.iter().map(|p| word(&mut |va| {
            match sources.last_mut() {
                Some((start, bytes)) if *start + *bytes == va => *bytes += 4,
                _ => sources.push((va, 4)),
            }
            read(va)
        }, p, user, base)).collect();
        let Some(words) = words else { return unknown("writes unknown: V# not readable, or a pending list may write it") };
        match write_extent(res, &words, bounded.get(i) == Some(&true), indexed.get(i) == Some(&true)) {
            Ok(range) => all.push(range),
            Err(why) => {
                static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap();
                if seen.len() < 40 && !seen.contains(&base) {
                    seen.push(base);
                    eprintln!("native writes unknown: CS {base:#x} V# {words:08x?} written {} atomic {} formatted {}: {why}", res.written, res.atomic, res.formatted);
                }
                return unknown(why);
            }
        }
    }
    if has_image {
        match images {
            Some(images) => all.extend(images),
            None => return unknown("writes unknown: image bound in place"),
        }
    }
    if sources.iter().any(|&(s, n)| all.iter().any(|&(a, bytes)| a < s + n && s < a.saturating_add(bytes))) {
        return unknown("writes unknown: it may write its own V#");
    }
    Some(all)
}

/// Only immutable launch words may establish non-overlap. A guest-memory
/// descriptor could change between this query and actual list translation.
/// Why the open-list Load proof is not tried (None: it is), first reason first, as the time
/// line it is counted under: the switch, CP items, the length cap, then the first node kind it
/// cannot prove (a draw, a release, a memory node).
fn load_proof_gives_up<'a>(enabled: bool, items: bool, nodes: usize, draws: bool, mut ops: impl Iterator<Item = &'a Op>) -> Option<&'static str> {
    if !enabled {
        return Some("load: proof off");
    }
    if items {
        return Some("load: proof gives up: CP items in the list");
    }
    if nodes > 64 {
        return Some("load: proof gives up: over 64 nodes");
    }
    ops.find_map(|op| match op {
        Op::Draw(_) if !draws => Some("load: proof gives up: a draw in the list"),
        Op::Release(_) => Some("load: proof gives up: a release in the list"),
        Op::Memory(_) => Some("load: proof gives up: a memory node in the list"),
        // (Counter dumps, ZPASS_DONE and SAMPLE_PIPELINESTAT, write guest memory.)
        Op::Sync(guest_gpu::ir::Sync::Event { counters: Some(_), .. }) => Some("load: proof gives up: a counter dump in the list"),
        _ => None,
    })
}

fn load_hazard(res: &rdna::analysis::Resource, bounded: bool, indexed: bool, user: &[u32], code: u64, range: GuestRange) -> bool {
    if !res.written && !res.atomic { return false; }
    if res.runtime || res.open || res.picked { return true; }
    let mut words = [0; 8];
    let Some(d) = words.get_mut(..res.dwords.len()) else { return true };
    for (dst, p) in d.iter_mut().zip(&res.dwords) {
        let Some(value) = word(&mut |_| None, p, user, code) else { return true };
        *dst = value;
    }
    let (base, size) = match res.kind {
        ResKind::Image if d.len() == 8 => {
            let Ok(r) = crate::native_images::GuestTexture::decode(words).gfx11_data_range() else { return true };
            (r.start, r.end - r.start)
        }
        _ => match write_extent(res, d, bounded, indexed) {
            Ok(span) => span,
            Err(_) => return true,
        },
    };
    match (base.checked_add(size), range.start.checked_add(range.size)) {
        (Some(end), Some(limit)) => base < limit && range.start < end,
        _ => true,
    }
}

pub(super) fn access(resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>], bounded_buffers: &[bool]) -> Access {
    let (mut reads, mut writes) = (Some(Vec::new()), Some(Vec::new()));
    for (index, r) in resources.iter().enumerate() {
        if r.kind == ResKind::Sampler { continue; }
        let d = descriptors.get(index).and_then(|d| d.as_deref());
        let extent = resource_extent(r, d, bounded_buffers.get(index).copied().unwrap_or(false)).ok();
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

/// Programs (code, RSRC1, RSRC2) the image table took after an in-place refusal (REUSE-MAP P2).
static TABLE_FIRST: Mutex<Option<HashSet<(u64, u32, u32)>>> = Mutex::new(None);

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
fn descriptor_snapshot(host: &dyn NativeHost, resources: &[rdna::analysis::Resource], scalar_loads: Option<&[ScalarLoad]>, user: &[u32], code_base: u64, before_read: &mut Option<&mut DescriptorRead<'_>>) -> Result<(Vec<Option<Vec<u32>>>, Vec<(u64, u64)>, Option<Vec<(u64, u64)>>), String> {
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
    Ok((descriptors, sources, scalar_reads))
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
        // A dword the shader computes from draw-time dwords (s_or of flags, a select, a load at
        // a computed offset): evaluated here from the same tracked reads.
        Prov::Expr(e) => e.eval(&mut WordEnv { read, user, code_base }),
        _ => None,
    }
}

/// `word`'s sources for an `Expr` evaluation.
struct WordEnv<'r, 'u> {
    read: &'r mut dyn FnMut(u64) -> Option<u32>,
    user: &'u [u32],
    code_base: u64,
}

impl<'a> rdna::analysis::ExprEnv<'a> for WordEnv<'_, '_> {
    fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
        word(self.read, p, self.user, self.code_base)
    }

    fn load(&mut self, q: &'a Ptr, offset: u32) -> Option<u32> {
        let va = ptr(self.read, q, self.user, self.code_base)?.checked_add(u64::from(offset))?;
        (self.read)(va & !3)
    }
}

#[cfg(test)]
mod word_tests {
    use super::*;
    use rdna::analysis::{BinOp, Expr, Shared};

    #[test]
    fn a_computed_descriptor_word_is_evaluated_from_its_sources() {
        // user[0] | (mem[user[2..4] + 8] & 0xff00)
        let mem = Prov::Mem(Ptr::User(2), 8);
        let e = Expr::Bin(BinOp::Or, Shared::new(Expr::Leaf(Prov::User(0))),
            Shared::new(Expr::Bin(BinOp::And, Shared::new(Expr::Leaf(mem)), Shared::new(Expr::Leaf(Prov::Const(0xff00))))));
        let user = [0x11, 0, 0x1000, 0];
        let mut reads = Vec::new();
        let mut read = |va: u64| { reads.push(va); (va == 0x1008).then_some(0xabcd) };
        assert_eq!(word(&mut read, &Prov::Expr(Shared::new(e)), &user, 0), Some(0xab11));
        assert_eq!(reads, vec![0x1008]);
        // An unreadable source leaves the word unresolved.
        let mut none = |_: u64| None;
        assert_eq!(word(&mut none, &Prov::Expr(Shared::new(Expr::Leaf(Prov::Mem(Ptr::User(2), 0)))), &user, 0), None);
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

/// The whole GFX11 data extent of each image descriptor (MEM's `gfx11_data_range`), or the first
/// whose extent cannot be determined.
fn texture_extents(images: &[Option<[u32; 8]>]) -> Result<Vec<(u64, u64)>, (usize, &'static str)> {
    texture_extents_with(images, extent_strict())
}

/// DS_NATIVE_EXTENT_STRICT=1: a T# whose extent MEM's decoder can't determine is skipped.
/// Otherwise only its base page is checked and the T# counted in `EXTENT_UNKNOWN`: the first
/// evo run skipped about 110 nodes a flip on undetermined classes (sparse/auxiliary/swizzle).
fn extent_strict() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS_NATIVE_EXTENT_STRICT").is_ok_and(|v| v == "1"))
}

/// Passed-through T#s whose extent was undetermined (base page checked only).
pub static EXTENT_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn texture_extents_with(images: &[Option<[u32; 8]>], strict: bool) -> Result<Vec<(u64, u64)>, (usize, &'static str)> {
    images.iter().enumerate().filter_map(|(i, d)| d.map(|d| (i, d))).map(|(i, d)| {
        let t = crate::native_images::GuestTexture::decode(d);
        match t.gfx11_data_range() {
            Ok(r) => Ok((r.start, r.end - r.start)),
            Err(why) if strict => Err((i, why)),
            Err(_) => {
                EXTENT_UNKNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok((t.base(), 4096))
            }
        }
    }).collect()
}

/// The guest memory a CP item writes or waits on.
fn item_span(item: &Item) -> Option<(u64, u64)> {
    match item {
        Item::WriteData { va, data } => Some((*va, data.len() as u64 * 4)),
        Item::LabelWrite { va, wide, .. } => Some((*va, if *wide { 8 } else { 4 })),
        Item::LabelWait { va, .. } => Some((*va, 4)),
        Item::Timestamp { va } => Some((*va, 8)),
        _ => None,
    }
}

/// The first span that is not live in the VM (`live`), if any; empty spans are ignored.
fn outside_vm(spans: &[(u64, u64)], live: impl Fn(u64, u64) -> bool) -> Option<(u64, u64)> {
    spans.iter().copied().find(|&(a, n)| n != 0 && !live(a, n))
}

/// For packets nothing models (A24): the opcode or private operation, as a word the skip table keeps
/// (`skip_class` drops numbers and 0x words), so each gets its own row.
fn packet_name(op: &Op, opcode: u32) -> String {
    match op {
        Op::Unmodelled | Op::Unknown { private: None } => format!(" (opcode {opcode:02x}h)"),
        Op::Unknown { private: Some(p) } => format!(" (private operation {p:x}h)"),
        _ => String::new(),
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
    fn ib_clock(&self) -> Option<u64> { self.queues.ib_clock() }

    fn ib_trace(&self, enable: bool) -> Vec<IbSpan> {
        let records = self.queues.ib_trace(enable);
        let lanes = self.lanes.lock().unwrap();
        records.into_iter().filter_map(|(t, begin, end, kind, counts)| {
            let queue = *lanes.get(t.queue.0 as usize)?;
            let detail = counts.map_or_else(|| "packets unknown".to_owned(), |c|
                format!("acq {} gl2 {} partial {} waits {} dispatches {}{}", c.acquires, c.gl2, c.partial, c.waits, c.dispatches,
                    c.first[..c.first.len().min(c.dispatches as usize)].iter().map(|&(code, [x, y, z])| format!(" {}[{x},{y},{z}]", guest_program(code))).collect::<String>()));
            Some(IbSpan { ticket: Ticket { queue, seq: t.seq }, begin, end, kind, detail })
        }).collect()
    }

    fn submit_stream(&'static self, queue: QueueId) -> Option<Box<dyn SubmitStream>> {
        stream::open(self, queue)
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn describe(&self, out: &mut String) {
        use std::fmt::Write;
        let _ = writeln!(out, "GPU backend: native AMD, {}, ACO bridge {}", self.caps.device, self.bridge.build_id);
        let st = self.table.lock().unwrap().stats;
        if st[0] != 0 || st[9] != 0 {
            let _ = writeln!(out, "  image table: {} dispatches; {} hashes {} ms; {} uploads {} ms {} MiB; {} write-backs {} ms; {} tables; {} in-place slots; {} PS table draws",
                st[0], st[1], st[2] / 1000, st[3], st[4] / 1000, st[5] >> 20, st[6], st[7] / 1000, st[8], st[9], self.graphics.table_draws.load(Ordering::Relaxed));
        }
    }

    fn set_sink(&self, sink: Arc<dyn CompletionSink>) {
        *self.sink.sink.write().unwrap() = Some(sink);
    }

    fn prepare(&self, _p: &ProgramRef, _why: Prepare) -> ProgramStatus {
        // A compute program is prepared with its dispatch's descriptors (`program`).
        ProgramStatus::Pending
    }

    fn mapped(&self, ev: &MapEvent<'_>) {
        native_table::mapping_changed();
        let Some((b, off)) = ev.backing else { return };
        let mut labels = self.submitted_labels.lock().unwrap();
        labels.invalidate();
        let started = Instant::now();
        self.queues.vm().mapped(ev.range.start, ev.range.size, Some((section(b), off)), || self.submitted());
        drop(labels);
        time("VM: map", started.elapsed());
    }

    fn unmapping(&self, ev: &UnmapEvent<'_>) {
        native_table::mapping_changed();
        let mut labels = self.submitted_labels.lock().unwrap();
        labels.invalidate();
        let r = ev.mapping.range;
        let started = Instant::now();
        self.queues.vm().unmapping(r.start, r.size, || self.submitted());
        drop(labels);
        time("VM: unmap", started.elapsed());
    }

    fn host_wrote(&self, range: GuestRange) {
        self.submitted_labels.lock().unwrap().host_wrote(range.start, range.size);
        reenc::unmark_host_tiled(range.start, range.size);
        self.table_host_wrote(range.start, range.size);
    }

    fn pinned_backing(&self) -> Vec<(Backing, u64, u64)> {
        crate::vm::kernel::pinned_ranges().into_iter()
            .filter_map(|(section, start, len)| backing_pin(section, start, len))
            .collect()
    }

    fn before_host_access(&self, range: GuestRange) {
        // (R2 00:06 (c): a guest CPU read of bytes a dirty shadow holds newer.)
        self.table_make_current_for_cpu(range.start, range.start.saturating_add(range.size));
    }

    fn fault_memory_status(&self, out: &mut String) {
        self.table_fault_memory_status(out);
    }

    fn host_wrote_pages(&self, pages: &[u64]) {
        // (Guest CPU stores the write watch found: newer than any shadow of those pages.)
        // (Runs of consecutive pages as one range each.)
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        let mut run: Option<(u64, u64)> = None;
        for page in sorted.into_iter().map(|p| p & !4095).chain([u64::MAX]) {
            match run {
                Some((start, end)) if page == end => run = Some((start, end + 4096)),
                _ => {
                    if let Some((start, end)) = run {
                        reenc::unmark_host_tiled(start, end - start);
                        self.table_host_wrote(start, end - start);
                    }
                    run = (page != u64::MAX).then_some((page, page + 4096));
                }
            }
        }
        self.submitted_labels.lock().unwrap().host_wrote_pages(pages);
    }


    fn movie_sample(&self, playing: bool, flip: u64, us: u64) {
        movie::sample(playing, flip, us);
    }

    fn begin_submission(&self, _q: QueueId, _index: u64, _submitted_at: Instant) {
        native_table::end_view_epoch();
    }

    fn cpu_visibility_boundary(&self) { native_table::end_view_epoch(); }

    fn submit(&self, q: QueueId, list: WorkList) -> Ticket {
        self.try_submit(q, &list).unwrap_or_else(|e| self.refuse(&e))
    }

    fn submit_with_waits(&self, q: QueueId, list: WorkList, cpu_wait: &mut CpuWait<'_>) -> Ticket {
        let submit = |list: &WorkList, cpu_wait: &mut CpuWait<'_>| {
            self.try_submit_after_inner(q, list, &mut |_| Ok(()), &[], &mut None, Some(cpu_wait))
                .and_then(|result| result.map_err(|error| format!("native submit failed: {error:?}")))
                .unwrap_or_else(|e| self.refuse(&e))
        };

        // Translation snapshots shader code and descriptors on the CPU. A GPU dependency
        // cannot order those reads, so keep the ordinary CPU seal before such work.
        let last_shader = list.work().iter().rposition(|work| matches!(work.node.op, Op::Draw(_) | Op::Dispatch(_)));
        let mut start = None;
        let mut last = Ticket { queue: q, seq: 0 };
        for &(at, _) in list.submitted_waits().iter().take_while(|(at, _)| last_shader.is_some_and(|i| (*at as usize) < i)) {
            let from = start.unwrap_or(0);
            if from < at {
                let mut prefix = list.slice(from..at);
                if start.is_some() {
                    prefix.first_wait_passed();
                }
                last = submit(&prefix, cpu_wait);
            }
            let Op::Wait(condition) = list.work()[at as usize].node.op else { unreachable!("receipt on non-wait node") };
            if !cpu_wait(&condition) {
                return last;
            }
            start = Some(at);
        }
        if let Some(at) = start {
            let mut suffix = list.slice(at..list.work().len() as u32);
            suffix.first_wait_passed();
            submit(&suffix, cpu_wait)
        } else {
            submit(&list, cpu_wait)
        }
    }

    fn satisfied(&self, q: QueueId, cond: &WaitCond) -> bool {
        if !cond.at.compares_memory() {
            return false;
        }
        let a = cond.at.address;
        let bytes = if cond.at.wide { 8 } else { 4 };
        if a.checked_add(bytes).is_none() {
            return false;
        }
        let mut value = None;
        self.host.read_with(&mut |read| {
            value = if cond.at.wide {
                read(a).zip(a.checked_add(4).and_then(read))
                    .map(|(low, high)| u64::from(low) | (u64::from(high) << 32))
            } else {
                read(a).map(u64::from)
            };
        });
        let passed = value.is_some_and(|v| cond.test.satisfied(v));
        label_audit::poll(q, cond, if passed { "passed" } else { "waiting" }, &self.queues);
        passed
    }

    fn submitted_wait(&self, q: QueueId, cond: &WaitCond) -> Option<Ticket> {
        let labels = self.submitted_labels.lock().unwrap();
        let ticket = labels.writer(q, cond, self.queues.completed())?;
        let bytes = if cond.at.wide { 8 } else { 4 };
        let result = self.queues.vm().unaliased(cond.at.address, bytes).then_some(ticket);
        drop(labels);
        if result.is_some() { label_audit::poll(q, cond, "receipt", &self.queues); }
        result
    }

    fn open_load_may_write(&self, list: &WorkList, range: GuestRange) -> bool {
        // The walk still checks open CP writes and all submitted work separately.
        // Do not move register reads across interrupts or guest label publication.
        static ENABLED: OnceLock<bool> = OnceLock::new();
        // This proof requires inline descriptors even for indexed stores.
        // (Why the proof gives up, first reason first, as time lines: what is left to prove.)
        // DS_NATIVE_BATCH_LOAD_DRAWS=1 (with it, GFX12): draws in the list are proved too.
        static DRAWS: OnceLock<bool> = OnceLock::new();
        let draws = self.gfx.is_gfx12() && *DRAWS.get_or_init(|| std::env::var("DS_NATIVE_BATCH_LOAD_DRAWS").as_deref() == Ok("1"));
        let gives_up = load_proof_gives_up(*ENABLED.get_or_init(|| std::env::var("DS_NATIVE_BATCH_LOADS").as_deref() == Ok("1")),
            !list.items().is_empty(), list.work().len(), draws, list.work().iter().map(|w| &w.node.op));
        if let Some(why) = gives_up {
            time(why, Duration::ZERO);
            return true;
        }
        let start = Instant::now();
        let hazard = list.work().iter().enumerate().any(|(i, work)| {
            if matches!(work.node.op, Op::Draw(_)) {
                let t = Instant::now();
                let hazard = self.draw_load_hazard(list, work.state, range);
                time(if hazard { "load: draw may write" } else { "load: draw disjoint" }, t.elapsed());
                return hazard;
            }
            if !matches!(work.node.op, Op::Dispatch(_)) { return false; }
            let Some(key) = Self::dispatch_key(list, i) else { return true };
            // Only use already analysed programs with an exact current code match.
            let Some(info) = self.code.lock().unwrap().plans.get(&key).cloned() else { return true };
            let Ok(plan) = &info.plan else { return true };
            if info.stray_writes { return true; }
            if !self.host.program_matches(key.0, &info.words) { return true; }
            let mut user = [0; 31];
            let user = &mut user[..((key.2 >> 1) & 31) as usize];
            for (n, value) in user.iter_mut().enumerate() {
                *value = list.register(work.state, Bank::Shader, sh::USER_DATA_0 + n);
            }
            plan.resources().resources.iter().enumerate().any(|(j, res)| {
                load_hazard(res, info.bounded_buffers.get(j) == Some(&true),
                    info.indexed_buffers.get(j) == Some(&true), user, key.0, range)
            })
        }) || !self.queues.vm().unique_load_source(range.start, range.size);
        time(if hazard { "load: uncertain or overlapping" } else { "load: disjoint" }, start.elapsed());
        hazard
    }

    fn pending_command_writer(&self, range: GuestRange) -> Option<TicketSet> {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("DS_NATIVE_CP_RANGES").as_deref() != Ok("0")) {
            return self.pending_writer(range);
        }
        // Don't block behind the submitting queue's ioctl. A busy or incomplete
        // history retains the broad wait, as do shaders and aliased sources.
        let Ok(labels) = self.submitted_labels.try_lock() else { return self.pending_writer(range) };
        let pending = self.pending_writer(range)?;
        let completed = self.queues.completed();
        let mut narrowed = TicketSet::default();
        let mut changed = false;
        for &t in pending.tickets() {
            let Some(gpu) = self.ticket(t) else { return Some(pending) };
            let seq = labels.last_conflict(gpu.queue, completed.seq(gpu.queue), gpu.seq, range.start, range.size);
            changed |= seq != t.seq;
            if seq != 0 { narrowed.insert(Ticket { queue: t.queue, seq }); }
        }
        if !changed || !self.queues.vm().unique_load_source(range.start, range.size) {
            time(if changed { "CP: waits for all (aliased source)" } else { "CP: waits for all (last writer unknown or overlapping)" }, Duration::ZERO);
            return Some(pending);
        }
        drop(labels);
        let clear = narrowed.tickets().is_empty();
        time(if clear { "CP: disjoint pending batches" } else { "CP: shortened wait" }, Duration::ZERO);
        (!clear).then_some(narrowed)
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

    fn make_current(&self, _q: QueueId, range: GuestRange, _commands: bool) {
        self.table_make_current(range.start, range.start.saturating_add(range.size));
    }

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
        self.skipped.table(out);
        out.push_str("; ");
        let code = self.code.lock().unwrap();
        let refused = code.programs.values().filter(|p| p.is_err()).count();
        let _ = write!(
            out,
            "native: {} draws ({} no-ops), {} lists, {} dispatches, {} descriptor classes ({} refused), {} KiB code; {} class hits ({} ms class proof), program ids made {} ({} ms, {} ms preparing): placed already {}, lifted {}, from the store {}, code shared {}; ",
            self.graphics.draws.load(Ordering::Relaxed),
            self.graphics.no_ops.load(Ordering::Relaxed),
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
        let unknown = EXTENT_UNKNOWN.load(Ordering::Relaxed);
        if unknown > 0 {
            let _ = write!(out, "T# extents undetermined (base page checked): {unknown}; ");
        }
        if let Some(r) = self.refused.get() {
            let _ = write!(out, "refused: {r} ({}); ", self.drained.get().map_or("", |d| d.as_str()));
        }
        self.queues.status(out);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn native_pins_describe_section_ranges_after_guest_unmap() {
        assert_eq!(super::backing_pin(super::Section(0), 0x10000, 0x4000),
            Some((super::Backing::Direct, 0x10000, 0x14000)));
        assert_eq!(super::backing_pin(super::Section(1), 0x20000, 0x8000),
            Some((super::Backing::Anonymous, 0x20000, 0x28000)));
        assert_eq!(super::backing_pin(super::Section(2), 0, 0x1000), None);
        assert_eq!(super::backing_pin(super::Section(0), u64::MAX - 1, 2), None);
    }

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

    pub(super) struct PlanHost(pub(super) Mutex<Arc<[u32]>>);

    impl NativeHost for PlanHost {
        fn read_u32(&self, _: u64) -> Option<u32> { None }
        fn program(&self, _: u64) -> Option<Arc<[u32]>> { Some(self.0.lock().unwrap().clone()) }
        fn present(&self, _: &FlipItem) -> PresentResult { PresentResult::Failed }
        fn budget(&self) -> MemBudget { MemBudget::default() }
        fn refuse(&self, reason: &str) -> ! { panic!("unexpected refusal: {reason}") }
    }

    pub(super) fn launch() -> ComputeLaunch {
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
    fn table_fallback_keeps_this_dispatch_snapshot_only() {
        let host = PlanHost(Mutex::new(buffer_code().into()));
        let cache = Mutex::new(Code::default());
        let first = [0x1000, 0, 64, 7, 0x2000, 0, 32, 9];
        let next = [0x3000, 0, 64, 7, 0x4000, 0, 32, 9];
        let inputs = DispatchInputs::for_table(None, &cache, &host, launch(), &first).unwrap();
        let id = inputs.info.id;
        let saved = DispatchInputs::for_table(Some(inputs), &cache, &host, launch(), &next).unwrap();
        assert_eq!(saved.info.id, id);
        assert_eq!(saved.buffers[0], Some([0x1000, 0, 64, 7]));
        assert_eq!(saved.buffers[1], Some([0x2000, 0, 32, 9]));
        let fresh = DispatchInputs::for_table(None, &cache, &host, launch(), &next).unwrap();
        assert_eq!(fresh.buffers[0], Some([0x3000, 0, 64, 7]));
        assert_eq!(fresh.buffers[1], Some([0x4000, 0, 32, 9]));
    }

    #[test]
    fn refused_flush_retries_do_not_cross_programs_waves_or_descriptors() {
        let original = buffer_code();
        let host = PlanHost(Mutex::new(original.clone().into()));
        let cache = Mutex::new(Code::default());
        let first = plan_for(&cache, &host, launch()).unwrap();
        let key = |info, base: Option<u32>| {
            let inputs = DispatchInputs::decode(info, vec![
                Some(vec![0x2000, 0, 64, 0]), base.map(|b| vec![b, 0, 64, 0]),
            ]).unwrap();
            RetryKey::from_inputs(&inputs)
        };
        let a = key(first.clone(), Some(0x3000)).unwrap();
        let mut retries = Retries::default();
        for _ in 0..Retries::TRIES { retries.note(a.clone(), true, false, true); }
        assert!(!retries.worth_a_flush(&key(first.clone(), Some(0x3000)).unwrap()));
        assert!(retries.worth_a_flush(&key(first.clone(), Some(0x4000)).unwrap()));
        assert!(key(first, None).is_none());
        let other = plan_for(&cache, &host, ComputeLaunch { wave: 32, ..launch() }).unwrap();
        assert!(retries.worth_a_flush(&key(other, Some(0x3000)).unwrap()));
        // Same address, launch and prologue, different store instruction.
        let mut changed = original;
        changed[2] ^= 4;
        *host.0.lock().unwrap() = changed.into();
        let rewritten = plan_for(&cache, &host, launch()).unwrap();
        assert!(retries.worth_a_flush(&key(rewritten, Some(0x3000)).unwrap()));
    }

    #[test]
    fn cached_compute_plan_compares_current_words_and_launch() {
        let original = buffer_code();
        let host = PlanHost(Mutex::new(original.clone().into()));
        let cache = Mutex::new(Code::default());
        let first = plan_for(&cache, &host, launch()).unwrap();
        assert!(first.plan.is_ok());
        assert!(Arc::ptr_eq(&first, &plan_for(&cache, &host, launch()).unwrap()));
        *host.0.lock().unwrap() = vec![0xbf810000].into();
        let changed = plan_for(&cache, &host, launch()).unwrap();
        assert_ne!(first.id, changed.id);
        *host.0.lock().unwrap() = original.into();
        let restored = plan_for(&cache, &host, launch()).unwrap();
        assert_ne!(first.id, restored.id);
        assert_eq!(first.words, restored.words);
        let wave32 = plan_for(&cache, &host, ComputeLaunch { wave: 32, ..launch() }).unwrap();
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
                plan_for(&cache, &host, launch()).unwrap()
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
        let info = plan_for(&cache, &host, launch()).unwrap();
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
        let (descriptors, sources, scalar_reads) = descriptor_snapshot(&host, &[resource.clone()], Some(&[
            ScalarLoad { ptr: Ptr::User(0), offset: 0x40, dwords: 4 },
            ScalarLoad { ptr: Ptr::Mem(Shared::new(Ptr::User(0)), 24), offset: 0x20, dwords: 8 },
        ]), &[0x1000, 0], 0, &mut Some(&mut current)).unwrap();
        assert_eq!(scalar_reads, Some(vec![(0x1040, 16), (0x4020, 32)]));
        assert_eq!(descriptors, vec![Some(vec![7, 9, 0x3004, 0])]);
        assert_eq!(sources, vec![(0x1008, 4), (0x100c, 4), (0x2000, 4), (0x2004, 4), (0x1010, 4), (0x1014, 4), (0x1018, 4), (0x101c, 4)]);
        assert_eq!(calls, sources);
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
    fn only_empty_translations_can_reuse_lane_completion() {
        use guest_gpu::pm4::{WaitAddress, WaitComparison};
        let mut access = Access { reads: Some(vec![]), writes: Some(vec![]) };
        let empty = |a: &Access| empty_translation(&[], &[], &[], &[], a, Some(&[]));
        assert!(empty(&access));
        let wait = PreparedWait {
            entry: 0, writer: Ticket { queue: QueueId(2), seq: 4 },
            condition: WaitCond {
                at: WaitAddress { control: 0x13, address: 4096, wide: false },
                test: WaitComparison { function: 3, reference: 1, mask: 1 },
            },
        };
        assert!(!empty_translation(&[], &[wait], &[], &[], &access, Some(&[])));
        assert!(!empty_translation(&[], &[], &[(2, 4)], &[], &access, Some(&[])));
        assert!(!empty_translation(&[], &[], &[], &[(0, 1)], &access, Some(&[])));
        assert!(!empty_translation(&[], &[], &[], &[], &access, None));
        assert!(!empty_translation(&[], &[], &[], &[], &access, Some(&[(4096, 4)])));
        for item in [Item::Barrier, Item::CpBarrier { instruction: false }, Item::PfpSyncMe, Item::Notify] {
            assert!(!empty_translation(&[Entry { item, item_seq: 0 }], &[], &[], &[], &access, Some(&[])));
        }
        access.reads = None;
        assert!(!empty(&access));
        access.reads = Some(vec![(4096, 4)]);
        assert!(!empty(&access));
        access.reads = Some(vec![]);
        access.writes = Some(vec![(4096, 4)]);
        assert!(!empty(&access));
        access.writes = None;
        assert!(!empty(&access));
    }

    #[test]
    fn light_submits_exclude_dependencies_and_effects() {
        assert_eq!(light_submit(&[], &[], &[]), Some("submit: empty"));
        assert_eq!(light_submit(&[], &[], &[(4, 7)]), None);
        let barrier = Entry { item: Item::Barrier, item_seq: 0 };
        assert_eq!(light_submit(&[barrier], &[], &[]), Some("submit: barriers only"));
        assert_eq!(light_submit(&[Entry { item: Item::Notify, item_seq: 12 }], &[], &[]), None);
    }

    #[test]
    fn the_load_proof_names_why_it_gives_up_first_reason_first() {
        let copy = Op::Memory(guest_gpu::ir::Memory::Copy { source: 1, destination: 0, wide: false, from: 0, to: 0 });
        let mem = [Op::Nop, copy.clone()];
        assert_eq!(load_proof_gives_up(false, true, 100, false, mem.iter()), Some("load: proof off"));
        assert_eq!(load_proof_gives_up(true, true, 100, false, mem.iter()), Some("load: proof gives up: CP items in the list"));
        assert_eq!(load_proof_gives_up(true, false, 65, false, mem.iter()), Some("load: proof gives up: over 64 nodes"));
        assert_eq!(load_proof_gives_up(true, false, 2, false, mem.iter()), Some("load: proof gives up: a memory node in the list"));
        assert_eq!(load_proof_gives_up(true, false, 1, false, [Op::Nop].iter()), None);
        let dump = Op::Sync(guest_gpu::ir::Sync::Event { event: 0x15, counters: Some(0x1000) });
        assert_eq!(load_proof_gives_up(true, false, 1, true, [dump].iter()), Some("load: proof gives up: a counter dump in the list"));
    }

    #[test]
    fn open_load_covers_indexed_store_offset_and_payload() {
        let mut buffer = res(ResKind::Buffer, false, true);
        buffer.dwords = (0..4).map(Prov::User).collect();
        let mut user = [0x07b0_0000, 0x0004_0003, 0x0010_0000, 0x0001_4004];
        let after = GuestRange { start: 0x3_07f0_0000 + 80, size: 4 };
        assert!(!load_hazard(&buffer, false, true, &user, 0, after));
        assert!(load_hazard(&buffer, false, true, &user, 0, GuestRange { start: after.start - 1, ..after }));
        assert!(load_hazard(&buffer, false, false, &user, 0, after));
        assert!(load_hazard(&buffer, false, true, &user[..3], 0, after));
        user[3] |= 1 << 28;
        assert!(load_hazard(&buffer, false, true, &user, 0, after));
        user[3] &= !(1 << 28);
        buffer.dwords[2] = Prov::Table(0, 0);
        assert!(load_hazard(&buffer, false, true, &user, 0, after));
    }

    #[test]
    fn open_load_requires_complete_immutable_disjoint_write_bounds() {
        let mut image = res(ResKind::Image, false, true);
        image.dwords = (0..8).map(Prov::User).collect();
        let mut user = [0x0100_0000, (22 << 20) | 0xc000_0000, 15 | (63 << 14), 9 << 28, 0, 0, 0, 0];
        let pairs = GuestRange { start: 0x1_0000_4000, size: 8 };
        assert!(!load_hazard(&image, false, false, &user, 0, pairs));
        assert!(load_hazard(&image, false, false, &user, 0, GuestRange { start: pairs.start - 4, ..pairs }));
        assert!(load_hazard(&image, false, false, &user[..7], 0, pairs));
        user[6] |= 1 << 21;
        assert!(load_hazard(&image, false, false, &user, 0, pairs));
        assert!(load_hazard(&res(ResKind::Global, false, true), false, false, &[], 0, pairs));
        assert!(!load_hazard(&res(ResKind::Buffer, true, false), false, false, &[], 0, pairs));
    }

    #[test]
    fn buffers_declare_their_extents() {
        // A raw buffer of 0x100 bytes at 0x1_2345_6000, read; a strided one (16 x 8) written.
        let raw = Some(vec![0x2345_6000, 0x1, 0x100, 0x30014204]);
        let strided = Some(vec![0x8000_0000, 0x2 | 16 << 16, 8, 0x30014204]);
        let a = access(&[res(ResKind::Buffer, true, false), res(ResKind::Buffer, false, true), res(ResKind::Sampler, false, false)], &[raw, strided, None], &[true, true, false]);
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
        assert_eq!(bounded_buffer_uses(plan.resources(), &code), [true]);
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false);
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, false, true);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        assert_eq!(bounded_buffer_uses(plan.resources(), &code), [false]);
        let raw = [Some(rdna::conformance::raw_buffer(0x1000, 64).to_vec())];
        assert_eq!(access(&plan.resources().resources, &raw, &[false]).writes, None);

        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        // (Typed and atomic accesses are range-checked as plain ones are, in raw mode 3.)
        assert_eq!(bounded_buffer_uses(plan.resources(), &code), [true]);
        let mut a = Asm::new();
        a.mubuf("buffer_atomic_add", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let words = a.words();
        let code = rdna::decode_words(&words).unwrap();
        let plan = ComputePlan::new(&words, launch).unwrap();
        assert_eq!(bounded_buffer_uses(plan.resources(), &code), [true]);
    }

    /// What clears a later command read: each kind of write that has no proved range keeps it waiting.
    #[test]
    fn a_dispatchs_writes_are_known_only_from_its_launch_registers() {
        let user = [0x1000, 0, 64, 0x30014204];
        let launch: Vec<Prov> = (0..4).map(Prov::User).collect();
        let buffer = |dwords: Vec<Prov>, written, atomic| rdna::analysis::Resource { dwords, atomic, ..res(ResKind::Buffer, true, written) };
        let writes = |r: &rdna::analysis::Resource, stray, images| launch_writes(std::slice::from_ref(r), stray, &[true], &[false], &user, 0x10000, images, &mut |_| None);
        let known = Some(vec![(0x1000, 67)]);
        assert_eq!(writes(&buffer(launch.clone(), true, false), false, None), known);
        assert_eq!(writes(&buffer(launch.clone(), false, true), false, None), known, "an atomic writes");
        assert_eq!(writes(&buffer(launch.clone(), false, false), false, None), Some(vec![]), "a read");
        assert_eq!(writes(&buffer(launch.clone(), false, false), true, None), None, "a store without a resource");
        // The GPU reads this V# again from guest memory: it may have changed.
        let mut loaded = launch.clone();
        loaded[2] = Prov::Mem(rdna::analysis::Ptr::User(0), 8);
        let loaded = buffer(loaded, true, false);
        assert_eq!(writes(&loaded, false, None), None);
        let from = |base: u64| {
            let user = [base as u32, 0, 64, 0x30014204];
            let mut words = loaded.clone();
            words.dwords[0] = Prov::Const(0x1000);
            launch_writes(std::slice::from_ref(&words), false, &[true], &[false], &user, 0x10000, None,
                &mut |va| { assert_eq!(va, base + 8); Some(64) })
        };
        assert_eq!(from(0x2000), known);
        assert_eq!(from(0x1000), None, "it writes its own V#");
        let picked = rdna::analysis::Resource { picked: true, ..buffer(launch.clone(), true, false) };
        assert_eq!(writes(&picked, false, None), None);
        assert_eq!(writes(&res(ResKind::Global, false, true), false, None), None);
        let image = res(ResKind::Image, false, true);
        assert_eq!(writes(&image, false, None), None, "bound in place");
        assert_eq!(writes(&image, false, Some(vec![(0x8000, 64)])), Some(vec![(0x8000, 64)]));
        assert_eq!(writes(&res(ResKind::ImageTable, false, true), false, Some(vec![])), None);
    }

    /// CODEX's review of 6783c1c1: a V#'s writer that finishes between the read and the test left the
    /// old base with nothing pending.
    #[test]
    fn conflicting_or_unknown_prior_writes_need_no_vm_lookup() {
        for before in [None, Some(vec![(0x1003, 4)])] {
            assert_eq!(settled(0x1000, &before, || panic!("VM lookup"),
                &|| panic!("ticket lookup"), &|| panic!("guest read")), None);
        }
    }

    #[test]
    fn a_descriptor_word_is_read_only_after_its_writers_are_ruled_out() {
        let order = std::cell::RefCell::new(Vec::new());
        let word = |before: Option<Vec<(u64, u64)>>, own, writer| {
            order.borrow_mut().clear();
            settled(0x1000, &before, || own, &|| { order.borrow_mut().push("test"); writer }, &|| { order.borrow_mut().push("read"); Some(7) })
        };
        assert_eq!(word(Some(vec![(0xffc, 4), (0x1004, 4)]), true, false), Some(7));
        assert_eq!(*order.borrow(), ["test", "read"]);
        assert_eq!(word(Some(vec![]), true, true), None, "a pending writer");
        assert_eq!(*order.borrow(), ["test"]);
        assert_eq!(word(Some(vec![(0x1003, 1)]), true, false), None, "an earlier node of the list");
        assert_eq!(word(None, true, false), None, "an earlier node with unknown writes");
        assert_eq!(word(Some(vec![]), false, false), None, "another address reaches it, no ticket pending");
    }

    /// The movie's writers (rig, 6783c1c1): typed stores that index a buffer of records.
    #[test]
    fn a_buffer_of_records_is_written_within_its_records() {
        use rdna::asm::{Asm, Src::{I, S}};
        let v = [0x07b0_0000, 0x0004_0003, 0x0010_0000, 0x0001_4004];
        assert_eq!(record_extent(&v), Some((0x3_07b0_0000, 0x40_0000 + 80)));
        for (word, bit) in [(1, 30), (1, 31), (3, 23), (3, 28), (3, 29), (3, 30)] {
            let mut other = v;
            other[word] |= 1 << bit;
            assert_eq!(record_extent(&other), None, "word {word} bit {bit}");
        }
        assert_eq!(record_extent(&[v[0], 3, v[2], v[3]]), None, "no stride");
        let uses = |soffset, offen, idxen| {
            let mut a = Asm::new();
            a.mubuf("buffer_store_format_x", 1, 2, 0, soffset, 0, offen, idxen);
            a.end();
            let code = rdna::decode_words(&a.words()).unwrap();
            indexed_buffer_uses(&rdna::analysis::analyze(&code, 8, 0), &code)
        };
        assert_eq!(uses(I(0), false, true), [true]);
        assert_eq!(uses(I(0), true, true), [true], "the check covers a VGPR offset");
        // (No index: index 0, and the payload's end is still checked against STRIDE.)
        assert_eq!(uses(I(0), true, false), [true], "no index");
        assert_eq!(uses(I(0), false, false), [true], "no index or offset");
        assert_eq!(uses(S(5), false, true), [false], "a run-time SOFFSET is outside the check");
    }

    /// Code rewritten between placing a dispatch and recording its writes: the new plan's writes
    /// must not stand for the placed one's (CODEX's review of the Load fix).
    #[test]
    fn a_replaced_plan_does_not_vouch_for_the_placed_program() {
        use rdna::asm::{Asm, Src::I};
        let launch = super::tests::launch();
        let key = (launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave);
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let host = super::tests::PlanHost(Mutex::new(a.words().into()));
        let cache = Mutex::new(Code::default());
        let writer = plan_for(&cache, &host, launch).unwrap();
        assert!(cache.lock().unwrap().same_plan(&key, writer.id).is_some());
        let mut a = Asm::new();
        a.end();
        *host.0.lock().unwrap() = a.words().into();
        let reader = plan_for(&cache, &host, launch).unwrap();
        assert!(cache.lock().unwrap().same_plan(&key, writer.id).is_none());
        assert!(cache.lock().unwrap().same_plan(&key, reader.id).is_some());
    }

    #[test]
    fn a_store_the_analysis_did_not_resolve_is_a_stray_write() {
        use rdna::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false);
        a.end();
        let code = rdna::decode_words(&a.words()).unwrap();
        let mut plan = rdna::analysis::analyze(&code, 8, 0);
        assert!(!code.iter().any(|i| stray_write(&plan, i)));
        plan.inst_res.clear();
        assert!(code.iter().any(|i| stray_write(&plan, i)));
    }

    #[test]
    fn unaligned_raw_tail_is_in_both_access_sets() {
        let buffer = res(ResKind::Buffer, true, true);
        for count in [61, 62, 63, 64, u32::MAX] {
            let view = Some(vec![0x1000, 0, count, 0x30014204]);
            let a = access(std::slice::from_ref(&buffer), &[view], &[true]);
            let extent = Some(vec![(0x1000, u64::from(count) + 3)]);
            assert_eq!(a.reads, extent);
            assert_eq!(a.writes, extent);
        }
    }

    #[test]
    fn unknown_raw_read_causes_match_extent_admission() {
        let buffer = res(ResKind::Buffer, true, false);
        let view = [0x1000, 0, 64, 0x30014204];
        assert_eq!(resource_extent(&buffer, Some(&view), true), Ok((0x1000, 67)));
        assert_eq!(resource_extent(&buffer, Some(&view), false), Err("buffer instruction addressing is unproved"));
        assert_eq!(resource_extent(&buffer, None, true), Err("buffer descriptor is unresolved"));
        assert_eq!(resource_extent(&buffer, Some(&[0, 0, 16, 0x30014204]), true), Err("buffer base is null"));
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 0, 0x30014204]), true), Err("buffer extent is zero"));
        for flags in [0x00014204, 0x10014204, 0x20014204] {
            assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 64, flags]), true), Err("buffer OOB mode is unproved"));
        }
        for flags in [1 << 30, 1 << 31] {
            assert_eq!(resource_extent(&buffer, Some(&[0x1000, flags, 64, 0x30014204]), true), Err("buffer swizzle, ADD_TID or type is unproved"));
        }
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 0, 64, 0x30814204]), true), Err("buffer swizzle, ADD_TID or type is unproved"));
        assert_eq!(resource_extent(&buffer, Some(&[0x1000, 16 << 16, 64, 0x30014204]), true), Err("buffer stride is unproved"));
        let mut global = res(ResKind::Global, true, false);
        assert_eq!(resource_extent(&global, Some(&[0x5000, 3]), false), Err("global read extent is unproved"));
        global.extent = Some(32);
        assert_eq!(resource_extent(&global, Some(&[0x5000, 3]), false), Ok((0x3_0000_5000, 32)));
    }

    #[test]
    fn undeclared_extents_make_the_set_unknown() {
        let v = Some(vec![0x1000, 0, 0x40, 0x30014204]);
        // An open V# (NUM_RECORDS from earlier GPU work) is not its descriptor's extent.
        let mut open = res(ResKind::Buffer, false, true);
        open.open = true;
        let a = access(&[res(ResKind::Buffer, true, false), open], &[v.clone(), v.clone()], &[true, true]);
        assert_eq!((a.reads.is_some(), a.writes), (true, None));
        // A storage image: both unknown. An unreadable descriptor: unknown.
        let a = access(&[res(ResKind::Image, true, true)], &[Some(vec![0; 8])], &[false]);
        assert_eq!((a.reads, a.writes), (None, None));
        let a = access(&[res(ResKind::Buffer, true, false)], &[None], &[true]);
        assert_eq!((a.reads, a.writes), (None, Some(Vec::new())));
        // A global base with a constant extent is a declared read.
        let mut g = res(ResKind::Global, true, false);
        g.extent = Some(0x20);
        let a = access(&[g], &[Some(vec![0x5000, 0x3])], &[false]);
        assert_eq!(a.reads, Some(vec![(0x3_0000_5000, 0x20)]));
    }

    #[test]
    fn unmodelled_and_unknown_packets_keep_their_opcode_in_the_skip_table() {
        let name = packet_name(&Op::Unmodelled, 0x68);
        assert_eq!(name, " (opcode 68h)");
        assert_eq!(skip_class(&format!("0x1000: {}{name}", unsupported(&Op::Unmodelled))), "a packet nothing models yet (opcode 68h)");
        // (1,752 volumes in vertex shaders were once reported under an array's first example.)
        let view = |pc: u32, ty: u32, dim: u32| skip_class(&format!("{pc:#x}: T# type {ty} with dimension {dim} is not converted for Gfx12"));
        assert_ne!(view(0x34, 13, 5), view(0x34, 10, 2));
        assert_eq!(view(0x34, 10, 2), view(0x98, 10, 2));
        assert_eq!(skip_class("0x9: V# 12 at 0x30"), "V# at");
        assert_ne!(skip_class(&packet_name(&Op::Unknown { private: None }, 0x10)), skip_class(&packet_name(&Op::Unknown { private: None }, 0x11)));
        assert_eq!(packet_name(&Op::Unknown { private: Some(0x2a) }, 0), " (private operation 2ah)");
        assert_eq!(packet_name(&Op::Nop, 0x10), "");
    }


    #[test]
    fn skip_census_counts_unbound_slots_separately_from_skipped_nodes() {
        let skipped = Skipped::default();
        skipped.flip();
        skipped.flip();
        skipped.note("guest fixture omitted");
        for slot in 0..3 {
            skipped.note_unbound_colour(&format!("CB slot unbound: tiled target, no private layout, slot {slot}"));
        }
        let mut report = String::new();
        skipped.table(&mut report);
        assert!(report.starts_with("skipped 1 nodes (0.5 per flip), 3 unbound colour slots (1.5 per flip)"));
        assert!(report.contains("3 (1.50/flip) CB slot unbound: tiled target, no private layout"));
    }

    #[test]
    fn bink_trace_stays_inside_the_movie_marker() {
        let push = Marker::Push { text: guest_gpu::ir::Body { first: 0, count: 2 } };
        let mut depth = 0;
        movie_marker(&mut depth, push, &[u32::from_le_bytes(*b"Menu")]);
        assert_eq!(depth, 0);
        movie_marker(&mut depth, push, &BINK_GPU_MARKER);
        assert_eq!(depth, 1);
        movie_marker(&mut depth, push, &[]);
        assert_eq!(depth, 2);
        movie_marker(&mut depth, Marker::Pop, &[]);
        assert_eq!(depth, 1);
        movie_marker(&mut depth, Marker::Pop, &[]);
        movie_marker(&mut depth, Marker::Pop, &[]);
        assert_eq!(depth, 0);
    }

    #[test]
    fn a_node_touching_memory_outside_the_live_vm_is_found() {
        let live = |a: u64, n: u64| a >= 0x1000 && a + n <= 0x9000;
        assert_eq!(outside_vm(&[(0x1000, 0x100), (0x8000, 0x1000)], live), None);
        assert_eq!(outside_vm(&[(0x1000, 0x100), (0x8f00, 0x200)], live), Some((0x8f00, 0x200)));
        assert_eq!(outside_vm(&[(0, 4)], live), Some((0, 4)), "a null address");
        assert_eq!(outside_vm(&[(0, 0)], live), None, "nothing touched");
        assert_eq!(item_span(&Item::LabelWait { va: 0x2000, reference: 1, mask: !0, cmp: crate::pm4::Cmp::Equal, writer: None }), Some((0x2000, 4)));
        assert_eq!(item_span(&Item::WriteData { va: 0x2000, data: vec![1, 2, 3] }), Some((0x2000, 12)));
        assert_eq!(item_span(&Item::Barrier), None);
    }


    #[test]
    fn a_passed_through_texture_joins_the_checked_extents_or_is_refused() {
        // Linear 2D R32_FLOAT 64x64 at 0x1_0000_0000: one 16 KiB level.
        let linear = [0x0100_0000, (22 << 20) | 0xc000_0000, 15 | (63 << 14), 9 << 28, 0, 0, 0, 0];
        let got = texture_extents(&[None, Some(linear)]).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, 0x1_0000_0000);
        assert!(got[0].1 >= 64 * 64 * 4, "{:#x}", got[0].1);
        // A compressed (auxiliary) layout's extent is undetermined: refused, naming the slot.
        let mut compressed = linear;
        compressed[6] |= 1 << 21;
        assert_eq!(texture_extents_with(&[Some(linear), Some(compressed)], true).unwrap_err().0, 1);
        // Not strict: an undetermined extent is checked at its base page.
        let loose = texture_extents_with(&[Some(compressed)], false).unwrap();
        assert_eq!(loose, vec![(crate::native_images::GuestTexture::decode(compressed).base(), 4096)]);
    }

}
