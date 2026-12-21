//! Metal compute recording, with shared buffers over the guest's mappings.

use crate::{cp, queue::{Completion, Gpu, Recorder}};
mod archive;
mod draw;
mod image;
mod metadata;
mod present;
mod parallel;
mod recorder;
mod label_audit;
pub use label_audit::{audit_queued_label_writers, audit_stalled_label};
pub use present::{DisplayFormat, DisplaySurface};
use gpu_backend::{MapEvent, QueueId, UnmapEvent, WorkList};
use guest_gpu::{
    ir::{Dispatch, Memory, Op, Wait},
    registers::Bank,
    worklist::Work,
};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;
use shader_msl::{CODE_BASE_BUFFER, Launch, REGION_BUFFER, SCRATCH_BUFFER, USER_BUFFER};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    ptr::NonNull,
    sync::{Arc, Condvar, Mutex, OnceLock, atomic::{AtomicBool, AtomicU64, Ordering}},
    time::Instant,
};

type Device = Retained<ProtocolObject<dyn MTLDevice>>;
type CommandQueue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

fn compile_options() -> Retained<MTLCompileOptions> {
    let opts = MTLCompileOptions::new();
    #[allow(deprecated)]
    opts.setFastMathEnabled(false);
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    opts
}

struct Region {
    size: u64,
    generation: u64,
    buffer: Buffer,
    retire: Option<Box<dyn Fn() -> bool + Send + Sync>>,
}

impl Region {
    fn guest_words(&self, offset: usize) -> &[u32] {
        unsafe {
            std::slice::from_raw_parts(
                self.buffer.contents().cast::<u8>().as_ptr().add(offset).cast::<u32>(),
                (self.size as usize - offset) / 4,
            )
        }
    }
}

#[derive(Clone, Copy)]
struct ImageWriteWatch {
    stamp: fn(u64, u64) -> Option<u64>,
    epoch: fn() -> u64,
    texture_refresh: bool,
}

#[derive(Default)]
struct Regions {
    entries: BTreeMap<u64, Region>,
    image_write_watch: Option<ImageWriteWatch>,
    guest_reader: Option<fn(u64, &mut [u8]) -> bool>,
    dcc: HashMap<u64, metadata::DccBinding>,
    dcc_attachment_history: HashMap<u64, u64>,
    image_clears: std::cell::RefCell<Vec<image::ClearedPlane>>,
    htile_block: std::cell::Cell<Option<u64>>,
    programs: HashMap<u64, (u64, draw::Program)>,
    fills: BTreeMap<u64, (u64, u64, u32)>,
    // Replaced mappings still referenced by outstanding work.
    retired: Vec<Region>,
    retired_image_ranges: Vec<Range<u64>>,
    pending_unmaps: bool,
    // Immutable buffer for the current mapping version; invalidation allocates a
    // replacement, while recorded command buffers retain the previous version.
    table: Option<Buffer>,
    resources: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
}

impl Regions {
    fn collect(&mut self) {
        if !self.pending_unmaps {
            return;
        }
        let before = self.entries.len();
        self.entries.retain(|&base, region| {
            let retired = region.retire.as_ref().is_some_and(|ready| ready());
            if retired { self.retired_image_ranges.push(base..base + region.size); }
            !retired
        });
        self.retired
            .retain(|r| !r.retire.as_ref().is_some_and(|ready| ready()));
        self.pending_unmaps = !self.retired.is_empty() || self.entries.values().any(|r| r.retire.is_some());
        if before != self.entries.len() {
            self.table = None;
            self.resources.clear();
            let entries = &self.entries;
            let current = |address, generation| {
                entries.range(..=address).next_back().is_some_and(|(&base, r)| {
                    address - base < r.size && r.generation == generation
                })
            };
            self.programs.retain(|&address, (generation, _)| current(address, *generation));
            self.fills.retain(|&address, (_, generation, _)| current(address, *generation));
            self.dcc_attachment_history.retain(|&address, generation| current(address, *generation));
            self.dcc.retain(|&address, binding| {
                current(address, binding.generations[0]) && current(binding.dcc.meta, binding.generations[1])
            });
        }
    }

    fn retire_images(&mut self, images: &mut image::Cache) {
        for range in self.retired_image_ranges.drain(..) {
            images.forget_mapping(&range);
        }
    }

    fn remove_covered(&mut self, range: Range<u64>) {
        let covered: Vec<_> = self.entries.range(range.clone())
            .filter_map(|(&base, region)| (region.size <= range.end - base).then_some(base))
            .collect();
        for base in covered {
            let old = self.entries.remove(&base).unwrap();
            if old.retire.is_some() {
                self.retired.push(old);
            }
        }
    }

    fn find(&self, address: u64, bytes: u64) -> Option<(u64, &Region)> {
        let (&base, region) = self.entries.range(..=address).next_back()?;
        (address - base <= region.size && bytes <= region.size - (address - base))
            .then_some((base, region))
    }

    fn program(&mut self, span: &mut Span, address: u64, unmapped: &'static str) -> Result<draw::Program, String> {
        let (base, region) = self.find(address, 4).ok_or(unmapped)?;
        let generation = region.generation;
        let guest_words = || region.guest_words((address - base) as usize);
        if let Some((_, previous)) = self.programs.get(&address).filter(|(old, _)| *old == generation) {
            span.cpu_program(address, address + previous.words.len() as u64 * 4)?;
            if guest_words().starts_with(&previous.words) {
                return Ok(previous.clone());
            }
        }
        span.cpu_program(address, base + region.size)?;
        let code = guest_words();
        let instructions = rdna::decode_words(code).map_err(|_| "shader decode")?;
        let last = instructions.last().ok_or("empty shader program")?;
        let program = draw::Program::new(&code[..(last.pc / 4 + last.len as u32) as usize]);
        // A decoder that stopped on embedded data after an unconditional
        // branch may inspect beyond the program's cached words next time.
        if matches!(last.name(), Some("s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end")) {
            if self.programs.len() >= 4096 {
                self.programs.clear();
            }
            self.programs.insert(address, (generation, program.clone()));
        }
        Ok(program)
    }

    fn table(&mut self, device: &Device, profile: &Profile) -> Option<Buffer> {
        let _timer = Timing::start(&profile.table_ns);
        if self.table.is_none() {
            let mut words = vec![self.entries.len() as u64];
            self.resources.clear();
            for (&base, r) in &self.entries {
                words.extend([base, r.size, r.buffer.gpuAddress()]);
                self.resources.push(NonNull::from(ProtocolObject::from_ref(&*r.buffer)));
            }
            self.table = unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(words.as_mut_ptr().cast())?,
                    words.len() * 8,
                    MTLResourceOptions::StorageModeShared,
                )
            };
        }
        self.table.clone()
    }
}

/// Pending writers keep snapshots from reading data that the GPU has yet to produce.
#[derive(Default)]
struct BufferWriters(Vec<(std::sync::Weak<()>, Range<u64>)>);

impl BufferWriters {
    fn collect(&mut self) {
        self.0.retain(|(writer, _)| writer.strong_count() != 0);
    }
}

impl Regions {
    fn snapshot_table(
        &self, span: &Span, device: &Device, accesses: &[image::BufferAccess],
    ) -> Option<(Buffer, Buffer)> {
        const LIMIT: u64 = 64 * 1024;
        if span.guest_wait.is_some() || span.gate.is_some() {
            return None;
        }
        let overlaps = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
        let mut pending = span.buffer_writers.lock().unwrap();
        pending.collect();
        let mut bytes = Vec::new();
        let mut entries = Vec::new();
        for access in accesses {
            let range = &access.range;
            let length = range.end - range.start;
            if !access.sized || !access.read || access.written || !(1..=LIMIT).contains(&length)
                || accesses.iter().any(|a| a.written && overlaps(&a.range, range))
                || pending.0.iter().any(|(_, write)| overlaps(write, range))
                || entries.iter().any(|&(base, len, _)| base == range.start && len == length)
            {
                continue;
            }
            let Some((base, region)) = self.find(range.start, length) else { continue };
            let offset = bytes.len().next_multiple_of(16);
            bytes.resize(offset, 0);
            let source = unsafe {
                std::slice::from_raw_parts(
                    region.buffer.contents().cast::<u8>().as_ptr().add((range.start - base) as usize),
                    length as usize,
                )
            };
            bytes.extend_from_slice(source);
            entries.push((range.start, length, offset));
        }
        drop(pending);
        if entries.is_empty() {
            return None;
        }
        let allocate = |data: NonNull<std::ffi::c_void>, size| unsafe {
            device.newBufferWithBytes_length_options(data, size, MTLResourceOptions::StorageModeShared)
        };
        let snapshot = allocate(NonNull::new(bytes.as_mut_ptr().cast())?, bytes.len())?;
        let mut table = vec![self.entries.len() as u64 | ((entries.len() as u64) << 32)];
        for (&base, region) in &self.entries {
            table.extend([base, region.size, region.buffer.gpuAddress()]);
        }
        for (base, length, offset) in entries {
            table.extend([base, length, snapshot.gpuAddress() + offset as u64]);
        }
        let table = allocate(NonNull::new(table.as_mut_ptr().cast())?, table.len() * 8)?;
        Some((table, snapshot))
    }
}

fn unresolved_buffer_writes(plan: &image::BufferPlan, accesses: &[image::BufferAccess]) -> bool {
    plan.untracked_writes
        || plan.resources.iter().filter(|r| r.written).count() != accesses.iter().filter(|a| a.written).count()
        || plan.resources.iter().any(|r| r.written && (r.open || r.runtime
            || (r.kind == rdna::analysis::ResKind::Global && r.extent.is_none())))
}

#[derive(Clone)]
struct Compiled {
    pipeline: Pipeline,
    scratch_per_lane: u32,
    images: Vec<shader_msl::ImageBinding>,
    buffers: image::BufferPlan,
}

type PipelineKey = (draw::Program, Launch, bool);

#[derive(Default)]
struct ComputeEntry {
    images: OnceLock<Result<Vec<shader_msl::ImageBinding>, String>>,
    pipeline: OnceLock<Result<Compiled, String>>,
}

struct Timing<'a>(&'a AtomicU64, Instant);

impl<'a> Timing<'a> {
    fn start(total: &'a AtomicU64) -> Self {
        Self(total, Instant::now())
    }
}

impl Drop for Timing<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Profile {
    record_ns: AtomicU64,
    render_lock_ns: AtomicU64,
    pipeline_ns: AtomicU64,
    mapping_ns: AtomicU64,
    table_ns: AtomicU64,
    image_prepare_ns: AtomicU64,
    transfer_ns: AtomicU64,
    dcc_ns: AtomicU64,
    htile_ns: AtomicU64,
    metadata_fill_ns: AtomicU64,
}

#[derive(Default)]
struct Counts {
    dispatches: u64,
    draws: u64,
    vertex_draws: u64,
    skipped_draws: BTreeMap<String, u64>,
    skipped_dispatches: BTreeMap<String, u64>,
    render_passes: u64,
    errors: BTreeMap<String, u64>,
    unaligned: u64,
    gpu_ns: u64,
    gpu_purpose_ns: BTreeMap<&'static str, u64>,
    first_gpu_error: Option<(&'static str, isize)>,
    gpu_errors: BTreeMap<(&'static str, isize), u64>,
    pending_gpu_dependencies: Vec<PendingGpuDependency>,
    pending_commands: Vec<ObservedCommand>,
    command_buffer_wait_ns: u64,
    command_buffers: u64,
    command_buffer_waits: u64,
    cpu_label_waits: u64,
    cpu_label_wait_ns: u64,
    wait_reasons: BTreeMap<&'static str, (u64, u64)>,
    live_wait_reasons: BTreeMap<&'static str, u32>,
    gpu_cp_writes: u64,
    completion_labels: u64,
    embedded_labels: u64,
    gpu_label_waits: u64,
    gpu_detile_uploads: u64,
    image_copies: BTreeMap<&'static str, u64>,
}

// Compiler errors can contain generated source and descriptor failures can contain
// guest addresses. Count those failures by category.
fn record_reason(counts: &mut BTreeMap<String, u64>, reason: String) {
    *counts.entry(reason_key(&reason).to_owned()).or_default() += 1;
}

fn reason_key(reason: &str) -> &str {
    [
        "MSL compilation",
        "graphics MSL",
        "compute pipeline",
        "mesh pipeline",
        "GPU command buffer",
        "shader decode",
        "unsupported or unmapped descriptor provenance",
    ]
    .into_iter()
    .find(|prefix| reason.starts_with(prefix))
    .unwrap_or(reason)
}

pub struct MetalGpu {
    device: Device,
    archive: Option<Mutex<archive::Archive>>,
    queues: Mutex<HashMap<QueueId, CommandQueue>>,
    regions: Mutex<Regions>,
    pending_unmaps: AtomicBool,
    pipelines: Mutex<HashMap<PipelineKey, Arc<ComputeEntry>>>,
    counts: Arc<Mutex<Counts>>,
    label_progress: Arc<LabelProgress>,
    front_observes_waits: AtomicBool,
    buffer_writers: Arc<Mutex<BufferWriters>>,
    profile: Profile,
    images: Mutex<image::Cache>,
    attachment_layout: OnceLock<Option<Pipeline>>,
    cp_fill_pipeline: OnceLock<Option<Pipeline>>,
    graphics: Mutex<draw::Cache>,
    render_active: Mutex<()>,
    rendered_colors: Arc<Mutex<BTreeMap<u64, present::RenderedColor>>>,
    events: Mutex<HashMap<QueueId, Retained<ProtocolObject<dyn MTLSharedEvent>>>>,
    presenter: present::Presenter,
}

// Metal devices, queues, buffers and pipeline states are thread-safe.
unsafe impl Send for MetalGpu {}
unsafe impl Sync for MetalGpu {}

fn size([x, y, z]: [u32; 3]) -> MTLSize {
    MTLSize {
        width: x as usize,
        height: y as usize,
        depth: z as usize,
    }
}

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Event = Retained<ProtocolObject<dyn MTLSharedEvent>>;
type RenderedColors = Arc<Mutex<BTreeMap<u64, present::RenderedColor>>>;

// Shared events may be signaled by a completion handler or label observer.
struct Fence(Event);

#[derive(Clone)]
struct ImageFence {
    queue: QueueId,
    event: Event,
    value: u64,
    submitted: Arc<AtomicBool>,
}
unsafe impl Send for Fence {}

#[derive(Clone, Copy, Debug)]
struct ObservedShader {
    program: u64,
    threads: u32,
    groups: Option<[u32; 3]>,
}

struct ObservedCommand {
    queue: QueueId,
    purpose: Option<GpuPurpose>,
    command: Command,
    observed: Arc<()>,
    shaders: Vec<ObservedShader>,
}

// Metal exposes status for polling from threads other than the submitter.
unsafe impl Send for ObservedCommand {}

impl ObservedCommand {
    fn pending(&self) -> bool {
        !matches!(self.command.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }
}

impl Counts {
    fn observe_dependency(&mut self, dependency: PendingGpuDependency) {
        if self.pending_gpu_dependencies.len() >= 4096 {
            self.pending_gpu_dependencies.retain(PendingGpuDependency::pending);
        }
        if self.pending_gpu_dependencies.len() < 4096 {
            self.pending_gpu_dependencies.push(dependency);
        }
    }
}

struct PendingGpuDependency {
    waiter: QueueId,
    producer: QueueId,
    event: Fence,
    value: u64,
    submitted: Option<Arc<AtomicBool>>,
}

impl PendingGpuDependency {
    fn pending(&self) -> bool { self.event.0.signaledValue() < self.value }
}

impl Fence {
    fn signal(self, value: u64) {
        self.0.setSignaledValue(value);
    }
}

struct Completed {
    // None once Metal has run the handler and published the results.
    subscribers: Mutex<Option<Vec<Completion>>>,
    ready: Condvar,
}

impl Completed {
    fn pending(callbacks: Vec<Completion>) -> Self {
        Self { subscribers: Mutex::new(Some(callbacks)), ready: Condvar::new() }
    }

    fn subscribe(&self, callback: Completion) {
        let mut state = self.subscribers.lock().unwrap();
        if let Some(subscribers) = state.as_mut() {
            subscribers.push(callback);
        } else {
            drop(state);
            callback();
        }
    }

    fn publish(&self) {
        let callbacks = self.subscribers.lock().unwrap().take().unwrap();
        self.ready.notify_all();
        for callback in callbacks {
            callback();
        }
    }

    fn wait(&self) {
        drop(self.ready.wait_while(self.subscribers.lock().unwrap(), |state| state.is_some()).unwrap());
    }

    fn is_pending(&self) -> bool {
        self.subscribers.lock().unwrap().is_some()
    }
}

/// Optional timeline for one label page. Timestamps share the process's monotonic clock.
fn traced_labels() -> Option<u64> {
    static PAGE: OnceLock<Option<u64>> = OnceLock::new();
    *PAGE.get_or_init(|| {
        let value = std::env::var("DS_METAL_TRACE_LABEL").ok()?;
        u64::from_str_radix(value.trim_start_matches("0x"), 16).ok()
    })
}

pub fn traces_label(address: u64) -> bool {
    traced_write(address, 1).is_some()
}

/// First traced byte covered by a write, including writes that start outside the window.
pub fn traced_write(address: u64, bytes: u64) -> Option<u64> {
    let start = traced_labels()?;
    let first = address.max(start);
    (first < address.saturating_add(bytes) && first < start.saturating_add(64)).then_some(first)
}

pub fn label_trace_enabled() -> bool {
    traced_labels().is_some()
}

pub fn trace_label(at: Instant, queue: QueueId, address: u64, detail: std::fmt::Arguments<'_>) {
    static START: OnceLock<Instant> = OnceLock::new();
    let start = *START.get_or_init(Instant::now);
    let ms = at.checked_duration_since(start).map_or_else(
        || -start.duration_since(at).as_secs_f64() * 1000.0,
        |d| d.as_secs_f64() * 1000.0,
    );
    eprintln!("Metal label {ms:.3} ms q{} {address:#x} {detail}", queue.0);
}

#[derive(Default)]
struct LabelProgress {
    generation: Mutex<u64>,
    ready: Condvar,
}

impl LabelProgress {
    fn notify(&self) {
        let mut generation = self.generation.lock().unwrap();
        *generation = generation.wrapping_add(1);
        self.ready.notify_all();
    }

    fn wait(&self) {
        let generation = self.generation.lock().unwrap();
        let before = *generation;
        // CPU stores and direct shader writes can change a label without a
        // completion notification. Observe those on the next timed probe.
        let _ = self.ready.wait_timeout_while(generation, std::time::Duration::from_micros(100),
            |current| *current == before);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuPurpose {
    Upload,
    Writeback,
    ImageAlias,
    Draw,
    Dispatch,
    CommandProcessor,
}

impl GpuPurpose {
    fn label(self) -> &'static str {
        match self {
            Self::Upload => "Image detile and upload",
            Self::Writeback => "Image retile and writeback",
            Self::ImageAlias => "GPU image alias copies",
            Self::Draw => "Guest draws",
            Self::Dispatch => "Guest dispatches",
            Self::CommandProcessor => "Command processor",
        }
    }
}

fn profile_gpu_purposes() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DS_METAL_GPU_PURPOSES").is_some())
}

struct Span<'a> {
    id: QueueId,
    queue: CommandQueue,
    device: &'a Device,
    label_progress: Arc<LabelProgress>,
    counts: Arc<Mutex<Counts>>,
    rendered_colors: RenderedColors,
    pending_colors: Vec<(u64, present::RenderedColor)>,
    callbacks: Vec<Completion>,
    successful: Vec<Completion>,
    ordered: Vec<Completion>,
    cb: Option<Command>,
    purpose: Option<GpuPurpose>,
    in_flight: Option<(Command, Arc<Completed>)>,
    gate: Option<(Event, u64)>,
    guest_wait: Option<Arc<Completed>>,
    cp_writes: Vec<Range<u64>>,
    buffer_writers: Arc<Mutex<BufferWriters>>,
    buffer_writer: Option<Arc<()>>,
    has_shader_writes: bool,
    traced_writes: Vec<u64>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    bound_regions: Option<Buffer>,
    render: Option<draw::Pass>,
    render_images: Vec<Arc<image::Bound>>,
    snapshots: Vec<Buffer>,
    command_buffer_wait_ns: u64,
    gpu_detile_uploads: u64,
    image_fence: Option<ImageFence>,
    signal_images: bool,
    image_dependencies: Vec<ImageFence>,
    observed_shaders: Vec<ObservedShader>,
}

impl<'a> Span<'a> {
    fn new(gpu: &'a MetalGpu, queue: QueueId) -> Self {
        Self {
            id: queue,
            queue: gpu.queue(queue),
            device: &gpu.device,
            label_progress: gpu.label_progress.clone(),
            counts: gpu.counts.clone(),
            rendered_colors: gpu.rendered_colors.clone(),
            pending_colors: Vec::new(),
            callbacks: Vec::new(),
            successful: Vec::new(),
            ordered: Vec::new(),
            cb: None,
            purpose: None,
            in_flight: None,
            gate: None,
            guest_wait: None,
            cp_writes: Vec::new(),
            buffer_writers: gpu.buffer_writers.clone(),
            buffer_writer: None,
            has_shader_writes: false,
            traced_writes: Vec::new(),
            encoder: None,
            bound_regions: None,
            render: None,
            render_images: Vec::new(),
            snapshots: Vec::new(),
            command_buffer_wait_ns: 0,
            gpu_detile_uploads: 0,
            image_fence: None,
            signal_images: false,
            image_dependencies: Vec::new(),
            observed_shaders: Vec::new(),
        }
    }

    fn command_buffer(&mut self, purpose: GpuPurpose) -> &ProtocolObject<dyn MTLCommandBuffer> {
        if profile_gpu_purposes() && self.purpose != Some(purpose) {
            // Submit without a CPU wait. Buffers retain their original queue order.
            self.submit_buffer();
            self.purpose = Some(purpose);
        }
        let cb = self.cb.get_or_insert_with(|| {
            let cb = self.queue.commandBuffer().expect("Metal command buffer");
            if let Some(purpose) = self.purpose {
                cb.setLabel(Some(&NSString::from_str(purpose.label())));
            }
            if let Some((event, value)) = self.gate.take() {
                if event.signaledValue() < value {
                    cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*event), value);
                }
            }
            cb
        });
        for fence in self.image_dependencies.drain(..) {
            if fence.event.signaledValue() < fence.value {
                cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*fence.event), fence.value);
                if profile_gpu_purposes() {
                    let mut counts = self.counts.lock().unwrap();
                    counts.observe_dependency(PendingGpuDependency {
                        waiter: self.id, producer: fence.queue, event: Fence(fence.event), value: fence.value,
                        submitted: Some(fence.submitted),
                    });
                }
            }
        }
        cb
    }

    fn mark_image_write(&mut self) -> ImageFence {
        debug_assert!(self.cb.is_some());
        let fence = self.image_fence.get_or_insert_with(|| ImageFence {
            queue: self.id, event: self.device.newSharedEvent().expect("image completion event"), value: 1,
            submitted: Arc::default(),
        });
        self.signal_images = true;
        fence.clone()
    }

    fn wait_for_image(&mut self, fence: &ImageFence) -> Result<(), String> {
        if self.id != fence.queue && fence.event.signaledValue() < fence.value {
            self.end_pass()?;
            // Submit the signal for our earlier writes before waiting on a
            // queue that may in turn be waiting for those writes.
            self.submit_buffer();
            if !self.image_dependencies.iter().any(|pending| std::ptr::eq(&*pending.event, &*fence.event) && pending.value == fence.value) {
                self.image_dependencies.push(fence.clone());
            }
        }
        Ok(())
    }

    fn encoder(&mut self, purpose: GpuPurpose) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        if self.encoder.is_none() {
            let encoder = self.command_buffer(purpose)
                .computeCommandEncoder().expect("Metal compute encoder");
            if profile_gpu_purposes() {
                encoder.setLabel(Some(&NSString::from_str(purpose.label())));
            }
            self.encoder = Some(encoder);
        }
        self.encoder.as_deref().unwrap()
    }

    fn end_encoding(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            encoder.endEncoding();
            self.bound_regions = None;
        }
    }

    fn track_buffer_write(&mut self, range: Range<u64>) {
        if self.cb.is_some() {
            let writer = self.buffer_writer.get_or_insert_with(|| Arc::new(()));
            let mut pending = self.buffer_writers.lock().unwrap();
            pending.collect();
            pending.0.push((Arc::downgrade(writer), range));
        }
    }

    fn cp_write(&mut self, mut write: Range<u64>) {
        self.track_buffer_write(write.clone());
        if self.cp_writes.len() == 64 {
            // A command stream with only CP packets need not visit cpu_program.
            // Bound its bookkeeping while keeping the pending range conservative.
            for earlier in self.cp_writes.drain(..) {
                write.start = write.start.min(earlier.start);
                write.end = write.end.max(earlier.end);
            }
        }
        self.cp_writes.push(write);
    }

    fn clear_completed_writes(&mut self) {
        if self.cb.is_none() && self.in_flight.as_ref().is_none_or(|(_, done)| !done.is_pending()) {
            self.cp_writes.clear();
            self.has_shader_writes = false;
        }
    }

    fn can_observe_label(&mut self, start: u64, bytes: u64) -> bool {
        self.clear_completed_writes();
        let end = start.saturating_add(bytes);
        !self.has_shader_writes
            && self.guest_wait.as_ref().is_none_or(|done| !done.is_pending())
            && !self.cp_writes.iter().any(|write| write.start < end && start < write.end)
    }

    fn cpu_program(&mut self, start: u64, end: u64) -> Result<(), String> {
        // The instruction decoder reads guest memory on the CPU. Pending
        // WRITE_DATA and RELEASE_MEM writes may publish instructions there.
        self.clear_completed_writes();
        if self.guest_wait.is_some() || self.cp_writes.iter().any(|write| write.start < end && start < write.end) {
            self.finish("program read")?;
        }
        Ok(())
    }

    fn end_pass(&mut self) -> Result<(), String> {
        if let Some(pass) = self.render.take() {
            pass.end(self)?;
        }
        Ok(())
    }

    fn finish(&mut self, reason: &'static str) -> Result<(), String> {
        self.end_pass()?;
        self.finish_buffer(reason)
    }

    fn submit_buffer(&mut self) {
        self.end_encoding();
        let Some(cb) = self.cb.take() else { return };
        let purpose = self.purpose.take();
        let image_signal = std::mem::take(&mut self.signal_images).then(|| {
            let fence = self.image_fence.as_mut().unwrap();
            cb.encodeSignalEvent_value(ProtocolObject::from_ref(&*fence.event), fence.value);
            let signal = fence.clone();
            fence.value += 1;
            fence.submitted = Arc::default();
            signal
        });
        let submitted = image_signal.as_ref().map(|fence| fence.submitted.clone());
        if let Some(writer) = self.buffer_writer.take() {
            self.callbacks.push(Box::new(move || drop(writer)));
        }
        let completed = Arc::new(Completed::pending(std::mem::take(&mut self.callbacks)));
        let successful = Arc::new(Mutex::new(std::mem::take(&mut self.successful)));
        let ordered = Arc::new(Mutex::new(std::mem::take(&mut self.ordered)));
        let previous = self.in_flight.as_ref().map(|(_, done)| done.clone());
        let state = completed.clone();
        let counts = self.counts.clone();
        let label_progress = self.label_progress.clone();
        let rendered_colors = self.rendered_colors.clone();
        let colors = std::mem::take(&mut self.pending_colors);
        let images = std::mem::take(&mut self.render_images);
        let snapshots = std::mem::take(&mut self.snapshots);
        let traced = std::mem::take(&mut self.traced_writes);
        let id = self.id;
        let commit = Instant::now();
        let observe = profile_gpu_purposes().then(Arc::default);
        let observed = observe.clone();
        let handler = block2::RcBlock::new(move |buffer: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let buffer = unsafe { buffer.as_ref() };
            // Indirect GPU addresses do not themselves retain their backing.
            let _retained = &snapshots;
            let ok = buffer.status() == MTLCommandBufferStatus::Completed;
            let mut clock = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            if !traced.is_empty() {
                unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut clock); }
            }
            let complete = Instant::now();
            let mut c = counts.lock().unwrap();
            if let Some(observed) = &observed {
                c.pending_commands.retain(|command| !Arc::ptr_eq(&command.observed, observed));
            }
            let start = buffer.GPUStartTime();
            let end = buffer.GPUEndTime();
            if start > 0.0 && end.is_finite() && end >= start {
                let ns = ((end - start) * 1e9) as u64;
                c.gpu_ns += ns;
                if let Some(purpose) = purpose {
                    *c.gpu_purpose_ns.entry(purpose.label()).or_default() += ns;
                }
            }
            if !ok {
                let error = (purpose.map_or("mixed", GpuPurpose::label), buffer.error().map_or(0, |error| error.code()));
                c.first_gpu_error.get_or_insert(error);
                *c.gpu_errors.entry(error).or_default() += 1;
                record_reason(&mut c.errors, "GPU command buffer".into());
            }
            drop(c);
            for &address in &traced {
                trace_label(commit, id, address, format_args!("commit"));
                let now = clock.tv_sec as f64 + clock.tv_nsec as f64 * 1e-9;
                if let Some(gpu_end) = std::time::Duration::try_from_secs_f64(now - end).ok()
                    .filter(|delay| *delay < std::time::Duration::from_secs(1))
                    .and_then(|delay| complete.checked_sub(delay))
                    .filter(|end| *end >= commit)
                {
                    trace_label(gpu_end, id, address, format_args!("GPU end"));
                }
                let gpu_ms = (end - start) * 1000.0;
                trace_label(complete, id, address, format_args!("completion callback GPU duration {gpu_ms:.3} ms"));
            }
            // The native encoders retain GPU resources, but samplers in
            // resource-ID tables are referenced only by their numeric IDs.
            if !ok {
                if let Some(fence) = &image_signal {
                    fence.event.setSignaledValue(fence.event.signaledValue().max(fence.value));
                }
                for images in &images {
                    images.invalidate_refills();
                }
            }
            // Metal can invoke handlers on different threads. Publish CPU-visible
            // results in the order the queue submitted the buffers.
            let state = state.clone();
            let colors = colors.clone();
            let rendered_colors = rendered_colors.clone();
            let label_progress = label_progress.clone();
            let successful = successful.clone();
            let ordered = ordered.clone();
            let publish: Completion = Box::new(move || {
                if ok {
                    if !colors.is_empty() {
                        rendered_colors.lock().unwrap().extend(colors);
                    }
                    let callbacks = std::mem::take(&mut *successful.lock().unwrap());
                    for callback in callbacks { callback(); }
                }
                let callbacks = std::mem::take(&mut *ordered.lock().unwrap());
                for callback in callbacks { callback(); }
                label_progress.notify();
                state.publish();
            });
            if let Some(previous) = &previous {
                previous.subscribe(publish);
            } else {
                publish();
            }
        });
        unsafe { cb.addCompletedHandler(block2::RcBlock::as_ptr(&handler)); }
        {
            let mut counts = self.counts.lock().unwrap();
            counts.command_buffers += 1;
            if let Some(observed) = observe {
                let shaders = std::mem::take(&mut self.observed_shaders);
                counts.pending_commands.push(ObservedCommand { queue: id, purpose, command: cb.clone(), observed, shaders });
            }
        }
        cb.commit();
        if let Some(submitted) = submitted { submitted.store(true, Ordering::Release); }
        self.in_flight = Some((cb, completed));
    }

    fn finish_buffer(&mut self, reason: &'static str) -> Result<(), String> {
        self.submit_buffer();
        if let Some(label) = self.guest_wait.take() {
            if label.is_pending() {
                let started = Instant::now();
                label.wait();
                let ns = started.elapsed().as_nanos() as u64;
                self.command_buffer_wait_ns += ns;
                let mut counts = self.counts.lock().unwrap();
                counts.cpu_label_waits += 1;
                counts.cpu_label_wait_ns += ns;
            }
            self.gate = None;
        }
        if let Some((cb, completed)) = self.in_flight.take() {
            self.cp_writes.clear();
            self.has_shader_writes = false;
            if completed.is_pending() {
                let started = Instant::now();
                *self.counts.lock().unwrap().live_wait_reasons.entry(reason).or_default() += 1;
                cb.waitUntilCompleted();
                if completed.is_pending() {
                    *self.counts.lock().unwrap().live_wait_reasons.entry("completion callback").or_default() += 1;
                    completed.wait();
                    let mut counts = self.counts.lock().unwrap();
                    let live = counts.live_wait_reasons.get_mut("completion callback").unwrap();
                    *live -= 1;
                    if *live == 0 { counts.live_wait_reasons.remove("completion callback"); }
                }
                let ns = started.elapsed().as_nanos() as u64;
                self.command_buffer_wait_ns += ns;
                let mut counts = self.counts.lock().unwrap();
                if let Some(live) = counts.live_wait_reasons.get_mut(reason) {
                    *live -= 1;
                    if *live == 0 { counts.live_wait_reasons.remove(reason); }
                }
                counts.command_buffer_waits += 1;
                counts.command_buffer_wait_ns += ns;
                let (waits, total) = counts.wait_reasons.entry(reason).or_default();
                *waits += 1;
                *total += ns;
            }
            if cb.status() != MTLCommandBufferStatus::Completed {
                return Err("GPU command buffer".into());
            }
        }
        Ok(())
    }

    fn on_complete(&mut self, callback: Completion) {
        if self.cb.is_some() {
            self.callbacks.push(callback);
        } else if self.gate.is_some() && let Some(label) = &self.guest_wait {
            label.subscribe(callback);
        } else if let Some((_, completed)) = &self.in_flight {
            completed.subscribe(callback);
        } else {
            callback();
        }
    }
}

fn archived_compute(
    device: &Device,
    program: &draw::Program,
    launch: &Launch,
    indirect: bool,
    archive: &mut archive::Archive,
) -> Option<Compiled> {
    let code = &*program.words;
    let state_key = archive::compute_state_key(&(code, launch, indirect), code);
    let library = archive.indexed_library(device, &state_key)?;
    let function = library.newFunctionWithName(&NSString::from_str("rdna_main"))?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&function));
    desc.setBinaryArchives(Some(&archive.binaries()));
    let started = std::time::Instant::now();
    let pipeline = device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .ok()?;
    let duration = started.elapsed();
    if pipeline.threadExecutionWidth() != 32 {
        return None;
    }
    let (scratch_per_lane, images) = shader_msl::dispatch_metadata(code, launch, indirect).ok()?;
    archive.hits.push(duration);
    archive.indexed_hits += 1;
    Some(Compiled {
        pipeline,
        scratch_per_lane,
        images,
        buffers: program.buffer_resources(launch.user_sgprs, 0),
    })
}

fn compile_compute(
    device: &Device,
    program: &draw::Program,
    launch: &Launch,
    indirect: bool,
    msl: shader_msl::Msl,
    mut archive: Option<&mut archive::Archive>,
) -> Result<Compiled, String> {
    let code = &*program.words;
    let key = archive::key(&(code, launch, indirect), &msl.source);
    let cached = archive
        .as_ref()
        .and_then(|a| a.libraries(&device, &key, &msl.source));
    if cached.is_none() && archive.as_ref().is_some_and(|a| a.strict) {
        return Err("missing archive library".into());
    }
    let persisted = cached.is_some();
    let library = match cached {
        Some(library) => library,
        None => device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&msl.source),
                Some(&compile_options()),
            )
            .map_err(|e| format!("MSL compilation: {}", e.localizedDescription()))?,
    };
    let function = library
        .newFunctionWithName(&NSString::from_str(msl.entry))
        .ok_or("missing MSL entry")?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&function));
    let mut hit = None;
    let mut indexed = false;
    if let Some(a) = archive.as_mut().filter(|_| persisted) {
        desc.setBinaryArchives(Some(&a.binaries()));
        let started = std::time::Instant::now();
        hit = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok();
        if hit.is_some() {
            a.hits.push(started.elapsed());
            indexed = true;
        } else if a.strict {
            return Err("compute archive miss".into());
        } else {
            indexed = a.compute(&desc);
        }
    }
    let pipeline = match hit {
        Some(p) => p,
        None => device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| format!("compute pipeline: {}", e.localizedDescription()))?,
    };
    if pipeline.threadExecutionWidth() != msl.simd_width as usize {
        return Err("unexpected Metal SIMD width".into());
    }
    if let Some(a) = archive.as_mut().filter(|_| indexed) {
        a.record(
            &archive::compute_state_key(&(code, launch, indirect), code),
            format!(
                "{key} compute {}.metallib {} launch={launch:?} indirect={indirect}",
                key, msl.entry
            ),
        );
    }
    Ok(Compiled {
        pipeline,
        scratch_per_lane: msl.scratch_bytes_per_lane,
        images: msl.images,
        buffers: program.buffer_resources(launch.user_sgprs, 0),
    })
}

struct DispatchState {
    base: u64,
    launch: Launch,
    user: [u32; 16],
    full: bool,
}

impl DispatchState {
    fn read(list: &WorkList, work: &Work, dispatch: Dispatch) -> Self {
            let r = |addr: u32| list.register(work.state, Bank::Shader, ((addr - 0xB000) / 4) as usize);
            let base = (r(0xB830) as u64) << 8 | ((r(0xB834) & 0xff) as u64) << 40;
            let initiator = match dispatch {
                Dispatch::Direct { initiator, .. } | Dispatch::Indirect { initiator, .. } => initiator,
            };
            let rsrc2 = r(0xB84C);
            let launch = Launch {
                user_sgprs: ((rsrc2 >> 1) & 31) as u16,
                rsrc1: r(0xB848),
                rsrc2,
                threads: [r(0xB81C), r(0xB820), r(0xB824)].map(|x| x & 0xffff),
                wave64: initiator & 0x8000 == 0,
            };
        let user = std::array::from_fn(|i| r(0xB900 + i as u32 * 4));
        let full = [r(0xB810), r(0xB814), r(0xB818)] == [0; 3] && r(0xB81C) >> 16 == 0;
        Self { base, launch, user, full }
    }
}

impl MetalGpu {
    pub fn open(cache_dir: Option<std::path::PathBuf>) -> Result<Self, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let archive = cache_dir.and_then(|dir| archive::Archive::open(&device, dir));
        Ok(Self {
            presenter: present::Presenter::new(&device)?,
            events: Mutex::default(),
            device,
            archive: archive.map(Mutex::new),
            queues: Mutex::default(),
            regions: Mutex::default(),
            pending_unmaps: AtomicBool::new(false),
            pipelines: Mutex::default(),
            counts: Arc::default(),
            label_progress: Arc::default(),
            front_observes_waits: AtomicBool::new(false),
            buffer_writers: Arc::default(),
            profile: Profile::default(),
            images: Mutex::default(),
            attachment_layout: OnceLock::new(),
            cp_fill_pipeline: OnceLock::new(),
            graphics: Mutex::default(),
            render_active: Mutex::default(),
            rendered_colors: Arc::default(),
        })
    }

    pub fn set_guest_reader(&self, read: fn(u64, &mut [u8]) -> bool) {
        self.regions.lock().unwrap().guest_reader = Some(read);
    }

    pub fn set_image_write_watch(&self, stamp: fn(u64, u64) -> Option<u64>, epoch: fn() -> u64) {
        self.regions.lock().unwrap().image_write_watch = Some(ImageWriteWatch {
            stamp, epoch, texture_refresh: false,
        });
    }

    /// The runtime seals and orders work before evaluating each memory
    /// wait. Its submitted wait nodes have already passed.
    pub fn use_front_end_waits(&self) {
        self.front_observes_waits.store(true, Ordering::Release);
    }

    pub fn wait_for_label_progress(&self) {
        self.label_progress.wait();
    }

    pub fn flush_archive(&self) {
        if let Some(archive) = &self.archive { archive.lock().unwrap().save(); }
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn memory(&self) -> (u64, u64) {
        (
            self.device.recommendedMaxWorkingSetSize(),
            self.device.currentAllocatedSize() as u64,
        )
    }

    fn queue(&self, q: QueueId) -> CommandQueue {
        self.queues
            .lock()
            .unwrap()
            .entry(q)
            .or_insert_with(|| {
                self.device
                    .newCommandQueue()
                    .expect("a Metal command queue")
            })
            .clone()
    }

    fn compile(&self, program: &draw::Program, launch: &Launch, indirect: bool) -> Result<Compiled, String> {
        let code = &program.words;
        if let Some(a) = self.archive.as_ref() {
            if let Some(compiled) =
                archived_compute(&self.device, program, launch, indirect, &mut a.lock().unwrap())
            {
                return Ok(compiled);
            }
        }
        let msl = if indirect {
            shader_msl::translate_indirect_dispatch(code, launch)
        } else {
            shader_msl::translate_dispatch(code, launch)
        }
        .map_err(|e| e.feature)?;
        compile_compute(
            &self.device,
            program,
            launch,
            indirect,
            msl,
            self.archive
                .as_ref()
                .map(|a| a.lock().unwrap())
                .as_deref_mut(),
        )
    }

    fn dispatch(
        &self,
        span: &mut Span,
        list: &WorkList,
        work: &Work,
        dispatch: Dispatch,
    ) -> Result<(), String> {
        span.end_pass()?;
        let DispatchState { base, launch, user, full } = DispatchState::read(list, work, dispatch);
        let threads = launch.metal_threads().ok_or("workgroup size")?;
        let code = {
            let _timer = Timing::start(&self.profile.pipeline_ns);
            let mut regions = self.regions.lock().unwrap();
            regions.collect();
            regions.program(span, base, "unmapped compute program")?
        };
        if let Dispatch::Direct { groups, .. } = dispatch {
            if full {
                if let Some((address, size, value)) = metadata::full_fill(&code.words, launch, groups, user) {
                    span.finish("metadata fill")?;
                    let _timer = Timing::start(&self.profile.metadata_fill_ns);
                    if self.regions.lock().unwrap().fill_metadata(address, size, value) {
                        return Ok(());
                    }
                }
            }
        }
        let indirect = matches!(dispatch, Dispatch::Indirect { .. });
        let key = (code, launch, indirect);
        let program = key.0.hash;
        let lookup = Timing::start(&self.profile.pipeline_ns);
        let cached = self
            .pipelines
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_default()
            .clone();
        drop(lookup);
        // A cold shader can take seconds to compile. Known unsupported DCC
        // layouts can be refused once their descriptors are available.
        if cached.pipeline.get().is_none() {
            let bindings = cached.images.get_or_init(|| {
                shader_msl::dispatch_metadata(&key.0.words, &launch, indirect)
                    .map(|(_, images)| images)
                    .map_err(|e| e.feature)
            }).as_ref().map_err(Clone::clone)?;
            if !bindings.is_empty() {
                span.finish("initial DCC descriptor validation")?;
                let mut regions = self.regions.lock().unwrap();
                regions.collect();
                let mut images = self.images.lock().unwrap();
                image::validate_dcc_layouts(&mut images, bindings, &regions, &user, base)?;
            }
        }
        let lookup = Timing::start(&self.profile.pipeline_ns);
        let compiled = cached.pipeline
            .get_or_init(|| {
                std::thread::scope(|scope| {
                    scope
                        .spawn(|| autoreleasepool(|_| self.compile(&key.0, &launch, indirect)))
                        .join()
                        .expect("Metal compiler worker")
                })
            })
            .clone()?;
        drop(lookup);
        if threads as usize > compiled.pipeline.maxTotalThreadsPerThreadgroup() {
            return Err("Metal workgroup size".into());
        }
        let scratch = if compiled.scratch_per_lane == 0 {
            None
        } else {
            let Dispatch::Direct { groups, .. } = dispatch else {
                return Err("indirect dispatch scratch".into());
            };
            let bytes = groups
                .into_iter()
                .try_fold(
                    threads as usize * compiled.scratch_per_lane as usize,
                    |n, x| n.checked_mul(x as usize),
                )
                .ok_or("scratch size overflow")?
                .max(4);
            if bytes > self.device.maxBufferLength() {
                return Err("scratch size".into());
            }
            let buffer = self
                .device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or("scratch allocation")?;
            unsafe {
                buffer
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .write_bytes(0, bytes);
            }
            Some(buffer)
        };
        let has_images = !compiled.images.is_empty();
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        let mut cache = (has_images || !compiled.buffers.resources.is_empty()).then(|| self.images.lock().unwrap());
        let accesses = image::buffer_ranges(&compiled.buffers, &regions, &user, base);
        if let Some(cache) = &mut cache {
            regions.retire_images(cache);
            cache.prepare_buffers(span, &accesses)?;
        }
        let mut images = None;
        if let Some(caches) = &mut cache && has_images {
            {
                let _timer = Timing::start(&self.profile.image_prepare_ns);
                images = caches.prepare_device(span, &self.device, &compiled.images, &regions, &user, base)?;
            }
            if images.is_none() {
                drop(cache);
                drop(regions);
                span.finish("compute descriptor preparation")?;
                regions = self.regions.lock().unwrap();
                regions.collect();
                cache = Some(self.images.lock().unwrap());
                let _timer = Timing::start(&self.profile.image_prepare_ns);
                images = cache.as_mut().unwrap().prepare_ordered(span, &self.device, &compiled.images, &regions, &user, base, &[])?;
            }
        }
        let indirect_args = if let Dispatch::Indirect { arguments, .. } = dispatch {
            let address = arguments.resolve(list.control(work.state).dispatch_indirect_base);
            if let Some(cache) = &mut cache {
                cache.give_back(span, &(address..address.saturating_add(12)), image::GiveBack::BufferRead)?;
            } else {
                self.images.lock().unwrap().give_back(span, &(address..address.saturating_add(12)), image::GiveBack::BufferRead)?;
            }
            let (base, region) = regions
                .find(address, 12)
                .ok_or("unmapped indirect arguments")?;
            if address % 4 != 0 {
                return Err("unaligned indirect arguments".into());
            }
            Some((region.buffer.clone(), (address - base) as usize))
        } else {
            None
        };
        let unknown_writes = unresolved_buffer_writes(&compiled.buffers, &accesses);
        let base_table = regions.table(&self.device, &self.profile).ok_or("region table allocation")?;
        let (table, snapshot) = if !unknown_writes
            && let Some((table, snapshot)) = regions.snapshot_table(span, &self.device, &accesses)
        {
            (table, Some(snapshot))
        } else {
            (base_table, None)
        };
        if let (Some(images), Some(cache)) = (&images, &mut cache) {
            cache.encode_uploads(span, images);
        }
        if span.bound_regions.as_ref().is_none_or(|bound| !std::ptr::eq(&**bound, &*table)) {
            let encoder = span.encoder(GpuPurpose::Dispatch);
            unsafe {
                if let Some(resources) = regions.resources.first() {
                    encoder.useResources_count_usage(
                        NonNull::from(resources),
                        regions.resources.len(),
                        MTLResourceUsage::Read | MTLResourceUsage::Write,
                    );
                }
                encoder.setBuffer_offset_atIndex(Some(&table), 0, REGION_BUFFER);
            }
            span.bound_regions = Some(table);
        }
        let encoder = span.encoder(GpuPurpose::Dispatch);
        if let Some(snapshot) = &snapshot {
            encoder.useResource_usage(ProtocolObject::from_ref(&**snapshot), MTLResourceUsage::Read);
        }
        if let Some(images) = &images {
            images.bind(encoder);
        }
        encoder.setComputePipelineState(&compiled.pipeline);
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::new(user.as_ptr() as *mut _).unwrap(),
                64,
                USER_BUFFER,
            );
            encoder.setBytes_length_atIndex(NonNull::from(&base).cast(), 8, CODE_BASE_BUFFER);
            encoder.setBuffer_offset_atIndex(scratch.as_deref(), 0, SCRATCH_BUFFER);
        }
        let local = size([threads, 1, 1]);
        match dispatch {
            Dispatch::Direct { groups, .. } => {
                if !groups.contains(&0) {
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), local);
                }
            }
            Dispatch::Indirect { .. } => {
                let (buffer, offset) = indirect_args.as_ref().unwrap();
                unsafe {
                    encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        buffer, *offset, local);
                }
            }
        }
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers
            | if has_images { MTLBarrierScope::Textures } else { MTLBarrierScope::empty() });
        if profile_gpu_purposes() && span.observed_shaders.len() < 32 {
            let groups = match dispatch { Dispatch::Direct { groups, .. } => Some(groups), _ => None };
            span.observed_shaders.push(ObservedShader { program, threads, groups });
        }
        span.snapshots.extend(snapshot);
        if unknown_writes {
            span.track_buffer_write(0..u64::MAX);
        }
        if let Some(cache) = &mut cache {
            cache.buffer_writes(span, &accesses);
        }
        drop(regions);
        if let Some(mut images) = images {
            if let Some(caches) = &mut cache {
                for range in images.guest_written_ranges() {
                    span.cp_write(range.clone());
                    caches.invalidate(range);
                }
                images.store(caches, Some(span));
            }
            span.render_images.push(Arc::new(images));
        }
        drop(cache);
        Ok(())
    }
}

impl Gpu for MetalGpu {
    fn complete_ticket(&self, ticket: gpu_backend::Ticket) {
        self.event(ticket.queue).setSignaledValue(ticket.seq);
    }

    fn present(
        self: Arc<Self>,
        host: &dyn crate::engine::MetalHost,
        flip: &gpu_backend::FlipItem,
        after: gpu_backend::Ticket,
    ) -> Option<gpu_backend::PresentResult> {
        let surface = host.metal_display(flip)?;
        self.images.lock().unwrap().next_frame();
        if let Some(target) = host.metal_present_target() {
            return Some(autoreleasepool(|_| match self.encode_present(flip.address, surface, &target, after, true) {
                Ok((cb, _)) => {
                    cb.commit();
                    gpu_backend::PresentResult::Presented
                }
                Err(e) => {
                    eprintln!("Metal present: {e}");
                    gpu_backend::PresentResult::Failed
                }
            }));
        }
        let Some(layer) = host.metal_layer() else {
            return Some(gpu_backend::PresentResult::Deferred);
        };
        Some(self.submit_layer(flip.address, surface, layer, after))
    }

    fn mapped(&self, mapping: &MapEvent<'_>) {
        let _timer = Timing::start(&self.profile.mapping_ns);
        if mapping.kind == gpu_backend::MappingKind::Reserved { return; }
        let (base, size) = (mapping.range.start, mapping.range.size);
        if base % 16384 != 0 || size % 16384 != 0 || size == 0 {
            self.counts.lock().unwrap().unaligned += 1;
            eprintln!("Metal: unaligned mapping {base:#x}+{size:#x}");
            return;
        }
        let Some(pointer) = NonNull::new(base as *mut _) else {
            return;
        };
        let Some(buffer) = (unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    size as usize,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }) else {
            eprintln!("Metal: mapping allocation failed for {base:#x}+{size:#x} ({:?}, buffer limit {:#x})", mapping.kind, self.device.maxBufferLength());
            *self
                .counts
                .lock()
                .unwrap()
                .errors
                .entry("mapping allocation".into())
                .or_default() += 1;
            return;
        };
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        self.rendered_colors.lock().unwrap().retain(|&address, _| {
            address < base || address - base >= size
        });
        {
            let mut images = self.images.lock().unwrap();
            regions.retire_images(&mut images);
            images.forget_mapping(&(base..base + size));
        }
        self.graphics.lock().unwrap().invalidate_attachments(&(base..base + size));
        // A batch remap can cover several former suballocations. Leaving
        // one of their old bases in the index shadows the new import even
        // for addresses outside the smaller entry.
        regions.remove_covered(base..base + size);
        if let Some(old) = regions.entries.insert(
            base,
            Region {
                size,
                generation: mapping.generation,
                buffer,
                retire: None,
            },
        ) {
            if old.retire.is_some() {
                regions.retired.push(old);
            }
        }
        regions.table = None;
        regions.resources.clear();
    }

    fn unmapping(&self, mapping: &UnmapEvent<'_>, ready: Box<dyn Fn() -> bool + Send + Sync>) {
        let _timer = Timing::start(&self.profile.mapping_ns);
        let mut regions = self.regions.lock().unwrap();
        // Kept in the table until the work submitted before the unmapping is done: that work
        // may still be recorded after this (held behind a wait). Work submitted later that
        // reaches the range is the title's error, as on the console (a remap replaces it).
        if let Some(r) = regions.entries.get_mut(&mapping.mapping.range.start) {
            // The pre-unmap event has the current VM epoch, not the epoch
            // at which this Metal buffer was installed. Match the extent.
            if r.size == mapping.mapping.range.size {
                r.retire = Some(ready);
                regions.pending_unmaps = true;
                self.pending_unmaps.store(true, Ordering::Release);
            }
        }
        let start = mapping.mapping.range.start;
        self.graphics.lock().unwrap().invalidate_attachments(&(start..start + mapping.mapping.range.size));
        regions.collect();
        regions.retire_images(&mut self.images.lock().unwrap());
    }

    fn make_current(&self, queue: QueueId, range: gpu_backend::GuestRange) -> Result<(), String> {
        autoreleasepool(|_| {
            let mut images = self.images.lock().unwrap();
            let mut span = Span::new(self, queue);
            images.give_back(&mut span, &(range.start..range.start.saturating_add(range.size)), image::GiveBack::CpuRead)?;
            span.finish_buffer("CPU image read")
        })
    }

    fn host_wrote(&self, range: gpu_backend::GuestRange) {
        let range = range.start..range.start.saturating_add(range.size);
        self.images.lock().unwrap().guest_write(&range);
    }

    fn collect_mappings(&self) {
        if !self.pending_unmaps.load(Ordering::Acquire) {
            return;
        }
        let _timer = Timing::start(&self.profile.mapping_ns);
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        self.pending_unmaps.store(regions.pending_unmaps, Ordering::Release);
        if !regions.retired_image_ranges.is_empty() {
            regions.retire_images(&mut self.images.lock().unwrap());
            self.rendered_colors.lock().unwrap().retain(|&address, color| {
                regions.find(address, 1).is_some_and(|(_, region)| region.generation == color.generation)
            });
        }
    }

    fn shut_down(&self) {
        self.presenter.shut_down();
        if let Some(archive) = self.archive.as_ref() {
            archive.lock().unwrap().save();
        }
    }

    fn status(&self, out: &mut String) {
        use std::fmt::Write;
        let mut c = self.counts.lock().unwrap();
        c.pending_gpu_dependencies.retain(PendingGpuDependency::pending);
        c.pending_commands.retain(ObservedCommand::pending);
        let _ = write!(
            out,
            "{} dispatches, {} draws, {} skipped dispatches, {} skipped draws, {} render passes, {} unaligned mappings; GPU span time {} ms, {} command buffers, {} command buffers waited {} ms, {} GPU detile uploads, {} GPU CP writes, {} completion labels, {} GPU label waits; dispatch skip reasons {:?}; draw skip reasons {:?}; other errors {:?}; ",
            c.dispatches, c.draws, c.skipped_dispatches.values().sum::<u64>(),
            c.skipped_draws.values().sum::<u64>(), c.render_passes, c.unaligned,
            c.gpu_ns / 1_000_000, c.command_buffers, c.command_buffer_waits, c.command_buffer_wait_ns / 1_000_000, c.gpu_detile_uploads,
            c.gpu_cp_writes, c.completion_labels, c.gpu_label_waits,
            c.skipped_dispatches, c.skipped_draws, c.errors
        );
        let ms = |ns: &AtomicU64| ns.load(Ordering::Relaxed) / 1_000_000;
        let waits: Vec<_> = c.wait_reasons.iter()
            .map(|(reason, (count, ns))| (reason, count, ns / 1_000_000))
            .collect();
        let _ = write!(out, "{} vertex-route draws; {} embedded command labels; ", c.vertex_draws, c.embedded_labels);
        if !c.live_wait_reasons.is_empty() {
            let _ = write!(out, "active GPU command buffer waits {:?}; ", c.live_wait_reasons);
            let mut queues = std::collections::BTreeSet::new();
            let oldest: Vec<_> = c.pending_commands.iter().filter(|cb| queues.insert(cb.queue.0)).map(|cb| {
                let shaders: Vec<_> = cb.shaders.iter().map(|shader| (shader.program, shader.threads, shader.groups)).collect();
                (cb.queue.0, cb.purpose.map(GpuPurpose::label), cb.command.status().0, shaders)
            }).collect();
            let _ = write!(out, "oldest GPU commands {oldest:?}; ");
        }
        if !c.pending_gpu_dependencies.is_empty() {
            let mut dependencies = BTreeMap::new();
            for dependency in &c.pending_gpu_dependencies {
                let kind = if let Some(submitted) = &dependency.submitted {
                    if submitted.load(Ordering::Acquire) { "submitted image" } else { "unsubmitted image" }
                } else {
                    "CPU label"
                };
                *dependencies.entry((dependency.waiter.0, dependency.producer.0, kind)).or_insert(0u32) += 1;
            }
            let _ = write!(out, "active GPU event dependencies {dependencies:?}; ");
        }
        if let Some(first) = c.first_gpu_error {
            let _ = write!(out, "first GPU buffer error {first:?}; GPU buffer error counts {:?}; ", c.gpu_errors);
        }
        let _ = write!(out, "CPU command buffer wait reasons (count, ms) {waits:?}; {} recorder label waits ({} ms); ",
            c.cpu_label_waits, c.cpu_label_wait_ns / 1_000_000);

        if profile_gpu_purposes() {
            let gpu_ms: Vec<_> = c.gpu_purpose_ns.iter()
                .map(|(purpose, ns)| (purpose, ns / 1_000_000))
                .collect();
            let _ = write!(out, "GPU purpose ms {gpu_ms:?}; image copies {:?}; ", c.image_copies);
        }

        let profile = &self.profile;
        if profile_gpu_purposes() {
            let _ = write!(out, "CPU metadata ms (DCC, HTILE, fills) ({}, {}, {}); ",
                ms(&profile.dcc_ns), ms(&profile.htile_ns), ms(&profile.metadata_fill_ns));
        }
        let _ = write!(
            out,
            "CPU recording {} ms excluding command buffer waits, render lock {} ms, pipeline {} ms, mapping updates {} ms, region tables {} ms, image preparation {} ms, staging writeback {} ms; ",
            ms(&profile.record_ns), ms(&profile.render_lock_ns), ms(&profile.pipeline_ns),
            ms(&profile.mapping_ns), ms(&profile.table_ns), ms(&profile.image_prepare_ns),
            ms(&profile.transfer_ns),
        );
        drop(c);
        if let Ok(images) = self.images.try_lock() {
            let _ = write!(out, "image residency {} hits, {} refill preparations, {} bytes hashed in {} ms; ",
                images.residency_hits, images.residency_refills, images.residency_hash_bytes,
                images.residency_hash_ns / 1_000_000);
        }
        if let Some(a) = self.archive.as_ref().and_then(|a| a.try_lock().ok()) {
            let _ = write!(
                out,
                "archive hits {}, misses {}, indexed hits {}, add errors {}, save errors {}; ",
                a.hits.len(),
                a.misses,
                a.indexed_hits,
                a.add_errors,
                a.save_errors
            );
        }
    }

    fn execute(&self, queue: QueueId, list: &WorkList, nodes: Range<usize>) {
        let mut recorder = recorder::MetalRecorder::new(self, queue);
        recorder.execute(list, nodes);
        recorder.synchronize("synchronous execute");
    }

    fn recorder(&self, queue: QueueId) -> Option<Box<dyn Recorder + '_>> {
        Some(Box::new(recorder::MetalRecorder::new(self, queue)))
    }
}

#[cfg(test)]
#[test]
fn batch_remap_replaces_shadowing_imports() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let region = |size: usize, generation| Region {
        size: size as u64,
        generation,
        buffer: device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap(),
        retire: None,
    };
    let mut regions = Regions::default();
    regions.entries.insert(0x4000, region(0x4000, 1));
    regions.entries.insert(0xc000, region(0x4000, 1));
    regions.entries.insert(0x20000, region(0x4000, 1));
    regions.remove_covered(0..0x10000);
    regions.entries.insert(0, region(0x10000, 2));
    assert_eq!(regions.find(0x8000, 4).unwrap().1.generation, 2);
    assert_eq!(regions.find(0xd000, 4).unwrap().1.generation, 2);
    assert_eq!(regions.find(0x20000, 4).unwrap().1.generation, 1);
}
