//! `hal::GpuBackend` on Metal 4: compute pipelines, bindings, command buffers, transfers,
//! barriers, timelines, fences and timestamps. Graphics pipelines, render passes and draws are in
//! `render`.
//!
//! **Handles.** Every handle is an id into a handle table (`Table<Box<..>>`, the tables the
//! resource part keeps its Metal objects in), 0 being null.
//!
//! **Command buffers.** A `Cmd` is an `MTL4CommandBuffer` with its own `MTL4CommandAllocator`
//! (an allocator serves one command buffer at a time while encoding, so each `Cmd` has one; a
//! `CmdPool` is the list of its `Cmd`s, and resetting the pool resets each allocator). `begin`
//! resets the allocator (an implicit reset, as Vulkan pools with RESET_COMMAND_BUFFER allow).
//! Copies, fills, updates and dispatches go on one `MTL4ComputeCommandEncoder` (Metal 4 merged the
//! blit encoder into it), kept open across commands. Image clears and blits run as short render
//! passes (load action clear; a fullscreen triangle sampling the source), which close it.
//!
//! **Upload ring.** Each `Cmd` allocates the bytes it writes on the CPU (argument buffers, push
//! constants, base workgroups, `update_buffer` data) from 256 KiB shared buffers taken from a
//! process-wide free list and given back when the `Cmd` is reset or begun again (larger requests
//! get a buffer of their own).
//!
//! **Bindings.** Push bindings and descriptor sets are kept on the CPU as values per binding
//! (buffers: GPU address + offset; images and samplers: `gpuResourceID`). At each dispatch the
//! bound pipeline's argument buffer (its layout from `shader::reflect`: set-0 bindings in binding
//! order, 8 bytes per descriptor) is written into the ring and its address set at argument-table
//! index 0; the push constants (one 256-byte block per `Cmd`, as Vulkan keeps them across binds)
//! at index 1; the base workgroup (`dispatch_base` pipelines) at index 2. Metal 4 argument tables
//! have no inline bytes (`setBytes`), so these go through the ring too. The encoder snapshots the
//! table at each dispatch. A binding that is null or missing gets a stand-in, as Vulkan's null
//! descriptors read zero: a 64 KiB zero buffer, a 1x1 zero texture of the slot's type and
//! component kind, or a nearest sampler. (Writes through a null storage binding land in the
//! stand-in; Vulkan drops them.)
//!
//! **Barriers.** Resources are untracked, so `barrier` must order the work. Its stages map onto
//! `MTLStages` conservatively (`stages`). In the open encoder it encodes an encoder barrier
//! (ordering this encoder's earlier work) and a queue barrier (earlier encoders and command
//! buffers); every encoder opened later in the same command buffer starts with a queue barrier
//! after all stages any barrier named so far. Layouts are ignored.
//!
//! **Synchronisation.** Timelines and fences are `MTLSharedEvent`s; a fence is an event and the
//! value its last submission signals. `submit` commits the residency set, then queues the waits,
//! the command buffers and the signals. Copy and compute queues are the main queue. GPU errors come
//! back through each commit's feedback block; after one, waits and `fence_status` return Err
//! (device loss for the contract). Waits check for it every 100 ms.
//!
//! **Timestamps.** An `MTL4CounterHeap` of timestamps per query pool, written by the command
//! buffer between encoders (Apple GPUs time at encoder boundaries; an encoder's own relaxed
//! timestamps were measured out of order with the work around them), so a timestamp closes the
//! open encoder. Read on the CPU as ticks; `timestamp_period` from the device's timestamp
//! frequency. `reset_queries` invalidates the range at record time (Metal has no GPU-side reset);
//! unwritten or invalidated entries read as not available (0). `query_ticks(wait)` polls (at most
//! 10 s): a counter heap cannot be waited on.
//!
//! **Memory.** Unified memory: the budget is the device's recommended working set, with no host
//! fallback; the fault-report range notes are not kept (no fault reports on Metal yet).
//!
//! **Diagnostics.** Labels (DS_GPU_LABELS=1) are command-buffer debug groups, pushed between
//! encoders. No GPU checkpoints.

use super::super::shader::{self, ImageDimKind, ImageShape, SampleKind, SlotKind};
use super::*;
use crate::gpu::hal::{
    BindPoint, BindingDesc, Built, ComputeBuild, GfxBuild, StageKind, Timelines, BufferCopy, BufferImageCopy, ClearAttachment, ClearColor, CompareOp, ComputeDesc, CullMode, DescKind, Extent3D, Filter, FrontFace, GfxDesc, GpuBackend,
    ImageBarrier, ImageBlit, ImageCopy, IndexType, Layout, MemoryBarrier, PushRange, Queue, Rect, RenderingDesc, ShaderStages, Stages, StencilFace, StencilOp, Topology, Viewport, Wait,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue, MTL4ComputeCommandEncoder, MTL4CounterHeap,
    MTL4CounterHeapDescriptor, MTL4CounterHeapType, MTL4RenderCommandEncoder, MTL4RenderPassDescriptor, MTL4VisibilityOptions, MTLBlitOption, MTLClearColor,
    MTLCompileOptions, MTLComputePipelineState, MTLLanguageVersion, MTLLibrary, MTLLoadAction, MTLMathMode, MTLOrigin, MTLPrimitiveType, MTLRegion, MTLRenderPipelineDescriptor,
    MTLRenderPipelineState, MTLRenderStages, MTLResourceID, MTLSharedEvent, MTLSize, MTLStages, MTLStoreAction, MTLViewport,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex as StdMutex};
use std::sync::atomic::AtomicBool;

// ---- handles and what they hold ----------------------------------------------------------------

handle!(
    /// A set layout: its bindings and whether it is pushed.
    BindLayout
);
handle!(
    /// A pipeline layout: its set layout and push constant size.
    PipelineLayout
);
handle!(
    /// A compute pipeline (graphics pipelines are not built yet).
    Pipeline
);
handle!(
    /// A command buffer being recorded (`Cmd` in the module docs).
    Cmd
);
handle!(
    /// The command buffers allocated from it.
    CmdPool
);
handle!(
    /// An event and the value its last submission signals.
    Fence
);
handle!(
    /// A shared event.
    Timeline
);
handle!(
    /// A timestamp counter heap.
    QueryPool
);
handle!(
    /// The sets allocated from it.
    DescPool
);
handle!(
    /// Binding values on the CPU.
    DescSet
);

/// A range of a buffer bound to a shader.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferRange {
    pub buffer: Buffer,
    pub offset: u64,
    pub range: u64,
}

/// An image view or a sampler bound to a shader, with its `gpuResourceID` (0: null).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ImageBinding {
    pub view: ImageView,
    pub sampler: Sampler,
    pub id: u64,
}

struct BindLayoutData {
    bindings: Vec<BindingDesc>,
    push: bool,
}

struct PipelineLayoutData {
    set: Option<BindLayout>,
    /// Bytes of push constants (the ranges' end).
    push_size: u32,
}

/// A compiled compute stage, shared by every pipeline made from the same SPIR-V.
struct Compiled {
    state: Mtl<dyn MTLComputePipelineState>,
    layout: shader::Layout,
    local: MTLSize,
    push_constants: bool,
    dispatch_base: bool,
    /// The SIMD-group width (32 on Apple GPUs).
    simd: usize,
}
// Pipeline states are immutable and thread-safe.
unsafe impl Send for Compiled {}
unsafe impl Sync for Compiled {}

struct PipelineData {
    /// A compute pipeline.
    compiled: Option<Arc<Compiled>>,
    /// A graphics pipeline.
    gfx: Option<Arc<render::Gfx>>,
    push_size: u32,
}

/// Values per binding (array elements in order), sorted by binding.
type Values = Vec<(u32, Vec<u64>)>;

struct DescPoolData {
    sets: Mutex<Vec<u64>>,
}

struct DescSetData {
    values: Mutex<Values>,
}

struct CmdPoolData {
    cmds: Mutex<Vec<u64>>,
}

struct FenceData {
    event: Mtl<dyn MTLSharedEvent>,
    /// Done once the event reaches it.
    target: AtomicU64,
}

struct TimelineData {
    event: Mtl<dyn MTLSharedEvent>,
}

/// A query pool: `n` entries from `base` of a shared counter heap (`COUNTER_HEAPS`).
struct QueryPoolData {
    heap: Mtl<dyn MTL4CounterHeap>,
    slab: usize,
    base: u32,
    n: u32,
}

/// Entries in one timestamp counter heap (Metal refuses more: "Requested Heap size is too
/// large (requested 16384 max is 4096)", M4 Max).
const COUNTER_HEAP_ENTRIES: u32 = 4096;
/// The most counter heaps this process makes. Metal's are scarce across the whole system:
/// one a pool (two per batch slot with DS_PROFILE_GPU) ran out and hung the Mac until its
/// watchdog reset it, 2026-12-08. Pools past these are refused (their slots go untimed).
const COUNTER_HEAP_LIMIT: usize = 8;

/// The timestamp counter heaps the query pools are carved from. Metal allows a process few
/// counter heaps: one heap a pool (two per batch slot of every executor with the profiler on)
/// ran out, "Cannot create heap; there are too many heaps already allocated in this process",
/// and the executors it failed never started (2026-12-09).
struct CounterSlab {
    heap: Mtl<dyn MTL4CounterHeap>,
    /// Entries handed out from the start (never taken back but through `free`).
    used: u32,
    /// Ranges of destroyed pools, (base, n).
    free: Vec<(u32, u32)>,
}
// (Metal's counter heaps are safe to use from any thread, as its other resources.)
unsafe impl Send for CounterSlab {}
static COUNTER_HEAPS: StdMutex<Vec<CounterSlab>> = StdMutex::new(Vec::new());

struct CmdState {
    pool: u64,
    rec: Mutex<Rec>,
}

static BIND_LAYOUTS: Table<Box<BindLayoutData>> = Table::new();
static PIPELINE_LAYOUTS: Table<Box<PipelineLayoutData>> = Table::new();
static PIPELINES: Table<Box<PipelineData>> = Table::new();
static DESC_POOLS: Table<Box<DescPoolData>> = Table::new();
static DESC_SETS: Table<Box<DescSetData>> = Table::new();
static CMD_POOLS: Table<Box<CmdPoolData>> = Table::new();
static CMDS: Table<Box<CmdState>> = Table::new();
static FENCES: Table<Box<FenceData>> = Table::new();
static TIMELINES: Table<Box<TimelineData>> = Table::new();
static QUERY_POOLS: Table<Box<QueryPoolData>> = Table::new();

fn insert<T>(t: &Table<Box<T>>, v: T, what: &str) -> Result<u64, String> {
    t.insert(Box::new(v), [0, 0]).map_err(|_| format!("too many {what}"))
}

/// Logs a message the first time it comes up.
macro_rules! once {
    ($($t:tt)*) => {{
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            crate::warn!($($t)*);
        }
    }};
}

// ---- the upload ring ---------------------------------------------------------------------------

const RING_CHUNK: u64 = 256 << 10;
/// Alignment of argument buffers, push constants and staged data (Apple GPUs need 4 for
/// constant buffers; 64 keeps each allocation on its own cache line).
const RING_ALIGN: u64 = 64;

struct Chunk {
    buf: OwnedBuffer<Metal>,
    gpu: u64,
}
// The mapping is ours alone while a `Cmd` holds the chunk.
unsafe impl Send for Chunk {}

static FREE_CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());

/// Space in the ring: the mapping, its GPU address, and the buffer and offset holding it.
#[derive(Clone, Copy)]
struct Alloc {
    ptr: *mut u8,
    gpu: u64,
    buffer: Buffer,
    offset: u64,
}

#[derive(Default)]
struct Ring {
    chunks: Vec<Chunk>,
    used: u64,
}

impl Ring {
    fn alloc(&mut self, size: u64, align: u64) -> Alloc {
        let size = size.max(1);
        if let Some(c) = self.chunks.last() {
            let off = self.used.next_multiple_of(align);
            if off + size <= c.buf.size {
                self.used = off + size;
                return Alloc { ptr: unsafe { c.buf.ptr.add(off as usize) }, gpu: c.gpu + off, buffer: c.buf.buffer, offset: off };
            }
        }
        let c = if size <= RING_CHUNK { FREE_CHUNKS.lock().unwrap().pop() } else { None };
        let c = c.unwrap_or_else(|| {
            let buf = Metal::create_buffer(size.max(RING_CHUNK), BufUsage::STORAGE, Placement::Upload).expect("Metal: upload ring chunk");
            Chunk { gpu: buffer_gpu_address(buf.buffer), buf }
        });
        let a = Alloc { ptr: c.buf.ptr, gpu: c.gpu, buffer: c.buf.buffer, offset: 0 };
        self.chunks.push(c);
        self.used = size;
        a
    }

    fn write(&mut self, data: &[u8]) -> Alloc {
        let a = self.alloc(data.len() as u64, RING_ALIGN);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), a.ptr, data.len()) };
        a
    }

    fn recycle(&mut self) {
        let mut free = FREE_CHUNKS.lock().unwrap();
        for c in self.chunks.drain(..) {
            if c.buf.size == RING_CHUNK { free.push(c) } else { Metal::destroy_buffer(c.buf) }
        }
        self.used = 0;
    }
}

// ---- stand-ins for null bindings -----------------------------------------------------------------

struct Nulls {
    /// Read by null uniform buffers (never written).
    buffer: OwnedBuffer<Metal>,
    gpu: u64,
    /// Null storage buffers (writes through them land here).
    storage: OwnedBuffer<Metal>,
    storage_gpu: u64,
    sampler: u64,
    /// By shape and whether the slot is a storage image.
    textures: Mutex<HashMap<(ImageShape, bool), u64>>,
    keep: Mutex<Vec<Mtl<dyn MTLTexture>>>,
}
unsafe impl Send for Nulls {}
unsafe impl Sync for Nulls {}

const NULL_BUFFER_SIZE: u64 = 64 << 10;

fn nulls() -> &'static Nulls {
    static N: OnceLock<Nulls> = OnceLock::new();
    N.get_or_init(|| {
        let zeroed = || {
            let b = Metal::create_buffer(NULL_BUFFER_SIZE, BufUsage::STORAGE, Placement::Host).expect("Metal: null buffer");
            unsafe { b.ptr.write_bytes(0, NULL_BUFFER_SIZE as usize) };
            b
        };
        let (buffer, storage) = (zeroed(), zeroed());
        let s = Metal::create_sampler(&nearest_sampler(crate::gpu::hal::AddressMode::ClampToEdge)).expect("Metal: null sampler");
        Nulls {
            gpu: buffer_gpu_address(buffer.buffer),
            storage_gpu: buffer_gpu_address(storage.buffer),
            buffer,
            storage,
            sampler: sampler_resource_id(s),
            textures: Mutex::new(HashMap::new()),
            keep: Mutex::new(Vec::new()),
        }
    })
}

fn nearest_sampler(a: crate::gpu::hal::AddressMode) -> SamplerDesc {
    SamplerDesc { mag: Filter::Nearest, min: Filter::Nearest, mip: Filter::Nearest, address: [a; 3], lod_bias: 0.0, min_lod: 0.0, max_lod: 16.0, anisotropy: None, compare: None, border: crate::gpu::hal::BorderColor::TransparentBlack }
}

/// A 1x1 zero texture of `shape` (shared storage, readable and writable; storage slots get their
/// own).
fn null_texture(shape: ImageShape, storage: bool) -> u64 {
    let n = nulls();
    let mut t = n.textures.lock().unwrap();
    if let Some(id) = t.get(&(shape, storage)) {
        return *id;
    }
    let (ty, slices) = match shape.dim {
        ImageDimKind::D1 => (MTLTextureType::Type1D, 1),
        ImageDimKind::D2 => (MTLTextureType::Type2D, 1),
        ImageDimKind::D2Array => (MTLTextureType::Type2DArray, 1),
        ImageDimKind::D3 => (MTLTextureType::Type3D, 1),
        ImageDimKind::Cube => (MTLTextureType::TypeCube, 6),
        ImageDimKind::CubeArray => (MTLTextureType::TypeCubeArray, 6),
    };
    let pf = match shape.sample {
        SampleKind::Float => MTLPixelFormat::RGBA8Unorm,
        SampleKind::Uint => MTLPixelFormat::R32Uint,
        SampleKind::Sint => MTLPixelFormat::R32Sint,
    };
    let td = MTLTextureDescriptor::new();
    td.setTextureType(ty);
    td.setPixelFormat(pf);
    unsafe {
        td.setWidth(1);
        td.setHeight(1);
        td.setDepth(1);
        td.setArrayLength(1);
        td.setMipmapLevelCount(1);
    }
    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    td.setStorageMode(MTLStorageMode::Shared);
    td.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
    let tex = device().dev.newTextureWithDescriptor(&td).expect("Metal: null texture");
    let zero = [0u8; 16];
    for slice in 0..slices {
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 1, height: 1, depth: 1 } };
        unsafe { tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(region, 0, slice, NonNull::new(zero.as_ptr() as *mut c_void).unwrap(), 16, 16) };
    }
    resident_add(tex.as_ref());
    let id = tex.gpuResourceID().to_raw();
    n.keep.lock().unwrap().push(tex);
    t.insert((shape, storage), id);
    id
}

fn null_value(slot: &shader::Slot) -> u64 {
    match slot.kind {
        SlotKind::UniformBuffer => nulls().gpu,
        SlotKind::Buffer => nulls().storage_gpu,
        SlotKind::Sampler => nulls().sampler,
        SlotKind::Texture | SlotKind::StorageTexture => null_texture(slot.image.unwrap_or(ImageShape { dim: ImageDimKind::D2, sample: SampleKind::Float }), slot.kind == SlotKind::StorageTexture),
    }
}

// ---- recording state ---------------------------------------------------------------------------

enum Enc {
    None,
    Compute(Mtl<dyn MTL4ComputeCommandEncoder>),
    /// The encoder of the current render pass (`Rec::pass`).
    Render(Mtl<dyn MTL4RenderCommandEncoder>),
}

#[derive(Default)]
struct Binds {
    pipeline: Option<Arc<Compiled>>,
    /// The bound set (raw `DescSet`), when it is more recent than the pushed values.
    set: u64,
    pushed: Values,
    /// The layout `pushed` was pushed with.
    pushed_layout: u64,
}

struct Rec {
    cb: Mtl<dyn MTL4CommandBuffer>,
    alloc: Mtl<dyn MTL4CommandAllocator>,
    /// Compute dispatches: argument buffer, push constants, base workgroup.
    table: Mtl<dyn MTL4ArgumentTable>,
    /// Internal render passes (blits): arguments, a texture, a sampler.
    rtable: Mtl<dyn MTL4ArgumentTable>,
    /// Draws: the vertex or mesh stage's argument buffer, push constants, a rect-list draw's
    /// description and index buffer.
    vtable: Mtl<dyn MTL4ArgumentTable>,
    /// Draws: the pixel stage's argument buffer and push constants.
    ftable: Mtl<dyn MTL4ArgumentTable>,
    /// The render pass begun (`begin_rendering`), with or without its encoder open.
    pass: Option<render::Pass>,
    /// Graphics bindings and dynamic state.
    gfx: render::GfxState,
    enc: Enc,
    /// Stages every barrier so far in this command buffer waited on (each new encoder starts
    /// with a queue barrier after them).
    barred: MTLStages,
    recording: bool,
    ring: Ring,
    temps: Vec<OwnedBuffer<Metal>>,
    /// What copies between images of different formats go through, a strip at a time
    /// (`copy_image`); kept with the recording.
    strip: Option<OwnedBuffer<Metal>>,
    views: Vec<Mtl<dyn MTLTexture>>,
    compute: Binds,
    push: [u8; 256],
    /// The open command label (`DS_GPU_LABELS=1`): each encoder opened under it carries it, so
    /// Instruments' Metal System Trace times the work by label.
    label: Option<objc2::rc::Retained<NSString>>,
    /// `DS_SCOPED_BARRIERS`: this command buffer's barriers order only its ring's own work (the
    /// ring's fence, see `scoped_fence`), not all earlier work on the queue.
    scoped: Option<&'static ScopedFence>,
    /// `DS_METAL_ROUTE_STATS=1`: the attachments of the last pass ended, and whether compute work
    /// was encoded since (`render::note_begin`).
    pub(super) ended: Option<(Vec<usize>, bool)>,
    /// Inside `begin_conditional`: the GPU address of the dword deciding the clears recorded
    /// (`render::clear_quads` reads it; 0: none).
    pub(super) cond: u64,
    /// Labels not written yet (`update_label`), one per place.
    labels: Vec<Label>,
    /// The open render encoder: the stages whose shaders write memory, and whether its geometry
    /// stages wait for the earlier passes' pixels (`geometry_fence`).
    wrote: MTLStages,
    geometry_waits: bool,
    /// What runs before `cb` (`split`): the command buffer it went on from, and the one between.
    parts: Vec<(Mtl<dyn MTL4CommandBuffer>, Cmd)>,
}

/// Command buffers of `split` whose GPU work is done.
static SPARE_SIDES: StdMutex<Vec<Cmd>> = StdMutex::new(Vec::new());

/// A label write kept for the command buffer's next compute encoder.
struct Label {
    buf: Buffer,
    offset: u64,
    address: u64,
    data: [u8; 8],
    len: usize,
}

impl Label {
    fn overlaps(&self, address: u64, len: usize) -> bool {
        self.address < address + len as u64 && address < self.address + self.len as u64
    }
}

/// `DS_SCOPED_BARRIERS=compute|graphics` (measurement only, unsafe; docs/design/async-compute.md
/// 5.7): command buffers recorded by the compute rings' (`gpu-acb*`) or the graphics queue's
/// (`gpu-gfx*`) threads order their encoders after their own ring's earlier encoders with an
/// `MTLFence` instead of queue barriers after all earlier work, so the two kinds of work overlap
/// on the one queue. Orderings across rings are dropped: pictures may be wrong.
fn scoped_barriers() -> Option<&'static str> {
    static MODE: OnceLock<Option<&'static str>> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_SCOPED_BARRIERS").ok().as_deref() {
        Some("compute") => Some("gpu-acb"),
        Some("graphics") => Some("gpu-gfx"),
        _ => None,
    })
}

/// A ring's fence (`DS_SCOPED_BARRIERS`): every encoder of the ring's command buffers updates it
/// at its end and waits for it at its start.
struct ScopedFence {
    fence: Mtl<dyn objc2_metal::MTLFence>,
    /// Updated at least once (an encoder waits only then).
    used: AtomicBool,
    begun: std::sync::atomic::AtomicU64,
}
// SAFETY: MTLFence is thread-safe; only encoders use it.
unsafe impl Send for ScopedFence {}
unsafe impl Sync for ScopedFence {}

/// The calling thread's ring fence when its command buffers are scoped (`scoped_barriers`).
fn scoped_fence() -> Option<&'static ScopedFence> {
    let prefix = scoped_barriers()?;
    let name = crate::log::thread_name();
    if !name.starts_with(prefix) {
        return None;
    }
    // (Graphics: one fence for the queue's thread and its parallel workers, "gpu-gfx-par*".)
    let ring = if prefix == "gpu-gfx" { "gpu-gfx".to_string() } else { name };
    static FENCES: StdMutex<Vec<(String, &'static ScopedFence)>> = StdMutex::new(Vec::new());
    let mut g = FENCES.lock().unwrap();
    if let Some(f) = g.iter().find(|f| f.0 == ring) {
        return Some(f.1);
    }
    let fence = device().dev.newFence()?;
    let f: &'static ScopedFence = Box::leak(Box::new(ScopedFence { fence, used: AtomicBool::new(false), begun: std::sync::atomic::AtomicU64::new(0) }));
    crate::info!("metal: DS_SCOPED_BARRIERS: {ring}'s command buffers order only after their own work (measurement only; pictures may be wrong)");
    g.push((ring, f));
    Some(f)
}

/// `DS_GPU_LABELS`: 1 every command's work in encoders of its own under a debug group named for
/// it (Xcode's GPU capture; it splits encoders, so it changes the timing); 2 (measurement) no
/// splits: each encoder is labelled with the label current when it opened, its first command's,
/// so a Metal System Trace times encoders (dispatch runs, render passes) by their first program at
/// the frame's own encoder count; 3 as 2, with a compute encoder of its own for every dispatch
/// (per-program compute times; render passes stay whole).
fn labels_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS_GPU_LABELS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        _ => 0,
    })
}

/// `DS_GPU_LABELS=3`: work of ours (copies, fills, clears, blits) in encoders of its own labelled
/// `int <kind>`, so a Metal System Trace does not count it under the program recorded before it.
/// The label in force before comes back when the guard drops (after the work's own `rec` guard,
/// which is declared later).
struct Internal(Cmd, Option<Option<objc2::rc::Retained<NSString>>>);

impl Internal {
    fn begin(cmd: Cmd, kind: &str) -> Internal {
        if labels_mode() != 3 {
            return Internal(cmd, None);
        }
        let mut r = rec(cmd);
        r.close();
        let l = Some(NSString::from_str(&format!("int {kind}")));
        Internal(cmd, Some(std::mem::replace(&mut r.label, l)))
    }
}

impl Drop for Internal {
    fn drop(&mut self) {
        if let Some(l) = self.1.take() {
            let mut r = rec(self.0);
            r.close();
            r.label = l;
        }
    }
}

/// The GPU's core count, from its entry in the I/O registry (Metal has no call for it).
fn gpu_cores() -> Option<u32> {
    use std::ffi::{c_char, c_void};
    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(port: u32, matching: *mut c_void) -> u32;
        fn IORegistryEntryCreateCFProperty(entry: u32, key: *const c_void, allocator: *const c_void, options: u32) -> *const c_void;
        fn IOObjectRelease(object: u32) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(allocator: *const c_void, s: *const c_char, encoding: u32) -> *const c_void;
        fn CFGetTypeID(v: *const c_void) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFNumberGetValue(n: *const c_void, kind: isize, out: *mut c_void) -> u8;
        fn CFRelease(v: *const c_void);
    }
    const UTF8: u32 = 0x0800_0100;
    const SINT32: isize = 3;
    // SAFETY: the matching dictionary is given up to the lookup; what is created here is released.
    unsafe {
        let service = IOServiceGetMatchingService(0, IOServiceMatching(c"AGXAccelerator".as_ptr()));
        if service == 0 {
            return None;
        }
        let key = CFStringCreateWithCString(std::ptr::null(), c"gpu-core-count".as_ptr(), UTF8);
        let v = IORegistryEntryCreateCFProperty(service, key, std::ptr::null(), 0);
        CFRelease(key);
        IOObjectRelease(service);
        if v.is_null() {
            return None;
        }
        let mut n = 0i32;
        let ok = CFGetTypeID(v) == CFNumberGetTypeID() && CFNumberGetValue(v, SINT32, (&raw mut n).cast()) != 0;
        CFRelease(v);
        u32::try_from(n).ok().filter(|&n| ok && n > 0)
    }
}

#[test]
fn the_gpu_names_its_cores() {
    // (A virtual Mac's GPU, as the build machines have, has no such entry.)
    if let Some(n) = gpu_cores() {
        assert!((7..=1024).contains(&n), "{n}");
    }
    assert!(crate::gpu::hal::waiting_cores().is_some_and(|n| n >= 7));
}

/// `METAL_STICKY_BARRIER=0` (diagnosis, under-orders): only the first encoder after a barrier
/// starts with the queue barrier, to measure what the later encoders' queue barriers cost.
fn sticky_barrier() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_STICKY_BARRIER").ok().as_deref() != Some("0"))
}

/// What the barriers make visible: also between GPU addresses of the same memory (guest memory
/// imported by more than one buffer), which `Device` alone does not promise. Without it GTA VI's
/// ray tree passes read old data left by an earlier pass of the same command buffer, and walked in
/// circles (2026-12-26: the loop watchdog stopped ~51,000 threads of cs 0xf40a4f5600 in most runs,
/// none in five with it). `METAL_ALIAS_BARRIER=0` turns it off.
fn visibility() -> MTL4VisibilityOptions {
    static V: OnceLock<MTL4VisibilityOptions> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("METAL_ALIAS_BARRIER").ok().as_deref() {
        Some("0") => MTL4VisibilityOptions::Device,
        _ => MTL4VisibilityOptions::Device | MTL4VisibilityOptions::ResourceAlias,
    })
}

const COMPUTE_STAGES: MTLStages = MTLStages::Dispatch.union(MTLStages::Blit);
const RENDER_STAGES: MTLStages = MTLStages::Vertex.union(MTLStages::Fragment).union(MTLStages::Object).union(MTLStages::Mesh);
const ALL_STAGES: MTLStages = COMPUTE_STAGES.union(RENDER_STAGES);
/// The stages of a render pass before its rasterizer.
const GEOMETRY_STAGES: MTLStages = MTLStages::Vertex.union(MTLStages::Object).union(MTLStages::Mesh);

/// `tune metal_stages` 1: the fence a render pass's geometry stages wait for, in place of a queue
/// barrier. A barrier before them, even one after compute work alone, holds a pass's vertex work
/// until the pass before it has drawn its last pixel; a fence does not (M4 Max, macOS 27.2, Metal
/// System Trace: NBA 2K27's ~300 passes a frame, 3 ms of GPU time). Every compute encoder updates
/// it, and every pass whose shaders write memory (`Rec::wrote`); a pass whose geometry stages read
/// images waits for the earlier passes' pixels as before (`order_geometry`).
fn geometry_fence() -> Option<&'static ProtocolObject<dyn objc2_metal::MTLFence>> {
    if crate::gpu::tune::metal_stages() & 1 == 0 {
        return None;
    }
    struct Shared(Mtl<dyn objc2_metal::MTLFence>);
    // SAFETY: MTLFence is thread-safe; only encoders use it.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}
    static F: OnceLock<Shared> = OnceLock::new();
    Some(&F.get_or_init(|| Shared(device().dev.newFence().expect("Metal: fence"))).0)
}

/// Render encoders since the last report: all, those whose shaders wrote memory, and those whose
/// geometry stages waited for earlier pixels (`geometry_fence`).
static GEOMETRY_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The frame times line's part for `geometry_fence`, a frame ("" while it is off).
pub fn passes_clause(flips: u64) -> String {
    let [all, wrote, waited] = GEOMETRY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / flips.max(1) as f64);
    if all == 0.0 {
        return String::new();
    }
    format!("; render passes a frame {all:.0} (their shaders write memory {wrote:.0}, geometry waited for earlier pixels {waited:.0})")
}

/// The frame times line's part for `tune metal_quiet`.
pub fn quiet_clause(flips: u64) -> String {
    render::quiet::clause(flips) + &render::notes::clause(flips)
}

/// Makes compute encoder `e`'s work wait for the queue's earlier work of the stages `after`.
fn compute_barrier(e: &ProtocolObject<dyn MTL4ComputeCommandEncoder>, after: MTLStages, before: MTLStages) {
    if crate::gpu::tune::metal_stages() & 8 == 0 {
        e.barrierAfterQueueStages_beforeStages_visibilityOptions(after, before, visibility());
    }
}

/// Makes render encoder `e`'s work wait for the queue's earlier work of the stages `after`: its
/// geometry stages by the fence where that is on (`open`: at the encoder's start).
fn render_barrier(e: &ProtocolObject<dyn MTL4RenderCommandEncoder>, after: MTLStages, before: MTLStages, open: bool) {
    let mode = crate::gpu::tune::metal_stages();
    if mode & 8 != 0 {
        return;
    }
    let mut before = before;
    if let Some(f) = geometry_fence() {
        if open {
            GEOMETRY_WAITS[0].fetch_add(1, Ordering::Relaxed);
            e.waitForFence_beforeEncoderStages(f, GEOMETRY_STAGES);
        }
        before &= !GEOMETRY_STAGES;
    }
    let visible = if mode & 4 != 0 { MTL4VisibilityOptions::Device } else { visibility() };
    if !before.is_empty() {
        e.barrierAfterQueueStages_beforeStages_visibilityOptions(after, before, visible);
    }
}

impl Rec {
    fn new() -> Result<Rec, String> {
        let d = device();
        let alloc = d.dev.newCommandAllocator().ok_or("no command allocator")?;
        let cb = d.dev.newCommandBuffer().ok_or("no command buffer")?;
        let table = |buffers: usize, textures: usize, samplers: usize| {
            let atd = MTL4ArgumentTableDescriptor::new();
            atd.setMaxBufferBindCount(buffers);
            atd.setMaxTextureBindCount(textures);
            atd.setMaxSamplerStateBindCount(samplers);
            d.dev.newArgumentTableWithDescriptor_error(&atd).map_err(|e| format!("argument table: {}", e.localizedDescription()))
        };
        Ok(Rec {
            cb,
            alloc,
            table: table(5, 0, 0)?,
            rtable: table(2, 1, 1)?,
            vtable: table(4, 0, 0)?,
            ftable: table(2, 0, 0)?,
            pass: None,
            gfx: render::GfxState::default(),
            enc: Enc::None,
            barred: MTLStages::empty(),
            recording: false,
            ring: Ring::default(),
            temps: Vec::new(),
            strip: None,
            views: Vec::new(),
            compute: Binds::default(),
            push: [0; 256],
            label: None,
            scoped: None,
            ended: None,
            cond: 0,
            labels: Vec::new(),
            wrote: MTLStages::empty(),
            geometry_waits: false,
            parts: Vec::new(),
        })
    }

    /// Resets the allocator for the next recording. The command buffer is replaced first: a
    /// reused one hands its old storage back at its next begin, to the allocator's previous
    /// generation, and that path in IOGPU (`returnCommandBufferStorage:
    /// commandAllocatorGeneration:`) crashed on a null pointer after ~10 minutes of play.
    /// Dropping the old command buffer before the reset returns its storage while the
    /// generation still matches. (The GPU is done with both: the slot was released.)
    fn reset_storage(&mut self) {
        if let Some(cb) = device().dev.newCommandBuffer() {
            self.cb = cb;
        }
        self.alloc.reset();
    }

    /// Gives back what the last recording used (the GPU is done with it).
    fn recycle(&mut self) {
        self.close();
        self.end_sides();
        SPARE_SIDES.lock().unwrap().extend(self.parts.drain(..).map(|p| p.1));
        self.ring.recycle();
        for b in self.temps.drain(..) {
            Metal::destroy_buffer(b);
        }
        self.views.clear();
        self.compute = Binds::default();
        self.labels.clear();
        self.barred = MTLStages::empty();
        self.pass = None;
        self.gfx = render::GfxState::default();
    }

    /// Ends the open encoder. A render pass stays begun: its next draw opens a new encoder that
    /// loads what this one stored.
    #[track_caller]
    fn close(&mut self) {
        if render::route_stats_on() {
            if matches!(self.enc, Enc::Render(_)) && self.pass.is_some() {
                render::note_reopen(std::panic::Location::caller());
            }
            if let Some(e) = &mut self.ended {
                e.1 |= matches!(self.enc, Enc::Compute(_));
            }
        }
        match std::mem::replace(&mut self.enc, Enc::None) {
            Enc::Compute(e) => {
                self.scoped_out(&*e, COMPUTE_STAGES);
                if let Some(f) = geometry_fence() {
                    e.updateFence_afterEncoderStages(f, COMPUTE_STAGES);
                }
                e.endEncoding()
            }
            Enc::Render(e) => {
                self.scoped_out(&*e, RENDER_STAGES);
                let wrote = std::mem::replace(&mut self.wrote, MTLStages::empty());
                self.geometry_waits = false;
                if let (Some(f), false) = (geometry_fence(), wrote.is_empty()) {
                    e.updateFence_afterEncoderStages(f, wrote);
                    GEOMETRY_WAITS[1].fetch_add(1, Ordering::Relaxed);
                }
                e.endEncoding()
            }
            Enc::None => {}
        }
    }

    /// `DS_SCOPED_BARRIERS`: an encoder of a scoped command buffer starts after its ring's
    /// earlier encoders. Returns whether the command buffer is scoped (then no queue barrier).
    fn scoped_in<E: objc2_metal::MTL4CommandEncoder + objc2::Message>(&self, e: &E, stages: MTLStages) -> bool {
        let Some(f) = self.scoped else { return false };
        if f.used.load(Ordering::Acquire) {
            e.waitForFence_beforeEncoderStages(&f.fence, stages);
        }
        true
    }

    /// `DS_SCOPED_BARRIERS`: an encoder of a scoped command buffer ends: its ring's fence follows it.
    fn scoped_out<E: objc2_metal::MTL4CommandEncoder + objc2::Message>(&self, e: &E, stages: MTLStages) {
        if let Some(f) = self.scoped {
            e.updateFence_afterEncoderStages(&f.fence, stages);
            f.used.store(true, Ordering::Release);
        }
    }

    /// Ends a render encoder opened with `render` (blits and clears).
    fn end_render(&self, e: &ProtocolObject<dyn MTL4RenderCommandEncoder>) {
        self.scoped_out(e, RENDER_STAGES);
        e.endEncoding();
    }

    /// The compute encoder, opened if needed.
    #[track_caller]
    fn compute(&mut self) -> Mtl<dyn MTL4ComputeCommandEncoder> {
        if render::route_stats_on() {
            render::note_compute(std::panic::Location::caller(), !matches!(self.enc, Enc::Compute(_)));
        }
        if let Enc::Compute(e) = &self.enc {
            return e.clone();
        }
        self.close();
        let e = encoder(|| self.cb.computeCommandEncoder()).expect("Metal: compute encoder");
        if !self.scoped_in(&*e, COMPUTE_STAGES) && !self.barred.is_empty() {
            compute_barrier(&e, self.barred, COMPUTE_STAGES);
            if !sticky_barrier() {
                self.barred = MTLStages::empty();
            }
        }
        e.setArgumentTable(Some(&self.table));
        if let Some(l) = &self.label {
            e.setLabel(Some(l));
        }
        self.enc = Enc::Compute(e.clone());
        self.write_labels(&e);
        e
    }

    /// Writes the labels kept so far into `e`, just opened (its barrier orders them after the
    /// work before them), and orders `e`'s later work after them.
    fn write_labels(&mut self, e: &Mtl<dyn MTL4ComputeCommandEncoder>) {
        if self.labels.is_empty() {
            return;
        }
        for l in std::mem::take(&mut self.labels) {
            let Some(d) = buffer_obj(l.buf) else { continue };
            let a = self.ring.write(&l.data[..l.len]);
            let src = buffer_obj(a.buffer).unwrap();
            unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, a.offset as usize, d, l.offset as usize, l.len) };
        }
        e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Blit, COMPUTE_STAGES, visibility());
    }

    /// Ends the command buffers of `split` still being recorded.
    fn end_sides(&self) {
        for (_, side) in &self.parts {
            let mut s = rec(*side);
            if s.recording {
                s.finish();
                s.cb.endCommandBuffer();
                s.recording = false;
            }
        }
    }

    /// The command buffer's end: the labels still kept, and the open encoder.
    fn finish(&mut self) {
        if !self.labels.is_empty() {
            self.compute();
        }
        self.close();
    }

    /// A render pass (the caller ends it).
    #[track_caller]
    fn render(&mut self, rp: &MTL4RenderPassDescriptor) -> Mtl<dyn MTL4RenderCommandEncoder> {
        self.close();
        let e = encoder(|| self.cb.renderCommandEncoderWithDescriptor(rp)).expect("Metal: render encoder");
        if let Some(l) = &self.label {
            e.setLabel(Some(l));
        }
        if !self.scoped_in(&*e, RENDER_STAGES) && !self.barred.is_empty() {
            render_barrier(&e, self.barred, RENDER_STAGES, true);
            if !sticky_barrier() {
                self.barred = MTLStages::empty();
            }
        }
        e
    }
}

/// An encoder from a Metal 4 command buffer, made inside an autorelease pool that ends with the
/// call. The command buffer returns encoders autoreleased; when the return-value handoff that
/// skips the autorelease does not happen (it depends on the caller's code, and Rosetta's), the
/// autorelease pool of the recording thread holds a second reference, and the core's threads
/// never drain one. The render encoders of `Rec::render` (clears, blits) all stayed alive:
/// 980,598 `AGXG16XFamilyRenderContext_mtlnext`, 270 MiB, at flip 4511, every one made there
/// (`heap`, `malloc_history`, 2026-12-11). With the pool ours is the only reference.
pub(super) fn encoder<T>(make: impl FnOnce() -> Option<T>) -> Option<T> {
    objc2::rc::autoreleasepool(|_| make())
}

/// The command buffer's recording state.
fn rec(cmd: Cmd) -> std::sync::MutexGuard<'static, Rec> {
    // SAFETY: the core does not free a command buffer it is recording.
    let st = unsafe { CMDS.object(cmd.0) }.expect("Metal: null or freed command buffer");
    st.rec.lock().unwrap()
}

/// `hal::Stages` as `MTLStages` (None: nothing to wait for or nothing waits). Conservative:
/// transfers run as blits, fill kernels and clear/blit render passes; fragment tests and colour
/// output are the fragment stage, but attachments may be written by any render stage's encoder.
fn stages(s: Stages, src: bool) -> Option<MTLStages> {
    if s.contains(Stages::ALL) || (src && s.contains(Stages::BOTTOM)) || (!src && s.contains(Stages::TOP)) {
        return Some(ALL_STAGES);
    }
    let mut m = MTLStages::empty();
    if s.contains(Stages::COMPUTE) {
        m |= MTLStages::Dispatch;
    }
    if s.contains(Stages::TRANSFER) {
        m |= MTLStages::Blit | MTLStages::Dispatch | MTLStages::Fragment;
    }
    if s.contains(Stages::DRAW_INDIRECT) {
        m |= MTLStages::Dispatch | MTLStages::Vertex | MTLStages::Object | MTLStages::Mesh;
    }
    if s.intersects(Stages::EARLY_FRAGMENT_TESTS | Stages::LATE_FRAGMENT_TESTS | Stages::COLOR_OUTPUT) {
        m |= MTLStages::Fragment;
    }
    (!m.is_empty()).then_some(m)
}

// ---- pipelines ---------------------------------------------------------------------------------

fn compile_options() -> Retained<MTLCompileOptions> {
    compile_options_for("")
}

/// Compile options for `source`: MSL 3.2 where it uses memory-only fences
/// (`shader::language_version`), else 3.1.
fn compile_options_for(source: &str) -> Retained<MTLCompileOptions> {
    let o = MTLCompileOptions::new();
    o.setLanguageVersion(if shader::language_version(source) == (3, 2) { MTLLanguageVersion::Version3_2 } else { MTLLanguageVersion::Version3_1 });
    // SPIR-V's float semantics (NaN, infinities, signed zeros): no fast math.
    o.setMathMode(if source.starts_with(RELAXED_MATH) { MTLMathMode::Relaxed } else { MTLMathMode::Safe });
    // (`[[position, invariant]]` does nothing without it: a pass that tests depth EQUAL against
    // a prepass drawn by another pipeline lost whole surfaces at some of the title's 16 jitter
    // offsets, a frame each: Resident Evil Requiem's street, 2026-12-26.)
    o.setPreserveInvariance(source.contains(POSITION_INVARIANT));
    o
}

/// The first line of a source to build with relaxed math: NaN and infinities as in safe math, but
/// operations may be reordered (rounding differs) and a zero's sign is not kept. For programs
/// Apple's compiler has no pipeline for otherwise (`compile_compute_new`); in the source, so that
/// the store keeps its library and pipeline apart from the safe ones.
const RELAXED_MATH: &str = "// relaxed math\n";

/// What SPIRV-Cross writes for a position decorated `Invariant` (every one the translator makes).
pub(super) const POSITION_INVARIANT: &str = "[[position, invariant]]";

fn compile_compute(spirv: &[u32], dispatch_base: bool) -> Result<Arc<Compiled>, String> {
    static CACHE: Mutex<Option<HashMap<u64, Arc<Compiled>>>> = Mutex::new(None);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spirv.hash(&mut h);
    dispatch_base.hash(&mut h);
    let key = h.finish();
    if let Some(c) = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return Ok(c.clone());
    }
    let known = {
        static EARLIER: OnceLock<std::collections::BTreeMap<u64, (u32, String)>> = OnceLock::new();
        let earlier = EARLIER.get_or_init(|| super::super::store::global().refusals());
        let mut r = REFUSED.lock().unwrap();
        r.known(key).or_else(|| r.from_earlier(key, earlier))
    };
    if let Some(e) = known {
        return Err(e);
    }
    let r = compile_compute_new(spirv, dispatch_base);
    match &r {
        Ok(c) => {
            CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, c.clone());
        }
        Err(e) => {
            let last = REFUSED.lock().unwrap().note(key, e);
            if last && e.contains(COMPILER_GAVE_UP) {
                super::super::store::global().refuse(key, e);
            }
        }
    }
    r
}

/// What Apple's compiler says of a program it has no code for.
const COMPILER_GAVE_UP: &str = "Internal compiler error";

/// Programs Metal made no pipeline from.
static REFUSED: Mutex<Refused> = Mutex::new(Refused(std::collections::BTreeMap::new()));

/// Failed builds by program: how many, and the last one's error. After `TRIES` the error is given
/// without another build: GTA VI dispatches a program every frame that Apple's compiler gives up on
/// after 6 s ("Internal compiler error"), and each frame took 12 s, one build for the dispatch and
/// one more for the thread that had waited for it (2026-12-27). Not after the first: the compiler
/// is a process of its own, which can also fail for want of memory.
struct Refused(std::collections::BTreeMap<u64, (u32, String)>);

impl Refused {
    const TRIES: u32 = 2;

    fn known(&self, key: u64) -> Option<String> {
        self.0.get(&key).filter(|(n, _)| *n >= Self::TRIES).map(|(_, e)| e.clone())
    }

    /// One that the compiler gave up on in at least `SESSIONS` earlier sessions (`Store::refusals`):
    /// known from the start, without the 17 s its builds took each time. (Not after one: the
    /// machine may have been short of memory all through it.)
    fn from_earlier(&mut self, key: u64, earlier: &std::collections::BTreeMap<u64, (u32, String)>) -> Option<String> {
        const SESSIONS: u32 = 2;
        let (_, error) = earlier.get(&key).filter(|(n, _)| *n >= SESSIONS)?;
        self.0.insert(key, (Self::TRIES, error.clone()));
        crate::warn!("metal: a compute program is left out: Apple's compiler gave up on it in earlier sessions ({error})");
        Some(error.clone())
    }

    /// Whether this was the last try.
    fn note(&mut self, key: u64, error: &str) -> bool {
        let e = self.0.entry(key).or_default();
        *e = (e.0 + 1, error.to_string());
        if e.0 == Self::TRIES {
            crate::warn!("metal: a compute program failed to build {} times, its dispatches are left out from now on: {error}", Self::TRIES);
        }
        e.0 == Self::TRIES
    }
}

#[test]
fn a_program_that_fails_to_build_is_not_built_for_ever() {
    let mut r = Refused(Default::default());
    assert_eq!(r.known(7), None);
    r.note(7, "first");
    assert_eq!(r.known(7), None, "one failure can be the compiler's process");
    r.note(7, "second");
    assert_eq!((r.known(7).as_deref(), r.known(8)), (Some("second"), None));
    // Given up on in one earlier session: tried again; in two: not.
    let earlier = [(1, (1, "once".to_string())), (2, (2, "twice".to_string()))].into();
    assert_eq!((r.from_earlier(1, &earlier), r.from_earlier(2, &earlier).as_deref(), r.known(2).as_deref()), (None, Some("twice"), Some("twice")));
}

fn compile_compute_new(spirv: &[u32], dispatch_base: bool) -> Result<Arc<Compiled>, String> {
    // (Big programs a few at a time, and `DS_COMPILE_WORKERS`, as on Vulkan: `compile::big_permit`.)
    // One the store holds whole is only read: it takes no turn.
    let store = super::super::store::global();
    let mut big = (!store.has_msl(spirv, dispatch_base)).then(|| crate::gpu::compile::big_permit(spirv.len()));
    let msl = store.to_msl(spirv, dispatch_base)?;
    if big.is_none() && !store.holds(&msl.source, &msl.entry) && !store.holds(&format!("{RELAXED_MATH}{}", msl.source), &msl.entry) {
        big = Some(crate::gpu::compile::big_permit(spirv.len()));
    }
    let _permit = crate::gpu::compile::driver_permit();
    let _making = crate::gpu::pcache::making();
    if msl.stage != shader::Stage::Compute {
        return Err(format!("compute pipeline from a {:?} stage", msl.stage));
    }
    let dev = &device().dev;
    // Workgroup memory (the title's LDS, up to 64 KiB on the console) over the device's limit
    // (32 KiB on Apple GPUs): no pipeline can be made. Logged once per size.
    let wg = shader::workgroup_bytes(spirv);
    let max = dev.maxThreadgroupMemoryLength() as u64;
    if wg > max {
        static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap();
        if !seen.contains(&wg) {
            seen.push(wg);
            crate::warn!("metal: a compute program needs {wg} bytes of threadgroup memory (LDS); this GPU allows {max}: its dispatches are skipped");
        }
        return Err(format!("threadgroup memory {wg} bytes over the device's {max}"));
    }
    let build = |source: &str| -> Result<_, String> {
        let lib = store.library(source, &msl.entry, &compile_options_for(source)).map_err(|e| format!("Metal compile: {e}"))?;
        let f = lib.newFunctionWithName(&NSString::from_str(&msl.entry)).ok_or("Metal: no entry point")?;
        store.compute_pipeline(super::super::store::hash_bytes(&[source.as_bytes(), msl.entry.as_bytes()]), &f)
    };
    // (A large material program of GTA VI's, 2026-12-27: "Internal compiler error" in safe math
    // alone; another fails in every mode. An earlier session's relaxed pipeline is taken without trying the safe one again.)
    let relaxed = format!("{RELAXED_MATH}{}", msl.source);
    let state = if store.holds(&relaxed, &msl.entry) {
        build(&relaxed)?
    } else {
        match build(&msl.source) {
            Err(e) if e.contains(COMPILER_GAVE_UP) => {
                let state = build(&relaxed)?;
                crate::info!("metal: a compute program Apple's compiler gives up on in safe math was built with relaxed math ({e})");
                state
            }
            r => r?,
        }
    };
    let [x, y, z] = msl.local_size;
    let threads = (x * y * z) as usize;
    if threads > state.maxTotalThreadsPerThreadgroup() {
        return Err(format!("workgroup of {threads} threads: the pipeline takes at most {}", state.maxTotalThreadsPerThreadgroup()));
    }
    Ok(Arc::new(Compiled {
        simd: state.threadExecutionWidth(),
        state,
        layout: msl.layout.clone(),
        local: MTLSize { width: x as usize, height: y as usize, depth: z as usize },
        push_constants: msl.push_constants,
        dispatch_base,
    }))
}

/// The internal kernels (non-byte buffer fills).
fn fill_kernel() -> &'static Compiled {
    static K: OnceLock<Compiled> = OnceLock::new();
    K.get_or_init(|| {
        let src = "#include <metal_stdlib>\nusing namespace metal;\n\
            kernel void fill(device uint* d [[buffer(0)]], constant uint2& a [[buffer(1)]], uint i [[thread_position_in_grid]]) { if (i < a.y) d[i] = a.x; }\n";
        let dev = &device().dev;
        let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&compile_options())).expect("Metal: fill kernel");
        let f = lib.newFunctionWithName(&NSString::from_str("fill")).unwrap();
        let state = dev.newComputePipelineStateWithFunction_error(&f).expect("Metal: fill pipeline");
        Compiled { simd: 32, state, layout: Default::default(), local: MTLSize { width: 64, height: 1, depth: 1 }, push_constants: true, dispatch_base: false }
    })
}

struct RenderState(Mtl<dyn MTLRenderPipelineState>);
unsafe impl Send for RenderState {}
unsafe impl Sync for RenderState {}

struct Functions(Mtl<dyn objc2_metal::MTLFunction>, Mtl<dyn objc2_metal::MTLFunction>);
unsafe impl Send for Functions {}
unsafe impl Sync for Functions {}

/// The blit pipeline drawing into `pf`: a triangle covering the viewport, sampling the source
/// (a 2D array view of one level) at the mapped coordinates.
fn blit_pipeline(pf: MTLPixelFormat) -> Result<Mtl<dyn MTLRenderPipelineState>, String> {
    static FNS: OnceLock<Result<Functions, String>> = OnceLock::new();
    static P: Mutex<Option<HashMap<usize, Arc<RenderState>>>> = Mutex::new(None);
    if let Some(p) = P.lock().unwrap().get_or_insert_with(HashMap::new).get(&pf.0) {
        return Ok(p.0.clone());
    }
    let dev = &device().dev;
    let fns = FNS
        .get_or_init(|| {
            let src = "#include <metal_stdlib>\nusing namespace metal;\n\
                struct BlitArgs { float4 uv; float layer; float lod; };\n\
                struct VOut { float4 pos [[position]]; float2 uv; };\n\
                vertex VOut blit_vs(uint vid [[vertex_id]], constant BlitArgs& a [[buffer(1)]]) {\n\
                    float2 p = float2((vid << 1) & 2, vid & 2);\n\
                    VOut o; o.pos = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0); o.uv = a.uv.xy + (a.uv.zw - a.uv.xy) * p; return o; }\n\
                fragment float4 blit_fs(VOut i [[stage_in]], texture2d_array<float> t [[texture(0)]], sampler s [[sampler(0)]], constant BlitArgs& a [[buffer(1)]]) {\n\
                    return t.sample(s, i.uv, uint(a.layer), level(a.lod)); }\n";
            let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&compile_options())).map_err(|e| format!("blit shaders: {}", e.localizedDescription()))?;
            let f = |n: &str| lib.newFunctionWithName(&NSString::from_str(n)).ok_or(format!("blit shaders: no {n}"));
            Ok(Functions(f("blit_vs")?, f("blit_fs")?))
        })
        .as_ref()
        .map_err(|e| e.clone())?;
    let d = MTLRenderPipelineDescriptor::new();
    d.setVertexFunction(Some(&fns.0));
    d.setFragmentFunction(Some(&fns.1));
    unsafe { d.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(pf);
    let p = dev.newRenderPipelineStateWithDescriptor_error(&d).map_err(|e| format!("blit pipeline for {pf:?}: {}", e.localizedDescription()))?;
    P.lock().unwrap().get_or_insert_with(HashMap::new).insert(pf.0, Arc::new(RenderState(p.clone())));
    Ok(p)
}

fn blit_sampler(f: Filter) -> u64 {
    static S: OnceLock<[u64; 2]> = OnceLock::new();
    let s = S.get_or_init(|| {
        let n = Metal::create_sampler(&nearest_sampler(crate::gpu::hal::AddressMode::ClampToEdge)).expect("Metal: blit sampler");
        let l = Metal::create_sampler(&SamplerDesc { mag: Filter::Linear, min: Filter::Linear, ..nearest_sampler(crate::gpu::hal::AddressMode::ClampToEdge) }).expect("Metal: blit sampler");
        [sampler_resource_id(n), sampler_resource_id(l)]
    });
    s[(f == Filter::Linear) as usize]
}

// ---- images ------------------------------------------------------------------------------------

/// An image's info and texture.
fn image(i: Image) -> Option<(ImageInfo, &'static ProtocolObject<dyn MTLTexture>)> {
    let info = ImageInfo::unpack(IMAGES.meta(i.0)?[1]);
    // SAFETY: the core keeps images alive while commands using them are recorded.
    Some((info, unsafe { IMAGES.object(i.0) }?))
}

/// A view in its own format of an image whose texture was made in another (a float image made
/// RG32Uint for its 64-bit atomics, `create_image`): what a render pass clears or draws into.
fn as_asked(info: &ImageInfo, tex: &ProtocolObject<dyn MTLTexture>) -> Option<Mtl<dyn MTLTexture>> {
    let (pf, _) = pixel_format(info.format)?;
    if pf != MTLPixelFormat::RG32Float || tex.pixelFormat() == pf {
        return None;
    }
    let slices = if info.ty == MTLTextureType::Type3D { 1 } else { info.layers as usize };
    unsafe { tex.newTextureViewWithPixelFormat_textureType_levels_slices(pf, info.ty, NSRange::new(0, info.levels as usize), NSRange::new(0, slices)) }
}

fn count(base: u32, n: u32, total: u32) -> u32 {
    if n == Subresources::REMAINING { total.saturating_sub(base) } else { n }
}

fn block(f: Format) -> u32 {
    if f.is_compressed() { 4 } else { 1 }
}

/// Bytes per texel (per block), and the copy option, of the aspect copied.
fn copy_unit(info: &ImageInfo, aspects: Aspects) -> Option<(u32, MTLBlitOption)> {
    let (pf, sub) = pixel_format(info.format)?;
    if sub == Substitute::WiderDepth {
        once!("metal: copies of {:?} (held as depth32 + stencil8) between buffers and images are not converted yet; skipped", info.format);
        return None;
    }
    if pf == MTLPixelFormat::Depth32Float_Stencil8 {
        return Some(if aspects.contains(Aspects::STENCIL) && !aspects.contains(Aspects::DEPTH) { (1, MTLBlitOption::StencilFromDepthStencil) } else { (4, MTLBlitOption::DepthFromDepthStencil) });
    }
    let t = match info.format.texel_bytes() {
        0 if info.format.is_compressed() => 8, // BC1 without alpha
        t => t,
    };
    Some((t, MTLBlitOption::None))
}

/// One buffer <-> image region, layer by layer.
/// The buffer of `Rec::strip`, bytes: within the GPU's last cache.
const STRIP: u64 = 8 << 20;

fn buffer_image(enc: &ProtocolObject<dyn MTL4ComputeCommandEncoder>, buf: &ProtocolObject<dyn MTLBuffer>, tex: &ProtocolObject<dyn MTLTexture>, info: &ImageInfo, r: &BufferImageCopy, to_image: bool) {
    let s = r.image_subresource;
    let Some((texel, opts)) = copy_unit(info, s.aspect_mask) else { return };
    let b = block(info.format);
    let e = r.image_extent;
    let row = if r.buffer_row_length == 0 { e.width } else { r.buffer_row_length };
    let rows = if r.buffer_image_height == 0 { e.height } else { r.buffer_image_height };
    let bpr = (row.div_ceil(b) * texel) as usize;
    let bpi = rows.div_ceil(b) as usize * bpr;
    let is3d = info.ty == MTLTextureType::Type3D;
    let layers = if is3d { 1 } else { count(s.base_array_layer, s.layer_count, info.layers) };
    for l in 0..layers {
        let slice = if is3d { 0 } else { (s.base_array_layer + l) as usize };
        let off = r.buffer_offset as usize + l as usize * bpi;
        let origin = MTLOrigin { x: r.image_offset.x as usize, y: r.image_offset.y as usize, z: if is3d { r.image_offset.z as usize } else { 0 } };
        let size = MTLSize { width: e.width as usize, height: e.height as usize, depth: if is3d { e.depth.max(1) as usize } else { 1 } };
        let per_image = if is3d { bpi } else { 0 };
        let level = s.mip_level as usize;
        unsafe {
            match (to_image, opts == MTLBlitOption::None) {
                (true, true) => enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(buf, off, bpr, per_image, size, tex, slice, level, origin),
                (true, false) => enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(buf, off, bpr, per_image, size, tex, slice, level, origin, opts),
                (false, true) => enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(tex, slice, level, origin, size, buf, off, bpr, per_image),
                (false, false) => enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage_options(tex, slice, level, origin, size, buf, off, bpr, per_image, opts),
            }
        }
    }
}

fn buffer_obj(b: Buffer) -> Option<&'static ProtocolObject<dyn MTLBuffer>> {
    // SAFETY: the core keeps buffers alive while commands using them are recorded.
    unsafe { buffer_object(b) }
}

fn clear_color(c: ClearColor) -> MTLClearColor {
    let v: [f64; 4] = match c {
        ClearColor::Float(f) => f.map(f64::from),
        ClearColor::Uint(u) => u.map(f64::from),
        ClearColor::Sint(i) => i.map(f64::from),
    };
    MTLClearColor { red: v[0], green: v[1], blue: v[2], alpha: v[3] }
}

/// Each (level, slice or depth plane) of `ranges`.
fn each_target(tex: &ProtocolObject<dyn MTLTexture>, info: &ImageInfo, ranges: &[Subresources], mut f: impl FnMut(usize, usize, bool)) {
    let is3d = info.ty == MTLTextureType::Type3D;
    for r in ranges {
        for level in r.base_level..r.base_level + count(r.base_level, r.levels, info.levels) {
            if is3d {
                for plane in 0..(tex.depth() >> level).max(1) {
                    f(level as usize, plane, true);
                }
            } else {
                for layer in r.base_layer..r.base_layer + count(r.base_layer, r.layers, info.layers) {
                    f(level as usize, layer as usize, false);
                }
            }
        }
    }
}

// ---- the backend ---------------------------------------------------------------------------------

impl GpuBackend for Metal {
    type BindLayout = BindLayout;
    type PipelineLayout = PipelineLayout;
    type Pipeline = Pipeline;
    type Cmd = Cmd;
    type CmdPool = CmdPool;
    type Fence = Fence;
    type Timeline = Timeline;
    type QueryPool = QueryPool;
    type DescPool = DescPool;
    type DescSet = DescSet;
    type BufferRange = BufferRange;
    type ImageBinding = ImageBinding;

    fn buffer_range(buffer: Buffer, offset: u64, range: u64) -> BufferRange {
        BufferRange { buffer, offset, range }
    }
    fn image_binding(view: ImageView) -> ImageBinding {
        ImageBinding { view, sampler: Sampler::NULL, id: view_resource_id(view) }
    }
    fn sampler_binding(sampler: Sampler) -> ImageBinding {
        ImageBinding { view: ImageView::NULL, sampler, id: sampler_resource_id(sampler) }
    }
    fn binding_view(b: &ImageBinding) -> ImageView {
        b.view
    }
    fn set_binding_view(b: &mut ImageBinding, view: ImageView, _shader_access: bool) {
        b.view = view;
        b.id = view_resource_id(view);
    }
    fn binding_key(b: &ImageBinding) -> [u64; 3] {
        [b.sampler.raw(), b.view.raw(), 0]
    }

    // ---- pipelines ----
    fn create_bind_layout(bindings: &[BindingDesc], push: bool) -> Result<BindLayout, String> {
        insert(&BIND_LAYOUTS, BindLayoutData { bindings: bindings.to_vec(), push }, "set layouts").map(BindLayout)
    }
    fn destroy_bind_layout(l: BindLayout) {
        drop(BIND_LAYOUTS.remove(l.0));
    }
    fn create_pipeline_layout(set: Option<BindLayout>, push_constants: &[PushRange]) -> Result<PipelineLayout, String> {
        let push_size = push_constants.iter().map(|r| r.offset + r.size).max().unwrap_or(0);
        if push_size > 256 {
            return Err(format!("{push_size} bytes of push constants (at most 256)"));
        }
        insert(&PIPELINE_LAYOUTS, PipelineLayoutData { set, push_size }, "pipeline layouts").map(PipelineLayout)
    }
    fn destroy_pipeline_layout(l: PipelineLayout) {
        drop(PIPELINE_LAYOUTS.remove(l.0));
    }
    fn create_compute_pipeline(d: &ComputeDesc<PipelineLayout>) -> Result<Pipeline, String> {
        // SAFETY: the core keeps the layout alive while it makes pipelines with it.
        let layout = unsafe { PIPELINE_LAYOUTS.object(d.layout.0) }.ok_or("compute pipeline with a null layout")?;
        let compiled = compile_compute(d.spirv, d.dispatch_base)?;
        if d.subgroup32 && compiled.simd != 32 {
            return Err(format!("32-lane subgroups needed, the GPU's SIMD groups are {}", compiled.simd));
        }
        insert(&PIPELINES, PipelineData { compiled: Some(compiled), gfx: None, push_size: layout.push_size }, "pipelines").map(Pipeline)
    }
    fn create_graphics_pipeline(_d: &GfxDesc<PipelineLayout>) -> Result<Pipeline, String> {
        // (The core builds graphics pipelines through `build_graphics`.)
        Err("Metal graphics pipelines are made by build_graphics".into())
    }
    fn build_graphics(b: &GfxBuild) -> Result<Built<Pipeline, PipelineLayout, BindLayout>, String> {
        dump_stages(b.stages.iter().map(|s| s.spirv));
        let making = crate::gpu::pcache::making();
        let gfx = render::compile(b).map_err(|e| {
            let e = format!("{e} ({})", (b.describe)());
            dump_failure('g', b.stages.iter().map(|s| s.spirv), &e);
            e
        })?;
        drop(making);
        let set_layout = Self::create_bind_layout(b.bindings, b.push_mode)?;
        let layout = match Self::create_pipeline_layout(Some(set_layout), b.push_constants) {
            Ok(l) => l,
            Err(e) => {
                Self::destroy_bind_layout(set_layout);
                return Err(e);
            }
        };
        let push_size = unsafe { PIPELINE_LAYOUTS.object(layout.0) }.map_or(0, |l| l.push_size);
        match insert(&PIPELINES, PipelineData { compiled: None, gfx: Some(gfx), push_size }, "pipelines") {
            Ok(p) => {
                super::super::store::global().note('g', b.cache_key);
                Ok(Built { pipeline: Pipeline(p), layout, set_layout, push: b.push_mode })
            }
            Err(e) => {
                Self::destroy_pipeline_layout(layout);
                Self::destroy_bind_layout(set_layout);
                Err(e)
            }
        }
    }
    fn build_compute(b: &ComputeBuild) -> Result<Built<Pipeline, PipelineLayout, BindLayout>, String> {
        // Every translated program may be dispatched with a base (as on Vulkan, where it is built
        // with DISPATCH_BASE). Compiled states are cached by SPIR-V (`compile_compute`); the
        // handles are new each time, so the core may destroy them as it likes. Metal has no
        // push descriptor limit: the set is pushed whenever the core asks for that.
        let set_layout = Self::create_bind_layout(b.bindings, b.push_mode)?;
        let layout = match Self::create_pipeline_layout(Some(set_layout), b.push_constants) {
            Ok(l) => l,
            Err(e) => {
                Self::destroy_bind_layout(set_layout);
                return Err(e);
            }
        };
        dump_stages(std::iter::once(b.spirv));
        match Self::create_compute_pipeline(&ComputeDesc { spirv: b.spirv, layout, subgroup32: true, dispatch_base: true, store: None }) {
            Ok(pipeline) => {
                if let Some(k) = b.cache_key {
                    super::super::store::global().note('c', k);
                }
                Ok(Built { pipeline, layout, set_layout, push: b.push_mode })
            }
            Err(e) => {
                dump_failure('c', std::iter::once(b.spirv), &e);
                Self::destroy_pipeline_layout(layout);
                Self::destroy_bind_layout(set_layout);
                Err(match b.program_hash {
                    Some(h) => format!("program {h:016x}: {e}"),
                    None => e,
                })
            }
        }
    }
    fn destroy_pipeline(p: Pipeline) {
        drop(PIPELINES.remove(p.0));
    }

    // ---- descriptor sets ----
    fn create_desc_pool(_max_sets: u32, _per_kind: &[(DescKind, u32)]) -> Result<DescPool, String> {
        insert(&DESC_POOLS, DescPoolData { sets: Mutex::new(Vec::new()) }, "descriptor pools").map(DescPool)
    }
    fn destroy_desc_pool(p: DescPool) {
        Self::reset_desc_pool(p);
        drop(DESC_POOLS.remove(p.0));
    }
    fn reset_desc_pool(p: DescPool) {
        // SAFETY: the core does not use a pool while destroying or resetting it.
        if let Some(pool) = unsafe { DESC_POOLS.object(p.0) } {
            for s in pool.sets.lock().unwrap().drain(..) {
                drop(DESC_SETS.remove(s));
            }
        }
    }
    fn allocate_set(p: DescPool, _layout: BindLayout) -> Result<DescSet, String> {
        let pool = unsafe { DESC_POOLS.object(p.0) }.ok_or("set from a null descriptor pool")?;
        let id = insert(&DESC_SETS, DescSetData { values: Mutex::new(Vec::new()) }, "descriptor sets")?;
        pool.sets.lock().unwrap().push(id);
        Ok(DescSet(id))
    }
    fn write_set(set: DescSet, buffers: &[(u32, DescKind, BufferRange)], images: &[(u32, DescKind, &[ImageBinding])]) {
        let Some(s) = (unsafe { DESC_SETS.object(set.0) }) else { return };
        let mut v = s.values.lock().unwrap();
        write_values(&mut v, buffers, images);
    }

    // ---- command buffers ----
    fn create_cmd_pool(_queue: Queue, _resettable: bool) -> Result<CmdPool, String> {
        insert(&CMD_POOLS, CmdPoolData { cmds: Mutex::new(Vec::new()) }, "command pools").map(CmdPool)
    }
    fn destroy_cmd_pool(p: CmdPool) {
        if let Some(pool) = CMD_POOLS.remove(p.0) {
            for c in pool.cmds.lock().unwrap().drain(..) {
                if let Some(st) = CMDS.remove(c) {
                    st.rec.lock().unwrap().recycle();
                }
            }
        }
    }
    fn reset_cmd_pool(p: CmdPool) {
        let Some(pool) = (unsafe { CMD_POOLS.object(p.0) }) else { return };
        for &c in pool.cmds.lock().unwrap().iter() {
            let mut r = rec(Cmd(c));
            r.recycle();
            r.reset_storage();
            r.recording = false;
        }
    }
    fn allocate_cmds(p: CmdPool, n: u32) -> Result<Vec<Cmd>, String> {
        let pool = unsafe { CMD_POOLS.object(p.0) }.ok_or("command buffers from a null pool")?;
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let id = insert(&CMDS, CmdState { pool: p.0, rec: Mutex::new(Rec::new()?) }, "command buffers")?;
            pool.cmds.lock().unwrap().push(id);
            out.push(Cmd(id));
        }
        Ok(out)
    }
    fn free_cmds(p: CmdPool, cmds: &[Cmd]) {
        let pool = unsafe { CMD_POOLS.object(p.0) };
        for c in cmds {
            if let Some(pool) = pool {
                pool.cmds.lock().unwrap().retain(|x| *x != c.0);
            }
            if let Some(st) = CMDS.remove(c.0) {
                debug_assert_eq!(st.pool, p.0);
                st.rec.lock().unwrap().recycle();
            }
        }
    }
    fn begin(cmd: Cmd, _once: bool) -> Result<(), String> {
        let mut r = rec(cmd);
        if r.recording {
            return Err("begin: already recording".into());
        }
        r.recycle();
        r.reset_storage();
        r.cb.beginCommandBufferWithAllocator(&r.alloc);
        // Its first encoder starts after all earlier work on the queue (`start_barrier`), or
        // after its ring's (`DS_SCOPED_BARRIERS`).
        r.scoped = scoped_fence();
        if let Some(f) = r.scoped {
            f.begun.fetch_add(1, Ordering::Relaxed);
        } else if start_barrier() {
            r.barred = ALL_STAGES;
        }
        r.recording = true;
        Ok(())
    }
    fn end(cmd: Cmd) -> Result<(), String> {
        let mut r = rec(cmd);
        if !r.recording {
            return Err("end: not recording".into());
        }
        r.finish();
        r.cb.endCommandBuffer();
        r.end_sides();
        r.recording = false;
        Ok(())
    }
    fn split(cmd: Cmd) -> Option<Cmd> {
        let mut r = rec(cmd);
        // (Debug groups and a scoped fence belong to one command buffer.)
        if !r.recording || r.pass.is_some() || r.cond != 0 || r.scoped.is_some() || r.label.is_some() || !start_barrier() || crate::gpu::hal::labels_on() {
            return None;
        }
        let next = device().dev.newCommandBuffer()?;
        let spare = SPARE_SIDES.lock().unwrap().pop();
        let side = match spare {
            Some(c) => c,
            None => Cmd(insert(&CMDS, CmdState { pool: 0, rec: Mutex::new(Rec::new().ok()?) }, "command buffers").ok()?),
        };
        if Self::begin(side, true).is_err() {
            return None;
        }
        r.finish();
        r.cb.endCommandBuffer();
        next.beginCommandBufferWithAllocator(&r.alloc);
        let before = std::mem::replace(&mut r.cb, next);
        r.parts.push((before, side));
        r.barred = ALL_STAGES;
        Some(side)
    }
    fn reset(cmd: Cmd) -> Result<(), String> {
        let mut r = rec(cmd);
        if r.recording {
            r.close();
            r.cb.endCommandBuffer();
            r.recording = false;
        }
        r.recycle();
        r.reset_storage();
        Ok(())
    }

    // ---- synchronisation ----
    fn create_fence(signalled: bool) -> Result<Fence, String> {
        let event = device().dev.newSharedEvent().ok_or("no shared event")?;
        insert(&FENCES, FenceData { event, target: AtomicU64::new(if signalled { 0 } else { 1 }) }, "fences").map(Fence)
    }
    fn destroy_fence(f: Fence) {
        drop(FENCES.remove(f.0));
    }
    fn reset_fence(f: Fence) -> Result<(), String> {
        let d = unsafe { FENCES.object(f.0) }.ok_or("reset of a null fence")?;
        d.target.store(d.event.signaledValue() + 1, Ordering::Release);
        Ok(())
    }
    fn fence_status(f: Fence) -> Result<bool, String> {
        let d = unsafe { FENCES.object(f.0) }.ok_or("status of a null fence")?;
        lost()?;
        Ok(d.event.signaledValue() >= d.target.load(Ordering::Acquire))
    }
    fn wait_fence(f: Fence, timeout_ns: u64) -> Result<bool, String> {
        let d = unsafe { FENCES.object(f.0) }.ok_or("wait on a null fence")?;
        wait_event(&d.event, d.target.load(Ordering::Acquire), timeout_ns)
    }
    fn create_timeline(initial: u64) -> Result<Timeline, String> {
        let event = device().dev.newSharedEvent().ok_or("no shared event")?;
        event.setSignaledValue(initial);
        insert(&TIMELINES, TimelineData { event }, "timelines").map(Timeline)
    }
    fn destroy_timeline(t: Timeline) {
        drop(TIMELINES.remove(t.0));
    }
    fn timeline_value(t: Timeline) -> u64 {
        unsafe { TIMELINES.object(t.0) }.map_or(0, |d| d.event.signaledValue())
    }
    fn signal_timeline(t: Timeline, v: u64) -> Result<(), String> {
        unsafe { TIMELINES.object(t.0) }.ok_or("signal of a null timeline")?.event.setSignaledValue(v);
        Ok(())
    }
    fn wait_timeline(t: Timeline, v: u64, timeout_ns: u64) -> Result<bool, String> {
        let d = unsafe { TIMELINES.object(t.0) }.ok_or("wait on a null timeline")?;
        wait_event(&d.event, v, timeout_ns)
    }
    fn submit(queue: Queue, cmds: &[Cmd], waits: &[(Timeline, u64, Wait)], signals: &[(Timeline, u64)], fence: Option<Fence>) -> Result<(), String> {
        // (The copy queue is the main queue; the compute queue exists with ordered async compute,
        // `Device::compute_queue`.)
        let cbs = command_buffers(cmds)?;
        let _q = SUBMIT.lock().unwrap();
        super::spares_aged();
        commit_residency();
        let zeroed = flush_zeroing();
        if let (Queue::Compute, Some(cq)) = (queue, &device().compute_queue) {
            // (The zeroing just committed on the main queue: waited for here too.)
            if let Some((ev, n)) = &zeroed {
                cq.waitForEvent_value(ev.as_ref(), *n);
            }
            for &(t, v, _) in waits {
                cq.waitForEvent_value(timeline_event(t)?, v);
            }
            commit_on(cq, &cbs, 0, " compute");
            for &(t, v) in signals {
                cq.signalEvent_value(timeline_event(t)?, v);
            }
            return signal_fence_on(cq, fence);
        }
        let q = &device().queue;
        for &(t, v, _) in waits {
            q.waitForEvent_value(timeline_event(t)?, v);
        }
        let note = if crate::gpu::timeline::on() {
            let tl = runtime_timelines().0;
            waits.iter().map(|&(t, v, _)| if t == tl.cpu_done { format!(" cpu{v}") } else if t == tl.batches { format!(" b{v}") } else { format!(" t{v}") }).collect::<String>()
        } else {
            String::new()
        };
        let tl = runtime_timelines().0;
        commit(&cbs, signals.iter().find(|s| s.0 == tl.batches).map_or(0, |s| s.1), &note);
        for &(t, v) in signals {
            q.signalEvent_value(timeline_event(t)?, v);
        }
        signal_progress();
        signal_fence(fence)
    }
    fn timelines() -> Timelines<Timeline> {
        runtime_timelines().0
    }
    fn progress_value() -> u64 {
        runtime_timelines().1.load(Ordering::Acquire)
    }
    fn submit_batches(batches: &[(&[Cmd], u64, u64, u64)], fence: Option<Fence>) -> Result<(), String> {
        // No copy or compute queue: the copied and compute waits never occur.
        let cbs: Vec<_> = batches.iter().map(|b| command_buffers(b.0)).collect::<Result<_, _>>()?;
        let tl = runtime_timelines().0;
        let batches_event = timeline_event(tl.batches)?;
        let _q = SUBMIT.lock().unwrap();
        super::spares_aged();
        commit_residency();
        flush_zeroing();
        let q = &device().queue;
        let cq_event = tl.compute.map(timeline_event).transpose()?;
        for (b, cbs) in batches.iter().zip(&cbs) {
            // (Ordered async compute: the compute queue's batch this one depends on.)
            if let (Some(e), true) = (cq_event, b.3 > 0) {
                q.waitForEvent_value(e, b.3);
            }
            commit(cbs, b.2, "");
            q.signalEvent_value(batches_event, b.2);
        }
        signal_progress();
        signal_fence(fence)
    }

    // ---- timestamps ----
    fn create_query_pool(n: u32) -> Result<QueryPool, String> {
        let n = n.max(1);
        if n > COUNTER_HEAP_ENTRIES {
            return Err(format!("counter heap: {n} timestamps asked of one pool, at most {COUNTER_HEAP_ENTRIES}"));
        }
        let mut slabs = COUNTER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        // A destroyed pool's range that fits (the rest of it stays free), else room at a heap's
        // end, else a new heap.
        let mut at = None;
        'find: for (k, sl) in slabs.iter_mut().enumerate() {
            if let Some(i) = sl.free.iter().position(|&(_, m)| m >= n) {
                let (b, m) = sl.free[i];
                if m == n {
                    sl.free.swap_remove(i);
                } else {
                    sl.free[i] = (b + n, m - n);
                }
                at = Some((k, b));
                break 'find;
            }
        }
        if at.is_none() {
            if let Some(k) = slabs.iter().position(|sl| COUNTER_HEAP_ENTRIES - sl.used >= n) {
                at = Some((k, slabs[k].used));
                slabs[k].used += n;
            }
        }
        let (slab, base) = match at {
            Some(x) => x,
            None if slabs.len() >= COUNTER_HEAP_LIMIT => {
                return Err(format!("counter heap: all {COUNTER_HEAP_LIMIT} shared heaps in use"));
            }
            None => {
                let hd = MTL4CounterHeapDescriptor::new();
                hd.setType(MTL4CounterHeapType::Timestamp);
                unsafe { hd.setCount(COUNTER_HEAP_ENTRIES as usize) };
                let heap = device().dev.newCounterHeapWithDescriptor_error(&hd).map_err(|e| format!("counter heap: {}", e.localizedDescription()))?;
                slabs.push(CounterSlab { heap, used: n, free: Vec::new() });
                (slabs.len() - 1, 0)
            }
        };
        let heap = slabs[slab].heap.clone();
        drop(slabs);
        unsafe { heap.invalidateCounterRange(NSRange::new(base as usize, n as usize)) };
        insert(&QUERY_POOLS, QueryPoolData { heap, slab, base, n }, "query pools").map(QueryPool)
    }
    fn destroy_query_pool(p: QueryPool) {
        if let Some(d) = QUERY_POOLS.remove(p.0) {
            let mut slabs = COUNTER_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(sl) = slabs.get_mut(d.slab) {
                sl.free.push((d.base, d.n));
            }
        }
    }
    fn query_ticks(p: QueryPool, first: u32, out: &mut [u64], wait: bool) -> Result<bool, String> {
        // Metal cannot wait on a counter heap: `wait` polls until every entry is written, for at
        // most 10 s.
        let t0 = std::time::Instant::now();
        loop {
            let mut v = vec![[0u64; 2]; out.len()];
            Self::query_ticks_available(p, first, &mut v)?;
            for (o, x) in out.iter_mut().zip(&v) {
                *o = x[0];
            }
            if v.iter().all(|x| x[1] != 0) {
                return Ok(true);
            }
            if !wait {
                return Ok(false);
            }
            if t0.elapsed() > std::time::Duration::from_secs(10) {
                return Err("timestamps not written after 10 s".into());
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
    fn query_ticks_available(p: QueryPool, first: u32, out: &mut [[u64; 2]]) -> Result<(), String> {
        let d = unsafe { QUERY_POOLS.object(p.0) }.ok_or("results of a null query pool")?;
        out.fill([0, 0]);
        let n = (out.len() as u32).min(d.n.saturating_sub(first));
        if n == 0 {
            return Ok(());
        }
        let data = unsafe { d.heap.resolveCounterRange(NSRange::new((d.base + first) as usize, n as usize)) }.ok_or("counter heap: no data")?;
        // (Unwritten and invalidated entries resolve to 0.)
        for (o, b) in out.iter_mut().zip(data.to_vec().chunks_exact(8)) {
            let t = u64::from_le_bytes(b.try_into().unwrap());
            *o = [t, (t != 0) as u64];
        }
        Ok(())
    }
    fn timestamp_period() -> f32 {
        (1e9 / device().dev.queryTimestampFrequency().max(1) as f64) as f32
    }

    // ---- recording ----
    fn barrier(cmd: Cmd, src: Stages, dst: Stages, _memory: &[MemoryBarrier], _images: &[ImageBarrier<Image>]) {
        let (Some(after), Some(before)) = (stages(src, true), stages(dst, false)) else { return };
        let mut r = rec(cmd);
        // (Scoped: earlier encoders are the ring fence's; only the open encoder's own barrier.)
        let scoped = r.scoped.is_some();
        if !scoped {
            r.barred |= after;
        }
        match &r.enc {
            Enc::Compute(e) => {
                let inner = after & COMPUTE_STAGES;
                let b = if (before & COMPUTE_STAGES).is_empty() { COMPUTE_STAGES } else { before & COMPUTE_STAGES };
                if !inner.is_empty() {
                    e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(inner, b, visibility());
                }
                if !scoped {
                    compute_barrier(e, after, b);
                }
            }
            Enc::Render(e) => {
                // (Inside a render pass: Vulkan allows only self-dependencies there.)
                let inner = after & RENDER_STAGES;
                let b = if (before & RENDER_STAGES).is_empty() { RENDER_STAGES } else { before & RENDER_STAGES };
                if !inner.is_empty() {
                    e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(inner, b, visibility());
                }
                if !scoped {
                    render_barrier(e, after, b, false);
                }
            }
            Enc::None => {}
        }
    }
    fn copy_buffer(cmd: Cmd, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        let _internal = Internal::begin(cmd, "copy buffer");
        let (Some(s), Some(d)) = (buffer_obj(src), buffer_obj(dst)) else { return };
        let e = rec(cmd).compute();
        for r in regions {
            unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(s, r.src_offset as usize, d, r.dst_offset as usize, r.size as usize) };
        }
    }
    fn fill_buffer(cmd: Cmd, buf: Buffer, offset: u64, size: u64, value: u32) {
        let _internal = Internal::begin(cmd, "fill");
        let Some(b) = buffer_obj(buf) else { return };
        let len = b.length() as u64;
        let size = if size == u64::MAX { (len.saturating_sub(offset)) & !3 } else { size };
        if size == 0 {
            return;
        }
        let bytes = value.to_le_bytes();
        let mut r = rec(cmd);
        let e = r.compute();
        if bytes.iter().all(|x| *x == bytes[0]) {
            unsafe { e.fillBuffer_range_value(b, NSRange::new(offset as usize, size as usize), bytes[0]) };
            return;
        }
        let words = (size / 4) as u32;
        let mut args = [0u8; 8];
        args[..4].copy_from_slice(&value.to_le_bytes());
        args[4..].copy_from_slice(&words.to_le_bytes());
        let a = r.ring.write(&args);
        let k = fill_kernel();
        unsafe {
            r.table.setAddress_atIndex(buffer_gpu_address(buf) + offset, 0);
            r.table.setAddress_atIndex(a.gpu, 1);
        }
        e.setComputePipelineState(&k.state);
        e.dispatchThreads_threadsPerThreadgroup(MTLSize { width: words as usize, height: 1, depth: 1 }, k.local);
    }
    fn update_buffer(cmd: Cmd, buf: Buffer, offset: u64, data: &[u8]) {
        let _internal = Internal::begin(cmd, "update buffer");
        let Some(d) = buffer_obj(buf) else { return };
        let mut r = rec(cmd);
        let a = r.ring.write(data);
        let src = buffer_obj(a.buffer).unwrap();
        let e = r.compute();
        unsafe { e.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, a.offset as usize, d, offset as usize, data.len()) };
    }
    fn update_label(cmd: Cmd, buf: Buffer, offset: u64, address: u64, data: &[u8]) {
        let mut r = rec(cmd);
        if crate::gpu::tune::metal_stages() & 2 == 0 || matches!(r.enc, Enc::Compute(_)) || data.len() > 8 {
            drop(r);
            return Metal::update_buffer(cmd, buf, offset, data);
        }
        // (One write per place, the last value: an encoder's copies have no order between them.
        // Places that overlap in part are written now, in order.)
        if let Some(l) = r.labels.iter_mut().find(|l| l.address == address && l.len == data.len()) {
            l.buf = buf;
            l.offset = offset;
            l.data[..data.len()].copy_from_slice(data);
            return;
        }
        if r.labels.iter().any(|l| l.overlaps(address, data.len())) {
            drop(r);
            return Metal::update_buffer(cmd, buf, offset, data);
        }
        let mut d = [0u8; 8];
        d[..data.len()].copy_from_slice(data);
        r.labels.push(Label { buf, offset, address, data: d, len: data.len() });
    }
    fn copy_buffer_to_image(cmd: Cmd, src: Buffer, dst: Image, _layout: Layout, regions: &[BufferImageCopy]) {
        let _internal = Internal::begin(cmd, "buffer to image");
        let (Some(b), Some((info, tex))) = (buffer_obj(src), image(dst)) else { return };
        let e = rec(cmd).compute();
        for r in regions {
            buffer_image(&e, b, tex, &info, r, true);
        }
    }
    fn copy_image_to_buffer(cmd: Cmd, src: Image, _layout: Layout, dst: Buffer, regions: &[BufferImageCopy]) {
        let _internal = Internal::begin(cmd, "image to buffer");
        let (Some(b), Some((info, tex))) = (buffer_obj(dst), image(src)) else { return };
        let e = rec(cmd).compute();
        for r in regions {
            buffer_image(&e, b, tex, &info, r, false);
        }
    }
    fn copy_image(cmd: Cmd, src: Image, _sl: Layout, dst: Image, _dl: Layout, regions: &[ImageCopy]) {
        let _internal = Internal::begin(cmd, "copy image");
        let (Some((si, st)), Some((di, dt))) = (image(src), image(dst)) else { return };
        let mut r = rec(cmd);
        let same = st.pixelFormat() == dt.pixelFormat();
        for c in regions {
            let s3 = si.ty == MTLTextureType::Type3D;
            let d3 = di.ty == MTLTextureType::Type3D;
            if same {
                let e = r.compute();
                let layers = if s3 { 1 } else { count(c.src_subresource.base_array_layer, c.src_subresource.layer_count, si.layers) };
                for l in 0..layers {
                    let size = MTLSize { width: c.extent.width as usize, height: c.extent.height as usize, depth: if s3 { c.extent.depth.max(1) as usize } else { 1 } };
                    let so = MTLOrigin { x: c.src_offset.x as usize, y: c.src_offset.y as usize, z: if s3 { c.src_offset.z as usize } else { 0 } };
                    let dz = if d3 { c.dst_offset.z as usize + if s3 { 0 } else { l as usize } } else { 0 };
                    let dor = MTLOrigin { x: c.dst_offset.x as usize, y: c.dst_offset.y as usize, z: dz };
                    let ss = if s3 { 0 } else { (c.src_subresource.base_array_layer + l) as usize };
                    let ds = if d3 { 0 } else { (c.dst_subresource.base_array_layer + l) as usize };
                    unsafe {
                        e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                            st,
                            ss,
                            c.src_subresource.mip_level as usize,
                            so,
                            size,
                            dt,
                            ds,
                            c.dst_subresource.mip_level as usize,
                            dor,
                        )
                    };
                }
                continue;
            }
            // Different formats of the same texel size: through a buffer, each side in its own
            // texel or block units.
            let Some((texel, _)) = copy_unit(&si, c.src_subresource.aspect_mask) else { continue };
            let sb = block(si.format);
            let db = block(di.format);
            let layers = if s3 { 1 } else { count(c.src_subresource.base_array_layer, c.src_subresource.layer_count, si.layers) };
            let bpr = c.extent.width.div_ceil(sb) * texel;
            let rows = c.extent.height.div_ceil(sb);
            let flat = bpr as u64 * c.extent.depth.max(1) as u64;
            // In strips through one small buffer: whole images through one of their size each
            // made and dropped gigabytes a second (Unreal's virtual texture atlases, 128 MiB a
            // copy, STAR WARS: Galactic Racer 2026-12-28), every one of them wired anew.
            let strip_rows = (STRIP / flat.max(1)).clamp(1, rows.max(1) as u64) as u32;
            let need = flat * strip_rows as u64;
            let used = r.strip.is_some();
            if r.strip.as_ref().is_none_or(|t| t.size < need) {
                let Ok(t) = Metal::create_buffer(need.max(STRIP), BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Device) else { continue };
                // (Copies recorded before still go through the smaller one.)
                let old = r.strip.replace(t);
                r.temps.extend(old);
            }
            let Some(tb) = r.strip.as_ref().and_then(|t| buffer_obj(t.buffer)) else { continue };
            let e = r.compute();
            if used {
                e.barrierAfterQueueStages_beforeStages_visibilityOptions(MTLStages::Blit, MTLStages::Blit, visibility());
            }
            for l in 0..layers {
                let mut row = 0;
                while row < rows {
                    let n = strip_rows.min(rows - row);
                    if used || l > 0 || row > 0 {
                        e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Blit, MTLStages::Blit, visibility());
                    }
                    let mut ssub = c.src_subresource;
                    ssub.base_array_layer += l;
                    ssub.layer_count = 1;
                    let mut so = c.src_offset;
                    so.y += (row * sb) as i32;
                    let ext = Extent3D { width: c.extent.width, height: (n * sb).min(c.extent.height - row * sb), depth: c.extent.depth };
                    buffer_image(&e, tb, st, &si, &BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: ssub, image_offset: so, image_extent: ext }, false);
                    e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Blit, MTLStages::Blit, visibility());
                    let mut dsub = c.dst_subresource;
                    dsub.base_array_layer += l;
                    dsub.layer_count = 1;
                    let mut d_o = c.dst_offset;
                    d_o.y += (row * db) as i32;
                    // (Up to the level's edge, which may cut its last blocks.)
                    let level = |whole: usize| (whole >> dsub.mip_level).max(1) as u32;
                    let left = level(dt.width()).saturating_sub(d_o.x as u32);
                    let below = level(dt.height()).saturating_sub(d_o.y as u32);
                    let ext = Extent3D { width: (c.extent.width.div_ceil(sb) * db).min(left), height: (n * db).min(below), depth: c.extent.depth };
                    buffer_image(&e, tb, dt, &di, &BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: dsub, image_offset: d_o, image_extent: ext }, true);
                    row += n;
                }
            }
        }
    }
    fn blit_image(cmd: Cmd, src: Image, _sl: Layout, dst: Image, _dl: Layout, regions: &[ImageBlit], filter: Filter) {
        let _internal = Internal::begin(cmd, "blit image");
        let (Some((si, st)), Some((di, dt))) = (image(src), image(dst)) else { return };
        let Some((dpf, _)) = pixel_format(di.format) else { return };
        let Some((spf, _)) = pixel_format(si.format) else { return };
        let name = |f: Format| f.name().unwrap_or("");
        let integer = |f: Format| name(f).contains("INT");
        if si.ty == MTLTextureType::Type3D || di.ty == MTLTextureType::Type3D || is_depth_stencil(dpf) || integer(si.format) || integer(di.format) {
            once!("metal: blits of 3D, depth/stencil or integer images are not implemented yet ({:?} -> {:?}); skipped", si.format, di.format);
            return;
        }
        let pipeline = match blit_pipeline(dpf) {
            Ok(p) => p,
            Err(e) => {
                once!("metal: {e}");
                return;
            }
        };
        let mut r = rec(cmd);
        let asked = as_asked(&di, dt);
        for b in regions {
            let (s, d) = (b.src_subresource, b.dst_subresource);
            let view = unsafe { st.newTextureViewWithPixelFormat_textureType_levels_slices(spf, MTLTextureType::Type2DArray, NSRange::new(s.mip_level as usize, 1), NSRange::new(0, si.layers as usize)) };
            let Some(view) = view else { continue };
            let (w, h) = ((st.width() >> s.mip_level).max(1) as f32, (st.height() >> s.mip_level).max(1) as f32);
            let [s0, s1] = b.src_offsets;
            let [d0, d1] = b.dst_offsets;
            // The viewport runs from the smaller destination corner; a mirrored destination flips
            // the source coordinates instead.
            let (mut u0, mut u1, mut v0, mut v1) = (s0.x as f32 / w, s1.x as f32 / w, s0.y as f32 / h, s1.y as f32 / h);
            if d1.x < d0.x {
                std::mem::swap(&mut u0, &mut u1);
            }
            if d1.y < d0.y {
                std::mem::swap(&mut v0, &mut v1);
            }
            let vp = MTLViewport { originX: d0.x.min(d1.x) as f64, originY: d0.y.min(d1.y) as f64, width: (d1.x - d0.x).unsigned_abs() as f64, height: (d1.y - d0.y).unsigned_abs() as f64, znear: 0.0, zfar: 1.0 };
            if vp.width == 0.0 || vp.height == 0.0 {
                continue;
            }
            let layers = count(d.base_array_layer, d.layer_count, di.layers);
            for l in 0..layers {
                let mut args = [0u8; 32];
                for (i, v) in [u0, v0, u1, v1, (s.base_array_layer + l) as f32, 0.0].iter().enumerate() {
                    args[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                let a = r.ring.write(&args);
                let rp = MTL4RenderPassDescriptor::new();
                let att = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
                att.setTexture(Some(asked.as_deref().unwrap_or(dt)));
                att.setLevel(d.mip_level as usize);
                att.setSlice((d.base_array_layer + l) as usize);
                att.setLoadAction(MTLLoadAction::Load);
                att.setStoreAction(MTLStoreAction::Store);
                let e = r.render(&rp);
                unsafe {
                    r.rtable.setAddress_atIndex(a.gpu, 1);
                    r.rtable.setTexture_atIndex(view.gpuResourceID(), 0);
                    r.rtable.setSamplerState_atIndex(MTLResourceID::from_raw(blit_sampler(filter)), 0);
                }
                e.setRenderPipelineState(&pipeline);
                e.setArgumentTable_atStages(&r.rtable, MTLRenderStages::Vertex | MTLRenderStages::Fragment);
                e.setViewport(vp);
                unsafe { e.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
                r.end_render(&e);
            }
            r.views.push(view);
        }
        r.views.extend(asked);
    }
    fn clear_color_image(cmd: Cmd, image_: Image, _layout: Layout, value: ClearColor, ranges: &[Subresources]) {
        let _internal = Internal::begin(cmd, "clear color");
        let Some((info, tex)) = image(image_) else { return };
        if !Metal::format_caps(info.format).contains(crate::gpu::hal::FormatCaps::COLOR_TARGET) {
            once!("metal: clears of {:?} images (not renderable) are not implemented; skipped", info.format);
            return;
        }
        let asked = as_asked(&info, tex);
        let tex = asked.as_deref().unwrap_or(tex);
        let mut r = rec(cmd);
        each_target(tex, &info, ranges, |level, slice, plane| {
            let rp = MTL4RenderPassDescriptor::new();
            let a = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(tex));
            a.setLevel(level);
            if plane { a.setDepthPlane(slice) } else { a.setSlice(slice) }
            a.setLoadAction(MTLLoadAction::Clear);
            a.setStoreAction(MTLStoreAction::Store);
            a.setClearColor(clear_color(value));
            {
                let e = r.render(&rp);
                r.end_render(&e);
            }
        });
        r.views.extend(asked);
    }
    fn clear_depth_stencil_image(cmd: Cmd, image_: Image, _layout: Layout, depth: f32, stencil: u32, ranges: &[Subresources]) {
        let _internal = Internal::begin(cmd, "clear depth");
        let Some((info, tex)) = image(image_) else { return };
        let Some((pf, _)) = pixel_format(info.format) else { return };
        let has_depth = pf != MTLPixelFormat::Stencil8;
        let has_stencil = matches!(pf, MTLPixelFormat::Stencil8 | MTLPixelFormat::Depth32Float_Stencil8);
        let mut r = rec(cmd);
        for range in ranges {
            let d = has_depth && range.aspects.contains(Aspects::DEPTH);
            let s = has_stencil && range.aspects.contains(Aspects::STENCIL);
            if !d && !s {
                continue;
            }
            each_target(tex, &info, std::slice::from_ref(range), |level, slice, _| {
                let rp = MTL4RenderPassDescriptor::new();
                if d {
                    let a = rp.depthAttachment();
                    a.setTexture(Some(tex));
                    a.setLevel(level);
                    a.setSlice(slice);
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setStoreAction(MTLStoreAction::Store);
                    a.setClearDepth(depth as f64);
                }
                if s {
                    let a = rp.stencilAttachment();
                    a.setTexture(Some(tex));
                    a.setLevel(level);
                    a.setSlice(slice);
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setStoreAction(MTLStoreAction::Store);
                    a.setClearStencil(stencil);
                }
                {
                let e = r.render(&rp);
                r.end_render(&e);
            }
            });
        }
    }

    fn bind_pipeline(cmd: Cmd, at: BindPoint, p: Pipeline) {
        let Some(d) = (unsafe { PIPELINES.object(p.0) }) else { return };
        let mut r = rec(cmd);
        match at {
            BindPoint::Compute => {
                let Some(c) = &d.compiled else {
                    once!("metal: a graphics pipeline bound for compute; ignored");
                    return;
                };
                // A fresh pipeline starts a new pushed set (the core pushes it whole).
                r.compute.pipeline = Some(c.clone());
                r.compute.pushed.clear();
                r.compute.pushed_layout = 0;
            }
            BindPoint::Graphics => {
                let Some(g) = &d.gfx else {
                    once!("metal: a compute pipeline bound for graphics; ignored");
                    return;
                };
                r.gfx.bind(g.clone());
            }
        }
    }
    fn bind_set(cmd: Cmd, at: BindPoint, _layout: PipelineLayout, set: DescSet) {
        let mut r = rec(cmd);
        match at {
            BindPoint::Compute => r.compute.set = set.0,
            BindPoint::Graphics => r.gfx.binds.set = set.0,
        }
    }
    fn push_bindings(cmd: Cmd, at: BindPoint, layout: PipelineLayout, buffers: &[(u32, DescKind, BufferRange)], images: &[(u32, DescKind, &[ImageBinding])]) {
        let mut g = rec(cmd);
        let r = &mut *g;
        let b = match at {
            BindPoint::Compute => &mut r.compute,
            BindPoint::Graphics => &mut r.gfx.binds,
        };
        b.set = 0;
        // Only the bindings that changed since the last push of this layout come: merged into
        // the kept ones (another layout starts a new set).
        if b.pushed_layout != layout.0 {
            b.pushed.clear();
            b.pushed_layout = layout.0;
        }
        write_values(&mut b.pushed, buffers, images);
    }
    fn push_constants(cmd: Cmd, _layout: PipelineLayout, _stages: ShaderStages, offset: u32, data: &[u8]) {
        let o = offset as usize;
        let end = (o + data.len()).min(256);
        if o < end {
            rec(cmd).push[o..end].copy_from_slice(&data[..end - o]);
        }
    }

    fn dispatch(cmd: Cmd, x: u32, y: u32, z: u32) {
        dispatch_at(cmd, [0; 3], [x, y, z], None);
    }
    fn dispatch_base(cmd: Cmd, base: [u32; 3], count: [u32; 3]) {
        dispatch_at(cmd, base, count, None);
    }
    fn dispatch_indirect(cmd: Cmd, buf: Buffer, offset: u64) {
        let a = buffer_gpu_address(buf);
        if a != 0 {
            dispatch_at(cmd, [0; 3], [1; 3], Some(a + offset));
        }
    }

    fn begin_rendering(cmd: Cmd, d: &RenderingDesc<ImageView>) {
        render::begin(&mut rec(cmd), d);
    }
    fn end_rendering(cmd: Cmd) {
        let mut r = rec(cmd);
        // (The pass first: closing its encoder here is no reopening.)
        let pass = r.pass.take();
        r.close();
        if render::route_stats_on() {
            r.ended = pass.map(|p| (p.attachments(), false));
        }
    }
    fn clear_attachments(cmd: Cmd, clears: &[ClearAttachment], rects: &[Rect]) {
        render::clear_attachments(&mut rec(cmd), clears, rects);
    }
    /// Conditional clears only: Metal has no predication, so a clear quad recorded inside reads
    /// the dword itself and draws nothing where it is 0 (`render::clear_quads`). That is all the
    /// executor records there (`Exec::clear_on_gpu`); a draw or dispatch inside would run
    /// unconditionally.
    fn conditional() -> bool {
        std::env::var("DS_METAL_CONDITIONAL").ok().as_deref() != Some("0")
    }
    /// (The clear quad reads the dword by its GPU address.)
    fn conditional_on(buf: Buffer) -> bool {
        Self::conditional() && buffer_gpu_address(buf) != 0
    }
    fn begin_conditional(cmd: Cmd, buf: Buffer, offset: u64) {
        let a = buffer_gpu_address(buf);
        // (Callers ask `conditional_on` first. A buffer without an address here would make the
        // clears unconditional, `cond` 0 meaning none: reported, and the clears run unconditionally.)
        if a == 0 {
            crate::error!("metal: begin_conditional on a buffer without a GPU address: the clears recorded run unconditionally");
        }
        rec(cmd).cond = if a != 0 { a + offset } else { 0 };
    }
    fn end_conditional(cmd: Cmd) {
        rec(cmd).cond = 0;
    }
    fn set_viewport(cmd: Cmd, v: Viewport) {
        rec(cmd).gfx.set(|g| g.viewport = Some(v));
    }
    fn set_scissor(cmd: Cmd, r: Rect) {
        rec(cmd).gfx.set(|g| g.scissor = Some(r));
    }
    fn set_cull_mode(cmd: Cmd, c: CullMode) {
        rec(cmd).gfx.set(|g| g.cull = c);
    }
    fn set_front_face(cmd: Cmd, f: FrontFace) {
        rec(cmd).gfx.set(|g| g.front = f);
    }
    fn set_topology(cmd: Cmd, t: Topology) {
        rec(cmd).gfx.topology = t;
    }
    fn set_primitive_restart(cmd: Cmd, on: bool) {
        // (Metal restarts strips at the all-ones index always; lists ignore it, as on Vulkan.)
        rec(cmd).gfx.restart = on;
    }
    fn set_rasterizer_discard(cmd: Cmd, on: bool) {
        rec(cmd).gfx.discard = on;
    }
    fn set_depth_test(cmd: Cmd, on: bool) {
        rec(cmd).gfx.set(|g| g.ds.test = on);
    }
    fn set_depth_write(cmd: Cmd, on: bool) {
        rec(cmd).gfx.set(|g| g.ds.write = on);
    }
    fn set_depth_compare(cmd: Cmd, op: CompareOp) {
        rec(cmd).gfx.set(|g| g.ds.compare = op);
    }
    fn set_depth_bias_enable(cmd: Cmd, on: bool) {
        rec(cmd).gfx.set(|g| g.bias_on = on);
    }
    fn set_depth_bias(cmd: Cmd, constant: f32, clamp: f32, slope: f32) {
        rec(cmd).gfx.set(|g| g.bias = [constant, clamp, slope]);
    }
    fn set_depth_bounds_enable(cmd: Cmd, on: bool) {
        rec(cmd).gfx.set(|g| g.bounds_on = on);
    }
    fn set_depth_bounds(cmd: Cmd, min: f32, max: f32) {
        rec(cmd).gfx.set(|g| g.bounds = [min, max]);
    }
    fn set_stencil_test(cmd: Cmd, on: bool) {
        rec(cmd).gfx.set(|g| g.ds.stencil = on);
    }
    fn set_stencil_op(cmd: Cmd, face: StencilFace, fail: StencilOp, pass: StencilOp, depth_fail: StencilOp, compare: CompareOp) {
        rec(cmd).gfx.set(|g| {
            let f = &mut g.ds.faces[face as usize];
            (f.fail, f.pass, f.depth_fail, f.compare) = (fail, pass, depth_fail, compare);
        });
    }
    fn set_stencil_compare_mask(cmd: Cmd, face: StencilFace, mask: u32) {
        rec(cmd).gfx.set(|g| g.ds.faces[face as usize].read_mask = mask as u8);
    }
    fn set_stencil_write_mask(cmd: Cmd, face: StencilFace, mask: u32) {
        rec(cmd).gfx.set(|g| g.ds.faces[face as usize].write_mask = mask as u8);
    }
    fn set_stencil_reference(cmd: Cmd, face: StencilFace, reference: u32) {
        rec(cmd).gfx.set(|g| g.reference[face as usize] = reference);
    }
    fn set_blend_constants(cmd: Cmd, c: [f32; 4]) {
        rec(cmd).gfx.set(|g| g.blend = c);
    }
    fn draw_state(cmd: Cmd, s: &crate::gpu::hal::DrawState) {
        let face = |f: &crate::gpu::hal::StencilFaceState| render::Face {
            fail: f.fail,
            pass: f.pass,
            depth_fail: f.depth_fail,
            compare: f.compare,
            read_mask: f.compare_mask as u8,
            write_mask: f.write_mask as u8,
        };
        let mut r = rec(cmd);
        let g = &mut r.gfx;
        g.viewport = Some(s.viewport);
        g.scissor = Some(s.scissor);
        g.cull = s.cull;
        g.front = s.front;
        g.topology = s.topology;
        g.restart = s.restart;
        g.discard = false;
        g.ds = render::DepthStencil { test: s.depth_test, write: s.depth_write, compare: s.depth_compare, stencil: s.stencil_test, faces: [face(&s.faces[0]), face(&s.faces[1])] };
        g.reference = [s.faces[0].reference, s.faces[1].reference];
        g.bias_on = s.bias.is_some();
        if let Some(b) = s.bias {
            g.bias = b;
        }
        g.bounds_on = false;
        g.blend = s.blend;
        g.dirty = true;
    }
    fn set_line_width(_cmd: Cmd, w: f32) {
        if w != 1.0 {
            once!("metal: wide lines ({w}) are not supported; drawn 1 pixel wide");
        }
    }

    fn bind_index_buffer(cmd: Cmd, buf: Buffer, offset: u64, ty: IndexType) {
        rec(cmd).gfx.index = Some((buf, offset, ty));
    }
    fn draw(cmd: Cmd, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        render::draw(&mut rec(cmd), render::Call::Direct { count: vertices, instances, first: first_vertex, vertex_offset: 0, first_instance, indexed: false });
    }
    fn draw_indexed(cmd: Cmd, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        render::draw(&mut rec(cmd), render::Call::Direct { count: indices, instances, first: first_index, vertex_offset, first_instance, indexed: true });
    }
    fn draw_indirect(cmd: Cmd, buf: Buffer, offset: u64, count: u32, stride: u32) {
        render::draw(&mut rec(cmd), render::Call::Indirect { args: (buf, offset), stride, max: count, count: None, indexed: false });
    }
    fn draw_mesh_tasks(cmd: Cmd, x: u32, y: u32, z: u32) {
        render::draw_mesh(&mut rec(cmd), render::MeshCall::Direct([x, y, z]));
    }
    fn draw_mesh_tasks_indirect(cmd: Cmd, buf: Buffer, offset: u64, count: u32, stride: u32) {
        render::draw_mesh(&mut rec(cmd), render::MeshCall::Indirect { args: (buf, offset), count, stride });
    }
    fn draw_indexed_indirect(cmd: Cmd, buf: Buffer, offset: u64, count: u32, stride: u32) {
        render::draw(&mut rec(cmd), render::Call::Indirect { args: (buf, offset), stride, max: count, count: None, indexed: true });
    }
    fn draw_indirect_count(cmd: Cmd, buf: Buffer, offset: u64, count_buf: Buffer, count_offset: u64, max: u32, stride: u32) {
        render::draw(&mut rec(cmd), render::Call::Indirect { args: (buf, offset), stride, max, count: Some((count_buf, count_offset)), indexed: false });
    }
    fn draw_indexed_indirect_count(cmd: Cmd, buf: Buffer, offset: u64, count_buf: Buffer, count_offset: u64, max: u32, stride: u32) {
        render::draw(&mut rec(cmd), render::Call::Indirect { args: (buf, offset), stride, max, count: Some((count_buf, count_offset)), indexed: true });
    }

    fn write_timestamp(cmd: Cmd, pool: QueryPool, index: u32) {
        let Some(d) = (unsafe { QUERY_POOLS.object(pool.0) }) else { return };
        if index >= d.n {
            return;
        }
        // Between encoders, so it falls after the work recorded before it and before the work
        // after it (an encoder's own relaxed timestamps may be taken at its start).
        let mut r = rec(cmd);
        r.close();
        unsafe { r.cb.writeTimestampIntoHeap_atIndex(&d.heap, (d.base + index) as usize) };
    }
    fn host_reset_queries(pool: QueryPool, first: u32, n: u32) {
        Self::reset_queries(Cmd::NULL, pool, first, n)
    }
    fn reset_queries(_cmd: Cmd, pool: QueryPool, first: u32, n: u32) {
        let Some(d) = (unsafe { QUERY_POOLS.object(pool.0) }) else { return };
        let n = n.min(d.n.saturating_sub(first));
        if n > 0 {
            unsafe { d.heap.invalidateCounterRange(NSRange::new((d.base + first) as usize, n as usize)) };
        }
    }

    fn waiting_cores() -> Option<u32> {
        static N: OnceLock<u32> = OnceLock::new();
        // (Unknown: as the smallest Apple silicon GPU.)
        Some(*N.get_or_init(|| gpu_cores().unwrap_or(7)))
    }

    // ---- memory ----
    fn card_size() -> u64 {
        super::unified_budget()
    }
    fn card_room() -> u64 {
        let (used, budget) = Self::device_budget().unwrap_or_default();
        budget.saturating_sub(used)
    }
    fn budget_share(div: u64, max: u64) -> u64 {
        (Self::card_size() / div.max(1)).min(max)
    }
    fn system_fallback() -> bool {
        // (Unified memory: there is no other memory to fall back to.)
        false
    }
    fn system_can_take(_size: u64) -> bool {
        false
    }
    fn sparse_images() -> bool {
        // (Placement-sparse textures, `create_image_without_top`: Apple GPUs of Metal 4 all take
        // them; one a format refuses is made whole.)
        true
    }
    fn memory_lines() -> [String; 4] {
        let d = &device().dev;
        let mib = |b: u64| b >> 20;
        let [b, i, v, s] = live_counts();
        [
            format!("metal: unified memory, working set {} MiB, allocated {} MiB; {}", mib(d.recommendedMaxWorkingSetSize()), mib(d.currentAllocatedSize() as u64), super::residency_status()),
            "metal: no allocation gate".to_string(),
            "metal: no host fallback (unified memory)".to_string(),
            format!("metal: {b} buffers, {i} images, {v} views, {s} samplers"),
        ]
    }
    fn note_gpu_range(_buf: Buffer, _va: u64, _size: u64, _what: &dyn Fn() -> String) {}
    fn note_gpu_dropped(_buf: Buffer) {}
    fn note_gpu_freed(_buf: Buffer) {}
    fn device_budget() -> Option<(u64, u64)> {
        // (What the GPU side adds: the guest imports are the title's own pages.)
        let used = (device().dev.currentAllocatedSize() as u64).saturating_sub(super::IMPORTED_BYTES.load(std::sync::atomic::Ordering::Relaxed));
        Some((used, super::pressure_budget(used)))
    }
    fn image_bytes() -> Option<u64> {
        None
    }
    fn idle_image_bytes() -> u64 {
        0
    }
    fn note_promoted(_n: u64) {}
    fn memory_stats() -> crate::gpu::hal::MemoryStats {
        crate::gpu::hal::MemoryStats::default()
    }
    fn bar_room() -> Option<u64> {
        // (Unified memory: no separate host-visible pool.)
        None
    }
    fn host_budget() -> Option<(u64, u64)> {
        // (Unified memory: the device's budget is the host's.)
        Self::device_budget()
    }
    // (`device_budget` leaves them out: they are the title's own pages.)
    const HOST_BUDGET_COUNTS_IMPORTS: bool = false;
    fn calibrate() -> Option<(u64, i64)> {
        // A GPU tick and the platform counter (`QueryPerformanceCounter`: CLOCK_MONOTONIC in
        // nanoseconds on Unix) taken together: the counter read on both sides of the GPU sample,
        // its midpoint paired with the tick (`calibrate_with_error` checks the window).
        calibrate_with_error().map(|(gpu, host, _)| (gpu, host))
    }
    fn image_memory_status() -> String {
        String::new()
    }

    // ---- diagnostics ----
    fn labels_on() -> bool {
        // (As on Vulkan: DS_GPU_LABELS=1, for Xcode's GPU capture here; 2 and 3: `labels_mode`.)
        labels_mode() != 0
    }
    fn label_begin(cmd: Cmd, name: &str) {
        if labels_mode() >= 2 {
            // Encoders are not split (3: compute encoders are, at each label): the next encoder
            // opened takes the latest label.
            let mut r = rec(cmd);
            if labels_mode() == 3 && matches!(r.enc, Enc::Compute(_)) {
                r.close();
            }
            r.label = Some(NSString::from_str(name));
            return;
        }
        if Self::labels_on() {
            // Debug groups of the command buffer span encoders; they are pushed between them.
            let mut r = rec(cmd);
            r.close();
            let l = NSString::from_str(name);
            r.cb.pushDebugGroup(&l);
            r.label = Some(l);
        }
    }
    fn label_end(cmd: Cmd) {
        if labels_mode() == 1 {
            let mut r = rec(cmd);
            r.close();
            r.cb.popDebugGroup();
            r.label = None;
        }
    }
    fn checkpoints_on() -> bool {
        // (No GPU checkpoints on Metal.)
        false
    }
    fn checkpoint(_cmd: Cmd, _kind: u64, _value: u64) {}
    fn checkpoint_report() -> String {
        String::new()
    }
}

/// The platform counter (`crate::platform::os::QueryPerformanceCounter`'s domain: CLOCK_MONOTONIC
/// nanoseconds).
fn host_counter() -> i64 {
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}

/// A GPU timestamp tick (the counter heaps' domain, `timestamp_period` ns each) and the platform
/// counter at the same moment, with the uncertainty (ns): the counter is read before and after
/// the GPU sample, the narrowest of a few tries kept. (`sampleTimestamps` gives the GPU's time in
/// nanoseconds; the counter heaps count ticks of `queryTimestampFrequency`: measured on an M4 Max,
/// 24 MHz. The sample is converted to ticks.)
pub(crate) fn calibrate_with_error() -> Option<(u64, i64, i64)> {
    let dev = &device().dev;
    let freq = dev.queryTimestampFrequency().max(1) as u128;
    let mut best: Option<(u64, i64, i64)> = None;
    for _ in 0..5 {
        let (mut cpu, mut gpu) = (0u64, 0u64);
        let before = host_counter();
        unsafe { dev.sampleTimestamps_gpuTimestamp(NonNull::from(&mut cpu), NonNull::from(&mut gpu)) };
        let after = host_counter();
        let window = after - before;
        if gpu != 0 && best.is_none_or(|b| window < b.2) {
            best = Some(((gpu as u128 * freq / 1_000_000_000) as u64, before + window / 2, window));
        }
    }
    best
}

/// `METAL_SPV_DUMP=<dir>`: every stage built is written there once (by its hash, as `.spv`), and
/// each failed build appends `kind stage-hashes: error` to `failures.txt` (the captured stages
/// the backend's tests build again).
fn dump_dir() -> Option<&'static std::path::Path> {
    static D: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    D.get_or_init(|| {
        let d = std::path::PathBuf::from(std::env::var_os("METAL_SPV_DUMP")?);
        std::fs::create_dir_all(&d).ok()?;
        Some(d)
    })
    .as_deref()
}

fn dump_stages<'a>(stages: impl Iterator<Item = &'a [u32]>) {
    let Some(d) = dump_dir() else { return };
    for w in stages {
        let path = d.join(format!("{:016x}.spv", super::super::store::hash(&[w])));
        if !path.exists() {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let _ = std::fs::write(path, bytes);
        }
    }
}

fn dump_failure<'a>(kind: char, stages: impl Iterator<Item = &'a [u32]>, e: &str) {
    let Some(d) = dump_dir() else { return };
    let ids: Vec<String> = stages.map(|w| format!("{:016x}", super::super::store::hash(&[w]))).collect();
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(d.join("failures.txt")) {
        let _ = writeln!(f, "{kind} {}: {}", ids.join(","), e.lines().next().unwrap_or(""));
    }
}

// ---- new images read as zero ----------------------------------------------------------------------

/// Images made since the last submission, to clear before it (`zero_later`): the texture, its
/// format and its slices.
static ZEROING: Mutex<Vec<(Shared<Mtl<dyn MTLTexture>>, Format, u32, u32)>> = Mutex::new(Vec::new());

struct Shared<T>(T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// Bytes of zeros the clears copy from (rows of an image level at a time).
const ZEROS: usize = 4 << 20;

/// A new image is cleared to zero before the next submission's work (Metal does not clear new
/// private textures: recycled memory keeps old contents, e.g. half floats reading as infinity).
/// Every format the same way, by copies from a buffer of zeros (compressed formats in blocks,
/// both planes of depth-stencil ones): no image usage is needed and the values are exact.
pub(super) fn zero_later(tex: &ProtocolObject<dyn MTLTexture>, format: Format, slices: u32) {
    zero_later_from(tex, format, slices, 0);
}

/// `zero_later` of the levels from `first` on (a texture without its top levels holds no others).
pub(super) fn zero_later_from(tex: &ProtocolObject<dyn MTLTexture>, format: Format, slices: u32, first: u32) {
    use objc2::Message;
    ZEROING.lock().unwrap().push((Shared(tex.retain()), format, slices, first));
}

/// The clears' own objects, and the ones the GPU has not finished.
struct Zeroer {
    zeros: Mtl<dyn MTLBuffer>,
    done: Mtl<dyn MTLSharedEvent>,
    n: u64,
    flights: Vec<ZeroFlight>,
}

/// A command buffer of clears in flight with what it clears (kept until done).
struct ZeroFlight {
    n: u64,
    _alloc: Mtl<dyn MTL4CommandAllocator>,
    _cb: Mtl<dyn MTL4CommandBuffer>,
    textures: Vec<Shared<Mtl<dyn MTLTexture>>>,
    /// Those destroyed since: they leave the residency set once it is done.
    leaving: Vec<Shared<Mtl<dyn MTLTexture>>>,
}

/// Locked before `ZEROING`, for as long as clears move from there to a flight: an image is always
/// in one of the two while a clear of it is to come.
static ZEROER: Mutex<Option<Shared<Zeroer>>> = Mutex::new(None);

/// Drops the flights the GPU has finished; their destroyed textures leave the residency set.
fn land_zeroing(z: &mut Zeroer) {
    if z.flights.is_empty() {
        return;
    }
    let reached = z.done.signaledValue();
    z.flights.retain_mut(|f| {
        if f.n > reached {
            return true;
        }
        for t in f.leaving.drain(..) {
            resident_remove(ProtocolObject::from_retained(t.0));
        }
        false
    });
}

fn same_texture(a: &ProtocolObject<dyn MTLTexture>, b: &ProtocolObject<dyn MTLTexture>) -> bool {
    std::ptr::eq(a as *const _ as *const u8, b as *const _ as *const u8)
}

/// `tex`, destroyed, leaves the residency set, but not before a clear that still writes it: one
/// not committed yet is dropped, one in flight keeps the texture resident until it is done. (A
/// clear of a texture outside the set is a GPU fault, and it took other command buffers' work
/// with it, whose results were just missing: an image made and destroyed before the next
/// submission.) Waits for nothing: the queue may itself wait for the calling thread.
pub(super) fn remove_after_zeroing(tex: Mtl<dyn MTLTexture>) {
    let mut g = ZEROER.lock().unwrap();
    ZEROING.lock().unwrap().retain(|p| !same_texture(&p.0 .0, &tex));
    if let Some(Shared(z)) = g.as_mut() {
        let reached = z.done.signaledValue();
        if let Some(f) = z.flights.iter_mut().rev().find(|f| f.n > reached && f.textures.iter().any(|t| same_texture(&t.0, &tex))) {
            f.leaving.push(Shared(tex));
            return;
        }
    }
    resident_remove(ProtocolObject::from_retained(tex));
}

/// Whether a clear of `tex` is still to come or in flight.
pub(super) fn zeroing_pending(tex: &ProtocolObject<dyn MTLTexture>) -> bool {
    let g = ZEROER.lock().unwrap();
    ZEROING.lock().unwrap().iter().any(|p| same_texture(&p.0 .0, tex))
        || g.as_ref().is_some_and(|Shared(z)| {
            let reached = z.done.signaledValue();
            z.flights.iter().any(|f| f.n > reached && f.textures.iter().any(|t| same_texture(&t.0, tex)))
        })
}

/// The clears `zero_later` queued, in a command buffer committed now; the queue waits for them
/// before anything committed after (the submission that follows), so nothing reads an image
/// before it is zero. Called under `SUBMIT`.
fn flush_zeroing() -> Option<(Mtl<dyn MTLSharedEvent>, u64)> {
    let mut g = ZEROER.lock().unwrap();
    if let Some(Shared(z)) = g.as_mut() {
        land_zeroing(z);
    }
    let pending = std::mem::take(&mut *ZEROING.lock().unwrap());
    if pending.is_empty() {
        return None;
    }
    // (Again, after they were taken: another thread may have made one of them since the caller's
    // commit, and its clear would write a texture the GPU has no mapping of yet. An image joins
    // the set before its clear is queued.)
    commit_residency();
    let d = device();
    let z = &mut g
        .get_or_insert_with(|| {
            let zeros = d.dev.newBufferWithLength_options(ZEROS, objc2_metal::MTLResourceOptions::StorageModeShared).expect("Metal: zero buffer");
            unsafe { zeros.contents().as_ptr().cast::<u8>().write_bytes(0, ZEROS) };
            resident_add(zeros.as_ref());
            commit_residency();
            let done = d.dev.newSharedEvent().expect("Metal: shared event");
            let _ = ZERO_DONE.set(Shared(done.clone()));
            Shared(Zeroer { zeros, done, n: 0, flights: Vec::new() })
        })
        .0;
    let alloc = d.dev.newCommandAllocator().expect("Metal: command allocator");
    let cb = d.dev.newCommandBuffer().expect("Metal: command buffer");
    cb.beginCommandBufferWithAllocator(&alloc);
    let e = encoder(|| cb.computeCommandEncoder()).expect("Metal: compute encoder");
    for (t, f, slices, first) in &pending {
        zero_texture(&e, &z.zeros, &t.0, *f, *slices, *first);
    }
    e.endEncoding();
    cb.endCommandBuffer();
    z.n += 1;
    let n = z.n;
    ZERO_N.store(n, Ordering::Release);
    commit(std::slice::from_ref(&cb), 0, " zeroing");
    let ev: &ProtocolObject<dyn objc2_metal::MTLEvent> = z.done.as_ref();
    d.queue.signalEvent_value(ev, n);
    d.queue.waitForEvent_value(ev, n);
    ZEROED.fetch_add(pending.len() as u64, Ordering::Relaxed);
    z.flights.push(ZeroFlight { n, _alloc: alloc, _cb: cb, textures: pending.into_iter().map(|p| p.0).collect(), leaving: Vec::new() });
    Some((z.done.clone(), n))
}

/// The zeroing's event and the last value a committed clear signals (`forget_zeroing`).
static ZERO_DONE: OnceLock<Shared<Mtl<dyn MTLSharedEvent>>> = OnceLock::new();
static ZERO_N: AtomicU64 = AtomicU64::new(0);

/// Before `tex`'s memory goes (a texture without its top levels frees its heap with it): its
/// clear dropped if not committed yet, and the clears committed so far waited for.
pub(super) fn forget_zeroing(tex: &ProtocolObject<dyn MTLTexture>) {
    {
        let _z = ZEROER.lock().unwrap();
        ZEROING.lock().unwrap().retain(|p| !same_texture(&p.0 .0, tex));
    }
    let n = ZERO_N.load(Ordering::Acquire);
    if let (Some(ev), true) = (ZERO_DONE.get(), n > 0) {
        if ev.0.signaledValue() < n {
            let _ = wait_event(&ev.0, n, 10_000_000_000);
        }
    }
}

/// Clears of new images queued so far, committed now (for work committed outside `submit`: the
/// presenter, tests' own command buffers): later commits read them as zero.
pub fn flush_new_images() {
    let _q = SUBMIT.lock().unwrap();
    commit_residency();
    flush_zeroing();
}

/// Images cleared by `flush_zeroing`.
pub static ZEROED: AtomicU64 = AtomicU64::new(0);

/// Copies zeros into every level and slice of `t` (each plane of a depth-stencil format).
fn zero_texture(e: &ProtocolObject<dyn MTL4ComputeCommandEncoder>, zeros: &ProtocolObject<dyn MTLBuffer>, t: &ProtocolObject<dyn MTLTexture>, f: Format, slices: u32, first: u32) {
    let pf = t.pixelFormat();
    let planes: &[(u32, MTLBlitOption)] = match pf {
        MTLPixelFormat::Depth32Float_Stencil8 => &[(4, MTLBlitOption::DepthFromDepthStencil), (1, MTLBlitOption::StencilFromDepthStencil)],
        MTLPixelFormat::Depth32Float => &[(4, MTLBlitOption::None)],
        MTLPixelFormat::Depth16Unorm => &[(2, MTLBlitOption::None)],
        MTLPixelFormat::Stencil8 => &[(1, MTLBlitOption::None)],
        _ => &[(0, MTLBlitOption::None)],
    };
    let block = if f.is_compressed() { 4 } else { 1 };
    let texel = match f.texel_bytes() {
        0 if f.is_compressed() => 8,
        n => n as usize,
    };
    let is3d = t.textureType() == MTLTextureType::Type3D;
    for &(plane_texel, opts) in planes {
        let texel = if plane_texel != 0 { plane_texel as usize } else { texel };
        if texel == 0 {
            continue;
        }
        for level in first as usize..t.mipmapLevelCount() {
            let (w, h) = ((t.width() >> level).max(1), (t.height() >> level).max(1));
            let depth = if is3d { (t.depth() >> level).max(1) } else { 1 };
            let bpr = w.div_ceil(block) * texel;
            // Rows of blocks per copy, as many as the zeros hold.
            let rows = (ZEROS / bpr).max(1) * block;
            for slice in 0..(if is3d { depth } else { slices.max(1) as usize }) {
                let mut y = 0;
                while y < h {
                    let hh = rows.min(h - y);
                    let origin = MTLOrigin { x: 0, y, z: if is3d { slice } else { 0 } };
                    let size = MTLSize { width: w, height: hh, depth: 1 };
                    let (s, per_image) = if is3d { (0, bpr * hh.div_ceil(block)) } else { (slice, 0) };
                    unsafe {
                        if opts == MTLBlitOption::None {
                            e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(zeros, 0, bpr, per_image, size, t, s, level, origin);
                        } else {
                            e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_options(zeros, 0, bpr, per_image, size, t, s, level, origin, opts);
                        }
                    }
                    y += hh;
                }
            }
        }
    }
}

/// Submissions to the queue, one at a time (waits, commits and signals stay together).
static SUBMIT: Mutex<()> = Mutex::new(());

fn command_buffers(cmds: &[Cmd]) -> Result<Vec<Mtl<dyn MTL4CommandBuffer>>, String> {
    let mut all = Vec::with_capacity(cmds.len());
    for c in cmds {
        let r = rec(*c);
        if r.recording {
            return Err("submit of a command buffer still recording".to_string());
        }
        for (before, side) in &r.parts {
            all.push(before.clone());
            all.push(rec(*side).cb.clone());
        }
        all.push(r.cb.clone());
    }
    Ok(all)
}

/// Whether each command buffer starts after the one committed before it has completed on the GPU
/// (an event signalled after each commit, which the queue waits for before the next):
/// `METAL_SERIAL=1` or `METAL_CB_ORDER=1`. Off by default since 2026-12-09: `start_barrier` keeps
/// the same order on the GPU without the event chain's latency (18.0 -> 20.9 fps at the Outpost).
fn order_submissions() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_SERIAL").ok().as_deref() == Some("1") || std::env::var("METAL_CB_ORDER").ok().as_deref() == Some("1"))
}

/// Whether every command buffer's first encoder starts with a queue barrier after all stages of
/// all earlier work on the queue. Metal 4 runs command buffers on a queue concurrently, each
/// encoder ordering itself only through its own barriers; Vulkan's ordering is kept without
/// this (a `hal` barrier makes every later encoder of its command buffer wait for the earlier
/// work it names, earlier command buffers included), but the drivers the core was made on also
/// wait for earlier work at the start of every command buffer (AMD's), and the core may rely on
/// that where it submits without a barrier between. This keeps it on the GPU (the barred stages
/// stay for the command buffer's later encoders too, as after any barrier). On by default;
/// `METAL_CB_START_BARRIER=0` turns it off.
fn start_barrier() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_CB_START_BARRIER").ok().as_deref() != Some("0"))
}

/// `METAL_DISPATCH_BARRIER=1` (diagnostic): a full encoder barrier before every dispatch, so no
/// two dispatches overlap whatever barriers the core recorded.
fn dispatch_barrier() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("METAL_DISPATCH_BARRIER").ok().as_deref() == Some("1"))
}

fn serial() -> bool {
    order_submissions()
}

/// The first GPU error a commit's feedback reported (device loss for the contract: Metal 4 reports
/// faults, timeouts and resets of a command buffer's work here).
static LOST: Mutex<Option<String>> = Mutex::new(None);

/// Err once the GPU reported an error.
fn lost() -> Result<(), String> {
    match &*LOST.lock().unwrap() {
        Some(e) => Err(format!("GPU error: {e}")),
        None => Ok(()),
    }
}

/// While the timeline records (`gpu::timeline`): each commit's span on the GPU, from its commit
/// feedback's GPU start and end times, as `#<batch sequence>` on the "GPU (Metal)" track.
fn timed_options(seq: u64, note: String) -> Feedback {
    let o = objc2_metal::MTL4CommitOptions::new();
    let handler = block2::RcBlock::new(move |fb: NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>| {
        use objc2_metal::MTL4CommitFeedback;
        // SAFETY: Metal passes a live feedback object.
        let fb = unsafe { fb.as_ref() };
        if let Some(e) = fb.error() {
            let msg = format!("{} (code {})", e.localizedDescription(), e.code());
            crate::warn!("metal: GPU error in a submission: {msg}");
            LOST.lock().unwrap().get_or_insert(msg);
        }
        let (t0, t1) = (fb.GPUStartTime(), fb.GPUEndTime());
        if t1 > 0.0 && t1 >= t0 {
            // Metal's times are seconds of the host's absolute time (CLOCK_UPTIME_RAW); the
            // timeline's clock is CLOCK_MONOTONIC (which also counts sleep): the offset now.
            let ns = |c| {
                let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
                unsafe { libc::clock_gettime(c, &mut ts) };
                ts.tv_sec as i64 * 1_000_000_000 + ts.tv_nsec as i64
            };
            let off = ns(libc::CLOCK_MONOTONIC) - ns(libc::CLOCK_UPTIME_RAW);
            crate::gpu::timeline::host_span("GPU (Metal)", (t0 * 1e9) as i64 + off, (t1 * 1e9) as i64 + off, format!("#{seq}{note}"));
            // (Its feedback's delivery after the GPU's end: how late the host learns of it.)
            crate::gpu::timeline::host_span("GPU feedback", (t1 * 1e9) as i64 + off, ns(libc::CLOCK_MONOTONIC), format!("#{seq}"));
        }
    });
    unsafe { o.addFeedbackHandler(block2::RcBlock::as_ptr(&handler)) };
    Feedback(o, handler)
}

/// Under Xcode's capture layer (MTL_CAPTURE_ENABLED) commit feedback handlers crash it: commits go
/// without them there.
fn capture_on() -> bool {
    static CAPTURE: OnceLock<bool> = OnceLock::new();
    *CAPTURE.get_or_init(|| std::env::var_os("MTL_CAPTURE_ENABLED").is_some_and(|v| v != "0"))
}

/// The commit options with the error feedback handler (one for every commit).
fn feedback_options() -> &'static Feedback {
    static OPTIONS: OnceLock<Feedback> = OnceLock::new();
    OPTIONS.get_or_init(|| {
        let o = objc2_metal::MTL4CommitOptions::new();
        let handler = block2::RcBlock::new(|fb: NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>| {
            use objc2_metal::MTL4CommitFeedback;
            // SAFETY: Metal passes a live feedback object.
            let fb = unsafe { fb.as_ref() };
            if let Some(e) = fb.error() {
                let msg = format!("{} (code {})", e.localizedDescription(), e.code());
                crate::warn!("metal: GPU error in a submission: {msg}");
                LOST.lock().unwrap().get_or_insert(msg);
            }
        });
        unsafe { o.addFeedbackHandler(block2::RcBlock::as_ptr(&handler)) };
        Feedback(o, handler)
    })
}

/// Commits `cbs` on `q` (a queue other than the main one: no serial chain), with the error
/// feedback, or timed while the timeline records.
fn commit_on(q: &ProtocolObject<dyn MTL4CommandQueue>, cbs: &[Mtl<dyn MTL4CommandBuffer>], seq: u64, note: &str) {
    if cbs.is_empty() {
        return;
    }
    let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> = cbs.iter().map(|c| NonNull::from(&**c)).collect();
    let p = NonNull::new(ptrs.as_ptr() as *mut _).unwrap();
    if capture_on() {
        unsafe { q.commit_count(p, ptrs.len()) };
        return;
    }
    let timed = crate::gpu::timeline::on().then(|| timed_options(seq, note.to_string()));
    unsafe { q.commit_count_options(p, ptrs.len(), &timed.as_ref().unwrap_or(feedback_options()).0) };
}

/// Work of a module's own (MetalFX and its merges, `gpu::upscale`) encoded straight into `cmd`'s
/// command buffer between the core's commands. Everything recorded before it finishes first: `f`
/// gets a fence that work signalled, for encoders it does not open itself (MetalFX's: the
/// scaler's `fence`); encoders it opens itself start with a queue barrier after all stages.
/// Everything recorded after it starts after it (the next encoder's queue barrier). `f` runs
/// with the command buffer's recording locked: it must not record through the HAL.
pub fn encode_external(cmd: Cmd, f: impl FnOnce(&ProtocolObject<dyn MTL4CommandBuffer>, &ProtocolObject<dyn objc2_metal::MTLFence>)) {
    struct Shared(Mtl<dyn objc2_metal::MTLFence>, Mtl<dyn MTLComputePipelineState>);
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}
    static ONE: OnceLock<Shared> = OnceLock::new();
    let one = ONE.get_or_init(|| {
        let d = device();
        let fence = d.dev.newFence().expect("Metal: fence");
        let src = NSString::from_str("kernel void external_nop() {}");
        let lib = d.dev.newLibraryWithSource_options_error(&src, None).expect("Metal: external nop library");
        let f = lib.newFunctionWithName(&NSString::from_str("external_nop")).expect("Metal: external nop function");
        let p = d.dev.newComputePipelineStateWithFunction_error(&f).expect("Metal: external nop pipeline");
        Shared(fence, p)
    });
    let mut r = rec(cmd);
    r.close();
    let e = encoder(|| r.cb.computeCommandEncoder()).expect("Metal: compute encoder");
    e.barrierAfterQueueStages_beforeStages_visibilityOptions(ALL_STAGES, COMPUTE_STAGES, visibility());
    e.setComputePipelineState(&one.1);
    e.dispatchThreads_threadsPerThreadgroup(MTLSize { width: 1, height: 1, depth: 1 }, MTLSize { width: 1, height: 1, depth: 1 });
    e.updateFence_afterEncoderStages(&one.0, MTLStages::Dispatch);
    e.endEncoding();
    f(&r.cb, &one.0);
    r.barred |= ALL_STAGES;
}

pub fn commit(cbs: &[Mtl<dyn MTL4CommandBuffer>], seq: u64, note: &str) {
    if cbs.is_empty() {
        return;
    }
    // (Metal copies the block when it is added: timed options may go after the commit.)
    static ORDER: AtomicU64 = AtomicU64::new(0);
    let k = ORDER.fetch_add(1, Ordering::Relaxed);
    // Under Xcode's capture layer (MTL_CAPTURE_ENABLED) commit feedback handlers crash it (it
    // over-releases the feedback object on Metal's completion queue): commit without them there.
    if capture_on() {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> = cbs.iter().map(|c| NonNull::from(&**c)).collect();
        unsafe { device().queue.commit_count(NonNull::new(ptrs.as_ptr() as *mut _).unwrap(), ptrs.len()) };
        return;
    }
    let timed = crate::gpu::timeline::on().then(|| timed_options(seq, format!("{note} c{k}")));
    if let (Some(t), false) = (&timed, serial()) {
        let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> = cbs.iter().map(|c| NonNull::from(&**c)).collect();
        unsafe { device().queue.commit_count_options(NonNull::new(ptrs.as_ptr() as *mut _).unwrap(), ptrs.len(), &t.0) };
        return;
    }
    let opts = feedback_options();
    let ptrs: Vec<NonNull<ProtocolObject<dyn MTL4CommandBuffer>>> = cbs.iter().map(|c| NonNull::from(&**c)).collect();
    if serial() {
        // One at a time, each after the last completed.
        static EV: OnceLock<Shared<(Mtl<dyn MTLSharedEvent>, AtomicU64)>> = OnceLock::new();
        let ev = EV.get_or_init(|| Shared((device().dev.newSharedEvent().expect("Metal: shared event"), AtomicU64::new(0))));
        let e: &ProtocolObject<dyn objc2_metal::MTLEvent> = ev.0 .0.as_ref();
        let q = &device().queue;
        for p in &ptrs {
            let last = ev.0 .1.load(Ordering::Acquire);
            if last > 0 {
                q.waitForEvent_value(e, last);
            }
            unsafe { q.commit_count_options(NonNull::new(p as *const _ as *mut _).unwrap(), 1, &timed.as_ref().unwrap_or(opts).0) };
            q.signalEvent_value(e, last + 1);
            ev.0 .1.store(last + 1, Ordering::Release);
        }
        return;
    }
    unsafe { device().queue.commit_count_options(NonNull::new(ptrs.as_ptr() as *mut _).unwrap(), ptrs.len(), &opts.0) };
}

/// The commit options with the feedback handler (kept: Metal copies the block when it is added).
struct Feedback(Retained<objc2_metal::MTL4CommitOptions>, block2::RcBlock<dyn Fn(NonNull<ProtocolObject<dyn objc2_metal::MTL4CommitFeedback>>)>);
unsafe impl Send for Feedback {}
unsafe impl Sync for Feedback {}

fn timeline_event(t: Timeline) -> Result<&'static ProtocolObject<dyn objc2_metal::MTLEvent>, String> {
    // SAFETY: the core keeps timelines alive while it submits with them.
    Ok(unsafe { TIMELINES.object(t.0) }.ok_or("null timeline")?.event.as_ref())
}

/// The runtime's timelines (made once), and the progress counter.
fn runtime_timelines() -> &'static (Timelines<Timeline>, AtomicU64) {
    static T: OnceLock<(Timelines<Timeline>, AtomicU64)> = OnceLock::new();
    T.get_or_init(|| {
        let t = || Metal::create_timeline(0).expect("Metal: runtime timeline");
        let compute = device().compute_queue.is_some().then(t);
        (Timelines { batches: t(), cpu_done: t(), copied: None, compute, progress: t() }, AtomicU64::new(0))
    })
}

/// Signals `progress` with the next value (every main-queue submission).
fn signal_progress() {
    let (tl, count) = runtime_timelines();
    let v = count.fetch_add(1, Ordering::AcqRel) + 1;
    if let Ok(e) = timeline_event(tl.progress) {
        device().queue.signalEvent_value(e, v);
    }
}

fn signal_fence(fence: Option<Fence>) -> Result<(), String> {
    signal_fence_on(&device().queue, fence)
}

fn signal_fence_on(q: &ProtocolObject<dyn MTL4CommandQueue>, fence: Option<Fence>) -> Result<(), String> {
    let Some(f) = fence else { return Ok(()) };
    let d = unsafe { FENCES.object(f.0) }.ok_or("submit with a null fence")?;
    let cur = d.event.signaledValue();
    let t = d.target.load(Ordering::Acquire);
    let v = if t > cur { t } else { cur + 1 };
    d.target.store(v, Ordering::Release);
    q.signalEvent_value(d.event.as_ref(), v);
    Ok(())
}

/// Waits for `event` to reach `v`, in slices so that a GPU error ends a long wait: Ok(false) after
/// `timeout_ns`, Err once the GPU reported an error.
fn wait_event(event: &ProtocolObject<dyn MTLSharedEvent>, v: u64, timeout_ns: u64) -> Result<bool, String> {
    // `DS_METAL_POLL_US=<us>` (diagnosis): the value polled at that interval instead of the
    // blocking wait (whose wake-up came a refresh late, ~16 ms, once a frame: 2026-12-08).
    let poll = poll_us();
    if poll != 0 {
        let t0 = std::time::Instant::now();
        loop {
            if event.signaledValue() >= v {
                return Ok(true);
            }
            lost()?;
            if timeout_ns != u64::MAX && t0.elapsed().as_nanos() as u64 >= timeout_ns {
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_micros(poll));
        }
    }
    const SLICE_MS: u64 = 100;
    let mut left = timeout_ms(timeout_ns);
    loop {
        lost()?;
        let t = left.min(SLICE_MS);
        if event.waitUntilSignaledValue_timeoutMS(v, t) {
            return Ok(true);
        }
        if left <= SLICE_MS {
            lost()?;
            return Ok(false);
        }
        left = left.saturating_sub(SLICE_MS);
    }
}

fn poll_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| std::env::var("DS_METAL_POLL_US").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn timeout_ms(ns: u64) -> u64 {
    if ns == u64::MAX { u64::MAX } else { ns.div_ceil(1_000_000) }
}

/// Stores bindings as values: buffers by GPU address + offset (0: null), images and samplers by
/// `gpuResourceID` (0: null). Each binding's array is written from element 0.
fn write_values(v: &mut Values, buffers: &[(u32, DescKind, BufferRange)], images: &[(u32, DescKind, &[ImageBinding])]) {
    let mut put = |binding: u32, vals: &mut dyn Iterator<Item = u64>| {
        let i = match v.binary_search_by_key(&binding, |e| e.0) {
            Ok(i) => i,
            Err(i) => {
                v.insert(i, (binding, Vec::new()));
                i
            }
        };
        let e = &mut v[i].1;
        for (k, x) in vals.enumerate() {
            if k >= e.len() {
                e.resize(k + 1, 0);
            }
            e[k] = x;
        }
    };
    for (b, _, r) in buffers {
        let a = buffer_gpu_address(r.buffer);
        put(*b, &mut std::iter::once(if a == 0 { 0 } else { a + r.offset }));
    }
    for (b, _, imgs) in images {
        put(*b, &mut imgs.iter().map(|i| i.id));
    }
}

/// A stage's argument buffer in the ring, in its layout (`shader::reflect`), from the bound set or
/// the pushed values; `extra` overrides bindings (the mesh route's draw description); null or
/// missing bindings get stand-ins. None for a stage with no bindings.
fn write_args(ring: &mut Ring, layout: &shader::Layout, b: &Binds, extra: &[(u32, u64)]) -> Option<u64> {
    if layout.size == 0 {
        return None;
    }
    let a = ring.alloc(layout.size as u64, RING_ALIGN);
    let words = ::platform::guestspace::host(a.ptr as u64) as *mut u64;
    // SAFETY: the core keeps bound sets alive until the command buffer completes.
    let set_values = if b.set != 0 { unsafe { DESC_SETS.object(b.set) }.map(|s| s.values.lock().unwrap()) } else { None };
    let values: &Values = match &set_values {
        Some(g) => g,
        None => &b.pushed,
    };
    for slot in &layout.slots {
        if let Some(&(_, v)) = extra.iter().find(|x| x.0 == slot.binding) {
            unsafe { words.add(slot.offset as usize / 8).write(v) };
            continue;
        }
        let vals = values.binary_search_by_key(&slot.binding, |e| e.0).ok().map(|i| &values[i].1[..]).unwrap_or(&[]);
        for k in 0..slot.count as usize {
            let v = match vals.get(k) {
                Some(&v) if v != 0 => v,
                _ => null_value(slot),
            };
            unsafe { words.add(slot.offset as usize / 8 + k).write(v) };
        }
    }
    Some(a.gpu)
}

/// A dispatch of `count` workgroups from `base` (or indirect arguments at `indirect`).
fn dispatch_at(cmd: Cmd, base: [u32; 3], count: [u32; 3], indirect: Option<u64>) {
    if indirect.is_none() && count.contains(&0) {
        return;
    }
    let mut r = rec(cmd);
    let Some(p) = r.compute.pipeline.clone() else {
        once!("metal: dispatch without a compute pipeline; skipped");
        return;
    };
    let e = r.compute();
    // The argument buffer, in the pipeline's layout.
    let r = &mut *r;
    if let Some(a) = write_args(&mut r.ring, &p.layout, &r.compute, &[]) {
        unsafe { r.table.setAddress_atIndex(a, shader::ARGUMENT_BUFFER_INDEX as usize) };
    }
    if p.push_constants {
        let push = r.push;
        let a = r.ring.write(&push);
        unsafe { r.table.setAddress_atIndex(a.gpu, shader::PUSH_CONSTANT_INDEX as usize) };
    }
    if p.dispatch_base {
        let mut b = [0u8; 16];
        for (i, v) in base.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let a = r.ring.write(&b);
        unsafe { r.table.setAddress_atIndex(a.gpu, shader::DISPATCH_BASE_INDEX as usize) };
    } else if base != [0; 3] {
        once!("metal: dispatch_base on a pipeline made without dispatch_base; base ignored");
    }
    if dispatch_barrier() {
        e.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(COMPUTE_STAGES, COMPUTE_STAGES, visibility());
    }
    e.setComputePipelineState(&p.state);
    match indirect {
        Some(addr) => unsafe { e.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(addr, p.local) },
        None => e.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: count[0] as usize, height: count[1] as usize, depth: count[2] as usize }, p.local),
    }
}

mod render;

#[cfg(test)]
mod tests;

// ---- placement-sparse buffers (the guest memory mirror, `gpu::resident`) ----

/// The sparse page size: the mirror's pages and the heaps' tiles (64 KiB, as Vulkan drivers' sparse
/// buffer alignment).
pub const SPARSE_PAGE: u64 = 64 << 10;

/// Placement heaps backing sparse buffers, by id (`sparse_block`; 0 is no heap).
static SPARSE_HEAPS: Mutex<(u64, Vec<(u64, Shared<Mtl<dyn objc2_metal::MTLHeap>>)>)> = Mutex::new((0, Vec::new()));

/// A placement-sparse buffer of `size` bytes, no page mapped (private storage, untracked).
pub fn sparse_buffer(size: u64) -> Result<Buffer, String> {
    let opts = MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked;
    let buf = unsafe { device().dev.newBufferWithLength_options_placementSparsePageSize(size as usize, opts, objc2_metal::MTLSparsePageSize::Size64) }
        .ok_or_else(|| format!("Metal refused a placement-sparse buffer of {} GiB", size >> 30))?;
    Ok(super::insert_buffer_pub(buf, size)?)
}

/// A placement heap of `size` bytes for sparse pages (resident); its id.
pub fn sparse_block(size: u64) -> Result<u64, String> {
    let hd = objc2_metal::MTLHeapDescriptor::new();
    hd.setType(objc2_metal::MTLHeapType::Placement);
    hd.setSize(size as usize);
    hd.setStorageMode(objc2_metal::MTLStorageMode::Private);
    hd.setHazardTrackingMode(objc2_metal::MTLHazardTrackingMode::Untracked);
    hd.setMaxCompatiblePlacementSparsePageSize(objc2_metal::MTLSparsePageSize::Size64);
    let heap = device().dev.newHeapWithDescriptor(&hd).ok_or_else(|| format!("Metal refused a placement heap of {} MiB", size >> 20))?;
    super::resident_add(heap.as_ref());
    let mut g = SPARSE_HEAPS.lock().unwrap();
    g.0 += 1;
    let id = g.0;
    g.1.push((id, Shared(heap)));
    Ok(id)
}

/// Frees heap `id` (none of its pages mapped any more).
pub fn sparse_free_block(id: u64) {
    let mut g = SPARSE_HEAPS.lock().unwrap();
    if let Some(i) = g.1.iter().position(|h| h.0 == id) {
        let (_, h) = g.1.swap_remove(i);
        drop(g);
        super::resident_remove(ProtocolObject::from_retained(h.0));
    }
}

/// A mapping change of a sparse buffer: `size` bytes at `offset` mapped to heap `block` at
/// `block_offset` (0: unmapped). Offsets and sizes are whole sparse pages.
#[derive(Clone, Copy, Debug)]
pub struct SparseOp {
    pub offset: u64,
    pub size: u64,
    pub block: u64,
    pub block_offset: u64,
}

/// Applies `ops` to sparse buffer `b` on the main queue, ordered with the work committed around
/// them, and waits until the GPU has made them (as a sparse bind waited for on Vulkan).
pub fn sparse_update(b: Buffer, ops: &[SparseOp]) -> Result<(), String> {
    use objc2_metal::{MTL4UpdateSparseBufferMappingOperation as Op, MTLSparseTextureMappingMode as Mode};
    if ops.is_empty() {
        return Ok(());
    }
    let buf = buffer_obj(b).ok_or("sparse update of a null buffer")?;
    // (Grouped by heap, in their order: one call a heap.)
    let mut groups: Vec<(u64, Vec<Op>)> = Vec::new();
    for o in ops {
        if o.offset % SPARSE_PAGE != 0 || o.size % SPARSE_PAGE != 0 || o.block_offset % SPARSE_PAGE != 0 {
            return Err(format!("sparse update not in whole pages: {o:?}"));
        }
        let op = Op {
            mode: if o.block == 0 { Mode::Unmap } else { Mode::Map },
            bufferRange: NSRange::new((o.offset / SPARSE_PAGE) as usize, (o.size / SPARSE_PAGE) as usize),
            heapOffset: (o.block_offset / SPARSE_PAGE) as usize,
        };
        match groups.last_mut() {
            Some((h, v)) if *h == o.block => v.push(op),
            _ => groups.push((o.block, vec![op])),
        }
    }
    mapping_update(|q, heaps| {
        for (h, v) in &groups {
            let heap = if *h == 0 {
                None
            } else {
                Some(heaps.1.iter().find(|x| x.0 == *h).map(|x| &*x.1 .0).ok_or_else(|| format!("sparse update with no heap {h}"))?)
            };
            unsafe { q.updateBufferMappings_heap_operations_count(buf, heap, NonNull::new(v.as_ptr() as *mut Op).unwrap(), v.len()) };
        }
        Ok(())
    })
}

/// Makes `update`'s mapping changes on the main queue, ordered with the work committed around
/// them, and waits until the GPU has made them.
fn mapping_update(update: impl FnOnce(&ProtocolObject<dyn objc2_metal::MTL4CommandQueue>, &(u64, Vec<(u64, Shared<Mtl<dyn objc2_metal::MTLHeap>>)>)) -> Result<(), String>) -> Result<(), String> {
    static EV: OnceLock<Shared<(Mtl<dyn MTLSharedEvent>, AtomicU64)>> = OnceLock::new();
    let ev = EV.get_or_init(|| Shared((device().dev.newSharedEvent().expect("Metal: shared event"), AtomicU64::new(0))));
    let v = {
        let _q = SUBMIT.lock().unwrap();
        commit_residency();
        let heaps = SPARSE_HEAPS.lock().unwrap();
        let q = &device().queue;
        update(q, &heaps)?;
        let v = ev.0 .1.fetch_add(1, Ordering::AcqRel) + 1;
        let e: &ProtocolObject<dyn objc2_metal::MTLEvent> = ev.0 .0.as_ref();
        q.signalEvent_value(e, v);
        v
    };
    match wait_event(&ev.0 .0, v, 10_000_000_000)? {
        true => Ok(()),
        false => Err("sparse mapping update not done after 10 s".into()),
    }
}

/// Maps `ops`' tiles of placement-sparse texture `tex` to heap `block` (`sparse_block`) and waits
/// until the GPU has made them.
pub fn sparse_texture_map(tex: &ProtocolObject<dyn MTLTexture>, block: u64, ops: &[objc2_metal::MTL4UpdateSparseTextureMappingOperation]) -> Result<(), String> {
    if ops.is_empty() {
        return Ok(());
    }
    mapping_update(|q, heaps| {
        let heap = heaps.1.iter().find(|x| x.0 == block).map(|x| &*x.1 .0).ok_or_else(|| format!("sparse texture mapping with no heap {block}"))?;
        unsafe { q.updateTextureMappings_heap_operations_count(tex, Some(heap), NonNull::new(ops.as_ptr() as *mut objc2_metal::MTL4UpdateSparseTextureMappingOperation).unwrap(), ops.len()) };
        Ok(())
    })
}

/// Copies between a block-compressed image and its blocks as integers go in strips through one
/// buffer (`copy_image`): every byte arrives, over several strips and layers, with a size that ends
/// inside a block, and with two copies in one recording.
#[test]
fn block_copies_in_strips_keep_every_byte() {
    use crate::gpu::hal::{ImageDesc, ImageDim, ImageLayers, Offset3D};
    // (1,031 x 1,029 blocks of 16 bytes: 16.2 MiB a layer, three strips.)
    const W: u32 = 1031;
    const H: u32 = 1029;
    const LAYERS: u32 = 2;
    let size = (W * H * LAYERS * 16) as u64;
    assert!(size / LAYERS as u64 > 2 * STRIP);
    let image = |format, width, height| {
        let usage = ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED;
        let d = ImageDesc { format, dim: ImageDim::D2, width, height, depth_or_layers: LAYERS, levels: 1, usage, cube: false, mutable_format: false, block_views: false, samples: 1 };
        Metal::create_image(&d, false).expect("image")
    };
    let blocks = [image(Format::R32G32B32A32_UINT, W, H), image(Format::R32G32B32A32_UINT, W, H)];
    // (Its last blocks are cut: 4 * W - 1 texels.)
    let packed = [image(Format::BC7_UNORM_BLOCK, 4 * W - 1, 4 * H - 2), image(Format::BC7_UNORM_BLOCK, 4 * W - 1, 4 * H - 2)];
    let host = |n: u64| Metal::create_buffer(n, BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Host).expect("buffer");
    let (from, to) = (host(2 * size), host(2 * size));
    let words = (2 * size / 4) as usize;
    let word = |i: usize| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x5bd1;
    let src = unsafe { std::slice::from_raw_parts_mut(from.ptr as *mut u32, words) };
    src.iter_mut().enumerate().for_each(|(i, w)| *w = word(i));
    let sub = ImageLayers { aspect_mask: Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: LAYERS };
    let part = |i: usize, w, h| BufferImageCopy {
        buffer_offset: i as u64 * size,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: sub,
        image_offset: Offset3D::default(),
        image_extent: Extent3D { width: w, height: h, depth: 1 },
    };
    let pool = Metal::create_cmd_pool(Queue::Main, true).unwrap();
    let cmds = Metal::allocate_cmds(pool, 1).unwrap();
    let cmd = cmds[0];
    Metal::begin(cmd, true).unwrap();
    let wait = || rec(cmd).compute().barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Blit, MTLStages::Blit, visibility());
    for (i, b) in blocks.iter().enumerate() {
        Metal::copy_buffer_to_image(cmd, from.buffer, b.0, Layout::General, &[part(i, W, H)]);
    }
    wait();
    for (b, p) in blocks.iter().zip(&packed) {
        let all = ImageCopy { src_subresource: sub, src_offset: Offset3D::default(), dst_subresource: sub, dst_offset: Offset3D::default(), extent: Extent3D { width: W, height: H, depth: 1 } };
        Metal::copy_image(cmd, b.0, Layout::General, p.0, Layout::General, &[all]);
    }
    wait();
    for (i, p) in packed.iter().enumerate() {
        Metal::copy_image_to_buffer(cmd, p.0, Layout::General, to.buffer, &[part(i, 4 * W - 1, 4 * H - 2)]);
    }
    Metal::end(cmd).unwrap();
    let fence = Metal::create_fence(false).unwrap();
    Metal::submit(Queue::Main, &[cmd], &[], &[], Some(fence)).unwrap();
    assert!(Metal::wait_fence(fence, 20_000_000_000).unwrap(), "GPU work did not finish");
    let got = unsafe { std::slice::from_raw_parts(to.ptr as *const u32, words) };
    let wrong = got.iter().enumerate().find(|&(i, w)| *w != word(i));
    assert!(wrong.is_none(), "{wrong:?} of {words} words");
    assert!(rec(cmd).temps.is_empty(), "one strip buffer is enough");
    Metal::destroy_fence(fence);
    Metal::free_cmds(pool, &cmds);
    Metal::destroy_cmd_pool(pool);
    for (i, m, _) in blocks.into_iter().chain(packed) {
        Metal::destroy_image(i, m);
    }
    Metal::destroy_buffer(from);
    Metal::destroy_buffer(to);
}
