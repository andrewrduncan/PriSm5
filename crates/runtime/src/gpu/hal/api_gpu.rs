//! The backend contract, part 2: pipelines, commands and submission (`GpuBackend`, which every
//! `Backend` also implements). Neutral parameter types only; the Vulkan backend converts them one for one,
//! the Metal backend encodes them into Metal 4 command buffers.

use super::{Aspects, BlendFactor, BlendOp, CompareOp, CullMode, DescKind, Format, FrontFace, StencilFace, StencilOp, Topology};

flag_set! {
    /// Shader stages a binding or push constant range is visible to.
    #[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
    ShaderStages {
        VERTEX = 0,
        FRAGMENT = 1,
        COMPUTE = 2,
        /// A vertex stage converted to a mesh stage (`rdna::translate::mesh`).
        MESH = 3,
    }
}

/// One binding of a pipeline's set.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub struct BindingDesc {
    pub binding: u32,
    pub kind: DescKind,
    /// Array elements.
    pub count: u32,
    pub stages: ShaderStages,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub struct PushRange {
    pub stages: ShaderStages,
    pub offset: u32,
    pub size: u32,
}

/// A colour target's blending (the CB_BLENDn_CONTROL decode) and write mask (RGBA bits 0-3).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub struct BlendState {
    pub enable: bool,
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub color_op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub alpha_op: BlendOp,
    pub write_mask: u8,
}

/// The first stage of a graphics pipeline.
#[derive(Clone, Copy, Debug)]
pub enum GeometryStage<'a> {
    Vertex(&'a [u32]),
    /// A mesh stage (per-vertex pixel inputs without vertex_value or geometry shaders).
    Mesh(&'a [u32]),
}

/// A graphics pipeline. Everything not here is dynamic state (`Cmd` setters) or comes from the
/// render pass. Vertices are fetched by the shaders (no vertex input state).
#[derive(Clone, Debug)]
pub struct GfxDesc<'a, L> {
    pub geometry: GeometryStage<'a>,
    pub fragment: Option<&'a [u32]>,
    pub layout: L,
    /// Point, line or triangle class; the exact topology is dynamic.
    pub topology_class: Topology,
    pub depth_clamp: bool,
    pub colors: &'a [Format],
    pub blend: &'a [BlendState],
    /// `Format::UNDEFINED`: no depth/stencil target.
    pub depth: Format,
    pub sample_count: u32,
}

/// A compute pipeline.
#[derive(Clone, Copy, Debug)]
pub struct ComputeDesc<'a, L> {
    pub spirv: &'a [u32],
    pub layout: L,
    /// The translation's cross-lane code needs 32-lane subgroups.
    pub subgroup32: bool,
    /// Dispatches may give a base workgroup (`Cmd::dispatch_base`).
    pub dispatch_base: bool,
    /// The runtime's own kernels: their id in the backend's store of internal pipelines.
    pub store: Option<u64>,
}

// ---- command parameters ------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindPoint {
    Graphics,
    Compute,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IndexType {
    U16,
    U32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// Layers of one level of an image.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ImageLayers {
    pub aspect_mask: Aspects,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// Part of one level of an image and its place in a buffer (rows of `buffer_row_length` texels
/// or blocks, `buffer_image_height` rows a layer; 0: tightly packed).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct BufferImageCopy {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: ImageLayers,
    pub image_offset: Offset3D,
    pub image_extent: Extent3D,
}

impl BufferImageCopy {
    pub const fn buffer_offset(mut self, v: u64) -> Self {
        self.buffer_offset = v;
        self
    }
    pub const fn buffer_row_length(mut self, v: u32) -> Self {
        self.buffer_row_length = v;
        self
    }
    pub const fn buffer_image_height(mut self, v: u32) -> Self {
        self.buffer_image_height = v;
        self
    }
    pub const fn image_subresource(mut self, v: ImageLayers) -> Self {
        self.image_subresource = v;
        self
    }
    pub const fn image_offset(mut self, v: Offset3D) -> Self {
        self.image_offset = v;
        self
    }
    pub const fn image_extent(mut self, v: Extent3D) -> Self {
        self.image_extent = v;
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ImageCopy {
    pub src_subresource: ImageLayers,
    pub src_offset: Offset3D,
    pub dst_subresource: ImageLayers,
    pub dst_offset: Offset3D,
    pub extent: Extent3D,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ImageBlit {
    pub src_subresource: ImageLayers,
    pub src_offsets: [Offset3D; 2],
    pub dst_subresource: ImageLayers,
    pub dst_offsets: [Offset3D; 2],
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearColor {
    Float([f32; 4]),
    Uint([u32; 4]),
    Sint([i32; 4]),
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LoadOp {
    Load,
    Clear,
    /// The contents may be discarded.
    DontCare,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ColorAttachment<V> {
    pub view: V,
    pub load: LoadOp,
    pub clear: ClearColor,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DepthAttachment<V> {
    pub view: V,
    pub load: LoadOp,
    pub clear_depth: f32,
    pub clear_stencil: u32,
    /// The view's format has a depth plane (attached as the depth target).
    pub depth: bool,
    /// The view's format has a stencil plane (attached as the stencil target).
    pub stencil: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// One stencil face's whole state (`DrawState`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StencilFaceState {
    pub fail: StencilOp,
    pub pass: StencilOp,
    pub depth_fail: StencilOp,
    pub compare: CompareOp,
    pub reference: u32,
    pub compare_mask: u32,
    pub write_mask: u32,
}

/// A draw's whole fixed-function state, as the title set it: what to draw with, not how an API
/// sets it. A backend applies it its own way (Metal: baked state objects, only what changed;
/// Vulkan: the dynamic-state setters, through the core's cache). Rasterizer discard, depth bounds
/// and line width are off/1 for every title draw.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DrawState {
    pub viewport: Viewport,
    pub scissor: Rect,
    pub cull: CullMode,
    pub front: FrontFace,
    pub topology: Topology,
    pub restart: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: CompareOp,
    pub stencil_test: bool,
    pub faces: [StencilFaceState; 2],
    /// Depth bias (constant, clamp, slope) when on.
    pub bias: Option<[f32; 3]>,
    pub blend: [f32; 4],
    /// The depth bounds test's range when on (DB_DEPTH_CONTROL DEPTH_BOUNDS_ENABLE).
    pub depth_bounds: Option<[f32; 2]>,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    /// Negative: flipped (Vulkan's y-up convention, which the core uses).
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// A render pass: the colour targets, the depth/stencil target and the area.
#[derive(Clone, Copy, Debug)]
pub struct RenderingDesc<'a, V> {
    pub colors: &'a [Option<ColorAttachment<V>>],
    pub depth: Option<DepthAttachment<V>>,
    pub area: Rect,
    /// Layers drawn into (1 unless the vertices choose theirs).
    pub layers: u32,
}

/// A clear of attachments inside a render pass.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearAttachment {
    Color { index: u32, value: ClearColor },
    Depth(f32),
    Stencil(u32),
    DepthStencil(f32, u32),
}

/// Where a submission goes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Queue {
    Main,
    /// A transfer-only queue (absent: `Main`).
    Copy,
    /// An ordered async-compute queue (absent: `Main`).
    Compute,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Wait {
    /// For transfer work.
    Transfer,
    /// For everything.
    All,
}


/// A translated compute program's pipeline, built through the backend's pipeline store.
pub struct ComputeBuild<'a> {
    /// The translation's SPIR-V.
    pub spirv: &'a [u32],
    pub bindings: &'a [BindingDesc],
    /// Push its bindings with each command where they fit (else allocated sets).
    pub push_mode: bool,
    pub push_constants: &'a [PushRange],
    /// The pipeline store's key, and the program's hash (diagnostics).
    pub cache_key: Option<u64>,
    pub program_hash: Option<u64>,
    /// A first build may be a quick temporary one (`exec::fastpipe`).
    pub temporary: Option<&'a std::cell::Cell<Option<crate::gpu::exec::fastpipe::FirstBuildTiming>>>,
}

/// A graphics pipeline's stage program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub enum StageKind {
    Vertex,
    /// A vertex stage converted to a mesh stage (`rdna::translate::mesh`).
    Mesh,
    /// A generated geometry stage (rect lists, per-vertex values; Vulkan devices).
    Geometry,
    TessControl,
    TessEval,
    Fragment,
}

/// A graphics stage: its SPIR-V and a name for diagnostics.
pub struct GfxStage<'a> {
    pub kind: StageKind,
    pub spirv: &'a [u32],
    pub name: String,
}

/// A translated draw's graphics pipeline, built through the backend's pipeline store. Everything
/// else (viewport, scissor, cull, depth/stencil state, topology within the class ...) is dynamic.
pub struct GfxBuild<'a> {
    #[cfg(gpu_vulkan)]
    pub sample_locs: Option<crate::gpu::sample_locs::Locations>,
    pub stages: &'a [GfxStage<'a>],
    pub bindings: &'a [BindingDesc],
    pub push_mode: bool,
    pub push_constants: &'a [PushRange],
    /// Point, line or triangle class.
    pub topology_class: Topology,
    /// Three-control-point patches (tessellation stages).
    pub patches: bool,
    /// No clipping at the near and far planes: fragment depth is clamped to the viewport's
    /// range instead.
    pub depth_clamp: bool,
    /// Clipping at the near and far planes, and fragment depth clamped to the viewport's range
    /// as well (the console's depth block does both; `Caps::viewport_clamp`, else ignored).
    pub viewport_clamp: bool,
    /// Triangles filled (0), as lines (1) or as points (2) (PA_SU_SC_MODE_CNTL POLY_MODE).
    pub fill: u8,
    pub colors: &'a [Format],
    pub blend: &'a [BlendState],
    /// `Format::UNDEFINED`: none.
    pub depth: Format,
    /// The pipeline store's key and the fingerprint of the code the stages were made from.
    pub cache_key: u64,
    pub code_fingerprint: u64,
    /// Whether the title's own programs write memory: the geometry stages', the pixel stage's
    /// (None: not known; the stages' SPIR-V also has the emulator's own records).
    pub writes: Option<[bool; 2]>,
    /// A description for crash reports, and the stages as the driver gets them.
    pub describe: &'a dyn Fn() -> String,
}

/// A built pipeline with its layouts.
#[derive(Clone, Copy, Debug)]
pub struct Built<P, L, S> {
    pub pipeline: P,
    pub layout: L,
    pub set_layout: S,
    /// The set is pushed with each command (else allocated, written and bound).
    pub push: bool,
}

/// Allocation health (status and health lines).
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryStats {
    /// Requests the allocation gate refused without a driver call.
    pub refused: u64,
    /// Allocation failures noted (the driver's or simulated ones).
    pub failed: u64,
    /// Simulated failures (`DS_SIM_VRAM_MIB`).
    pub sim_failed: u64,
    /// Bytes of images in system memory now (the host fallback; 0 without one), and the most.
    pub system_bytes: u64,
    pub system_peak: u64,
}

/// The runtime's timelines, made by the backend with its device (all start at 0).
#[derive(Clone, Copy, Debug)]
pub struct Timelines<T> {
    /// The main queue's completed batch sequence.
    pub batches: T,
    /// Signalled by the host (the command processors' CPU-side work a batch waits for).
    pub cpu_done: T,
    /// The copy queue's completed copies (with a copy queue).
    pub copied: Option<T>,
    /// The compute queue's completed batch sequence (with a compute queue).
    pub compute: Option<T>,
    /// Signalled by every main-queue submission with the next value (`progress_value`).
    pub progress: T,
}

/// Pipelines, commands and submission: what every backend provides beyond resources.
pub trait GpuBackend: super::Backend {
    type BindLayout: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type PipelineLayout: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type Pipeline: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type Cmd: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type CmdPool: Copy + Eq + Default + std::fmt::Debug + Send + Sync;
    type Fence: Copy + Eq + Default + std::fmt::Debug + Send + Sync;
    type Timeline: Copy + Eq + Default + std::fmt::Debug + Send + Sync;
    type QueryPool: Copy + Eq + Default + std::fmt::Debug + Send + Sync;
    type DescPool: Copy + Eq + Default + std::fmt::Debug + Send + Sync;
    type DescSet: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    /// A range of a buffer bound to a shader (`buffer`, `offset`, `range` readable).
    type BufferRange: Copy + Default + std::fmt::Debug + Send + Sync;
    /// An image view or a sampler bound to a shader.
    type ImageBinding: Copy + Default + std::fmt::Debug + Send + Sync;

    fn buffer_range(buf: Self::Buffer, offset: u64, range: u64) -> Self::BufferRange;
    fn image_binding(view: Self::ImageView) -> Self::ImageBinding;
    fn sampler_binding(sampler: Self::Sampler) -> Self::ImageBinding;
    /// The view an image binding holds (null for a sampler binding).
    fn binding_view(b: &Self::ImageBinding) -> Self::ImageView;
    /// Points an image binding at `view`, the rest kept. `shader_access`: also in the layout
    /// shaders access images in (Vulkan's GENERAL; nothing elsewhere).
    fn set_binding_view(b: &mut Self::ImageBinding, view: Self::ImageView, shader_access: bool);
    /// The binding's identity as raw words (signatures and "same as last pushed" checks).
    fn binding_key(b: &Self::ImageBinding) -> [u64; 3];

    // ---- pipelines ----
    /// `push`: the set is pushed with each command (else allocated from a `DescPool`).
    fn create_bind_layout(bindings: &[BindingDesc], push: bool) -> Result<Self::BindLayout, String>;
    fn destroy_bind_layout(l: Self::BindLayout);
    /// `set`: None for programs that bind nothing (push constants only).
    fn create_pipeline_layout(set: Option<Self::BindLayout>, push_constants: &[PushRange]) -> Result<Self::PipelineLayout, String>;
    fn destroy_pipeline_layout(l: Self::PipelineLayout);
    fn create_compute_pipeline(d: &ComputeDesc<Self::PipelineLayout>) -> Result<Self::Pipeline, String>;
    fn create_graphics_pipeline(d: &GfxDesc<Self::PipelineLayout>) -> Result<Self::Pipeline, String>;
    /// A translated draw's graphics pipeline and layouts, through the pipeline store.
    fn build_graphics(b: &GfxBuild) -> Result<Built<Self::Pipeline, Self::PipelineLayout, Self::BindLayout>, String>;
    /// A translated compute program's pipeline and layouts, through the pipeline store.
    fn build_compute(b: &ComputeBuild) -> Result<Built<Self::Pipeline, Self::PipelineLayout, Self::BindLayout>, String>;
    fn destroy_pipeline(p: Self::Pipeline);

    // ---- descriptor sets (layouts that are not pushed) ----
    fn create_desc_pool(max_sets: u32, per_kind: &[(DescKind, u32)]) -> Result<Self::DescPool, String>;
    fn destroy_desc_pool(p: Self::DescPool);
    fn reset_desc_pool(p: Self::DescPool);
    fn allocate_set(p: Self::DescPool, layout: Self::BindLayout) -> Result<Self::DescSet, String>;
    fn write_set(set: Self::DescSet, buffers: &[(u32, DescKind, Self::BufferRange)], images: &[(u32, DescKind, &[Self::ImageBinding])]);

    // ---- command buffers ----
    /// `resettable`: its command buffers are reset one by one (else only with the pool).
    fn create_cmd_pool(queue: Queue, resettable: bool) -> Result<Self::CmdPool, String>;
    fn destroy_cmd_pool(p: Self::CmdPool);
    fn reset_cmd_pool(p: Self::CmdPool);
    fn allocate_cmds(p: Self::CmdPool, n: u32) -> Result<Vec<Self::Cmd>, String>;
    fn free_cmds(p: Self::CmdPool, cmds: &[Self::Cmd]);
    /// `once`: submitted once before it is reset.
    fn begin(cmd: Self::Cmd, once: bool) -> Result<(), String>;
    fn end(cmd: Self::Cmd) -> Result<(), String>;
    fn reset(cmd: Self::Cmd) -> Result<(), String>;

    // ---- synchronisation ----
    fn create_fence(signalled: bool) -> Result<Self::Fence, String>;
    fn destroy_fence(f: Self::Fence);
    fn reset_fence(f: Self::Fence) -> Result<(), String>;
    /// Whether it is signalled; Err on device loss.
    fn fence_status(f: Self::Fence) -> Result<bool, String>;
    /// False after `timeout_ns`; Err on device loss.
    fn wait_fence(f: Self::Fence, timeout_ns: u64) -> Result<bool, String>;
    fn create_timeline(initial: u64) -> Result<Self::Timeline, String>;
    fn destroy_timeline(t: Self::Timeline);
    fn timeline_value(t: Self::Timeline) -> u64;
    fn signal_timeline(t: Self::Timeline, v: u64) -> Result<(), String>;
    /// False after `timeout_ns`; Err on device loss.
    fn wait_timeline(t: Self::Timeline, v: u64, timeout_ns: u64) -> Result<bool, String>;
    /// Runs `cmds` on `queue` after every wait value is reached (GPU-side), then signals every
    /// (timeline, value) and the fence.
    fn submit(queue: Queue, cmds: &[Self::Cmd], waits: &[(Self::Timeline, u64, Wait)], signals: &[(Self::Timeline, u64)], fence: Option<Self::Fence>) -> Result<(), String>;
    /// The runtime's timelines.
    fn timelines() -> Timelines<Self::Timeline>;
    /// The value the last main-queue submission signals on `Timelines::progress`.
    fn progress_value() -> u64;
    /// Several main-queue batches in one submission, in order: each (cmds, copied value to wait
    /// for or 0, batch sequence to signal on `batches`, compute batch to wait for or 0).
    fn submit_batches(batches: &[(&[Self::Cmd], u64, u64, u64)], fence: Option<Self::Fence>) -> Result<(), String>;

    // ---- timestamps ----
    fn create_query_pool(n: u32) -> Result<Self::QueryPool, String>;
    fn destroy_query_pool(p: Self::QueryPool);
    /// Raw timestamps [first, first+out.len()) in ticks (`timestamp_period`). Ok(true): all
    /// written; Ok(false): some not ready yet (without `wait`); Err: device lost.
    fn query_ticks(p: Self::QueryPool, first: u32, out: &mut [u64], wait: bool) -> Result<bool, String>;
    /// Raw timestamps with availability ([ticks, available]), whichever are ready.
    fn query_ticks_available(p: Self::QueryPool, first: u32, out: &mut [[u64; 2]]) -> Result<(), String>;
    /// Nanoseconds per timestamp tick.
    fn timestamp_period() -> f32;

    // ---- recording (every command takes the command buffer first) ----
    fn barrier(cmd: Self::Cmd, src: super::Stages, dst: super::Stages, memory: &[super::MemoryBarrier], images: &[super::ImageBarrier<Self::Image>]);
    fn copy_buffer(cmd: Self::Cmd, src: Self::Buffer, dst: Self::Buffer, regions: &[BufferCopy]);
    fn fill_buffer(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, size: u64, value: u32);
    /// At most 65536 bytes, a multiple of 4.
    fn update_buffer(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, data: &[u8]);
    /// Writes a label (4 or 8 bytes at guest address `address`): after the work before it, as
    /// `update_buffer`, but as late as the backend likes, the command buffer's end at the latest.
    /// Only for values no later work of the command buffer reads. A value written again before
    /// then may never be seen.
    fn update_label(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, address: u64, data: &[u8]) {
        let _ = address;
        Self::update_buffer(cmd, buf, offset, data);
    }
    fn copy_buffer_to_image(cmd: Self::Cmd, src: Self::Buffer, dst: Self::Image, layout: super::Layout, regions: &[BufferImageCopy]);
    fn copy_image_to_buffer(cmd: Self::Cmd, src: Self::Image, layout: super::Layout, dst: Self::Buffer, regions: &[BufferImageCopy]);
    fn copy_image(cmd: Self::Cmd, src: Self::Image, src_layout: super::Layout, dst: Self::Image, dst_layout: super::Layout, regions: &[ImageCopy]);
    fn blit_image(cmd: Self::Cmd, src: Self::Image, src_layout: super::Layout, dst: Self::Image, dst_layout: super::Layout, regions: &[ImageBlit], filter: super::Filter);
    fn clear_color_image(cmd: Self::Cmd, image: Self::Image, layout: super::Layout, value: ClearColor, ranges: &[super::Subresources]);
    fn clear_depth_stencil_image(cmd: Self::Cmd, image: Self::Image, layout: super::Layout, depth: f32, stencil: u32, ranges: &[super::Subresources]);

    fn bind_pipeline(cmd: Self::Cmd, at: BindPoint, p: Self::Pipeline);
    fn bind_set(cmd: Self::Cmd, at: BindPoint, layout: Self::PipelineLayout, set: Self::DescSet);
    /// The bindings of a push layout (each command's set, written into the command buffer).
    fn push_bindings(cmd: Self::Cmd, at: BindPoint, layout: Self::PipelineLayout, buffers: &[(u32, DescKind, Self::BufferRange)], images: &[(u32, DescKind, &[Self::ImageBinding])]);
    fn push_constants(cmd: Self::Cmd, layout: Self::PipelineLayout, stages: ShaderStages, offset: u32, data: &[u8]);

    fn dispatch(cmd: Self::Cmd, x: u32, y: u32, z: u32);
    fn dispatch_base(cmd: Self::Cmd, base: [u32; 3], count: [u32; 3]);
    fn dispatch_indirect(cmd: Self::Cmd, buf: Self::Buffer, offset: u64);

    fn begin_rendering(cmd: Self::Cmd, d: &RenderingDesc<Self::ImageView>);
    fn end_rendering(cmd: Self::Cmd);
    fn clear_attachments(cmd: Self::Cmd, clears: &[ClearAttachment], rects: &[Rect]);
    /// Splits a command buffer being recorded, outside any render pass: a second one, open for
    /// dispatches until `cmd` ends, that runs after all recorded in `cmd` so far and before all
    /// recorded later (full barriers on both sides). None: not here.
    fn split(cmd: Self::Cmd) -> Option<Self::Cmd> {
        let _ = cmd;
        None
    }
    /// Whether `begin_conditional` works on this device.
    fn conditional() -> bool {
        false
    }
    /// Draws, dispatches and `clear_attachments` up to `end_conditional` run only where the dword
    /// at `offset` of `buf` is not 0 when they execute. Render passes lie whole inside or outside.
    fn begin_conditional(cmd: Self::Cmd, buf: Self::Buffer, offset: u64) {
        let _ = (cmd, buf, offset);
    }
    fn end_conditional(cmd: Self::Cmd) {
        let _ = cmd;
    }
    /// Whether `begin_conditional` can take its dword from `buf` (Metal: only a buffer with a GPU
    /// address). Asked before recording conditional work: false, the caller takes another path.
    fn conditional_on(buf: Self::Buffer) -> bool {
        let _ = buf;
        Self::conditional()
    }
    fn set_viewport(cmd: Self::Cmd, v: Viewport);
    fn set_scissor(cmd: Self::Cmd, r: Rect);
    fn set_cull_mode(cmd: Self::Cmd, c: CullMode);
    fn set_front_face(cmd: Self::Cmd, f: FrontFace);
    fn set_topology(cmd: Self::Cmd, t: Topology);
    fn set_primitive_restart(cmd: Self::Cmd, on: bool);
    fn set_rasterizer_discard(cmd: Self::Cmd, on: bool);
    fn set_depth_test(cmd: Self::Cmd, on: bool);
    fn set_depth_write(cmd: Self::Cmd, on: bool);
    fn set_depth_compare(cmd: Self::Cmd, op: CompareOp);
    fn set_depth_bias_enable(cmd: Self::Cmd, on: bool);
    fn set_depth_bias(cmd: Self::Cmd, constant: f32, clamp: f32, slope: f32);
    /// (No hardware depth bounds below Apple10 on Metal: a backend may emulate or ignore it.)
    fn set_depth_bounds_enable(cmd: Self::Cmd, on: bool);
    fn set_depth_bounds(cmd: Self::Cmd, min: f32, max: f32);
    fn set_stencil_test(cmd: Self::Cmd, on: bool);
    fn set_stencil_op(cmd: Self::Cmd, face: StencilFace, fail: StencilOp, pass: StencilOp, depth_fail: StencilOp, compare: CompareOp);
    fn set_stencil_compare_mask(cmd: Self::Cmd, face: StencilFace, mask: u32);
    fn set_stencil_write_mask(cmd: Self::Cmd, face: StencilFace, mask: u32);
    fn set_stencil_reference(cmd: Self::Cmd, face: StencilFace, reference: u32);
    fn set_blend_constants(cmd: Self::Cmd, c: [f32; 4]);
    fn set_line_width(cmd: Self::Cmd, w: f32);
    /// A draw's whole state at once. The default goes through the setters above.
    fn draw_state(cmd: Self::Cmd, s: &DrawState) {
        Self::set_viewport(cmd, s.viewport);
        Self::set_scissor(cmd, s.scissor);
        Self::set_cull_mode(cmd, s.cull);
        Self::set_front_face(cmd, s.front);
        Self::set_topology(cmd, s.topology);
        Self::set_primitive_restart(cmd, s.restart);
        Self::set_rasterizer_discard(cmd, false);
        Self::set_depth_test(cmd, s.depth_test);
        Self::set_depth_write(cmd, s.depth_write);
        Self::set_depth_compare(cmd, s.depth_compare);
        Self::set_depth_bounds_enable(cmd, false);
        Self::set_stencil_test(cmd, s.stencil_test);
        for (face, f) in [(StencilFace::Front, &s.faces[0]), (StencilFace::Back, &s.faces[1])] {
            Self::set_stencil_op(cmd, face, f.fail, f.pass, f.depth_fail, f.compare);
            Self::set_stencil_reference(cmd, face, f.reference);
            Self::set_stencil_compare_mask(cmd, face, f.compare_mask);
            Self::set_stencil_write_mask(cmd, face, f.write_mask);
        }
        Self::set_depth_bias_enable(cmd, s.bias.is_some());
        if let Some([k, c, sl]) = s.bias {
            Self::set_depth_bias(cmd, k, c, sl);
        }
        Self::set_line_width(cmd, 1.0);
        Self::set_blend_constants(cmd, s.blend);
    }

    fn bind_index_buffer(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, ty: IndexType);
    fn draw(cmd: Self::Cmd, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    fn draw_indexed(cmd: Self::Cmd, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32);
    fn draw_indirect(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, count: u32, stride: u32);
    fn draw_indexed_indirect(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, count: u32, stride: u32);
    fn draw_indirect_count(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, count_buf: Self::Buffer, count_offset: u64, max: u32, stride: u32);
    fn draw_indexed_indirect_count(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, count_buf: Self::Buffer, count_offset: u64, max: u32, stride: u32);
    /// A mesh pipeline's draw: (x, y, z) workgroups (`Caps::mesh_shader`; others draw nothing).
    fn draw_mesh_tasks(cmd: Self::Cmd, x: u32, y: u32, z: u32) {
        let _ = (cmd, x, y, z);
    }
    /// `draw_mesh_tasks` with the workgroups read from `buf`.
    fn draw_mesh_tasks_indirect(cmd: Self::Cmd, buf: Self::Buffer, offset: u64, count: u32, stride: u32) {
        let _ = (cmd, buf, offset, count, stride);
    }

    fn write_timestamp(cmd: Self::Cmd, pool: Self::QueryPool, index: u32);

    /// The GPU's cores, where waves waiting for others keep those they wait for from running
    /// (`exec::share_groups`); None: every wave gets its turn.
    fn waiting_cores() -> Option<u32> {
        None
    }

    // ---- memory: the budget the core's caches and fallbacks plan by, and fault-report names ----
    /// Bytes of GPU memory the game may use (video memory, or the working set on unified memory).
    fn card_size() -> u64;
    /// Of that, what is free now.
    fn card_room() -> u64;
    /// 1/div of the budget, at most `max`.
    fn budget_share(div: u64, max: u64) -> u64;
    /// Images may go to host memory when GPU memory is full (discrete GPUs).
    fn system_fallback() -> bool;
    /// Host memory can take `size` more bytes of such images.
    fn system_can_take(size: u64) -> bool;
    /// Partially resident images are available.
    fn sparse_images() -> bool;
    /// One line each: memory heaps, allocation gate, host fallback, owners (status reports).
    fn memory_lines() -> [String; 4];
    /// GPU address ranges named in fault reports.
    fn note_gpu_range(buf: Self::Buffer, va: u64, size: u64, what: &dyn Fn() -> String);
    fn note_gpu_dropped(buf: Self::Buffer);
    fn note_gpu_freed(buf: Self::Buffer);
    /// (used, budget) of this process's video memory, when the platform reports it.
    fn device_budget() -> Option<(u64, u64)>;
    /// Bytes held for images (None: not known right now).
    fn image_bytes() -> Option<u64>;
    /// Bytes held for images but used by none (free for new ones).
    fn idle_image_bytes() -> u64;
    /// Whether an image of `size` bytes, in system memory `_mem`, gets video memory now, a
    /// texture's or one the GPU writes.
    fn image_fits(_mem: &Self::ImageMemory, _size: u64, _texture: bool) -> bool {
        true
    }
    /// Whether memory held already has room for an image in system memory (`GuestImageUse::Moved`).
    fn image_fits_free_room(_mem: &Self::ImageMemory, _size: u64) -> bool {
        false
    }
    /// Whether what this process's budget refused lately would be granted now.
    fn refusal_answered() -> bool {
        false
    }
    /// Whether freed images' memory is kept for new ones (counted in `idle_image_bytes`).
    fn keeps_image_memory() -> bool {
        false
    }
    /// Gives kept image memory back: what nothing took for a while, or `all` of it.
    fn trim_image_memory(_excess: u64) {}
    /// Whether the card is nearly full: then no image memory is allocated ahead, and what is not in
    /// use for a while goes back to the driver.
    fn image_memory_ahead(_full: bool) {}
    /// The slab an image's memory is a part of.
    fn image_slab(_mem: &Self::ImageMemory) -> Option<u32> {
        None
    }
    /// Whether the slabs have so much free room that one of them could go.
    fn slab_worth_emptying() -> bool {
        false
    }
    /// The slab to empty, nothing new put into it from now on. `movable`: by slab, the bytes of
    /// the images in it that can be moved.
    fn empty_a_slab(_movable: &std::collections::HashMap<u32, u64>) -> Option<u32> {
        None
    }
    /// The slab could not be emptied: it is used as before.
    fn slab_stays(_slab: u32) {}
    /// `n` textures moved back from system memory (statistics).
    fn note_promoted(n: u64);
    /// Allocation health counters.
    fn memory_stats() -> MemoryStats;
    /// Room left in host-visible video memory (resizable BAR), when known.
    fn bar_room() -> Option<u64>;
    /// (used, budget) of host memory the GPU reaches, when the platform reports it.
    fn host_budget() -> Option<(u64, u64)>;
    /// Whether `host_budget`'s use counts the imported guest memory, so that dropping an import
    /// lowers it (`exec::evict_cold_imports` drops for want of memory only then).
    const HOST_BUDGET_COUNTS_IMPORTS: bool = true;
    /// When `mem` is shared by several imports (a dma-buf chunk): (an identity, its bytes). Its
    /// memory is freed only with the last of them.
    fn shared_memory(_mem: Self::Memory) -> Option<(u64, u64)> {
        None
    }
    /// Whether the import `mem` holds the guest's pages themselves (a dma-buf of the section):
    /// the addresses it was made from may then be unmapped while it lives. A host pointer's
    /// import needs them mapped.
    fn holds_pages(_mem: Self::Memory) -> bool {
        false
    }
    /// Every shared memory an import window (`buffer` bound to `mem`) holds, as `shared_memory`
    /// names them: a window over several dma-buf chunks keeps each of them. Empty: its own memory.
    fn shared_memories(_buffer: Self::Buffer, mem: Self::Memory) -> Vec<(u64, u64)> {
        Self::shared_memory(mem).into_iter().collect()
    }
    /// A GPU timestamp and the host's performance counter taken together (calibrated timestamps).
    fn calibrate() -> Option<(u64, i64)>;
    /// The image memory allocator's status line part.
    fn image_memory_status() -> String;

    // ---- diagnostics: named ranges of the recorded work, GPU checkpoints read after a loss ----
    fn labels_on() -> bool;
    fn label_begin(cmd: Self::Cmd, name: &str);
    fn label_end(cmd: Self::Cmd);
    fn checkpoints_on() -> bool;
    /// A marker (`hal::mark` kind, value) the GPU passes; read back after a device loss.
    fn checkpoint(cmd: Self::Cmd, kind: u64, value: u64);
    fn checkpoint_report() -> String;
    fn reset_queries(cmd: Self::Cmd, pool: Self::QueryPool, first: u32, n: u32);
    /// Resets queries from the host now (`Caps::host_query_reset`).
    fn host_reset_queries(pool: Self::QueryPool, first: u32, n: u32);
}
