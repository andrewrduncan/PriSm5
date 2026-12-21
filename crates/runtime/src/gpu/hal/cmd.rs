//! `hal::Cmd`: a command buffer being recorded, on the selected backend. Every method forwards to
//! the backend's `GpuBackend` operation (inlined: no cost over calling it directly).

use super::*;

type G = super::B;

/// A command buffer being recorded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct Cmd(pub <G as GpuBackend>::Cmd);

impl Cmd {
    /// Wraps the backend's command buffer handle.
    pub const fn raw(cb: <G as GpuBackend>::Cmd) -> Self {
        Self(cb)
    }
    pub const fn handle(self) -> <G as GpuBackend>::Cmd {
        self.0
    }

    #[inline]
    pub fn barrier(self, src: Stages, dst: Stages, memory: &[MemoryBarrier], images: &[ImageBarrier]) {
        G::barrier(self.0, src, dst, memory, images)
    }
    #[inline]
    #[track_caller]
    pub fn copy_buffer(self, src: Buffer, dst: Buffer, regions: &[BufferCopy]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::COPY);
        G::copy_buffer(self.0, src, dst, regions)
    }
    #[inline]
    #[track_caller]
    pub fn fill_buffer(self, buf: Buffer, offset: u64, size: u64, value: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::FILL);
        G::fill_buffer(self.0, buf, offset, size, value)
    }
    #[inline]
    #[track_caller]
    pub fn update_buffer(self, buf: Buffer, offset: u64, data: &[u8]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::UPDATE);
        G::update_buffer(self.0, buf, offset, data)
    }
    #[inline]
    #[track_caller]
    pub fn copy_buffer_to_image(self, src: Buffer, dst: Image, layout: Layout, regions: &[BufferImageCopy]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::COPY);
        G::copy_buffer_to_image(self.0, src, dst, layout, regions)
    }
    #[inline]
    #[track_caller]
    pub fn copy_image_to_buffer(self, src: Image, layout: Layout, dst: Buffer, regions: &[BufferImageCopy]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::COPY);
        G::copy_image_to_buffer(self.0, src, layout, dst, regions)
    }
    #[inline]
    #[track_caller]
    pub fn copy_image(self, src: Image, src_layout: Layout, dst: Image, dst_layout: Layout, regions: &[ImageCopy]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::COPY);
        G::copy_image(self.0, src, src_layout, dst, dst_layout, regions)
    }
    #[inline]
    #[track_caller]
    pub fn blit_image(self, src: Image, src_layout: Layout, dst: Image, dst_layout: Layout, regions: &[ImageBlit], filter: Filter) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::COPY);
        G::blit_image(self.0, src, src_layout, dst, dst_layout, regions, filter)
    }
    #[inline]
    #[track_caller]
    pub fn clear_color_image(self, image: Image, layout: Layout, value: ClearColor, ranges: &[Subresources]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::CLEAR);
        G::clear_color_image(self.0, image, layout, value, ranges)
    }
    #[inline]
    #[track_caller]
    pub fn clear_depth_stencil_image(self, image: Image, layout: Layout, depth: f32, stencil: u32, ranges: &[Subresources]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::CLEAR);
        G::clear_depth_stencil_image(self.0, image, layout, depth, stencil, ranges)
    }

    #[inline]
    pub fn bind_pipeline(self, at: BindPoint, p: Pipeline) {
        G::bind_pipeline(self.0, at, p)
    }
    #[inline]
    pub fn bind_set(self, at: BindPoint, layout: PipelineLayout, set: DescSet) {
        G::bind_set(self.0, at, layout, set)
    }
    #[inline]
    pub fn push_bindings(self, at: BindPoint, layout: PipelineLayout, buffers: &[(u32, DescKind, BufferRange)], images: &[(u32, DescKind, &[ImageBinding])]) {
        G::push_bindings(self.0, at, layout, buffers, images)
    }
    #[inline]
    pub fn push_constants(self, layout: PipelineLayout, stages: ShaderStages, offset: u32, data: &[u8]) {
        G::push_constants(self.0, layout, stages, offset, data)
    }

    #[inline]
    #[track_caller]
    pub fn dispatch(self, x: u32, y: u32, z: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DISPATCH);
        G::dispatch(self.0, x, y, z)
    }
    #[inline]
    #[track_caller]
    pub fn dispatch_base(self, bx: u32, by: u32, bz: u32, x: u32, y: u32, z: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DISPATCH);
        G::dispatch_base(self.0, [bx, by, bz], [x, y, z])
    }
    #[inline]
    #[track_caller]
    pub fn dispatch_indirect(self, buf: Buffer, offset: u64) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DISPATCH);
        G::dispatch_indirect(self.0, buf, offset)
    }

    #[inline]
    #[track_caller]
    pub fn begin_rendering(self, d: &RenderingDesc<ImageView>) {
        // A load clear is a clear (`flipvk`).
        if d.colors.iter().flatten().any(|c| c.load == LoadOp::Clear) || d.depth.as_ref().is_some_and(|z| z.load == LoadOp::Clear) {
            crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::CLEAR);
        }
        G::begin_rendering(self.0, d)
    }
    #[inline]
    pub fn end_rendering(self) {
        G::end_rendering(self.0)
    }
    #[inline]
    #[track_caller]
    pub fn clear_attachments(self, clears: &[ClearAttachment], rects: &[Rect]) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::CLEAR);
        G::clear_attachments(self.0, clears, rects)
    }

    /// Whether `begin_conditional` works on this device.
    #[inline]
    pub fn conditional() -> bool {
        G::conditional()
    }

    #[inline]
    pub fn begin_conditional(self, buf: Buffer, offset: u64) {
        G::begin_conditional(self.0, buf, offset)
    }

    #[inline]
    pub fn end_conditional(self) {
        G::end_conditional(self.0)
    }
    #[inline]
    pub fn draw_state(self, s: &DrawState) {
        G::draw_state(self.0, s)
    }
    #[inline]
    pub fn set_viewport(self, v: Viewport) {
        G::set_viewport(self.0, v)
    }
    #[inline]
    pub fn set_scissor(self, r: Rect) {
        G::set_scissor(self.0, r)
    }
    #[inline]
    pub fn set_cull_mode(self, c: CullMode) {
        G::set_cull_mode(self.0, c)
    }
    #[inline]
    pub fn set_front_face(self, f: FrontFace) {
        G::set_front_face(self.0, f)
    }
    #[inline]
    pub fn set_topology(self, t: Topology) {
        G::set_topology(self.0, t)
    }
    #[inline]
    pub fn set_primitive_restart(self, on: bool) {
        G::set_primitive_restart(self.0, on)
    }
    #[inline]
    pub fn set_rasterizer_discard(self, on: bool) {
        G::set_rasterizer_discard(self.0, on)
    }
    #[inline]
    pub fn set_depth_test(self, on: bool) {
        G::set_depth_test(self.0, on)
    }
    #[inline]
    pub fn set_depth_write(self, on: bool) {
        G::set_depth_write(self.0, on)
    }
    #[inline]
    pub fn set_depth_compare(self, op: CompareOp) {
        G::set_depth_compare(self.0, op)
    }
    #[inline]
    pub fn set_depth_bias_enable(self, on: bool) {
        G::set_depth_bias_enable(self.0, on)
    }
    #[inline]
    pub fn set_depth_bias(self, constant: f32, clamp: f32, slope: f32) {
        G::set_depth_bias(self.0, constant, clamp, slope)
    }
    #[inline]
    pub fn set_depth_bounds_enable(self, on: bool) {
        G::set_depth_bounds_enable(self.0, on)
    }
    #[inline]
    pub fn set_depth_bounds(self, min: f32, max: f32) {
        G::set_depth_bounds(self.0, min, max)
    }
    #[inline]
    pub fn set_stencil_test(self, on: bool) {
        G::set_stencil_test(self.0, on)
    }
    #[inline]
    pub fn set_stencil_op(self, face: StencilFace, fail: StencilOp, pass: StencilOp, depth_fail: StencilOp, compare: CompareOp) {
        G::set_stencil_op(self.0, face, fail, pass, depth_fail, compare)
    }
    #[inline]
    pub fn set_stencil_compare_mask(self, face: StencilFace, mask: u32) {
        G::set_stencil_compare_mask(self.0, face, mask)
    }
    #[inline]
    pub fn set_stencil_write_mask(self, face: StencilFace, mask: u32) {
        G::set_stencil_write_mask(self.0, face, mask)
    }
    #[inline]
    pub fn set_stencil_reference(self, face: StencilFace, reference: u32) {
        G::set_stencil_reference(self.0, face, reference)
    }
    #[inline]
    pub fn set_blend_constants(self, c: [f32; 4]) {
        G::set_blend_constants(self.0, c)
    }
    #[inline]
    pub fn set_line_width(self, w: f32) {
        G::set_line_width(self.0, w)
    }

    #[inline]
    pub fn bind_index_buffer(self, buf: Buffer, offset: u64, ty: IndexType) {
        G::bind_index_buffer(self.0, buf, offset, ty)
    }
    #[inline]
    #[track_caller]
    pub fn draw(self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw(self.0, vertices, instances, first_vertex, first_instance)
    }
    #[inline]
    #[track_caller]
    pub fn draw_mesh_tasks(self, x: u32, y: u32, z: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_mesh_tasks(self.0, x, y, z)
    }
    #[inline]
    #[track_caller]
    pub fn draw_mesh_tasks_indirect(self, buf: Buffer, offset: u64, count: u32, stride: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_mesh_tasks_indirect(self.0, buf, offset, count, stride)
    }
    #[inline]
    #[track_caller]
    pub fn draw_indexed(self, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_indexed(self.0, indices, instances, first_index, vertex_offset, first_instance)
    }
    #[inline]
    #[track_caller]
    pub fn draw_indirect(self, buf: Buffer, offset: u64, count: u32, stride: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_indirect(self.0, buf, offset, count, stride)
    }
    #[inline]
    #[track_caller]
    pub fn draw_indexed_indirect(self, buf: Buffer, offset: u64, count: u32, stride: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_indexed_indirect(self.0, buf, offset, count, stride)
    }
    #[inline]
    #[track_caller]
    pub fn draw_indirect_count(self, buf: Buffer, offset: u64, count_buf: Buffer, count_offset: u64, max: u32, stride: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_indirect_count(self.0, buf, offset, count_buf, count_offset, max, stride)
    }
    #[inline]
    #[track_caller]
    pub fn draw_indexed_indirect_count(self, buf: Buffer, offset: u64, count_buf: Buffer, count_offset: u64, max: u32, stride: u32) {
        crate::gpu::flipvk::hal(crate::gpu::flipvk::Hal::DRAW);
        G::draw_indexed_indirect_count(self.0, buf, offset, count_buf, count_offset, max, stride)
    }

    #[inline]
    pub fn write_timestamp(self, pool: QueryPool, index: u32) {
        G::write_timestamp(self.0, pool, index)
    }
    #[inline]
    pub fn reset_queries(self, pool: QueryPool, first: u32, n: u32) {
        G::reset_queries(self.0, pool, first, n)
    }
}

// The selected backend's pipeline and submission handles.
pub type Pipeline = <G as GpuBackend>::Pipeline;
pub type PipelineLayout = <G as GpuBackend>::PipelineLayout;
pub type BindLayout = <G as GpuBackend>::BindLayout;
pub type DescSet = <G as GpuBackend>::DescSet;
pub type DescPool = <G as GpuBackend>::DescPool;
pub type QueryPool = <G as GpuBackend>::QueryPool;
pub type CmdPool = <G as GpuBackend>::CmdPool;
pub type Fence = <G as GpuBackend>::Fence;
pub type Timeline = <G as GpuBackend>::Timeline;
/// The backend's raw command buffer handle (`Cmd::raw` wraps it).
pub type CmdBuffer = <G as GpuBackend>::Cmd;

// ---- the selected backend's device operations ---------------------------------------------------

pub fn create_cmd_pool(queue: Queue, resettable: bool) -> Result<CmdPool, String> {
    G::create_cmd_pool(queue, resettable)
}
pub fn destroy_cmd_pool(p: CmdPool) {
    G::destroy_cmd_pool(p)
}
/// `GpuBackend::host_reset_queries`.
pub fn host_reset_queries(p: QueryPool, first: u32, n: u32) {
    G::host_reset_queries(p, first, n)
}

pub fn reset_cmd_pool(p: CmdPool) {
    G::reset_cmd_pool(p)
}
pub fn allocate_cmds(p: CmdPool, n: u32) -> Result<Vec<CmdBuffer>, String> {
    G::allocate_cmds(p, n)
}
pub fn free_cmds(p: CmdPool, cmds: &[CmdBuffer]) {
    G::free_cmds(p, cmds)
}
/// `once`: submitted once before it is reset.
pub fn begin(cmd: CmdBuffer, once: bool) -> Result<(), String> {
    G::begin(cmd, once)
}
pub fn end(cmd: CmdBuffer) -> Result<(), String> {
    G::end(cmd)
}
pub fn reset(cmd: CmdBuffer) -> Result<(), String> {
    G::reset(cmd)
}
pub fn create_fence(signalled: bool) -> Result<Fence, String> {
    G::create_fence(signalled)
}
pub fn destroy_fence(f: Fence) {
    G::destroy_fence(f)
}
pub fn reset_fence(f: Fence) -> Result<(), String> {
    G::reset_fence(f)
}
/// Whether it is signalled; Err on device loss.
pub fn fence_status(f: Fence) -> Result<bool, String> {
    G::fence_status(f)
}
/// Waits until it is signalled: Err on a timeout (after `timeout_ns`) as on device loss.
pub fn wait_fence_done(f: Fence, timeout_ns: u64) -> Result<(), String> {
    match G::wait_fence(f, timeout_ns)? {
        true => Ok(()),
        false => Err("timeout".into()),
    }
}
/// False after `timeout_ns`; Err on device loss.
pub fn wait_fence(f: Fence, timeout_ns: u64) -> Result<bool, String> {
    G::wait_fence(f, timeout_ns)
}
pub fn create_query_pool(n: u32) -> Result<QueryPool, String> {
    G::create_query_pool(n)
}
pub fn destroy_query_pool(p: QueryPool) {
    G::destroy_query_pool(p)
}
/// Raw timestamps in ticks: Ok(true) all written, Ok(false) not ready yet (without `wait`).
pub fn query_ticks(p: QueryPool, first: u32, out: &mut [u64], wait: bool) -> Result<bool, String> {
    G::query_ticks(p, first, out, wait)
}
/// Raw timestamps with availability ([ticks, available]).
pub fn query_ticks_available(p: QueryPool, first: u32, out: &mut [[u64; 2]]) -> Result<(), String> {
    G::query_ticks_available(p, first, out)
}
/// Nanoseconds per timestamp tick.
pub fn timestamp_period() -> f32 {
    G::timestamp_period()
}
pub fn create_desc_pool(max_sets: u32, per_kind: &[(DescKind, u32)]) -> Result<DescPool, String> {
    G::create_desc_pool(max_sets, per_kind)
}
pub fn destroy_desc_pool(p: DescPool) {
    G::destroy_desc_pool(p)
}
pub fn reset_desc_pool(p: DescPool) {
    G::reset_desc_pool(p)
}
pub fn allocate_set(p: DescPool, layout: BindLayout) -> Result<DescSet, String> {
    G::allocate_set(p, layout)
}
pub fn write_set(set: DescSet, buffers: &[(u32, DescKind, BufferRange)], images: &[(u32, DescKind, &[ImageBinding])]) {
    G::write_set(set, buffers, images)
}
pub fn create_bind_layout(bindings: &[BindingDesc], push: bool) -> Result<BindLayout, String> {
    G::create_bind_layout(bindings, push)
}
pub fn destroy_bind_layout(l: BindLayout) {
    G::destroy_bind_layout(l)
}
/// `n` storage buffers at bindings 0.. for a compute kernel (the runtime's own kernels).
pub fn kernel_storage_bindings(n: u32) -> Vec<BindingDesc> {
    (0..n).map(|b| BindingDesc { binding: b, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE }).collect()
}
/// `set`: None for programs that bind nothing (push constants only).
pub fn create_pipeline_layout(set: Option<BindLayout>, push_constants: &[PushRange]) -> Result<PipelineLayout, String> {
    G::create_pipeline_layout(set, push_constants)
}
pub fn destroy_pipeline_layout(l: PipelineLayout) {
    G::destroy_pipeline_layout(l)
}
/// A translated draw's graphics pipeline and layouts, through the pipeline store.
pub fn build_graphics(b: &GfxBuild) -> Result<Built<Pipeline, PipelineLayout, BindLayout>, String> {
    G::build_graphics(b)
}
/// A translated compute program's pipeline and layouts, through the pipeline store.
pub fn build_compute(b: &ComputeBuild) -> Result<Built<Pipeline, PipelineLayout, BindLayout>, String> {
    G::build_compute(b)
}
pub fn create_compute_pipeline(d: &ComputeDesc<PipelineLayout>) -> Result<Pipeline, String> {
    G::create_compute_pipeline(d)
}
pub fn destroy_pipeline(p: Pipeline) {
    G::destroy_pipeline(p)
}
/// The runtime's timelines (the backend's).
pub fn timelines() -> Timelines<Timeline> {
    G::timelines()
}
/// The value the last main-queue submission signals on `Timelines::progress`.
pub fn progress_value() -> u64 {
    G::progress_value()
}
pub fn submit_batches(batches: &[(&[CmdBuffer], u64, u64, u64)], fence: Option<Fence>) -> Result<(), String> {
    G::submit_batches(batches, fence)
}
pub fn create_timeline(initial: u64) -> Result<Timeline, String> {
    G::create_timeline(initial)
}

pub fn destroy_timeline(t: Timeline) {
    G::destroy_timeline(t)
}

pub fn timeline_value(t: Timeline) -> u64 {
    G::timeline_value(t)
}
pub fn signal_timeline(t: Timeline, v: u64) -> Result<(), String> {
    G::signal_timeline(t, v)
}
/// False after `timeout_ns`; Err on device loss.
pub fn wait_timeline(t: Timeline, v: u64, timeout_ns: u64) -> Result<bool, String> {
    G::wait_timeline(t, v, timeout_ns)
}
pub fn submit(queue: Queue, cmds: &[CmdBuffer], waits: &[(Timeline, u64, Wait)], signals: &[(Timeline, u64)], fence: Option<Fence>) -> Result<(), String> {
    G::submit(queue, cmds, waits, signals, fence)
}

// ---- diagnostics ----

pub fn labels_on() -> bool {
    G::labels_on()
}
pub fn label_begin(cmd: CmdBuffer, name: &str) {
    G::label_begin(cmd, name)
}
pub fn label_end(cmd: CmdBuffer) {
    G::label_end(cmd)
}
pub fn checkpoints_on() -> bool {
    G::checkpoints_on()
}
/// A marker (`mark` kind, value) the GPU passes; read back after a device loss.
pub fn checkpoint(cmd: CmdBuffer, kind: u64, value: u64) {
    G::checkpoint(cmd, kind, value)
}
pub fn checkpoint_report() -> String {
    crate::gpu::exec::ringcheck::lost();
    G::checkpoint_report()
}

/// Checkpoint kinds (`checkpoint`).
pub mod mark {
    pub const DISPATCH: u64 = 1;
    pub const DRAW: u64 = 2;
    pub const SHADOW_IN: u64 = 3;
    pub const SHADOW_OUT: u64 = 4;
    pub const UPLOAD: u64 = 5;
    pub const BATCH: u64 = 6;
    /// A GPU-resolved draw run's multi-draw, by its number (`exec::draw`'s run log).
    pub const RUN: u64 = 7;
    /// Where a command buffer begins (value 0) and ends (1).
    pub const EDGE: u64 = 8;
}

// ---- memory ----

/// The device-local heap a card of 16 GB or more has at least: part of its memory is the driver's
/// and the firmware's (an RX 9070 XT reports 16,304 MiB, so a test for 16 GiB took it for a
/// small card).
pub(crate) const BIG_CARD: u64 = 15 << 30;

/// Bytes of GPU memory the game may use.
pub fn card_size() -> u64 {
    G::card_size()
}
/// Of that, what is free now.
pub fn card_room() -> u64 {
    G::card_room()
}
pub fn budget_share(div: u64, max: u64) -> u64 {
    G::budget_share(div, max)
}
pub fn system_fallback() -> bool {
    G::system_fallback()
}
pub fn system_can_take(size: u64) -> bool {
    G::system_can_take(size)
}
pub fn sparse_images() -> bool {
    G::sparse_images()
}
/// Memory heaps (status).
pub fn heaps_line() -> String {
    G::memory_lines()[0].clone()
}
/// Allocation gate, host fallback and owners (status).
pub fn memory_status_lines() -> [String; 4] {
    G::memory_lines()
}
pub fn note_gpu_range(buf: Buffer, va: u64, size: u64, what: impl Fn() -> String) {
    G::note_gpu_range(buf, va, size, &what)
}
pub fn note_gpu_dropped(buf: Buffer) {
    G::note_gpu_dropped(buf)
}
pub fn device_budget() -> Option<(u64, u64)> {
    G::device_budget()
}
pub fn image_bytes() -> Option<u64> {
    G::image_bytes()
}
pub fn idle_image_bytes() -> u64 {
    G::idle_image_bytes()
}
pub fn keeps_image_memory() -> bool {
    G::keeps_image_memory()
}
pub fn trim_image_memory(excess: u64) {
    G::trim_image_memory(excess)
}
pub fn note_promoted(n: u64) {
    G::note_promoted(n)
}
pub fn memory_stats() -> MemoryStats {
    G::memory_stats()
}
pub fn bar_room() -> Option<u64> {
    G::bar_room()
}
pub fn host_budget() -> Option<(u64, u64)> {
    G::host_budget()
}
pub fn shared_memory(mem: Memory) -> Option<(u64, u64)> {
    G::shared_memory(mem)
}
pub fn shared_memories(buffer: Buffer, mem: Memory) -> Vec<(u64, u64)> {
    G::shared_memories(buffer, mem)
}
pub fn calibrate() -> Option<(u64, i64)> {
    G::calibrate()
}
pub fn image_memory_status() -> String {
    G::image_memory_status()
}

pub fn note_gpu_freed(buf: Buffer) {
    G::note_gpu_freed(buf)
}
