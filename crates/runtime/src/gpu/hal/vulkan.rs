//! The Vulkan backend of `gpu::hal` (Linux, Windows; macOS on MoltenVK until the Metal backend).
//!
//! It records through `vk::ctx().device`, whose command functions the deferred recorder
//! (`gpu::vk::defer`) may have replaced, so moving a call site onto `hal` changes nothing about how
//! the command is recorded or replayed.

use super::{Access, AddressMode, DescKind, Aspects, BlendFactor, BlendOp, BorderColor, CompareOp, CullMode, Filter, Format, FrontFace, ImageBarrier, Layout, MemoryBarrier, SamplerDesc, Stages, StencilFace, StencilOp, Subresources, Swizzle, Topology};
use ash::vk;

/// An image (a transparent `VkImage` until the image area moves onto `hal`).
pub type Image = vk::Image;

/// A range of a buffer bound to a shader (`buffer`, `offset`, `range`).
pub type BufferRange = vk::DescriptorBufferInfo;
/// An image view or a sampler bound to a shader.
pub type ImageBinding = vk::DescriptorImageInfo;

/// A sampled or storage image binding of `view` (images stay in the general layout).
pub fn image_binding(view: vk::ImageView) -> ImageBinding {
    vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }
}

/// A sampler binding.
pub fn sampler_binding(sampler: vk::Sampler) -> ImageBinding {
    vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }
}

pub const fn descriptor_type(k: DescKind) -> vk::DescriptorType {
    match k {
        DescKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescKind::Sampler => vk::DescriptorType::SAMPLER,
    }
}

/// The device commands record through.
#[inline]
fn dev() -> &'static ash::Device {
    &crate::gpu::vk::ctx().device
}

/// A command buffer being recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct Cmd(vk::CommandBuffer);

impl Cmd {
    /// Wraps a command buffer the caller allocated through Vulkan. Transitional: call sites use it
    /// until command buffer allocation itself moves onto `hal`.
    pub const fn raw(cb: vk::CommandBuffer) -> Self {
        Self(cb)
    }

    pub const fn vk(self) -> vk::CommandBuffer {
        self.0
    }

    // ---- commands (each forwards to `vk::ctx().device`, which the deferred recorder may have
    // replaced; parameters are Vulkan's until their areas move onto `hal`) ----

    #[inline]
    pub fn copy_buffer(self, src_buffer: vk::Buffer, dst_buffer: vk::Buffer, regions: &[super::BufferCopy]) {
        <Vulkan as super::GpuBackend>::copy_buffer(self.0, src_buffer, dst_buffer, regions)
    }

    #[inline]
    pub fn fill_buffer(self, buffer: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize, data: u32) {
        unsafe { dev().cmd_fill_buffer(self.0, buffer, offset, size, data) }
    }

    #[inline]
    pub fn update_buffer(self, buffer: vk::Buffer, offset: vk::DeviceSize, data: &[u8]) {
        unsafe { dev().cmd_update_buffer(self.0, buffer, offset, data) }
    }

    #[inline]
    pub fn update_label(self, buffer: vk::Buffer, offset: vk::DeviceSize, _address: u64, data: &[u8]) {
        self.update_buffer(buffer, offset, data)
    }

    #[inline]
    pub fn copy_image_to_buffer(self, src_image: vk::Image, src_image_layout: Layout, dst_buffer: vk::Buffer, regions: &[super::BufferImageCopy]) {
        <Vulkan as super::GpuBackend>::copy_image_to_buffer(self.0, src_image, src_image_layout, dst_buffer, regions)
    }

    #[inline]
    pub fn bind_pipeline(self, pipeline_bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        unsafe { dev().cmd_bind_pipeline(self.0, pipeline_bind_point, pipeline) }
    }

    #[inline]
    pub fn write_timestamp(self, pipeline_stage: vk::PipelineStageFlags, query_pool: vk::QueryPool, query: u32) {
        unsafe { dev().cmd_write_timestamp(self.0, pipeline_stage, query_pool, query) }
    }

    #[inline]
    pub fn push_constants(self, layout: vk::PipelineLayout, stage_flags: vk::ShaderStageFlags, offset: u32, constants: &[u8]) {
        unsafe { dev().cmd_push_constants(self.0, layout, stage_flags, offset, constants) }
    }

    #[inline]
    pub fn dispatch(self, group_count_x: u32, group_count_y: u32, group_count_z: u32) {
        unsafe { dev().cmd_dispatch(self.0, group_count_x, group_count_y, group_count_z) }
    }

    #[inline]
    pub fn bind_descriptor_sets(self, pipeline_bind_point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first_set: u32, descriptor_sets: &[vk::DescriptorSet], dynamic_offsets: &[u32]) {
        unsafe { dev().cmd_bind_descriptor_sets(self.0, pipeline_bind_point, layout, first_set, descriptor_sets, dynamic_offsets) }
    }

    #[inline]
    pub fn reset_query_pool(self, pool: vk::QueryPool, first_query: u32, query_count: u32) {
        unsafe { dev().cmd_reset_query_pool(self.0, pool, first_query, query_count) }
    }

    #[inline]
    pub fn clear_color_image(self, image: vk::Image, image_layout: vk::ImageLayout, clear_color_value: &vk::ClearColorValue, ranges: &[vk::ImageSubresourceRange]) {
        unsafe { dev().cmd_clear_color_image(self.0, image, image_layout, clear_color_value, ranges) }
    }

    #[inline]
    pub fn dispatch_indirect(self, buffer: vk::Buffer, offset: vk::DeviceSize) {
        unsafe { dev().cmd_dispatch_indirect(self.0, buffer, offset) }
    }

    #[inline]
    pub fn copy_buffer_to_image(self, src_buffer: vk::Buffer, dst_image: vk::Image, dst_image_layout: Layout, regions: &[super::BufferImageCopy]) {
        <Vulkan as super::GpuBackend>::copy_buffer_to_image(self.0, src_buffer, dst_image, dst_image_layout, regions)
    }

    #[inline]
    pub fn clear_depth_stencil_image(self, image: vk::Image, image_layout: vk::ImageLayout, clear_depth_stencil_value: &vk::ClearDepthStencilValue, ranges: &[vk::ImageSubresourceRange]) {
        unsafe { dev().cmd_clear_depth_stencil_image(self.0, image, image_layout, clear_depth_stencil_value, ranges) }
    }

    #[inline]
    pub fn end_rendering(self) {
        unsafe { dev().cmd_end_rendering(self.0) }
    }

    #[inline]
    pub fn bind_index_buffer(self, buffer: vk::Buffer, offset: vk::DeviceSize, index_type: vk::IndexType) {
        unsafe { dev().cmd_bind_index_buffer(self.0, buffer, offset, index_type) }
    }

    #[inline]
    pub fn set_viewport(self, first_viewport: u32, viewports: &[vk::Viewport]) {
        unsafe { dev().cmd_set_viewport(self.0, first_viewport, viewports) }
    }

    #[inline]
    pub fn set_scissor(self, first_scissor: u32, scissors: &[vk::Rect2D]) {
        unsafe { dev().cmd_set_scissor(self.0, first_scissor, scissors) }
    }

    #[inline]
    pub fn draw(self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        unsafe { dev().cmd_draw(self.0, vertex_count, instance_count, first_vertex, first_instance) }
    }

    #[inline]
    pub fn draw_indexed(self, index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        unsafe { dev().cmd_draw_indexed(self.0, index_count, instance_count, first_index, vertex_offset, first_instance) }
    }

    #[inline]
    pub fn copy_image(self, src_image: vk::Image, src_image_layout: Layout, dst_image: vk::Image, dst_image_layout: Layout, regions: &[super::ImageCopy]) {
        <Vulkan as super::GpuBackend>::copy_image(self.0, src_image, src_image_layout, dst_image, dst_image_layout, regions)
    }

    #[inline]
    pub fn begin_rendering(self, rendering_info: &vk::RenderingInfo<'_>) {
        unsafe { dev().cmd_begin_rendering(self.0, rendering_info) }
    }

    #[inline]
    pub fn set_stencil_op(self, face_mask: vk::StencilFaceFlags, fail_op: vk::StencilOp, pass_op: vk::StencilOp, depth_fail_op: vk::StencilOp, compare_op: vk::CompareOp) {
        unsafe { dev().cmd_set_stencil_op(self.0, face_mask, fail_op, pass_op, depth_fail_op, compare_op) }
    }

    #[inline]
    pub fn dispatch_base(self, base_group_x: u32, base_group_y: u32, base_group_z: u32, group_count_x: u32, group_count_y: u32, group_count_z: u32) {
        unsafe { dev().cmd_dispatch_base(self.0, base_group_x, base_group_y, base_group_z, group_count_x, group_count_y, group_count_z) }
    }

    #[inline]
    pub fn set_stencil_write_mask(self, face_mask: vk::StencilFaceFlags, write_mask: u32) {
        unsafe { dev().cmd_set_stencil_write_mask(self.0, face_mask, write_mask) }
    }

    #[inline]
    pub fn set_stencil_test_enable(self, stencil_test_enable: bool) {
        unsafe { dev().cmd_set_stencil_test_enable(self.0, stencil_test_enable) }
    }

    #[inline]
    pub fn set_stencil_reference(self, face_mask: vk::StencilFaceFlags, reference: u32) {
        unsafe { dev().cmd_set_stencil_reference(self.0, face_mask, reference) }
    }

    #[inline]
    pub fn set_stencil_compare_mask(self, face_mask: vk::StencilFaceFlags, compare_mask: u32) {
        unsafe { dev().cmd_set_stencil_compare_mask(self.0, face_mask, compare_mask) }
    }

    #[inline]
    pub fn set_rasterizer_discard_enable(self, rasterizer_discard_enable: bool) {
        unsafe { dev().cmd_set_rasterizer_discard_enable(self.0, rasterizer_discard_enable) }
    }

    #[inline]
    pub fn set_primitive_topology(self, primitive_topology: vk::PrimitiveTopology) {
        unsafe { dev().cmd_set_primitive_topology(self.0, primitive_topology) }
    }

    #[inline]
    pub fn set_primitive_restart_enable(self, primitive_restart_enable: bool) {
        unsafe { dev().cmd_set_primitive_restart_enable(self.0, primitive_restart_enable) }
    }

    #[inline]
    pub fn set_line_width(self, line_width: f32) {
        unsafe { dev().cmd_set_line_width(self.0, line_width) }
    }

    #[inline]
    pub fn set_front_face(self, front_face: vk::FrontFace) {
        unsafe { dev().cmd_set_front_face(self.0, front_face) }
    }

    #[inline]
    pub fn set_depth_write_enable(self, depth_write_enable: bool) {
        unsafe { dev().cmd_set_depth_write_enable(self.0, depth_write_enable) }
    }

    #[inline]
    pub fn set_depth_test_enable(self, depth_test_enable: bool) {
        unsafe { dev().cmd_set_depth_test_enable(self.0, depth_test_enable) }
    }

    #[inline]
    pub fn set_depth_compare_op(self, depth_compare_op: vk::CompareOp) {
        unsafe { dev().cmd_set_depth_compare_op(self.0, depth_compare_op) }
    }

    #[inline]
    pub fn set_depth_bounds_test_enable(self, depth_bounds_test_enable: bool) {
        unsafe { dev().cmd_set_depth_bounds_test_enable(self.0, depth_bounds_test_enable) }
    }

    #[inline]
    pub fn set_depth_bias(self, constant_factor: f32, clamp: f32, slope_factor: f32) {
        unsafe { dev().cmd_set_depth_bias(self.0, constant_factor, clamp, slope_factor) }
    }

    #[inline]
    pub fn set_depth_bias_enable(self, depth_bias_enable: bool) {
        unsafe { dev().cmd_set_depth_bias_enable(self.0, depth_bias_enable) }
    }

    #[inline]
    pub fn set_cull_mode(self, cull_mode: vk::CullModeFlags) {
        unsafe { dev().cmd_set_cull_mode(self.0, cull_mode) }
    }

    #[inline]
    pub fn set_blend_constants(self, blend_constants: &[f32; 4]) {
        unsafe { dev().cmd_set_blend_constants(self.0, blend_constants) }
    }

    #[inline]
    pub fn draw_indirect_count(self, buffer: vk::Buffer, offset: vk::DeviceSize, count_buffer: vk::Buffer, count_buffer_offset: vk::DeviceSize, max_draw_count: u32, stride: u32) {
        unsafe { dev().cmd_draw_indirect_count(self.0, buffer, offset, count_buffer, count_buffer_offset, max_draw_count, stride) }
    }

    #[inline]
    pub fn draw_indexed_indirect_count(self, buffer: vk::Buffer, offset: vk::DeviceSize, count_buffer: vk::Buffer, count_buffer_offset: vk::DeviceSize, max_draw_count: u32, stride: u32) {
        unsafe { dev().cmd_draw_indexed_indirect_count(self.0, buffer, offset, count_buffer, count_buffer_offset, max_draw_count, stride) }
    }

    #[inline]
    pub fn clear_attachments(self, attachments: &[vk::ClearAttachment], rects: &[vk::ClearRect]) {
        unsafe { dev().cmd_clear_attachments(self.0, attachments, rects) }
    }

    #[inline]
    pub fn blit_image(self, src_image: vk::Image, src_image_layout: Layout, dst_image: vk::Image, dst_image_layout: Layout, regions: &[super::ImageBlit], filter: super::Filter) {
        <Vulkan as super::GpuBackend>::blit_image(self.0, src_image, src_image_layout, dst_image, dst_image_layout, regions, filter)
    }

    #[inline]
    pub fn draw_indirect(self, buffer: vk::Buffer, offset: vk::DeviceSize, draw_count: u32, stride: u32) {
        unsafe { dev().cmd_draw_indirect(self.0, buffer, offset, draw_count, stride) }
    }

    #[inline]
    pub fn draw_indexed_indirect(self, buffer: vk::Buffer, offset: vk::DeviceSize, draw_count: u32, stride: u32) {
        unsafe { dev().cmd_draw_indexed_indirect(self.0, buffer, offset, draw_count, stride) }
    }

    #[inline]
    pub fn set_depth_bounds(self, min_depth_bounds: f32, max_depth_bounds: f32) {
        unsafe { dev().cmd_set_depth_bounds(self.0, min_depth_bounds, max_depth_bounds) }
    }

    #[inline]
    pub fn bind_vertex_buffers(self, first_binding: u32, buffers: &[vk::Buffer], offsets: &[vk::DeviceSize]) {
        unsafe { dev().cmd_bind_vertex_buffers(self.0, first_binding, buffers, offsets) }
    }

    /// Makes `memory` and `images` accesses of the `src` stages visible to the `dst` stages, and
    /// changes the images' layouts.
    pub fn barrier(self, src: Stages, dst: Stages, memory: &[MemoryBarrier], images: &[ImageBarrier<vk::Image>]) {
        // Converted on the stack (no allocation per barrier) unless a call carries many images.
        const N: usize = 4;
        let mut mb = [vk::MemoryBarrier::default(); N];
        let mut ib = [vk::ImageMemoryBarrier::default(); N];
        let mb_heap: Vec<vk::MemoryBarrier>;
        let ib_heap: Vec<vk::ImageMemoryBarrier>;
        let mbs: &[vk::MemoryBarrier] = if memory.len() <= N {
            for (d, m) in mb.iter_mut().zip(memory) {
                *d = memory_barrier(*m);
            }
            &mb[..memory.len()]
        } else {
            mb_heap = memory.iter().map(|m| memory_barrier(*m)).collect();
            &mb_heap
        };
        let ibs: &[vk::ImageMemoryBarrier] = if images.len() <= N {
            for (d, b) in ib.iter_mut().zip(images) {
                *d = image_barrier(*b);
            }
            &ib[..images.len()]
        } else {
            ib_heap = images.iter().map(|b| image_barrier(*b)).collect();
            &ib_heap
        };
        let c = crate::gpu::vk::ctx();
        unsafe { c.device.cmd_pipeline_barrier(self.0, stages(src), stages(dst), vk::DependencyFlags::empty(), mbs, &[], ibs) };
    }
}

pub fn memory_barrier(m: MemoryBarrier) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier::default().src_access_mask(access(m.src)).dst_access_mask(access(m.dst))
}

/// Frees a buffer and its memory (the Vulkan presenter's own; the core uses `hal::free_buffer`).
pub fn free_buffer(buffer: vk::Buffer, memory: vk::DeviceMemory) {
    use crate::gpu::vk::FreeTracked;
    let c = crate::gpu::vk::ctx();
    // (A sparse import window holds more chunks than its memory names: given back after the buffer.)
    let extra = crate::gpu::vk::hostmem::release_sparse(buffer);
    crate::gpu::vk::hostmem::forget_bound(buffer);
    unsafe {
        c.device.destroy_buffer(buffer, None);
        c.device.free_tracked(memory, None);
        for m in extra {
            c.device.free_tracked(m, None);
        }
    }
}

pub fn image_barrier(b: ImageBarrier<vk::Image>) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(access(b.src))
        .dst_access_mask(access(b.dst))
        .old_layout(layout(b.old))
        .new_layout(layout(b.new))
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(b.image)
        .subresource_range(subresources(b.range))
}

pub fn stages(s: Stages) -> vk::PipelineStageFlags {
    use vk::PipelineStageFlags as F;
    const MAP: [(Stages, F); 10] = [
        (Stages::TOP, F::TOP_OF_PIPE),
        (Stages::DRAW_INDIRECT, F::DRAW_INDIRECT),
        (Stages::EARLY_FRAGMENT_TESTS, F::EARLY_FRAGMENT_TESTS),
        (Stages::LATE_FRAGMENT_TESTS, F::LATE_FRAGMENT_TESTS),
        (Stages::COLOR_OUTPUT, F::COLOR_ATTACHMENT_OUTPUT),
        (Stages::COMPUTE, F::COMPUTE_SHADER),
        (Stages::TRANSFER, F::TRANSFER),
        (Stages::BOTTOM, F::BOTTOM_OF_PIPE),
        (Stages::HOST, F::HOST),
        (Stages::ALL, F::ALL_COMMANDS),
    ];
    MAP.iter().filter(|(h, _)| s.contains(*h)).fold(F::empty(), |a, (_, v)| a | *v)
}

pub fn access(a: Access) -> vk::AccessFlags {
    use vk::AccessFlags as F;
    const MAP: [(Access, F); 12] = [
        (Access::SHADER_READ, F::SHADER_READ),
        (Access::SHADER_WRITE, F::SHADER_WRITE),
        (Access::COLOR_READ, F::COLOR_ATTACHMENT_READ),
        (Access::COLOR_WRITE, F::COLOR_ATTACHMENT_WRITE),
        (Access::DEPTH_STENCIL_READ, F::DEPTH_STENCIL_ATTACHMENT_READ),
        (Access::DEPTH_STENCIL_WRITE, F::DEPTH_STENCIL_ATTACHMENT_WRITE),
        (Access::TRANSFER_READ, F::TRANSFER_READ),
        (Access::TRANSFER_WRITE, F::TRANSFER_WRITE),
        (Access::HOST_READ, F::HOST_READ),
        (Access::HOST_WRITE, F::HOST_WRITE),
        (Access::MEMORY_READ, F::MEMORY_READ),
        (Access::MEMORY_WRITE, F::MEMORY_WRITE),
    ];
    MAP.iter().filter(|(h, _)| a.contains(*h)).fold(F::empty(), |acc, (_, v)| acc | *v)
}

pub fn aspects(a: Aspects) -> vk::ImageAspectFlags {
    let mut f = vk::ImageAspectFlags::empty();
    if a.contains(Aspects::COLOR) {
        f |= vk::ImageAspectFlags::COLOR;
    }
    if a.contains(Aspects::DEPTH) {
        f |= vk::ImageAspectFlags::DEPTH;
    }
    if a.contains(Aspects::STENCIL) {
        f |= vk::ImageAspectFlags::STENCIL;
    }
    f
}

/// The neutral aspects of Vulkan aspect flags (colour, depth and stencil only).
pub fn from_vk_aspects(f: vk::ImageAspectFlags) -> Aspects {
    let mut a = Aspects::empty();
    if f.contains(vk::ImageAspectFlags::COLOR) {
        a |= Aspects::COLOR;
    }
    if f.contains(vk::ImageAspectFlags::DEPTH) {
        a |= Aspects::DEPTH;
    }
    if f.contains(vk::ImageAspectFlags::STENCIL) {
        a |= Aspects::STENCIL;
    }
    a
}

pub fn subresources(r: Subresources) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspects(r.aspects),
        base_mip_level: r.base_level,
        level_count: r.levels,
        base_array_layer: r.base_layer,
        layer_count: r.layers,
    }
}

/// The neutral form of a Vulkan subresource range (transitional, for areas still holding one).
pub fn from_vk_subresources(r: vk::ImageSubresourceRange) -> Subresources {
    Subresources { aspects: from_vk_aspects(r.aspect_mask), base_level: r.base_mip_level, levels: r.level_count, base_layer: r.base_array_layer, layers: r.layer_count }
}

/// The Vulkan format (`Format` is numbered as `VkFormat`).
pub const fn format(f: Format) -> vk::Format {
    vk::Format::from_raw(f.as_raw())
}

pub const fn from_vk_format(f: vk::Format) -> Format {
    Format::from_raw(f.as_raw())
}

pub fn layout(l: Layout) -> vk::ImageLayout {
    match l {
        Layout::Undefined => vk::ImageLayout::UNDEFINED,
        Layout::General => vk::ImageLayout::GENERAL,
        Layout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        Layout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        Layout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
    }
}

// ---- fixed-function state ---------------------------------------------------------------------

pub const fn topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
        Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
        Topology::PatchList => vk::PrimitiveTopology::PATCH_LIST,
    }
}

pub const fn blend_factor(f: BlendFactor) -> vk::BlendFactor {
    use BlendFactor as B;
    use vk::BlendFactor as V;
    match f {
        B::Zero => V::ZERO,
        B::One => V::ONE,
        B::SrcColor => V::SRC_COLOR,
        B::OneMinusSrcColor => V::ONE_MINUS_SRC_COLOR,
        B::SrcAlpha => V::SRC_ALPHA,
        B::OneMinusSrcAlpha => V::ONE_MINUS_SRC_ALPHA,
        B::DstAlpha => V::DST_ALPHA,
        B::OneMinusDstAlpha => V::ONE_MINUS_DST_ALPHA,
        B::DstColor => V::DST_COLOR,
        B::OneMinusDstColor => V::ONE_MINUS_DST_COLOR,
        B::SrcAlphaSaturate => V::SRC_ALPHA_SATURATE,
        B::ConstantColor => V::CONSTANT_COLOR,
        B::OneMinusConstantColor => V::ONE_MINUS_CONSTANT_COLOR,
        B::Src1Color => V::SRC1_COLOR,
        B::OneMinusSrc1Color => V::ONE_MINUS_SRC1_COLOR,
        B::Src1Alpha => V::SRC1_ALPHA,
        B::OneMinusSrc1Alpha => V::ONE_MINUS_SRC1_ALPHA,
        B::ConstantAlpha => V::CONSTANT_ALPHA,
        B::OneMinusConstantAlpha => V::ONE_MINUS_CONSTANT_ALPHA,
    }
}

pub const fn blend_op(o: BlendOp) -> vk::BlendOp {
    match o {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

pub const fn compare_op(o: CompareOp) -> vk::CompareOp {
    match o {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

pub const fn stencil_op(o: StencilOp) -> vk::StencilOp {
    match o {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

pub const fn stencil_face(f: StencilFace) -> vk::StencilFaceFlags {
    match f {
        StencilFace::Front => vk::StencilFaceFlags::FRONT,
        StencilFace::Back => vk::StencilFaceFlags::BACK,
    }
}

pub const fn cull_mode(c: CullMode) -> vk::CullModeFlags {
    match c {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
        CullMode::FrontAndBack => vk::CullModeFlags::FRONT_AND_BACK,
    }
}

pub const fn front_face(f: FrontFace) -> vk::FrontFace {
    match f {
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
    }
}

pub const fn swizzle(s: Swizzle) -> vk::ComponentSwizzle {
    match s {
        Swizzle::Zero => vk::ComponentSwizzle::ZERO,
        Swizzle::One => vk::ComponentSwizzle::ONE,
        Swizzle::R => vk::ComponentSwizzle::R,
        Swizzle::G => vk::ComponentSwizzle::G,
        Swizzle::B => vk::ComponentSwizzle::B,
        Swizzle::A => vk::ComponentSwizzle::A,
    }
}

pub const fn components(s: [Swizzle; 4]) -> vk::ComponentMapping {
    vk::ComponentMapping { r: swizzle(s[0]), g: swizzle(s[1]), b: swizzle(s[2]), a: swizzle(s[3]) }
}

pub const fn address_mode(a: AddressMode) -> vk::SamplerAddressMode {
    match a {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

pub const fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

pub const fn mip_filter(f: Filter) -> vk::SamplerMipmapMode {
    match f {
        Filter::Nearest => vk::SamplerMipmapMode::NEAREST,
        Filter::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

pub const fn border_color(b: BorderColor) -> vk::BorderColor {
    match b {
        BorderColor::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        BorderColor::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        BorderColor::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
    }
}

/// A sampler (`vkCreateSampler`).
pub type Sampler = vk::Sampler;

pub fn create_sampler(d: &SamplerDesc) -> Result<Sampler, String> {
    create_sampler_as(d, vk::SamplerReductionMode::WEIGHTED_AVERAGE)
}

/// A sampler that gives the least of the texels under its filter, or the greatest (`max`), instead
/// of their blend (needs `vk::filter_minmax`; not for comparing samplers).
pub fn create_sampler_minmax(d: &SamplerDesc, max: bool) -> Result<Sampler, String> {
    let sampler = create_sampler_as(d, if max { vk::SamplerReductionMode::MAX } else { vk::SamplerReductionMode::MIN })?;
    crate::gpu::vk::defer::digest::register_sampler(sampler, d, 1 + max as u32);
    Ok(sampler)
}

fn create_sampler_as(d: &SamplerDesc, reduction: vk::SamplerReductionMode) -> Result<Sampler, String> {
    let mut mode = vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction);
    let mut ci = vk::SamplerCreateInfo::default()
        .mag_filter(filter(d.mag))
        .min_filter(filter(d.min))
        .mipmap_mode(mip_filter(d.mip))
        .address_mode_u(address_mode(d.address[0]))
        .address_mode_v(address_mode(d.address[1]))
        .address_mode_w(address_mode(d.address[2]))
        .mip_lod_bias(d.lod_bias)
        .anisotropy_enable(d.anisotropy.is_some())
        .max_anisotropy(d.anisotropy.unwrap_or(1.0))
        .compare_enable(d.compare.is_some())
        .compare_op(compare_op(d.compare.unwrap_or(CompareOp::Never)))
        .min_lod(d.min_lod)
        .max_lod(d.max_lod)
        .border_color(border_color(d.border))
        .unnormalized_coordinates(false);
    if reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
        ci = ci.push_next(&mut mode);
    }
    unsafe { crate::gpu::vk::ctx().device.create_sampler(&ci, None) }.map_err(|e| format!("sampler: {e}"))
}

// ---- the backend contract (`hal::Backend`) ----------------------------------------------------

/// The Vulkan backend.
pub struct Vulkan;

pub fn buffer_usage(u: super::BufUsage) -> vk::BufferUsageFlags {
    use super::BufUsage as U;
    use vk::BufferUsageFlags as F;
    let map = [(U::STORAGE, F::STORAGE_BUFFER), (U::UNIFORM, F::UNIFORM_BUFFER), (U::INDEX, F::INDEX_BUFFER), (U::INDIRECT, F::INDIRECT_BUFFER), (U::TRANSFER_SRC, F::TRANSFER_SRC), (U::TRANSFER_DST, F::TRANSFER_DST), (U::ADDRESS, F::SHADER_DEVICE_ADDRESS), (U::PREDICATE, F::CONDITIONAL_RENDERING_EXT)];
    map.iter().filter(|(h, _)| u.contains(*h)).fold(F::empty(), |a, (_, v)| a | *v)
}

pub fn image_usage(u: super::ImageUsage) -> vk::ImageUsageFlags {
    use super::ImageUsage as U;
    use vk::ImageUsageFlags as F;
    let map = [(U::SAMPLED, F::SAMPLED), (U::STORAGE, F::STORAGE), (U::COLOR_TARGET, F::COLOR_ATTACHMENT), (U::DEPTH_TARGET, F::DEPTH_STENCIL_ATTACHMENT), (U::TRANSFER_SRC, F::TRANSFER_SRC), (U::TRANSFER_DST, F::TRANSFER_DST)];
    map.iter().filter(|(h, _)| u.contains(*h)).fold(F::empty(), |a, (_, v)| a | *v)
}

pub const fn view_type(d: super::ViewDim) -> vk::ImageViewType {
    match d {
        super::ViewDim::D2 => vk::ImageViewType::TYPE_2D,
        super::ViewDim::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
        super::ViewDim::D3 => vk::ImageViewType::TYPE_3D,
        super::ViewDim::Cube => vk::ImageViewType::CUBE,
        super::ViewDim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
    }
}

/// Chain the extension structure only if its device feature is enabled.
fn with_view_min_lod<'a>(ci: vk::ImageViewCreateInfo<'a>, ml: &'a mut vk::ImageViewMinLodCreateInfoEXT<'_>, enabled: bool) -> vk::ImageViewCreateInfo<'a> {
    if enabled && ml.min_lod != 0.0 { ci.push_next(ml) } else { ci }
}

impl super::Backend for Vulkan {
    type Buffer = vk::Buffer;
    type Memory = vk::DeviceMemory;
    type Image = vk::Image;
    type ImageMemory = crate::gpu::slab::Mem;
    type ImageView = vk::ImageView;
    type Sampler = vk::Sampler;

    fn init() -> Result<(), String> {
        crate::gpu::vk::init()
    }

    fn ready() -> bool {
        crate::gpu::vk::try_ctx().is_some()
    }

    fn identity() -> super::Identity {
        let c = crate::gpu::vk::ctx();
        let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
        super::Identity { name: c.device_name.clone(), driver: p.driver_version as u64, cache_uuid: p.pipeline_cache_uuid }
    }

    fn caps() -> super::Caps {
        use crate::gpu::vk;
        // (A bench over recorded draws runs without a device: its translations then ask for nothing special.)
        #[cfg(test)]
        if vk::try_ctx().is_none() {
            return super::Caps { robust_null: true, null_images: true, barycentric: true, max_uniform_range: 65536, max_workgroup_bytes: 32768, min_storage_align: 4, min_uniform_align: 4, ..Default::default() };
        }
        let c = vk::ctx();
        super::Caps {
            device_addresses: c.device_addresses,
            mirror_clamp: vk::mirror_clamp(),
            view_min_lod: c.view_min_lod,
            sparse: c.sparse_buffers,
            sparse_zeros: vk::sparse_zeros(),
            host_query_reset: c.host_query_reset,
            draw_parameters: c.draw_parameters,
            max_uniform_range: c.limits.max_uniform_buffer_range as u64,
            robust_null: c.robust2_null,
            null_images: c.robust2_null,
            barycentric: c.barycentric,
            bary_gs: c.bary_gs,
            bary_tess: c.bary_tess,
            max_push_bindings: c.max_push,
            draw_indirect_count: c.draw_indirect_count,
            mesh_shader: c.mesh.is_some(),
            min_storage_align: c.limits.min_storage_buffer_offset_alignment,
            pipeline_binaries: c.pbin.is_some(),
            min_uniform_align: c.limits.min_uniform_buffer_offset_alignment,
            validation: c.validation,
            max_queries: u32::MAX,
            max_workgroup_bytes: c.limits.max_compute_shared_memory_size as u64,
            viewport_clamp: c.depth_clip_control,
            cheap_batches: true,
            // (Off: unchanged for Vulkan. An integrated GPU could turn it on once measured.)
            shared_memory: false,
            import_align: {
                let mut host = ash::vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut p2 = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut host);
                unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
                host.min_imported_host_pointer_alignment.max(4096)
            },
        }
    }

    fn translation() -> super::Translation {
        use crate::gpu::vk;
        super::Translation {
            max_reconvergence: vk::max_reconvergence(),
            nan_preserve_widths: vk::nan_preserve_widths(),
            subgroup_partitioned: vk::subgroup_partitioned(),
            subgroup_modes_checked: vk::subgroup_modes_checked(),
            wave64_compute: vk::wave64_compute(),
            compute_subgroups32: vk::compute_subgroups32(),
            pixel_interlock: vk::pixel_interlock(),
            bvh_intersect_ray: vk::bvh_intersect_ray(),
        }
    }

    fn format_caps(f: Format) -> super::FormatCaps {
        use super::FormatCaps as C;
        use vk::FormatFeatureFlags as F;
        let c = crate::gpu::vk::ctx();
        let feats = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format(f)) }.optimal_tiling_features;
        let map = [(F::SAMPLED_IMAGE, C::SAMPLED), (F::STORAGE_IMAGE, C::STORAGE), (F::COLOR_ATTACHMENT, C::COLOR_TARGET), (F::DEPTH_STENCIL_ATTACHMENT, C::DEPTH_TARGET), (F::SAMPLED_IMAGE_FILTER_LINEAR, C::FILTER_LINEAR)];
        map.iter().filter(|(v, _)| feats.contains(*v)).fold(C::empty(), |a, (_, h)| a | *h)
    }

    #[track_caller]
    fn create_buffer(size: u64, usage: super::BufUsage, placement: super::Placement) -> Result<super::OwnedBuffer<Self>, String> {
        use super::Placement as P;
        let c = crate::gpu::vk::ctx();
        let u = buffer_usage(usage);
        let (buffer, memory, ptr, address) = match placement {
            P::Device => {
                let (b, m) = c.device_buffer(size, u)?;
                (b, m, std::ptr::null_mut(), 0)
            }
            P::DeviceAddressed => {
                let (b, m, a) = c.device_buffer_addressed(size, u)?;
                (b, m, std::ptr::null_mut(), a)
            }
            P::Host => {
                let (b, m, p) = c.host_buffer(size, u)?;
                (b, m, p, 0)
            }
            P::Bar => {
                let (b, m, p) = c.bar_buffer(size, u)?;
                (b, m, p, 0)
            }
            P::Upload => {
                let (b, m, p) = c.upload_buffer(size, u)?;
                (b, m, p, 0)
            }
        };
        Ok(super::OwnedBuffer { buffer, memory, ptr, address, size })
    }

    #[track_caller]
    fn import_guest(ptr: u64, size: u64, usage: super::BufUsage) -> Result<super::OwnedBuffer<Self>, String> {
        let (buffer, memory, address) = crate::gpu::vk::ctx().import_host(ptr, size, buffer_usage(usage))?;
        Ok(super::OwnedBuffer { buffer, memory, ptr: ::platform::guestspace::host(ptr as u64) as *mut u8, address, size })
    }

    fn sub_buffer(buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64, size: u64) -> Result<super::OwnedBuffer<Self>, String> {
        let (buffer, mem, address) = crate::gpu::vk::hostmem::sub_buffer(crate::gpu::vk::ctx(), buffer, offset, size)?;
        debug_assert_eq!(mem, memory);
        Ok(super::OwnedBuffer { buffer, memory: mem, ptr: std::ptr::null_mut(), address, size })
    }

    fn destroy_buffer(b: super::OwnedBuffer<Self>) {
        free_buffer(b.buffer, b.memory)
    }

    fn buffer_address(b: vk::Buffer) -> u64 {
        crate::gpu::vk::ctx().buffer_address(b)
    }

    fn create_image(d: &super::ImageDesc, system_first: bool) -> Result<(vk::Image, crate::gpu::slab::Mem, u64), String> {
        create_image(d, system_first, false, super::GuestImageUse::Target)
    }

    fn create_guest_image(d: &super::ImageDesc, system_first: bool, purpose: super::GuestImageUse) -> Result<(vk::Image, crate::gpu::slab::Mem, u64), String> {
        create_image(d, system_first, true, purpose)
    }

    fn in_system(memory: &crate::gpu::slab::Mem) -> bool {
        memory.in_system()
    }

    fn own_memory(memory: &crate::gpu::slab::Mem) -> bool {
        !memory.in_system() && memory.slab().is_none()
    }

    fn destroy_image(image: vk::Image, memory: crate::gpu::slab::Mem) {
        forget_ms_image(image);
        unsafe { crate::gpu::vk::ctx().device.destroy_image(image, None) };
        crate::gpu::slab::free(memory);
    }

    fn create_view(image: vk::Image, d: &super::ViewDesc) -> Result<vk::ImageView, String> {
        let ci = vk::ImageViewCreateInfo::default().image(image).view_type(view_type(d.dim)).format(format(d.format)).components(components(d.swizzle)).subresource_range(subresources(d.range));
        // (A usage restriction unless the view takes the image's own usages.)
        let restrict = match d.usage {
            super::ViewUsage::Sampled => Some(vk::ImageUsageFlags::SAMPLED),
            super::ViewUsage::Storage => Some(vk::ImageUsageFlags::STORAGE),
            super::ViewUsage::ColorTarget => Some(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            super::ViewUsage::Any => None,
        };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(restrict.unwrap_or_default());
        let ci = if restrict.is_some() { ci.push_next(&mut usage) } else { ci };
        let mut ml = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(d.min_lod);
        let ci = with_view_min_lod(ci, &mut ml, crate::gpu::vk::ctx().view_min_lod);
        let view = unsafe { crate::gpu::vk::ctx().device.create_image_view(&ci, None) }.map_err(|e| format!("image view: {e}"))?;
        crate::gpu::vk::defer::digest::register_view(view, image, d);
        Ok(view)
    }

    fn destroy_view(v: vk::ImageView) {
        unsafe { crate::gpu::vk::ctx().device.destroy_image_view(v, None) };
    }

    fn create_sampler(d: &SamplerDesc) -> Result<vk::Sampler, String> {
        let sampler = create_sampler(d)?;
        crate::gpu::vk::defer::digest::register_sampler(sampler, d, 0);
        Ok(sampler)
    }

    fn destroy_sampler(s: vk::Sampler) {
        unsafe { crate::gpu::vk::ctx().device.destroy_sampler(s, None) };
    }
}

/// Host formats and dimensions with native sampled-view layout proof.
#[cfg(target_os = "linux")]
fn opaque_sample_format(format: Format, dim: super::ImageDim, layers: u32, gfx12: bool) -> bool {
    if gfx12 {
        return dim == super::ImageDim::D3 && format == Format::R8G8B8A8_UNORM
            || dim == super::ImageDim::D2 && layers == 1 && matches!(format, Format::BC1_RGBA_UNORM_BLOCK | Format::BC1_RGBA_SRGB_BLOCK | Format::BC3_UNORM_BLOCK | Format::BC3_SRGB_BLOCK | Format::BC4_UNORM_BLOCK | Format::BC5_UNORM_BLOCK | Format::BC7_UNORM_BLOCK | Format::BC7_SRGB_BLOCK);
    }
    matches!(format, Format::BC1_RGBA_UNORM_BLOCK | Format::BC1_RGBA_SRGB_BLOCK)
        || (dim == super::ImageDim::D2 && layers == 1 && matches!(format, Format::BC4_UNORM_BLOCK | Format::BC7_UNORM_BLOCK | Format::BC7_SRGB_BLOCK))
        || (dim == super::ImageDim::D3 && format == Format::R8G8B8A8_UNORM)
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn opaque_sample_format_admission() {
    use super::ImageDim::{D2, D3};
    assert!(opaque_sample_format(Format::BC7_UNORM_BLOCK, D2, 1, false));
    assert!(opaque_sample_format(Format::BC7_SRGB_BLOCK, D2, 1, false));
    assert!(opaque_sample_format(Format::BC4_UNORM_BLOCK, D2, 1, false));
    assert!(opaque_sample_format(Format::BC1_RGBA_UNORM_BLOCK, D2, 2, false));
    assert!(opaque_sample_format(Format::R8G8B8A8_UNORM, D3, 4, false));
    assert!(!opaque_sample_format(Format::BC7_UNORM_BLOCK, D2, 2, false));
    assert!(!opaque_sample_format(Format::BC7_UNORM_BLOCK, D3, 4, false));
    for format in [Format::BC3_UNORM_BLOCK, Format::BC4_SNORM_BLOCK, Format::BC5_UNORM_BLOCK, Format::BC6H_UFLOAT_BLOCK] {
        assert!(!opaque_sample_format(format, D2, 1, false));
    }
    for format in [Format::BC1_RGBA_UNORM_BLOCK, Format::BC1_RGBA_SRGB_BLOCK, Format::BC3_UNORM_BLOCK, Format::BC3_SRGB_BLOCK, Format::BC4_UNORM_BLOCK, Format::BC5_UNORM_BLOCK, Format::BC7_UNORM_BLOCK, Format::BC7_SRGB_BLOCK] {
        assert!(opaque_sample_format(format, D2, 1, true));
        assert!(!opaque_sample_format(format, D2, 2, true));
        assert!(!opaque_sample_format(format, D3, 4, true));
    }
    assert!(opaque_sample_format(Format::R8G8B8A8_UNORM, D3, 4, true));
    assert!(!opaque_sample_format(Format::R8_UNORM, D2, 1, true));
}

/// An image and its memory (from a slab, or an allocation of its own), within the budget gates.
fn create_image(d: &super::ImageDesc, system_first: bool, guest: bool, purpose: super::GuestImageUse) -> Result<(vk::Image, crate::gpu::slab::Mem, u64), String> {
    let c = crate::gpu::vk::ctx();
    let mut flags = if d.mutable_format { vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE } else { vk::ImageCreateFlags::empty() };
    if d.cube {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if d.block_views {
        flags |= vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE;
    }
    // A depth allocation can later serve a programmed-location producer and its EQUAL reader.
    // The images path keeps it in GENERAL after the initial discard transition; no preserved
    // depth layout transition is performed without its last sample locations.
    if d.samples > 1 && d.usage.contains(super::ImageUsage::DEPTH_TARGET)
        && c.sample_locations.is_some_and(|p| p.counts & d.samples as u32 != 0) {
        flags |= vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT;
    }

    // A 3D image drawn into through a view of its slices (`Images::target_layers`).
    if matches!(d.dim, super::ImageDim::D3) && d.usage.contains(super::ImageUsage::COLOR_TARGET) && crate::gpu::shaders::gs_mesh_on() {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    let (ty, extent, layers) = match d.dim {
        super::ImageDim::D3 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: d.width, height: d.height, depth: d.depth_or_layers }, 1),
        super::ImageDim::D2 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: d.width, height: d.height, depth: 1 }, d.depth_or_layers),
    };
    let ci = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(ty)
        .format(format(d.format))
        .extent(extent)
        .mip_levels(d.levels)
        .array_layers(layers)
        .samples(sample_count(d.samples))
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(image_usage(d.usage))
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // (A multisampled image takes none of the exported layouts below: they are single-sampled.)
    let guest = guest && d.samples <= 1;
    // Shared with the compute family's queue when it exists (ordered async compute: its batches
    // sample and store images in GENERAL layout as the main queue's do).
    let fams = [c.queue_family, c.compute.as_ref().map_or(c.queue_family, |q| q.family)];
    let ci = if c.compute.is_some() { ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&fams) } else { ci };
    // (Inside the refusal window after a failed allocation, `vk::gate_refuses`, an image whose
    // smallest possible size (half a byte a texel, one level) would be refused is not made:
    // while memory was out every draw sampling a texture not made yet tried again.)
    // (With the system-memory fallback such an image is made there, unless the fallback
    // refused moments ago too: `vk::system_refusing`; or in a slab or kept memory that has room for it, or
    // in the last of video memory: `slab::has_room`, `vk::fits_in_floor`. These are asked first:
    // `gate_refuses` counts a refusal.)
    let least = (d.width as u64 * d.height as u64 * d.depth_or_layers.max(1) as u64) / 2;
    // (Its first level's bytes, still never more than the driver asks for: small holes let no
    // image through that cannot fit, each a vkCreateImage for nothing.)
    let n = if d.format.is_compressed() { 4 } else { 1 };
    let top = d.width.div_ceil(n) as u64 * d.height.div_ceil(n) as u64 * d.depth_or_layers.max(1) as u64 * d.format.texel_bytes().max(1) as u64;
    if least >= 64 << 10
        && (crate::gpu::vk::system_refusing(least) || crate::gpu::vk::images_lack_system_type())
        && !crate::gpu::vk::fits_in_floor(top)
        && !crate::gpu::vk::fits_the_limit(top)
        && !crate::gpu::slab::has_room(None, top)
        && crate::gpu::vk::gate_refuses(least, crate::gpu::vk::limit::Class::Frame)
    {
        return Err(format!("image {}x{}x{} {:?}: video memory ran out moments ago (refused with no driver call)", d.width, d.height, d.depth_or_layers, d.format));
    }
    // Gfx1201's calibrated optimal RG32_UINT storage clear keeps the complete
    // allocation in VRAM. Only the captured single-mip 2560x1440 class uses it.
    #[cfg(target_os = "linux")]
    if guest && c.sampled_export_gfx12 && c.storage_export_size != 0 && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && d.format == super::Format::R32G32_UINT && d.width == 2560 && d.height == 1440 && d.usage.contains(super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // Half-float images first bound for storage need an optimal layout. Images first bound as
    // colour targets retain their existing modifier backing and fall back for native storage.
    #[cfg(target_os = "linux")]
    if guest && purpose == super::GuestImageUse::Storage && c.gfx11_image_export && c.storage_export_size != 0 && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && matches!(d.format, super::Format::R16_SFLOAT | super::Format::R16G16_SFLOAT) && d.usage.contains(super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // Single-mip half-float storage volumes use the qualified GFX11
    // optimal 3D sampled layout. Final admission checks actual descriptors.
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D3 && !d.cube && !d.block_views && d.levels == 1
        && d.format == super::Format::R16G16B16A16_SFLOAT
        && d.usage.contains(super::ImageUsage::SAMPLED | super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // Multi-level R32 float storage images can be sampled after the full mip
    // chain has been written. The cache checks currency and the actual RADV
    // view and allocation descriptors before native use.
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.sampled_export_size != 0 && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.depth_or_layers == 1
        && d.format == super::Format::R32_SFLOAT && d.levels > 1
        && d.usage.contains(super::ImageUsage::SAMPLED | super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // Captured title-screen half-float CS outputs can first be uploaded as textures.
    // Prefer one optimal backing for both lookup orders; attachment-first images
    // keep their colour modifier allocation.
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.depth_or_layers == 1
        && d.format == super::Format::R16G16B16A16_SFLOAT
        && matches!((d.width, d.height, d.levels), (1280, 720, 1 | 4) | (1280, 1440, 1) | (2560, 1440, 1))
        && d.usage.contains(super::ImageUsage::SAMPLED | super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && purpose == super::GuestImageUse::Texture && c.gfx11_image_export && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views
        && (d.format == super::Format::R8G8B8A8_SRGB && d.depth_or_layers > 1 && d.levels == 1
            || matches!((d.format, d.width, d.height, d.depth_or_layers, d.levels),
                (super::Format::R8G8B8A8_SRGB, 2048, 2048, 1, 12)
                | (super::Format::R8G8B8A8_UNORM, 1024, 1024, 1, 11)))
        && d.usage.contains(super::ImageUsage::SAMPLED) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // Title storage R8_UINT is subsequently sampled through a compatible R8_UNORM view.
    // The actual tiny and two sRGB texture classes also need dedicated sampled allocations.
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && d.usage.contains(super::ImageUsage::SAMPLED)
        && (matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
                && matches!((d.format, d.width, d.height), (super::Format::R8_UINT, 3840, 2160) | (super::Format::R8G8_UINT, 1920, 1080))
                && d.usage.contains(super::ImageUsage::STORAGE)
            || purpose == super::GuestImageUse::Texture
                && matches!((d.format, d.width, d.height), (super::Format::R8G8B8A8_UNORM, 4, 4) | (super::Format::R8G8B8A8_SRGB, 128, 128) | (super::Format::R8G8B8A8_SRGB, 3840, 2160))) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // The title's single-layer integer and packed-float CS outputs are sampled
    // after their writes. Texture-first and storage-first use the same backing.
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && matches!((d.format, d.width, d.height),
            (super::Format::R32_UINT, 160, 90 | 720) | (super::Format::R32_UINT | super::Format::B10G11R11_UFLOAT_PACK32, 1280, 720))
        && d.usage.contains(super::ImageUsage::SAMPLED | super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // The two captured gfx1201 CS-written half-float colours need an optimal
    // STORAGE|SAMPLED allocation. This preference covers either initial lookup order.
    #[cfg(target_os = "linux")]
    if guest && c.sampled_export_gfx12 && c.sampled_export_size != 0 && c.compute.is_none() && !system_first
        && matches!(purpose, super::GuestImageUse::Texture | super::GuestImageUse::Storage)
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && d.format == super::Format::R16G16B16A16_SFLOAT && matches!((d.width, d.height), (1280, 720) | (2560, 1440))
        && d.usage.contains(super::ImageUsage::STORAGE | super::ImageUsage::SAMPLED) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    // R8/RG8 textures can also be colour attachments. Prefer the optimal sampled
    // backing for initial texture lookup, and for RG8 storage output.
    #[cfg(target_os = "linux")]
    if guest && (c.gfx11_image_export || c.sampled_export_gfx12 && c.sampled_export_size != 0) && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.depth_or_layers == 1
        && (purpose == super::GuestImageUse::Texture && matches!(d.format, super::Format::R8_UNORM | super::Format::R8G8_UNORM)
                && (c.gfx11_image_export || d.width == 8 && d.height == 8 && d.levels == 3)
            || purpose == super::GuestImageUse::Storage && d.format == super::Format::R8G8_UNORM && d.usage.contains(super::ImageUsage::STORAGE)
                && (c.gfx11_image_export || c.sampled_export_gfx12 && d.width == 160 && d.height == 90 && d.levels == 1))
        && d.usage.contains(super::ImageUsage::SAMPLED) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && c.sampled_export_gfx12 && crate::gpu::vk::image_export::gfx12_optimal_colour_enabled() && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1
        && d.format == super::Format::R16G16B16A16_SFLOAT && matches!((d.width, d.height), (1920, 540) | (3840, 2160))
        && d.usage.contains(super::ImageUsage::COLOR_TARGET | super::ImageUsage::SAMPLED | super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && c.image_export && c.compute.is_none() && !system_first && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 1 && d.usage.contains(super::ImageUsage::COLOR_TARGET) && !d.format.is_depth() && !d.format.is_compressed() {
        if let Some(result) = crate::gpu::vk::image_export::create(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && c.sampled_export_size != 0 && c.compute.is_none() && !system_first && !d.block_views && d.usage.contains(super::ImageUsage::SAMPLED)
        && (opaque_sample_format(d.format, d.dim, d.depth_or_layers, c.sampled_export_gfx12)
            || (c.gfx11_image_export && d.dim == super::ImageDim::D2 && !d.cube && d.depth_or_layers == 1 && d.format == super::Format::BC5_UNORM_BLOCK)) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && c.sampled_export_size != 0 && c.compute.is_none() && !system_first && d.dim == super::ImageDim::D2 && d.levels == 1 && d.depth_or_layers == 1 && d.usage.contains(super::ImageUsage::DEPTH_TARGET | super::ImageUsage::SAMPLED)
        && (c.gfx11_image_export && matches!(d.format, super::Format::D16_UNORM | super::Format::D32_SFLOAT | super::Format::D32_SFLOAT_S8_UINT)
            || c.sampled_export_gfx12 && d.format == super::Format::D32_SFLOAT_S8_UINT) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(target_os = "linux")]
    if guest && c.gfx11_image_export && c.storage_export_size != 0 && c.compute.is_none() && !system_first
        && d.dim == super::ImageDim::D2 && !d.cube && !d.block_views && d.levels == 1 && d.depth_or_layers == 4
        && d.format == super::Format::R32_UINT && d.usage.contains(super::ImageUsage::STORAGE) {
        if let Some(result) = crate::gpu::vk::image_export::create_opaque(c, &ci) {
            return Ok(result);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (guest, purpose);
    unsafe {
        let t0 = std::time::Instant::now();
        let image = c.device.create_image(&ci, None).map_err(|e| format!("vkCreateImage {d:?}: {e}"))?;
        // (Whether the driver requires or prefers the image in an allocation of its own.)
        let mut ded = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut ded);
        c.device.get_image_memory_requirements2(&vk::ImageMemoryRequirementsInfo2::default().image(image), &mut req2);
        let req = req2.memory_requirements;
        c.note_image_bits(req.memory_type_bits);
        let (requires, prefers) = (ded.requires_dedicated_allocation != 0, ded.prefers_dedicated_allocation != 0);
        let t1 = std::time::Instant::now();
        // (The image destroyed when its memory fails: until 2026-11-21 night each failure left
        // its VkImage behind, and while memory was out every draw sampling a texture not made
        // yet failed again.)
        let mem = match purpose {
            super::GuestImageUse::MovedOut => crate::gpu::slab::system_only(req, requires),
            super::GuestImageUse::Moved => crate::gpu::slab::free_room_only(req),
            _ => crate::gpu::slab::alloc(req, requires, prefers, system_first, purpose == super::GuestImageUse::Texture),
        };
        let mem = match mem {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        let t2 = std::time::Instant::now();
        if let Err(e) = c.device.bind_image_memory(image, mem.memory, mem.offset) {
            c.device.destroy_image(image, None);
            crate::gpu::slab::free(mem);
            return Err(format!("bind image: {e}"));
        }
        // (Its parts: the image, the memory's allocation, the bind.)
        if crate::gpu::firsttex::on() && crate::gpu::images::making_texture() {
            use crate::gpu::firsttex::{step_ns, Step};
            let ns = |d: std::time::Duration| d.as_nanos() as u64;
            step_ns(Step::Create, ns(t1 - t0));
            step_ns(if mem.slab().is_some() { Step::SlabMemory } else { Step::OwnMemory }, ns(t2 - t1));
            step_ns(Step::Bind, ns(t2.elapsed()));
        }
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Upload, t0, || {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            format!("image creation {}x{} ({} MiB; create {:.1}, allocate {:.1}, bind {:.1} ms)", d.width, d.height, req.size >> 20, ms(t1 - t0), ms(t2 - t1), ms(t2.elapsed()))
        });
        if d.samples > 1 {
            note_ms_image(image, d.samples);
        }
        Ok((image, mem, req.size))
    }
}

/// Vulkan's sample count for 1, 2, 4 or 8 samples (others: 1).
pub fn sample_count(n: u8) -> vk::SampleCountFlags {
    match n {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// Multisampled images alive (`tune msaa_real`), by handle: no buffer copy or blit may name one,
/// and an image copy only another of as many samples (`vk::defer`'s copy interposers skip and
/// count those, `MS_COPIES_SKIPPED`). Their contents are not carried to or from guest memory.
static MS_IMAGES: std::sync::Mutex<Option<std::collections::HashMap<u64, u8>>> = std::sync::Mutex::new(None);
static MS_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Copies, blits and buffer transfers of multisampled images left out.
pub static MS_COPIES_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// What the image cache made each multisampled image for (`name_ms_image`): its surface (base,
/// format, width, height), so that a copy left out names it.
static MS_NAMES: std::sync::Mutex<Option<std::collections::HashMap<u64, MsSurface>>> = std::sync::Mutex::new(None);
/// Copies left out by surface: [buffer to image, image to buffer, image copy, blit].
static MS_REFUSED: std::sync::Mutex<Option<std::collections::HashMap<MsSurface, [u64; 4]>>> = std::sync::Mutex::new(None);

/// A multisampled image's surface; base 0: an image the cache did not name.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct MsSurface {
    pub base: u64,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub samples: u8,
}

/// Names a multisampled image by its surface (the image cache, as it keeps it).
pub fn name_ms_image(image: vk::Image, s: MsSurface) {
    use ash::vk::Handle;
    MS_NAMES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(image.as_raw(), s);
}

fn ms_surface(image: vk::Image, samples: u8) -> MsSurface {
    use ash::vk::Handle;
    MS_NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&image.as_raw()).copied()).unwrap_or(MsSurface { samples, ..Default::default() })
}

/// Copies left out, by surface, the most first (at most `n`): "base format WxH sN: count
/// (kinds)"; "" before any.
pub fn ms_refused_line(n: usize) -> String {
    let g = MS_REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<(&MsSurface, &[u64; 4])> = m.iter().collect();
    v.sort_by_key(|(s, c)| (std::cmp::Reverse(c.iter().sum::<u64>()), s.base));
    let kinds = ["buffer to image", "image to buffer", "image copy", "blit"];
    v.iter()
        .take(n)
        .map(|(s, c)| {
            let k: Vec<String> = c.iter().zip(kinds).filter(|(x, _)| **x != 0).map(|(x, k)| format!("{x} {k}")).collect();
            format!("{:#x} {:?} {}x{} {}x: {}", s.base, s.format, s.width, s.height, s.samples, k.join(", "))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn note_ms_image(image: vk::Image, samples: u8) {
    use ash::vk::Handle;
    let mut g = MS_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    if g.get_or_insert_with(Default::default).insert(image.as_raw(), samples).is_none() {
        MS_LIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn forget_ms_image(image: vk::Image) {
    use ash::vk::Handle;
    if MS_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let mut g = MS_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_mut().is_some_and(|m| m.remove(&image.as_raw()).is_some()) {
        MS_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
    drop(g);
    if let Some(m) = MS_NAMES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&image.as_raw());
    }
}

/// The image's samples: those of one of `MS_IMAGES`, else 1.
pub fn image_samples(image: vk::Image) -> u8 {
    use ash::vk::Handle;
    if MS_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return 1;
    }
    MS_IMAGES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&image.as_raw()).copied()).unwrap_or(1)
}

/// Whether a copy between these images (None: a buffer) is left out: a buffer copy or blit that
/// names a multisampled image, or an image copy between different sample counts (counted).
pub fn ms_copy_refused(src: Option<vk::Image>, dst: Option<vk::Image>, blit: bool) -> bool {
    if MS_LIVE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return false;
    }
    let (a, b) = (src.map_or(1, image_samples), dst.map_or(1, image_samples));
    let refused = if blit || src.is_none() || dst.is_none() { a > 1 || b > 1 } else { a != b };
    if refused {
        MS_COPIES_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (ki, kind) = match (blit, src.is_some(), dst.is_some()) {
            (true, ..) => (3, "blit"),
            (_, true, true) => (2, "image copy"),
            (_, false, _) => (0, "buffer to image"),
            _ => (1, "image to buffer"),
        };
        // Counted by the surface of each multisampled side; each surface named at its first.
        let sides = [src.filter(|_| a > 1).map(|i| ms_surface(i, a)), dst.filter(|_| b > 1).map(|i| ms_surface(i, b))];
        let mut g = MS_REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(Default::default);
        for s in sides.into_iter().flatten() {
            let c = m.entry(s).or_default();
            if c.iter().all(|&x| x == 0) {
                crate::info!("msaa_real: a {kind} left out ({a} samples to {b}) at {:#x} {:?} {}x{} ({}x) on {} (first at this surface; counted by surface in the msaa_real line)", s.base, s.format, s.width, s.height, s.samples, std::thread::current().name().unwrap_or("?"));
            }
            c[ki] += 1;
        }
    }
    refused
}

/// Whether the device makes `format` images with `samples` samples for the uses a target of
/// that format gets (colour or depth attachment, sampled; storage only where asked); cached.
pub fn takes_samples(fmt: super::Format, samples: u8, storage: bool) -> bool {
    use std::collections::HashMap;
    static SEEN: std::sync::Mutex<Option<HashMap<(super::Format, u8, bool), bool>>> = std::sync::Mutex::new(None);
    if samples <= 1 {
        return true;
    }
    if let Some(&v) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&(fmt, samples, storage))) {
        return v;
    }
    let c = crate::gpu::vk::ctx();
    let depth = matches!(fmt, super::Format::D16_UNORM | super::Format::D32_SFLOAT | super::Format::D32_SFLOAT_S8_UINT);
    let mut usage = vk::ImageUsageFlags::SAMPLED | if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT };
    if storage {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    let ok = unsafe {
        c.instance.get_physical_device_image_format_properties(c.pdev, format(fmt), vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty())
    }
    .is_ok_and(|p| p.sample_counts.contains(sample_count(samples)));
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert((fmt, samples, storage), ok);
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A multisampled image takes no buffer copy or blit, and an image copy only with another of
    /// as many samples; single-sampled images are not affected. (Handles made up: the registry
    /// only compares them.)
    #[test]
    fn copies_of_multisampled_images_are_left_out() {
        use ash::vk::Handle;
        let (ms4, ms4b, ms2, one) = (vk::Image::from_raw(0x7a00_0001), vk::Image::from_raw(0x7a00_0002), vk::Image::from_raw(0x7a00_0003), vk::Image::from_raw(0x7a00_0004));
        note_ms_image(ms4, 4);
        note_ms_image(ms4b, 4);
        note_ms_image(ms2, 2);
        let named = MsSurface { base: 0x7a_0000_0000, format: Format::D32_SFLOAT_S8_UINT, width: 64, height: 32, samples: 4 };
        name_ms_image(ms4, named);
        assert_eq!((image_samples(ms4), image_samples(ms2), image_samples(one)), (4, 2, 1));
        assert!(ms_copy_refused(None, Some(ms4), false), "buffer to a multisampled image");
        assert!(ms_copy_refused(Some(ms4), None, false), "a multisampled image to a buffer");
        assert!(ms_copy_refused(Some(ms4), Some(one), false) && ms_copy_refused(Some(ms4), Some(ms2), false), "other sample counts");
        assert!(!ms_copy_refused(Some(ms4), Some(ms4b), false), "as many samples");
        assert!(ms_copy_refused(Some(ms4), Some(ms4b), true), "a blit");
        assert!(!ms_copy_refused(None, Some(one), false) && !ms_copy_refused(Some(one), Some(one), true));
        // Each refusal counted by the surface of its multisampled sides, the named one by name
        // (other tests may add their own surfaces: only this one's entry is read).
        let line = ms_refused_line(usize::MAX);
        let entry = line.split("; ").find(|e| e.starts_with("0x7a00000000 ")).unwrap_or_else(|| panic!("named surface missing: {line}"));
        assert_eq!(entry, "0x7a00000000 D32_SFLOAT_S8_UINT 64x32 4x: 1 buffer to image, 1 image to buffer, 2 image copy, 1 blit", "{line}");
        assert_eq!(MS_REFUSED.lock().unwrap().as_ref().unwrap()[&named], [1, 1, 2, 1]);
        for i in [ms4, ms4b, ms2] {
            forget_ms_image(i);
        }
        assert_eq!(image_samples(ms4), 1);
        assert!(MS_NAMES.lock().unwrap().as_ref().is_none_or(|m| !m.contains_key(&ms4.as_raw())), "a destroyed image's name forgotten");
        assert_eq!((sample_count(4), sample_count(1), sample_count(3)), (vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_1));
    }

    #[test]
    fn view_min_lod_requires_the_enabled_feature() {
        for (enabled, lod, chained) in [(false, 4.0, false), (true, 4.0, true), (true, 0.0, false)] {
            let mut ml = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(lod);
            let ci = with_view_min_lod(vk::ImageViewCreateInfo::default(), &mut ml, enabled);
            assert_eq!(!ci.p_next.is_null(), chained);
        }
    }

    #[test]
    fn every_flag_maps() {
        for (name, f) in Stages::ALL_FLAGS {
            assert!(!stages(*f).is_empty(), "stage {name}");
        }
        for (name, f) in Access::ALL_FLAGS {
            assert!(!access(*f).is_empty(), "access {name}");
        }
        assert_eq!(stages(Stages::TRANSFER | Stages::HOST), vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST);
        assert_eq!(subresources(Subresources::COLOR).layer_count, vk::REMAINING_ARRAY_LAYERS);
        assert_eq!(subresources(Subresources::COLOR).level_count, vk::REMAINING_MIP_LEVELS);
    }

    #[test]
    fn formats_are_numbered_as_vulkan() {
        for f in Format::ALL {
            assert_eq!(format!("{:?}", format(*f)), f.name().unwrap());
        }
    }
}
