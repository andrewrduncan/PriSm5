//! The Vulkan backend's pipelines, commands and submission (`hal::GpuBackend`).
//!
//! Each operation converts its neutral parameters one for one and calls through
//! `vk::ctx().device`, whose command functions the deferred recorder may have replaced: recording
//! through here is recorded and replayed exactly like the core's own calls.

use super::vulkan::{Vulkan, access, aspects, compare_op, cull_mode, descriptor_type, filter, front_face, image_barrier, layout, memory_barrier, stencil_face, stencil_op, subresources, topology};
use super::*;
use ash::vk;
#[path = "spirv_admission.rs"]
mod spirv_admission;

fn ctx() -> &'static crate::gpu::vk::Ctx {
    crate::gpu::vk::ctx()
}

/// One of the runtime's own graphics pipelines: a full-screen draw (no vertex input; viewport,
/// scissor, stencil write mask and reference dynamic), fragment push constants of `pc_bytes`.
pub struct OwnGfx<'a> {
    pub sample_locs: Option<crate::gpu::sample_locs::Locations>,
    pub vs: &'a [u32],
    pub fs: &'a [u32],
    pub colors: &'a [Format],
    /// `Format::UNDEFINED`: none.
    pub depth: Format,
    pub samples: u32,
    /// Shaded once a sample.
    pub per_sample: bool,
    /// The stencil test: its compare and the op where it passes (None: off).
    pub stencil: Option<(CompareOp, StencilOp)>,
    /// The depth test (None: off); depth is never written.
    pub depth_test: Option<CompareOp>,
    pub pc_bytes: u32,
}

/// Makes an `OwnGfx` pipeline and its layout.
pub fn own_graphics_pipeline(d: &OwnGfx) -> Result<(vk::Pipeline, vk::PipelineLayout), String> {
    let c = ctx();
    let layout = <Vulkan as GpuBackend>::create_pipeline_layout(None, &[PushRange { stages: ShaderStages::FRAGMENT, offset: 0, size: d.pc_bytes }])?;
    unsafe {
        let vs = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(d.vs), None).map_err(|e| format!("shader module: {e}"))?;
        let fs = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(d.fs), None).map_err(|e| format!("shader module: {e}"))?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let samples = super::vulkan::sample_count(d.samples as u8);
        let mut ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples).sample_shading_enable(d.per_sample).min_sample_shading(if d.per_sample { 1.0 } else { 0.0 });
        let positions = d.sample_locs.map(|p| p.vk_positions()).unwrap_or_default();
        let mut location_state = vk::PipelineSampleLocationsStateCreateInfoEXT::default();
        if let Some(p) = d.sample_locs {
            if p.samples as u32 != samples.as_raw() || !c.sample_locations.is_some_and(|l| l.accepts(p)) { return Err("internal sample locations exceed device limits".into()); }
            location_state = location_state.sample_locations_enable(true).sample_locations_info(p.info(&positions));
            ms = ms.push_next(&mut location_state);
        }
        let face = |(cmp, pass): (CompareOp, StencilOp)| vk::StencilOpState::default().fail_op(vk::StencilOp::KEEP).pass_op(stencil_op(pass)).depth_fail_op(stencil_op(pass)).compare_op(compare_op(cmp)).compare_mask(0xFF);
        let mut ds = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(st) = d.stencil {
            ds = ds.stencil_test_enable(true).front(face(st)).back(face(st));
        }
        if let Some(t) = d.depth_test {
            ds = ds.depth_test_enable(true).depth_compare_op(compare_op(t));
        }
        let atts: Vec<vk::PipelineColorBlendAttachmentState> = d.colors.iter().map(|_| vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)).collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR, vk::DynamicState::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_REFERENCE];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let formats: Vec<vk::Format> = d.colors.iter().map(|&f| super::vulkan::format(f)).collect();
        let depth = super::vulkan::format(d.depth);
        let mut rinfo = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(depth);
        if d.depth.has_stencil() {
            rinfo = rinfo.stencil_attachment_format(depth);
        }
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vps)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rinfo);
        let r = c.device.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None);
        c.device.destroy_shader_module(vs, None);
        c.device.destroy_shader_module(fs, None);
        let pipeline = r.map(|p| p[0]).map_err(|(_, e)| format!("graphics pipeline: {e}"))?;
        crate::gpu::vk::defer::digest::register_internal_graphics(pipeline, layout, d);
        Ok((pipeline, layout))
    }
}

pub fn shader_stages(s: ShaderStages) -> vk::ShaderStageFlags {
    let mut f = vk::ShaderStageFlags::empty();
    if s.contains(ShaderStages::VERTEX) {
        f |= vk::ShaderStageFlags::VERTEX;
    }
    if s.contains(ShaderStages::FRAGMENT) {
        f |= vk::ShaderStageFlags::FRAGMENT;
    }
    if s.contains(ShaderStages::COMPUTE) {
        f |= vk::ShaderStageFlags::COMPUTE;
    }
    if s.contains(ShaderStages::MESH) {
        f |= vk::ShaderStageFlags::MESH_EXT;
    }
    f
}

pub const fn bind_point(b: BindPoint) -> vk::PipelineBindPoint {
    match b {
        BindPoint::Graphics => vk::PipelineBindPoint::GRAPHICS,
        BindPoint::Compute => vk::PipelineBindPoint::COMPUTE,
    }
}

pub fn clear_color(c: ClearColor) -> vk::ClearColorValue {
    match c {
        ClearColor::Float(f) => vk::ClearColorValue { float32: f },
        ClearColor::Uint(u) => vk::ClearColorValue { uint32: u },
        ClearColor::Sint(i) => vk::ClearColorValue { int32: i },
    }
}

const fn load_op(l: LoadOp) -> vk::AttachmentLoadOp {
    match l {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

pub fn rect(r: Rect) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D { x: r.x, y: r.y }, extent: vk::Extent2D { width: r.width, height: r.height } }
}

pub const fn offset3(o: Offset3D) -> vk::Offset3D {
    vk::Offset3D { x: o.x, y: o.y, z: o.z }
}

pub const fn extent3(e: Extent3D) -> vk::Extent3D {
    vk::Extent3D { width: e.width, height: e.height, depth: e.depth }
}

pub fn layers(l: ImageLayers) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: aspects(l.aspect_mask), mip_level: l.mip_level, base_array_layer: l.base_array_layer, layer_count: l.layer_count }
}

pub fn buffer_image_copy(r: &BufferImageCopy) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: layers(r.image_subresource),
        image_offset: offset3(r.image_offset),
        image_extent: extent3(r.image_extent),
    }
}

/// Up to 16 items converted on the stack (no allocation for the usual few regions).
fn small<T: Copy, U: Copy + Default>(items: &[T], f: impl Fn(&T) -> U, use_: impl FnOnce(&[U])) {
    const N: usize = 16;
    if items.len() <= N {
        let mut a = [U::default(); N];
        for (d, s) in a.iter_mut().zip(items) {
            *d = f(s);
        }
        use_(&a[..items.len()]);
    } else {
        let v: Vec<U> = items.iter().map(f).collect();
        use_(&v);
    }
}

fn write(set: vk::DescriptorSet, buffers: &[(u32, DescKind, vk::DescriptorBufferInfo)], images: &[(u32, DescKind, &[vk::DescriptorImageInfo])]) -> Vec<vk::WriteDescriptorSet<'static>> {
    let mut w = Vec::with_capacity(buffers.len() + images.len());
    for (b, k, info) in buffers {
        w.push(vk::WriteDescriptorSet { dst_set: set, dst_binding: *b, descriptor_count: 1, descriptor_type: descriptor_type(*k), p_buffer_info: info, ..Default::default() });
    }
    for (b, k, infos) in images {
        w.push(vk::WriteDescriptorSet { dst_set: set, dst_binding: *b, descriptor_count: infos.len() as u32, descriptor_type: descriptor_type(*k), p_image_info: infos.as_ptr(), ..Default::default() });
    }
    w
}

impl GpuBackend for Vulkan {
    type BindLayout = vk::DescriptorSetLayout;
    type PipelineLayout = vk::PipelineLayout;
    type Pipeline = vk::Pipeline;
    type Cmd = vk::CommandBuffer;
    type CmdPool = vk::CommandPool;
    type Fence = vk::Fence;
    type Timeline = vk::Semaphore;
    type QueryPool = vk::QueryPool;
    type DescPool = vk::DescriptorPool;
    type DescSet = vk::DescriptorSet;
    type BufferRange = vk::DescriptorBufferInfo;
    type ImageBinding = vk::DescriptorImageInfo;

    fn buffer_range(buf: vk::Buffer, offset: u64, range: u64) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo { buffer: buf, offset, range }
    }
    fn image_binding(view: vk::ImageView) -> vk::DescriptorImageInfo {
        super::vulkan::image_binding(view)
    }
    fn sampler_binding(sampler: vk::Sampler) -> vk::DescriptorImageInfo {
        super::vulkan::sampler_binding(sampler)
    }
    #[inline]
    fn binding_view(b: &vk::DescriptorImageInfo) -> vk::ImageView {
        b.image_view
    }
    #[inline]
    fn set_binding_view(b: &mut vk::DescriptorImageInfo, view: vk::ImageView, shader_access: bool) {
        b.image_view = view;
        if shader_access {
            b.image_layout = vk::ImageLayout::GENERAL;
        }
    }
    #[inline]
    fn binding_key(b: &vk::DescriptorImageInfo) -> [u64; 3] {
        use ash::vk::Handle;
        [Handle::as_raw(b.sampler), Handle::as_raw(b.image_view), b.image_layout.as_raw() as u64]
    }

    // ---- pipelines ----
    fn create_bind_layout(bindings: &[BindingDesc], push: bool) -> Result<vk::DescriptorSetLayout, String> {
        let b: Vec<vk::DescriptorSetLayoutBinding> = bindings.iter().map(|b| vk::DescriptorSetLayoutBinding::default().binding(b.binding).descriptor_type(descriptor_type(b.kind)).descriptor_count(b.count).stage_flags(shader_stages(b.stages))).collect();
        let flags = if push { vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR } else { vk::DescriptorSetLayoutCreateFlags::empty() };
        let layout = unsafe { ctx().device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&b), None) }.map_err(|e| format!("set layout: {e}"))?;
        crate::gpu::vk::defer::digest::register_set(layout, bindings, push);
        Ok(layout)
    }
    fn destroy_bind_layout(l: vk::DescriptorSetLayout) {
        unsafe { ctx().device.destroy_descriptor_set_layout(l, None) };
    }
    fn create_pipeline_layout(set: Option<vk::DescriptorSetLayout>, push_constants: &[PushRange]) -> Result<vk::PipelineLayout, String> {
        let ranges: Vec<vk::PushConstantRange> = push_constants.iter().map(|r| vk::PushConstantRange { stage_flags: shader_stages(r.stages), offset: r.offset, size: r.size }).collect();
        let sets: Vec<vk::DescriptorSetLayout> = set.into_iter().collect();
        let layout = unsafe { ctx().device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None) }.map_err(|e| format!("pipeline layout: {e}"))?;
        crate::gpu::vk::defer::digest::register_layout(layout, set, push_constants);
        Ok(layout)
    }
    fn destroy_pipeline_layout(l: vk::PipelineLayout) {
        crate::gpu::rtimages::forget_layout(l);
        unsafe { ctx().device.destroy_pipeline_layout(l, None) };
    }
    fn create_compute_pipeline(d: &ComputeDesc<vk::PipelineLayout>) -> Result<vk::Pipeline, String> {
        let c = ctx();
        unsafe {
            let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(d.spirv), None).map_err(|e| format!("shader module: {e}"))?;
            let mut req32 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            if d.subgroup32 && c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) {
                stage = stage.push_next(&mut req32);
            }
            let flags = if d.dispatch_base { vk::PipelineCreateFlags::DISPATCH_BASE } else { vk::PipelineCreateFlags::empty() };
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(d.layout).flags(flags);
            // (The runtime's own kernels through the internal pipeline store, `pcache::with_cache`.)
            let r = match d.store {
                Some(id) => crate::gpu::pcache::with_cache('i', id, |cache| c.device.create_compute_pipelines(cache, &[ci], None)),
                None => c.device.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None),
            };
            c.device.destroy_shader_module(module, None);
            let pipeline = r.map(|p| p[0]).map_err(|(_, e)| format!("compute pipeline: {e}"))?;
            crate::gpu::vk::defer::digest::register_internal_compute(pipeline, d);
            Ok(pipeline)
        }
    }
    fn create_graphics_pipeline(_d: &GfxDesc<vk::PipelineLayout>) -> Result<vk::Pipeline, String> {
        // The core builds graphics pipelines itself (exec/draw.rs `graphics_pipeline`, with its
        // pipeline cache); that path moves here with step 8 of docs/gpu-backends.md.
        Err("Vulkan graphics pipelines are built by exec/draw.rs until step 8".into())
    }
    fn build_compute(b: &ComputeBuild) -> Result<Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>, String> {
        let built = build_compute(b)?;
        crate::gpu::vk::defer::digest::register_compute(&built, b);
        Ok(built)
    }
    fn build_graphics(b: &GfxBuild) -> Result<Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>, String> {
        let built = build_graphics(b)?;
        crate::gpu::vk::defer::digest::register_graphics(&built, b);
        Ok(built)
    }
    fn destroy_pipeline(p: vk::Pipeline) {
        unsafe { ctx().device.destroy_pipeline(p, None) };
    }

    // ---- descriptor sets ----
    fn create_desc_pool(max_sets: u32, per_kind: &[(DescKind, u32)]) -> Result<vk::DescriptorPool, String> {
        let sizes: Vec<vk::DescriptorPoolSize> = per_kind.iter().map(|&(k, n)| vk::DescriptorPoolSize { ty: descriptor_type(k), descriptor_count: n }).collect();
        unsafe { ctx().device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(max_sets).pool_sizes(&sizes), None) }.map_err(|e| format!("descriptor pool: {e}"))
    }
    fn destroy_desc_pool(p: vk::DescriptorPool) {
        unsafe { ctx().device.destroy_descriptor_pool(p, None) };
    }
    fn reset_desc_pool(p: vk::DescriptorPool) {
        unsafe { ctx().device.reset_descriptor_pool(p, vk::DescriptorPoolResetFlags::empty()) }.ok();
    }
    fn allocate_set(p: vk::DescriptorPool, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, String> {
        let layouts = [layout];
        // (By the device's function itself: the wrapper returns a list, a heap block for each set.)
        let (d, mut set) = (&ctx().device, vk::DescriptorSet::null());
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(p).set_layouts(&layouts);
        match unsafe { (d.fp_v1_0().allocate_descriptor_sets)(d.handle(), &info, &mut set) } {
            vk::Result::SUCCESS => Ok(set),
            e => Err(format!("descriptor set: {e}")),
        }
    }
    fn write_set(set: vk::DescriptorSet, buffers: &[(u32, DescKind, vk::DescriptorBufferInfo)], images: &[(u32, DescKind, &[vk::DescriptorImageInfo])]) {
        // (From the stack for up to 32 writes: no allocation per set.)
        const STACK: usize = 32;
        let n = buffers.len() + images.len();
        if n > STACK {
            let w = write(set, buffers, images);
            unsafe { ctx().device.update_descriptor_sets(&w, &[]) };
            return;
        }
        let mut w = [vk::WriteDescriptorSet::default(); STACK];
        for (d, (b, k, info)) in w.iter_mut().zip(buffers) {
            *d = vk::WriteDescriptorSet { dst_set: set, dst_binding: *b, descriptor_count: 1, descriptor_type: descriptor_type(*k), p_buffer_info: info, ..Default::default() };
        }
        for (d, (b, k, infos)) in w[buffers.len()..].iter_mut().zip(images) {
            *d = vk::WriteDescriptorSet { dst_set: set, dst_binding: *b, descriptor_count: infos.len() as u32, descriptor_type: descriptor_type(*k), p_image_info: infos.as_ptr(), ..Default::default() };
        }
        unsafe { ctx().device.update_descriptor_sets(&w[..n], &[]) };
    }

    // ---- command buffers ----
    fn create_cmd_pool(queue: Queue, resettable: bool) -> Result<vk::CommandPool, String> {
        let c = ctx();
        let family = match queue {
            Queue::Main => c.queue_family,
            Queue::Copy => c.copy.as_ref().map_or(c.queue_family, |q| q.family),
            Queue::Compute => c.compute.as_ref().map_or(c.queue_family, |q| q.family),
        };
        let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(if resettable { vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER } else { vk::CommandPoolCreateFlags::empty() });
        unsafe { c.device.create_command_pool(&ci, None) }.map_err(|e| format!("command pool: {e}"))
    }
    fn destroy_cmd_pool(p: vk::CommandPool) {
        unsafe { ctx().device.destroy_command_pool(p, None) };
    }
    fn reset_cmd_pool(p: vk::CommandPool) {
        unsafe { ctx().device.reset_command_pool(p, vk::CommandPoolResetFlags::empty()) }.ok();
    }
    fn allocate_cmds(p: vk::CommandPool, n: u32) -> Result<Vec<vk::CommandBuffer>, String> {
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(p).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(n);
        unsafe { ctx().device.allocate_command_buffers(&ai) }.map_err(|e| format!("command buffers: {e}"))
    }
    fn free_cmds(p: vk::CommandPool, cmds: &[vk::CommandBuffer]) {
        unsafe { ctx().device.free_command_buffers(p, cmds) };
    }
    fn begin(cmd: vk::CommandBuffer, once: bool) -> Result<(), String> {
        let flags = if once { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT } else { vk::CommandBufferUsageFlags::empty() };
        unsafe { ctx().device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(flags)) }.map_err(|e| format!("begin: {e}"))?;
        crate::gpu::vk::checkpoint(cmd, crate::gpu::vk::mark::EDGE, 0);
        Ok(())
    }
    fn end(cmd: vk::CommandBuffer) -> Result<(), String> {
        crate::gpu::vk::checkpoint(cmd, crate::gpu::vk::mark::EDGE, 1);
        unsafe { ctx().device.end_command_buffer(cmd) }.map_err(|e| format!("end: {e}"))
    }
    fn reset(cmd: vk::CommandBuffer) -> Result<(), String> {
        unsafe { ctx().device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }.map_err(|e| format!("reset: {e}"))
    }

    // ---- synchronisation ----
    fn create_fence(signalled: bool) -> Result<vk::Fence, String> {
        let flags = if signalled { vk::FenceCreateFlags::SIGNALED } else { vk::FenceCreateFlags::empty() };
        unsafe { ctx().device.create_fence(&vk::FenceCreateInfo::default().flags(flags), None) }.map_err(|e| format!("fence: {e}"))
    }
    fn destroy_fence(f: vk::Fence) {
        unsafe { ctx().device.destroy_fence(f, None) };
    }
    fn reset_fence(f: vk::Fence) -> Result<(), String> {
        unsafe { ctx().device.reset_fences(&[f]) }.map_err(|e| format!("fence reset: {e}"))
    }
    fn fence_status(f: vk::Fence) -> Result<bool, String> {
        unsafe { ctx().device.get_fence_status(f) }.map_err(|e| format!("fence status: {e}"))
    }
    fn wait_fence(f: vk::Fence, timeout_ns: u64) -> Result<bool, String> {
        match unsafe { ctx().device.wait_for_fences(&[f], true, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(format!("fence wait: {e}")),
        }
    }
    fn create_timeline(initial: u64) -> Result<vk::Semaphore, String> {
        let mut ti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(initial);
        unsafe { ctx().device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None) }.map_err(|e| format!("timeline: {e}"))
    }
    fn destroy_timeline(t: vk::Semaphore) {
        unsafe { ctx().device.destroy_semaphore(t, None) };
    }
    fn timeline_value(t: vk::Semaphore) -> u64 {
        unsafe { ctx().device.get_semaphore_counter_value(t) }.unwrap_or(0)
    }
    fn signal_timeline(t: vk::Semaphore, v: u64) -> Result<(), String> {
        unsafe { ctx().device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(t).value(v)) }.map_err(|e| format!("signal: {e}"))
    }
    fn wait_timeline(t: vk::Semaphore, v: u64, timeout_ns: u64) -> Result<bool, String> {
        let s = [t];
        let vs = [v];
        match unsafe { ctx().device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&vs), timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(format!("timeline wait: {e}")),
        }
    }
    fn submit(queue: Queue, cmds: &[vk::CommandBuffer], waits: &[(vk::Semaphore, u64, Wait)], signals: &[(vk::Semaphore, u64)], fence: Option<vk::Fence>) -> Result<(), String> {
        let c = ctx();
        let w: Vec<(vk::Semaphore, u64, vk::PipelineStageFlags2)> = waits.iter().map(|&(s, v, k)| (s, v, if k == Wait::Transfer { vk::PipelineStageFlags2::TRANSFER } else { vk::PipelineStageFlags2::ALL_COMMANDS })).collect();
        let (on_copy, on_compute) = (queue == Queue::Copy && c.copy.is_some(), queue == Queue::Compute && c.compute.is_some());
        c.submit_timeline_on(on_copy, on_compute, cmds, &w, signals, fence.unwrap_or_default())
    }

    fn timelines() -> Timelines<vk::Semaphore> {
        let c = ctx();
        Timelines { batches: c.batches, cpu_done: c.cpu_done, copied: c.copy.as_ref().map(|q| q.copied), compute: c.compute.as_ref().map(|q| q.batches), progress: c.g_progress }
    }
    fn progress_value() -> u64 {
        ctx().g_progress_value()
    }
    fn submit_batches(batches: &[(&[vk::CommandBuffer], u64, u64, u64)], fence: Option<vk::Fence>) -> Result<(), String> {
        ctx().submit_batches(batches, fence.unwrap_or_default())
    }

    // ---- timestamps ----
    fn create_query_pool(n: u32) -> Result<vk::QueryPool, String> {
        unsafe { ctx().device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(n), None) }.map_err(|e| format!("query pool: {e}"))
    }
    fn destroy_query_pool(p: vk::QueryPool) {
        unsafe { ctx().device.destroy_query_pool(p, None) };
    }
    fn query_ticks(p: vk::QueryPool, first: u32, out: &mut [u64], wait: bool) -> Result<bool, String> {
        let flags = if wait { vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT } else { vk::QueryResultFlags::TYPE_64 };
        match unsafe { ctx().device.get_query_pool_results(p, first, out, flags) } {
            Ok(()) => Ok(true),
            Err(vk::Result::NOT_READY) => Ok(false),
            Err(e) => Err(format!("query: {e}")),
        }
    }
    fn query_ticks_available(p: vk::QueryPool, first: u32, out: &mut [[u64; 2]]) -> Result<(), String> {
        match unsafe { ctx().device.get_query_pool_results(p, first, out, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY) } {
            Ok(()) | Err(vk::Result::NOT_READY) => Ok(()),
            Err(e) => Err(format!("query: {e}")),
        }
    }
    fn timestamp_period() -> f32 {
        ctx().limits.timestamp_period
    }

    // ---- recording ----
    fn barrier(cmd: vk::CommandBuffer, src: Stages, dst: Stages, memory: &[MemoryBarrier], images: &[ImageBarrier<vk::Image>]) {
        let _ = (memory_barrier, image_barrier, access, layout);
        super::vulkan::Cmd::raw(cmd).barrier(src, dst, memory, images);
    }
    fn copy_buffer(cmd: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer, regions: &[BufferCopy]) {
        small(regions, |r| vk::BufferCopy { src_offset: r.src_offset, dst_offset: r.dst_offset, size: r.size }, |v| unsafe { ctx().device.cmd_copy_buffer(cmd, src, dst, v) });
    }
    fn fill_buffer(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, size: u64, value: u32) {
        unsafe { ctx().device.cmd_fill_buffer(cmd, buf, offset, size, value) };
    }
    fn update_buffer(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, data: &[u8]) {
        unsafe { ctx().device.cmd_update_buffer(cmd, buf, offset, data) };
    }
    fn copy_buffer_to_image(cmd: vk::CommandBuffer, src: vk::Buffer, dst: vk::Image, l: Layout, regions: &[BufferImageCopy]) {
        small(regions, buffer_image_copy, |v| unsafe { ctx().device.cmd_copy_buffer_to_image(cmd, src, dst, layout(l), v) });
    }
    fn copy_image_to_buffer(cmd: vk::CommandBuffer, src: vk::Image, l: Layout, dst: vk::Buffer, regions: &[BufferImageCopy]) {
        small(regions, buffer_image_copy, |v| unsafe { ctx().device.cmd_copy_image_to_buffer(cmd, src, layout(l), dst, v) });
    }
    fn copy_image(cmd: vk::CommandBuffer, src: vk::Image, sl: Layout, dst: vk::Image, dl: Layout, regions: &[ImageCopy]) {
        let f = |r: &ImageCopy| vk::ImageCopy { src_subresource: layers(r.src_subresource), src_offset: offset3(r.src_offset), dst_subresource: layers(r.dst_subresource), dst_offset: offset3(r.dst_offset), extent: extent3(r.extent) };
        small(regions, f, |v| unsafe { ctx().device.cmd_copy_image(cmd, src, layout(sl), dst, layout(dl), v) });
    }
    fn blit_image(cmd: vk::CommandBuffer, src: vk::Image, sl: Layout, dst: vk::Image, dl: Layout, regions: &[ImageBlit], f: Filter) {
        let conv = |r: &ImageBlit| vk::ImageBlit { src_subresource: layers(r.src_subresource), src_offsets: [offset3(r.src_offsets[0]), offset3(r.src_offsets[1])], dst_subresource: layers(r.dst_subresource), dst_offsets: [offset3(r.dst_offsets[0]), offset3(r.dst_offsets[1])] };
        small(regions, conv, |v| unsafe { ctx().device.cmd_blit_image(cmd, src, layout(sl), dst, layout(dl), v, filter(f)) });
    }
    fn clear_color_image(cmd: vk::CommandBuffer, image: vk::Image, l: Layout, value: ClearColor, ranges: &[Subresources]) {
        let v = clear_color(value);
        small(ranges, |r| subresources(*r), |rs| unsafe { ctx().device.cmd_clear_color_image(cmd, image, layout(l), &v, rs) });
    }
    fn clear_depth_stencil_image(cmd: vk::CommandBuffer, image: vk::Image, l: Layout, depth: f32, stencil: u32, ranges: &[Subresources]) {
        let v = vk::ClearDepthStencilValue { depth, stencil };
        small(ranges, |r| subresources(*r), |rs| unsafe { ctx().device.cmd_clear_depth_stencil_image(cmd, image, layout(l), &v, rs) });
    }

    fn bind_pipeline(cmd: vk::CommandBuffer, at: BindPoint, p: vk::Pipeline) {
        unsafe { ctx().device.cmd_bind_pipeline(cmd, bind_point(at), p) };
    }
    fn bind_set(cmd: vk::CommandBuffer, at: BindPoint, l: vk::PipelineLayout, set: vk::DescriptorSet) {
        unsafe { ctx().device.cmd_bind_descriptor_sets(cmd, bind_point(at), l, 0, &[set], &[]) };
    }
    fn push_bindings(cmd: vk::CommandBuffer, at: BindPoint, l: vk::PipelineLayout, buffers: &[(u32, DescKind, vk::DescriptorBufferInfo)], images: &[(u32, DescKind, &[vk::DescriptorImageInfo])]) {
        // Up to 32 writes from the stack (every command pushes; a vector was one allocation per
        // command).
        const STACK_WRITES: usize = 32;
        let n = buffers.len() + images.len();
        if n == 0 {
            return;
        }
        if n > STACK_WRITES {
            let w = write(vk::DescriptorSet::null(), buffers, images);
            unsafe { ctx().push_descriptors(cmd, bind_point(at), l, 0, &w) };
            return;
        }
        let mut w = [vk::WriteDescriptorSet::default(); STACK_WRITES];
        for (d, (b, k, info)) in w.iter_mut().zip(buffers) {
            *d = vk::WriteDescriptorSet { dst_binding: *b, descriptor_count: 1, descriptor_type: descriptor_type(*k), p_buffer_info: info, ..Default::default() };
        }
        for (d, (b, k, infos)) in w[buffers.len()..].iter_mut().zip(images) {
            *d = vk::WriteDescriptorSet { dst_binding: *b, descriptor_count: infos.len() as u32, descriptor_type: descriptor_type(*k), p_image_info: infos.as_ptr(), ..Default::default() };
        }
        unsafe { ctx().push_descriptors(cmd, bind_point(at), l, 0, &w[..n]) };
    }
    fn push_constants(cmd: vk::CommandBuffer, l: vk::PipelineLayout, s: ShaderStages, offset: u32, data: &[u8]) {
        unsafe { ctx().device.cmd_push_constants(cmd, l, shader_stages(s), offset, data) };
    }

    fn dispatch(cmd: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { ctx().device.cmd_dispatch(cmd, x, y, z) };
    }
    fn dispatch_base(cmd: vk::CommandBuffer, base: [u32; 3], count: [u32; 3]) {
        unsafe { ctx().device.cmd_dispatch_base(cmd, base[0], base[1], base[2], count[0], count[1], count[2]) };
    }
    fn dispatch_indirect(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64) {
        unsafe { ctx().device.cmd_dispatch_indirect(cmd, buf, offset) };
    }

    fn begin_rendering(cmd: vk::CommandBuffer, d: &RenderingDesc<vk::ImageView>) {
        let colors: Vec<vk::RenderingAttachmentInfo> = d
            .colors
            .iter()
            .map(|a| match a {
                Some(a) => vk::RenderingAttachmentInfo::default()
                    .image_view(a.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(load_op(a.load))
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: clear_color(a.clear) }),
                None => vk::RenderingAttachmentInfo::default(),
            })
            .collect();
        let depth = d.depth.map(|a| {
            vk::RenderingAttachmentInfo::default()
                .image_view(a.view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(load_op(a.load))
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: a.clear_depth, stencil: a.clear_stencil } })
        });
        let mut ri = vk::RenderingInfo::default().render_area(rect(d.area)).layer_count(d.layers.max(1)).color_attachments(&colors);
        if let (Some(da), Some(a)) = (depth.as_ref(), d.depth) {
            if a.depth {
                ri = ri.depth_attachment(da);
            }
            if a.stencil {
                ri = ri.stencil_attachment(da);
            }
        }
        unsafe { ctx().device.cmd_begin_rendering(cmd, &ri) };
    }
    fn end_rendering(cmd: vk::CommandBuffer) {
        unsafe { ctx().device.cmd_end_rendering(cmd) };
    }
    fn clear_attachments(cmd: vk::CommandBuffer, clears: &[ClearAttachment], rects: &[Rect]) {
        let a: Vec<vk::ClearAttachment> = clears
            .iter()
            .map(|c| match *c {
                ClearAttachment::Color { index, value } => vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: index, clear_value: vk::ClearValue { color: clear_color(value) } },
                ClearAttachment::Depth(d) => vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::DEPTH, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: d, stencil: 0 } } },
                ClearAttachment::Stencil(s) => vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::STENCIL, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: s } } },
                ClearAttachment::DepthStencil(d, s) => vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: d, stencil: s } } },
            })
            .collect();
        let r: Vec<vk::ClearRect> = rects.iter().map(|&x| vk::ClearRect { rect: rect(x), base_array_layer: 0, layer_count: 1 }).collect();
        unsafe { ctx().device.cmd_clear_attachments(cmd, &a, &r) };
    }
    fn conditional() -> bool {
        ctx().conditional.is_some()
    }
    fn begin_conditional(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64) {
        crate::gpu::vk::defer::begin_conditional(cmd, buf, offset);
    }
    fn end_conditional(cmd: vk::CommandBuffer) {
        crate::gpu::vk::defer::end_conditional(cmd);
    }
    fn set_viewport(cmd: vk::CommandBuffer, v: Viewport) {
        unsafe { ctx().device.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: v.x, y: v.y, width: v.width, height: v.height, min_depth: v.min_depth, max_depth: v.max_depth }]) };
    }
    fn set_scissor(cmd: vk::CommandBuffer, r: Rect) {
        unsafe { ctx().device.cmd_set_scissor(cmd, 0, &[rect(r)]) };
    }
    fn set_cull_mode(cmd: vk::CommandBuffer, c: CullMode) {
        unsafe { ctx().device.cmd_set_cull_mode(cmd, cull_mode(c)) };
    }
    fn set_front_face(cmd: vk::CommandBuffer, f: FrontFace) {
        unsafe { ctx().device.cmd_set_front_face(cmd, front_face(f)) };
    }
    fn set_topology(cmd: vk::CommandBuffer, t: Topology) {
        unsafe { ctx().device.cmd_set_primitive_topology(cmd, topology(t)) };
    }
    fn set_primitive_restart(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_primitive_restart_enable(cmd, on) };
    }
    fn set_rasterizer_discard(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_rasterizer_discard_enable(cmd, on) };
    }
    fn set_depth_test(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_depth_test_enable(cmd, on) };
    }
    fn set_depth_write(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_depth_write_enable(cmd, on) };
    }
    fn set_depth_compare(cmd: vk::CommandBuffer, op: CompareOp) {
        unsafe { ctx().device.cmd_set_depth_compare_op(cmd, compare_op(op)) };
    }
    fn set_depth_bias_enable(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_depth_bias_enable(cmd, on) };
    }
    fn set_depth_bias(cmd: vk::CommandBuffer, constant: f32, clamp: f32, slope: f32) {
        unsafe { ctx().device.cmd_set_depth_bias(cmd, constant, clamp, slope) };
    }
    fn set_depth_bounds_enable(cmd: vk::CommandBuffer, on: bool) {
        let on = on && crate::gpu::vk::DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed);
        unsafe { ctx().device.cmd_set_depth_bounds_test_enable(cmd, on) };
    }
    fn set_depth_bounds(cmd: vk::CommandBuffer, min: f32, max: f32) {
        unsafe { ctx().device.cmd_set_depth_bounds(cmd, min, max) };
    }
    fn set_stencil_test(cmd: vk::CommandBuffer, on: bool) {
        unsafe { ctx().device.cmd_set_stencil_test_enable(cmd, on) };
    }
    fn set_stencil_op(cmd: vk::CommandBuffer, face: StencilFace, fail: StencilOp, pass: StencilOp, depth_fail: StencilOp, compare: CompareOp) {
        unsafe { ctx().device.cmd_set_stencil_op(cmd, stencil_face(face), stencil_op(fail), stencil_op(pass), stencil_op(depth_fail), compare_op(compare)) };
    }
    fn set_stencil_compare_mask(cmd: vk::CommandBuffer, face: StencilFace, mask: u32) {
        unsafe { ctx().device.cmd_set_stencil_compare_mask(cmd, stencil_face(face), mask) };
    }
    fn set_stencil_write_mask(cmd: vk::CommandBuffer, face: StencilFace, mask: u32) {
        unsafe { ctx().device.cmd_set_stencil_write_mask(cmd, stencil_face(face), mask) };
    }
    fn set_stencil_reference(cmd: vk::CommandBuffer, face: StencilFace, reference: u32) {
        unsafe { ctx().device.cmd_set_stencil_reference(cmd, stencil_face(face), reference) };
    }
    fn set_blend_constants(cmd: vk::CommandBuffer, c: [f32; 4]) {
        unsafe { ctx().device.cmd_set_blend_constants(cmd, &c) };
    }
    fn set_line_width(cmd: vk::CommandBuffer, w: f32) {
        unsafe { ctx().device.cmd_set_line_width(cmd, w) };
    }

    fn bind_index_buffer(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, ty: IndexType) {
        unsafe { ctx().device.cmd_bind_index_buffer(cmd, buf, offset, if ty == IndexType::U16 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 }) };
    }
    fn draw(cmd: vk::CommandBuffer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        unsafe { ctx().device.cmd_draw(cmd, vertices, instances, first_vertex, first_instance) };
    }
    fn draw_indexed(cmd: vk::CommandBuffer, indices: u32, instances: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        unsafe { ctx().device.cmd_draw_indexed(cmd, indices, instances, first_index, vertex_offset, first_instance) };
    }
    fn draw_mesh_tasks(cmd: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        // (Through deferred recording like every other draw: the pipeline bound before it
        // may still be in this thread's list, `vk::defer`.)
        crate::gpu::vk::defer::draw_mesh_tasks(cmd, x, y, z);
    }
    fn draw_mesh_tasks_indirect(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, count: u32, stride: u32) {
        crate::gpu::vk::defer::draw_mesh_tasks_indirect(cmd, buf, offset, count, stride);
    }
    fn draw_indirect(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { ctx().device.cmd_draw_indirect(cmd, buf, offset, count, stride) };
    }
    fn draw_indexed_indirect(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { ctx().device.cmd_draw_indexed_indirect(cmd, buf, offset, count, stride) };
    }
    fn draw_indirect_count(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, count_buf: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        unsafe { ctx().device.cmd_draw_indirect_count(cmd, buf, offset, count_buf, count_offset, max, stride) };
    }
    fn draw_indexed_indirect_count(cmd: vk::CommandBuffer, buf: vk::Buffer, offset: u64, count_buf: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        unsafe { ctx().device.cmd_draw_indexed_indirect_count(cmd, buf, offset, count_buf, count_offset, max, stride) };
    }

    fn write_timestamp(cmd: vk::CommandBuffer, pool: vk::QueryPool, index: u32) {
        unsafe { ctx().device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, index) };
    }
    fn card_size() -> u64 {
        crate::gpu::vk::card_size()
    }
    fn card_room() -> u64 {
        crate::gpu::vk::card_room()
    }
    fn budget_share(div: u64, max: u64) -> u64 {
        crate::gpu::vk::budget_share(div, max)
    }
    fn system_fallback() -> bool {
        crate::gpu::vk::system_fallback()
    }
    fn system_can_take(size: u64) -> bool {
        crate::gpu::vk::system_can_take(size) && !crate::gpu::sysstock::nothing_for(size)
    }
    fn sparse_images() -> bool {
        crate::gpu::vk::sparse_images()
    }
    fn memory_lines() -> [String; 4] {
        [crate::gpu::vk::ctx_heaps(), crate::gpu::vk::gate_line() + &crate::gpu::vk::limit::line(), crate::gpu::vk::system_line(), crate::gpu::vk::mem_owners_line()]
    }
    fn note_gpu_range(buf: vk::Buffer, va: u64, size: u64, what: &dyn Fn() -> String) {
        crate::gpu::vk::note_gpu_range(buf, va, size, what)
    }
    fn note_gpu_dropped(buf: vk::Buffer) {
        crate::gpu::vk::note_gpu_dropped(buf)
    }
    fn note_gpu_freed(buf: vk::Buffer) {
        crate::gpu::vk::note_gpu_freed(buf)
    }
    fn device_budget() -> Option<(u64, u64)> {
        ctx().device_budget()
    }
    fn image_bytes() -> Option<u64> {
        crate::gpu::slab::held_bytes()
    }
    fn idle_image_bytes() -> u64 {
        crate::gpu::slab::idle_bytes()
    }
    fn image_fits(mem: &Self::ImageMemory, size: u64, texture: bool) -> bool {
        use crate::gpu::vk::limit::Class;
        mem.fits_video(size, if texture { Class::Texture } else { Class::Frame })
    }
    fn image_fits_free_room(mem: &Self::ImageMemory, size: u64) -> bool {
        mem.fits_free_room(size)
    }
    fn refusal_answered() -> bool {
        crate::gpu::slab::refusal_answered()
    }
    fn keeps_image_memory() -> bool {
        crate::gpu::slab::keeping()
    }
    fn image_memory_ahead(full: bool) {
        crate::gpu::slab::nearly_full(full)
    }
    fn image_slab(mem: &Self::ImageMemory) -> Option<u32> {
        mem.slab()
    }
    fn slab_worth_emptying() -> bool {
        crate::gpu::slab::worth_emptying()
    }
    fn empty_a_slab(movable: &std::collections::HashMap<u32, u64>) -> Option<u32> {
        crate::gpu::slab::empty_one(movable)
    }
    fn slab_stays(slab: u32) {
        crate::gpu::slab::stays(slab)
    }
    fn trim_image_memory(excess: u64) {
        crate::gpu::slab::trim_kept(excess)
    }
    fn note_promoted(n: u64) {
        crate::gpu::vk::SYSTEM_STATS[3].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    fn memory_stats() -> MemoryStats {
        use crate::gpu::vk;
        use std::sync::atomic::Ordering::Relaxed;
        MemoryStats {
            refused: vk::GATE_STATS[0].load(Relaxed),
            failed: vk::GATE_STATS[1].load(Relaxed),
            sim_failed: vk::SIM_VRAM_FAILS.load(Relaxed),
            system_bytes: vk::SYSTEM_STATS[0].load(Relaxed),
            system_peak: vk::SYSTEM_PEAK.load(Relaxed),
        }
    }
    fn shared_memory(mem: vk::DeviceMemory) -> Option<(u64, u64)> {
        // (A dma-buf chunk, else a window's memory its pieces share: `hostmem::sub_buffer`.)
        #[cfg(target_os = "linux")]
        if let Some(c) = crate::gpu::vk::hostmem::dmabuf::shared_chunk(mem) {
            return Some(c);
        }
        crate::gpu::vk::hostmem::piece_group(mem)
    }
    #[cfg(target_os = "linux")]
    fn holds_pages(mem: vk::DeviceMemory) -> bool {
        crate::gpu::vk::hostmem::dmabuf::holds_pages(mem)
    }
    #[cfg(target_os = "linux")]
    fn shared_memories(buffer: vk::Buffer, mem: vk::DeviceMemory) -> Vec<(u64, u64)> {
        use crate::gpu::vk::hostmem::dmabuf;
        dmabuf::sparse_chunks(buffer).into_iter().chain([mem]).filter_map(|m| dmabuf::shared_chunk(m).or_else(|| crate::gpu::vk::hostmem::piece_group(m))).collect()
    }
    fn host_budget() -> Option<(u64, u64)> {
        ctx().host_budget()
    }
    fn bar_room() -> Option<u64> {
        ctx().bar_room()
    }
    fn calibrate() -> Option<(u64, i64)> {
        crate::gpu::vk::try_ctx()?.calibrate()
    }
    fn image_memory_status() -> String {
        format!("{}\n{}{}", crate::gpu::slab::status(), crate::gpu::slab::holes_line().trim_end(), crate::gpu::sysstock::status())
    }
    fn labels_on() -> bool {
        crate::gpu::vk::labels_on()
    }
    fn label_begin(cmd: vk::CommandBuffer, name: &str) {
        crate::gpu::vk::label_begin(cmd, name)
    }
    fn label_end(cmd: vk::CommandBuffer) {
        crate::gpu::vk::label_end(cmd)
    }
    fn checkpoints_on() -> bool {
        crate::gpu::vk::checkpoints_on()
    }
    fn checkpoint(cmd: vk::CommandBuffer, kind: u64, value: u64) {
        crate::gpu::vk::checkpoint(cmd, kind, value)
    }
    fn checkpoint_report() -> String {
        crate::gpu::vk::checkpoint_report()
    }
    fn reset_queries(cmd: vk::CommandBuffer, pool: vk::QueryPool, first: u32, n: u32) {
        unsafe { ctx().device.cmd_reset_query_pool(cmd, pool, first, n) };
    }
    fn host_reset_queries(pool: vk::QueryPool, first: u32, n: u32) {
        unsafe { ctx().device.reset_query_pool(pool, first, n) };
    }
}

/// A translated compute program's pipeline through the pipeline store (`pcache`): its cache
/// file or binaries, the compile-crash list, quick temporary first builds (`exec::fastpipe`).
/// The Vulkan structures (bindings, push constant ranges, flags) are the ones the store's
/// fingerprints were made of before the contract existed, so stored pipelines stay valid.
fn build_compute(b: &ComputeBuild) -> Result<Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>, String> {
    spirv_admission::compute(b.spirv)?;
    use crate::gpu::exec::fastpipe;
    use crate::gpu::pcache::CreateMode;
    use std::sync::atomic::Ordering;
    let c = ctx();
    let (cache_key, program_hash, temporary) = (b.cache_key, b.program_hash, b.temporary);
    // (A pipeline whose compile crashed this driver: refused before its layouts and module are
    // made, which a refusal inside `pcache::create_with` made and leaked at every use.)
    if let Some(k) = cache_key.filter(|&k| crate::gpu::pcache::crashed_skip('c', k)) {
        return Err(format!("c{k:016x} left out: its compile crashed this graphics driver before (crashed.txt)"));
    }
    unsafe {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = b.bindings.iter().map(|x| vk::DescriptorSetLayoutBinding::default().binding(x.binding).descriptor_type(descriptor_type(x.kind)).descriptor_count(x.count).stage_flags(shader_stages(x.stages))).collect();
        // A push descriptor layout when every descriptor fits maxPushDescriptors (`tune::push_desc`).
        let n: u32 = bindings.iter().map(|x| x.descriptor_count).sum();
        let (push, flags) = if b.push_mode && n <= c.max_push { (true, vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR) } else { (false, vk::DescriptorSetLayoutCreateFlags::empty()) };
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None).map_err(|e| format!("set layout: {e}"))?;
        // (With the run-time image heap's set as set 1 where the program has it.)
        let runtime = rdna::translate::uses_runtime_set(b.spirv);
        let heap = if runtime { Some(crate::gpu::rtimages::layout().ok_or_else(|| if crate::gpu::rtimages::resident_admission_closed() { crate::gpu::rtimages::PREPARE_LEGACY } else { "run-time images are off" })?) } else { None };
        let layouts: Vec<vk::DescriptorSetLayout> = [set_layout].into_iter().chain(heap.into_iter().flatten()).collect();
        let ranges: Vec<vk::PushConstantRange> = b.push_constants.iter().map(|r| vk::PushConstantRange { stage_flags: shader_stages(r.stages), offset: r.offset, size: r.size }).collect();
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None).map_err(|e| format!("pipeline layout: {e}"))?;
        if runtime {
            crate::gpu::rtimages::note_layout(layout);
        }
        let code = crate::gpu::exec::module_code(b.spirv);
        let tm = std::time::Instant::now();
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| format!("shader module: {e}"))?;
        crate::gpu::pcache::note_module(tm.elapsed().as_nanos() as u64);
        // (A single wave left out of lockstep in subgroups of 64, `Ctx::wave64_compute`.)
        let wave64 = c.wave64_compute && rdna::translate::asks_wave_subgroups(b.spirv);
        let mut req32 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(if wave64 { 64 } else { 32 });
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) {
            stage = stage.push_next(&mut req32);
        }
        let extra = vk::PipelineCreateFlags::from_raw(crate::gpu::exec::EXTRA_PIPE_FLAGS.load(Ordering::Relaxed) as u32);
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(vk::PipelineCreateFlags::DISPATCH_BASE | crate::gpu::pstats::flags() | extra);
        // (Through the pipeline store: its cache file, or its binaries, `pcache::create_with`.)
        let compile_required = std::cell::Cell::new(false);
        let make = |via: crate::gpu::pcache::Via, mode: CreateMode| -> Result<vk::Pipeline, String> {
            let mut ci = ci;
            // (A source creation probed for the driver's cache, `CreateMode::Probe`, or the
            // store's cheaper live form first, `Via::fail_on_compile`: only from the driver's
            // own cache.)
            if via.fail_on_compile || (mode == CreateMode::Probe && via.binaries.is_none()) {
                ci.flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            if mode == CreateMode::Temporary {
                ci.flags |= vk::PipelineCreateFlags::DISABLE_OPTIMIZATION;
            }
            let mut f2 = crate::gpu::vk::pbin::creation_flags(ci.flags, via.capture);
            if via.capture || via.binaries.is_some() {
                ci = ci.push_next(&mut f2);
            }
            let bi;
            if let Some(bs) = via.binaries {
                bi = crate::gpu::vk::pbin::BinaryInfo { s_type: crate::gpu::vk::pbin::ST_BINARY_INFO, p_next: ci.p_next, binary_count: bs.len() as u32, p_binaries: bs.as_ptr() };
                ci.p_next = &bi as *const crate::gpu::vk::pbin::BinaryInfo as *const std::ffi::c_void;
            }
            // (Not for what loads stored binaries, or fails where a compile is needed: that takes
            // milliseconds, and waited for compiles of seconds.)
            let loads = via.binaries.is_some() || via.fail_on_compile || mode == CreateMode::Probe;
            let _source_trace = (!loads).then(|| crate::gpu::buildtrace::begin("native-with-gates", 'c', cache_key.unwrap_or(0), code.len()));
            let _big = if loads { None } else { Some(crate::gpu::compile::native_permit(code.len(), program_hash.or(cache_key).unwrap_or(0))?) };
            let _permit = crate::gpu::compile::driver_permit();
            let _driver_trace = (!loads).then(|| crate::gpu::buildtrace::begin("driver", 'c', cache_key.unwrap_or(0), code.len()));
            match c.device.create_compute_pipelines(via.cache, &[ci], None) {
                Ok(v) => Ok(v[0]),
                Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {
                    compile_required.set(mode == CreateMode::Probe && via.binaries.is_none());
                    Err(crate::gpu::pcache::COMPILE_REQUIRED.to_string())
                }
                Err((_, e)) => Err(format!("compute pipeline: {e}")),
            }
        };
        // (The module as the driver gets it: `module_code`'s declaration included.)
        let _crumb = crate::gpu::pcache::Crumb::set(|| format!("compute pipeline c{:016x} program={:016x}", cache_key.unwrap_or(0), program_hash.unwrap_or(0)), || vec![("cs", crate::gpu::exec::module_code(b.spirv).into_owned())]);
        let pipeline = match cache_key {
            Some(k) => {
                let code_fp = crate::gpu::pcache::translated_fingerprint(&[&code]);
                let build = |mode| {
                    let flags_for_key = if mode == CreateMode::Temporary { ci.flags | vk::PipelineCreateFlags::DISABLE_OPTIMIZATION } else { ci.flags };
                    let fp = crate::gpu::pcache::creation_fingerprint(code_fp, &bindings, &ranges, flags, flags_for_key, c.subgroup32 & vk::ShaderStageFlags::COMPUTE);
                    crate::gpu::pcache::create_with_mode('c', k, fp, mode, |via| make(via, mode))
                };
                if let Some(temporary) = temporary {
                    fastpipe::first_build(build, &compile_required, temporary)
                } else {
                    build(CreateMode::Stored)
                }
            }
            None => make(crate::gpu::pcache::Via { cache: vk::PipelineCache::null(), capture: false, binaries: None, fail_on_compile: false }, CreateMode::Stored),
        };
        c.device.destroy_shader_module(module, None);
        match pipeline {
            Ok(pipeline) => Ok(Built { pipeline, layout, set_layout, push }),
            Err(e) => {
                crate::gpu::rtimages::forget_layout(layout);
                c.device.destroy_pipeline_layout(layout, None);
                c.device.destroy_descriptor_set_layout(set_layout, None);
                Err(e)
            }
        }
    }
}

const fn stage_flag(k: StageKind) -> vk::ShaderStageFlags {
    match k {
        StageKind::Vertex => vk::ShaderStageFlags::VERTEX,
        StageKind::Mesh => vk::ShaderStageFlags::MESH_EXT,
        StageKind::Geometry => vk::ShaderStageFlags::GEOMETRY,
        StageKind::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        StageKind::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        StageKind::Fragment => vk::ShaderStageFlags::FRAGMENT,
    }
}

/// A translated draw's graphics pipeline for dynamic rendering through the pipeline store
/// (`pcache`), as exec/draw.rs built it before the contract: the same Vulkan structures, so stored
/// pipelines keep their fingerprints.
fn build_graphics(b: &GfxBuild) -> Result<Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>, String> {
    build_graphics_checked(b, #[cfg(unix)] None)
}

#[cfg(unix)]
pub(super) fn replay_graphics(b: &GfxBuild, expected: &super::gfx_replay::Contract) -> Result<(), String> {
    let built = build_graphics_checked(b, Some(expected))?;
    let device = &ctx().device;
    unsafe {
        device.destroy_pipeline(built.pipeline, None);
        crate::gpu::rtimages::forget_layout(built.layout);
        device.destroy_pipeline_layout(built.layout, None);
        device.destroy_descriptor_set_layout(built.set_layout, None);
    }
    Ok(())
}

fn build_graphics_checked(
    b: &GfxBuild,
    #[cfg(unix)] expected: Option<&super::gfx_replay::Contract>,
) -> Result<Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>, String> {
    let c = ctx();
    let hkey = b.cache_key;
    // (A pipeline whose compile crashed this driver: refused before its layouts and modules are
    // made, which a refusal inside `pcache::create_with` made and leaked at every draw.)
    if crate::gpu::pcache::crashed_skip('g', hkey) {
        return Err(format!("g{hkey:016x} left out: its compile crashed this graphics driver before (crashed.txt)"));
    }
    unsafe {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = b.bindings.iter().map(|x| vk::DescriptorSetLayoutBinding::default().binding(x.binding).descriptor_type(descriptor_type(x.kind)).descriptor_count(x.count).stage_flags(shader_stages(x.stages))).collect();
        let n: u32 = bindings.iter().map(|x| x.descriptor_count).sum();
        let (push, flags) = if b.push_mode && n <= c.max_push { (true, vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR) } else { (false, vk::DescriptorSetLayoutCreateFlags::empty()) };
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(flags).bindings(&bindings), None).map_err(|e| format!("set layout: {e}"))?;
        let runtime = b.stages.iter().any(|s| rdna::translate::uses_runtime_set(s.spirv));
        let heap = if runtime { Some(crate::gpu::rtimages::layout().ok_or_else(|| if crate::gpu::rtimages::resident_admission_closed() { crate::gpu::rtimages::PREPARE_LEGACY } else { "run-time images are off" })?) } else { None };
        let layouts: Vec<vk::DescriptorSetLayout> = [set_layout].into_iter().chain(heap.into_iter().flatten()).collect();
        let ranges: Vec<vk::PushConstantRange> = b.push_constants.iter().map(|r| vk::PushConstantRange { stage_flags: shader_stages(r.stages), offset: r.offset, size: r.size }).collect();
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None).map_err(|e| format!("pipeline layout: {e}"))?;
        if runtime {
            crate::gpu::rtimages::note_layout(layout);
        }
        let module = |code: &[u32]| {
            let t = std::time::Instant::now();
            let m = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&crate::gpu::exec::module_code(code)), None).map_err(|e| format!("shader module: {e}"));
            crate::gpu::pcache::note_module(t.elapsed().as_nanos() as u64);
            m
        };
        let mut modules: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = Vec::new();
        for st in b.stages {
            // (The translated stages under a "creating" note: a driver crash names them.)
            let g = matches!(st.kind, StageKind::Vertex | StageKind::Fragment).then(|| crate::gpu::vk::creating(|| st.name.clone()));
            let m = match module(st.spirv) {
                Ok(m) => m,
                Err(e) => {
                    for (_, m) in modules {
                        c.device.destroy_shader_module(m, None);
                    }
                    crate::gpu::rtimages::forget_layout(layout);
                    c.device.destroy_pipeline_layout(layout, None);
                    c.device.destroy_descriptor_set_layout(set_layout, None);
                    return Err(e);
                }
            };
            drop(g);
            crate::gpu::vk::name_object(m, &st.name);
            modules.push((stage_flag(st.kind), m));
        }
        // (A wave64 pixel program that reads lanes across its wave: subgroups of 64, its waves,
        // where the device gives them, `Ctx::wave64_fragment`.)
        // (A mesh stage is a compute translation (`Spec::ngg_mesh`): as compute, `Ctx::wave64_compute`.)
        let wave64: Vec<bool> = b.stages.iter().map(|st| ((c.wave64_fragment && st.kind == StageKind::Fragment) || (c.wave64_compute && st.kind == StageKind::Mesh)) && rdna::translate::asks_wave_subgroups(st.spirv)).collect();
        {
            // (The first pipelines so made, named in the log.)
            static NAMED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            for (st, _) in b.stages.iter().zip(&wave64).filter(|(_, w)| **w) {
                if NAMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                    crate::info!("Vulkan: {} runs in subgroups of 64 lanes (wave64 lane reads)", st.name);
                }
            }
        }
        let mut req: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo> = wave64.iter().map(|&w| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(if w { 64 } else { 32 })).collect();
        let stages: Vec<vk::PipelineShaderStageCreateInfo> = modules
            .iter()
            .zip(req.iter_mut())
            .map(|((s, m), r)| {
                let st = vk::PipelineShaderStageCreateInfo::default().stage(*s).module(*m).name(c"main");
                if c.wants_subgroup32(*s) { st.push_next(r) } else { st }
            })
            .collect();
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology(if b.patches { Topology::PatchList } else { b.topology_class }));
        let tsi = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(3);
        let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        // (Lines and points need fillModeNonSolid; without it, filled.)
        let polygon = match b.fill & 0xF {
            1 if crate::gpu::vk::FILL_NON_SOLID.load(std::sync::atomic::Ordering::Relaxed) => vk::PolygonMode::LINE,
            2 if crate::gpu::vk::FILL_NON_SOLID.load(std::sync::atomic::Ordering::Relaxed) => vk::PolygonMode::POINT,
            _ => vk::PolygonMode::FILL,
        };
        // (`viewport_clamp`: clamped to the viewport's range and clipped as well, through
        // VK_EXT_depth_clip_enable; `depth_clamp`: clamped instead of clipped.)
        let range_clamp = b.viewport_clamp && !b.depth_clamp && crate::gpu::vk::ctx().depth_clip_control;
        let mut clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(true);
        let mut rs = vk::PipelineRasterizationStateCreateInfo::default().depth_clamp_enable(b.depth_clamp || range_clamp).polygon_mode(polygon).line_width(1.0);
        if range_clamp {
            rs = rs.push_next(&mut clip_state);
        }
        // (`fill` bits 4-5: log2 of the samples, bit 7: shaded once a sample; `draw::ms_fill`.)
        let samples = super::vulkan::sample_count(1 << (b.fill >> 4 & 3));
        let per_sample = b.fill & 0x80 != 0 && samples != vk::SampleCountFlags::TYPE_1;
        let mut ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples).sample_shading_enable(per_sample).min_sample_shading(if per_sample { 1.0 } else { 0.0 });
        let positions = b.sample_locs.map(|p| p.vk_positions()).unwrap_or_default();
        let mut location_state = vk::PipelineSampleLocationsStateCreateInfoEXT::default();
        if let Some(p) = b.sample_locs {
            let limits = crate::gpu::vk::ctx().sample_locations.ok_or("programmed sample locations unsupported")?;
            if p.samples as u32 != samples.as_raw() || !limits.accepts(p) { return Err("programmed sample locations exceed device limits".into()); }
            location_state = location_state.sample_locations_enable(true).sample_locations_info(p.info(&positions));
            ms = ms.push_next(&mut location_state);
        }
        let ds = vk::PipelineDepthStencilStateCreateInfo::default();
        let atts: Vec<vk::PipelineColorBlendAttachmentState> = b
            .blend
            .iter()
            .map(|x| {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(x.enable)
                    .src_color_blend_factor(super::vulkan::blend_factor(x.src_color))
                    .dst_color_blend_factor(super::vulkan::blend_factor(x.dst_color))
                    .color_blend_op(super::vulkan::blend_op(x.color_op))
                    .src_alpha_blend_factor(super::vulkan::blend_factor(x.src_alpha))
                    .dst_alpha_blend_factor(super::vulkan::blend_factor(x.dst_alpha))
                    .alpha_blend_op(super::vulkan::blend_op(x.alpha_op))
                    .color_write_mask(vk::ColorComponentFlags::from_raw(x.write_mask as u32))
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let dyns = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::LINE_WIDTH,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
            vk::DynamicState::DEPTH_BOUNDS,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
        ];
        // (A mesh pipeline has no input assembly: its topology and restart are not dynamic state.)
        let mesh = b.stages.iter().any(|st| st.kind == StageKind::Mesh);
        let dyns: Vec<vk::DynamicState> = dyns.into_iter().filter(|d| !mesh || !matches!(*d, vk::DynamicState::PRIMITIVE_TOPOLOGY | vk::DynamicState::PRIMITIVE_RESTART_ENABLE)).collect();
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let vk_formats: Vec<vk::Format> = b.colors.iter().map(|&f| super::vulkan::format(f)).collect();
        let vk_depth = super::vulkan::format(b.depth);
        let mut rinfo = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&vk_formats).depth_attachment_format(vk_depth);
        if b.depth.has_stencil() {
            rinfo = rinfo.stencil_attachment_format(vk_depth);
        }
        let gpci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .tessellation_state(&tsi)
            .viewport_state(&vps)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .flags(crate::gpu::pstats::flags())
            .push_next(&mut rinfo);
        // (Through the pipeline store: its cache file, or its binaries, `pcache::create_with`.)
        let _crumb = crate::gpu::pcache::Crumb::set(b.describe, || {
            // (The modules as the driver gets them: `module_code`'s declaration included.)
            let mut v = Vec::new();
            for st in b.stages {
                match st.kind {
                    StageKind::Vertex => v.push(("vs", crate::gpu::exec::module_code(st.spirv).into_owned())),
                    StageKind::Fragment => v.push(("ps", crate::gpu::exec::module_code(st.spirv).into_owned())),
                    _ => {}
                }
            }
            v
        });
        let fp = crate::gpu::pcache::creation_fingerprint(b.code_fingerprint, &bindings, &ranges, flags, gpci.flags, c.subgroup32 & (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY | vk::ShaderStageFlags::FRAGMENT));
        #[cfg(unix)]
        let contract = || super::gfx_replay::Contract {
            sample_locs: b.sample_locs,
            fingerprint: fp,
            module_hashes: b.stages.iter().map(|s| crate::gpu::shaders::hash_words(&crate::gpu::exec::module_code(s.spirv))).collect(),
            stage_subgroups: b.stages.iter().zip(&wave64).map(|(s, &wide)| {
                if !c.wants_subgroup32(stage_flag(s.kind)) { 0 } else if wide { 64 } else { 32 }
            }).collect(),
            layout_flags: flags.as_raw(),
            create_flags: gpci.flags.as_raw(),
            color_formats: vk_formats.iter().map(|f| f.as_raw()).collect(),
            depth_stencil_formats: [vk_depth.as_raw(), if b.depth.has_stencil() { vk_depth.as_raw() } else { 0 }],
            topology: ia.topology.as_raw(),
            polygon_mode: rs.polygon_mode.as_raw(),
            depth_clamp: rs.depth_clamp_enable != 0,
            range_clamp,
            sample_count: ms.rasterization_samples.as_raw(),
            vertex_input: [vi.vertex_binding_description_count, vi.vertex_attribute_description_count],
            dynamic_states: dyns.iter().map(|state| state.as_raw()).collect(),
            blend: atts.iter().map(|a| [a.blend_enable, a.src_color_blend_factor.as_raw() as u32,
                a.dst_color_blend_factor.as_raw() as u32, a.color_blend_op.as_raw() as u32,
                a.src_alpha_blend_factor.as_raw() as u32, a.dst_alpha_blend_factor.as_raw() as u32,
                a.alpha_blend_op.as_raw() as u32, a.color_write_mask.as_raw()]).collect(),
        };
        let make = |via: crate::gpu::pcache::Via<'_>| {
            let mut gpci = gpci;
            if via.fail_on_compile {
                gpci = gpci.flags(gpci.flags | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
            }
            let mut f2 = crate::gpu::vk::pbin::creation_flags(gpci.flags, via.capture);
            if via.capture || via.binaries.is_some() {
                gpci = gpci.push_next(&mut f2);
            }
            let bi;
            if let Some(bs) = via.binaries {
                bi = crate::gpu::vk::pbin::BinaryInfo { s_type: crate::gpu::vk::pbin::ST_BINARY_INFO, p_next: gpci.p_next, binary_count: bs.len() as u32, p_binaries: bs.as_ptr() };
                gpci.p_next = &bi as *const crate::gpu::vk::pbin::BinaryInfo as *const std::ffi::c_void;
            }
            let loads = via.binaries.is_some() || via.fail_on_compile;
            let words = b.stages.iter().map(|st| st.spirv.len()).sum();
            let _source_trace = (!loads).then(|| crate::gpu::buildtrace::begin("native-with-gates", 'g', hkey, words));
            let _big = if loads { None } else { Some(crate::gpu::compile::native_permit(words, b.code_fingerprint)?) };
            let _permit = crate::gpu::compile::driver_permit();
            let _driver_trace = (!loads).then(|| crate::gpu::buildtrace::begin("driver", 'g', hkey, words));
            match c.device.create_graphics_pipelines(via.cache, &[gpci], None) {
                Ok(v) => Ok(v[0]),
                Err((_, vk::Result::PIPELINE_COMPILE_REQUIRED)) => Err(crate::gpu::pcache::COMPILE_REQUIRED.to_string()),
                Err((_, e)) => Err(format!("graphics pipeline: {e}")),
            }
        };
        let create = || crate::gpu::pcache::create_with('g', hkey, fp, make);
        #[cfg(unix)]
        let r = if let Some(expected) = expected {
            expected.require_match(hkey, &contract()).and_then(|()| create())
        } else if super::gfx_replay::enabled() {
            let source_time = std::cell::Cell::new(std::time::Duration::ZERO);
            let result = crate::gpu::pcache::create_with_source_time('g', hkey, fp, &source_time, make);
            if result.is_ok() && super::gfx_replay::qualifies(source_time.get()) {
                super::gfx_replay::capture(b, contract(), source_time.get());
            }
            result
        } else {
            create()
        };
        #[cfg(not(unix))]
        let r = create();
        for (_, m) in modules {
            c.device.destroy_shader_module(m, None);
        }
        let pipeline = match r {
            Ok(p) => p,
            Err(e) => {
                crate::gpu::rtimages::forget_layout(layout);
                c.device.destroy_pipeline_layout(layout, None);
                c.device.destroy_descriptor_set_layout(set_layout, None);
                return Err(e);
            }
        };
        let names = |k: StageKind| b.stages.iter().find(|s| s.kind == k).map(|s| s.name.clone());
        crate::gpu::pstats::report(pipeline, &format!("{} {}", names(StageKind::Vertex).unwrap_or_default(), names(StageKind::Fragment).unwrap_or_else(|| "ps 0x0".into())));
        Ok(Built { pipeline, layout, set_layout, push })
    }
}
