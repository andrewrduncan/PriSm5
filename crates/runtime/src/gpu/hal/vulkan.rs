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

    /// Makes `memory` and `images` accesses of the `src` stages visible to the `dst` stages, and
    /// changes the images' layouts.
    pub fn barrier(self, src: Stages, dst: Stages, memory: &[MemoryBarrier], images: &[ImageBarrier]) {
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

pub fn image_barrier(b: ImageBarrier) -> vk::ImageMemoryBarrier<'static> {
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
    let ci = vk::SamplerCreateInfo::default()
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
    unsafe { crate::gpu::vk::ctx().device.create_sampler(&ci, None) }.map_err(|e| format!("sampler: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
