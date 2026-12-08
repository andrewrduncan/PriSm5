//! `hal` fixed-function state and samplers on Metal.

use crate::gpu::hal::{AddressMode, BlendFactor, BlendOp, BorderColor, CompareOp, CullMode, Filter, FrontFace, SamplerDesc, StencilOp, Swizzle, Topology};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlendFactor as MB, MTLBlendOperation, MTLCompareFunction, MTLCullMode, MTLDevice, MTLGPUFamily, MTLPrimitiveType, MTLSamplerAddressMode, MTLSamplerBorderColor, MTLSamplerDescriptor,
    MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerState, MTLStencilOperation, MTLTextureSwizzle, MTLWinding,
};

/// Metal's primitive type for a topology. None: triangle fans and patch lists (fans are drawn as
/// lists; patch lists belong to the Vulkan-only tessellation route).
pub fn primitive(t: Topology) -> Option<MTLPrimitiveType> {
    Some(match t {
        Topology::PointList => MTLPrimitiveType::Point,
        Topology::LineList => MTLPrimitiveType::Line,
        Topology::LineStrip => MTLPrimitiveType::LineStrip,
        Topology::TriangleList => MTLPrimitiveType::Triangle,
        Topology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
        Topology::TriangleFan | Topology::PatchList => return None,
    })
}

pub fn blend_factor(f: BlendFactor) -> MB {
    use BlendFactor as B;
    match f {
        B::Zero => MB::Zero,
        B::One => MB::One,
        B::SrcColor => MB::SourceColor,
        B::OneMinusSrcColor => MB::OneMinusSourceColor,
        B::SrcAlpha => MB::SourceAlpha,
        B::OneMinusSrcAlpha => MB::OneMinusSourceAlpha,
        B::DstAlpha => MB::DestinationAlpha,
        B::OneMinusDstAlpha => MB::OneMinusDestinationAlpha,
        B::DstColor => MB::DestinationColor,
        B::OneMinusDstColor => MB::OneMinusDestinationColor,
        B::SrcAlphaSaturate => MB::SourceAlphaSaturated,
        B::ConstantColor => MB::BlendColor,
        B::OneMinusConstantColor => MB::OneMinusBlendColor,
        B::Src1Color => MB::Source1Color,
        B::OneMinusSrc1Color => MB::OneMinusSource1Color,
        B::Src1Alpha => MB::Source1Alpha,
        B::OneMinusSrc1Alpha => MB::OneMinusSource1Alpha,
        B::ConstantAlpha => MB::BlendAlpha,
        B::OneMinusConstantAlpha => MB::OneMinusBlendAlpha,
    }
}

pub fn blend_op(o: BlendOp) -> MTLBlendOperation {
    match o {
        BlendOp::Add => MTLBlendOperation::Add,
        BlendOp::Subtract => MTLBlendOperation::Subtract,
        BlendOp::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        BlendOp::Min => MTLBlendOperation::Min,
        BlendOp::Max => MTLBlendOperation::Max,
    }
}

pub fn compare(o: CompareOp) -> MTLCompareFunction {
    match o {
        CompareOp::Never => MTLCompareFunction::Never,
        CompareOp::Less => MTLCompareFunction::Less,
        CompareOp::Equal => MTLCompareFunction::Equal,
        CompareOp::LessOrEqual => MTLCompareFunction::LessEqual,
        CompareOp::Greater => MTLCompareFunction::Greater,
        CompareOp::NotEqual => MTLCompareFunction::NotEqual,
        CompareOp::GreaterOrEqual => MTLCompareFunction::GreaterEqual,
        CompareOp::Always => MTLCompareFunction::Always,
    }
}

pub fn stencil_op(o: StencilOp) -> MTLStencilOperation {
    match o {
        StencilOp::Keep => MTLStencilOperation::Keep,
        StencilOp::Zero => MTLStencilOperation::Zero,
        StencilOp::Replace => MTLStencilOperation::Replace,
        StencilOp::IncrementClamp => MTLStencilOperation::IncrementClamp,
        StencilOp::DecrementClamp => MTLStencilOperation::DecrementClamp,
        StencilOp::Invert => MTLStencilOperation::Invert,
        StencilOp::IncrementWrap => MTLStencilOperation::IncrementWrap,
        StencilOp::DecrementWrap => MTLStencilOperation::DecrementWrap,
    }
}

/// Metal's cull mode. None: front and back culled together, which Metal cannot express; such a
/// draw rasterizes nothing and the caller skips it.
pub fn cull(c: CullMode) -> Option<MTLCullMode> {
    match c {
        CullMode::None => Some(MTLCullMode::None),
        CullMode::Front => Some(MTLCullMode::Front),
        CullMode::Back => Some(MTLCullMode::Back),
        CullMode::FrontAndBack => None,
    }
}

/// The winding of front faces. (In window coordinates: the backend's viewport keeps Vulkan's
/// orientation, so the same winding names the same faces.)
pub fn winding(f: FrontFace) -> MTLWinding {
    match f {
        FrontFace::Clockwise => MTLWinding::Clockwise,
        FrontFace::CounterClockwise => MTLWinding::CounterClockwise,
    }
}

pub fn swizzle(s: Swizzle) -> MTLTextureSwizzle {
    match s {
        Swizzle::Zero => MTLTextureSwizzle::Zero,
        Swizzle::One => MTLTextureSwizzle::One,
        Swizzle::R => MTLTextureSwizzle::Red,
        Swizzle::G => MTLTextureSwizzle::Green,
        Swizzle::B => MTLTextureSwizzle::Blue,
        Swizzle::A => MTLTextureSwizzle::Alpha,
    }
}

pub fn address(a: AddressMode) -> MTLSamplerAddressMode {
    match a {
        AddressMode::Repeat => MTLSamplerAddressMode::Repeat,
        AddressMode::MirroredRepeat => MTLSamplerAddressMode::MirrorRepeat,
        AddressMode::ClampToEdge => MTLSamplerAddressMode::ClampToEdge,
        AddressMode::MirrorClampToEdge => MTLSamplerAddressMode::MirrorClampToEdge,
        AddressMode::ClampToBorder => MTLSamplerAddressMode::ClampToBorderColor,
    }
}

pub fn border(b: BorderColor) -> MTLSamplerBorderColor {
    match b {
        BorderColor::TransparentBlack => MTLSamplerBorderColor::TransparentBlack,
        BorderColor::OpaqueBlack => MTLSamplerBorderColor::OpaqueBlack,
        BorderColor::OpaqueWhite => MTLSamplerBorderColor::OpaqueWhite,
    }
}

/// A sampler for `d`, usable in argument buffers. The LOD bias is the sampler's own on Apple10
/// GPUs; elsewhere Metal has none, and the bias comes back for the shader to apply (second value,
/// 0 when the sampler carries it).
pub fn sampler(dev: &ProtocolObject<dyn MTLDevice>, d: &SamplerDesc) -> Result<(Retained<ProtocolObject<dyn MTLSamplerState>>, f32), String> {
    let s = MTLSamplerDescriptor::new();
    let mm = |f: Filter| if f == Filter::Linear { MTLSamplerMinMagFilter::Linear } else { MTLSamplerMinMagFilter::Nearest };
    s.setMagFilter(mm(d.mag));
    s.setMinFilter(mm(d.min));
    s.setMipFilter(if d.mip == Filter::Linear { MTLSamplerMipFilter::Linear } else { MTLSamplerMipFilter::Nearest });
    s.setSAddressMode(address(d.address[0]));
    s.setTAddressMode(address(d.address[1]));
    s.setRAddressMode(address(d.address[2]));
    s.setBorderColor(border(d.border));
    s.setLodMinClamp(d.min_lod);
    s.setLodMaxClamp(d.max_lod);
    unsafe { s.setMaxAnisotropy(d.anisotropy.map_or(1, |a| a.clamp(1.0, 16.0) as usize)) };
    if let Some(c) = d.compare {
        s.setCompareFunction(compare(c));
    }
    s.setSupportArgumentBuffers(true);
    let native_bias = dev.supportsFamily(MTLGPUFamily::Apple10);
    let shader_bias = if native_bias {
        s.setLodBias(d.lod_bias);
        0.0
    } else {
        d.lod_bias
    };
    let st = dev.newSamplerStateWithDescriptor(&s).ok_or("Metal refused the sampler")?;
    Ok((st, shader_bias))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    #[test]
    fn samplers_of_every_shape() {
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let modes = [AddressMode::Repeat, AddressMode::MirroredRepeat, AddressMode::ClampToEdge, AddressMode::MirrorClampToEdge, AddressMode::ClampToBorder];
        let borders = [BorderColor::TransparentBlack, BorderColor::OpaqueBlack, BorderColor::OpaqueWhite];
        let mut n = 0;
        for (i, &m) in modes.iter().enumerate() {
            for (j, &b) in borders.iter().enumerate() {
                let d = SamplerDesc {
                    mag: if i % 2 == 0 { Filter::Linear } else { Filter::Nearest },
                    min: Filter::Linear,
                    mip: if j == 0 { Filter::Nearest } else { Filter::Linear },
                    address: [m, modes[(i + 1) % 5], modes[(i + 2) % 5]],
                    lod_bias: -1.5,
                    min_lod: 0.25,
                    max_lod: 12.0,
                    anisotropy: (j == 2).then_some(8.0),
                    compare: (j == 1).then_some(CompareOp::LessOrEqual),
                    border: b,
                };
                let (_, shader_bias) = sampler(&dev, &d).expect("sampler");
                let apple10 = dev.supportsFamily(MTLGPUFamily::Apple10);
                assert_eq!(shader_bias, if apple10 { 0.0 } else { -1.5 });
                n += 1;
            }
        }
        assert_eq!(n, 15);
    }
}
