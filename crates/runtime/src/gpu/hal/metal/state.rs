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
    s.setMaxAnisotropy(d.anisotropy.map_or(1, |a| a.clamp(1.0, 16.0) as usize));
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

    /// A depth-compare sampler made here compares as Vulkan does (reference OP texel): a D16
    /// texel of 0.5 with GreaterEqual passes for a reference of 0.6 and fails for 0.4, by
    /// sample_compare and gather_compare, through a depth2d and through a texture2d cast to one
    /// (spirv-cross's `spvDepthCast` for images declared without depth).
    #[test]
    fn compare_samplers_compare_reference_to_texel() {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLBlitCommandEncoder, MTLResource, MTLTexture, MTLSamplerState, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLLibrary, MTLOrigin, MTLPixelFormat, MTLResourceOptions, MTLSize, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let src = r#"#include <metal_stdlib>
using namespace metal;
kernel void k(depth2d<float> d [[texture(0)]], texture2d<float> c [[texture(1)]], sampler s [[sampler(0)]], device float* o [[buffer(0)]], constant float& r [[buffer(1)]]) {
    float2 uv = float2(0.5, 0.5);
    o[0] = d.sample_compare(s, uv, r, level(0));
    o[1] = d.gather_compare(s, uv, r).x;
    o[2] = reinterpret_cast<thread const depth2d<float>&>(c).gather_compare(s, uv, r, int2(1, -1)).y;
}"#;
        let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src), None).expect("library");
        let ps = dev.newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("k")).expect("function")).expect("pipeline");
        let q = dev.newCommandQueue().expect("queue");
        let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::Depth16Unorm, 8, 8, false) };
        td.setUsage(MTLTextureUsage::ShaderRead);
        td.setStorageMode(MTLStorageMode::Private);
        let t = dev.newTextureWithDescriptor(&td).expect("texture");
        let half: Vec<u8> = std::iter::repeat(0x8000u16.to_le_bytes()).take(64).flatten().collect();
        let src_buf = unsafe { dev.newBufferWithBytes_length_options(std::ptr::NonNull::new(half.as_ptr() as *mut _).unwrap(), half.len(), MTLResourceOptions::StorageModeShared) }.expect("buffer");
        let cb = q.commandBuffer().expect("command buffer");
        let bl = cb.blitCommandEncoder().expect("blit");
        unsafe {
            bl.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&src_buf, 0, 16, 128, MTLSize { width: 8, height: 8, depth: 1 }, &t, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 });
        }
        bl.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let d = SamplerDesc {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: [AddressMode::ClampToEdge; 3],
            lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 15.0,
            anisotropy: None,
            compare: Some(CompareOp::GreaterOrEqual),
            border: BorderColor::TransparentBlack,
        };
        let (smp, _) = sampler(&dev, &d).expect("sampler");
        for (r, want) in [(0.6f32, 1.0f32), (0.4, 0.0)] {
            let out = dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).expect("buffer");
            let cb = q.commandBuffer().expect("command buffer");
            let e = cb.computeCommandEncoder().expect("encoder");
            e.setComputePipelineState(&ps);
            unsafe {
                e.setTexture_atIndex(Some(&t), 0);
                e.setTexture_atIndex(Some(&t), 1);
                e.setSamplerState_atIndex(Some(&smp), 0);
                e.setBuffer_offset_atIndex(Some(&out), 0, 0);
                e.setBytes_length_atIndex(std::ptr::NonNull::new(&r as *const f32 as *mut _).unwrap(), 4, 1);
            }
            let one = MTLSize { width: 1, height: 1, depth: 1 };
            e.dispatchThreadgroups_threadsPerThreadgroup(one, one);
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            let v = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, 3) };
            assert_eq!(v, [want; 3], "reference {r} against texel 0.5 with GreaterEqual: [sample, gather, cast gather]");
        }
        // The same through an argument buffer holding the texture's and the sampler's resource
        // IDs, as the translated shaders get them.
        let src2 = r#"#include <metal_stdlib>
using namespace metal;
struct Set { texture2d<float> c [[id(0)]]; sampler s [[id(1)]]; };
kernel void k(constant Set& set [[buffer(2)]], device float* o [[buffer(0)]], constant float& r [[buffer(1)]]) {
    float2 uv = float2(0.5, 0.5);
    texture2d<float> c = set.c;
    o[0] = reinterpret_cast<thread const depth2d<float>&>(c).sample_compare(set.s, uv, r, level(0));
    o[1] = reinterpret_cast<thread const depth2d<float>&>(c).gather_compare(set.s, uv, r).x;
    o[2] = reinterpret_cast<thread const depth2d<float>&>(c).gather_compare(set.s, uv, r, int2(1, -1)).y;
}"#;
        let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src2), None).expect("library");
        let ps = dev.newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("k")).expect("function")).expect("pipeline");
        let ab = dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).expect("buffer");
        unsafe {
            let p = ab.contents().as_ptr() as *mut u64;
            p.write(std::mem::transmute::<_, u64>(t.gpuResourceID()));
            p.add(1).write(std::mem::transmute::<_, u64>(smp.gpuResourceID()));
        }
        for (r, want) in [(0.6f32, 1.0f32), (0.4, 0.0)] {
            let out = dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).expect("buffer");
            let cb = q.commandBuffer().expect("command buffer");
            let e = cb.computeCommandEncoder().expect("encoder");
            e.setComputePipelineState(&ps);
            unsafe {
                e.setBuffer_offset_atIndex(Some(&ab), 0, 2);
                e.useResource_usage(objc2::runtime::ProtocolObject::from_ref(&*t), objc2_metal::MTLResourceUsage::Read);
                e.setBuffer_offset_atIndex(Some(&out), 0, 0);
                e.setBytes_length_atIndex(std::ptr::NonNull::new(&r as *const f32 as *mut _).unwrap(), 4, 1);
            }
            let one = MTLSize { width: 1, height: 1, depth: 1 };
            e.dispatchThreadgroups_threadsPerThreadgroup(one, one);
            e.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            let v = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, 3) };
            assert_eq!(v, [want; 3], "argument buffer: reference {r} against texel 0.5 with GreaterEqual: [sample, gather, offset gather]");
        }
    }
}
