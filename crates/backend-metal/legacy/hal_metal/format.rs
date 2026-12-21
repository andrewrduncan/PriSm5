//! `hal::Format` to `MTLPixelFormat`.
//!
//! Every format the runtime uses has a Metal format. Where Apple GPUs have no exact equivalent the
//! table substitutes one that holds at least as much and says so (`Substitute`): the backend
//! accounts for each (a swizzle for BC1 without alpha; depth formats with more precision or an
//! unused stencil plane, whose copies to and from buffers it converts).

use crate::gpu::hal::Format;
use objc2_metal::MTLPixelFormat as P;

/// How a format maps onto Metal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Substitute {
    /// The same format.
    Exact,
    /// BC1 without alpha as BC1 with alpha: sample alpha as one (view swizzle).
    AlphaOne,
    /// A depth format Apple GPUs lack (D24, D16 with stencil) in a wider one: depth32Float with
    /// stencil8. Same values for depth tests; copies to or from buffers convert.
    WiderDepth,
}

/// The Metal format of `f` (None: `UNDEFINED`).
pub fn pixel_format(f: Format) -> Option<(P, Substitute)> {
    use Format as F;
    use Substitute::*;
    Some(match f {
        F::R8_UNORM => (P::R8Unorm, Exact),
        F::R8_SNORM => (P::R8Snorm, Exact),
        F::R8_UINT => (P::R8Uint, Exact),
        F::R8_SINT => (P::R8Sint, Exact),
        F::R8_SRGB => (P::R8Unorm_sRGB, Exact),
        F::R16_UNORM => (P::R16Unorm, Exact),
        F::R16_SNORM => (P::R16Snorm, Exact),
        F::R16_UINT => (P::R16Uint, Exact),
        F::R16_SINT => (P::R16Sint, Exact),
        F::R16_SFLOAT => (P::R16Float, Exact),
        F::R8G8_UNORM => (P::RG8Unorm, Exact),
        F::R8G8_SNORM => (P::RG8Snorm, Exact),
        F::R8G8_UINT => (P::RG8Uint, Exact),
        F::R8G8_SINT => (P::RG8Sint, Exact),
        F::R8G8_SRGB => (P::RG8Unorm_sRGB, Exact),
        F::R32_UINT => (P::R32Uint, Exact),
        F::R32_SINT => (P::R32Sint, Exact),
        F::R32_SFLOAT => (P::R32Float, Exact),
        F::R16G16_UNORM => (P::RG16Unorm, Exact),
        F::R16G16_SNORM => (P::RG16Snorm, Exact),
        F::R16G16_UINT => (P::RG16Uint, Exact),
        F::R16G16_SINT => (P::RG16Sint, Exact),
        F::R16G16_SFLOAT => (P::RG16Float, Exact),
        F::B10G11R11_UFLOAT_PACK32 => (P::RG11B10Float, Exact),
        F::E5B9G9R9_UFLOAT_PACK32 => (P::RGB9E5Float, Exact),
        F::A2B10G10R10_UNORM_PACK32 => (P::RGB10A2Unorm, Exact),
        F::A2B10G10R10_UINT_PACK32 => (P::RGB10A2Uint, Exact),
        F::A2R10G10B10_UNORM_PACK32 => (P::BGR10A2Unorm, Exact),
        // (Metal's packed 16-bit names list components from the least significant bits: its
        // B5G6R5 has R at the top, Vulkan's R5G6B5; `packed_16_bit_layouts` checks each.)
        F::R5G6B5_UNORM_PACK16 => (P::B5G6R5Unorm, Exact),
        F::R4G4B4A4_UNORM_PACK16 => (P::ABGR4Unorm, Exact),
        F::R5G5B5A1_UNORM_PACK16 => (P::A1BGR5Unorm, Exact),
        F::A1R5G5B5_UNORM_PACK16 => (P::BGR5A1Unorm, Exact),
        F::R8G8B8A8_UNORM => (P::RGBA8Unorm, Exact),
        F::R8G8B8A8_SNORM => (P::RGBA8Snorm, Exact),
        F::R8G8B8A8_UINT => (P::RGBA8Uint, Exact),
        F::R8G8B8A8_SINT => (P::RGBA8Sint, Exact),
        F::R8G8B8A8_SRGB => (P::RGBA8Unorm_sRGB, Exact),
        F::B8G8R8A8_UNORM => (P::BGRA8Unorm, Exact),
        F::B8G8R8A8_SRGB => (P::BGRA8Unorm_sRGB, Exact),
        F::R32G32_UINT => (P::RG32Uint, Exact),
        F::R32G32_SINT => (P::RG32Sint, Exact),
        F::R32G32_SFLOAT => (P::RG32Float, Exact),
        F::R16G16B16A16_UNORM => (P::RGBA16Unorm, Exact),
        F::R16G16B16A16_SNORM => (P::RGBA16Snorm, Exact),
        F::R16G16B16A16_UINT => (P::RGBA16Uint, Exact),
        F::R16G16B16A16_SINT => (P::RGBA16Sint, Exact),
        F::R16G16B16A16_SFLOAT => (P::RGBA16Float, Exact),
        F::R32G32B32A32_UINT => (P::RGBA32Uint, Exact),
        F::R32G32B32A32_SINT => (P::RGBA32Sint, Exact),
        F::R32G32B32A32_SFLOAT => (P::RGBA32Float, Exact),
        F::BC1_RGB_UNORM_BLOCK => (P::BC1_RGBA, AlphaOne),
        F::BC1_RGBA_UNORM_BLOCK => (P::BC1_RGBA, Exact),
        F::BC1_RGBA_SRGB_BLOCK => (P::BC1_RGBA_sRGB, Exact),
        F::BC2_UNORM_BLOCK => (P::BC2_RGBA, Exact),
        F::BC2_SRGB_BLOCK => (P::BC2_RGBA_sRGB, Exact),
        F::BC3_UNORM_BLOCK => (P::BC3_RGBA, Exact),
        F::BC3_SRGB_BLOCK => (P::BC3_RGBA_sRGB, Exact),
        F::BC4_UNORM_BLOCK => (P::BC4_RUnorm, Exact),
        F::BC4_SNORM_BLOCK => (P::BC4_RSnorm, Exact),
        F::BC5_UNORM_BLOCK => (P::BC5_RGUnorm, Exact),
        F::BC5_SNORM_BLOCK => (P::BC5_RGSnorm, Exact),
        F::BC6H_UFLOAT_BLOCK => (P::BC6H_RGBUfloat, Exact),
        F::BC6H_SFLOAT_BLOCK => (P::BC6H_RGBFloat, Exact),
        F::BC7_UNORM_BLOCK => (P::BC7_RGBAUnorm, Exact),
        F::BC7_SRGB_BLOCK => (P::BC7_RGBAUnorm_sRGB, Exact),
        F::D16_UNORM => (P::Depth16Unorm, Exact),
        F::D32_SFLOAT => (P::Depth32Float, Exact),
        F::D32_SFLOAT_S8_UINT => (P::Depth32Float_Stencil8, Exact),
        F::S8_UINT => (P::Stencil8, Exact),
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => (P::Depth32Float_Stencil8, WiderDepth),
        F::UNDEFINED => return None,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLStorageMode, MTLTextureDescriptor, MTLTextureUsage};

    /// The packed 16-bit formats hold their fields where Vulkan's formats of the same names do
    /// (the layouts `gpu::images::img_layout` relies on): a texel with one field all ones reads
    /// one in that channel alone.
    #[test]
    fn packed_16_bit_layouts() {
        use objc2_foundation::NSString;
        use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLLibrary, MTLOrigin, MTLRegion, MTLResourceOptions, MTLSize, MTLTexture};
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(texture2d<float, access::read> t [[texture(0)]], device float4* o [[buffer(0)]]) { o[0] = t.read(uint2(0, 0)); }";
        let lib = dev.newLibraryWithSource_options_error(&NSString::from_str(src), None).expect("library");
        let ps = dev.newComputePipelineStateWithFunction_error(&lib.newFunctionWithName(&NSString::from_str("k")).expect("function")).expect("pipeline");
        let q = dev.newCommandQueue().expect("queue");
        // (format, [R, G, B, A] field masks, Vulkan's layout.)
        let cases: [(Format, [u16; 4]); 4] = [
            (Format::R5G6B5_UNORM_PACK16, [0xF800, 0x07E0, 0x001F, 0]),
            (Format::R4G4B4A4_UNORM_PACK16, [0xF000, 0x0F00, 0x00F0, 0x000F]),
            (Format::R5G5B5A1_UNORM_PACK16, [0xF800, 0x07C0, 0x003E, 0x0001]),
            (Format::A1R5G5B5_UNORM_PACK16, [0x7C00, 0x03E0, 0x001F, 0x8000]),
        ];
        for (f, masks) in cases {
            let (p, _) = pixel_format(f).unwrap();
            for (c, &m) in masks.iter().enumerate().filter(|(_, m)| **m != 0) {
                let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(p, 1, 1, false) };
                d.setUsage(MTLTextureUsage::ShaderRead);
                d.setStorageMode(MTLStorageMode::Shared);
                let t = dev.newTextureWithDescriptor(&d).expect("texture");
                let texel = m.to_le_bytes();
                let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: 1, height: 1, depth: 1 } };
                unsafe { t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, std::ptr::NonNull::new(texel.as_ptr() as *mut _).unwrap(), 2) };
                let b = dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).expect("buffer");
                let cb = q.commandBuffer().expect("command buffer");
                let e = cb.computeCommandEncoder().expect("encoder");
                e.setComputePipelineState(&ps);
                unsafe {
                    e.setTexture_atIndex(Some(&t), 0);
                    e.setBuffer_offset_atIndex(Some(&b), 0, 0);
                }
                let one = MTLSize { width: 1, height: 1, depth: 1 };
                e.dispatchThreadgroups_threadsPerThreadgroup(one, one);
                e.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                let v = unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, 4) };
                for k in 0..4 {
                    // (Alpha of a format without one reads one.)
                    let want = if k == c || (k == 3 && masks[3] == 0) { 1.0 } else { 0.0 };
                    assert_eq!(v[k], want, "{f:?} field {m:#06x}: channel {k} of {v:?}");
                }
            }
        }
    }

    /// Every named format maps (apart from UNDEFINED), and the device makes a texture of each:
    /// sampled and renderable where the format can be, depth formats as depth targets.
    #[test]
    fn every_format_makes_a_texture() {
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let mut made = 0;
        for f in Format::ALL {
            let Some((p, _)) = pixel_format(*f) else {
                // (No 64-bit one-channel pixel format on Metal.)
                assert!(matches!(*f, Format::UNDEFINED | Format::R64_UINT | Format::R64_SINT), "{f:?}");
                continue;
            };
            let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(p, 8, 8, false) };
            let usage = if f.is_depth() {
                MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead
            } else if f.is_compressed() || *f == Format::E5B9G9R9_UFLOAT_PACK32 {
                MTLTextureUsage::ShaderRead
            } else {
                MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead
            };
            d.setUsage(usage);
            d.setStorageMode(MTLStorageMode::Private);
            assert!(dev.newTextureWithDescriptor(&d).is_some(), "{f:?} as {p:?}");
            made += 1;
        }
        assert_eq!(made, Format::ALL.len() - 3);
    }
}
