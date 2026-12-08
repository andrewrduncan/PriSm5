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
        F::B5G6R5_UNORM_PACK16 => (P::B5G6R5Unorm, Exact),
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

    /// Every named format maps (apart from UNDEFINED), and the device makes a texture of each:
    /// sampled and renderable where the format can be, depth formats as depth targets.
    #[test]
    fn every_format_makes_a_texture() {
        let dev = MTLCreateSystemDefaultDevice().expect("a Metal device");
        let mut made = 0;
        for f in Format::ALL {
            let Some((p, _)) = pixel_format(*f) else {
                assert_eq!(*f, Format::UNDEFINED);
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
        assert_eq!(made, Format::ALL.len() - 1);
    }
}
