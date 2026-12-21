use super::*;
use crate::tiling::{self, Layout};
use rdna::analysis::{ExprEnv, Prov, Ptr};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

#[derive(Default)]
pub(super) struct Cache {
    textures: HashMap<([u32; 8], u64, u32, bool), (Texture, Option<Texture>)>,
    samplers: HashMap<([u32; 4], bool), [Sampler; 2]>,
}

struct Resolver<'a> {
    user: &'a [u32],
    code_base: u64,
    regions: &'a Regions,
}
impl Resolver<'_> {
    fn word(&self, address: u64) -> Option<u32> {
        let (base, region) = self.regions.find(address, 4)?;
        Some(unsafe {
            region
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add((address - base) as usize)
                .cast::<u32>()
                .read_unaligned()
        })
    }

    fn pointer(&self, ptr: &Ptr) -> Option<u64> {
        let user = |r: u16| self.user.get(r as usize).copied();
        match ptr {
            Ptr::User(r) => Some(u64::from(user(*r)?) | (u64::from(user(*r + 1)? & 65535) << 32)),
            Ptr::Pair(lo, hi, clear) => {
                Some(u64::from(user(*lo)? & !clear) | (u64::from(user(*hi)? & 65535) << 32))
            }
            Ptr::Mem(inner, offset) | Ptr::Base(inner, offset) => {
                let address = self.pointer(inner)?.checked_add(u64::from(*offset))?;
                let result =
                    u64::from(self.word(address)?) | (u64::from(self.word(address + 4)?) << 32);
                Some(if matches!(ptr, Ptr::Base(..)) {
                    result & 0xffff_ffff_ffff
                } else {
                    result
                })
            }
            Ptr::Pc(offset) => Some(self.code_base.wrapping_add(*offset)),
        }
    }

    fn resolve<const N: usize>(&mut self, words: &[Prov]) -> Result<[u32; N], String> {
        if words.len() != N {
            return Err("descriptor size".into());
        }
        let mut result = [0; N];
        for (dst, word) in result.iter_mut().zip(words) {
            *dst = self
                .leaf(word)
                .ok_or_else(|| format!("unsupported or unmapped descriptor provenance {word:?}"))?;
        }
        Ok(result)
    }

    fn textures(&mut self, binding: &shader_msl::ImageBinding) -> Result<Vec<[u32; 8]>, String> {
        if let Some(layout) = binding.table {
            let (base, limit) = if binding.texture.len() == 2 {
                let p = self.resolve::<2>(&binding.texture)?;
                let base = u64::from(p[0]) | (u64::from(p[1]) << 32);
                (
                    base,
                    u64::from(
                        binding
                            .table_extent
                            .ok_or("unbounded pointer descriptor table")?,
                    ),
                )
            } else {
                let v = self.resolve::<4>(&binding.texture)?;
                let base = u64::from(v[0]) | (u64::from(v[1] & 65535) << 32);
                let limit = u64::from(v[2]) * u64::from(((v[1] >> 16) & 16383).max(1));
                (base, limit)
            };
            let start = u64::from(layout.start);
            let stride = u64::from(layout.stride);
            let count = if binding.dynamic() {
                if stride < 32 {
                    return Err("invalid image descriptor stride".into());
                }
                if start + 32 > limit {
                    0
                } else {
                    1 + (limit - start - 32) / stride
                }
            } else {
                1
            };
            if count == 0 || count > binding.texture_slots() as u64 {
                return Err("image descriptor table size".into());
            }
            let mut textures = Vec::new();
            for i in 0..count {
                let offset = start + i * stride;
                if offset + 32 > limit {
                    return Err("image table entry out of bounds".into());
                }
                let mut t = [0; 8];
                for (k, word) in t.iter_mut().enumerate() {
                    *word = self
                        .word(base + offset + k as u64 * 4)
                        .ok_or("unmapped image table")?;
                }
                textures.push(t);
            }
            Ok(textures)
        } else {
            Ok(vec![self.resolve(&binding.texture)?])
        }
    }
}

impl<'a> ExprEnv<'a> for Resolver<'_> {
    fn leaf(&mut self, word: &'a Prov) -> Option<u32> {
        match word {
            Prov::User(r) => self.user.get(*r as usize).copied(),
            Prov::Const(w) => Some(*w),
            Prov::Mem(ptr, offset) => self.load(ptr, *offset),
            Prov::PtrLo(ptr, bias) => {
                Some(self.pointer(ptr)?.wrapping_add(u64::from(*bias)) as u32)
            }
            Prov::PtrHi(ptr, bias) => {
                Some((self.pointer(ptr)?.wrapping_add(u64::from(*bias)) >> 32) as u32)
            }
            Prov::Expr(expr) => expr.eval(self),
            _ => None,
        }
    }

    fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
        self.word(self.pointer(ptr)?.checked_add(u64::from(offset))? & !3)
    }
}

pub(super) fn pixel_format(id: u16) -> Result<(MTLPixelFormat, usize), String> {
    use MTLPixelFormat as P;
    Ok(match id {
        20 => (P::R32Uint, 1),
        21 => (P::R32Sint, 2),
        22 => (P::R32Float, 0),
        62 => (P::RG32Uint, 1),
        63 => (P::RG32Sint, 2),
        64 => (P::RG32Float, 0),
        72 | 75 => (P::RGBA32Uint, 1),
        73 | 76 => (P::RGBA32Sint, 2),
        74 | 77 => (P::RGBA32Float, 0),
        1 => (P::R8Unorm, 0),
        5 => (P::R8Uint, 1),
        6 => (P::R8Sint, 2),
        14 => (P::RG8Unorm, 0),
        56 => (P::RGBA8Unorm, 0),
        130 => (P::RGBA8Unorm_sRGB, 0),
        169 => (P::BC1_RGBA, 0),
        170 => (P::BC1_RGBA_sRGB, 0),
        171 => (P::BC2_RGBA, 0),
        172 => (P::BC2_RGBA_sRGB, 0),
        173 => (P::BC3_RGBA, 0),
        174 => (P::BC3_RGBA_sRGB, 0),
        175 => (P::BC4_RUnorm, 0),
        176 => (P::BC4_RSnorm, 0),
        177 => (P::BC5_RGUnorm, 0),
        178 => (P::BC5_RGSnorm, 0),
        179 => (P::BC6H_RGBUfloat, 0),
        180 => (P::BC6H_RGBFloat, 0),
        181 => (P::BC7_RGBAUnorm, 0),
        182 => (P::BC7_RGBAUnorm_sRGB, 0),
        7 => (P::R16Unorm, 0),
        23 => (P::RG16Unorm, 0),
        65 => (P::RGBA16Unorm, 0),
        13 => (P::R16Float, 0),
        29 => (P::RG16Float, 0),
        36 => (P::RG11B10Float, 0),
        71 => (P::RGBA16Float, 0),
        _ => {
            return Err(format!(
                "unsupported image format {} ({id})",
                rdna::format::gfx10(id).map_or("unknown", |f| f.name)
            ));
        }
    })
}

pub(super) struct CopyImage {
    pub(super) texture: Texture,
    pub(super) staging: Texture,
    pub(super) buffer: Buffer,
    pub(super) offset: usize,
    pub(super) layout: Layout,
    pub(super) first: usize,
    pub(super) levels: usize,
    pub(super) slices: u32,
    pub(super) base_slice: u32,
    pub(super) volume: bool,
    pub(super) compressed_extent: Option<(u32, u32)>,
    pub(super) bytes: usize,
    pub(super) alpha: u32,
    pub(super) clear: Option<[u8; 16]>,
    pub(super) written: bool,
    pub(super) initial: Vec<Vec<u8>>,
}

impl CopyImage {
    pub(super) fn transfer(&mut self, download: bool) {
        for level in 0..self.levels {
            for slice in 0..self.slices {
                let mip = &self.layout.mips[self.first + level];
                let metal_bytes = if self.bytes == 12 { 16 } else { self.bytes };
                let row = mip.width as usize * metal_bytes;
                let mut data = vec![0u8; row * mip.height as usize];
                let (texel_width, texel_height) = self.compressed_extent.map_or((mip.width, mip.height), |(w, h)| {
                    ((w >> (self.first + level)).max(1), (h >> (self.first + level)).max(1))
                });
                let region = MTLRegion {
                    origin: MTLOrigin {
                        x: 0,
                        y: 0,
                        z: if self.volume { slice as usize } else { 0 },
                    },
                    size: MTLSize {
                        width: texel_width as usize,
                        height: texel_height as usize,
                        depth: 1,
                    },
                };
                let ptr = NonNull::new(data.as_mut_ptr().cast()).unwrap();
                unsafe {
                    if download {
                        self.staging
                            .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                                ptr,
                                row,
                                row * mip.height as usize,
                                region,
                                level,
                                if self.volume { 0 } else { slice as usize },
                            );
                    }
                    if let Some(clear) = self.clear {
                        debug_assert!(!download && !self.written);
                        for texel in data.chunks_exact_mut(metal_bytes) {
                            texel.copy_from_slice(&clear[..metal_bytes]);
                        }
                    } else {
                        let offsets = self.layout.plane_offsets(self.first + level, self.base_slice + slice);
                        let guest_base = self.buffer.contents().as_ptr().cast::<u8>().add(self.offset);
                        for y in 0..mip.height as usize {
                            for (x, guest_offset) in offsets.row(y).enumerate() {
                                let guest = guest_base.add(guest_offset);
                                let packed = data
                                    .as_mut_ptr()
                                    .add(y * row + x * metal_bytes);
                                if download {
                                    // Preserve unrelated CPU/buffer writes and padding:
                                    // only a texel changed by the texture is copied back.
                                    let at = y * row + x * metal_bytes;
                                    if data[at..at + self.bytes]
                                        != self.initial[level * self.slices as usize + slice as usize]
                                            [at..at + self.bytes]
                                    {
                                        std::ptr::copy_nonoverlapping(packed, guest, self.bytes);
                                    }
                                } else {
                                    std::ptr::copy_nonoverlapping(guest, packed, self.bytes);
                                    if self.bytes == 12 {
                                        packed.add(12).cast::<u32>().write_unaligned(self.alpha);
                                    }
                                }
                            }
                        }
                    }
                    if !download {
                        self.staging
                            .replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                                region,
                                level,
                                if self.volume { 0 } else { slice as usize },
                                ptr,
                                row,
                                row * mip.height as usize,
                            );
                    }
                }
                if !download && self.written {
                    self.initial.push(data);
                }
            }
        }
    }
}

pub(super) struct Bound {
    pub table: Buffer,
    textures: Vec<(Texture, bool)>,
    _samplers: Vec<Sampler>,
    descriptors: Vec<Buffer>,
    copies: Vec<CopyImage>,
    ranges: Vec<(Range<u64>, MTLResourceID, bool, bool)>,
}
impl Bound {
    pub fn bind(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        for buffer in &self.descriptors {
            encoder.useResource_usage(ProtocolObject::from_ref(&**buffer), MTLResourceUsage::Read);
        }
        for (texture, written) in &self.textures {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&**texture),
                if *written {
                    MTLResourceUsage::Read | MTLResourceUsage::Write
                } else {
                    MTLResourceUsage::Read
                },
            );
        }
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.table), 0, shader_msl::IMAGE_BUFFER);
        }
    }
    pub fn bind_render(&self, encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, mesh: bool) {
        let stages = if mesh {
            MTLRenderStages::Mesh
        } else {
            MTLRenderStages::Fragment
        };
        for buffer in &self.descriptors {
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**buffer),
                MTLResourceUsage::Read,
                stages,
            );
        }
        for (texture, written) in &self.textures {
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**texture),
                if *written {
                    MTLResourceUsage::Read | MTLResourceUsage::Write
                } else {
                    MTLResourceUsage::Read
                },
                stages,
            );
        }
        unsafe {
            if mesh {
                encoder.setMeshBuffer_offset_atIndex(
                    Some(&self.table),
                    0,
                    shader_msl::IMAGE_BUFFER,
                );
            } else {
                encoder.setFragmentBuffer_offset_atIndex(
                    Some(&self.table),
                    0,
                    shader_msl::IMAGE_BUFFER,
                );
            }
        }
    }

    pub fn feedback_conflicts(&self, range: Range<u64>) -> bool {
        // A staged read-only view is a snapshot taken after the preceding
        // pass was written back. Direct or writable aliases still conflict.
        self.ranges.iter().any(|(r, _, written, staged)| {
            (*written || !*staged) && r.start < range.end && range.start < r.end
        })
    }

    pub fn conflicts(&self, other: &Self) -> bool {
        self.ranges.iter().any(|(a, _, aw, _)| {
            other
                .ranges
                .iter()
                .any(|(b, _, bw, _)| (*aw || *bw) && a.start < b.end && b.start < a.end)
        })
    }

    pub fn blit(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, download: bool) {
        if self.copies.is_empty() || (download && !self.copies.iter().any(|copy| copy.written)) {
            return;
        }
        let encoder = cb.blitCommandEncoder().expect("image blit encoder");
        for c in &self.copies {
            if !download || c.written {
                let (src, dst) = if download {
                    (&c.texture, &c.staging)
                } else {
                    (&c.staging, &c.texture)
                };
                unsafe {
                    encoder.copyFromTexture_toTexture(src, dst);
                }
            }
        }
        encoder.endEncoding();
    }
    pub fn download(mut self) {
        for c in &mut self.copies {
            if c.written {
                c.transfer(true);
            }
        }
    }
}

pub(super) struct ImageView {
    id: u16,
    format: MTLPixelFormat,
    class: usize,
    bytes: usize,
    compressed: bool,
    width: u32,
    height: u32,
    first: usize,
    levels: usize,
    sw: u32,
    volume: bool,
    cube: bool,
    array: bool,
    base_slice: u32,
    texture_type: MTLTextureType,
    slices: u32,
    layout: Layout,
    pub(super) address: u64,
    size: u64,
}

/// Component selection and sampling LOD are applied by MSL. They do
/// not change the Metal resource backing an otherwise identical view.
pub(super) fn texture_words(mut t: [u32; 8]) -> [u32; 8] {
    t[1] &= !(0xfff << 8);
    t[3] &= !0xfff;
    t
}

impl ImageView {
    pub(super) fn subresources(&self) -> Vec<Range<u64>> {
        if self.layout.thick() {
            return vec![self.address..self.address + self.size];
        }
        (self.base_slice..self.base_slice + self.slices).flat_map(|slice| {
            (self.first..self.first + self.levels).map(move |level| {
                let mip = &self.layout.mips[level];
                let start = self.address + u64::from(slice) * self.layout.slice_size + mip.offset;
                let bytes = if mip.tail.is_some() {
                    1u64 << self.layout.block_log2
                } else {
                    u64::from(mip.pitch) * u64::from(mip.padded_height) * self.bytes as u64
                };
                start..start + bytes
            })
        }).collect()
    }

    pub(super) fn needs_staging(&self, device: &Device, offset: u64) -> bool {
        if self.compressed || self.id == 130 || self.array || self.volume
            || self.sw != 0 || self.bytes == 12 || self.levels != 1
        {
            return true;
        }
        let alignment = device.minimumLinearTextureAlignmentForPixelFormat(self.format) as u64;
        let mip = &self.layout.mips[self.first];
        alignment == 0 || (offset + mip.offset) % alignment != 0
            || (u64::from(mip.pitch) * self.bytes as u64) % alignment != 0
    }
}

pub(super) fn image_view(
    device: &Device,
    t: [u32; 8],
    dim: u32,
    written: bool,
    sampled: bool,
) -> Result<ImageView, String> {
    let id = ((t[1] >> 20) & 511) as u16;
    let (format, class) = pixel_format(id)?;
    let guest_format = rdna::format::gfx10(id).unwrap();
    let bytes = guest_format.bytes() as usize;
    let compressed = guest_format.block;
    if compressed && (written || !device.supportsBCTextureCompression()) {
        return Err("unsupported writable BC image or device BC support".into());
    }
    if id == 130 && written { return Err("writable sRGB image".into()); }
    let width = ((t[1] >> 30) | ((t[2] & 4095) << 2)) + 1;
    let height = if matches!(dim, 0 | 4) {
        1
    } else {
        ((t[2] >> 14) & 16383) + 1
    };
    let first = ((t[3] >> 12) & 15) as usize;
    let last = ((t[3] >> 16) & 15) as usize;
    let levels = last.checked_sub(first).ok_or("invalid image mip range")? + 1;
    let max_mip = last.max(((t[5] >> 4) & 15) as usize);
    let sw = (t[3] >> 20) & 31;
    let ty = t[3] >> 28;
    let volume = dim == 2;
    let cube = dim == 3 && sampled;
    let array = matches!(dim, 3..=5);
    let depth = (t[4] & 0x1fff) + 1;
    let base_slice = (t[4] >> 16) & 0x1fff;
    let (texture_type, slices) = match (dim, ty) {
        (0, 8) | (1, 9) => (MTLTextureType::Type2D, 1),
        (5, 9) if depth == 1 && base_slice == 0 => (MTLTextureType::Type2DArray, 1),
        (2, 10) | (2, 9) => (MTLTextureType::Type3D, depth),
        (3, 11)
            if cube && depth % 6 == 0 && base_slice % 6 == 0 && depth > base_slice =>
        {
            (MTLTextureType::TypeCubeArray, depth - base_slice)
        }
        (3, 11) if cube => return Err("invalid cube array face range".into()),
        (3, 11) | (4, 12) | (5, 13) => (
            MTLTextureType::Type2DArray,
            depth
                .checked_sub(base_slice)
                .filter(|&n| n > 0)
                .ok_or("invalid image slice range")?,
        ),
        _ => {
            return Err(format!(
                "unsupported T# image type {ty} for DIM {}",
                dim
            ));
        }
    };
    if volume && (!matches!(sw, 0 | 9) || max_mip != 0 || base_slice != 0) {
        return Err("unsupported tiled or mipmapped 3D texture".into());
    }
    if !array && !volume && (depth != 1 || base_slice != 0) {
        return Err("unsupported image depth or array slice".into());
    }
    if max_mip >= (32 - width.max(height).leading_zeros()) as usize {
        return Err("invalid image mip count".into());
    }
    if compressed && volume {
        return Err("unsupported BC volume texture".into());
    }
    let layout = if volume && sw == 9 {
        if !bytes.is_power_of_two() {
            return Err("unsupported thick 3D texel format".into());
        }
        tiling::standard_volume(bytes.trailing_zeros(), width, height)
            .ok_or("unsupported thick 3D layout")?
    } else if compressed {
        let mut layout = tiling::layout(sw, bytes.trailing_zeros(), width.div_ceil(4), height.div_ceil(4), max_mip as u32 + 1)
            .ok_or("compressed image layout")?;
        for (level, mip) in layout.mips.iter_mut().enumerate() {
            mip.width = (width >> level).max(1).div_ceil(4);
            mip.height = (height >> level).max(1).div_ceil(4);
        }
        layout
    } else if bytes == 12 && sw == 0 {
        tiling::linear_96(width, height, max_mip as u32 + 1)
    } else if bytes == 12 {
        return Err(format!(
            "unsupported RGB32 gfx10 swizzle {} ({sw})",
            tiling::swizzle_name(sw)
        ));
    } else {
        tiling::layout(
            sw,
            bytes.trailing_zeros(),
            width,
            height,
            max_mip as u32 + 1,
        )
        .ok_or_else(|| {
            format!(
                "unsupported gfx10 swizzle {} ({sw})",
                tiling::swizzle_name(sw)
            )
        })?
    };
    let address = (u64::from(t[0]) << 8) | (u64::from(t[1] & 255) << 40);
    let size = layout
        .slice_size
        .checked_mul(u64::from(layout.padded_slices(base_slice + slices)))
        .ok_or("image size overflow")?;
    Ok(ImageView {
        id, format, class, bytes, compressed, width, height, first, levels, sw, volume, cube, array, base_slice, texture_type, slices, layout, address, size,
    })
}

fn texture_descriptor(
    format: MTLPixelFormat,
    width: u32,
    height: u32,
    first: usize,
    levels: usize,
) -> Retained<MTLTextureDescriptor> {
    unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format,
            (width >> first).max(1) as usize,
            (height >> first).max(1) as usize,
            levels > 1,
        )
    }
}

fn sampler_descriptor(s: [u32; 4], point_taps: bool) -> Retained<MTLSamplerDescriptor> {
    // Address and spatial filter interpretation matches the Vulkan sampler.
    // Shader MSL chooses LOD, blends mip levels and performs comparison taps.
    let address = |axis: u32| match (s[0] >> (axis * 3)) & 7u32 {
        0 => MTLSamplerAddressMode::Repeat,
        1 => MTLSamplerAddressMode::MirrorRepeat,
        2 => MTLSamplerAddressMode::ClampToEdge,
        4 | 6 => MTLSamplerAddressMode::ClampToBorderColor,
        _ => MTLSamplerAddressMode::MirrorClampToEdge,
    };
    let desc = MTLSamplerDescriptor::new();
    desc.setSAddressMode(address(0));
    desc.setTAddressMode(address(1));
    desc.setRAddressMode(address(2));
    desc.setBorderColor(match s[3] >> 30 {
        1 => MTLSamplerBorderColor::OpaqueBlack,
        2 => MTLSamplerBorderColor::OpaqueWhite,
        _ => MTLSamplerBorderColor::TransparentBlack,
    });
    desc.setMipFilter(MTLSamplerMipFilter::Nearest);
    desc.setNormalizedCoordinates(true);
    desc.setSupportArgumentBuffers(true);
    let anisotropy = ((s[0] >> 9) & 7).min(4);
    if !point_taps && (s[2] >> 22) & 3 >= 2 {
        desc.setMaxAnisotropy(1 << anisotropy);
    }
    desc
}

pub(super) fn make_samplers(
    device: &Device,
    s: [u32; 4],
    point_taps: bool,
) -> Result<[Sampler; 2], String> {
    let desc = sampler_descriptor(s, point_taps);
    let create = |shift: u32| -> Result<Sampler, String> {
        let filter = if !point_taps && (s[2] >> shift) & 1 != 0 {
            MTLSamplerMinMagFilter::Linear
        } else {
            MTLSamplerMinMagFilter::Nearest
        };
        desc.setMagFilter(filter);
        desc.setMinFilter(filter);
        device.newSamplerStateWithDescriptor(&desc).ok_or("sampler allocation".into())
    };
    Ok([create(20)?, create(22)?])
}

impl Cache {
    pub fn clear_textures(&mut self) {
        self.textures.clear();
    }

    pub fn prepare(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, code_base, true)
    }

    /// Try a descriptor set that needs no CPU image transfers. A nonempty set
    /// returning None needs a pass boundary and the normal prepare path.
    pub fn prepare_linear(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, code_base, false)
    }

    fn prepare_impl(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
        allow_private: bool,
    ) -> Result<Option<Bound>, String> {
        if bindings.is_empty() {
            return Ok(None);
        }
        let mut ids = vec![0u64; bindings.iter().map(|b| b.argument_slots()).sum()];
        let mut descriptors = Vec::new();
        let mut id_base = 0;
        let mut textures: Vec<(Texture, bool)> = Vec::new();
        let mut samplers = Vec::new();
        let mut copies: Vec<CopyImage> = Vec::new();
        let mut ranges: Vec<(Range<u64>, MTLResourceID, bool, bool)> = Vec::new();
        let mut resolver = Resolver {
            user,
            regions,
            code_base,
        };
        for binding in bindings {
            let slots = binding.texture_slots();
            let entries = resolver.textures(binding)?;
            if binding.dynamic() {
                let mut words = vec![entries.len() as u32];
                for t in &entries {
                    words.extend(t);
                }
                let buffer = unsafe {
                    device.newBufferWithBytes_length_options(
                        NonNull::new(words.as_mut_ptr().cast()).unwrap(),
                        words.len() * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                }
                .ok_or("image descriptor metadata buffer")?;
                ids[id_base + slots * 3 + 2] = buffer.gpuAddress();
                descriptors.push(buffer);
            }
            for (entry, t) in entries.into_iter().enumerate() {
                let view = image_view(device, t, binding.dim, binding.written, binding.sampler.is_some())?;
                let subresources = view.subresources();
                let (base, region) = regions.find(view.address, view.size).ok_or("unmapped image")?;
                let offset = (view.address - base) as usize;
                let needs_staging = view.needs_staging(device, offset as u64);
                let ImageView {
                    id, format, class, bytes, compressed, width, height, first, levels, volume, cube, array, base_slice, texture_type, slices, layout, ..
                } = view;
                let clear = if t[6] & (1 << 21) != 0 {
                    if !allow_private {
                        return Ok(None);
                    }
                    regions.resolve_dcc_view(t, format, base + offset as u64, &layout, binding.written)?
                } else {
                    None
                };
                let key = (texture_words(t), region.generation, binding.dim, cube);
                let (texture, staging) = if let Some(pair) = self.textures.get(&key) {
                    pair.clone()
                } else {
                    let mip = &layout.mips[first];
                    let desc = texture_descriptor(format, width, height, first, levels);
                    unsafe {
                        desc.setMipmapLevelCount(levels);
                        desc.setTextureType(texture_type);
                        desc.setDepth(if volume { slices as usize } else { 1 });
                        desc.setArrayLength(if cube {
                            slices as usize / 6
                        } else if array {
                            slices as usize
                        } else {
                            1
                        });
                    }
                    desc.setUsage(if compressed || id == 130 { MTLTextureUsage::ShaderRead } else { MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite });
                    desc.setStorageMode(MTLStorageMode::Shared);
                    let row = mip.pitch as usize * bytes;
                    let at = offset + mip.offset as usize;
                    let view = if !needs_staging {
                        region
                            .buffer
                            .newTextureWithDescriptor_offset_bytesPerRow(&desc, at, row)
                    } else {
                        None
                    };
                    let pair = if let Some(view) = view {
                        (view, None)
                    } else {
                        let staging = device
                            .newTextureWithDescriptor(&desc)
                            .ok_or("image staging allocation")?;
                        desc.setStorageMode(MTLStorageMode::Private);
                        let texture = device
                            .newTextureWithDescriptor(&desc)
                            .ok_or("private image allocation")?;
                        (texture, Some(staging))
                    };
                    self.textures.insert(key, pair.clone());
                    pair
                };
                // Descriptor extents can cover an entire mip chain even when the
                // shader accesses a single level. Test the actual selected subresources.
                let texture_id = texture.gpuResourceID();
                let private = staging.is_some();
                if private && !allow_private {
                    return Ok(None);
                }
                if ranges.iter().any(|(other, id, written, other_private)| {
                    *id != texture_id
                        && (binding.written || *written)
                        && (private || *other_private)
                        && subresources.iter().any(|range| range.start < other.end && other.start < range.end)
                }) {
                    return Err(
                        "unsupported overlapping private image views in one dispatch".into(),
                    );
                }
                ranges.extend(subresources.into_iter().map(|range| (range, texture_id, binding.written, private)));
                ids[id_base + class * slots + entry] =
                    unsafe { std::mem::transmute::<MTLResourceID, u64>(texture.gpuResourceID()) };
                if let Some(staging) = staging {
                    if let Some(copy) = copies
                        .iter_mut()
                        .find(|c| c.texture.gpuResourceID() == texture.gpuResourceID())
                    {
                        copy.written |= binding.written;
                    } else {
                        copies.push(CopyImage {
                            texture: texture.clone(),
                            staging,
                            buffer: region.buffer.clone(),
                            offset,
                            layout,
                            first,
                            levels,
                            slices,
                            base_slice,
                            volume,
                            compressed_extent: compressed.then_some((width, height)),
                            bytes,
                            alpha: if class == 0 { 1.0f32.to_bits() } else { 1 },
                            written: binding.written,
                            clear,
                            initial: Vec::new(),
                        });
                    }
                }
                if let Some((_, written)) = textures
                    .iter_mut()
                    .find(|(other, _)| other.gpuResourceID() == texture_id)
                {
                    *written |= binding.written;
                } else {
                    textures.push((texture, binding.written));
                }
                if let Some(words) = &binding.sampler {
                    if class != 0 {
                        return Err("integer image sampling".into());
                    }
                    let s = resolver.resolve::<4>(words)?;
                    if binding.point_taps && ((s[2] >> 20) & 3 > 1 || (s[2] >> 22) & 3 > 1) {
                        return Err("unsupported anisotropic point-tap sampler".into());
                    }
                    let key = (s, binding.point_taps);
                    let pair = if let Some(samplers) = self.samplers.get(&key) {
                        samplers.clone()
                    } else {
                        let pair = make_samplers(device, s, binding.point_taps)?;
                        self.samplers.insert(key, pair.clone());
                        pair
                    };
                    for (k, sampler) in pair.into_iter().enumerate() {
                        ids[id_base + 3 * slots + k] = unsafe {
                            std::mem::transmute::<MTLResourceID, u64>(sampler.gpuResourceID())
                        };
                        samplers.push(sampler);
                    }
                }
            }
            id_base += binding.argument_slots();
        }
        for copy in &mut copies {
            copy.transfer(false);
        }
        let table = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::new(ids.as_mut_ptr().cast()).unwrap(),
                ids.len() * 8,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or("image table allocation")?;
        Ok(Some(Bound {
            table,
            textures,
            _samplers: samplers,
            descriptors,
            copies,
            ranges,
        }))
    }
}

#[cfg(test)]
#[test]
fn bc4_sampler_and_dcc_snapshot_gpu_oracle() {
    use rdna::analysis::Prov::Const;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    assert!(device.supportsBCTextureCompression());
    let make_buffer = |size| {
        device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap()
    };
    let guest = make_buffer(256);
    // Two 4x4 BC4 blocks encode constant 64/255 and 192/255 respectively.
    unsafe {
        let ptr = guest.contents().as_ptr().cast::<u8>();
        ptr.write_bytes(0, 256);
        ptr.write(64);
        ptr.add(8).write(192);
    }
    let address = 0x10000u64;
    let mut regions = Regions::default();
    regions.entries.insert(address, Region { size: 256, generation: 0, buffer: guest, retire: None });
    let t = [
        (address >> 8) as u32, (175 << 20) | (3 << 30),
        1 | (3 << 14), 9 << 28, 0, 0, 0, 0,
    ];
    // Clamp to an opaque white border. The anisotropic-linear code also
    // selects a linear spatial filter when the anisotropy field is zero.
    let s = [4 | (2 << 3) | (2 << 6), 0, (3 << 20) | (3 << 22), 2 << 30];
    let binding = shader_msl::ImageBinding {
        pc: 0,
        dim: 1,
        texture: t.into_iter().map(Const).collect(),
        table: None,
        table_extent: None,
        sampler: Some(s.into_iter().map(Const).collect()),
        written: false,
        point_taps: false,
        unnormalized: false,
    };
    let images = Cache::default().prepare(&device, std::slice::from_ref(&binding), &regions, &[], 0).unwrap().unwrap();
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Images {
            texture2d<float> tex [[id(0)]];
            texture2d<uint, access::read> ut [[id(1)]];
            texture2d<int, access::read> it [[id(2)]];
            sampler mag [[id(3)]];
            sampler min [[id(4)]];
        };
        kernel void sample_bc4(constant Images& images [[buffer(5)]], device float4* out [[buffer(0)]]) {
            out[0] = images.tex.sample(images.mag, float2(0.25, 0.5), level(0));
            out[1] = images.tex.sample(images.mag, float2(0.75, 0.5), level(0));
            out[2] = images.tex.sample(images.mag, float2(0.5, 0.5), level(0));
            out[3] = images.tex.sample(images.mag, float2(-1.0, 0.5), level(0));
        }
    "#);
    let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let function = library.newFunctionWithName(&NSString::from_str("sample_bc4")).unwrap();
    let pipeline = device.newComputePipelineStateWithFunction_error(&function).unwrap();
    let output = make_buffer(64);
    let queue = device.newCommandQueue().unwrap();
    let probe = |images: &Bound| {
        let cmd = queue.commandBuffer().unwrap();
        images.blit(&cmd, false);
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        images.bind(&enc);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&output), 0, 0);
        }
        let one = MTLSize { width: 1, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        unsafe { output.contents().cast::<[[f32; 4]; 4]>().as_ptr().read() }
    };
    let got = probe(&images);
    for (rgba, expected) in got.iter().zip([64.0 / 255.0, 192.0 / 255.0, 128.0 / 255.0, 1.0]) {
        assert!((rgba[0] - expected).abs() < 0.002, "{got:?}");
    }
    assert_eq!(got[3], [1.0, 0.0, 0.0, 1.0]);
    let layout = tiling::layout(27, 2, 8, 4, 1).unwrap();
    let guest = make_buffer(layout.slice_size as usize);
    let meta = 0x31000u64;
    let metadata = make_buffer(4096);
    unsafe {
        guest.contents().cast::<u8>().as_ptr().write_bytes(0, layout.slice_size as usize);
        metadata.contents().cast::<u8>().as_ptr().write_bytes(0xc0, 4096);
    }
    regions.entries.insert(address, Region {
        size: layout.slice_size, generation: 1, buffer: guest.clone(), retire: None,
    });
    regions.entries.insert(meta, Region {
        size: 4096, generation: 2, buffer: metadata.clone(), retire: None,
    });
    let t = [
        (address >> 8) as u32, (56 << 20) | (3 << 30),
        1 | (3 << 14), (9 << 28) | (27 << 20), 0, 0,
        ((meta >> 8) as u32 & 255) << 24 | (1 << 21) | (1 << 19) | (2 << 15),
        (meta >> 16) as u32,
    ];
    let dcc_view = shader_msl::ImageBinding {
        texture: t.into_iter().map(Const).collect(),
        ..binding
    };
    let images = Cache::default().prepare(&device, &[dcc_view], &regions, &[], 0).unwrap().unwrap();
    assert_eq!(probe(&images), [[1.0; 4]; 4]);
    assert_eq!(unsafe { metadata.contents().cast::<u8>().as_ptr().read() }, 0xc0);
    assert_eq!(unsafe { guest.contents().cast::<u32>().as_ptr().read() }, 0);

}

#[cfg(test)]
#[test]
fn descriptor_alias_gpu_oracle() {
    use rdna::analysis::Prov::Const;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let layout = tiling::layout(1, 2, 2, 2, 1).unwrap();
    let guest = device.newBufferWithLength_options(layout.slice_size as usize, MTLResourceOptions::StorageModeShared).unwrap();
    unsafe { guest.contents().cast::<u32>().as_ptr().write(17) };
    let address = 0x10000u64;
    let mut regions = Regions::default();
    regions.entries.insert(address, Region {
        size: layout.slice_size, generation: 0, buffer: guest.clone(), retire: None,
    });
    let mut descriptor = [
        (address >> 8) as u32, (20 << 20) | (1 << 30),
        1 << 14, 9 << 28 | 1 << 20 | 0xfac, 0, 0, 0, 0,
    ];
    let read = shader_msl::ImageBinding {
        pc: 0, dim: 5, texture: descriptor.into_iter().map(Const).collect(),
        table: None, table_extent: None, sampler: None, written: false,
        point_taps: false, unnormalized: false,
    };
    descriptor[3] &= !0xfff;
    let write = shader_msl::ImageBinding {
        pc: 4, texture: descriptor.into_iter().map(Const).collect(), written: true,
        ..read.clone()
    };
    let images = Cache::default().prepare(&device, &[read, write], &regions, &[], 0).unwrap().unwrap();
    assert_eq!(images.copies.len(), 1);
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void image_alias(texture2d_array<uint, access::read> src [[texture(0)]],
                               texture2d_array<uint, access::write> dst [[texture(1)]]) {
            dst.write(src.read(uint2(0), 0) + 5u, uint2(1, 0), 0);
        }
    "#);
    let lib = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let f = lib.newFunctionWithName(&NSString::from_str("image_alias")).unwrap();
    let pipe = device.newComputePipelineStateWithFunction_error(&f).unwrap();
    let queue = device.newCommandQueue().unwrap();
    let cmd = queue.commandBuffer().unwrap();
    images.blit(&cmd, false);
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(&pipe);
    let texture = &images.copies[0].texture;
    unsafe {
        enc.setTexture_atIndex(Some(texture), 0);
        enc.setTexture_atIndex(Some(texture), 1);
    }
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
    enc.endEncoding();
    images.blit(&cmd, true);
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
    images.download();
    let offset = layout.offset(0, 0, 1, 0) as usize;
    assert_eq!(unsafe { guest.contents().cast::<u8>().add(offset).cast::<u32>().as_ptr().read() }, 22);
}
