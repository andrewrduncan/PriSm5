use super::*;
use crate::tiling::{self, Layout};
use rdna::analysis::{ExprEnv, Prov, Ptr};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

#[derive(Default)]
pub(super) struct Cache {
    textures: HashMap<([u32; 8], u64), (Texture, Option<Texture>)>,
    samplers: HashMap<[u32; 4], [Sampler; 2]>,
}

struct Resolver<'a> {
    user: &'a [u32],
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
            Ptr::Pc(_) => None,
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

    fn texture(&mut self, binding: &shader_msl::ImageBinding) -> Result<[u32; 8], String> {
        if let Some(layout) = binding.table {
            let v = self.resolve::<4>(&binding.texture)?;
            let base = u64::from(v[0]) | (u64::from(v[1] & 65535) << 32);
            let offset = u64::from(layout.start);
            let limit = u64::from(v[2]) * u64::from(((v[1] >> 16) & 16383).max(1));
            if offset + 32 > limit {
                return Err("image table entry out of bounds".into());
            }
            let mut t = [0; 8];
            for (k, word) in t.iter_mut().enumerate() {
                *word = self
                    .word(base + offset + k as u64 * 4)
                    .ok_or("unmapped image table")?;
            }
            Ok(t)
        } else {
            self.resolve(&binding.texture)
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
        14 => (P::RG8Unorm, 0),
        56 => (P::RGBA8Unorm, 0),
        7 => (P::R16Unorm, 0),
        23 => (P::RG16Unorm, 0),
        65 => (P::RGBA16Unorm, 0),
        13 => (P::R16Float, 0),
        29 => (P::RG16Float, 0),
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
    pub(super) bytes: usize,
    pub(super) alpha: u32,
    pub(super) written: bool,
    pub(super) initial: Vec<Vec<u8>>,
}

impl CopyImage {
    pub(super) fn transfer(&mut self, download: bool) {
        for level in 0..self.levels {
            let mip = &self.layout.mips[self.first + level];
            let metal_bytes = if self.bytes == 12 { 16 } else { self.bytes };
            let row = mip.width as usize * metal_bytes;
            let mut data = vec![0u8; row * mip.height as usize];
            let region = MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: mip.width as usize,
                    height: mip.height as usize,
                    depth: 1,
                },
            };
            let ptr = NonNull::new(data.as_mut_ptr().cast()).unwrap();
            unsafe {
                if download {
                    self.staging
                        .getBytes_bytesPerRow_fromRegion_mipmapLevel(ptr, row, region, level);
                }
                for y in 0..mip.height {
                    for x in 0..mip.width {
                        let guest = self.buffer.contents().as_ptr().cast::<u8>().add(
                            self.offset + self.layout.offset(self.first + level, 0, x, y) as usize,
                        );
                        let packed = data
                            .as_mut_ptr()
                            .add(y as usize * row + x as usize * metal_bytes);
                        if download {
                            // Preserve unrelated CPU/buffer writes and padding:
                            // only a texel changed by the texture is copied back.
                            let at = y as usize * row + x as usize * metal_bytes;
                            if data[at..at + self.bytes] != self.initial[level][at..at + self.bytes]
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
                if !download {
                    self.staging
                        .replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, level, ptr, row);
                }
            }
            if !download && self.written {
                self.initial.push(data);
            }
        }
    }
}

pub(super) struct Bound {
    pub table: Buffer,
    textures: Vec<(Texture, bool)>,
    _samplers: Vec<Sampler>,
    copies: Vec<CopyImage>,
    ranges: Vec<(Range<u64>, MTLResourceID, bool, bool)>,
}
impl Bound {
    pub fn bind(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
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

    pub fn overlaps(&self, range: Range<u64>) -> bool {
        self.ranges
            .iter()
            .any(|(r, _, _, _)| r.start < range.end && range.start < r.end)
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
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, true)
    }

    /// Try a descriptor set that needs no CPU image transfers. A nonempty set
    /// returning None needs a pass boundary and the normal prepare path.
    pub fn prepare_linear(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, false)
    }

    fn prepare_impl(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        allow_private: bool,
    ) -> Result<Option<Bound>, String> {
        if bindings.is_empty() {
            return Ok(None);
        }
        let mut ids = vec![0u64; bindings.len() * 5];
        let mut textures: Vec<(Texture, bool)> = Vec::new();
        let mut samplers = Vec::new();
        let mut copies: Vec<CopyImage> = Vec::new();
        let mut ranges: Vec<(Range<u64>, MTLResourceID, bool, bool)> = Vec::new();
        let mut resolver = Resolver { user, regions };
        for (index, binding) in bindings.iter().enumerate() {
            let t = resolver.texture(binding)?;
            let id = ((t[1] >> 20) & 511) as u16;
            let (format, class) = pixel_format(id)?;
            let bytes = rdna::format::gfx10(id).unwrap().bytes() as usize;
            let width = ((t[1] >> 30) | ((t[2] & 4095) << 2)) + 1;
            let height = ((t[2] >> 14) & 16383) + 1;
            let first = ((t[3] >> 12) & 15) as usize;
            let last = ((t[3] >> 16) & 15) as usize;
            let levels = last.checked_sub(first).ok_or("invalid image mip range")? + 1;
            let max_mip = last.max(((t[5] >> 4) & 15) as usize);
            let sw = (t[3] >> 20) & 31;
            let ty = t[3] >> 28;
            if ty != 9 {
                return Err(format!("unsupported T# image type {ty}"));
            }
            if t[4] & 0x1fff != 0 || (t[4] >> 16) & 0x1fff != 0 {
                return Err("unsupported image depth or array slice".into());
            }
            if t[6] & (1 << 21) != 0 {
                return Err("unsupported compressed image (DCC)".into());
            }
            if max_mip >= (32 - width.max(height).leading_zeros()) as usize {
                return Err("invalid image mip count".into());
            }
            let layout = if bytes == 12 && sw == 0 {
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
            let (base, region) = regions
                .find(address, layout.slice_size)
                .ok_or("unmapped image")?;
            let offset = (address - base) as usize;
            let key = (t, region.generation);
            let (texture, staging) = if let Some(pair) = self.textures.get(&key) {
                pair.clone()
            } else {
                let mip = &layout.mips[first];
                let desc = unsafe {
                    MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                        format,
                        mip.width as usize,
                        mip.height as usize,
                        levels > 1,
                    )
                };
                unsafe {
                    desc.setMipmapLevelCount(levels);
                }
                desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
                desc.setStorageMode(MTLStorageMode::Shared);
                let alignment = device.minimumLinearTextureAlignmentForPixelFormat(format);
                let row = mip.pitch as usize * bytes;
                let at = offset + mip.offset as usize;
                let view = if sw == 0
                    && bytes != 12
                    && levels == 1
                    && alignment != 0
                    && at % alignment == 0
                    && row % alignment == 0
                {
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
            let range = address..address + layout.slice_size;
            let texture_id = texture.gpuResourceID();
            let private = staging.is_some();
            if private && !allow_private {
                return Ok(None);
            }
            if ranges.iter().any(|(other, id, written, other_private)| {
                *id != texture_id
                    && (binding.written || *written)
                    && (private || *other_private)
                    && range.start < other.end
                    && other.start < range.end
            }) {
                return Err("unsupported overlapping private image views in one dispatch".into());
            }
            ranges.push((range, texture_id, binding.written, private));
            ids[index * 5 + class] =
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
                        bytes,
                        alpha: if class == 0 { 1.0f32.to_bits() } else { 1 },
                        written: binding.written,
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
                let pair = if let Some(samplers) = self.samplers.get(&s) {
                    samplers.clone()
                } else {
                    let desc = MTLSamplerDescriptor::new();
                    let mode = |bits| match bits {
                        0 => Ok(MTLSamplerAddressMode::Repeat),
                        1 => Ok(MTLSamplerAddressMode::MirrorRepeat),
                        2 | 3 => Ok(MTLSamplerAddressMode::ClampToEdge),
                        _ => Err("unsupported sampler address mode"),
                    };
                    desc.setSAddressMode(mode(s[0] & 7)?);
                    desc.setTAddressMode(mode((s[0] >> 3) & 7)?);
                    let filter = |bits| match bits {
                        0 => Ok(MTLSamplerMinMagFilter::Nearest),
                        1 => Ok(MTLSamplerMinMagFilter::Linear),
                        _ => Err("unsupported sampler filter"),
                    };
                    desc.setMipFilter(MTLSamplerMipFilter::Nearest);
                    desc.setNormalizedCoordinates(true);
                    desc.setSupportArgumentBuffers(true);
                    let create = |bits| -> Result<Sampler, String> {
                        let filter = filter(bits)?;
                        desc.setMagFilter(filter);
                        desc.setMinFilter(filter);
                        device
                            .newSamplerStateWithDescriptor(&desc)
                            .ok_or("sampler allocation".into())
                    };
                    let pair = [create((s[2] >> 20) & 3)?, create((s[2] >> 22) & 3)?];
                    self.samplers.insert(s, pair.clone());
                    pair
                };
                for (k, sampler) in pair.into_iter().enumerate() {
                    ids[index * 5 + 3 + k] = unsafe {
                        std::mem::transmute::<MTLResourceID, u64>(sampler.gpuResourceID())
                    };
                    samplers.push(sampler);
                }
            }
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
            copies,
            ranges,
        }))
    }
}
