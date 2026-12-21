//! Guest fast-clear expansion for uncompressed Metal backing.
use super::*;
use crate::tiling::Layout;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Dcc {
    pub data: u64,
    pub meta: u64,
    pub width: u32,
    pub height: u32,
    pub format: MTLPixelFormat,
    pub bytes: u32,
    pub pipe_aligned: bool,
    pub clear: [u32; 2],
}

impl Dcc {
    fn from_view(t: [u32; 8], format: MTLPixelFormat) -> Result<Self, String> {
        let (address, meta) = dcc_view_addresses(t)?;
        let width = ((t[1] >> 30) | ((t[2] & 4095) << 2)) + 1;
        let height = ((t[2] >> 14) & 16383) + 1;
        let bytes = rdna::format::gfx10(((t[1] >> 20) & 511) as u16)
            .filter(|f| !f.block && f.bytes().is_power_of_two())
            .ok_or("unsupported DCC image format")?
            .bytes();
        let pipe_aligned = t[6] >> 19 & 1 != 0;
        Ok(Self {
            data: address,
            meta,
            width,
            height,
            format,
            bytes,
            pipe_aligned,
            clear: [0; 2],
        })
    }

    /// Same single-sample SW_64KB_R_X class as the runtime's gfx10
    /// dcc_layout_from_color_regs. There is no verified guest GB_ADDR_CONFIG,
    /// so require the extent to agree across all compatible configurations.
    #[cfg(test)]
    fn extent(self) -> Result<u64, String> {
        let (min, max) = self.extents()?;
        if min != max {
            return Err("DCC metadata extent ambiguous".into());
        }
        Ok(min)
    }

    fn valid_extent(self, size: u64) -> bool {
        self.candidates().any(|candidate| candidate == size)
    }

    fn extents(self) -> Result<(u64, u64), String> {
        extent_bounds(self.candidates()).ok_or_else(|| "DCC metadata alignment".into())
    }

    fn candidates(self) -> impl Iterator<Item = u64> {
        self.blocks().map(move |(size, width, height)| {
            u64::from(self.width.div_ceil(width)) * u64::from(self.height.div_ceil(height)) * size
        })
    }

    fn blocks(self) -> impl Iterator<Item = (u64, u32, u32)> {
        let pixels = 8 - self.bytes.trailing_zeros();
        metadata_blocks(self.meta, pixels, move |pipes, interleave| {
            if !self.pipe_aligned {
                12
            } else if pipes < 4 {
                (interleave + pipes).max(12)
            } else {
                (6 + pipes.saturating_sub(pixels) + pipes).max(interleave + pipes)
            }
        })
    }

    fn chain_extents(self, layout: &Layout) -> impl Iterator<Item = u64> + '_ {
        // Addrlib gives the tail one shared metadata block. The other mips
        // each contribute their aligned mip footprint.
        let first_tail = layout.mips.iter().position(|mip| mip.tail.is_some())
            .unwrap_or(layout.mips.len());
        self.blocks().map(move |(size, width, height)| {
            let blocks: u64 = (0..first_tail).map(|level| {
                let divisor = 1 << level;
                let w = self.width.div_ceil(divisor).div_ceil(width);
                let h = self.height.div_ceil(divisor).div_ceil(height);
                u64::from(w) * u64::from(h)
            }).sum();
            size * (blocks + u64::from(first_tail < layout.mips.len()))
        })
    }

    pub fn resolve(
        self,
        regions: &Regions,
        layout: &Layout,
        register_clear: bool,
    ) -> Result<(), String> {
        let candidates = || self.chain_extents(layout);
        let (min, max) = if layout.mips.len() == 1 {
            self.extents()?
        } else {
            extent_bounds(candidates()).ok_or("DCC metadata alignment")?
        };
        let observed = regions.observed_fill(self.meta).filter(|&(size, value)| {
            (if layout.mips.len() == 1 { self.valid_extent(size) } else { candidates().any(|n| n == size) }) && value == u32::from_le_bytes([value as u8; 4])
        });
        let size = observed.map_or(max, |(size, _)| size);
        let (meta, code) = self.inspect(regions, layout, size)?;
        if code == 0xff {
            return Ok(());
        }
        if min != max && observed.is_none_or(|(_, value)| value as u8 != code) {
            return Err("DCC metadata extent ambiguous".into());
        }
        if matches!(code, 0x10 | 0x20) && !register_clear {
            return Err("DCC image clear registers unavailable".into());
        }
        let texel = self.clear_texel(code)?;
        write_levels(regions, self.data, layout, &texel[..self.bytes as usize], layout.mips.len())?;
        // The payload is now authoritative. Restoring an expanded state
        // also distinguishes a subsequent fill of the same clear code.
        unsafe { meta.as_ptr().write_bytes(0xff, size as usize) };
        Ok(())
    }

    fn inspect(
        self,
        regions: &Regions,
        layout: &Layout,
        size: u64,
    ) -> Result<(NonNull<u8>, u8), String> {
        if overlaps(self.data, layout.slice_size, self.meta, size) {
            return Err("DCC metadata overlaps texels".into());
        }
        let meta = mapped_bytes(regions, self.meta, size).ok_or("unmapped DCC metadata")?;
        let code = unsafe { meta.as_ptr().read() };
        if !uniform_metadata(meta, size, [code; 8]) {
            return Err("nonuniform DCC metadata".into());
        }
        Ok((meta, code))
    }

    fn clear_texel(self, code: u8) -> Result<[u8; 16], String> {
        use MTLPixelFormat as P;
        let rgb = code & 0x80 != 0;
        let alpha = code & 0x40 != 0;
        let mut texel = [0; 16];
        match code {
            0 => {}
            0x10 | 0x20 if self.bytes <= 8 => {
                texel[..4].copy_from_slice(&self.clear[0].to_le_bytes());
                texel[4..8].copy_from_slice(&self.clear[1].to_le_bytes());
            }
            0x40 | 0x80 | 0xc0 => {
                let write = |dst: &mut [u8], one: &[u8], color_channels: usize| {
                    for (i, component) in dst.chunks_exact_mut(one.len()).enumerate() {
                        if if i < color_channels { rgb } else { alpha } {
                            component.copy_from_slice(one);
                        }
                    }
                };
                let dst = &mut texel[..self.bytes as usize];
                match self.format {
                    P::R8Unorm | P::RG8Unorm => write(dst, &[255], 2),
                    P::RGBA8Unorm | P::BGRA8Unorm | P::RGBA8Unorm_sRGB | P::BGRA8Unorm_sRGB => write(dst, &[255], 3),
                    P::R16Unorm | P::RG16Unorm | P::RGBA16Unorm => write(dst, &[255; 2], 3),
                    P::R16Float | P::RG16Float | P::RGBA16Float => write(dst, &[0, 0x3c], 3),
                    P::R32Float | P::RG32Float | P::RGBA32Float => {
                        write(dst, &1f32.to_le_bytes(), 3)
                    }
                    P::RGB10A2Unorm => dst.copy_from_slice(
                        &(u32::from(rgb) * 0x3fff_ffff | u32::from(alpha) * 0xc000_0000)
                            .to_le_bytes(),
                    ),
                    P::RG11B10Float => dst.copy_from_slice(
                        &(u32::from(rgb) * (0x3c0 | 0x3c0 << 11 | 0x1e0 << 22)).to_le_bytes(),
                    ),
                    _ => return Err("DCC constant clear format".into()),
                }
            }
            _ => return Err("unsupported DCC clear code".into()),
        }
        Ok(texel)
    }
}

fn metadata_blocks(
    address: u64,
    pixels_log2: u32,
    block_log2: impl Fn(u32, u32) -> u32,
) -> impl Iterator<Item = (u64, u32, u32)> {
    (0..28).filter_map(move |candidate| {
        let log = block_log2(candidate / 4, 8 + candidate % 4);
        let block = 1u64 << log;
        let bits = log + pixels_log2;
        (address % block == 0).then_some((block, 1 << bits.div_ceil(2), 1 << (bits / 2)))
    })
}

fn extent_bounds(mut extents: impl Iterator<Item = u64>) -> Option<(u64, u64)> {
    let first = extents.next()?;
    Some(extents.fold((first, first), |(min, max), bytes| {
        (min.min(bytes), max.max(bytes))
    }))
}

fn mapped_bytes(regions: &Regions, address: u64, size: u64) -> Option<NonNull<u8>> {
    let (base, region) = regions.find(address, size)?;
    Some(unsafe {
        region
            .buffer
            .contents()
            .cast::<u8>()
            .add((address - base) as usize)
    })
}

fn overlaps(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
}

fn uniform_metadata(ptr: NonNull<u8>, size: u64, pattern: [u8; 8]) -> bool {
    unsafe { std::slice::from_raw_parts(ptr.as_ptr(), size as usize) }
        .chunks_exact(8)
        .all(|bytes| bytes == pattern)
}

fn note_clear(regions: &Regions, range: Range<u64>, address: u64, level: usize, slice: u32, value: &[u8]) {
    let mut texel = [0; 16];
    texel[..value.len()].copy_from_slice(value);
    regions.image_clears.borrow_mut().push(image::ClearedPlane { range, address, level, slice, texel });
}

fn write_levels(
    regions: &Regions,
    address: u64,
    layout: &Layout,
    texel: &[u8],
    levels: usize,
) -> Result<(), String> {
    let ptr = mapped_bytes(regions, address, layout.slice_size).ok_or("unmapped clear destination")?;
    for level in 0..levels {
        write_plane_texels(ptr, 0, layout, level, 0, texel);
        note_clear(regions, image::plane_range(layout, address, texel.len(), level, 0), address, level, 0, texel);
    }
    Ok(())
}

fn write_plane_texels(ptr: NonNull<u8>, base: u64, layout: &Layout, mip: usize, slice: u32, texel: &[u8]) {
    let offsets = layout.plane_offsets(mip, slice);
    for y in 0..layout.mips[mip].height as usize {
        for offset in offsets.row(y) {
            unsafe { std::ptr::copy_nonoverlapping(texel.as_ptr(), ptr.as_ptr().add(offset - base as usize), texel.len()); }
        }
    }
}

pub(super) fn dcc_view_addresses(t: [u32; 8]) -> Result<(u64, u64), &'static str> {
    let address = (u64::from(t[0]) << 8) | (u64::from(t[1] & 255) << 40);
    let meta = (u64::from(t[6] >> 24) << 8) | (u64::from(t[7]) << 16);
    if address == 0 || meta == 0 || address % 65536 != 0 {
        return Err("unaligned or missing DCC image address");
    }
    if ((t[3] >> 20) & 31) != 27 || t[3] >> 28 != 9 {
        return Err("unsupported DCC image type or swizzle");
    }
    if t[4] & 0x1fff_1fff != 0 {
        return Err("unsupported array DCC image");
    }
    if (t[6] >> 15) & 3 != 2 {
        return Err("unsupported DCC image compressed block size");
    }
    Ok((address, meta))
}

pub(super) struct DccBinding {
    pub dcc: Dcc,
    pub generations: [u64; 2],
    extent: u64,
    levels: usize,
}

impl Regions {
    pub(super) fn resolve_dcc(&mut self, dcc: Dcc, layout: &Layout) -> Result<(), String> {
        let extent = if layout.mips.len() == 1 {
            dcc.extents()?.1
        } else {
            extent_bounds(dcc.chain_extents(layout)).ok_or("DCC metadata alignment")?.1
        };
        let (_, data) = self
            .find(dcc.data, layout.slice_size)
            .ok_or("unmapped DCC texels")?;
        let (_, meta) = self.find(dcc.meta, 4).ok_or("unmapped DCC metadata")?;
        let generations = [data.generation, meta.generation];
        // The latest attachment binding claims its metadata. Previous T#
        // aliases must establish a new binding before reusing these bytes.
        self.dcc.retain(|&base, old| {
            base == dcc.data || !overlaps(dcc.meta, extent, old.dcc.meta, old.extent)
        });
        self.dcc.insert(dcc.data, DccBinding { dcc, generations, extent, levels: layout.mips.len() });
        dcc.resolve(self, layout, true)
    }

    /// A split mapping can use the ordinary layout transfer when its
    /// metadata proves that every texel is already expanded.
    pub(super) fn fragmented_dcc_is_expanded(
        &self,
        t: [u32; 8],
        format: MTLPixelFormat,
        layout: &Layout,
    ) -> bool {
        let Ok(dcc) = Dcc::from_view(t, format) else { return false };
        let extent = if layout.mips.len() == 1 {
            dcc.extents().ok()
        } else {
            extent_bounds(dcc.chain_extents(layout))
        };
        extent.is_some_and(|(_, maximum)| {
            dcc.inspect(self, layout, maximum).is_ok_and(|(_, code)| code == 0xff)
        })
    }

    pub(super) fn resolve_dcc_view(
        &self,
        t: [u32; 8],
        format: MTLPixelFormat,
        layout: &Layout,
        written: bool,
    ) -> Result<Option<[u8; 16]>, String> {
        let dcc = Dcc::from_view(t, format)?;
        let Dcc { data: address, meta, width, height, bytes, pipe_aligned, .. } = dcc;
        let has_attachment_history = self.dcc_attachment_history.get(&address).is_some_and(|&generation| {
            self.find(address, layout.slice_size)
                .is_some_and(|(_, region)| region.generation == generation)
        });
        // A shader-only image starts from its guest payload. A tracked metadata
        // fill or an attachment binding still takes precedence over that upload.
        let guest_backed = !has_attachment_history && self.observed_fill(meta).is_none();
        let mut conflicts_with_binding = false;
        if let Some(binding) = self.dcc.get(&address) {
            let bound = binding.dcc;
            let current = self.find(address, layout.slice_size).zip(self.find(bound.meta, 4))
                .is_some_and(|((_, data), (_, metadata))| binding.generations == [data.generation, metadata.generation]);
            if current {
                // The binding supplies the compression and clear format.
                // Materialize raw bytes before a same-sized alias reinterprets them.
                let matching = meta == bound.meta && bytes == bound.bytes
                    && width == bound.width && height == bound.height
                    && pipe_aligned == bound.pipe_aligned && binding.levels == layout.mips.len();
                if matching {
                    return bound.resolve(self, layout, true).map(|()| None).or_else(|reason| {
                        if guest_backed && matches!(reason.as_str(), "unmapped DCC metadata" | "nonuniform DCC metadata") {
                            Ok(None)
                        } else {
                            Err(reason)
                        }
                    });
                }
                let extent = if layout.mips.len() == 1 {
                    dcc.extents()?.1
                } else {
                    extent_bounds(dcc.chain_extents(layout)).ok_or("DCC metadata alignment")?.1
                };
                conflicts_with_binding = overlaps(meta, extent, bound.meta, binding.extent);
            }
        }
        if layout.mips.len() > 1 {
            if conflicts_with_binding {
                return Err("DCC image differs from its color binding".into());
            }
            return self.resolve_dcc_chain(dcc, layout, written, guest_backed);
        }
        // As with Vulkan's claim_cleared, an image can first be used as a T#
        // after a full metadata fill with an inline clear code.
        if !conflicts_with_binding && self
            .observed_fill(meta)
            .is_some_and(|(size, _)| dcc.valid_extent(size))
        {
            return dcc.resolve(self, layout, false).map(|()| None);
        }
        let (min, max) = dcc.extents()?;
        match dcc.inspect(self, layout, max) {
            Ok((_, 0xff)) => Ok(None),
            // An unbound image with a uniform inline code can be sampled
            // without claiming the metadata or modifying guest memory.
            Ok((_, code @ (0 | 0x40 | 0x80 | 0xc0))) if !written => dcc.clear_texel(code).map(Some),
            // A storage view can materialize an inline clear when its
            // metadata extent is known and no other attachment owns it.
            Ok((_, 0 | 0x40 | 0x80 | 0xc0))
                if min == max && !conflicts_with_binding && !self.dcc.values().any(|other| {
                    other.dcc.data != address && overlaps(meta, max, other.dcc.meta, other.extent)
                }) =>
            {
                dcc.resolve(self, layout, false).map(|()| None)
            }
            Ok((_, 0x10 | 0x20)) => Err("DCC image clear registers unavailable".into()),
            _ if conflicts_with_binding => Err("DCC image differs from its color binding".into()),
            Err(reason) if guest_backed && matches!(reason.as_str(), "unmapped DCC metadata" | "nonuniform DCC metadata") => Ok(None),
            _ => Err("DCC image without a color binding or full fill".into()),
        }
    }
    fn resolve_dcc_chain(
        &self,
        dcc: Dcc,
        layout: &Layout,
        written: bool,
        guest_backed: bool,
    ) -> Result<Option<[u8; 16]>, String> {
        let (minimum, maximum) = extent_bounds(dcc.chain_extents(layout)).ok_or("DCC metadata alignment")?;
        let witness = self.observed_fill(dcc.meta).filter(|&(size, value)| {
            value == u32::from_le_bytes([value as u8; 4])
                && dcc.chain_extents(layout).any(|candidate| candidate == size)
        });
        let size = witness.map_or(maximum, |(size, _)| size);
        let (meta, code) = match dcc.inspect(self, layout, size) {
            Ok(state) => state,
            Err(reason) if guest_backed && matches!(reason.as_str(), "unmapped DCC metadata" | "nonuniform DCC metadata") => return Ok(None),
            Err(reason) => return Err(format!("mipmapped {reason}")),
        };
        if code == 0xff {
            return Ok(None);
        }
        if matches!(code, 0x10 | 0x20) {
            return Err("mipmapped DCC clear registers unavailable".into());
        }
        let texel = dcc.clear_texel(code)?;
        if !written {
            return Ok(Some(texel));
        }
        // A unique extent and the uniform bytes observed above are enough
        // to define the clear, even if its producer was not a tracked fill.
        if (minimum != maximum && witness.is_none_or(|(_, value)| value as u8 != code))
            || self.dcc.values().any(|other| overlaps(dcc.meta, size, other.dcc.meta, other.extent))
        {
            return Err("mipmapped DCC storage clear lacks a full fill".into());
        }
        write_levels(self, dcc.data, layout, &texel[..dcc.bytes as usize], layout.mips.len())?;
        unsafe { meta.as_ptr().write_bytes(0xff, size as usize); }
        Ok(None)
    }

}

#[cfg(test)]
#[test]
fn mipmapped_dcc_clear_and_expanded_payload() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let dcc = Dcc {
        data: 0x10000,
        meta: 0x71000,
        width: 256,
        height: 128,
        format: MTLPixelFormat::RGBA8Unorm,
        bytes: 4,
        pipe_aligned: false,
        clear: [0; 2],
    };
    let layout = crate::tiling::layout(27, 2, dcc.width, dcc.height, 4).unwrap();
    assert!(layout.mips[0].tail.is_none());
    assert!(layout.mips.last().unwrap().tail.is_some());
    let extent = extent_bounds(dcc.chain_extents(&layout)).unwrap();
    assert_eq!(extent, (12288, 12288));
    let buffer = |size| device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap();
    let data = buffer(layout.slice_size as usize);
    let meta = buffer(extent.0 as usize + 8);
    let mut regions = Regions::default();
    regions.entries.insert(dcc.data, Region {
        size: layout.slice_size, generation: 1, buffer: data.clone(), retire: None,
    });
    regions.entries.insert(dcc.meta, Region {
        size: extent.0 + 8, generation: 2, buffer: meta.clone(), retire: None,
    });
    // The clear was written without a tracked command-processor fill.
    unsafe {
        meta.contents().cast::<u8>().as_ptr().write_bytes(0xc0, extent.0 as usize);
        meta.contents().cast::<u8>().as_ptr().add(extent.0 as usize).write_bytes(0x5a, 8);
    }
    let t = [
        (dcc.data >> 8) as u32, (56 << 20) | (3 << 30),
        63 | (127 << 14), (9 << 28) | (27 << 20), 0, 0,
        (((dcc.meta >> 8) & 255) as u32) << 24 | (1 << 21) | (2 << 15), (dcc.meta >> 16) as u32,
    ];
    assert!(!regions.fragmented_dcc_is_expanded(t, dcc.format, &layout));
    assert_eq!(regions.resolve_dcc_chain(dcc, &layout, false, false).unwrap().unwrap()[..4], [255; 4]);
    assert_eq!(unsafe { meta.contents().cast::<u8>().as_ptr().read() }, 0xc0);
    assert_eq!(regions.resolve_dcc_chain(dcc, &layout, true, false).unwrap(), None);
    regions.entries.get_mut(&dcc.data).unwrap().size /= 2;
    assert!(regions.fragmented_dcc_is_expanded(t, dcc.format, &layout));
    regions.entries.get_mut(&dcc.data).unwrap().size = layout.slice_size;
    assert_eq!(regions.resolve_dcc_chain(dcc, &layout, false, false).unwrap(), None);
    for (level, mip) in layout.mips.iter().enumerate() {
        let offset = layout.offset(level, 0, mip.width - 1, mip.height - 1) as usize;
        assert_eq!(unsafe { data.contents().cast::<u8>().as_ptr().add(offset).cast::<u32>().read() }, u32::MAX);
    }
    let boundary = unsafe { meta.contents().cast::<u8>().as_ptr().add(extent.0 as usize) };
    assert_eq!(unsafe { std::slice::from_raw_parts(boundary, 8) }, &[0x5a; 8]);
    unsafe { boundary.sub(1).write(0xc0); }
    assert_eq!(regions.resolve_dcc_chain(dcc, &layout, false, false).unwrap_err(), "mipmapped nonuniform DCC metadata");
}

#[cfg(test)]
#[test]
fn dcc_and_htile_fast_clear_gpu_oracle() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let dcc = Dcc {
        data: 0x10000,
        meta: 0x31000,
        width: 128,
        height: 64,
        bytes: 4,
        format: MTLPixelFormat::RGBA8Unorm,
        pipe_aligned: true,
        clear: [0x8040_2010, 0],
    };
    let layout = crate::tiling::layout(27, 2, dcc.width, dcc.height, 1).unwrap();
    let extent = dcc.extent().unwrap();
    assert_eq!(extent, 4096);
    let buffer = |size| {
        device
            .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
            .unwrap()
    };
    let data = buffer(layout.slice_size as usize);
    let meta = buffer(extent as usize + 8);
    let out = buffer(16);
    let mut regions = Regions::default();
    regions.entries.insert(
        dcc.data,
        Region {
            size: layout.slice_size,
            generation: 1,
            buffer: data.clone(),
            retire: None,
        },
    );
    regions.entries.insert(
        dcc.meta,
        Region {
            size: extent + 8,
            generation: 2,
            buffer: meta.clone(),
            retire: None,
        },
    );
    let queue = device.newCommandQueue().unwrap();
    let lib = device.newLibraryWithSource_options_error(
        &NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void inspect(device uint* out [[buffer(0)]], device const uint* data [[buffer(1)]],
            device const uint* meta [[buffer(2)]], constant uint& offset [[buffer(3)]]) {
                out[0] = data[0]; out[1] = data[offset]; out[2] = meta[0]; out[3] = meta[1024];
            }
        "#),
        Some(&compile_options()),
    ).unwrap();
    let func = lib
        .newFunctionWithName(&NSString::from_str("inspect"))
        .unwrap();
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&func)
        .unwrap();
    let offset = (layout.offset(0, 0, 127, 63) / 4) as u32;
    let dims = MTLSize {
        width: 1,
        height: 1,
        depth: 1,
    };
    for (code, expected) in [
        (0x20, 0x8040_2010),
        (0x40, 0xff00_0000),
        (0xff, 0xff00_0000),
    ] {
        unsafe {
            meta.contents()
                .cast::<u8>()
                .as_ptr()
                .write_bytes(code, extent as usize + 8)
        };
        regions.resolve_dcc(dcc, &layout).unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&out), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&data), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&meta), 0, 2);
            enc.setBytes_length_atIndex(NonNull::from(&offset).cast(), 4, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(dims, dims);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        assert_eq!(
            unsafe { out.contents().cast::<[u32; 4]>().as_ptr().read() },
            [expected, expected, u32::MAX, u32::from_le_bytes([code; 4])]
        );
    }
    // The expanded payload can be read even through a differently aligned
    // view, provided that view's own metadata proves it is expanded.
    let mut view = [0; 8];
    view[0] = (dcc.data >> 8) as u32;
    view[1] = (56 << 20) | ((dcc.width - 1) & 3) << 30;
    view[2] = ((dcc.width - 1) >> 2) | (dcc.height - 1) << 14;
    view[3] = (9 << 28) | (27 << 20);
    view[6] = (2 << 15) | (1 << 21) | (((dcc.meta >> 8) as u32 & 255) << 24);
    view[7] = (dcc.meta >> 16) as u32;
    assert_eq!(regions.resolve_dcc_view(view, dcc.format, &layout, true).unwrap(), None);
    unsafe { meta.contents().cast::<u8>().as_ptr().write_bytes(0, extent as usize) };
    assert_eq!(
        regions.resolve_dcc_view(view, dcc.format, &layout, true).unwrap_err(),
        "DCC image differs from its color binding",
    );
    // A rebind displaces clear registers, but the previous payload's
    // mapping still has attachment history until it is replaced.
    regions.dcc.remove(&dcc.data);
    regions.dcc_attachment_history.insert(dcc.data, 1);
    unsafe { meta.contents().cast::<u8>().as_ptr().write(0xff) };
    assert_eq!(
        regions.resolve_dcc_view(view, dcc.format, &layout, false).unwrap_err(),
        "DCC image without a color binding or full fill",
    );
    regions.entries.get_mut(&dcc.data).unwrap().generation += 1;
    assert_eq!(regions.resolve_dcc_view(view, dcc.format, &layout, false).unwrap(), None);
    assert_eq!(unsafe { meta.contents().cast::<u8>().as_ptr().read() }, 0xff);
    let htile = Htile {
        address: dcc.meta,
        width: dcc.width,
        height: dcc.height,
        mip: 0,
        slice: 0,
        z_only: true,
        depth_clear: 0.625,
        stencil_clear: 0,
    };
    let depth_layout = crate::tiling::layout(24, 2, dcc.width, dcc.height, 1).unwrap();
    assert!(regions.fill_metadata(dcc.meta, extent, 0xffff_fff0));
    htile
        .resolve(&regions, (dcc.data, &depth_layout, 4), None)
        .unwrap();
    let offset = (depth_layout.offset(0, 0, 127, 63) / 4) as u32;
    let cmd = queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(&pipeline);
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&out), 0, 0);
        enc.setBuffer_offset_atIndex(Some(&data), 0, 1);
        enc.setBuffer_offset_atIndex(Some(&meta), 0, 2);
        enc.setBytes_length_atIndex(NonNull::from(&offset).cast(), 4, 3);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(dims, dims);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
    let bits = 0.625f32.to_bits();
    assert_eq!(
        unsafe { out.contents().cast::<[u32; 4]>().as_ptr().read() }[..3],
        [bits, bits, u32::MAX]
    );
}

// The runtime's verify::full_fill checks the same flattened-index kernel.
// Recognize only the four-dword identity store with matching uniform SGPRs.
pub(super) fn full_fill(
    code: &[u32],
    launch: Launch,
    groups: [u32; 3],
    user: [u32; 16],
) -> Option<(u64, u64, u32)> {
    let [nx, 1, 1] = groups else { return None };
    let [lx, 1, 1] = launch.threads else {
        return None;
    };
    if nx == 0 || !lx.is_power_of_two() || launch.user_sgprs < 8 || launch.rsrc2 & (1 << 7) == 0 {
        return None;
    }
    let value = user[4];
    let format = (user[3] >> 12) & 0x7f;
    if user[5..8] != [value; 3]
        || user[1] >> 30 != 0
        || (user[1] >> 16) & 0x3fff != 16
        || !matches!(format, 72 | 73 | 75 | 76)
        || user[3] & 0xfff != 0xfac
        || user[3] & ((1 << 23) | (2 << 28)) != 0
    {
        return None;
    }
    let insts = rdna::decode_words(code).ok()?;
    let [ix, a, b, c, d, st, end] = insts.as_slice() else {
        return None;
    };
    if ix.name() != Some("v_lshl_add_u32")
        || ix.vdst() != 4
        || ix.src(0) != launch.user_sgprs
        || ix.src(1) != 128 + lx.trailing_zeros() as u16
        || ix.src(2) != rdna::OP_VGPR0
        || ix.vop3_abs() != 0
        || ix.vop3_neg() != 0
        || ix.vop3_clamp()
        || ix.vop3_omod() != 0
        || ix.vop3_opsel() != 0
        || [a, b, c, d].into_iter().enumerate().any(|(i, inst)| {
            inst.name() != Some("v_mov_b32")
                || inst.src(0) != 4 + i as u16
                || inst.vdst() != i as u16
                || !matches!(inst.ext, rdna::Ext::None)
        })
        || st.name() != Some("buffer_store_format_xyzw")
        || st.vdst() != 0
        || st.buf_vaddr() != 4
        || st.buf_srsrc() != 0
        || !st.buf_idxen()
        || st.buf_offen()
        || st.buf_offset() != 0
        || !matches!(st.buf_soffset(), 128 | rdna::OP_NULL)
        || end.name() != Some("s_endpgm")
    {
        return None;
    }
    let address = u64::from(user[0]) | (u64::from(user[1] & 65535) << 32);
    let threads = u64::from(nx) * u64::from(lx);
    let size = threads.min(u64::from(user[2])) * 16;
    (address % 4 == 0 && size != 0 && threads <= u64::from(u32::MAX))
        .then_some((address, size, value))
}

impl Regions {
    pub(super) fn fill_metadata(&mut self, address: u64, size: u64, value: u32) -> bool {
        let Some(dst) = mapped_bytes(self, address, size) else {
            return false;
        };
        if value == u32::from_le_bytes([value as u8; 4]) {
            unsafe { dst.as_ptr().write_bytes(value as u8, size as usize) };
        } else {
            for word in unsafe {
                std::slice::from_raw_parts_mut(dst.cast::<u32>().as_ptr(), size as usize / 4)
            } {
                *word = value;
            }
        }
        self.note_metadata_fill(address, size, value);
        true
    }

    /// A fill records the likely extent. Resolve still checks the actual
    /// metadata bytes after the producer's commands have completed.
    pub(super) fn note_metadata_fill(&mut self, address: u64, size: u64, value: u32) {
        let Some((_, region)) = self.find(address, size) else { return };
        let generation = region.generation;
        // Fills never overlap in the index, so only one preceding entry
        // can intersect this one.
        if let Some((&base, &(len, _, _))) = self.fills.range(..address).next_back() {
            if overlaps(base, len, address, size) {
                self.fills.remove(&base);
            }
        }
        while let Some((&base, _)) = self.fills.range(address..address + size).next() {
            self.fills.remove(&base);
        }
        if address % 4096 == 0 && size % 4096 == 0 {
            self.fills.insert(address, (size, generation, value));
        }
    }

    fn observed_fill(&self, address: u64) -> Option<(u64, u32)> {
        let &(size, generation, value) = self.fills.get(&address)?;
        (self.find(address, size)?.1.generation == generation).then_some((size, value))
    }
}

/// Single-sample SW_64KB_Z_X metadata. Mips in the tail share one block.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Htile {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub mip: usize,
    pub slice: u32,
    pub z_only: bool,
    pub depth_clear: f32,
    pub stencil_clear: u8,
}

impl Htile {
    pub fn resolve(
        self,
        regions: &Regions,
        depth: (u64, &Layout, u32),
        stencil: Option<(u64, &Layout)>,
    ) -> Result<(), String> {
        let (depth_base, depth_layout, bytes) = depth;
        let levels = depth_layout.mips.len();
        let first_tail = depth_layout.mips.iter().position(|mip| mip.tail.is_some()).unwrap_or(levels);
        let tail = self.mip >= first_tail;
        let mips = if tail { first_tail..levels } else { self.mip..self.mip + 1 };
        let mut candidates = Vec::new();
        for (block, width, height) in metadata_blocks(self.address, 4, |pipes, interleave| {
            (11 + pipes).max(interleave + pipes).max(12)
        }) {
            let footprint = |level| {
                let div = 1u32 << level;
                block * u64::from(self.width.div_ceil(div).div_ceil(width))
                    * u64::from(self.height.div_ceil(div).div_ceil(height))
            };
            let tail_size = if first_tail < levels { block } else { 0 };
            let stride = tail_size + (0..first_tail).map(footprint).sum::<u64>();
            let (offset, size) = if tail {
                (0, block)
            } else {
                (tail_size + (self.mip + 1..first_tail).map(footprint).sum::<u64>(), footprint(self.mip))
            };
            let address = self.address + u64::from(self.slice) * stride + offset;
            let candidate = (address, size, stride, block);
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
        if candidates.is_empty() {
            return Err("HTILE alignment".into());
        }
        let plane = |base, layout, bytes, mip| image::plane_range(layout, base, bytes, mip, self.slice);
        let depth_planes: Vec<_> = mips.clone().map(|mip| plane(depth_base, depth_layout, bytes as usize, mip)).collect();
        let stencil_planes: Vec<_> = stencil.into_iter().flat_map(|(base, layout)| {
            mips.clone().map(move |mip| image::plane_range(layout, base, 1, mip, self.slice))
        }).collect();
        let inspect = |address, size| {
            if depth_planes.iter().chain(&stencil_planes).any(|r| overlaps(address, size, r.start, r.end - r.start)) {
                return Err("HTILE overlaps attachment payload");
            }
            let meta = mapped_bytes(regions, address, size).ok_or("unmapped HTILE metadata")?;
            let word = unsafe { meta.cast::<u32>().as_ptr().read() };
            let w = word.to_le_bytes();
            if !uniform_metadata(meta, size, [w[0], w[1], w[2], w[3], w[0], w[1], w[2], w[3]]) {
                return Err("nonuniform HTILE metadata");
            }
            Ok((meta, word))
        };
        // A base fill identifies the hardware block size when exactly one
        // candidate slice stride divides the fill's length. The metadata can
        // already be expanded after our first resolve of the same fill.
        let base_fill = regions.observed_fill(self.address);
        let confirms = |address, size, value| {
            inspect(address, size).is_ok_and(|(_, word)| word == value || word == u32::MAX)
        };
        let mut block_witnesses = candidates.iter().filter(|&&(address, size, stride, _)| {
            base_fill.is_some_and(|(len, value)| {
                len % stride == 0 && len / stride > u64::from(self.slice) && confirms(address, size, value)
            })
        });
        if let Some(&(_, _, _, block)) = block_witnesses.next()
            && block_witnesses.next().is_none()
        {
            match regions.htile_block.get() {
                None => regions.htile_block.set(Some(block)),
                Some(previous) if previous != block => regions.htile_block.set(Some(0)),
                _ => {}
            }
        }
        let mut selected = None;
        let mut disagrees = false;
        for &(address, size, stride, block) in &candidates {
            let matches_block = regions.htile_block.get() == Some(block);
            let local_fill = regions.observed_fill(address)
                .is_some_and(|(len, value)| len == size && confirms(address, size, value));
            let whole_fill = base_fill.is_some_and(|(len, value)| {
                len == stride && self.slice == 0 && confirms(address, size, value)
            });
            if matches_block || local_fill || whole_fill {
                disagrees |= selected.replace((address, size)).is_some_and(|old| old != (address, size));
            }
        }
        let (address, size) = if let Some(range) = selected.filter(|_| !disagrees) {
            range
        } else if candidates.iter().all(|&(address, size, _, _)| (address, size) == (candidates[0].0, candidates[0].1)) {
            (candidates[0].0, candidates[0].1)
        } else {
            if candidates.iter().all(|&(address, size, _, _)| inspect(address, size).is_ok_and(|(_, word)| word == u32::MAX)) {
                return Ok(());
            }
            if std::env::var_os("DS_METAL_TRACE_TARGET_VIEWS").is_some() {
                type Key = (u64, usize, u32);
                static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<Key>>> =
                    std::sync::LazyLock::new(Mutex::default);
                let mut seen = SEEN.lock().unwrap();
                if seen.len() < 512 && seen.insert((self.address, self.mip, self.slice)) {
                    let states: Vec<_> = candidates.iter().map(|&(address, size, stride, block)| (
                        address, size, stride, block, regions.observed_fill(address), inspect(address, size).map(|(_, word)| word),
                    )).collect();
                    eprintln!("Metal HTILE extent ambiguous at {:#x}: {}x{}, mip {}, slice {}, base fill {:?}, candidates {states:x?}",
                        self.address, self.width, self.height, self.mip, self.slice, regions.observed_fill(self.address));
                }
            }
            // An unproved clear leaves the depth/stencil planes available
            // to the draw, as on the legacy clear path.
            return Ok(());
        };
        let (meta, word) = match inspect(address, size) {
            Ok(clear) => clear,
            Err("nonuniform HTILE metadata") => return Ok(()),
            Err(reason) => return Err(reason.into()),
        };
        if word & 15 != 0 {
            return Ok(());
        }
        let clear_stencil = !self.z_only && word == 0;
        if !self.depth_clear.is_finite() || !(0.0..=1.0).contains(&self.depth_clear) {
            return Err("invalid HTILE depth clear".into());
        }
        if depth_planes.iter().any(|z| stencil_planes.iter().any(|s| overlaps(z.start, z.end - z.start, s.start, s.end - s.start))) {
            return Err("overlapping HTILE payload planes".into());
        }
        let z = if bytes == 2 {
            ((self.depth_clear * 65535.0).round_ties_even() as u32).to_le_bytes()
        } else {
            self.depth_clear.to_le_bytes()
        };
        let depths = depth_planes.iter().map(|r| mapped_bytes(regions, r.start, r.end - r.start).ok_or("unmapped HTILE attachment")).collect::<Result<Vec<_>, _>>()?;
        let stencils = stencil_planes.iter().filter(|_| clear_stencil)
            .map(|r| mapped_bytes(regions, r.start, r.end - r.start).ok_or("unmapped HTILE attachment"))
            .collect::<Result<Vec<_>, _>>()?;
        for (mip, (range, ptr)) in mips.clone().zip(depth_planes.iter().zip(depths)) {
            write_plane_texels(ptr, range.start - depth_base, depth_layout, mip, self.slice, &z[..bytes as usize]);
            note_clear(regions, range.clone(), depth_base, mip, self.slice, &z[..bytes as usize]);
        }
        if let Some((base, layout)) = stencil {
            for (mip, (range, ptr)) in mips.zip(stencil_planes.iter().zip(stencils)) {
                write_plane_texels(ptr, range.start - base, layout, mip, self.slice, &[self.stencil_clear]);
                note_clear(regions, range.clone(), base, mip, self.slice, &[self.stencil_clear]);
            }
        }
        unsafe { meta.as_ptr().write_bytes(0xff, size as usize) };
        Ok(())
    }
}


#[cfg(test)]
#[test]
fn expanded_htile_keeps_the_fill_extent() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let htile = Htile {
        address: 0x4000000,
        width: 2560,
        height: 1440,
        mip: 0,
        slice: 0,
        z_only: true,
        depth_clear: 0.0,
        stencil_clear: 0,
    };
    let size = 0x80000;
    let buffer = device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap();
    unsafe {
        buffer.contents().cast::<u8>().as_ptr().write_bytes(0, size);
        buffer.contents().cast::<u8>().as_ptr().write_bytes(0xff, 0x48000);
    }
    let mut regions = Regions::default();
    regions.entries.insert(htile.address, Region {
        buffer, size: size as u64, generation: 1, retire: None,
    });
    regions.note_metadata_fill(htile.address, 0x48000, 0);
    let layout = crate::tiling::layout(24, 2, htile.width, htile.height, 1).unwrap();
    htile.resolve(&regions, (0x1000000, &layout, 4), None).unwrap();
    assert_eq!(regions.htile_block.get(), Some(0x8000));

    let (_, metadata) = regions.find(htile.address, 4).unwrap();
    unsafe { metadata.buffer.contents().cast::<u32>().as_ptr().write(0) };
    htile.resolve(&regions, (0x1000000, &layout, 4), None).unwrap();
    assert!(regions.image_clears.borrow().is_empty());
}
