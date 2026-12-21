//! Guest image footprints and native-owned T# backing for the standalone AMD engine.

pub mod attachments;
mod gfx11;
pub mod metadata;
mod residency;
pub use residency::NativeImagePool;
pub mod sampler;
mod surface;
mod surface_patterns;

use crate::device::{Device, GfxLevel};
use crate::program::graphics::{HostImage2d, HostImageFormat, host_image_2d_descriptor};
use crate::queue::GpuBuf;
use std::{ops::Range, sync::Arc};

#[derive(Clone, Copy, Debug)]
pub struct GuestTexture {
    words: [u32; 8],
}

impl GuestTexture {
    pub fn decode(words: [u32; 8]) -> Self {
        Self { words }
    }

    pub fn base(self) -> u64 {
        (u64::from(self.words[0]) << 8) | (u64::from(self.words[1] & 255) << 40)
    }

    pub fn format(self) -> u16 {
        ((self.words[1] >> 20) & 511) as u16
    }

    pub fn dimensions(self) -> (u32, u32) {
        let [_, w1, w2, ..] = self.words;
        (((w1 >> 30) | ((w2 & 4095) << 2)) + 1, ((w2 >> 14) & 16383) + 1)
    }

    pub fn is_compressed(self) -> bool {
        self.words[6] & (1 << 21) != 0
    }

    pub fn metadata_base(self) -> Option<u64> {
        let va = (u64::from(self.words[7]) << 16) | (u64::from(self.words[6] >> 24) << 8);
        (self.is_compressed() && va != 0).then_some(va)
    }
}

enum GuestLayout {
    Planes(surface::Layout, u32),
    Volume(Vec<surface::Layout3d>),
}

/// A bounded layout for uncompressed texels or fixed-size BC blocks.
pub struct GuestSurface {
    layout: GuestLayout,
    range: Range<u64>,
    element_bytes: usize,
}

impl GuestSurface {
    /// XOR modes require an explicit guest pipe count and an aligned base.
    pub fn plan(texture: GuestTexture, guest_pipes_log2: Option<u32>) -> Result<Self, &'static str> {
        let [_, _, _, w3, w4, w5, w6, w7] = texture.words;
        let sw = (w3 >> 20) & 31;
        let pipes = match (surface::is_xor(sw), guest_pipes_log2) {
            (true, Some(value @ 0..=6)) => value,
            (true, _) => return Err("image guest pipe topology"),
            (false, _) => 0,
        };
        if texture.is_compressed() || w5 & 0xff00_000f != 0 || w6 & 0xff30_7fff != 0 || w7 != 0 {
            return Err("image sparse or auxiliary data");
        }
        let (first_mip, last_mip, levels) = ((w3 >> 12) & 15, (w3 >> 16) & 15, ((w5 >> 4) & 15) + 1);
        if first_mip > last_mip || last_mip >= levels {
            return Err("image mip range");
        }
        let format = rdna::format::gfx10(texture.format()).ok_or("image guest format")?;
        let element_bytes = format.bytes() as usize;
        if !element_bytes.is_power_of_two() || element_bytes > 16 {
            return Err("image element size");
        }
        let elem = element_bytes.trailing_zeros();
        let ((width, height), depth, first_layer) = (texture.dimensions(), (w4 & 8191) + 1, (w4 >> 16) & 8191);
        let kind = w3 >> 28;
        let (layout, bytes, align) = match kind {
            10 if first_layer == 0 && (!format.block || levels == 1) => {
                let volume = surface::layout_3d_of(sw, elem, width, height, depth, levels, format.block, pipes)
                    .ok_or("image volume layout")?;
                let (bytes, align) = (volume[0].size(), 1 << volume[0].block_log2);
                (GuestLayout::Volume(volume), bytes, align)
            }
            8 | 9 | 11 | 12 | 13 => {
                let layers = if kind >= 11 { depth } else { 1 };
                if first_layer >= layers || (kind == 11 && layers % 6 != 0)
                    || (layers > 1 && surface::is_xor(sw)) {
                    return Err("image layer range");
                }
                let planes = surface::layout(sw, elem, width, height, levels, format.block, pipes)
                    .ok_or("image plane layout")?;
                let (bytes, align) = (planes.size(layers), 1 << planes.block_log2);
                (GuestLayout::Planes(planes, layers), bytes, align)
            }
            _ => return Err("image dimension or multisample layout"),
        };
        let base = texture.base();
        let end = base.checked_add(bytes).filter(|&end| end <= 1 << 48).ok_or("image guest range overflow")?;
        if base == 0 || base % align != 0 || bytes == 0 {
            return Err("image guest base or tile XOR");
        }
        Ok(Self { layout, range: base..end, element_bytes })
    }

    pub fn range(&self) -> Range<u64> {
        self.range.clone()
    }

    /// Dimensions in addressing elements (for BC, in 4x4 blocks).
    pub fn extent(&self, mip: usize, layer: u32) -> Option<(u32, u32)> {
        match &self.layout {
            GuestLayout::Planes(planes, layers) if layer < *layers => {
                let mip = planes.mips.get(mip)?;
                Some((mip.width, mip.height))
            }
            GuestLayout::Volume(volume) => {
                let mip = volume.get(mip)?;
                (layer < mip.depth).then_some((mip.width, mip.height))
            }
            _ => None,
        }
    }

    pub fn detile_plane(&self, guest: &[u8], mip: usize, layer: u32, linear: &mut [u8], pitch: usize) -> Result<(), &'static str> {
        let row_bytes = self.transfer_plane(mip, layer, guest.len(), linear.len(), pitch, |tiled, flat, bytes| {
            linear[flat..flat + bytes].copy_from_slice(&guest[tiled..tiled + bytes]);
        })?;
        let (_, height) = self.extent(mip, layer).ok_or("image subresource")?;
        for row in linear.chunks_exact_mut(pitch).take(height as usize) {
            row[row_bytes..].fill(0);
        }
        Ok(())
    }

    /// Copy only addressable elements, preserving other mips and tile padding.
    pub fn retile_plane(&self, linear: &[u8], pitch: usize, mip: usize, layer: u32, guest: &mut [u8]) -> Result<(), &'static str> {
        self.transfer_plane(mip, layer, guest.len(), linear.len(), pitch, |tiled, flat, bytes| {
            guest[tiled..tiled + bytes].copy_from_slice(&linear[flat..flat + bytes]);
        }).map(|_| ())
    }

    fn transfer_plane(
        &self, mip: usize, layer: u32, guest_len: usize, linear_len: usize, pitch: usize,
        mut copy_element: impl FnMut(usize, usize, usize),
    ) -> Result<usize, &'static str> {
        let (width, height) = self.extent(mip, layer).ok_or("image subresource")?;
        let element = self.element_bytes;
        let row_bytes = width as usize * element;
        let size = usize::try_from(self.range.end - self.range.start).map_err(|_| "image source size")?;
        if guest_len < size || pitch < row_bytes
            || pitch.checked_mul(height as usize).is_none_or(|bytes| bytes > linear_len)
        {
            return Err("image copy range or pitch");
        }
        for y in 0..height {
            for x in 0..width {
                let offset = match &self.layout {
                    GuestLayout::Planes(planes, _) => planes.offset(mip, layer, x, y),
                    GuestLayout::Volume(volume) => volume[mip].offset(x, y, layer),
                } as usize;
                if offset.checked_add(element).is_none_or(|end| end > size) {
                    return Err("image element outside guest footprint");
                }
                copy_element(offset, y as usize * pitch + x as usize * element, element);
            }
        }
        Ok(row_bytes)
    }
}

fn host_format(guest: u16) -> Option<HostImageFormat> {
    use HostImageFormat::*;
    Some(match guest {
        1 => R8Unorm,
        7 => R16Unorm,
        13 => R16Float,
        14 => Rg8Unorm,
        20 => R32Uint,
        22 => R32Float,
        29 => Rg16Float,
        36 => R11G11B10Float,
        56 => Rgba8Unorm,
        60 => Rgba8Uint,
        62 => Rg32Uint,
        64 => Rg32Float,
        71 => Rgba16Float,
        77 => Rgba32Float,
        130 => Rgba8Srgb,
        _ => return None,
    })
}

/// Native linear storage for 2D views. GFX11 supports the default linear mip
/// and array strides. GFX12 uses a 128-byte rendering pitch and different
/// descriptor fields for the mip window.
pub struct LinearImagePlan {
    guest: GuestSurface,
    host: HostImage2d,
    layout: surface::Layout,
    layers: u32,
    array: bool,
    view_words: [u32; 3],
}

impl LinearImagePlan {
    pub fn new(gfx: GfxLevel, texture: GuestTexture, guest_pipes_log2: Option<u32>) -> Result<Self, &'static str> {
        let [_, w1, _, w3, w4, w5, ..] = texture.words;
        let kind = w3 >> 28;
        let levels = ((w5 >> 4) & 15) + 1;
        let layers = if kind == 13 { (w4 & 8191) + 1 } else { 1 };
        if !matches!(kind, 9 | 13) || (kind == 9 && w4 != 0) {
            return Err("native linear descriptor needs a plain 2D texture");
        }
        let min_lod = (w1 >> 8) & 4095;
        let format = host_format(texture.format()).ok_or("native linear format")?;
        let guest = GuestSurface::plan(texture, guest_pipes_log2)?;
        let (width, height) = texture.dimensions();
        let element_log2 = guest.element_bytes.trailing_zeros();
        let layout = if gfx.is_gfx12() {
            surface::gfx12_linear(element_log2, width, height, levels)
        } else {
            surface::layout(0, element_log2, width, height, levels, false, 0).ok_or("native linear layout")?
        };
        let row_pitch = u64::from(layout.mips[0].pitch) * guest.element_bytes as u64;
        let host = HostImage2d {
            va: 0, size: layout.size(layers), width, height, row_pitch,
            modifier: 0, format, dst_sel: (w3 & 4095) as u16,
        };
        host_image_2d_descriptor(gfx, host).ok_or("native linear descriptor shape")?;
        let view_words = [w3 & 0x000f_f000, w4, min_lod];
        Ok(Self { guest, host, layout, layers, array: kind == 13, view_words })
    }

    pub fn guest_range(&self) -> Range<u64> {
        self.guest.range()
    }

    pub fn size(&self) -> u64 {
        self.host.size
    }

    pub fn descriptor(&self, gfx: GfxLevel, va: u64, bytes: u64) -> Option<[u32; 8]> {
        if va == 0 || bytes < self.size() {
            return None;
        }
        let mut descriptor = host_image_2d_descriptor(gfx, HostImage2d { va, ..self.host })?;
        let [mip_window, array_window, min_lod] = self.view_words;
        if !gfx.is_gfx12() {
            let levels = (self.layout.mips.len() - 1) as u32;
            descriptor[1] |= levels << 16;
            descriptor[3] |= mip_window;
            if self.array {
                descriptor[3] = (descriptor[3] & !(15 << 28)) | (13 << 28);
                descriptor[4] = array_window & 0x1fff_1fff;
            } else if levels != 0 {
                descriptor[4] = 0; // Multi-level textures use the default pitch at each mip.
            }
            descriptor[5] = (min_lod & 31) << 27;
            descriptor[6] = min_lod >> 5;
        } else {
            let levels = (self.layout.mips.len() - 1) as u32;
            let first = (mip_window >> 12) & 15;
            let last = (mip_window >> 16) & 15;
            descriptor[1] |= (levels << 12) | (first << 25);
            descriptor[3] |= last << 15;
            descriptor[4] = 0; // use the default per-level 128-byte row pitch
            if self.array {
                descriptor[3] = (descriptor[3] & !(15 << 28)) | (13 << 28);
                descriptor[4] = array_window & 0x1fff_1fff;
            }
            descriptor[5] = (min_lod & 63) << 26;
            descriptor[6] = min_lod >> 6;
        }
        Some(descriptor)
    }

    /// The caller supplies stable guest bytes after the source writers have retired.
    pub fn upload(self, device: &Arc<Device>, guest: &[u8]) -> Result<NativeImage, String> {
        let gfx = device.info.gfx.ok_or("image hardware level")?;
        let bytes = self.size() as usize;
        let mut staging = Vec::new();
        staging.try_reserve_exact(bytes).map_err(|e| e.to_string())?;
        staging.resize(bytes, 0);
        self.copy_into(guest, &mut staging)?;
        let buffer = GpuBuf::new(device, self.size(), false, false)?;
        let descriptor = self.descriptor(gfx, buffer.va, buffer.size).ok_or("native image allocation VA")?;
        buffer.write(0, &staging);
        Ok(NativeImage { plan: self, buffer, descriptor, allocation: None })
    }

    fn copy_back(&self, host: &[u8], guest: &mut [u8]) -> Result<(), &'static str> {
        let host = host.get(..self.size() as usize).ok_or("native image input size")?;
        for layer in 0..self.layers {
            for (level, mip) in self.layout.mips.iter().enumerate() {
                let base = (self.layout.slice_size * u64::from(layer) + mip.offset) as usize;
                let pitch = mip.pitch as usize * self.guest.element_bytes;
                self.guest.retile_plane(&host[base..], pitch, level, layer, guest)?;
            }
        }
        Ok(())
    }

    fn copy_into(&self, guest: &[u8], host: &mut [u8]) -> Result<(), &'static str> {
        let host = host.get_mut(..self.size() as usize).ok_or("native image output size")?;
        for layer in 0..self.layers {
            for (level, mip) in self.layout.mips.iter().enumerate() {
                let base = (self.layout.slice_size * u64::from(layer) + mip.offset) as usize;
                let pitch = mip.pitch as usize * self.guest.element_bytes;
                self.guest.detile_plane(guest, level, layer, &mut host[base..], pitch)?;
            }
        }
        Ok(())
    }
}

pub struct NativeImage {
    plan: LinearImagePlan,
    buffer: GpuBuf,
    descriptor: [u32; 8],
    allocation: Option<residency::Allocation>,
}

impl NativeImage {
    /// The caller keeps the image alive through its last submitted ticket.
    pub fn descriptor(&self) -> [u32; 8] {
        self.descriptor
    }

    /// Retiles every level and layer of the image's texels (the GPU done with it) into the
    /// guest's bytes of `guest_range` (standalone overhaul; `write_back` is the proved form).
    pub fn write_back_all(&self, guest: &mut [u8]) -> Result<(), String> {
        let mut staging = vec![0u8; self.plan.size() as usize];
        self.buffer.read(0, &mut staging);
        self.plan.copy_back(&staging, guest).map_err(str::to_owned)
    }

    pub fn guest_range(&self) -> Range<u64> {
        self.plan.guest_range()
    }

    pub fn allocation_size(&self) -> u64 {
        self.buffer.size
    }

    /// # Safety
    /// The caller acquired visibility of all finished GPU writes to the BO,
    /// excludes concurrent access, and holds the guest range and every alias
    /// exclusively from upload through this copy.
    pub unsafe fn write_back(&self, guest: &mut [u8]) -> Result<(), &'static str> {
        if self.plan.guest.element_bytes < 4 || self.plan.array || self.plan.layout.mips.len() != 1 {
            return Err("native image write-back needs one 2D mip with dword elements");
        }
        // SAFETY: the BO is CPU-mapped and the caller acquired the finished GPU writes.
        let linear = unsafe { std::slice::from_raw_parts(self.buffer.cpu, self.plan.size() as usize) };
        self.plan.guest.retile_plane(linear, self.plan.host.row_pitch as usize, 0, 0, guest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SW9_R16: [u32; 8] = [0x3092600, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];

    #[test]
    fn sw9_r16_round_trip_preserves_guest_padding() {
        let plan = LinearImagePlan::new(GfxLevel::Gfx11_5, GuestTexture::decode(SW9_R16), None).unwrap();
        assert_eq!(plan.guest_range(), 0x309260000..0x309270000);
        assert_eq!(plan.size(), 24 * 256);
        assert_eq!(plan.descriptor(GfxLevel::Gfx11_5, 0x8000_0000, plan.size()).unwrap(),
            [0x800000, 0xc0700000, 0x0005c00b, 0x90000204, 127, 0, 0, 0]);
        let mut guest = vec![0xBE; 65536];
        let mut linear = vec![0xCD; plan.size() as usize + 1];
        for (y, row) in linear.chunks_exact_mut(256).enumerate() {
            for (x, elem) in row[..96].chunks_exact_mut(2).enumerate() {
                elem.copy_from_slice(&[x as u8, y as u8]);
            }
        }
        assert!(plan.guest.retile_plane(&linear, 256, 0, 0, &mut guest[..65535]).is_err());
        assert!(guest.iter().all(|&b| b == 0xBE));
        plan.guest.retile_plane(&linear, 256, 0, 0, &mut guest).unwrap();
        // Known 16-bit 256B standard microtile addressing: x0/y0, x1/y0 and x0/y1.
        assert_eq!(&guest[..4], &[0, 0, 1, 0]);
        assert_eq!(&guest[16..18], &[0, 1]);
        assert_eq!(guest.iter().filter(|&&b| b != 0xBE).count(), 48 * 24 * 2);

        let mut read = vec![0xCD; linear.len()];
        plan.guest.detile_plane(&guest, 0, 0, &mut read, 256).unwrap();
        for (decoded, expected) in read.chunks_exact(256).zip(linear.chunks_exact(256)) {
            assert_eq!(&decoded[..96], &expected[..96]);
            assert!(decoded[96..].iter().all(|&b| b == 0));
        }
        assert_eq!(read.last(), Some(&0xCD));
    }

    #[test]
    fn tiled_volume_and_array_have_distinct_subresources() {
        for kind in [10, 13] {
            let mut words = SW9_R16;
            words[3] = (words[3] & 0x0fff_ffff) | (kind << 28) | (2 << 16);
            words[4] = 3;
            words[5] |= 2 << 4;
            let surface = GuestSurface::plan(GuestTexture::decode(words), None).unwrap();
            assert_eq!(surface.extent(1, 1), Some((24, 12)));
            assert_eq!(surface.extent(1, 4), None);
            let span = surface.range.end - surface.range.start;
            let mut tiled = vec![0; span as usize];
            let mut output = vec![0; 24 * 12 * 2];
            surface.retile_plane(&vec![17; output.len()], 48, 1, 1, &mut tiled).unwrap();
            surface.detile_plane(&tiled, 1, 0, &mut output, 48).unwrap();
            assert!(output.iter().all(|&b| b == 0));
            surface.detile_plane(&tiled, 1, 1, &mut output, 48).unwrap();
            assert!(output.iter().all(|&b| b == 17));
        }
    }

    #[test]
    fn gfx11_shadow_preserves_the_sliced_mip_view() {
        let mut words = SW9_R16;
        words[1] = 0xc160_0000; // R32_FLOAT (guest format 22).
        words[3] = 0xd092_1204; // 2D array, base mip 1, last mip 2.
        words[4] = 0x0001_0001; // Layer 1 of two.
        words[5] |= 2 << 4;
        let texture = GuestTexture::decode(words);
        let plan = LinearImagePlan::new(GfxLevel::Gfx11_5, texture, None).unwrap();
        let desc = plan.descriptor(GfxLevel::Gfx11_5, 0x8000_0000, plan.size()).unwrap();
        assert_eq!(desc, [0x800000, 0xc1620000, 0x0005c00b, 0xd0021204, 0x10001, 0, 0, 0]);
        assert_eq!(plan.size(), 2 * (24 + 12 + 6) * 256);

        let base = plan.guest.range.start;
        let mut guest = vec![0; (plan.guest.range.end - base) as usize];
        plan.guest.retile_plane(&vec![42; 24 * 12 * 4], 24 * 4, 1, 1, &mut guest).unwrap();
        let mut host = vec![0; plan.size() as usize];
        plan.copy_into(&guest, &mut host).unwrap();
        let mip = &plan.layout.mips[1];
        assert_eq!(mip.offset, 6 * 256);
        let offset = (plan.layout.slice_size + mip.offset) as usize;
        assert_eq!(&host[offset..offset + 96], &[42; 96]);
        assert_eq!(host.iter().filter(|&&byte| byte != 0).count(), 24 * 12 * 4);
    }

    #[test]
    fn gfx12_shadow_preserves_mip_fields_and_uses_128_byte_rows() {
        let mut words = SW9_R16;
        words[1] = 0xc160_7f00; // R32_FLOAT, 0x7f fixed-point minimum LOD.
        words[3] = 0xd092_1204; // 2D array, base mip 1, last mip 2.
        words[4] = 0x0001_0001; // Layer 1 of two.
        words[5] |= 2 << 4;
        let texture = GuestTexture::decode(words);
        let plan = LinearImagePlan::new(GfxLevel::Gfx12, texture, None).unwrap();
        let desc = plan.descriptor(GfxLevel::Gfx12, 0x8000_0000, plan.size()).unwrap();
        assert_eq!(desc, [0x800000, 0xc22c2000, 0x0005c00b, 0xd0010204, 0x10001, 0xfc000000, 1, 0]);
        assert_eq!(plan.size(), 2 * (24 + 12 + 6) * 256);
        let mip = &plan.layout.mips[1];
        assert_eq!(mip.offset, 6 * 256);
        assert_eq!(mip.pitch * 4, 128);
        let span = plan.guest.range.end - plan.guest.range.start;
        let mut guest = vec![0; span as usize];
        let texels = vec![42; 24 * 12 * 4];
        plan.guest.retile_plane(&texels, 24 * 4, 1, 1, &mut guest).unwrap();
        let mut host = vec![0; plan.size() as usize];
        plan.copy_into(&guest, &mut host).unwrap();
        let base = (plan.layout.slice_size + mip.offset) as usize;
        assert_eq!(&host[base..base + 96], &[42; 96]);
        assert_eq!(&host[base + 96..base + 128], &[0; 32]);
        assert_eq!(&host[base + 128..base + 224], &[42; 96]);
        assert_eq!(host.iter().filter(|&&byte| byte == 42).count(), texels.len());
    }

    #[test]
    fn rejects_auxiliary_and_unqualified_xor() {
        let mut words = SW9_R16;
        words[6] = 1 << 21;
        assert!(GuestSurface::plan(GuestTexture::decode(words), None).is_err());
        words[6] = 0;
        words[3] = (words[3] & !(31 << 20)) | (27 << 20);
        assert!(GuestSurface::plan(GuestTexture::decode(words), None).is_err());
        assert!(GuestSurface::plan(GuestTexture::decode(words), Some(4)).is_ok());
        words[0] |= 1;
        assert!(GuestSurface::plan(GuestTexture::decode(words), Some(4)).is_err());
    }
}
