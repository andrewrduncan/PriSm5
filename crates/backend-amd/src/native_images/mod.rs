//! Guest image footprints and native-owned T# backing for the standalone AMD engine.

pub mod attachments;
mod bc7;
mod gfx11;
pub mod metadata;
mod residency;
mod detile;
pub use residency::NativeImagePool;

/// Allocation priority only. Compute inputs are still read-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImageUse { Texture, ComputeInput, Output }
pub(crate) use residency::retile_min;
pub use surface::{Equation, Gfx11Swizzle};
pub mod sampler;
mod surface;
mod surface_patterns;
mod surface_patterns_gfx11;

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
    /// The XOR swizzle mode whose host equation the bytes follow (`plan_with`'s `host`), if any.
    host_mode: Option<u32>,
}

impl GuestSurface {
    /// XOR modes require an explicit guest pipe count and an aligned base.
    pub fn plan(texture: GuestTexture, guest_pipes_log2: Option<u32>) -> Result<Self, &'static str> {
        Self::plan_with(texture, guest_pipes_log2, None)
    }

    /// `plan`, or with `host`: the bytes follow the host's own GFX11 equation (a 2D, single-mip,
    /// XOR-mode surface a native view wrote: `rdna::reenc::host_tiled`).
    pub fn plan_with(texture: GuestTexture, guest_pipes_log2: Option<u32>, host: Option<surface::Gfx11Swizzle>) -> Result<Self, &'static str> {
        let [_, _, _, w3, w4, w5, w6, w7] = texture.words;
        let sw = (w3 >> 20) & 31;
        let pipes = match (surface::is_xor(sw), guest_pipes_log2) {
            (true, Some(value @ 0..=6)) => value,
            (true, _) if host.is_some() => 0,
            (true, _) => return Err("image guest pipe topology"),
            (false, _) => 0,
        };
        let equation = match host {
            Some(host) if surface::is_xor(sw) => surface::Equation::Gfx11(host),
            _ => surface::Equation::Guest(pipes),
        };
        // (Layout-neutral fields pass: w5 LOD_HDW_CNT_EN and BIG_PAGE, w6 COUNTER_BANK_ID and
        // LLC_NOALLOC, Mesa gfx10-rsrc.json. PRT_DEFAULT, ARRAY_PITCH and DCC still refuse.)
        if texture.is_compressed() || w5 & 0x7d00_000f != 0 || w6 & 0xff30_7c00 != 0 || w7 != 0 {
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
            10 if matches!(equation, surface::Equation::Gfx11(_)) => return Err("image host-tiled volume"),
            10 if first_layer == 0 && (!format.block || levels == 1) => {
                let volume = surface::layout_3d_of(sw, elem, width, height, depth, levels, format.block, pipes)
                    .ok_or("image volume layout")?;
                let (bytes, align) = (volume[0].size(), 1 << volume[0].block_log2);
                (GuestLayout::Volume(volume), bytes, align)
            }
            8 | 9 | 11 | 12 | 13 => {
                let layers = if kind >= 11 { depth } else { 1 };
                // (XOR arrays: the slice enters the swizzle pattern, `Layout::offset`.)
                if first_layer >= layers || (kind == 11 && layers % 6 != 0) {
                    return Err("image layer range");
                }
                let planes = surface::layout_in(sw, elem, width, height, levels, format.block, equation)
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
        let host_mode = matches!(equation, surface::Equation::Gfx11(_)).then_some(sw);
        Ok(Self { layout, range: base..end, element_bytes, host_mode })
    }

    /// The swizzle mode when the bytes are in the host's own equation (`plan_with`).
    pub fn host_mode(&self) -> Option<u32> {
        self.host_mode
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
        let out = SharedBytes(linear.as_mut_ptr());
        let row_bytes = self.transfer_plane(mip, layer, guest.len(), linear.len(), pitch, |tiled, flat, bytes| {
            // SAFETY: `transfer_plane` checked `flat + bytes` against the linear length, and each
            // element's `flat` range is its own (rows split between threads, never shared).
            unsafe { std::ptr::copy_nonoverlapping(guest.as_ptr().add(tiled), out.at(flat), bytes) };
        })?;
        let (_, height) = self.extent(mip, layer).ok_or("image subresource")?;
        for row in linear.chunks_exact_mut(pitch).take(height as usize) {
            row[row_bytes..].fill(0);
        }
        Ok(())
    }

    /// Copy only addressable elements, preserving other mips and tile padding.
    pub fn retile_plane(&self, linear: &[u8], pitch: usize, mip: usize, layer: u32, guest: &mut [u8]) -> Result<(), &'static str> {
        let out = SharedBytes(guest.as_mut_ptr());
        self.transfer_plane(mip, layer, guest.len(), linear.len(), pitch, |tiled, flat, bytes| {
            // SAFETY: `transfer_plane` checked `tiled + bytes` against the guest length; the
            // swizzle maps distinct elements to distinct element-sized ranges, so threads (which
            // take disjoint rows) never write the same bytes.
            unsafe { std::ptr::copy_nonoverlapping(linear.as_ptr().add(flat), out.at(tiled), bytes) };
        }).map(|_| ())
    }

    fn transfer_plane(
        &self, mip: usize, layer: u32, guest_len: usize, linear_len: usize, pitch: usize,
        copy_element: impl Fn(usize, usize, usize) + Sync,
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
        let rows = |ys: std::ops::Range<u32>| -> Result<(), &'static str> {
            let mut row = Vec::with_capacity(width as usize);
            for y in ys {
                if let GuestLayout::Planes(planes, _) = &self.layout {
                    planes.row_offsets(mip, layer, y, width, &mut row);
                }
                for x in 0..width {
                    let offset = match &self.layout {
                        GuestLayout::Planes(..) => row[x as usize],
                        GuestLayout::Volume(volume) => volume[mip].offset(x, y, layer),
                    } as usize;
                    if offset.checked_add(element).is_none_or(|end| end > size) {
                        return Err("image element outside guest footprint");
                    }
                    copy_element(offset, y as usize * pitch + x as usize * element, element);
                }
            }
            Ok(())
        };
        // Planes over 1 MiB in row bands on several threads.
        let threads = if row_bytes * height as usize >= 1 << 20 {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(16).min(height as usize)
        } else {
            1
        };
        if threads <= 1 {
            rows(0..height)?;
        } else {
            let per = height.div_ceil(threads as u32);
            std::thread::scope(|scope| {
                let bands: Vec<_> = (0..height).step_by(per as usize)
                    .map(|y0| scope.spawn({ let rows = &rows; move || rows(y0..(y0 + per).min(height)) }))
                    .collect();
                bands.into_iter().try_for_each(|b| b.join().unwrap())
            })?;
        }
        Ok(row_bytes)
    }
}

/// A byte buffer the row bands of one copy write through (each band its own bytes).
#[derive(Clone, Copy)]
struct SharedBytes(*mut u8);
// SAFETY: only `transfer_plane`'s copies use it, which write disjoint bytes from each thread.
unsafe impl Send for SharedBytes {}
unsafe impl Sync for SharedBytes {}

impl SharedBytes {
    /// # Safety
    /// `at` is inside the buffer.
    unsafe fn at(self, at: usize) -> *mut u8 {
        unsafe { self.0.add(at) }
    }
}

/// DS_NATIVE_BC_LINEAR=1: gfx12 shadows keep BC blocks instead of decoding them (WRIG 06:10Z,
/// the rig's GTT is nearly full). Opt-in until the GPU fixture proves the sampled texels.
fn bc_linear_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BC_LINEAR").as_deref() == Ok("1"))
}

/// The host block format of a guest BC1-7 format (gfx10 169..=182 are gfx11/12 109..=122).
fn block_host_format(guest: u16) -> Option<HostImageFormat> {
    use HostImageFormat::*;
    Some(match guest {
        169 => Bc1Unorm, 170 => Bc1Srgb, 171 => Bc2Unorm, 172 => Bc2Srgb, 173 => Bc3Unorm, 174 => Bc3Srgb,
        175 => Bc4Unorm, 176 => Bc4Snorm, 177 => Bc5Unorm, 178 => Bc5Snorm, 179 => Bc6Ufloat, 180 => Bc6Sfloat,
        181 => Bc7Unorm, 182 => Bc7Srgb,
        _ => return None,
    })
}

/// "native linear format N": the guest format the shadow has no host format for, named in
/// the skip table (one leaked string per format).
fn unmapped_format(guest: u16) -> &'static str {
    static NAMES: std::sync::Mutex<Vec<(u16, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(&(_, name)) = names.iter().find(|(g, _)| *g == guest) {
        return name;
    }
    let label = rdna::format::gfx10(guest).map_or("unknown", |f| f.name);
    let name: &'static str = Box::leak(format!("native linear format {guest} ({label})").into_boxed_str());
    names.push((guest, name));
    name
}

pub(crate) fn host_format(guest: u16) -> Option<HostImageFormat> {
    use HostImageFormat::*;
    Some(match guest {
        1 => R8Unorm,
        5 => R8Uint,
        7 => R16Unorm,
        11 => R16Uint,
        13 => R16Float,
        14 => Rg8Unorm,
        18 => Rg8Uint,
        20 => R32Uint,
        22 => R32Float,
        29 => Rg16Float,
        36 => R11G11B10Float,
        56 => Rgba8Unorm,
        60 => Rgba8Uint,
        62 => Rg32Uint,
        75 => Rgba32Uint,
        64 => Rg32Float,
        71 => Rgba16Float,
        77 => Rgba32Float,
        130 => Rgba8Srgb,
        2 => R8Snorm,
        15 => Rg8Snorm,
        23 => Rg16Unorm,
        24 => Rg16Snorm,
        27 => Rg16Uint,
        44 => Rgb10A2Unorm,
        50 => A2Bgr10Unorm,
        57 => Rgba8Snorm,
        65 => Rgba16Unorm,
        66 => Rgba16Snorm,
        69 => Rgba16Uint,
        128 => R8Srgb,
        129 => Rg8Srgb,
        _ => return None,
    })
}

/// Native linear storage for 2D views. GFX11 supports the default linear mip
/// and array strides. GFX12 uses a 128-byte rendering pitch and different
/// descriptor fields for the mip window.
pub struct LinearImagePlan {
    /// Block-compressed guest texels decoded into the host's plain format on upload.
    bc: Option<Bc>,
    /// The host holds the guest's BC blocks themselves (gfx12, `bc_linear_on`): read-only too.
    blocks: bool,
    usage: ImageUse,
    guest: GuestSurface,
    /// The surface write-back retiles into when not `guest`'s equation (`retile_in_host`).
    write_back_as: Option<GuestSurface>,
    host: HostImage2d,
    layout: surface::Layout,
    layers: u32,
    array: bool,
    cube: bool,
    volume: bool,
    view_words: [u32; 3],
}

impl LinearImagePlan {
    pub fn new(gfx: GfxLevel, texture: GuestTexture, guest_pipes_log2: Option<u32>) -> Result<Self, &'static str> {
        Self::new_with(gfx, texture, guest_pipes_log2, None)
    }

    /// `new` over guest bytes in the host's own GFX11 equation when `host` is given
    /// (`GuestSurface::plan_with`): upload detiles and write-back retiles with it.
    pub fn new_with(gfx: GfxLevel, texture: GuestTexture, guest_pipes_log2: Option<u32>, host: Option<surface::Gfx11Swizzle>) -> Result<Self, &'static str> {
        Self::plan(gfx, texture, guest_pipes_log2, host, bc_linear_on())
    }

    /// `keep_blocks`: on gfx12, BC textures keep their blocks (`bc_linear_on`).
    pub fn with_blocks(gfx: GfxLevel, texture: GuestTexture, guest_pipes_log2: Option<u32>, keep_blocks: bool) -> Result<Self, &'static str> {
        Self::plan(gfx, texture, guest_pipes_log2, None, keep_blocks)
    }

    fn plan(gfx: GfxLevel, texture: GuestTexture, guest_pipes_log2: Option<u32>, host: Option<surface::Gfx11Swizzle>, keep_blocks: bool) -> Result<Self, &'static str> {
        let [_, w1, _, w3, w4, w5, ..] = texture.words;
        let kind = w3 >> 28;
        let levels = ((w5 >> 4) & 15) + 1;
        let layers = if matches!(kind, 10 | 11 | 13) { (w4 & 8191) + 1 } else { 1 };
        // 3D: one mip, a stack of linear 2D slices (as the 2D array layout); on GFX12 too,
        // whose linear slices use the same 256-byte-row slice stride as its arrays.
        let volume = kind == 10 && levels == 1 && w4 >> 13 == 0;
        // Cubes (and cube arrays) address as 2D arrays of faces.
        if !(matches!(kind, 9 | 11 | 13) || volume) || (kind == 9 && w4 != 0) {
            return Err("native linear descriptor needs a plain 2D texture");
        }
        let min_lod = (w1 >> 8) & 4095;
        // gfx12 samples block formats from linear memory (addrlib gfx12: BC images take linear or
        // 2D modes): the blocks are copied as they are, a quarter to an eighth of the decoded bytes.
        let blocks = gfx.is_gfx12() && keep_blocks && block_host_format(texture.format()).is_some();
        let bc = if blocks { None } else { Bc::of(texture.format()) };
        let format = match (blocks, bc) {
            (true, _) => block_host_format(texture.format()).unwrap(),
            (false, Some(bc)) => bc.host_format(texture.format()),
            (false, None) => host_format(texture.format()).ok_or_else(|| unmapped_format(texture.format()))?,
        };
        let guest = GuestSurface::plan_with(texture, guest_pipes_log2, host)?;
        let (width, height) = texture.dimensions();
        let host_element = bc.map_or(guest.element_bytes, Bc::texel_bytes);
        let element_log2 = host_element.trailing_zeros();
        let layout = if blocks {
            // Elements are 4x4 blocks; mips shrink in blocks (ShiftCeil), rows pad to 128 bytes.
            surface::gfx12_linear(element_log2, width.div_ceil(4), height.div_ceil(4), levels)
        } else if gfx.is_gfx12() {
            surface::gfx12_linear(element_log2, width, height, levels)
        } else {
            surface::layout(0, element_log2, width, height, levels, false, 0).ok_or("native linear layout")?
        };
        let row_pitch = u64::from(layout.mips[0].pitch) * host_element as u64;
        let host = HostImage2d {
            va: 0, size: layout.size(layers), width, height, row_pitch,
            modifier: 0, format, dst_sel: (w3 & 4095) as u16,
        };
        host_image_2d_descriptor(gfx, host).ok_or("native linear descriptor shape")?;
        let view_words = [w3 & 0x000f_f000, w4, min_lod];
        Ok(Self { bc, blocks, usage: ImageUse::Texture, guest, write_back_as: None, host, layout, layers, array: matches!(kind, 11 | 13), cube: kind == 11, volume, view_words })
    }

    pub fn guest_range(&self) -> Range<u64> {
        self.guest.range()
    }

    pub(crate) fn for_use(mut self, usage: ImageUse) -> Self {
        self.usage = usage;
        self
    }

    /// For refusal logs: extent, host format, how BC is held, levels and layers.
    pub fn describe(&self) -> String {
        let bc = if self.blocks { " (BC blocks)" } else if self.bc.is_some() { " (BC decoded)" } else { "" };
        format!("{}x{} {:?}{bc} {} levels {} layers", self.host.width, self.host.height, self.host.format, self.layout.mips.len(), self.layers)
    }

    /// See [`GuestSurface::host_mode`].
    pub fn host_mode(&self) -> Option<u32> {
        self.guest.host_mode()
    }

    /// Write-back retiles in the host's own equation (as a native view writing the surface in
    /// place would leave it), so the surface is then host-tiled and in-place views read it.
    /// Unchanged (false) when `texture` has no host-equation plan over the same bytes.
    pub fn retile_in_host(&mut self, texture: GuestTexture, host: surface::Gfx11Swizzle) -> bool {
        if self.guest.host_mode().is_some() || self.bc.is_some() || self.blocks {
            return self.guest.host_mode().is_some();
        }
        match GuestSurface::plan_with(texture, None, Some(host)) {
            Ok(surface) if surface.range == self.guest.range && surface.host_mode.is_some() => {
                self.write_back_as = Some(surface);
                true
            }
            _ => false,
        }
    }

    /// The swizzle mode when write-back leaves the bytes in the host's own equation.
    pub fn written_host_mode(&self) -> Option<u32> {
        self.write_back_as.as_ref().map_or(self.guest.host_mode(), GuestSurface::host_mode)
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
            if self.volume {
                descriptor[3] = (descriptor[3] & !(15 << 28)) | (10 << 28);
                descriptor[4] = self.layers - 1;
            } else if self.array {
                descriptor[3] = (descriptor[3] & !(15 << 28)) | ((if self.cube { 11 } else { 13 }) << 28);
                descriptor[4] = array_window & 0x1fff_1fff;
            } else if levels != 0 {
                descriptor[4] = 0; // Multi-level textures use the default pitch at each mip.
            }
            descriptor[5] = (min_lod & 31) << 27;
            descriptor[6] = min_lod >> 5;
        } else {
            let levels = (self.layout.mips.len() - 1) as u32;
            descriptor[1] |= levels << 12;
            descriptor[4] = 0; // use the default per-level 128-byte row pitch
            if self.volume {
                // (DEPTH: the last slice; the row pitch stays the default.)
                descriptor[3] = (descriptor[3] & !(15 << 28)) | (10 << 28);
                descriptor[4] = self.layers - 1;
            } else if self.array {
                descriptor[3] = (descriptor[3] & !(15 << 28)) | (13 << 28);
            }
            descriptor = gfx12_shadow_view(descriptor, mip_window, array_window, min_lod);
        }
        Some(descriptor)
    }

    /// The caller supplies stable guest bytes after the source writers have retired.
    pub fn upload(self, device: &Arc<Device>, guest: &[u8]) -> Result<NativeImage, String> {
        let gfx = device.info.gfx.ok_or("image hardware level")?;
        let bytes = self.size() as usize;
        let (buffer, vram) = residency::shadow_buffer(device, &self)?;
        let descriptor = self.descriptor(gfx, buffer.va, buffer.size).ok_or("native image allocation VA")?;
        // Detiled straight into the new BO (CPU-mapped; no GPU use yet).
        // SAFETY: the mapping covers `buffer.size >= bytes`, and nothing else has the BO.
        let host = unsafe { std::slice::from_raw_parts_mut(buffer.cpu, bytes) };
        host.fill(0);
        self.copy_into(guest, host)?;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: sfence has no preconditions.
        unsafe { std::arch::x86_64::_mm_sfence() };
        Ok(NativeImage { plan: self, buffer, descriptor, allocation: None, pages_seen: false.into(), vram })
    }

    fn copy_back(&self, host: &[u8], guest: &mut [u8]) -> Result<(), &'static str> {
        self.copy_back_in(host, guest, true)
    }

    /// `copy_back`, in the guest's own equation unless `as_written` (`retile_in_host`).
    fn copy_back_in(&self, host: &[u8], guest: &mut [u8], as_written: bool) -> Result<(), &'static str> {
        if self.bc.is_some() || self.blocks {
            return Err("written block-compressed shadow");
        }
        let host = host.get(..self.size() as usize).ok_or("native image input size")?;
        let target = self.write_back_as.as_ref().filter(|_| as_written).unwrap_or(&self.guest);
        for layer in 0..self.layers {
            for (level, mip) in self.layout.mips.iter().enumerate() {
                let base = (self.layout.slice_size * u64::from(layer) + mip.offset) as usize;
                let pitch = mip.pitch as usize * self.guest.element_bytes;
                target.retile_plane(&host[base..], pitch, level, layer, guest)?;
            }
        }
        Ok(())
    }

    pub(crate) fn can_refresh_slices(&self) -> bool {
        self.bc.is_none() && !self.blocks && matches!(&self.guest.layout, GuestLayout::Planes(_, layers) if *layers > 1)
    }

    // Array slices contain complete mip chains, including shared tails.
    // Refresh every level of each touched slice, never split a tail.
    fn refresh_slices(&self, guest: &[u8], host: &mut [u8], pages: &[u64]) -> Result<bool, &'static str> {
        let GuestLayout::Planes(layout, layers) = &self.guest.layout else { return Ok(false) };
        if *layers < 2 || self.bc.is_some() || self.blocks || pages.is_empty() || pages.len() > 64 {
            return Ok(false);
        }
        let mut changed = false;
        for layer in 0..*layers {
            let start = self.guest.range.start + layout.slice_size * u64::from(layer);
            let end = start + layout.slice_size;
            if !pages.iter().any(|&p| p < end && start < p.saturating_add(4096)) { continue; }
            for (level, mip) in self.layout.mips.iter().enumerate() {
                let base = (self.layout.slice_size * u64::from(layer) + mip.offset) as usize;
                let pitch = mip.pitch as usize * self.guest.element_bytes;
                self.guest.detile_plane(guest, level, layer, &mut host[base..], pitch)?;
            }
            changed = true;
        }
        Ok(changed)
    }

    fn copy_into(&self, guest: &[u8], host: &mut [u8]) -> Result<(), &'static str> {
        let host = host.get_mut(..self.size() as usize).ok_or("native image output size")?;
        if let Some(bc) = self.bc {
            let texel = bc.texel_bytes();
            let mut blocks = Vec::new();
            for layer in 0..self.layers {
                for (level, mip) in self.layout.mips.iter().enumerate() {
                    let (bw, bh) = self.guest.extent(level, layer).ok_or("image subresource")?;
                    let block_pitch = bw as usize * self.guest.element_bytes;
                    blocks.clear();
                    blocks.resize(block_pitch * bh as usize, 0);
                    self.guest.detile_plane(guest, level, layer, &mut blocks, block_pitch)?;
                    let base = (self.layout.slice_size * u64::from(layer) + mip.offset) as usize;
                    let pitch = mip.pitch as usize * texel;
                    for by in 0..bh as usize {
                        for bx in 0..bw as usize {
                            let at = by * block_pitch + bx * self.guest.element_bytes;
                            let texels = bc.decode(&blocks[at..at + self.guest.element_bytes]);
                            for ty in 0..4 {
                                let y = by * 4 + ty;
                                if y >= mip.height as usize {
                                    break;
                                }
                                for tx in 0..4 {
                                    let x = bx * 4 + tx;
                                    if x >= mip.width as usize {
                                        break;
                                    }
                                    let o = base + y * pitch + x * texel;
                                    let t = (ty * 4 + tx) * 4;
                                    host.get_mut(o..o + texel).ok_or("native image output size")?.copy_from_slice(&texels[t..t + texel]);
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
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

/// Block-compressed formats decoded on the CPU into a plain host format (shadows only read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bc {
    Bc1,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc7,
}

impl Bc {
    fn of(guest: u16) -> Option<Self> {
        Some(match guest {
            169 | 170 => Self::Bc1,
            171 | 172 => Self::Bc2,
            173 | 174 => Self::Bc3,
            181 | 182 => Self::Bc7,
            175 => Self::Bc4,
            177 => Self::Bc5,
            _ => return None,
        })
    }

    fn host_format(self, guest: u16) -> HostImageFormat {
        match self {
            Self::Bc1 | Self::Bc2 | Self::Bc3 | Self::Bc7 if guest & 1 == 0 => HostImageFormat::Rgba8Srgb,
            Self::Bc1 | Self::Bc2 | Self::Bc3 | Self::Bc7 => HostImageFormat::Rgba8Unorm,
            Self::Bc4 => HostImageFormat::R8Unorm,
            Self::Bc5 => HostImageFormat::Rg8Unorm,
        }
    }

    fn texel_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc2 | Self::Bc3 | Self::Bc7 => 4,
            Self::Bc4 => 1,
            Self::Bc5 => 2,
        }
    }

    /// The 16 texels of one block, row-major, 4 bytes each (the host format's bytes first).
    fn decode(self, block: &[u8]) -> [u8; 64] {
        let mut out = [0u8; 64];
        match self {
            Self::Bc1 => bc1(&block[..8], false, &mut out),
            Self::Bc2 => {
                bc1(&block[8..16], true, &mut out);
                // Explicit 4-bit alpha, texel 0 in the low nibble.
                (0..16).for_each(|i| out[i * 4 + 3] = ((block[i / 2] >> (4 * (i % 2))) & 15) * 17);
            }
            Self::Bc7 => out = bc7::decode(block),
            Self::Bc3 => {
                bc1(&block[8..16], true, &mut out);
                let a = bc4(&block[..8]);
                (0..16).for_each(|i| out[i * 4 + 3] = a[i]);
            }
            Self::Bc4 => {
                let r = bc4(&block[..8]);
                (0..16).for_each(|i| out[i * 4] = r[i]);
            }
            Self::Bc5 => {
                let (r, g) = (bc4(&block[..8]), bc4(&block[8..16]));
                (0..16).for_each(|i| {
                    out[i * 4] = r[i];
                    out[i * 4 + 1] = g[i];
                });
            }
        }
        out
    }
}

/// One BC4 (unsigned) channel block: two endpoints, 3-bit indices.
fn bc4(b: &[u8]) -> [u8; 16] {
    let (r0, r1) = (u32::from(b[0]), u32::from(b[1]));
    let mut palette = [0u8; 8];
    palette[0] = r0 as u8;
    palette[1] = r1 as u8;
    if r0 > r1 {
        for i in 1..7u32 {
            palette[i as usize + 1] = (((7 - i) * r0 + i * r1 + 3) / 7) as u8;
        }
    } else {
        for i in 1..5u32 {
            palette[i as usize + 1] = (((5 - i) * r0 + i * r1 + 2) / 5) as u8;
        }
        palette[6] = 0;
        palette[7] = 255;
    }
    let bits = b[2..8].iter().rev().fold(0u64, |a, &v| a << 8 | u64::from(v));
    std::array::from_fn(|i| palette[((bits >> (3 * i)) & 7) as usize])
}

/// One BC1 colour block into RGBA8 (`opaque`: BC2/BC3's colour, always four colours).
fn bc1(b: &[u8], opaque: bool, out: &mut [u8; 64]) {
    let (c0, c1) = (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]));
    let rgb = |c: u16| {
        let (r, g, bl) = (u32::from(c >> 11), u32::from((c >> 5) & 63), u32::from(c & 31));
        [(r << 3 | r >> 2), (g << 2 | g >> 4), (bl << 3 | bl >> 2)]
    };
    let (a, z) = (rgb(c0), rgb(c1));
    let mut palette = [[0u32, 0, 0, 255]; 4];
    palette[0] = [a[0], a[1], a[2], 255];
    palette[1] = [z[0], z[1], z[2], 255];
    if opaque || c0 > c1 {
        for k in 0..3 {
            palette[2][k] = (2 * a[k] + z[k] + 1) / 3;
            palette[3][k] = (a[k] + 2 * z[k] + 1) / 3;
        }
    } else {
        for k in 0..3 {
            palette[2][k] = (a[k] + z[k]) / 2;
        }
        palette[3] = [0, 0, 0, 0];
    }
    let bits = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    for i in 0..16 {
        let c = palette[((bits >> (2 * i)) & 3) as usize];
        out[i * 4..i * 4 + 4].copy_from_slice(&[c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]);
    }
}

/// Restore a guest view window on a GFX12 linear shadow descriptor. A cached
/// allocation may be shared by views with different mip/layer windows.
pub(crate) fn gfx12_shadow_view(
    mut descriptor: [u32; 8], mip_window: u32, array_window: u32, min_lod: u32,
) -> [u32; 8] {
    let first = (mip_window >> 12) & 15;
    let last = (mip_window >> 16) & 15;
    descriptor[1] = (descriptor[1] & !(31 << 25)) | (first << 25);
    descriptor[3] = (descriptor[3] & !(31 << 15)) | (last << 15);
    if matches!(descriptor[3] >> 28, 11 | 13) {
        descriptor[4] = array_window & 0x1fff_1fff;
    }
    descriptor[5] = (descriptor[5] & !(63 << 26)) | ((min_lod & 63) << 26);
    descriptor[6] = (descriptor[6] & !127) | ((min_lod >> 6) & 127);
    descriptor
}

/// Whether a plain single-level shadow of (width, height, row pitch, texel bytes, buffer size)
/// can stand for a private colour backing of (width, height, texel bytes).
pub(crate) fn linear_colour_fit(plain: bool, (w, h, pitch, elem, size): (u32, u32, u64, u64, u64), (width, height, bytes): (u32, u32, u64)) -> bool {
    plain && w == width && h == height && elem == bytes && pitch == u64::from(width) * bytes
        && pitch.checked_mul(u64::from(height)).is_some_and(|n| n <= size)
}

pub struct NativeImage {
    plan: LinearImagePlan,
    buffer: GpuBuf,
    descriptor: [u32; 8],
    allocation: Option<residency::Allocation>,
    /// The guest pages it was uploaded from are recorded, for its write-back.
    pages_seen: std::sync::atomic::AtomicBool,
    /// In the card's own memory, which the CPU reads very slowly.
    vram: bool,
}

impl NativeImage {
    pub(crate) fn vram_extent(&self) -> Option<(u32, u32)> {
        self.vram.then_some((self.plan.host.width, self.plan.host.height))
    }


    pub(crate) fn refresh_slices(&mut self, guest: &[u8], pages: &[u64]) -> bool {
        // SAFETY: exclusive ownership, including no in-flight GPU keeps.
        let host = unsafe { std::slice::from_raw_parts_mut(self.buffer.cpu, self.plan.size() as usize) };
        let refreshed = self.plan.refresh_slices(guest, host, pages).unwrap_or(false);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: sfence has no preconditions.
        unsafe { std::arch::x86_64::_mm_sfence() };
        refreshed
    }

    pub(crate) fn pages_seen(&self) -> bool {
        self.pages_seen.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn set_pages_seen(&self) {
        self.pages_seen.store(true, std::sync::atomic::Ordering::Release);
    }

    /// The caller keeps the image alive through its last submitted ticket.
    pub fn descriptor(&self) -> [u32; 8] {
        self.descriptor
    }

    /// Retiles every level and layer of the image's texels (the GPU done with it) into the
    /// guest's bytes of `guest_range` (standalone overhaul; `write_back` is the proved form).
    pub fn write_back_all(&self, guest: &mut [u8]) -> Result<(), String> {
        self.count_vram_read();
        // SAFETY: the mapping covers the plan's size; the GPU is done with the BO (the caller's
        // retirement), and only this copy reads it now.
        let host = unsafe { std::slice::from_raw_parts(self.buffer.cpu, self.plan.size() as usize) };
        self.trace_movie_plane(host);
        self.plan.copy_back(host, guest).map_err(str::to_owned)
    }

    fn count_vram_read(&self) {
        if self.vram {
            crate::engine::time("shadow: CPU read of video memory", std::time::Duration::ZERO);
        }
    }

    fn trace_movie_plane(&self, bytes: &[u8]) {
        use std::sync::{OnceLock, atomic::{AtomicU32, Ordering}};
        static ENABLED: OnceLock<bool> = OnceLock::new();
        static COUNT: AtomicU32 = AtomicU32::new(0);
        if !*ENABLED.get_or_init(|| std::env::var("DS_NATIVE_MOVIE_PLANE_STATS").as_deref() == Ok("1")) {
            return;
        }
        let h = self.plan.host;
        let channels = match (h.format, h.width, h.height) {
            (HostImageFormat::R8Unorm, 3840, 2160) => 1,
            (HostImageFormat::Rg8Unorm, 1920, 1080) => 2,
            _ => return,
        };
        let capture = COUNT.fetch_add(1, Ordering::Relaxed);
        if self.plan.layers != 1 || self.plan.layout.mips.len() != 1 || capture >= 32 {
            return;
        }
        let (mut min, mut max, mut sums) = ([255u8; 2], [0u8; 2], [0u32; 2]);
        for y in 0..16 {
            let row = (y * (h.height - 1) / 15) as usize * h.row_pitch as usize;
            for x in 0..16 {
                let pixel = row + (x * (h.width - 1) / 15) as usize * channels;
                for channel in 0..channels {
                    let v = bytes[pixel + channel];
                    min[channel] = min[channel].min(v);
                    max[channel] = max[channel].max(v);
                    sums[channel] += u32::from(v);
                }
            }
        }
        eprintln!("native completed movie plane {:#x} host {:#x} {}x{}: sample min {:?} max {:?} sum {:?}",
            self.guest_range().start, self.buffer.va, h.width, h.height,
            &min[..channels], &max[..channels], &sums[..channels]);
        static DUMP_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        if let Some(dir) = DUMP_DIR.get_or_init(|| std::env::var_os("DS_NATIVE_MOVIE_PLANE_DUMP").map(Into::into)) {
            // Pair the samples by guest address and frame order. Both planes
            // are reduced to the same grid, and each chroma texel keeps both bytes.
            let mut samples = Vec::with_capacity(320 * 180 * channels);
            for y in 0..180 {
                let row = (y * h.height as usize / 180) * h.row_pitch as usize;
                for x in 0..320 {
                    let pixel = row + (x * h.width as usize / 320) * channels;
                    samples.extend_from_slice(&bytes[pixel..pixel + channels]);
                }
            }
            let name = format!("{:02}-{:x}-{channels}.raw", capture, self.guest_range().start);
            if let Err(error) = std::fs::write(dir.join(name), samples) {
                eprintln!("native movie plane capture: {error}");
            }
        }
    }

    /// `write_back_all` in the equation the guest's CPU reads (a guest-CPU reader's
    /// write-back): the upload's (`host_mode`), not `retile_in_host`'s.
    pub fn write_back_all_for_cpu(&self, guest: &mut [u8]) -> Result<(), String> {
        self.count_vram_read();
        // SAFETY: as write_back_all.
        let host = unsafe { std::slice::from_raw_parts(self.buffer.cpu, self.plan.size() as usize) };
        self.plan.copy_back_in(host, guest, false).map_err(str::to_owned)
    }

    pub fn guest_range(&self) -> Range<u64> {
        self.plan.guest_range()
    }

    /// See [`GuestSurface::host_mode`].
    pub fn host_mode(&self) -> Option<u32> {
        self.plan.host_mode()
    }

    /// See [`LinearImagePlan::written_host_mode`].
    pub fn written_host_mode(&self) -> Option<u32> {
        self.plan.written_host_mode()
    }

    /// The address a linear colour target over this shadow renders at: a plain 2D image (not
    /// an array, volume or block-compressed copy), whose first mip starts the buffer with the
    /// host's linear pitch (the one the CB derives from the width). None: not renderable.
    /// Its buffer as a GFX12 linear colour target of `width`×`height` texels of `bytes`
    /// (a private colour backing's shape): one plain 2D level, rows of exactly `width` texels.
    pub fn linear_colour_va(&self, width: u32, height: u32, bytes: u64) -> Option<u64> {
        let p = &self.plan;
        linear_colour_fit(!p.array && !p.cube && !p.volume && p.bc.is_none() && p.layout.mips.len() == 1,
            (p.host.width, p.host.height, p.host.row_pitch, p.guest.element_bytes as u64, self.buffer.size), (width, height, bytes))
            .then_some(self.buffer.va)
    }

    pub fn colour_target_va(&self) -> Option<u64> {
        (!self.plan.array && !self.plan.volume && self.plan.bc.is_none() && !self.plan.blocks).then_some(self.buffer.va)
    }

    pub(crate) fn array_colour_va(&self, layer: u32) -> Option<u64> {
        let p = &self.plan;
        if !p.array || p.cube || p.bc.is_some() || p.blocks || layer >= p.layers || p.layout.mips.len() != 1
            || p.host.row_pitch != u64::from(p.host.width) * 4 || p.host.row_pitch % 256 != 0
            || p.layout.slice_size != p.host.row_pitch * u64::from(p.host.height)
            || p.size() > self.buffer.size {
            return None;
        }
        self.buffer.va.checked_add(p.layout.slice_size.checked_mul(u64::from(layer))?)
    }

    /// For diagnosis: "BASE-WxH-pPITCH-sSLICE-xLAYERS-fFORMAT-vVA" (guest base and format, host
    /// layout and address), and the host bytes.
    pub(crate) fn dump(&self) -> (String, Vec<u8>) {
        let p = &self.plan;
        let mut bytes = vec![0; p.size().min(self.buffer.size) as usize];
        self.buffer.read(0, &mut bytes);
        (format!("{:x}-{}x{}-p{}-s{}-x{}-f{}-v{:x}", p.guest_range().start, p.host.width, p.host.height, p.host.row_pitch,
            p.layout.slice_size, p.layers, (p.view_words[0] >> 20) & 0x1ff, self.buffer.va), bytes)
    }

    pub(crate) fn host_va(&self) -> u64 {
        self.buffer.va
    }

    /// The plan's `describe` (extent, host format, BC held how, levels, layers).
    pub fn describe(&self) -> String {
        self.plan.describe()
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
    fn gfx12_keeps_bc_blocks_linear_at_a_quarter_of_the_decoded_bytes() {
        let bc7 = [0x11057000, 0xcb500000, 0x81ffc1ff, 0x90900fac, 0, 0x020000b0, 0xb5, 0];
        let decoded = LinearImagePlan::with_blocks(GfxLevel::Gfx12, GuestTexture::decode(bc7), Some(4), false).unwrap();
        let kept = LinearImagePlan::with_blocks(GfxLevel::Gfx12, GuestTexture::decode(bc7), Some(4), true).unwrap();
        assert!(kept.blocks && kept.bc.is_none() && !decoded.blocks && decoded.bc.is_some());
        assert_eq!(kept.host.format, HostImageFormat::Bc7Unorm);
        assert_eq!(kept.describe(), "2048x2048 Bc7Unorm (BC blocks) 12 levels 1 layers");
        assert!(decoded.describe().contains("Rgba8Unorm (BC decoded)"));
        // 2048x2048 BC7: 512x512 blocks of 16 bytes, rows 8192 bytes (already 128-aligned).
        assert_eq!(kept.host.row_pitch, 512 * 16);
        assert_eq!(kept.layout.mips[0].pitch, 512);
        assert_eq!(kept.layout.mips[11].pitch, 8, "a 1x1 mip is one block, padded to 128 bytes");
        assert!(decoded.size() > 3 * kept.size() + kept.size() * 9 / 10, "RGBA8 is about four times BC7 (small mips pad)");
        // The T# keeps the texel extent and the BC7 format; it fits the allocation.
        let d = kept.descriptor(GfxLevel::Gfx12, 0x10_0000_0000, kept.size()).unwrap();
        assert_eq!((d[1] >> 17) & 0xff, 121, "GFX12 BC7_UNORM");
        assert_eq!((d[1] >> 30) | (d[2] & 0x3fff) << 2, 2047, "width in texels");
        // Never written back, never a colour target.
        assert_eq!(kept.copy_back(&vec![0; kept.size() as usize], &mut []), Err("written block-compressed shadow"));
        // gfx11 keeps decoding; non-BC formats are unchanged.
        assert!(LinearImagePlan::with_blocks(GfxLevel::Gfx11_5, GuestTexture::decode(bc7), Some(4), true).unwrap().bc.is_some());
        // BC6H, which nothing decodes, is admitted only as blocks.
        let mut bc6 = bc7;
        bc6[1] = (bc6[1] & !(0x1ff << 20)) | 179 << 20;
        assert!(LinearImagePlan::with_blocks(GfxLevel::Gfx12, GuestTexture::decode(bc6), Some(4), false).is_err());
        assert_eq!(LinearImagePlan::with_blocks(GfxLevel::Gfx12, GuestTexture::decode(bc6), Some(4), true).unwrap().host.format, HostImageFormat::Bc6Ufloat);
    }

    #[test]
    fn des_menu_bc_textures_plan_linear_shadows() {
        // The DeS main menu's refused T#s (r15): BC7 with LOD_HDW_CNT_EN and a counter bank, and
        // BC1 sRGB with a counter bank; both 2048x2048, 12 mips, 64KB_S.
        let bc7 = [0x11057000, 0xcb500000, 0x81ffc1ff, 0x90900fac, 0, 0x020000b0, 0xb5, 0];
        let bc1 = [0x1127a000, 0xcaa00000, 0x81ffc1ff, 0x90900fac, 0, 0x000000b0, 3, 0];
        for words in [bc7, bc1] {
            let plan = LinearImagePlan::new(GfxLevel::Gfx11_5, GuestTexture::decode(words), Some(4));
            assert!(plan.is_ok(), "{words:08x?}: {:?}", plan.err());
        }
        // Sparse (PRT_DEFAULT) and DCC still refuse.
        let mut prt = bc7;
        prt[5] |= 1 << 26;
        assert_eq!(LinearImagePlan::new(GfxLevel::Gfx11_5, GuestTexture::decode(prt), Some(4)).err(), Some("image sparse or auxiliary data"));
        let mut dcc = bc7;
        dcc[6] |= 1 << 21;
        assert!(LinearImagePlan::new(GfxLevel::Gfx11_5, GuestTexture::decode(dcc), Some(4)).is_err());
        // BC2: explicit alpha nibbles over an opaque BC1 colour block.
        let mut block = [0u8; 16];
        block[0] = 0xf0; // texel 0 alpha 0, texel 1 alpha 15
        block[8..10].copy_from_slice(&0xffffu16.to_le_bytes()); // colour 0 white, indices 0
        let texels = Bc::Bc2.decode(&block);
        assert_eq!(&texels[..8], &[255, 255, 255, 0, 255, 255, 255, 255]);
    }

    #[test]
    fn shadow_formats_are_the_shims_and_keep_the_guest_element_size() {
        let mut mapped = 0;
        for guest in 1..=255u16 {
            let Some(host) = host_format(guest) else {
                assert!(unmapped_format(guest).starts_with(&format!("native linear format {guest} (")));
                continue;
            };
            mapped += 1;
            // The T# shim converts the same guest format to the same host number.
            let mut words = SW9_R16;
            words[1] = (words[1] & !(0x1ff << 20)) | u32::from(guest) << 20;
            let shim = rdna::reenc::gfx11_host_tsharp(&words).expect("the shim converts every shadow format");
            assert_eq!((shim[1] >> 20) & 0x1ff, host as u32, "guest format {guest}");
            // A linear shadow copies elements: the sizes must agree.
            assert_eq!(host.texel_bytes(), u64::from(rdna::format::gfx10(guest).unwrap().bytes()), "guest format {guest}");
        }
        assert_eq!(mapped, 32);
        assert!(std::ptr::eq(unmapped_format(181), unmapped_format(181)), "one string per format");
        assert_eq!(unmapped_format(181), "native linear format 181 (BC7_UNORM)");
    }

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
    fn threaded_rows_match_the_element_offsets() {
        // 1024x1024 RGBA8 SW27 (4 MiB: the row-band threads run), guest pipes 16.
        let words = [0x0300_0000, 0xc380_0000, 0x00ff_c0ff, 0x91b0_0fac, 0, 0x0070_0000, 0, 0];
        let surface = GuestSurface::plan(GuestTexture::decode(words), Some(4)).unwrap();
        let GuestLayout::Planes(planes, _) = &surface.layout else { panic!("2D plane") };
        let span = (surface.range.end - surface.range.start) as usize;
        let pitch = 1024 * 4;
        let linear: Vec<u8> = (0..1024u32 * 1024).flat_map(|i| (i.wrapping_mul(2_654_435_761)).to_le_bytes()).collect();
        let mut tiled = vec![0u8; span];
        surface.retile_plane(&linear, pitch, 0, 0, &mut tiled).unwrap();
        for y in 0..1024u32 {
            for x in 0..1024u32 {
                let o = planes.offset(0, 0, x, y) as usize;
                let at = (y * 1024 + x) as usize * 4;
                assert_eq!(&tiled[o..o + 4], &linear[at..at + 4], "({x}, {y})");
            }
        }
        let mut back = vec![0u8; linear.len()];
        surface.detile_plane(&tiled, 0, 0, &mut back, pitch).unwrap();
        assert!(back == linear);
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
    fn dirty_array_slice_matches_full_upload_including_tail() {
        let mut words = SW9_R16;
        words[1] = 0xc160_0000;
        words[3] = 0xd092_1204;
        words[4] = 1;
        words[5] |= 2 << 4;
        let plan = LinearImagePlan::new(GfxLevel::Gfx11_5, GuestTexture::decode(words), None).unwrap();
        let r = plan.guest_range();
        let mut guest = vec![3; (r.end - r.start) as usize];
        let mut host = vec![0; plan.size() as usize];
        plan.copy_into(&guest, &mut host).unwrap();
        let mid = guest.len() / 2;
        guest[mid..].fill(9);
        let pages = (r.start + mid as u64..r.end).step_by(4096).collect::<Vec<_>>();
        assert!(plan.refresh_slices(&guest, &mut host, &pages).unwrap());
        let mut full = vec![0; host.len()];
        plan.copy_into(&guest, &mut full).unwrap();
        assert_eq!(host, full);
        assert!(!plan.refresh_slices(&guest, &mut host, &[]).unwrap());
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

    /// The evo's (gfx1151, GB_ADDR_CONFIG 0x343) own 64KB_R_X layout of a 512x256 RGBA8 image,
    /// as RADV wrote it with the gfx11 64KB_R_X modifier (tests/gpu.rs host_64kb_r_x_equation's
    /// raw dump: an XOR-linear map; these are its byte offsets per coordinate bit). The host
    /// plan reproduces every texel; no guest (gfx10) pipe count reproduces it.
    #[test]
    fn host_gfx11_plan_matches_the_evo_64kb_r_x_layout() {
        let xs = [0x4, 0x10, 0x40, 0x800, 0x200, 0x8000, 0x2400, 0x14100, 0x20000u64];
        let ys = [0x8, 0x20, 0x80, 0x1000, 0x300, 0x400, 0xc000, 0x42100u64];
        let expect = |x: u32, y: u32| (0..9).filter(|k| x >> k & 1 != 0).fold(0, |a, k| a ^ xs[k])
            ^ (0..8).filter(|k| y >> k & 1 != 0).fold(0, |a, k| a ^ ys[k]);
        let (w, h) = (512u32, 256u32);
        let words = [0x0400_0000, (60 << 20) | ((w - 1) << 30), ((w - 1) >> 2) | ((h - 1) << 14), (9 << 28) | (27 << 20) | 0xfac, 0, 0, 0, 0];
        let host = Gfx11Swizzle::from_gb_addr_config(0x343).unwrap();
        assert_eq!(host, Gfx11Swizzle { pipes_log2: 3, pkrs_log2: 3 });
        let linear: Vec<u8> = (0..h).flat_map(|y| (0..w).flat_map(move |x| [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8])).collect();
        let tiled_by = |host: Option<Gfx11Swizzle>, pipes: Option<u32>| {
            let surface = GuestSurface::plan_with(GuestTexture::decode(words), pipes, host).unwrap();
            let mut tiled = vec![0u8; (surface.range.end - surface.range.start) as usize];
            surface.retile_plane(&linear, (w * 4) as usize, 0, 0, &mut tiled).unwrap();
            tiled
        };
        let exact = |tiled: &[u8]| (0..h).all(|y| (0..w).all(|x| {
            let at = expect(x, y) as usize;
            tiled[at..at + 4] == [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8]
        }));
        assert!(exact(&tiled_by(Some(host), None)));
        assert!(exact(&tiled_by(Some(host), Some(4))), "the host equation wins over a guest pipe count");
        assert!((0..=5).all(|pipes| !exact(&tiled_by(None, Some(pipes)))));
        // Unknown topologies and modes refuse.
        assert!(Gfx11Swizzle::from_gb_addr_config(0x003).is_none(), "8 pipes, 1 packer: no addrlib row");
        assert!(Gfx11Swizzle::from_gb_addr_config(0x007).is_none());
        let mut multi = words;
        multi[5] = 1 << 4;
        assert!(GuestSurface::plan_with(GuestTexture::decode(multi), None, Some(host)).is_err());
    }

    /// A written shadow uploaded from guest-equation bytes goes back in the host's equation
    /// after `retile_in_host`: the evo's measured 64KB_R_X layout, texel for texel.
    #[test]
    fn written_shadow_retiles_in_the_host_equation() {
        let xs = [0x4, 0x10, 0x40, 0x800, 0x200, 0x8000, 0x2400, 0x14100, 0x20000u64];
        let ys = [0x8, 0x20, 0x80, 0x1000, 0x300, 0x400, 0xc000, 0x42100u64];
        let expect = |x: u32, y: u32| (0..9).filter(|k| x >> k & 1 != 0).fold(0, |a, k| a ^ xs[k])
            ^ (0..8).filter(|k| y >> k & 1 != 0).fold(0, |a, k| a ^ ys[k]);
        let (w, h) = (512u32, 256u32);
        let words = [0x0400_0000, (60 << 20) | ((w - 1) << 30), ((w - 1) >> 2) | ((h - 1) << 14), (9 << 28) | (27 << 20) | 0xfac, 0, 0, 0, 0];
        let texture = GuestTexture::decode(words);
        let host = Gfx11Swizzle::from_gb_addr_config(0x343).unwrap();
        let linear: Vec<u8> = (0..h).flat_map(|y| (0..w).flat_map(move |x| [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8])).collect();
        let mut plan = LinearImagePlan::new(GfxLevel::Gfx11_5, texture, Some(4)).unwrap();
        let mut guest = vec![0u8; (plan.guest.range.end - plan.guest.range.start) as usize];
        plan.guest.retile_plane(&linear, (w * 4) as usize, 0, 0, &mut guest).unwrap();
        let mut shadow = vec![0u8; plan.size() as usize];
        plan.copy_into(&guest, &mut shadow).unwrap();
        assert_eq!(plan.written_host_mode(), None);
        assert!(plan.retile_in_host(texture, host));
        assert_eq!((plan.host_mode(), plan.written_host_mode()), (None, Some(27)));
        // (For the guest's CPU: its own equation, the bytes it started from.)
        let mut cpu = vec![0u8; guest.len()];
        plan.copy_back_in(&shadow, &mut cpu, false).unwrap();
        assert!(cpu == guest);
        let mut back = vec![0u8; guest.len()];
        plan.copy_back(&shadow, &mut back).unwrap();
        assert!((0..h).all(|y| (0..w).all(|x| {
            let at = expect(x, y) as usize;
            back[at..at + 4] == [x as u8, (x >> 8) as u8, y as u8, (y >> 8) as u8]
        })));
    }

    #[test]
    fn gfx12_volume_shadow_is_a_linear_3d_view_of_its_slices() {
        // The rig's RGBA16F 214x120x72 volume (CS 308936600): a 3D, one-mip, linear shadow.
        let mut words = SW9_R16;
        words[1] = 0xc470_0000 | (1 << 30); // RGBA16_FLOAT (71), width-1 low bits.
        let (w, h, d) = (214u32, 120u32, 72u32);
        words[1] = (words[1] & 0x3fff_ffff) | ((w - 1) << 30);
        words[2] = ((w - 1) >> 2) | ((h - 1) << 14);
        words[3] = (words[3] & 0x0fff_ffff) | (10 << 28);
        words[4] = d - 1;
        words[5] &= !(15 << 4);
        let texture = GuestTexture::decode(words);
        assert_eq!(texture.format(), 71);
        let plan = LinearImagePlan::new(GfxLevel::Gfx12, texture, None).unwrap();
        assert!(plan.volume);
        assert_eq!(plan.layers, d);
        let desc = plan.descriptor(GfxLevel::Gfx12, 0x8000_0000, plan.size()).unwrap();
        assert_eq!(desc[3] >> 28, 10);
        assert_eq!(desc[4], d - 1);
        // 214 RGBA16F texels: 1712 bytes, 1792 at both the 128- and 256-byte row alignments.
        assert_eq!(plan.layout.mips[0].pitch * 8, 1792);
        assert_eq!(plan.layout.slice_size, 1792 * 120);
        assert_eq!(plan.size(), 1792 * 120 * u64::from(d));
        // GFX11 keeps its existing 3D view.
        let plan = LinearImagePlan::new(GfxLevel::Gfx11_5, texture, None).unwrap();
        let desc = plan.descriptor(GfxLevel::Gfx11_5, 0x8000_0000, plan.size()).unwrap();
        assert_eq!((desc[3] >> 28, desc[4]), (10, d - 1));
    }

    #[test]
    fn gfx12_shadow_keeps_captured_sw5_rg8_uint_typed() {
        let words = [0x04625020, 0xc120_0000, 0x010d_c1df, 0x9050_022c, 0, 0x0070_0000, 0, 0];
        let plan = LinearImagePlan::new(GfxLevel::Gfx12, GuestTexture::decode(words), None).unwrap();
        let desc = plan.descriptor(GfxLevel::Gfx12, 0x8000_0000, plan.size()).unwrap();
        assert_eq!((desc[1] >> 17) & 255, 18);
        assert_eq!((desc[3] >> 20) & 31, 0);
        assert_eq!(desc[3] & 4095, 0x22c);
        assert_eq!(plan.guest.element_bytes, 2);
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
        let alternate = gfx12_shadow_view(desc, 0, 1, 0);
        assert_eq!(alternate, [0x800000, 0xc02c2000, 0x0005c00b, 0xd0000204, 1, 0, 0, 0]);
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

#[cfg(test)]
mod bc_tests {
    use super::*;

    #[test]
    fn bc4_and_bc1_blocks_decode() {
        // Texel 0 index 0 (255), texel 1 index 1 (0), texel 2 index 2 (6/7 of 255).
        let indices: u64 = 0 | 1 << 3 | 2 << 6;
        let mut b = [255u8, 0, 0, 0, 0, 0, 0, 0];
        b[2..8].copy_from_slice(&indices.to_le_bytes()[..6]);
        let r = bc4(&b);
        assert_eq!(&r[..3], &[255, 0, 219]);
        // r0 <= r1: six colours plus 0 and 255.
        let mut b = [10u8, 20, 0, 0, 0, 0, 0, 0];
        b[2..8].copy_from_slice(&((6u64 | 7 << 3).to_le_bytes()[..6]));
        assert_eq!(&bc4(&b)[..2], &[0, 255]);
        // BC1: white and black endpoints, indices 0,1,2,3 in the first row.
        let mut out = [0u8; 64];
        bc1(&[0xff, 0xff, 0, 0, 0b1110_0100, 0, 0, 0], false, &mut out);
        assert_eq!(&out[..16], &[255, 255, 255, 255, 0, 0, 0, 255, 170, 170, 170, 255, 85, 85, 85, 255]);
        let texels = Bc::Bc5.decode(&[255, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&texels[..2], &[255, 0]);
    }
}
