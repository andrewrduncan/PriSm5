//! Private depth and stencil surfaces for GFX12 draws. GFX12 has no linear depth and none of the
//! guest's tiled ones, so each guest surface gets its own allocation in the 64 KiB 2D mode,
//! without HiZ. It holds what native draws left there: a guest clear (of the metadata, or by a
//! draw with the clear bits) becomes a fill, and shaders that read the guest surface read it.
use super::*;
use crate::native_images::attachments::DepthRegs;
use crate::native_images::{host_format, GuestTexture};
use crate::pm4::gfx12_state::{self, DepthTarget};
use crate::pm4::{Dispatch, Ib};
use crate::program::graphics::{host_image_2d_descriptor, HostImage2d};

const BLOCK: u64 = 1 << 16;

/// (guest depth base, guest stencil base, width, height, Z format: 0 none, 1 D16, 3 D32).
pub(super) type Key = (u64, u64, u32, u32, u32);

pub(super) struct Surface {
    buffer: GpuBuf,
    stencil_offset: u64,
    htile: Option<(u64, u64)>,
    /// STENCIL_INFO.TILE_STENCIL_DISABLE: the metadata holds no stencil state.
    z_only: bool,
    /// Planes to fill before the next draw.
    clear_z: bool,
    clear_s: bool,
    rendered: bool,
}

/// Bytes of a plane in the 64 KiB 2D mode: blocks of 65536 bytes, as square as they can be, the
/// wider way first (128x128 of 4 bytes, 256x128 of 2, 256x256 of 1).
fn plane_bytes(width: u32, height: u32, bytes: u64) -> u64 {
    let texels = BLOCK / bytes;
    let block_w = 1u64 << texels.trailing_zeros().div_ceil(2);
    let block_h = texels / block_w;
    u64::from(width).div_ceil(block_w) * u64::from(height).div_ceil(block_h) * BLOCK
}

fn z_bytes(format: u32) -> u64 {
    match format { 1 => 2, 3 => 4, _ => 0 }
}

/// The surface these registers bind, when a private one can stand for it: one slice, one level,
/// one sample.
fn key(d: &DepthRegs) -> Option<Key> {
    let format = d.z_info & 3;
    let stencil = d.stencil_info & 1 != 0;
    let base = |[read, write]: [u64; 2]| if write != 0 { write } else { read };
    let (z, s) = (if format != 0 { base(d.depth) } else { 0 }, if stencil { base(d.stencil) } else { 0 });
    ((z != 0 || s != 0) && format != 2 && (format == 0) == (z == 0) && stencil == (s != 0)
        && d.z_info & 0x000f_000c == 0 && d.view & !(3 << 24) == 0)
        .then_some((z, s, (d.size & 0x3fff) + 1, (d.size >> 16 & 0x3fff) + 1, format))
}

/// What a write of `[start, end)` clears of a surface with this metadata: (depth, stencil).
/// `value`: the word written throughout, when known (a CP fill). A write whose value is not
/// known counts when it covers the metadata and little else: a view of a whole pool says
/// nothing about this surface.
fn metadata_clears(htile: (u64, u64), z_only: bool, start: u64, end: u64, value: Option<u32>) -> (bool, bool) {
    let (base, bytes) = htile;
    if start > base || end < base.saturating_add(bytes) || end - start > bytes.saturating_mul(4).max(1 << 20) {
        return (false, false);
    }
    match value {
        // (ZMASK 0 is a depth tile at the clear value; a word of 0 is both cleared.)
        Some(v) => (v & 15 == 0, !z_only && v == 0),
        None => (true, !z_only),
    }
}

/// The word a plane is filled with.
fn fill_word(format: u32, z: f32) -> u32 {
    match format {
        1 => ((z.clamp(0.0, 1.0) * 65535.0).round() as u32) * 0x1_0001,
        _ => z.to_bits(),
    }
}

/// DB_RENDER_CONTROL's copies, resummarize and decompress: passes over the guest's own
/// metadata, which a private surface does not have.
fn metadata_pass(render_control: u32) -> bool {
    render_control & 0x101c != 0
}

const FILL_RSRC2: u32 = (3 << 1) | (1 << 7);
/// s0:1 destination, s2 word, s3 the group: 64 lanes of 16 bytes.
const FILL: &str = "\
s_lshl_b32 s4, s3, 10
v_lshlrev_b32 v0, 4, v0
v_add_nc_u32 v0, s4, v0
v_mov_b32_e32 v4, s2
v_mov_b32_e32 v5, s2
v_mov_b32_e32 v6, s2
v_mov_b32_e32 v7, s2
global_store_dwordx4 v0, v[4:7], s[0:1]
s_endpgm
";

fn fill(ib: &mut Ib, code: (u64, u32), va: u64, bytes: u64, word: u32) {
    debug_assert_eq!(bytes % 1024, 0);
    ib.dispatch(&Dispatch {
        code_va: code.0, rsrc1: ((code.1.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
        rsrc2: FILL_RSRC2, rsrc3: 0, tmpring: 0, initiator: 1,
        threads: [64, 1, 1], groups: [(bytes / 1024) as u32, 1, 1],
        user: vec![va as u32, (va >> 32) as u32, word],
    });
}

impl NativeBackend {
    /// The private surface of the draw's depth registers, bound with the guest's tests, and the
    /// packets that clear it first.
    pub(super) fn gfx12_depth(&self, read: &dyn Fn(u32) -> u32, d: &DepthRegs) -> Result<Option<(Key, DepthTarget, Vec<u32>)>, String> {
        let format = d.z_info & 3;
        if format == 0 && d.stencil_info & 1 == 0 {
            return Ok(None);
        }
        let key @ (z, s, width, height, format) = key(d).ok_or_else(|| {
            format!("depth surface with no private layout (Z_INFO {:#x} STENCIL_INFO {:#x} VIEW {:#x})", d.z_info, d.stencil_info, d.view)
        })?;
        let mut surfaces = self.graphics.gfx12_depths.lock().unwrap();
        let surface = match surfaces.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let stencil_offset = if z != 0 { plane_bytes(width, height, z_bytes(format)) } else { 0 };
                let bytes = stencil_offset + if s != 0 { plane_bytes(width, height, 1) } else { 0 };
                let buffer = GpuBuf::shader_data(&self.dev, bytes, false)?;
                gfx12_state::warn_bringup(format!("private depth {width}x{height} Z format {format} for {z:#x}, stencil {s:#x}, metadata {:#x}", d.htile_base));
                entry.insert(Surface { buffer, stencil_offset, htile: None, z_only: false, clear_z: true, clear_s: true, rendered: false })
            }
        };
        // Metadata of one word for each 8x8 texels.
        surface.htile = (d.z_info >> 29 & 1 != 0 && d.htile_base != 0)
            .then(|| (d.htile_base, u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8)) * 4));
        surface.z_only = d.stencil_info >> 29 & 1 != 0;
        let control = read(0x28000);
        // (Kept if this draw is refused later on: the next one clears.)
        surface.clear_z |= control & 1 != 0;
        surface.clear_s |= control & 2 != 0;
        let (clear_z, clear_s) = (z != 0 && surface.clear_z, s != 0 && surface.clear_s);
        let va = surface.buffer.va;
        if va & (BLOCK - 1) != 0 {
            return Err("private depth allocation is not aligned".into());
        }
        let mut words = Vec::new();
        if clear_z || clear_s {
            let code = self.graphics.depth_fill.get_or_init(|| {
                let program = self.bridge.lift(self.gfx, FILL, Some(FILL_RSRC2), 0)?;
                Ok((self.place(&program, Access::default())?.va, program.vgprs))
            }).clone()?;
            // (Every draw ends by flushing its depth and colour, so nothing of them is behind.)
            let mut ib = Ib::for_ring(true, false);
            ib.acquire_inv();
            if clear_z {
                fill(&mut ib, code, va, plane_bytes(width, height, z_bytes(format)), fill_word(format, f32::from_bits(read(0x2802c))));
            }
            if clear_s {
                fill(&mut ib, code, va + surface.stencil_offset, plane_bytes(width, height, 1), (read(0x28028) & 255) * 0x0101_0101);
            }
            ib.cs_partial_flush();
            ib.acquire_inv();
            words = ib.w;
            super::time("depth: clear", Duration::ZERO);
        }
        // The clear draw's own depth has nothing left to write, a metadata pass never had.
        let mut tests = if metadata_pass(control) || control & 3 != 0 { 0 } else { read(0x28800) };
        if d.view >> 24 & 1 != 0 {
            tests &= !4; // Z_READ_ONLY
        }
        Ok(Some((key, DepthTarget {
            z: (z != 0).then_some(va), stencil: (s != 0).then_some(va + surface.stencil_offset),
            z_format: format, width, height, control: tests, stencil_control: read(0x2842c),
            stencil_masks: [read(0x28430), read(0x28434)], bounds: [read(0x28020), read(0x28024)],
        }, words)))
    }

    /// The draw was built: its clears and writes are in its list.
    pub(super) fn gfx12_depth_drawn(&self, key: Key) {
        if let Some(surface) = self.graphics.gfx12_depths.lock().unwrap().get_mut(&key) {
            (surface.clear_z, surface.clear_s, surface.rendered) = (false, false, true);
        }
    }

    /// Guest work other than a draw writes `[va, va + bytes)`, with `value` throughout if known.
    pub(super) fn gfx12_depth_written(&self, va: u64, bytes: u64, value: Option<u32>) {
        if !self.gfx.is_gfx12() {
            return;
        }
        for (key, surface) in self.graphics.gfx12_depths.lock().unwrap().iter_mut() {
            let Some(htile) = surface.htile else { continue };
            let (z, s) = metadata_clears(htile, surface.z_only, va, va.saturating_add(bytes), value);
            if z || s {
                gfx12_state::warn_bringup(format!("depth {:#x} cleared by its metadata at {:#x} (written {va:#x}+{bytes:#x}, value {value:x?})", key.0, htile.0));
            }
            surface.clear_z |= z;
            surface.clear_s |= s;
        }
    }

    /// A shader's view of a guest depth surface whose newest texels are in a private one.
    pub(super) fn gfx12_depth_sample(&self, words: [u32; 8]) -> Option<[u32; 8]> {
        sample(&self.graphics.gfx12_depths.lock().unwrap(), words)
    }
}

fn sample(surfaces: &HashMap<Key, Surface>, words: [u32; 8]) -> Option<[u32; 8]> {
    let texture = GuestTexture::decode(words);
    if words[3] >> 28 != 9 || words[3] & 0x000f_f000 != 0 || words[4] != 0 {
        return None;
    }
    let (width, height) = texture.dimensions();
    let format = host_format(texture.format())?;
    let bytes = format.texel_bytes();
    let (_, surface, at) = surfaces.iter().filter(|(_, surface)| surface.rendered).find_map(|(&(z, s, w, h, f), surface)| {
        let at = if z == texture.base() && z_bytes(f) == bytes { 0 }
            else if s == texture.base() && bytes == 1 { surface.stencil_offset } else { return None };
        ((w, h) == (width, height) && texture.base() != 0).then_some((z, surface, at))
    })?;
    let mut descriptor = host_image_2d_descriptor(GfxLevel::Gfx12, HostImage2d {
        va: surface.buffer.va + at, size: surface.buffer.size - at, width, height,
        row_pitch: u64::from(width) * bytes, modifier: 0, format, dst_sel: (words[3] & 4095) as u16,
    })?;
    descriptor[3] |= 3 << 20; // 64 KiB 2D, as the depth block writes it
    Some(descriptor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_have_the_stock_sizes() {
        // The calibrated 2560x1440 D32S8 allocation: stencil at 0xf00000, 0x12c0000 in all.
        assert_eq!(plane_bytes(2560, 1440, 4), 0xf0_0000);
        assert_eq!(plane_bytes(2560, 1440, 1), 0x3c_0000);
        assert_eq!(plane_bytes(1024, 1024, 2), 1 << 21);
        assert_eq!(plane_bytes(1, 1, 2), BLOCK);
    }

    #[test]
    fn a_clear_covers_the_metadata_and_little_else() {
        let htile = (0x1_0000, 0x8000);
        assert_eq!(metadata_clears(htile, false, 0x1_0000, 0x1_8000, None), (true, true));
        assert_eq!(metadata_clears(htile, true, 0x1_0000, 0x1_8000, None), (true, false));
        assert_eq!(metadata_clears(htile, true, 0x1_0000, 0x1_8000, Some(0xffff_fff0)), (true, false));
        assert_eq!(metadata_clears(htile, false, 0x1_0000, 0x1_8000, Some(u32::MAX)), (false, false));
        assert_eq!(metadata_clears(htile, false, 0x1_0000, 0x1_4000, None), (false, false));
        assert_eq!(metadata_clears(htile, false, 0, 1 << 30, None), (false, false));
    }

    #[test]
    fn a_fill_word_repeats_the_clear_value() {
        assert_eq!(fill_word(3, 1.0), 0x3f80_0000);
        assert_eq!(fill_word(1, 1.0), u32::MAX);
        assert_eq!(fill_word(1, 0.0), 0);
        assert!(metadata_pass(0x10) && metadata_pass(0x1000) && !metadata_pass(0x63));
    }

    #[test]
    fn only_single_slice_surfaces_get_a_private_one() {
        let d = DepthRegs { depth: [0x1000_0000; 2], stencil: [0x2000_0000; 2], htile_base: 0,
            z_info: 0x183, stencil_info: 0x181, size: 0x059f_09ff, view: 0 };
        assert_eq!(key(&d), Some((0x1000_0000, 0x2000_0000, 2560, 1440, 3)));
        assert_eq!(key(&DepthRegs { stencil_info: 0x180, ..d }), Some((0x1000_0000, 0, 2560, 1440, 3)));
        assert_eq!(key(&DepthRegs { view: 1 | 1 << 13, ..d }), None);
        assert_eq!(key(&DepthRegs { view: 3 << 24, ..d }), key(&d)); // read-only
        assert_eq!(key(&DepthRegs { z_info: 0x187, ..d }), None); // samples
        assert_eq!(key(&DepthRegs { z_info: 0x1_0183, ..d }), None); // levels
    }

    #[test]
    #[ignore = "native GPU, run under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_fill_writes_every_byte_of_the_plane_and_no_other() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let program = crate::program::aco::bridge().unwrap().lift(gfx, FILL, Some(FILL_RSRC2), 0).unwrap();
        let code = GpuBuf::shader_data(&dev, 4096, true).unwrap();
        code.write(0, &program.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        let bytes = 2 * BLOCK;
        let data = GpuBuf::shader_data(&dev, 3 * BLOCK, false).unwrap();
        data.write(0, &vec![0xad; 3 * BLOCK as usize]);
        let mut queue = crate::queue::Queue::new(&dev, sync::QueueId(0), crate::queue::Engine::Gfx).unwrap();
        let mut ib = Ib::for_ring(gfx.is_gfx12(), false);
        ib.acquire_inv();
        fill(&mut ib, (code.va, program.vgprs), data.va, bytes, 0x3f80_0000);
        ib.cs_partial_flush();
        ib.acquire_inv();
        let t = queue.submit(&mut ib, &[], 0).unwrap();
        assert!(queue.wait(t.seq, Duration::from_secs(2)).unwrap());
        for at in (0..3 * BLOCK).step_by(8) {
            let expected = if at < bytes { 0x3f80_0000_3f80_0000 } else { 0xadad_adad_adad_adad };
            assert_eq!(data.read_u64(at), expected, "at {at:#x}");
        }
        assert!(dev.new_fault().is_none());
    }
}

#[cfg(test)]
mod prepass;
