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
    /// Allocations this one outgrew, which submitted draws may still use.
    outgrown: Vec<GpuBuf>,
    /// Slices the allocation holds: each plane is its slices one after another.
    layers: u32,
    stencil_offset: u64,
    /// The guest's metadata and the bytes of one slice of it.
    htile: Option<(u64, u64)>,
    /// STENCIL_INFO.TILE_STENCIL_DISABLE: the metadata holds no stencil state.
    z_only: bool,
    /// Slices of each plane to fill before the next draw into them, a bit each.
    clear_z: u128,
    clear_s: u128,
    rendered: bool,
}

impl Surface {
    pub(super) fn layers(&self) -> u32 { self.layers }
    pub(super) fn buffer(&self) -> &GpuBuf { &self.buffer }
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

/// Bytes of one slice of HTILE: a word for each 8x8 texels, in blocks of 1024x512 texels. (What
/// the title's clears write: 0x48000 for 2560x1440, 0x8000 for 1024x512 and for 64x64, 0x40000
/// for four slices of 1024x1024.)
fn htile_slice(width: u32, height: u32) -> u64 {
    u64::from(width.div_ceil(1024)) * u64::from(height.div_ceil(512)) * 0x8000
}

/// The first and last slice of DB_DEPTH_VIEW.
fn slices(view: u32) -> (u32, u32) {
    (view & 0x1fff, (view >> 13 & 0x7ff) | (view >> 30) << 11)
}

/// Bits `first..=last`.
fn slice_bits(first: u32, last: u32) -> u128 {
    (u128::MAX >> (127 - last)) & (u128::MAX << first)
}

/// The surface these registers bind, when a private one can stand for it: one level, one sample,
/// at most 128 slices.
fn key(d: &DepthRegs) -> Option<Key> {
    let format = d.z_info & 3;
    let stencil = d.stencil_info & 1 != 0;
    let base = |[read, write]: [u64; 2]| if write != 0 { write } else { read };
    let (z, s) = (if format != 0 { base(d.depth) } else { 0 }, if stencil { base(d.stencil) } else { 0 });
    ((z != 0 || s != 0) && format != 2 && (format == 0) == (z == 0) && stencil == (s != 0)
        && d.z_info & 0x000f_000c == 0 && d.view >> 26 & 15 == 0
        && slices(d.view).0 <= slices(d.view).1 && slices(d.view).1 < 128)
        .then_some((z, s, (d.size & 0x3fff) + 1, (d.size >> 16 & 0x3fff) + 1, format))
}

/// The slices a write of `[start, end)` clears of a surface whose metadata is at `htile`
/// (address, bytes a slice), and whether their stencil too. `value`: the word written
/// throughout, when known (a CP fill). A write whose value is not known counts when it covers
/// whole slices of the metadata and little else: a view of a whole pool says nothing about this
/// surface.
fn metadata_clears(htile: (u64, u64), layers: u32, z_only: bool, start: u64, end: u64, value: Option<u32>) -> (u128, bool) {
    let (base, bytes) = htile;
    let all = bytes.saturating_mul(u64::from(layers));
    if end <= base || start >= base.saturating_add(all) || end - start > all.saturating_mul(4).max(1 << 20) {
        return (0, false);
    }
    // (ZMASK 0 is a depth tile at the clear value; a word of 0 is both cleared.)
    if value.is_some_and(|v| v & 15 != 0) {
        return (0, false);
    }
    let covered = (0..layers).filter(|&n| {
        let at = base + bytes * u64::from(n);
        start <= at && at + bytes <= end
    }).fold(0, |bits, n| bits | 1 << n);
    (covered, covered != 0 && !z_only && value.unwrap_or(0) == 0)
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
        let (first, last) = slices(d.view);
        let z_slice = if z != 0 { plane_bytes(width, height, z_bytes(format)) } else { 0 };
        let s_slice = if s != 0 { plane_bytes(width, height, 1) } else { 0 };
        let allocate = |layers: u32| {
            let stencil_offset = z_slice * u64::from(layers);
            let buffer = GpuBuf::shader_data(&self.dev, stencil_offset + s_slice * u64::from(layers), false)?;
            if buffer.va & (BLOCK - 1) != 0 {
                return Err("private depth allocation is not aligned".to_string());
            }
            gfx12_state::warn_bringup(format!("private depth {width}x{height}x{layers} Z format {format} for {z:#x}, stencil {s:#x}, metadata {:#x}", d.htile_base));
            Ok((buffer, stencil_offset))
        };
        let mut surfaces = self.graphics.gfx12_depths.lock().unwrap();
        let surface = match surfaces.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let layers = (last + 1).next_power_of_two();
                let (buffer, stencil_offset) = allocate(layers)?;
                entry.insert(Surface { buffer, outgrown: Vec::new(), layers, stencil_offset, htile: None, z_only: false,
                    clear_z: u128::MAX, clear_s: u128::MAX, rendered: false })
            }
        };
        if last >= surface.layers {
            // (The registers never say how many slices there are. The slices so far are lost
            // once, until the guest draws them again.)
            let layers = (last + 1).next_power_of_two();
            let (buffer, stencil_offset) = allocate(layers)?;
            surface.outgrown.push(std::mem::replace(&mut surface.buffer, buffer));
            (surface.layers, surface.stencil_offset, surface.clear_z, surface.clear_s) = (layers, stencil_offset, u128::MAX, u128::MAX);
        }
        surface.htile = (d.z_info >> 29 & 1 != 0 && d.htile_base != 0).then(|| (d.htile_base, htile_slice(width, height)));
        surface.z_only = d.stencil_info >> 29 & 1 != 0;
        let control = read(0x28000);
        let view = slice_bits(first, last);
        // (This draw's own DB clear joins its local clear list only: nothing of a draw refused
        // later changes the surface, MEM/R2 07:44-45. Accepted, its slices are drawn.)
        let pending_z = surface.clear_z | if control & 1 != 0 { view } else { 0 };
        let pending_s = surface.clear_s | if control & 2 != 0 { view } else { 0 };
        let clear = |plane: u64, bits: u128| (first..=last).filter(move |n| plane != 0 && bits >> n & 1 != 0);
        let clear_z: Vec<u32> = clear(z, pending_z).collect();
        let clear_s: Vec<u32> = clear(s, pending_s).collect();
        let va = surface.buffer.va;
        let mut words = Vec::new();
        if !clear_z.is_empty() || !clear_s.is_empty() {
            let code = self.graphics.depth_fill.get_or_init(|| {
                let program = self.bridge.lift(self.gfx, FILL, Some(FILL_RSRC2), 0)?;
                Ok((self.place(&program, Access::default())?.va, program.vgprs))
            }).clone()?;
            // (Every draw ends by flushing its depth and colour, so nothing of them is behind.)
            let mut ib = Ib::for_ring(true, false);
            ib.acquire_inv();
            let z_word = fill_word(format, f32::from_bits(read(0x2802c)));
            for n in clear_z {
                fill(&mut ib, code, va + z_slice * u64::from(n), z_slice, z_word);
            }
            for n in clear_s {
                fill(&mut ib, code, va + surface.stencil_offset + s_slice * u64::from(n), s_slice, (read(0x28028) & 255) * 0x0101_0101);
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
            z_format: format, width, height, slices: (first, last), control: tests, stencil_control: read(0x2842c),
            stencil_masks: [read(0x28430), read(0x28434)], bounds: [read(0x28020), read(0x28024)],
        }, words)))
    }

    /// The draw was built: its clears and writes to these slices are in its list.
    /// A draw rendered `key`'s slices: applied when its node is accepted (MEM 07:44).
    pub(super) fn gfx12_depth_drawn(&self, key: Key, slices: (u32, u32)) {
        NODE_DEPTH.with(|d| d.borrow_mut().push(DepthEffect::Drawn(key, slices)));
    }

    /// Guest work other than a draw wrote `[va, va + bytes)`: applied when its node is accepted
    /// (MEM 07:44: a metadata write taken for a clear must not come from a refused node).
    pub(super) fn gfx12_depth_written(&self, va: u64, bytes: u64, value: Option<u32>) {
        NODE_DEPTH.with(|d| d.borrow_mut().push(DepthEffect::Written(va, bytes, value)));
    }

    /// The current node was accepted: its depth effects, in order.
    pub(super) fn commit_node_depth(&self) {
        // (And the node's colour metadata checks.)
        self.commit_node_colour_dcc();
        for effect in NODE_DEPTH.with(|d| std::mem::take(&mut *d.borrow_mut())) {
            match effect {
                DepthEffect::Drawn(key, slices) => self.apply_depth_drawn(key, slices),
                DepthEffect::Written(va, bytes, value) => self.apply_depth_written(va, bytes, value),
            }
        }
    }

    fn apply_depth_drawn(&self, key: Key, (first, last): (u32, u32)) {
        if let Some(surface) = self.graphics.gfx12_depths.lock().unwrap().get_mut(&key) {
            surface.clear_z &= !slice_bits(first, last);
            surface.clear_s &= !slice_bits(first, last);
            surface.rendered = true;
        }
    }

    /// Guest work other than a draw writes `[va, va + bytes)`, with `value` throughout if known.
    fn apply_depth_written(&self, va: u64, bytes: u64, value: Option<u32>) {
        if !self.gfx.is_gfx12() {
            return;
        }
        // (And a colour target's: the same writes clear DCC metadata.)
        self.gfx12_colour_meta_written(va, bytes, value);
        for (key, surface) in self.graphics.gfx12_depths.lock().unwrap().iter_mut() {
            let Some(htile) = surface.htile else { continue };
            let (cleared, stencil) = metadata_clears(htile, surface.layers, surface.z_only, va, va.saturating_add(bytes), value);
            if cleared != 0 {
                gfx12_state::warn_bringup(format!("depth {:#x} slices {cleared:#x} cleared by the metadata at {:#x} (written {va:#x}+{bytes:#x}, value {value:x?})", key.0, htile.0));
            }
            surface.clear_z |= cleared;
            if stencil {
                surface.clear_s |= cleared;
            }
        }
    }

    /// A shader's view of a guest depth surface whose newest texels are in a private one.
    pub(super) fn gfx12_depth_sample(&self, words: [u32; 8]) -> Option<[u32; 8]> {
        let texture = GuestTexture::decode(words);
        // A 2D view, or a 2D array's: its last slice and its first.
        let array = match words[3] >> 28 { 9 => false, 13 => true, _ => return None };
        let (last, first) = (words[4] & 0x1fff, words[4] >> 16 & 0x1fff);
        if words[3] & 0x000f_f000 != 0 || !array && words[4] != 0 || first > last {
            return None;
        }
        let surfaces = self.graphics.gfx12_depths.lock().unwrap();
        let (width, height) = texture.dimensions();
        let format = host_format(texture.format())?;
        let bytes = format.texel_bytes();
        let (_, surface, at) = surfaces.iter().filter(|(_, surface)| surface.rendered).find_map(|(&(z, s, w, h, f), surface)| {
            let at = if z == texture.base() && z_bytes(f) == bytes { 0 }
                else if s == texture.base() && bytes == 1 { surface.stencil_offset } else { return None };
            ((w, h) == (width, height) && texture.base() != 0 && last < surface.layers).then_some((z, surface, at))
        })?;
        let mut descriptor = host_image_2d_descriptor(GfxLevel::Gfx12, HostImage2d {
            va: surface.buffer.va + at, size: surface.buffer.size - at, width, height,
            row_pitch: u64::from(width) * bytes, modifier: 0, format, dst_sel: (words[3] & 4095) as u16,
        })?;
        descriptor[3] |= 3 << 20; // 64 KiB 2D, as the depth block writes it
        if array {
            descriptor[3] = descriptor[3] & 0x0fff_ffff | 13 << 28;
            descriptor[4] = last | first << 16;
        }
        Some(descriptor)
    }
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
    fn a_clear_covers_whole_slices_of_the_metadata_and_little_else() {
        // (Sizes the title's clears write.)
        assert_eq!([(2560, 1440), (1024, 512), (64, 64), (1024, 1024)].map(|(w, h)| htile_slice(w, h)), [0x4_8000, 0x8000, 0x8000, 0x1_0000]);
        let htile = (0x10_0000, 0x1_0000);
        assert_eq!(metadata_clears(htile, 1, false, 0x10_0000, 0x11_0050, None), (1, true));
        assert_eq!(metadata_clears(htile, 1, true, 0x10_0000, 0x11_0000, None), (1, false));
        assert_eq!(metadata_clears(htile, 1, true, 0x10_0000, 0x11_0000, Some(0xffff_fff0)), (1, false));
        assert_eq!(metadata_clears(htile, 1, false, 0x10_0000, 0x11_0000, Some(u32::MAX)), (0, false));
        assert_eq!(metadata_clears(htile, 1, false, 0x10_0000, 0x10_8000, None), (0, false));
        assert_eq!(metadata_clears(htile, 1, false, 0, 1 << 30, None), (0, false));
        // Four cascades at once, then the third alone.
        assert_eq!(metadata_clears(htile, 4, true, 0x10_0000, 0x14_0050, None), (0xf, false));
        assert_eq!(metadata_clears(htile, 4, true, 0x12_0000, 0x13_0000, None), (4, false));
    }

    #[test]
    fn a_fill_word_repeats_the_clear_value() {
        assert_eq!(fill_word(3, 1.0), 0x3f80_0000);
        assert_eq!(fill_word(1, 1.0), u32::MAX);
        assert_eq!(fill_word(1, 0.0), 0);
        assert!(metadata_pass(0x10) && metadata_pass(0x1000) && !metadata_pass(0x63));
    }

    #[test]
    fn single_level_single_sample_surfaces_get_a_private_one() {
        let d = DepthRegs { depth: [0x1000_0000; 2], stencil: [0x2000_0000; 2], htile_base: 0,
            z_info: 0x183, stencil_info: 0x181, size: 0x059f_09ff, view: 0 };
        assert_eq!(key(&d), Some((0x1000_0000, 0x2000_0000, 2560, 1440, 3)));
        assert_eq!(key(&DepthRegs { stencil_info: 0x180, ..d }), Some((0x1000_0000, 0, 2560, 1440, 3)));
        assert_eq!(key(&DepthRegs { view: 0x6003, ..d }), key(&d)); // the fourth cascade: the same surface
        assert_eq!((slices(0x6003), slices(0x0000_6000), slice_bits(1, 2)), ((3, 3), (0, 3), 6));
        assert_eq!(key(&DepthRegs { view: 1, ..d }), None); // from 1 to 0
        assert_eq!(key(&DepthRegs { view: 1 << 26, ..d }), None); // a lower level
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

/// A node's effects on the depth surfaces, applied when it is accepted.
enum DepthEffect {
    Drawn(Key, (u32, u32)),
    Written(u64, u64, Option<u32>),
}

thread_local! {
    static NODE_DEPTH: std::cell::RefCell<Vec<DepthEffect>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The current node was refused (or a list starts): its depth effects are dropped.
pub(super) fn refuse_node_depth() {
    super::colour_dcc::refuse_node_colour_dcc();
    NODE_DEPTH.with(|d| d.borrow_mut().clear());
}

#[cfg(test)]
mod node_depth_tests {
    /// MEM 07:44: depth effects wait for their node; a refused node's are dropped.
    #[test]
    fn a_refused_node_leaves_no_depth_effect() {
        super::NODE_DEPTH.with(|d| d.borrow_mut().push(super::DepthEffect::Written(0x1000, 64, None)));
        super::refuse_node_depth();
        assert!(super::NODE_DEPTH.with(|d| d.borrow().is_empty()));
    }
}
