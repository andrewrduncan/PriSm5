//! In-process graphics preparation and persistent store integration. The draw
//! owner supplies descriptor class proofs and the matching guest register state.
use super::{aco, store};
use crate::device::GfxLevel;
use rdna::reenc::{self, Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, NativeGfx};
use std::time::Instant;

const REENC_VERSION: u32 = 1;

pub struct PreparedGraphics {
    pub program: aco::Lifted,
    pub key: store::Key,
    pub source: store::Source,
    pub prepare_us: u64,
    pub lookup_or_lift_us: u64,
    pub pixel_writes_memory: bool,
}

impl PreparedGraphics {
    /// Validate the final host DB_SHADER_CONTROL after all register overlays.
    pub fn validate_pixel_memory_state(&self, db_shader_control: u32) -> Result<(), String> {
        validate_pixel_memory_state(self.pixel_writes_memory, db_shader_control)
    }
}

fn validate_pixel_memory_state(writes_memory: bool, db_shader_control: u32) -> Result<(), String> {
    const EXEC_ON_HIER_FAIL: u32 = 1 << 9;
    const EXEC_ON_NOOP: u32 = 1 << 10;
    let required = EXEC_ON_HIER_FAIL | EXEC_ON_NOOP;
    if writes_memory && db_shader_control & required != required {
        return Err("pixel memory side effects require DB_SHADER_CONTROL.EXEC_ON_HIER_FAIL and EXEC_ON_NOOP".into());
    }
    Ok(())
}

/// Prepare a graphics stage and retrieve its host code and ABI metadata from
/// the program store. `read_guest_register` supplies the same draw snapshot
/// that the re-emitter will use. Descriptor snapshot validity for every use
/// remains the caller's responsibility.
pub fn prepare_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    gfx: GfxLevel,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: Descriptors<'_>,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let prepared = reenc::prepare_graphics(&plan, descriptors).map_err(|e| e.0)?;
    lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), plan.pixel_writes_memory(), prepared, start, read_guest_register)
}

/// Shader code plus the draw-time table ABI. The caller owns the table and
/// the host image view lifetimes through GPU completion.
pub struct PreparedHostImageGraphics {
    pub graphics: PreparedGraphics,
    pub table_user_sgpr: u16,
    pub host_user_sgprs: u16,
    pub table_slots: usize,
}

pub fn prepare_host_images_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    gfx: GfxLevel,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: reenc::DescriptorSnapshots<'_>,
    proof: reenc::HostImageTableProof<'_>,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedHostImageGraphics, String> {
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let result = reenc::prepare_graphics_host_images(&plan, descriptors, proof).map_err(|e| e.0)?;
    let graphics = lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), plan.pixel_writes_memory(), result.prepared, start, read_guest_register)?;
    Ok(PreparedHostImageGraphics { graphics, table_user_sgpr: result.table_user_sgpr, host_user_sgprs: result.host_user_sgprs, table_slots: result.table_slots })
}

fn validate_host(gfx: GfxLevel, launch: GraphicsLaunch) -> Result<(), String> {
    let host = match gfx {
        GfxLevel::Gfx11 | GfxLevel::Gfx11_5 => NativeGfx::Gfx11,
        GfxLevel::Gfx12 => NativeGfx::Gfx12,
        _ => return Err("graphics preparation requires gfx11 or newer".into()),
    };
    if launch.host != host {
        return Err("graphics launch host does not match selected device".into());
    }
    Ok(())
}

fn lookup_prepared(
    store: &store::Store,
    bridge: &aco::Bridge,
    gfx: GfxLevel,
    words: &[u32],
    launch: GraphicsLaunch,
    user_sgprs: u16,
    pixel_writes_memory: bool,
    prepared: reenc::Prepared,
    start: Instant,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    let (stage, lift_stage) = match launch.stage {
        GraphicsStage::Pixel => (store::Stage::Pixel, aco::GraphicsStage::Pixel),
        GraphicsStage::Primitive => (store::Stage::Geometry, aco::GraphicsStage::Primitive { guest_user_sgprs: user_sgprs as u8 }),
    };
    let key = store::Key {
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        code_base: launch.code_base,
        rsrc1: launch.rsrc1,
        rsrc2: launch.rsrc2,
        common_words: prepared.common_words,
        listing: prepared.listing,
        decoder: prepared.decoder_id.into(),
        stage,
        wave: launch.wave,
        gfx: aco::gfx_number(gfx),
        reenc: REENC_VERSION,
        bridge: bridge.build_id.clone(),
        flags: 0,
        extra: store::graphics_extra(stage, read_guest_register),
    };
    let prepare_us = start.elapsed().as_micros() as u64;
    let (program, source, lookup_or_lift_us) = store.get_or_lift(&key, || {
        bridge.lift_graphics(gfx, launch.wave, lift_stage, &key.listing, 0)
    })?;
    Ok(PreparedGraphics { program, key, source, prepare_us, lookup_or_lift_us, pixel_writes_memory })
}

/// Ordinary typed host image formats whose texel layout is known to the
/// descriptor builder. The numbers are GFX11/GFX12 FORMAT values, supplied
/// according to the actual exported host image rather than the guest T#.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HostImageFormat {
    R8Unorm = 1,
    R16Float = 13,
    Rg8Unorm = 14,
    R32Uint = 20,
    R32Float = 22,
    Rg16Float = 29,
    Rgba8Unorm = 42,
    Rg32Float = 50,
    Rgba16Float = 57,
    Rgba32Float = 63,
    Rgba8Srgb = 66,
}

impl HostImageFormat {
    fn texel_bytes(self) -> u64 {
        match self {
            Self::R8Unorm => 1,
            Self::R16Float | Self::Rg8Unorm => 2,
            Self::R32Uint | Self::R32Float | Self::Rg16Float | Self::Rgba8Unorm | Self::Rgba8Srgb => 4,
            Self::Rg32Float | Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }
}

/// A single-layer, single-mip, single-sample 2D view of an imported host
/// image. The caller proves the modifier, format and view actually describe
/// that allocation, including any tiled height padding and the lifetime
/// through all native uses. `va` includes the exported plane offset;
/// `size` is the available plane bytes starting there.
#[derive(Clone, Copy, Debug)]
pub struct HostImage2d {
    pub va: u64,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    pub row_pitch: u64,
    pub modifier: u64,
    pub format: HostImageFormat,
    /// Packed hardware DST_SEL fields, applied to the actual host format.
    pub dst_sel: u16,
}

/// Construct a runtime host T# for a proved non-DCC 2D view. Linear images
/// can describe an explicit padded pitch. GFX11 64KB_R_X is admitted with
/// an unpadded row only, as in the shared DeS8917 hardware fixture. Other
/// tiled layouts, mip chains, and array views need separate layout proofs.
pub fn host_image_2d_descriptor(gfx: GfxLevel, view: HostImage2d) -> Option<[u32; 8]> {
    let (format_shift, max_pitch, max_extent) = match gfx {
        GfxLevel::Gfx11 | GfxLevel::Gfx11_5 => (20, 1u64 << 14, 1u32 << 14),
        GfxLevel::Gfx12 => (17, 1u64 << 16, 1u32 << 16),
        _ => return None,
    };
    if view.va & 255 != 0 || !matches!(view.va >> 48, 0 | 0xffff)
        || view.va.checked_add(view.size).is_none()
        || !(1..=max_extent).contains(&view.width) || !(1..=max_extent).contains(&view.height)
        || view.dst_sel > 0xfff || (0..4).any(|channel| matches!((view.dst_sel >> (channel * 3)) & 7, 2 | 3))
    {
        return None;
    }
    let bpe = view.format.texel_bytes();
    let pitch = view.row_pitch / bpe;
    if view.row_pitch % bpe != 0 || pitch < u64::from(view.width) || pitch > max_pitch
        || view.row_pitch.checked_mul(u64::from(view.height))? > view.size
    {
        return None;
    }
    let sw_mode = if view.modifier == 0 {
        0
    } else {
        if gfx.is_gfx12() || pitch != u64::from(view.width) {
            return None;
        }
        let sw_mode = (crate::pm4::reemit::attrib3_from_modifier(view.modifier)? >> 14) & 31;
        if sw_mode != 27 {
            return None;
        }
        sw_mode
    };
    let width = view.width - 1;
    let height = view.height - 1;
    let pitch_word = if pitch > u64::from(view.width) { (pitch - 1) as u32 } else { 0 };
    Some([
        (view.va >> 8) as u32,
        ((view.va >> 40) as u32 & 0xff) | (u32::from(view.format as u8) << format_shift) | ((width & 3) << 30),
        (width >> 2) | (height << 14),
        9 << 28 | sw_mode << 20 | u32::from(view.dst_sel),
        pitch_word, 0, 0, 0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_memory_preflight_requires_both_execution_bits() {
        for control in [0x10, 0x210, 0x410] {
            assert!(validate_pixel_memory_state(true, control).is_err());
            assert!(validate_pixel_memory_state(false, control).is_ok());
        }
        assert!(validate_pixel_memory_state(true, 0x610).is_ok());
    }

    #[test]
    fn host_des_rgba16f_view_matches_shared_image_fixture() {
        let view = HostImage2d {
            va: 0xffff8000_0020_0000, size: 8_847_360, width: 1920, height: 540, row_pitch: 15_360,
            modifier: 0x0200000018601b04, format: HostImageFormat::Rgba16Float, dst_sel: 0xfac,
        };
        assert_eq!(host_image_2d_descriptor(GfxLevel::Gfx11_5, view), Some([
            (view.va >> 8) as u32, 0x03900080 | (3 << 30), (1919 >> 2) | (539 << 14),
            0x90000fac | (27 << 20), 0, 0, 0, 0,
        ]));
        assert!(host_image_2d_descriptor(GfxLevel::Gfx12, view).is_none());
        assert!(host_image_2d_descriptor(GfxLevel::Gfx11_5, HostImage2d { modifier: view.modifier | (1 << 13), ..view }).is_none());
        assert!(host_image_2d_descriptor(GfxLevel::Gfx11_5, HostImage2d { row_pitch: 15_488, ..view }).is_none());
        assert!(host_image_2d_descriptor(GfxLevel::Gfx11_5, HostImage2d { size: 8_000_000, ..view }).is_none());
    }

    #[test]
    fn linear_view_host_format_pitch_and_gfx12_field_shift() {
        let view = HostImage2d {
            va: 0x10_0000_0000, size: 256, width: 1, height: 1, row_pitch: 256,
            modifier: 0, format: HostImageFormat::Rgba32Float, dst_sel: 0xfac,
        };
        let base = (view.va >> 40) as u32 & 0xff;
        assert_eq!(host_image_2d_descriptor(GfxLevel::Gfx11_5, view).unwrap(), [
            (view.va >> 8) as u32, base | (63 << 20), 0, 0x90000fac, 15, 0, 0, 0,
        ]);
        assert_eq!(host_image_2d_descriptor(GfxLevel::Gfx12, view).unwrap(), [
            (view.va >> 8) as u32, base | (63 << 17), 0, 0x90000fac, 15, 0, 0, 0,
        ]);
    }
}
