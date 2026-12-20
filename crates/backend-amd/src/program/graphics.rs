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
    lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), prepared, start, read_guest_register)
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
    let graphics = lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), result.prepared, start, read_guest_register)?;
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
    Ok(PreparedGraphics { program, key, source, prepare_us, lookup_or_lift_us })
}
