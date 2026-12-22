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

/// Prepare a preallocated GFX12 vertex-only passthrough draw. The caller
/// establishes the fixed hardware allocation and vertex-input ABI described
/// by `rdna::reenc::prepare_gfx12_preallocated_passthrough` before calling.
pub fn prepare_gfx12_passthrough_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: Descriptors<'_>,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    let gfx = GfxLevel::Gfx12;
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let prepared = reenc::prepare_gfx12_preallocated_passthrough(&plan, descriptors).map_err(|e| e.0)?;
    lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), plan.pixel_writes_memory(), prepared, start, read_guest_register)
}

/// Cache a GFX12 preallocated draw whose resolved guest arguments prove one
/// instance at zero. The guest instance VGPR is initialized after vertex EXEC.
pub fn prepare_gfx12_single_instance_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: Descriptors<'_>,
    instance_count: u32,
    first_instance: u32,
    start_instance_slot: Option<u16>,
    user_data: &[u32],
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    let gfx = GfxLevel::Gfx12;
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let prepared = reenc::prepare_gfx12_preallocated_single_instance(&plan, descriptors, instance_count, first_instance, start_instance_slot, user_data).map_err(|e| e.0)?;
    lookup_prepared(store, bridge, gfx, words, launch, plan.user_sgprs(), plan.pixel_writes_memory(), prepared, start, read_guest_register)
}

/// As above, with every image read through a host image table whose address the draw appends
/// to the guest's user data. The key's RSRC2 holds the enlarged user-data count.
pub fn prepare_gfx12_single_instance_host_images_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: reenc::DescriptorSnapshots<'_>,
    resources: &[bool],
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedHostImageGraphics, String> {
    let gfx = GfxLevel::Gfx12;
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let result = reenc::prepare_gfx12_single_instance_host_images(&plan, descriptors, resources).map_err(|e| e.0)?;
    let n = u32::from(result.host_user_sgprs);
    let host = GraphicsLaunch { rsrc2: launch.rsrc2 & !(0x3e | 1 << 27) | (n & 31) << 1 | (n >> 5 & 1) << 27, ..launch };
    let graphics = lookup_prepared(store, bridge, gfx, words, host, result.host_user_sgprs, plan.pixel_writes_memory(), result.prepared, start, read_guest_register)?;
    Ok(PreparedHostImageGraphics { graphics, table_user_sgpr: result.table_user_sgpr, host_user_sgprs: result.host_user_sgprs, table_slots: result.table_slots })
}

/// Cache a preallocated GFX12 instanced draw with the calibrated physical v4
/// instance input and checked guest start-instance user-data and host packet.
pub fn prepare_gfx12_instanced_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: Descriptors<'_>,
    proof: reenc::Gfx12InstanceProof<'_>,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedGraphics, String> {
    let gfx = GfxLevel::Gfx12;
    validate_host(gfx, launch)?;
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let prepared = reenc::prepare_gfx12_preallocated_instanced(&plan, descriptors, proof).map_err(|e| e.0)?;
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

/// Explicit calibrated GFX12 packed XY entry. The caller must program the
/// matching host SPI_PS_INPUT registers and retain all host image leases.
/// The adapted listing runs through the existing exact store key and placement.
pub fn prepare_gfx12_packed_xy_host_images_cached(
    store: &store::Store,
    bridge: &aco::Bridge,
    words: &[u32],
    launch: GraphicsLaunch,
    descriptors: reenc::DescriptorSnapshots<'_>,
    proof: reenc::HostImageTableProof<'_>,
    inputs: reenc::Gfx12PackedXyInputs,
    read_guest_register: impl Fn(u32) -> u32,
) -> Result<PreparedHostImageGraphics, String> {
    let gfx = GfxLevel::Gfx12;
    validate_host(gfx, launch)?;
    if read_guest_register(0x286cc) != inputs.guest_enable || read_guest_register(0x286d0) != inputs.guest_addr {
        return Err("GFX12 packed XY guest PS input registers changed".into());
    }
    let start = Instant::now();
    let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
    let result = reenc::prepare_gfx12_packed_xy_host_images(&plan, descriptors, proof, inputs).map_err(|e| e.0)?;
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
    R8Uint = 5,
    R16Unorm = 7,
    R16Uint = 11,
    R16Float = 13,
    Rg8Unorm = 14,
    Rg8Uint = 18,
    R32Uint = 20,
    R32Float = 22,
    Rg16Float = 29,
    R11G11B10Float = 30,
    Rgba8Unorm = 42,
    Rgba8Uint = 46,
    Rg32Uint = 48,
    Rg32Float = 50,
    Rgba16Float = 57,
    Rgba32Uint = 61,
    Rgba32Float = 63,
    Rgba8Srgb = 66,
    R8Snorm = 2,
    Rg8Snorm = 15,
    Rg16Unorm = 23,
    Rg16Snorm = 24,
    Rg16Uint = 27,
    Rgb10A2Unorm = 32,
    A2Bgr10Unorm = 36,
    Rgba8Snorm = 43,
    Rgba16Unorm = 51,
    Rgba16Snorm = 52,
    Rgba16Uint = 55,
    R8Srgb = 64,
    Rg8Srgb = 65,
    // Block formats: one element is a 4x4 block (`is_block`).
    Bc1Unorm = 109,
    Bc1Srgb = 110,
    Bc2Unorm = 111,
    Bc2Srgb = 112,
    Bc3Unorm = 113,
    Bc3Srgb = 114,
    Bc4Unorm = 115,
    Bc4Snorm = 116,
    Bc5Unorm = 117,
    Bc5Snorm = 118,
    Bc6Ufloat = 119,
    Bc6Sfloat = 120,
    Bc7Unorm = 121,
    Bc7Srgb = 122,
}

impl HostImageFormat {
    /// A 4x4 block per element: `texel_bytes` is the block's.
    pub(crate) fn is_block(self) -> bool {
        (Self::Bc1Unorm as u8..=Self::Bc7Srgb as u8).contains(&(self as u8))
    }

    pub(crate) fn texel_bytes(self) -> u64 {
        match self {
            Self::R8Unorm | Self::R8Uint | Self::R8Snorm | Self::R8Srgb => 1,
            Self::R16Unorm | Self::R16Uint | Self::R16Float | Self::Rg8Unorm | Self::Rg8Uint | Self::Rg8Snorm | Self::Rg8Srgb => 2,
            Self::R32Uint | Self::R32Float | Self::Rg16Float | Self::R11G11B10Float | Self::Rgba8Unorm | Self::Rgba8Uint | Self::Rgba8Srgb
            | Self::Rg16Unorm | Self::Rg16Snorm | Self::Rg16Uint | Self::Rgb10A2Unorm | Self::A2Bgr10Unorm | Self::Rgba8Snorm => 4,
            Self::Rg32Uint | Self::Rg32Float | Self::Rgba16Float | Self::Rgba16Unorm | Self::Rgba16Snorm | Self::Rgba16Uint => 8,
            Self::Bc1Unorm | Self::Bc1Srgb | Self::Bc4Unorm | Self::Bc4Snorm => 8,
            Self::Bc2Unorm | Self::Bc2Srgb | Self::Bc3Unorm | Self::Bc3Srgb | Self::Bc5Unorm | Self::Bc5Snorm
            | Self::Bc6Ufloat | Self::Bc6Sfloat | Self::Bc7Unorm | Self::Bc7Srgb => 16,
            Self::Rgba32Float | Self::Rgba32Uint => 16,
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

/// Image and buffer descriptors hold a 48-bit address that the hardware
/// sign-extends from bit 47 (RADV places imports in the high, canonical
/// range). Every byte of the allocation must be a canonical address in the
/// same half, so the 48-bit field names it.
fn descriptor_addressable(va: u64, size: u64) -> bool {
    let canonical = |address: u64| ((address << 16) as i64 >> 16) as u64 == address;
    let Some(last) = va.checked_add(size.max(1) - 1) else { return false; };
    canonical(va) && canonical(last) && (va >> 47) == (last >> 47)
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
    if view.va & 255 != 0 || !descriptor_addressable(view.va, view.size)
        || !(1..=max_extent).contains(&view.width) || !(1..=max_extent).contains(&view.height)
        || view.dst_sel > 0xfff || (0..4).any(|channel| matches!((view.dst_sel >> (channel * 3)) & 7, 2 | 3))
    {
        return None;
    }
    let bpe = view.format.texel_bytes();
    let pitch = view.row_pitch / bpe;
    // Pitch and rows in elements: 4x4 blocks for block formats (the extent stays in texels).
    let block = if view.format.is_block() { 4 } else { 1 };
    let (row_elements, rows) = (view.width.div_ceil(block), view.height.div_ceil(block));
    if view.row_pitch % bpe != 0 || pitch < u64::from(row_elements) || pitch > max_pitch
        || view.row_pitch.checked_mul(u64::from(rows))? > view.size
        || (block != 1 && (!gfx.is_gfx12() || view.modifier != 0))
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
    let pitch_word = if pitch > u64::from(row_elements) { (pitch - 1) as u32 } else { 0 };
    Some([
        (view.va >> 8) as u32,
        ((view.va >> 40) as u32 & 0xff) | (u32::from(view.format as u8) << format_shift) | ((width & 3) << 30),
        (width >> 2) | (height << 14),
        9 << 28 | sw_mode << 20 | u32::from(view.dst_sel),
        pitch_word, 0, 0, 0,
    ])
}

/// Stock RADV hardware descriptors for a view and its allocation-base view.
/// The caller proves they describe the same dedicated, shareable, non-sparse
/// allocation with no tile XOR or NBC reinterpretation. Each relocation entry
/// point specifies the permitted format and plane ownership. `va` is the imported allocation base (binding offset 0),
/// `size` is its actual imported byte size, and `alignment` is the Vulkan
/// image allocation alignment. The cache lease must cover every native use.
#[derive(Clone, Copy, Debug)]
pub struct RadvImageView<'a> {
    pub descriptor: &'a [u8],
    pub allocation_descriptor: &'a [u8],
    pub va: u64,
    pub size: u64,
    pub alignment: u64,
}

fn radv_descriptor_words(bytes: &[u8]) -> Option<[u32; 8]> {
    if !matches!(bytes.len(), 32 | 64) || bytes[32..].iter().any(|&b| b != 0) {
        return None;
    }
    Some(std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())))
}

fn radv_texture_words(bytes: &[u8]) -> Option<[u32; 8]> {
    let words = radv_descriptor_words(bytes)?;
    // Ordinary non-MSAA image types. No sparse, big-page, DCC or auxiliary
    // metadata addressing; these would need more than a base relocation.
    if !matches!(words[3] >> 28, 8..=13) || words[1] & (1 << 15) != 0
        || words[5] & (1 << 26) != 0 || words[6] & ((3 << 20) | (0xff << 24)) != 0
        || words[7] != 0
    {
        return None;
    }
    Some(words)
}

/// Logical properties common to same-format sampled views.
/// The caller derives these from the actual Vulkan image and view, after
/// matching the guest resource's format and subresource range.
#[derive(Clone, Copy, Debug)]
pub struct RadvSampledLayout<F = HostImageFormat> {
    pub format: F,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub base_level: u32,
    pub level_count: u32,
    pub dst_sel: u16,
}

pub type RadvSampled2dLayout = RadvSampledLayout;

#[derive(Clone, Copy, Debug)]
pub enum RadvSampledDimension {
    D2,
    D2Array { layers: u32, base_layer: u32, layer_count: u32 },
    D3 { depth: u32 },
}

/// Qualified GFX11 driver tiling for ordinary same-format sampled views.
#[derive(Clone, Copy, Debug)]
pub enum Gfx11SampledTiling {
    Optimal4KiB,
    Optimal64KiB,
    Linear { row_pitch: u64 },
}

/// Block-compressed hardware format values independently sampled from actual
/// GFX11 RADV allocations. Each block is 4x4 texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RadvBcFormat {
    Bc1Unorm = 109,
    Bc1Srgb = 110,
    Bc3Unorm = 113,
    Bc3Srgb = 114,
    Bc4Unorm = 115,
    Bc5Unorm = 117,
    Bc7Unorm = 121,
    Bc7Srgb = 122,
}

struct SampledFormatLayout {
    code: u8,
    allocation_code: u8,
    block_extent: u32,
    block_bytes: u64,
    identity: u16,
    mode_2d: u32,
    minimum_alignment: u64,
}

impl SampledFormatLayout {
    fn texels(format: HostImageFormat) -> Self {
        let identity = match format {
            HostImageFormat::R8Unorm | HostImageFormat::R16Unorm | HostImageFormat::R16Float | HostImageFormat::R32Uint | HostImageFormat::R32Float => 0x204,
            HostImageFormat::Rg8Unorm | HostImageFormat::Rg16Float | HostImageFormat::Rg32Float => 0x22c,
            HostImageFormat::R11G11B10Float => 0x3ac,
            _ => 0xfac,
        };
        Self { code: format as u8, allocation_code: format as u8, block_extent: 1, block_bytes: format.texel_bytes(), identity, mode_2d: 27, minimum_alignment: 65536 }
    }

    fn blocks(format: RadvBcFormat) -> Self {
        let (block_bytes, identity) = match format {
            RadvBcFormat::Bc1Unorm | RadvBcFormat::Bc1Srgb => (8, 0xfac),
            RadvBcFormat::Bc4Unorm => (8, 0x204),
            RadvBcFormat::Bc5Unorm => (16, 0x22c),
            _ => (16, 0xfac),
        };
        Self { code: format as u8, allocation_code: format as u8, block_extent: 4, block_bytes, identity, mode_2d: 22, minimum_alignment: 4096 }
    }
}

/// Check the driver's actual GFX11 optimal 64KB_R_X sampled descriptors
/// against the computed view and allocation properties, without relocating
/// either descriptor. Returns the shared source base address. The caller
/// proves a qualified format/layout, dedicated OPAQUE_FD single-plane
/// allocation of the supplied Vulkan requirement size/alignment, no alias
/// or feedback, and a lease for all levels. This checks the descriptor;
/// ownership, lifetime and physical import qualification belong to the caller.
pub fn validate_gfx11_radv_optimal_2d_sampled(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampled2dLayout,
) -> Option<u64> {
    validate_gfx11_radv_optimal_sampled(gfx, descriptor, allocation_descriptor, size, alignment, layout, RadvSampledDimension::D2)
}

/// Same descriptor proof for a 2D array (64KB_R_X) or a 3D SRV (64KB_S_X).
/// The driver must supply a full allocation view with the same resource type,
/// format and base; sliced 3D/UAV or 2D reinterpretations are not covered.
pub fn validate_gfx11_radv_optimal_sampled(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout, dimension: RadvSampledDimension,
) -> Option<u64> {
    let format = SampledFormatLayout::texels(layout.format);
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, dimension, format, None)
}

/// Compare actual driver descriptors for the selected qualified tiling.
/// 4 KiB D_X and S_X cover independently sampled 2D/array and 3D views;
/// the ordinary 64 KiB modes match the default optimal validator. Linear
/// covers one tight 2D level only, with real driver row pitch and zero-offset
/// backing required by the caller.
pub fn validate_gfx11_radv_sampled_with_tiling(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout, dimension: RadvSampledDimension,
    tiling: Gfx11SampledTiling,
) -> Option<u64> {
    let mut format = SampledFormatLayout::texels(layout.format);
    let mode = match tiling {
        Gfx11SampledTiling::Optimal4KiB => {
            format.minimum_alignment = 4096;
            Some(if matches!(dimension, RadvSampledDimension::D3 { .. }) { 21 } else { 22 })
        }
        Gfx11SampledTiling::Optimal64KiB => None,
        Gfx11SampledTiling::Linear { row_pitch } => {
            if !matches!(dimension, RadvSampledDimension::D2) || layout.levels != 1
                || row_pitch != u64::from(layout.width).checked_mul(format.block_bytes)?
            {
                return None;
            }
            format.minimum_alignment = 256;
            Some(0)
        }
    };
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, dimension, format, mode)
}

/// Compare a qualified mutable R8_UINT or R8G8_UINT allocation's actual
/// full identity UINT descriptor with its read-only UNORM view. These formats
/// share the same component widths and 64 KiB R_X tiling. The caller proves the
/// driver created both views of the same mutable-format, dedicated allocation,
/// with no compression/auxiliary storage, binding offset or tile XOR, and
/// holds its complete lease. Only the physically qualified single-level D2
/// class is admitted; the dimensions are derived from the actual layout.
/// `layout.format` is the normalized view format (R8Unorm or Rg8Unorm).
pub fn validate_gfx11_radv_uint_unorm_alias(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout,
) -> Option<u64> {
    if layout.levels != 1 {
        return None;
    }
    let mut format = SampledFormatLayout::texels(layout.format);
    format.allocation_code = match layout.format {
        HostImageFormat::R8Unorm => 5,  // GFX11 8_UINT
        HostImageFormat::Rg8Unorm => 18, // GFX11 8_8_UINT
        _ => return None,
    };
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, RadvSampledDimension::D2, format, None)
}

/// Check a same-format BC 2D allocation's actual 4KB_D_X RADV descriptors.
/// Block bytes, the full mip footprint and selectors are computed, with the
/// same allocation and view proof as the uncompressed class.
pub fn validate_gfx11_radv_optimal_bc2d_sampled(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout<RadvBcFormat>,
) -> Option<u64> {
    let format = SampledFormatLayout::blocks(layout.format);
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, RadvSampledDimension::D2, format, None)
}

/// Check a qualified BC 2D allocation's actual 64 KiB D_X RADV
/// descriptors, with the same format and physical requirements as the
/// 4 KiB D_X class. This class has separate physical layout qualification;
/// the mode is never inferred from image dimensions or allocation size.
pub fn validate_gfx11_radv_optimal_bc2d_sampled_64k(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout<RadvBcFormat>,
) -> Option<u64> {
    if !matches!(layout.format, RadvBcFormat::Bc1Unorm | RadvBcFormat::Bc1Srgb | RadvBcFormat::Bc4Unorm | RadvBcFormat::Bc7Unorm | RadvBcFormat::Bc7Srgb) {
        return None;
    }
    let mut format = SampledFormatLayout::blocks(layout.format);
    format.mode_2d = 26;
    format.minimum_alignment = 65536;
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, RadvSampledDimension::D2, format, None)
}

/// Read-only depth-aspect view of a qualified GFX11.5 D32S8 optimal
/// allocation. Both planes must be dedicated, leased and free of auxiliary
/// metadata/reinterpretation. The full allocation size is checked using the
/// calibrated 64KB_Z_X depth/stencil block geometry, independently of extent.
/// The format in `layout` describes the actual sampled R32_FLOAT depth view;
/// the caller proves the backing format is D32S8 and no attachment feedback.
pub fn validate_gfx11_radv_depth_stencil_sampled(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout,
) -> Option<u64> {
    if gfx != GfxLevel::Gfx11_5 || layout.format != HostImageFormat::R32Float
        || layout.levels != 1 || !matches!(layout.dst_sel, 0x204 | 0x924)
    {
        return None;
    }
    if size != depth_stencil_allocation_bytes(layout.width, layout.height)? {
        return None;
    }
    let format = SampledFormatLayout { code: layout.format as u8, allocation_code: layout.format as u8, block_extent: 1, block_bytes: 4, identity: 0x204, mode_2d: 24, minimum_alignment: 65536 };
    validate_gfx11_radv_sampled_layout(gfx, descriptor, allocation_descriptor, size, alignment, layout, RadvSampledDimension::D2, format, None)
}

fn depth_stencil_allocation_bytes(width: u32, height: u32) -> Option<u64> {
    // A 64 KiB depth block holds 128x128 four-byte elements; the stencil
    // plane's 64 KiB block holds 256x256 one-byte elements.
    let plane_size = |block| u64::from(width.div_ceil(block))
        .checked_mul(u64::from(height.div_ceil(block)))?.checked_mul(65536);
    plane_size(128)?.checked_add(plane_size(256)?)
}

fn validate_gfx11_radv_sampled_layout<F>(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8],
    size: u64, alignment: u64, layout: RadvSampledLayout<F>, dimension: RadvSampledDimension,
    format: SampledFormatLayout, mode_override: Option<u32>,
) -> Option<u64> {
    let (image_type, mode, base_word4, view_word4, layers, depth) = match dimension {
        RadvSampledDimension::D2 => (9, format.mode_2d, 0, 0, 1, 1),
        RadvSampledDimension::D2Array { layers, base_layer, layer_count } => {
            if !(1..=8192).contains(&layers) || layer_count == 0 || base_layer.checked_add(layer_count)? > layers {
                return None;
            }
            (13, 27, layers - 1, (base_layer << 16) | (base_layer + layer_count - 1), layers, 1)
        }
        RadvSampledDimension::D3 { depth } => {
            if !(1..=8192).contains(&depth) {
                return None;
            }
            (10, 25, depth - 1, depth - 1, 1, depth)
        }
    };
    let mode = mode_override.unwrap_or(mode);
    if !matches!(gfx, GfxLevel::Gfx11 | GfxLevel::Gfx11_5)
        || !(1..=16384).contains(&layout.width) || !(1..=16384).contains(&layout.height)
        || !(1..=16).contains(&layout.levels) || layout.levels > layout.width.max(layout.height).max(depth).ilog2() + 1
        || layout.level_count == 0 || layout.base_level.checked_add(layout.level_count)? > layout.levels
        || layout.dst_sel > 0xfff || (0..4).any(|i| matches!((layout.dst_sel >> (i * 3)) & 7, 2 | 3))
        || alignment < format.minimum_alignment || !alignment.is_power_of_two() || size % alignment != 0
    {
        return None;
    }
    let minimum = (0..layout.levels).try_fold(0u64, |sum, mip| {
        let w = u64::from((layout.width >> mip).max(1).div_ceil(format.block_extent));
        let h = u64::from((layout.height >> mip).max(1).div_ceil(format.block_extent));
        let d = u64::from((depth >> mip).max(1));
        sum.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(u64::from(layers))?.checked_mul(format.block_bytes)?)
    })?;
    if size < minimum {
        return None;
    }
    let descriptor = radv_texture_words(descriptor)?;
    let base = radv_texture_words(allocation_descriptor)?;
    let width = layout.width - 1;
    let height = layout.height - 1;
    let word1 = ((width & 3) << 30) | ((layout.levels - 1) << 16);
    let word2 = (width >> 2) | (height << 14);
    let check = |t: &[u32; 8], first: u32, count: u32, swizzle: u16, word4: u32, code: u8| {
        t[1] & !0xff == (word1 | (u32::from(code) << 20)) && t[2] == word2
            && t[3] >> 28 == image_type && (t[3] >> 20) & 31 == mode
            && (t[3] >> 25) & 7 <= 5
            && t[3] & 0xfffff == (u32::from(swizzle) | (first << 12) | ((first + count - 1) << 16))
            && t[4] == word4 && t[5] & !(7 << 20) == 0 && t[6] == 0 && t[7] == 0
    };
    if !check(&base, 0, layout.levels, format.identity, base_word4, format.allocation_code)
        || !check(&descriptor, layout.base_level, layout.level_count, layout.dst_sel, view_word4, format.code)
        || descriptor[3] & !0xfffff != base[3] & !0xfffff || descriptor[5] != base[5]
    {
        return None;
    }
    let address = |t: &[u32; 8]| ((u64::from(t[1] & 0xff) << 32) | u64::from(t[0])) << 8;
    let source = address(&descriptor);
    (source != 0 && source % alignment == 0 && source == address(&base) && source.checked_add(size).is_some()).then_some(source)
}

/// Actual GFX12 2D layout identified from the producer's driver allocation
/// and, for linear exports, its subresource row pitch in bytes.
#[derive(Clone, Copy, Debug)]
pub enum Gfx12Sampled2dTiling {
    Optimal256B,
    Optimal4KiB,
    Optimal64KiB,
    Linear { row_pitch: u64 },
}

#[derive(Clone, Copy)]
enum Gfx12SampledView {
    D2(Gfx12Sampled2dTiling),
    D3 { depth: u32 },
}

/// Check an actual GFX12 same-format 2D read-only RADV descriptor and its
/// allocation view. The caller proves the qualified real image layout and
/// external import preserve the producer's compression PTE, ownership and
/// complete lifetime. Read compression is retained, write compression and
/// auxiliary/reinterpreted views are refused.
pub fn validate_gfx12_radv_sampled_2d(
    descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    layout: RadvSampledLayout, tiling: Gfx12Sampled2dTiling,
) -> Option<u64> {
    let format = SampledFormatLayout::texels(layout.format);
    validate_gfx12_radv_sampled_layout(descriptor, allocation_descriptor, size, alignment, layout, Gfx12SampledView::D2(tiling), format)
}

/// Same proof for block-compressed optimal 2D views with a full allocation
/// descriptor. BC mip sizes are computed in blocks, not texels.
pub fn validate_gfx12_radv_bc_sampled_2d(
    descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    layout: RadvSampledLayout<RadvBcFormat>, tiling: Gfx12Sampled2dTiling,
) -> Option<u64> {
    let format = SampledFormatLayout::blocks(layout.format);
    validate_gfx12_radv_sampled_layout(descriptor, allocation_descriptor, size, alignment, layout, Gfx12SampledView::D2(tiling), format)
}

/// Check a qualified GFX12 3D SRV allocation. The actual driver view must be
/// type 10, SW_MODE 0, unsliced and read-only, with the same base and full
/// mip-zero depth as its allocation descriptor. The caller proves the
/// exported allocation and originating compression PTE remain intact.
pub fn validate_gfx12_radv_sampled_3d(
    descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    layout: RadvSampledLayout, depth: u32,
) -> Option<u64> {
    let format = SampledFormatLayout::texels(layout.format);
    validate_gfx12_radv_sampled_layout(descriptor, allocation_descriptor, size, alignment, layout, Gfx12SampledView::D3 { depth }, format)
}

/// Check the read-only depth-aspect view of a qualified GFX12 optimal D32S8
/// allocation with the driver's real 64 KiB layout and both planes leased.
/// As with other GFX12 views, the caller proves the shared BO's compression
/// PTE semantics are preserved, with no feedback or hidden plane alias.
pub fn validate_gfx12_radv_depth_stencil_sampled(
    descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    layout: RadvSampledLayout,
) -> Option<u64> {
    if layout.format != HostImageFormat::R32Float || layout.levels != 1
        || !matches!(layout.dst_sel, 0x204 | 0x924)
        || size != depth_stencil_allocation_bytes(layout.width, layout.height)?
    {
        return None;
    }
    validate_gfx12_radv_sampled_2d(descriptor, allocation_descriptor, size, alignment, layout, Gfx12Sampled2dTiling::Optimal64KiB)
}

fn validate_gfx12_radv_sampled_layout<F>(
    descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    layout: RadvSampledLayout<F>, view: Gfx12SampledView, format: SampledFormatLayout,
) -> Option<u64> {
    let (image_type, depth) = match view {
        Gfx12SampledView::D2(_) => (9, 1),
        Gfx12SampledView::D3 { depth } if (1..=16384).contains(&depth) => (10, depth),
        Gfx12SampledView::D3 { .. } => return None,
    };
    if !(1..=65536).contains(&layout.width) || !(1..=65536).contains(&layout.height)
        || !(1..=17).contains(&layout.levels) || layout.levels > layout.width.max(layout.height).max(depth).ilog2() + 1
        || layout.level_count == 0 || layout.base_level.checked_add(layout.level_count)? > layout.levels
        || layout.dst_sel > 0xfff || (0..4).any(|i| matches!((layout.dst_sel >> (i * 3)) & 7, 2 | 3))
    {
        return None;
    }
    let minimum = (0..layout.levels).try_fold(0u64, |sum, mip| {
        let w = u64::from((layout.width >> mip).max(1).div_ceil(format.block_extent));
        let h = u64::from((layout.height >> mip).max(1).div_ceil(format.block_extent));
        let d = u64::from((depth >> mip).max(1));
        sum.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(format.block_bytes)?)
    })?;
    let (mode, minimum_alignment, word4, minimum) = match view {
        Gfx12SampledView::D3 { depth } => (0, 256, depth - 1, minimum),
        Gfx12SampledView::D2(Gfx12Sampled2dTiling::Optimal256B) => (1, 256, 0, minimum),
        Gfx12SampledView::D2(Gfx12Sampled2dTiling::Optimal4KiB) => (2, 4096, 0, minimum),
        Gfx12SampledView::D2(Gfx12Sampled2dTiling::Optimal64KiB) => (3, 65536, 0, minimum),
        Gfx12SampledView::D2(Gfx12Sampled2dTiling::Linear { row_pitch }) => {
            let pitch = row_pitch / format.block_bytes;
            if layout.levels != 1 || format.block_extent != 1 || row_pitch % format.block_bytes != 0
                || pitch < u64::from(layout.width) || pitch > 65536
            {
                return None;
            }
            (0, 256, (pitch - 1) as u32, row_pitch.checked_mul(u64::from(layout.height))?)
        }
    };
    if alignment < minimum_alignment || !alignment.is_power_of_two() || size % alignment != 0 || size < minimum {
        return None;
    }
    let descriptor = radv_descriptor_words(descriptor)?;
    let base = radv_descriptor_words(allocation_descriptor)?;
    let width = layout.width - 1;
    let height = layout.height - 1;
    let word1 = ((width & 3) << 30) | (u32::from(format.code) << 17) | ((layout.levels - 1) << 12);
    let word2 = (width >> 2) | (height << 14);
    let check = |t: &[u32; 8], first: u32, count: u32, swizzle: u16| {
        t[1] & !0xff == (word1 | (first << 25)) && t[2] == word2
            && t[3] >> 28 == image_type && (t[3] >> 20) & 31 == mode && (t[3] >> 25) & 7 <= 5
            && t[3] & 0xfffff == (u32::from(swizzle) | ((first + count - 1) << 15))
            && t[4] == word4 && t[5] & !(7 << 20) == 0 && t[7] == 0
            // MAX_UNCOMPRESSED_BLOCK_SIZE=256B, read COMPRESSION_EN, valid
            // MAX_COMPRESSED_BLOCK_SIZE, and no write or alternate access mode.
            && t[6] & ((1 << 21) | (1 << 15)) == ((1 << 21) | (1 << 15))
            && (t[6] >> 17) & 3 <= 2
            && t[6] & !((1 << 21) | (1 << 15) | (3 << 17)) == 0
    };
    if !check(&base, 0, layout.levels, format.identity)
        || !check(&descriptor, layout.base_level, layout.level_count, layout.dst_sel)
        || descriptor[3] & !0xfffff != base[3] & !0xfffff || descriptor[5..] != base[5..]
    {
        return None;
    }
    let address = |t: &[u32; 8]| ((u64::from(t[1] & 0xff) << 32) | u64::from(t[0])) << 8;
    let source = address(&descriptor);
    (source != 0 && source % alignment == 0 && source == address(&base) && source.checked_add(size).is_some()).then_some(source)
}

/// Descriptor proof for the physically calibrated GFX12 single-sample,
/// single-layer, mip-zero RG32_UINT optimal storage layout, with both read
/// and write compression enabled. The caller proves the real dedicated
/// Vulkan allocation, its write-compressed PTE on the imported BO, no
/// separate host metadata or tile XOR, and the complete writable lease.
/// Guest DCC metadata ownership is independent and must be qualified by
/// the caller. The supplied size/alignment are the real allocation requirement.
pub fn validate_gfx12_radv_rg32uint_storage(
    descriptor: &[u8], size: u64, alignment: u64, width: u32, height: u32,
) -> Option<u64> {
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height)
        || alignment < 65536 || !alignment.is_power_of_two()
    {
        return None;
    }
    // GFX12 64 KiB 2D swizzle, one eight-byte element per pixel, sample=1:
    // AddrLib's log2 width=7 and height=6, giving 128x64 elements per block.
    let bytes = u64::from(width.div_ceil(128)).checked_mul(u64::from(height.div_ceil(64)))?.checked_mul(65536)?;
    let required = bytes.checked_add(alignment - 1)? & !(alignment - 1);
    if size != required {
        return None;
    }
    let t = radv_descriptor_words(descriptor)?;
    let width = width - 1;
    let height = height - 1;
    let word1 = ((width & 3) << 30) | (48 << 17); // GFX12 32_32_UINT, mip0.
    let word2 = (width >> 2) | (height << 14);
    // Identity RG view, SW_MODE 3 (64 KiB 2D), actual read/write compression
    // and block mode from the qualified driver descriptor. No alternate access
    // mode, pitch, slice or auxiliary metadata.
    if t[1] & !0xff != word1 || t[2..] != [word2, 0x9030022c, 0, 0x00400000, 0x00348000, 0] {
        return None;
    }
    let address = ((u64::from(t[1] & 0xff) << 32) | u64::from(t[0])) << 8;
    (address != 0 && address % alignment == 0 && address.checked_add(size).is_some()).then_some(address)
}

/// Relocate the whole qualified storage view; both actual source descriptors
/// describe the identical allocation view. This is a writable-only contract
/// separate from sampled-read layout validation.
pub fn relocate_gfx12_qualified_rg32uint_storage(
    gfx: GfxLevel, view: RadvImageView<'_>, width: u32, height: u32,
) -> Option<[u32; 8]> {
    if !gfx.is_gfx12() {
        return None;
    }
    validate_gfx12_radv_rg32uint_storage(view.descriptor, view.size, view.alignment, width, height)?;
    validate_gfx12_radv_rg32uint_storage(view.allocation_descriptor, view.size, view.alignment, width, height)?;
    relocate_radv_words(view, 65536, radv_descriptor_words(view.descriptor)?, radv_descriptor_words(view.allocation_descriptor)?)
}

/// Expected image and view properties carried by a qualified cache token.
/// The producer derives these from the actual image/create and view state,
/// including the appropriate mutable format or depth plane. The consumer must
/// retain the same allocation qualification and complete lease, and on GFX12
/// prove that the imported BO retains the producer's compression PTE semantics.
#[derive(Clone, Copy, Debug)]
pub enum QualifiedRadvSampledLayout {
    Gfx11 { layout: RadvSampledLayout, dimension: RadvSampledDimension, tiling: Gfx11SampledTiling },
    Gfx11Bc { layout: RadvSampledLayout<RadvBcFormat> },
    Gfx11Bc64KiB { layout: RadvSampledLayout<RadvBcFormat> },
    Gfx11Depth { layout: RadvSampledLayout },
    Gfx11UintUnorm { layout: RadvSampledLayout },
    Gfx12 { layout: RadvSampledLayout, tiling: Gfx12Sampled2dTiling },
    Gfx12Bc { layout: RadvSampledLayout<RadvBcFormat>, tiling: Gfx12Sampled2dTiling },
    Gfx12Volume { layout: RadvSampledLayout, depth: u32 },
    Gfx12Depth { layout: RadvSampledLayout },
}

/// Validate the actual view/allocation descriptors against the same expected
/// layout the cache qualified. No title dimensions or source addresses are
/// inferred from the descriptors themselves.
pub fn validate_qualified_radv_sampled_view(
    gfx: GfxLevel, descriptor: &[u8], allocation_descriptor: &[u8], size: u64, alignment: u64,
    expected: QualifiedRadvSampledLayout,
) -> Option<u64> {
    use QualifiedRadvSampledLayout::*;
    match expected {
        Gfx11 { layout, dimension, tiling } => validate_gfx11_radv_sampled_with_tiling(gfx, descriptor, allocation_descriptor, size, alignment, layout, dimension, tiling),
        Gfx11Bc { layout } => validate_gfx11_radv_optimal_bc2d_sampled(gfx, descriptor, allocation_descriptor, size, alignment, layout),
        Gfx11Bc64KiB { layout } => validate_gfx11_radv_optimal_bc2d_sampled_64k(gfx, descriptor, allocation_descriptor, size, alignment, layout),
        Gfx11Depth { layout } => validate_gfx11_radv_depth_stencil_sampled(gfx, descriptor, allocation_descriptor, size, alignment, layout),
        Gfx11UintUnorm { layout } => validate_gfx11_radv_uint_unorm_alias(gfx, descriptor, allocation_descriptor, size, alignment, layout),
        Gfx12 { layout, tiling } if gfx.is_gfx12() => validate_gfx12_radv_sampled_2d(descriptor, allocation_descriptor, size, alignment, layout, tiling),
        Gfx12Bc { layout, tiling } if gfx.is_gfx12() => validate_gfx12_radv_bc_sampled_2d(descriptor, allocation_descriptor, size, alignment, layout, tiling),
        Gfx12Volume { layout, depth } if gfx.is_gfx12() => validate_gfx12_radv_sampled_3d(descriptor, allocation_descriptor, size, alignment, layout, depth),
        Gfx12Depth { layout } if gfx.is_gfx12() => validate_gfx12_radv_depth_stencil_sampled(descriptor, allocation_descriptor, size, alignment, layout),
        _ => None,
    }
}

/// Relocate a sampled descriptor after repeating its computed cache-layout
/// validation against the actual imported allocation size and alignment.
/// Only the native allocation base is changed. The caller proves the new
/// address belongs to that imported allocation and all cache ownership and
/// compression qualifications remain valid through native retirement.
pub fn relocate_qualified_radv_sampled_view(
    gfx: GfxLevel, view: RadvImageView<'_>, expected: QualifiedRadvSampledLayout,
) -> Option<[u32; 8]> {
    validate_qualified_radv_sampled_view(gfx, view.descriptor, view.allocation_descriptor, view.size, view.alignment, expected)?;
    relocate_radv_words(view, 256, radv_descriptor_words(view.descriptor)?, radv_descriptor_words(view.allocation_descriptor)?)
}

/// Relocate a verified actual RADV image view into the native VM, preserving
/// its original format, mip levels, swizzle, and array/3D layout. The separate
/// base view catches descriptors that point at a different allocation offset.
/// The caller proves a single-plane, same-format allocation. GFX12
/// compression/page-table semantics require a separate proof.
pub fn relocate_radv_image_view(gfx: GfxLevel, view: RadvImageView<'_>) -> Option<[u32; 8]> {
    if !matches!(gfx, GfxLevel::Gfx11 | GfxLevel::Gfx11_5) {
        return None;
    }
    relocate_radv_words(view, 4096, radv_texture_words(view.descriptor)?, radv_texture_words(view.allocation_descriptor)?)
}

/// Relocate the captured gfx1151 D32_SFLOAT_S8_UINT 2560x1440 depth-aspect
/// sampled view. The caller proves the actual dedicated OPAQUE_FD allocation
/// contains both depth and stencil planes, both are leased through completion,
/// and the view is read-only with no attachment feedback. The canonical base
/// descriptor is the same allocation's identity depth-aspect view.
pub fn relocate_gfx11_sampled_radv_depth_view(gfx: GfxLevel, view: RadvImageView<'_>) -> Option<[u32; 8]> {
    if gfx != GfxLevel::Gfx11_5 || view.size < 19_660_800 {
        return None;
    }
    let words = |bytes: &[u8]| -> Option<[u32; 8]> {
        let t = radv_texture_words(bytes)?;
        // The actual depth plane is R32_FLOAT, D2, SW_MODE 24, mip0,
        // width 2560, height 1440, no auxiliary metadata or pitch override.
        // Preserve only calibrated identity or replicated-depth swizzles.
        if t[1] & !0xff != 0xc1600000 || t[2] != 0x0167c27f
            || t[3] & !0xfff != 0x93800000 || !matches!(t[3] & 0xfff, 0x204 | 0x924)
            || t[4] != 0 || t[5] != 0x00400000 || t[6] != 0
        {
            return None;
        }
        Some(t)
    };
    let descriptor = words(view.descriptor)?;
    let base = words(view.allocation_descriptor)?;
    if base[3] & 0xfff != 0x204 {
        return None;
    }
    relocate_radv_words(view, 65536, descriptor, base)
}

/// Read-only sampling of a gfx1151 RGBA16F colour image exported with the
/// stock RADV single-plane, non-DCC 64KB_R_X or tightly packed linear
/// DMA_BUF modifier. The caller proves the plane is at binding offset zero,
/// the linear plane pitch is exactly the texel width times eight, and the
/// whole allocation is leased through retirement. No attachment feedback
/// is permitted.
pub fn relocate_gfx11_sampled_radv_colour_modifier_view(gfx: GfxLevel, view: RadvImageView<'_>, modifier: u64) -> Option<[u32; 8]> {
    const CAPTURED_MODIFIER: u64 = 0x0200_0000_1860_1b04;
    if gfx != GfxLevel::Gfx11_5 {
        return None;
    }
    let (layout, alignment) = match modifier {
        CAPTURED_MODIFIER => (0x91b00000, 65536),
        0 => (0x90000000, 256),
        _ => return None,
    };
    let words = |bytes: &[u8]| -> Option<[u32; 8]> {
        let t = radv_texture_words(bytes)?;
        // 16_16_16_16_FLOAT, single-layer 2D, calibrated swizzle mode, mip0.
        if (t[1] >> 20) & 0xff != 57 || (t[1] >> 16) & 15 != 0
            || t[3] & !0xfff != layout || t[4] != 0 || t[6] != 0
        {
            return None;
        }
        Some(t)
    };
    let descriptor = words(view.descriptor)?;
    let base = words(view.allocation_descriptor)?;
    // One mip/layer and identical format. A sampled component mapping may
    // change the swizzle, but must describe the very same hardware layout.
    if descriptor[1..3] != base[1..3] || descriptor[4..] != base[4..]
        || base[3] & 0xfff != 0xfac
    {
        return None;
    }
    let width = ((base[1] >> 30) | ((base[2] & 0xfff) << 2)) + 1;
    let height = ((base[2] >> 14) & 0x3fff) + 1;
    let minimum = u64::from(width) * u64::from(height) * 8;
    if view.size < minimum {
        return None;
    }
    relocate_radv_words(view, alignment, descriptor, base)
}

fn relocate_radv_words(view: RadvImageView<'_>, min_alignment: u64, mut descriptor: [u32; 8], base: [u32; 8]) -> Option<[u32; 8]> {
    if view.alignment < min_alignment || !view.alignment.is_power_of_two()
        || view.va == 0 || view.va % view.alignment != 0
        || view.size == 0 || !descriptor_addressable(view.va, view.size)
    {
        return None;
    }
    let address = |t: &[u32; 8]| ((u64::from(t[1] & 0xff) << 32) | u64::from(t[0])) << 8;
    let source = address(&descriptor);
    if source == 0 || source % view.alignment != 0 || source != address(&base) {
        return None;
    }
    descriptor[0] = (view.va >> 8) as u32;
    descriptor[1] = (descriptor[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
    Some(descriptor)
}

/// Read-only sampling of the GFX12 D32_SFLOAT_S8_UINT 2560x1440
/// optimal depth aspect calibrated on gfx1201. The caller proves the
/// dedicated OPAQUE_FD import retains its originating compression PTE
/// semantics and leases both depth and stencil planes through retirement.
/// The canonical allocation descriptor is the identity depth-aspect view;
/// no stencil sampling or attachment feedback is admitted.
pub fn relocate_gfx12_sampled_radv_depth_view(view: RadvImageView<'_>) -> Option<[u32; 8]> {
    if view.size < 19_660_800 {
        return None;
    }
    let words = |bytes: &[u8]| -> Option<[u32; 8]> {
        let t = radv_descriptor_words(bytes)?;
        // Actual R32_FLOAT, D2 SW_MODE 3, mip0, 2560x1440, no pitch
        // override or separate metadata. Preserve COMP_EN and its exact
        // calibrated read-only compression configuration.
        if t[1] & !0xff != 0xc02c0000 || t[2] != 0x0167c27f
            || t[3] & !0xfff != 0x92300000 || !matches!(t[3] & 0xfff, 0x204 | 0x924)
            || t[4] != 0 || t[5] != 0x00400000 || t[6] != 0x00208000 || t[7] != 0
        {
            return None;
        }
        Some(t)
    };
    let descriptor = words(view.descriptor)?;
    let base = words(view.allocation_descriptor)?;
    if base[3] & 0xfff != 0x204 {
        return None;
    }
    relocate_radv_words(view, 65536, descriptor, base)
}

/// Relocate calibrated GFX12 read-only BC1/BC3/BC7 UNORM/SRGB, BC4/BC5
/// UNORM, R8/RG8 UNORM 2D sampled views, RG8 storage-origin read-only views,
/// RGBA16F optimal color 2D, and RGBA8_UNORM 3D views. The classes and
/// swizzle modes were calibrated by stock RADV native-queue sampling. The caller
/// proves the dedicated OPAQUE_FD import retains the originating BO's GFX12
/// compression PTE semantics, and that this view is used only for sampling.
/// There is no separate metadata pointer: preserve the actual compression
/// configuration and all view fields. Other GFX12 classes need their own proof.
pub fn relocate_gfx12_sampled_radv_image_view(view: RadvImageView<'_>) -> Option<[u32; 8]> {
    // Actual 2048x2048, twelve-mip material allocations calibrated by
    // native sampling on gfx1201 (87ccc40b). Require the complete footprint.
    let material = |bytes: &[u8]| -> Option<([u32; 8], u64)> {
        let t = radv_descriptor_words(bytes)?;
        let format = (t[1] >> 17) & 0xff;
        let size = match format {
            110 | 115 => 2_818_048,
            113 | 114 | 117 | 121 | 122 => 5_636_096,
            _ => return None,
        };
        if t[1] & 0xc001_ff00 != 0xc000_b000
            || (t[1] >> 25) & 31 > 11
            || t[2] != 0x01ff_c1ff
            || t[3] & !0xfff != if format == 115 { 0x9235_8000 } else { 0x9035_8000 }
            || t[4] != 0 || t[5] != 0x00400000 || t[6] != 0x00248000 || t[7] != 0
        {
            return None;
        }
        Some((t, size))
    };
    if let (Some((descriptor, size)), Some((base, base_size))) =
        (material(view.descriptor), material(view.allocation_descriptor))
    {
        if size != base_size || view.size < size || (base[1] >> 25) & 31 != 0
            || (descriptor[1] >> 17) & 0xff != (base[1] >> 17) & 0xff
        {
            return None;
        }
        return relocate_radv_words(view, 65536, descriptor, base);
    }
    let words = |bytes: &[u8]| -> Option<[u32; 8]> {
        let t = radv_descriptor_words(bytes)?;
        // Proven actual hardware formats: BC1/BC4/BC7 2D SW1, and
        // RGBA8_UNORM 3D SW0. Compression PTEs are used for reads, with
        // no write compression or alternative compression access mode.
        let class = ((t[1] >> 17) & 0xff, t[3] >> 28, (t[3] >> 20) & 31);
        if !matches!(class, (1 | 14 | 109 | 110 | 113 | 114 | 115 | 117 | 121 | 122, 9, 1)
            | (14, 9, 2) | (57, 9, 3) | (42, 10, 0))
            || t[6] & (1 << 21) == 0 || t[6] & ((1 << 20) | (3 << 22) | (0xff << 24)) != 0
            || t[7] != 0
        {
            return None;
        }
        if matches!(class, (14, 9, 2) | (57, 9, 3))
            && ((t[1] >> 25) & 31 != 0 || t[3] & 0x000f_f000 != 0 || t[4] != 0)
        {
            return None;
        }
        Some(t)
    };
    let descriptor = words(view.descriptor)?;
    let base = words(view.allocation_descriptor)?;
    if (base[1] >> 25) & 31 != 0 || descriptor[6] != base[6]
        || (descriptor[1] >> 17) & 0xff != (base[1] >> 17) & 0xff
        || descriptor[3] >> 20 != base[3] >> 20
    {
        return None;
    }
    relocate_radv_words(view, 256, descriptor, base)
}

/// GFX12 actual 1920x540 linear DMA_BUF RGBA16F sampled color backing.
/// The caller proves modifier 0, binding offset zero, tightly packed pitch,
/// the originating read compression PTE, no feedback and complete lease.
pub fn relocate_gfx12_sampled_radv_linear_colour_view(view: RadvImageView<'_>, modifier: u64) -> Option<[u32; 8]> {
    if modifier != 0 || view.size < 8_294_400 {
        return None;
    }
    let words = |bytes: &[u8]| -> Option<[u32; 8]> {
        let t = radv_descriptor_words(bytes)?;
        if t[1] & !0xff != 0xc0720000 || t[2] != 0x0086c1df
            || t[3] & !0xfff != 0x90000000 || t[4] != 0x77f
            || t[5] != 0x00400000 || t[6] != 0x00208000 || t[7] != 0
        {
            return None;
        }
        Some(t)
    };
    let descriptor = words(view.descriptor)?;
    let base = words(view.allocation_descriptor)?;
    if base[3] & 0xfff != 0xfac {
        return None;
    }
    relocate_radv_words(view, 256, descriptor, base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_addresses_are_canonical_48_bit() {
        // Low and canonical high (RADV's import range) allocations are addressable.
        assert!(descriptor_addressable(0x1234_5678_0000, 0x10000));
        assert!(descriptor_addressable(0xffff_8000_0100_0000, 19_660_800));
        assert!(descriptor_addressable(0xffff_ffff_ffff_0000, 0x10000));
        // A non-canonical address, one that the 48-bit field would alias, or
        // an allocation crossing bit 47 or the top of memory is refused.
        assert!(!descriptor_addressable(0xffff_0000_0100_0000, 4096));
        assert!(!descriptor_addressable(0x0001_0000_0000_0000, 4096));
        assert!(!descriptor_addressable(0x7fff_ffff_0000, 0x20000));
        assert!(!descriptor_addressable(0xffff_ffff_ffff_0000, 0x20000));
    }

    #[test]
    fn pixel_memory_preflight_requires_both_execution_bits() {
        for control in [0x10, 0x210, 0x410] {
            assert!(validate_pixel_memory_state(true, control).is_err());
            assert!(validate_pixel_memory_state(false, control).is_ok());
        }
        assert!(validate_pixel_memory_state(true, 0x610).is_ok());
    }

    #[test]
    fn gfx11_optimal_sampled_layout_compares_actual_view_and_allocation() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        // Actual gfx1151 OPAQUE_FD four-level RGBA16F allocation.
        let allocation = [0x01000400, 0xc3930080, 0x00b3c13f, 0x91b30fac, 0, 0x00400000, 0, 0];
        let layout = RadvSampled2dLayout { format: HostImageFormat::Rgba16Float, width: 1280, height: 720, levels: 4, base_level: 0, level_count: 4, dst_sel: 0xfac };
        let validate = |view, base, size, layout| validate_gfx11_radv_optimal_2d_sampled(GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, 65536, layout);
        assert_eq!(validate(allocation, allocation, 10_682_368, layout), Some(0x8001_0004_0000));
        let mut mip = allocation;
        // The requested layout is mip 2, one level, replicated R.
        mip[3] = 0x91b22924;
        let layout = RadvSampled2dLayout { base_level: 2, level_count: 1, dst_sel: 0x924, ..layout };
        assert!(validate(mip, allocation, 10_682_368, layout).is_some());
        for (at, mask) in [(0, 0x100), (1, 1 << 16), (2, 1), (3, 1 << 20), (3, 1), (4, 1), (5, 1), (6, 1 << 21), (7, 1)] {
            let mut bad = mip;
            bad[at] ^= mask;
            assert!(validate(bad, allocation, 10_682_368, layout).is_none(), "word {at} mask {mask:#x}");
        }
        assert!(validate(mip, allocation, 65536, layout).is_none());
        assert!(validate(mip, allocation, 10_682_368, RadvSampled2dLayout { level_count: 3, ..layout }).is_none());
        assert!(validate(mip, allocation, 10_682_369, layout).is_none());
        for lane in 0..4 {
            for reserved in [2, 3] {
                let dst_sel = (layout.dst_sel & !(7 << (lane * 3))) | (reserved << (lane * 3));
                let mut bad = mip;
                bad[3] = (bad[3] & !0xfff) | u32::from(dst_sel);
                assert!(validate(bad, allocation, 10_682_368, RadvSampled2dLayout { dst_sel, ..layout }).is_none());
            }
        }
        for alignment in [32768, 98304] {
            assert!(validate_gfx11_radv_optimal_2d_sampled(GfxLevel::Gfx11_5, &bytes(mip), &bytes(allocation), 10_682_368, alignment, layout).is_none());
        }
        assert!(validate_gfx11_radv_optimal_2d_sampled(GfxLevel::Gfx12, &bytes(mip), &bytes(allocation), 10_682_368, 65536, layout).is_none());
        let mut bad = mip;
        bad[3] ^= 1 << 25;
        assert!(validate(bad, allocation, 10_682_368, layout).is_none());
        for (swizzle, valid) in [(5, true), (6, false)] {
            let mut view = mip;
            let mut base = allocation;
            view[3] = (view[3] & !(7 << 25)) | (swizzle << 25);
            base[3] = (base[3] & !(7 << 25)) | (swizzle << 25);
            assert_eq!(validate(view, base, 10_682_368, layout).is_some(), valid);
        }
        let mut bad = mip;
        bad[5] ^= 1 << 20;
        assert!(validate(bad, allocation, 10_682_368, layout).is_none());
        // A different, non-title size and format exercise the computed fields.
        let layout = RadvSampled2dLayout { format: HostImageFormat::R32Float, width: 73, height: 19, levels: 4, base_level: 0, level_count: 4, dst_sel: 0x924 };
        let base = [0x01000400, 0x01630080, 0x00048012, 0x93b30204, 0, 0x00400000, 0, 0];
        let mut view = base;
        view[3] = 0x93b30924;
        assert!(validate(view, base, 65536, layout).is_some());
        assert!(validate(view, base, 65536, RadvSampled2dLayout { width: 74, ..layout }).is_none());
    }

    #[test]
    fn gfx11_optimal_sampled_array_and_volume_require_computed_subresources() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, layout, dimension| validate_gfx11_radv_optimal_sampled(
            GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, 65536, layout, dimension);
        // Actual GFX1151 five-layer sRGB array driver descriptor.
        let array = [0x01000000, 0xc4200080, 0x03ffc3ff, 0xd1b00fac, 4, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba8Srgb, width: 4096, height: 4096, levels: 1, base_level: 0, level_count: 1, dst_sel: 0xfac };
        let dimension = RadvSampledDimension::D2Array { layers: 5, base_layer: 0, layer_count: 5 };
        assert!(validate(array, array, 335_544_320, layout, dimension).is_some());
        let mut selected = array;
        selected[4] = (2 << 16) | 3;
        let dimension = RadvSampledDimension::D2Array { layers: 5, base_layer: 2, layer_count: 2 };
        assert!(validate(selected, array, 335_544_320, layout, dimension).is_some());
        assert!(validate(array, array, 335_544_320, layout, dimension).is_none());
        assert!(validate(selected, array, 335_544_320, layout, RadvSampledDimension::D2Array { layers: 5, base_layer: 4, layer_count: 2 }).is_none());
        assert!(validate(selected, array, 4 * 4096 * 4096, layout, dimension).is_none());
        // Actual independent GFX1151 RGBA16F 3D OPAQUE allocation descriptor.
        let volume = [0x01002000, 0x43900080, 0x001dc035, 0xa1900fac, 0x47, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba16Float, width: 214, height: 120, levels: 1, base_level: 0, level_count: 1, dst_sel: 0xfac };
        let dimension = RadvSampledDimension::D3 { depth: 72 };
        assert!(validate(volume, volume, 18_350_080, layout, dimension).is_some());
        assert!(validate(volume, volume, 18_350_080, layout, RadvSampledDimension::D3 { depth: 71 }).is_none());
        assert!(validate(volume, volume, 4 * 65536, layout, dimension).is_none());
        let mut uav = volume;
        uav[5] |= 1;
        assert!(validate(uav, volume, 18_350_080, layout, dimension).is_none());
        // A non-captured two-level small volume exercises depth minification.
        let volume = [0x01002000, 0x03910080, 0x00010002, 0xa1910fac, 7, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba16Float, width: 9, height: 5, levels: 2, base_level: 0, level_count: 2, dst_sel: 0xfac };
        assert!(validate(volume, volume, 65536, layout, RadvSampledDimension::D3 { depth: 8 }).is_some());
    }

    #[test]
    fn gfx11_packed_float_sampled_identity_and_relocation() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        // Actual gfx1151 B10G11R11_UFLOAT_PACK32 storage-origin sampled
        // descriptor (GFX11_FORMAT_10_11_11_FLOAT=30), strict native proof.
        let raw = [0x01002000, 0xc1e00080, 0x00b3c13f, 0x91b003ac, 0, 0x00400000, 0, 0];
        let raw_bytes = bytes(raw);
        let layout = RadvSampledLayout { format: HostImageFormat::R11G11B10Float, width: 1280, height: 720, levels: 1, base_level: 0, level_count: 1, dst_sel: 0x3ac };
        let expected = QualifiedRadvSampledLayout::Gfx11 { layout, dimension: RadvSampledDimension::D2, tiling: Gfx11SampledTiling::Optimal64KiB };
        let view = RadvImageView { descriptor: &raw_bytes, allocation_descriptor: &raw_bytes, va: 0x123456780000, size: 3_932_160, alignment: 65536 };
        let mut relocated = raw;
        relocated[0] = (view.va >> 8) as u32;
        relocated[1] = (relocated[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, view, expected), Some(relocated));
        let mut wrong = raw;
        wrong[1] ^= 1 << 20; // Other packed component order is format31.
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bytes(wrong), ..view }, expected).is_none());
        let mut wrong = raw;
        wrong[3] = (wrong[3] & !0xfff) | 0xfac; // Three-channel identity requires alpha=one.
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, RadvImageView { allocation_descriptor: &bytes(wrong), ..view }, expected).is_none());
        // Independent dimensions exercise the four-byte minimum without a
        // capture-specific size or extent predicate.
        let layout = RadvSampledLayout { width: 129, height: 65, ..layout };
        let odd = [0x01002000, 0x01e00080, 0x00100020, 0x91b003ac, 0, 0x00400000, 0, 0];
        assert!(validate_gfx11_radv_optimal_2d_sampled(GfxLevel::Gfx11_5, &bytes(odd), &bytes(odd), 65536, 65536, layout).is_some());
    }

    #[test]
    fn gfx12_rg32uint_storage_checks_computed_writable_footprint_and_pte_fields() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        // Actual gfx1201 stock/native full clear and writable lease proof.
        let raw = [0x01002000, 0xc0600080, 0x0167c27f, 0x9030022c, 0, 0x00400000, 0x00348000, 0];
        let size = 30_146_560;
        assert_eq!(validate_gfx12_radv_rg32uint_storage(&bytes(raw), size, 65536, 2560, 1440), Some(0x800100200000));
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(raw), size - 65536, 65536, 2560, 1440).is_none());
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(raw), size + 65536, 65536, 2560, 1440).is_none());
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(raw), size, 65536, 2559, 1440).is_none());
        let mut read_only = raw;
        read_only[6] &= !(1 << 20);
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(read_only), size, 65536, 2560, 1440).is_none());
        // Independent odd extent requires four complete 128x64 blocks.
        let odd = [0x01002000, 0x00600080, 0x00100020, 0x9030022c, 0, 0x00400000, 0x00348000, 0];
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(odd), 4 * 65536, 65536, 129, 65).is_some());
        assert!(validate_gfx12_radv_rg32uint_storage(&bytes(odd), 3 * 65536, 65536, 129, 65).is_none());
        let raw_bytes = bytes(raw);
        let view = RadvImageView { descriptor: &raw_bytes, allocation_descriptor: &raw_bytes, va: 0x123456780000, size, alignment: 65536 };
        let mut relocated = raw;
        relocated[0] = (view.va >> 8) as u32;
        relocated[1] = (relocated[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx12_qualified_rg32uint_storage(GfxLevel::Gfx12, view, 2560, 1440), Some(relocated));
        assert!(relocate_gfx12_qualified_rg32uint_storage(GfxLevel::Gfx11_5, view, 2560, 1440).is_none());
    }

    #[test]
    fn qualified_sampled_relocation_rechecks_layout_and_preserves_view_fields() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let va = 0x123456780000;
        let base = [0x01002000, 0xc1680080, 0x00b3c13f, 0x93b80204, 0, 0x00400000, 0, 0];
        let mut sampled = base;
        sampled[3] = 0x93b80924;
        let layout = RadvSampledLayout { format: HostImageFormat::R32Float, width: 1280, height: 720, levels: 9, base_level: 0, level_count: 9, dst_sel: 0x924 };
        let expected = QualifiedRadvSampledLayout::Gfx11 { layout, dimension: RadvSampledDimension::D2, tiling: Gfx11SampledTiling::Optimal64KiB };
        let base_bytes = bytes(base);
        let sampled_bytes = bytes(sampled);
        let view = RadvImageView { descriptor: &sampled_bytes, allocation_descriptor: &base_bytes, va, size: 5_570_560, alignment: 65536 };
        let mut relocated = sampled;
        relocated[0] = (va >> 8) as u32;
        relocated[1] = (relocated[1] & !0xff) | ((va >> 40) as u32 & 0xff);
        assert_eq!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, view, expected), Some(relocated));
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx12, view, expected).is_none());
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, RadvImageView { va: va + 256, ..view }, expected).is_none());
        let wrong = QualifiedRadvSampledLayout::Gfx11 { layout: RadvSampledLayout { width: 1279, ..layout }, dimension: RadvSampledDimension::D2, tiling: Gfx11SampledTiling::Optimal64KiB };
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, view, wrong).is_none());

        let base = [0x01002000, 0xc0dcb080, 0x01ffc1ff, 0x90358fac, 0, 0x00400000, 0x00248000, 0];
        let mut mip = base;
        mip[1] |= 2 << 25;
        mip[3] = 0x90310fac;
        let base_bytes = bytes(base);
        let mip_bytes = bytes(mip);
        let layout = RadvSampledLayout { format: RadvBcFormat::Bc1Srgb, width: 2048, height: 2048, levels: 12, base_level: 2, level_count: 1, dst_sel: 0xfac };
        let expected = QualifiedRadvSampledLayout::Gfx12Bc { layout, tiling: Gfx12Sampled2dTiling::Optimal64KiB };
        let view = RadvImageView { descriptor: &mip_bytes, allocation_descriptor: &base_bytes, va, size: 2_818_048, alignment: 65536 };
        let mut relocated = mip;
        relocated[0] = (va >> 8) as u32;
        relocated[1] = (relocated[1] & !0xff) | ((va >> 40) as u32 & 0xff);
        assert_eq!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx12, view, expected), Some(relocated));
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, view, expected).is_none());
        let mut compressed_write = mip;
        compressed_write[6] |= 1 << 20;
        assert!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx12, RadvImageView { descriptor: &bytes(compressed_write), ..view }, expected).is_none());
    }

    #[test]
    fn gfx11_uint_unorm_alias_validates_both_actual_formats() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, layout| validate_gfx11_radv_uint_unorm_alias(GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, 65536, layout);
        // Actual stock/native physically qualified mutable-format allocations.
        for (format, width, height, uint_word, unorm_word, extent, word3, size, dst_sel) in [
            (HostImageFormat::R8Unorm, 3840, 2160, 0xc0500080, 0xc0100080, 0x021bc3bf, 0x93b00204, 8_847_360, 0x204),
            (HostImageFormat::Rg8Unorm, 1920, 1080, 0xc1200080, 0xc0e00080, 0x010dc1df, 0x91b0022c, 4_718_592, 0x22c),
        ] {
            let base = [0x01002000, uint_word, extent, word3, 0, 0x00400000, 0, 0];
            let mut view = base;
            view[1] = unorm_word;
            let layout = RadvSampledLayout { format, width, height, levels: 1, base_level: 0, level_count: 1, dst_sel };
            assert_eq!(validate(view, base, size, layout), Some(0x800100200000));
            assert!(validate(view, view, size, layout).is_none());
            assert!(validate(base, base, size, layout).is_none());
            let mut wrong = base;
            wrong[0] += 256;
            assert!(validate(view, wrong, size, layout).is_none());
            wrong = base;
            wrong[2] ^= 1;
            assert!(validate(view, wrong, size, layout).is_none());
            wrong = base;
            wrong[6] = 1;
            assert!(validate(view, wrong, size, layout).is_none());
            assert!(validate(view, base, 65536, layout).is_none());
        }
        // Different dimensions and allocation size exercise computed admission.
        let layout = RadvSampledLayout { format: HostImageFormat::Rg8Unorm, width: 129, height: 65, levels: 1, base_level: 0, level_count: 1, dst_sel: 0x22c };
        let base = [0x01002000, 0x01200080, 0x00100020, 0x91b0022c, 0, 0x00400000, 0, 0];
        let mut view = base;
        view[1] = 0x00e00080;
        assert!(validate(view, base, 65536, layout).is_some());
        let mut wrong = view;
        wrong[3] ^= 1 << 20;
        assert!(validate(wrong, base, 65536, layout).is_none());
    }

    #[test]
    fn gfx11_optimal_sampled_bc_layout_counts_blocks_across_mips() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, layout| validate_gfx11_radv_optimal_bc2d_sampled(GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, 4096, layout);
        // Actual 8x8 three-level individual mip descriptors. The canonical
        // full allocation descriptor has the same fields with last level 2.
        for (format, word1, word3, dst_sel) in [
            (RadvBcFormat::Bc1Srgb, 0xc6e20080, 0x91622fac, 0xfac),
            (RadvBcFormat::Bc4Unorm, 0xc7320080, 0x93622204, 0x204),
            (RadvBcFormat::Bc5Unorm, 0xc7520080, 0x9162222c, 0x22c),
        ] {
            let mip = [0x01000400, word1, 0x0001c001, word3, 0, 0x00400000, 0, 0];
            let mut base = mip;
            base[3] &= !(15 << 12);
            let layout = RadvSampledLayout { format, width: 8, height: 8, levels: 3, base_level: 2, level_count: 1, dst_sel };
            assert!(validate(mip, base, 4096, layout).is_some());
            assert!(validate(base, base, 4096, layout).is_none());
        }
        // Odd dimensions force block rounding at the first level. The full
        // logical BC7 chain occupies 8976 + 2048 + 512 bytes.
        let layout = RadvSampledLayout { format: RadvBcFormat::Bc7Unorm, width: 129, height: 65, levels: 3, base_level: 0, level_count: 3, dst_sel: 0xfac };
        let base = [0x01000400, 0x07920080, 0x00100020, 0x91620fac, 0, 0x00400000, 0, 0];
        assert!(validate(base, base, 12288, layout).is_some());
        assert!(validate(base, base, 8192, layout).is_none());
        let mut bad = base;
        bad[3] = (bad[3] & !(31 << 20)) | (27 << 20);
        assert!(validate(bad, bad, 12288, layout).is_none());
    }

    #[test]
    fn gfx11_sampled_bc_64k_layout_uses_actual_full_view_and_mip_range() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        for (format, word1, word3, dst_sel, size) in [
            (RadvBcFormat::Bc1Unorm, 0xc6db0080, 0x91ab0fac, 0xfac, 2_818_048),
            (RadvBcFormat::Bc1Srgb, 0xc6eb0080, 0x91ab0fac, 0xfac, 2_818_048),
            (RadvBcFormat::Bc4Unorm, 0xc73b0080, 0x93ab0204, 0x204, 2_818_048),
            (RadvBcFormat::Bc7Unorm, 0xc79b0080, 0x91ab0fac, 0xfac, 5_636_096),
            (RadvBcFormat::Bc7Srgb, 0xc7ab0080, 0x91ab0fac, 0xfac, 5_636_096),
        ] {
            let base = [0x01002000, word1, 0x01ffc1ff, word3, 0, 0x00400000, 0, 0];
            let base_bytes = bytes(base);
            for mip in [0, 3, 11] {
                let mut sampled = base;
                sampled[3] |= mip << 12;
                let sampled_bytes = bytes(sampled);
                let layout = RadvSampledLayout { format, width: 2048, height: 2048, levels: 12, base_level: mip, level_count: 12 - mip, dst_sel };
                let expected = QualifiedRadvSampledLayout::Gfx11Bc64KiB { layout };
                assert!(validate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, &sampled_bytes, &base_bytes, size, 65536, expected).is_some());
                assert!(validate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, &sampled_bytes, &base_bytes, size, 4096, expected).is_none());
                assert!(validate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, &sampled_bytes, &base_bytes, size, 65536, QualifiedRadvSampledLayout::Gfx11Bc { layout }).is_none());
                let va = 0x123456780000;
                let view = RadvImageView { descriptor: &sampled_bytes, allocation_descriptor: &base_bytes, va, size, alignment: 65536 };
                let mut relocated = sampled;
                relocated[0] = (va >> 8) as u32;
                relocated[1] = (relocated[1] & !0xff) | ((va >> 40) as u32 & 0xff);
                assert_eq!(relocate_qualified_radv_sampled_view(GfxLevel::Gfx11_5, view, expected), Some(relocated));
            }
        }
        // A non-captured extent with independently computed BC block count.
        let layout = RadvSampledLayout { format: RadvBcFormat::Bc7Unorm, width: 129, height: 65, levels: 3, base_level: 0, level_count: 3, dst_sel: 0xfac };
        let raw = [0x01002000, 0x07920080, 0x00100020, 0x91a20fac, 0, 0x00400000, 0, 0];
        assert!(validate_gfx11_radv_optimal_bc2d_sampled_64k(GfxLevel::Gfx11_5, &bytes(raw), &bytes(raw), 65536, 65536, layout).is_some());
        assert!(validate_gfx11_radv_optimal_bc2d_sampled_64k(GfxLevel::Gfx12, &bytes(raw), &bytes(raw), 65536, 65536, layout).is_none());
        let mut wrong = raw;
        wrong[3] = (wrong[3] & !(31 << 20)) | (22 << 20);
        assert!(validate_gfx11_radv_optimal_bc2d_sampled_64k(GfxLevel::Gfx11_5, &bytes(wrong), &bytes(wrong), 65536, 65536, layout).is_none());
        for (format, code, selectors) in [(RadvBcFormat::Bc3Unorm, 113, 0xfac), (RadvBcFormat::Bc5Unorm, 117, 0x22c)] {
            let mut unqualified = raw;
            unqualified[1] = (unqualified[1] & !(0xff << 20)) | (code << 20);
            unqualified[3] = (unqualified[3] & !0xfff) | selectors;
            let layout = RadvSampledLayout { format, dst_sel: selectors as u16, ..layout };
            assert!(validate_gfx11_radv_optimal_bc2d_sampled_64k(GfxLevel::Gfx11_5, &bytes(unqualified), &bytes(unqualified), 65536, 65536, layout).is_none());
        }
    }

    #[test]
    fn gfx11_sampled_small_tiled_and_linear_layouts_use_qualified_driver_tiling() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, alignment, layout, dimension, tiling| validate_gfx11_radv_sampled_with_tiling(
            GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, alignment, layout, dimension, tiling);
        // Actual RG8 three mip views; canonical full allocation includes last mip 2.
        let base = [0x01000400, 0xc0e20080, 0x0001c001, 0x9162022c, 0, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rg8Unorm, width: 8, height: 8, levels: 3, base_level: 0, level_count: 3, dst_sel: 0x22c };
        let tiling = Gfx11SampledTiling::Optimal4KiB;
        assert!(validate(base, base, 4096, 4096, layout, RadvSampledDimension::D2, tiling).is_some());
        assert!(validate(base, base, 65536, 65536, layout, RadvSampledDimension::D2, Gfx11SampledTiling::Optimal64KiB).is_none());
        // Actual qualified R32 storage-origin array layout, four layers.
        let base = [0x01000400, 0xc1400080, 0x000fc00f, 0xd3600204, 3, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::R32Uint, width: 64, height: 64, levels: 1, base_level: 0, level_count: 1, dst_sel: 0x204 };
        assert!(validate(base, base, 65536, 4096, layout, RadvSampledDimension::D2Array { layers: 4, base_layer: 0, layer_count: 4 }, tiling).is_some());
        // Actual small RGBA8 volume, canonical full range descriptor.
        let base = [0x01000400, 0xc2a20080, 0x0000c000, 0xa1520fac, 3, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba8Unorm, width: 4, height: 4, levels: 3, base_level: 0, level_count: 3, dst_sel: 0xfac };
        assert!(validate(base, base, 4096, 4096, layout, RadvSampledDimension::D3 { depth: 4 }, tiling).is_some());
        // Actual tightly packed linear modifier zero RGBA16F allocation.
        let base = [0x01002000, 0xc3900080, 0x0086c1df, 0x90000fac, 0, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba16Float, width: 1920, height: 540, levels: 1, base_level: 0, level_count: 1, dst_sel: 0xfac };
        let tiling = Gfx11SampledTiling::Linear { row_pitch: 15360 };
        assert!(validate(base, base, 8_294_400, 256, layout, RadvSampledDimension::D2, tiling).is_some());
        assert!(validate(base, base, 8_294_400, 256, layout, RadvSampledDimension::D2, Gfx11SampledTiling::Linear { row_pitch: 15616 }).is_none());
        assert!(validate(base, base, 8_294_144, 256, layout, RadvSampledDimension::D2, tiling).is_none());
    }

    #[test]
    fn gfx11_depth_stencil_sampled_layout_computes_both_plane_extents() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, layout| validate_gfx11_radv_depth_stencil_sampled(GfxLevel::Gfx11_5, &bytes(view), &bytes(base), size, 65536, layout);
        // Actual GFX1151 D32S8 dedicated OPAQUE depth-aspect allocation.
        let base = [0x01002000, 0xc1600080, 0x0167c27f, 0x93800204, 0, 0x00400000, 0, 0];
        let mut view = base;
        view[3] = 0x93800924;
        let layout = RadvSampledLayout { format: HostImageFormat::R32Float, width: 2560, height: 1440, levels: 1, base_level: 0, level_count: 1, dst_sel: 0x924 };
        assert!(validate(view, base, 19_660_800, layout).is_some());
        assert!(validate(view, base, 19_660_800 - 65536, layout).is_none());
        assert!(validate(view, base, 19_660_800 + 65536, layout).is_none());
        let mut bad = view;
        bad[6] = 1 << 21;
        assert!(validate(bad, base, 19_660_800, layout).is_none());
        // A different size derives fifteen depth blocks and six stencil blocks.
        let base = [0x01002000, 0xc1600080, 0x0059c09f, 0x93800204, 0, 0x00400000, 0, 0];
        let layout = RadvSampledLayout { width: 640, height: 360, dst_sel: 0x204, ..layout };
        assert!(validate(base, base, 21 * 65536, layout).is_some());
        assert!(validate(base, base, 15 * 65536, layout).is_none());
    }

    #[test]
    fn gfx12_sampled_2d_layout_preserves_read_compression_and_real_pitch() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, alignment, layout, tiling| validate_gfx12_radv_sampled_2d(
            &bytes(view), &bytes(base), size, alignment, layout, tiling);
        // Actual optimal GFX1201 RGBA16F sampled storage-origin allocation.
        let optimal = [0x01002000, 0xc0720080, 0x00b3c13f, 0x90300fac, 0, 0x00400000, 0x00248000, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba16Float, width: 1280, height: 720, levels: 1, base_level: 0, level_count: 1, dst_sel: 0xfac };
        let tiling = Gfx12Sampled2dTiling::Optimal64KiB;
        assert!(validate(optimal, optimal, 7_864_320, 65536, layout, tiling).is_some());
        for mask in [1 << 20, 1 << 21, 1 << 22, 1 << 15, 1 << 17] {
            let mut bad = optimal;
            bad[6] ^= mask;
            assert!(validate(bad, bad, 7_864_320, 65536, layout, tiling).is_none());
        }
        let mut different = optimal;
        different[6] ^= 1 << 18;
        assert!(validate(different, different, 7_864_320, 65536, layout, tiling).is_some());
        assert!(validate(different, optimal, 7_864_320, 65536, layout, tiling).is_none());
        // Actual GFX1201 linear DMA_BUF allocation and driver pitch.
        let linear = [0x01002000, 0xc0720080, 0x0086c1df, 0x90000fac, 0x77f, 0x00400000, 0x00208000, 0];
        let layout = RadvSampledLayout { width: 1920, height: 540, ..layout };
        let tiling = Gfx12Sampled2dTiling::Linear { row_pitch: 15360 };
        assert!(validate(linear, linear, 8_294_400, 256, layout, tiling).is_some());
        assert!(validate(linear, linear, 8_294_400, 256, layout, Gfx12Sampled2dTiling::Linear { row_pitch: 15352 }).is_none());
        assert!(validate(linear, linear, 8_294_144, 256, layout, tiling).is_none());
        // Independently sized 2D allocation with a padded linear pitch.
        let padded = [0x01002000, 0x002c0080, 0x00048012, 0x92000204, 0x7f, 0x00400000, 0x00208000, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::R32Float, width: 73, height: 19, dst_sel: 0x204, ..layout };
        assert!(validate(padded, padded, 19 * 512, 256, layout, Gfx12Sampled2dTiling::Linear { row_pitch: 512 }).is_some());
    }

    #[test]
    fn gfx12_sampled_bc_layout_uses_actual_mip_range_and_block_footprint() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let validate = |view, base, size, layout| validate_gfx12_radv_bc_sampled_2d(
            &bytes(view), &bytes(base), size, 65536, layout, Gfx12Sampled2dTiling::Optimal64KiB);
        // Actual GFX1201 12-level BC1 sRGB material descriptor fields.
        let base = [0x01002000, 0xc0dcb080, 0x01ffc1ff, 0x90358fac, 0, 0x00400000, 0x00248000, 0];
        let layout = RadvSampledLayout { format: RadvBcFormat::Bc1Srgb, width: 2048, height: 2048, levels: 12, base_level: 0, level_count: 12, dst_sel: 0xfac };
        assert!(validate(base, base, 2_818_048, layout).is_some());
        let mut view = base;
        view[1] |= 2 << 25;
        view[3] = 0x90310fac;
        let layout = RadvSampledLayout { base_level: 2, level_count: 1, ..layout };
        assert!(validate(view, base, 2_818_048, layout).is_some());
        assert!(validate(base, base, 2_818_048, layout).is_none());
        assert!(validate(view, base, 1_048_576, layout).is_none());
    }

    #[test]
    fn gfx12_sampled_volume_and_depth_layout_compare_full_allocation() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let volume = |view, base, size, layout, depth| validate_gfx12_radv_sampled_3d(
            &bytes(view), &bytes(base), size, 256, layout, depth);
        // Actual GFX1201 RGBA8 volume per-mip descriptor fields; canonical
        // full base view spans all three allocated levels.
        let base = [0x01000400, 0xc0542080, 0x0000c000, 0xa0010fac, 3, 0x00400000, 0x00208000, 0];
        let layout = RadvSampledLayout { format: HostImageFormat::Rgba8Unorm, width: 4, height: 4, levels: 3, base_level: 0, level_count: 3, dst_sel: 0xfac };
        assert!(volume(base, base, 7168, layout, 4).is_some());
        let mut mip = base;
        mip[1] = 0xc4542080;
        let layout = RadvSampledLayout { base_level: 2, level_count: 1, ..layout };
        assert!(volume(mip, base, 7168, layout, 4).is_some());
        assert!(volume(mip, base, 7168, layout, 3).is_none());
        assert!(volume(mip, base, 256, layout, 4).is_none());
        let mut cut = mip;
        cut[4] |= 1 << 16;
        assert!(volume(cut, base, 7168, layout, 4).is_none());
        // Actual GFX1201 D32S8 depth-aspect allocation, both planes present.
        let depth = |view, base, size, layout| validate_gfx12_radv_depth_stencil_sampled(
            &bytes(view), &bytes(base), size, 65536, layout);
        let base = [0x01002000, 0xc02c0080, 0x0167c27f, 0x92300204, 0, 0x00400000, 0x00208000, 0];
        let mut view = base;
        view[3] = 0x92300924;
        let layout = RadvSampledLayout { format: HostImageFormat::R32Float, width: 2560, height: 1440, levels: 1, base_level: 0, level_count: 1, dst_sel: 0x924 };
        assert!(depth(view, base, 19_660_800, layout).is_some());
        assert!(depth(view, base, 19_660_800 - 65536, layout).is_none());
        let base = [0x01002000, 0xc02c0080, 0x0059c09f, 0x92300204, 0, 0x00400000, 0x00208000, 0];
        let layout = RadvSampledLayout { width: 640, height: 360, dst_sel: 0x204, ..layout };
        assert!(depth(base, base, 21 * 65536, layout).is_some());
    }

    #[test]
    fn radv_bc_mip_view_relocates_only_allocation_base() {
        // Stock gfx1151 descriptor_buffer extraction for 8x8 BC1, three mips.
        let base = [0x01000400u32, 0xc6d20080, 0x0001c001, 0x91600fac, 0, 0x00400000, 0, 0];
        let mut mip = base;
        mip[3] = 0x91622fac;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let base_bytes = bytes(base);
        let mip_bytes = bytes(mip);
        let view = RadvImageView { descriptor: &mip_bytes, allocation_descriptor: &base_bytes, va: 0xffff8000_01000000, size: 4096, alignment: 4096 };
        let mut expected = mip;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_radv_image_view(GfxLevel::Gfx11_5, view), Some(expected));
        assert!(relocate_radv_image_view(GfxLevel::Gfx12, view).is_none());
        assert!(relocate_radv_image_view(GfxLevel::Gfx11_5, RadvImageView { va: view.va + 256, ..view }).is_none());
        assert!(relocate_radv_image_view(GfxLevel::Gfx11_5, RadvImageView { va: 0, ..view }).is_none());
        for (word, bits) in [(0, 16), (3, 7 << 28), (5, 1 << 26), (6, 1 << 21), (7, 1)] {
            let mut bad = mip;
            bad[word] ^= bits;
            assert!(relocate_radv_image_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bytes(bad), ..view }).is_none());
        }
        let mut auxiliary = mip_bytes.clone();
        auxiliary.resize(64, 0);
        assert_eq!(relocate_radv_image_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &auxiliary, ..view }), Some(expected));
        auxiliary[32] = 1;
        assert!(relocate_radv_image_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &auxiliary, ..view }).is_none());
    }

    #[test]
    fn gfx11_sampled_depth_relocation_preserves_view_swizzle() {
        // Actual gfx1151 D32S8 OPAQUE_FD depth-aspect descriptor.
        let base = [0x01002000u32, 0xc1600080, 0x0167c27f, 0x93800204, 0, 0x00400000, 0, 0];
        let mut replicated = base;
        replicated[3] = 0x93800924;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let base_bytes = bytes(base);
        let view_bytes = bytes(replicated);
        let view = RadvImageView { descriptor: &view_bytes, allocation_descriptor: &base_bytes, va: 0xffff8000_01000000, size: 19_660_800, alignment: 65536 };
        let mut expected = replicated;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, view), Some(expected));
        assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx12, view).is_none());
        assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11, view).is_none());
        assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, RadvImageView { va: view.va + 4096, ..view }).is_none());
        assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, RadvImageView { size: view.size - 1, ..view }).is_none());
        assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, RadvImageView { allocation_descriptor: &view_bytes, ..view }).is_none());
        for (word, bits) in [(0, 256), (1, 1 << 20), (2, 1), (3, 1 << 20), (3, 1 << 12), (3, 1), (4, 1), (6, 1 << 21), (7, 1)] {
            let mut bad = replicated;
            bad[word] ^= bits;
            assert!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bytes(bad), ..view }).is_none());
        }
        expected[3] = base[3];
        assert_eq!(relocate_gfx11_sampled_radv_depth_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &base_bytes, ..view }), Some(expected));
    }

    #[test]
    fn gfx11_sampled_colour_modifier_relocation_uses_actual_descriptor() {
        let modifier = 0x0200_0000_1860_1b04;
        // Actual 3840x2160 RGBA16F tiled DMA_BUF export.
        let base = [0x01002000u32, 0xc3900080, 0x021bc3bf, 0x91b00fac, 0, 0x00400000, 0, 0];
        let bytes = |words: [u32; 8]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let raw = bytes(base);
        let view = RadvImageView { descriptor: &raw, allocation_descriptor: &raw, va: 0xffff8000_01000000, size: 66_846_720, alignment: 65536 };
        let mut expected = base;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, view, modifier), Some(expected));
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx12, view, modifier).is_none());
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, view, 0).is_none());
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, view, modifier | (1 << 13)).is_none());
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { size: 4096, ..view }, modifier).is_none());
        for (word, bits) in [(0, 256), (1, 1 << 20), (2, 1), (3, 1 << 20), (3, 1 << 12), (4, 1), (6, 1 << 21), (7, 1)] {
            let mut bad = base;
            bad[word] ^= bits;
            assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bytes(bad), ..view }, modifier).is_none());
        }
        let mut swizzled = base;
        swizzled[3] = 0x91b00924;
        expected[3] = swizzled[3];
        assert_eq!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bytes(swizzled), ..view }, modifier), Some(expected));
    }

    #[test]
    fn gfx11_sampled_linear_colour_modifier_has_calibrated_alignment() {
        // Actual 1920x540 RGBA16F tightly packed linear DMA_BUF export.
        let base = [0x01002000u32, 0xc3900080, 0x0086c1df, 0x90000fac, 0, 0x00400000, 0, 0];
        let bytes = |words: [u32; 8]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let raw = bytes(base);
        let view = RadvImageView { descriptor: &raw, allocation_descriptor: &raw, va: 0xffff8000_01000100, size: 8_294_400, alignment: 256 };
        let mut expected = base;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, view, 0), Some(expected));
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, view, 0x0200_0000_1860_1b04).is_none());
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { alignment: 128, ..view }, 0).is_none());
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { size: view.size - 1, ..view }, 0).is_none());
        let mut bad = base;
        bad[4] = 1; // Explicit pitch override has no calibration.
        let bad_bytes = bytes(bad);
        assert!(relocate_gfx11_sampled_radv_colour_modifier_view(GfxLevel::Gfx11_5, RadvImageView { descriptor: &bad_bytes, allocation_descriptor: &bad_bytes, ..view }, 0).is_none());
    }

    #[test]
    fn gfx12_sampled_depth_relocation_preserves_read_compression_and_swizzle() {
        // Actual gfx1201 92ef09dc native queue identity/RRRR sample proof.
        let base = [0x01002000u32, 0xc02c0080, 0x0167c27f, 0x92300204, 0, 0x00400000, 0x00208000, 0];
        let mut replicated = base;
        replicated[3] = 0x92300924;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let base_bytes = bytes(base);
        let view_bytes = bytes(replicated);
        let view = RadvImageView { descriptor: &view_bytes, allocation_descriptor: &base_bytes, va: 0xffff8000_01000000, size: 19_660_800, alignment: 65536 };
        let mut expected = replicated;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx12_sampled_radv_depth_view(view), Some(expected));
        assert!(relocate_gfx12_sampled_radv_depth_view(RadvImageView { size: view.size - 1, ..view }).is_none());
        assert!(relocate_gfx12_sampled_radv_depth_view(RadvImageView { va: view.va + 4096, ..view }).is_none());
        assert!(relocate_gfx12_sampled_radv_depth_view(RadvImageView { allocation_descriptor: &view_bytes, ..view }).is_none());
        for (word, bits) in [(0, 256), (1, 1 << 17), (2, 1), (3, 1 << 20), (3, 1 << 12), (3, 1), (4, 1), (6, 1 << 20), (6, 1 << 21), (7, 1)] {
            let mut bad = replicated;
            bad[word] ^= bits;
            assert!(relocate_gfx12_sampled_radv_depth_view(RadvImageView { descriptor: &bytes(bad), ..view }).is_none());
        }
        expected[3] = base[3];
        assert_eq!(relocate_gfx12_sampled_radv_depth_view(RadvImageView { descriptor: &base_bytes, ..view }), Some(expected));
    }

    #[test]
    fn gfx12_title_sampled_classes_relocate_actual_raw_views() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        // Raw views from ca094e85 and 2b3c68be, all actual native samples.
        for (base, size, alignment) in [
            ([0x01000400u32, 0xc0e22080, 0x0001c001, 0x90100fac, 0, 0x00400000, 0x00248000, 0], 768, 256),
            ([0x01000400, 0xc0e42080, 0x0001c001, 0x90100fac, 0, 0x00400000, 0x00248000, 0], 768, 256),
            ([0x01000400, 0xc0ea2080, 0x0001c001, 0x9010022c, 0, 0x00400000, 0x00248000, 0], 768, 256),
            ([0x01000400, 0xc0022080, 0x0001c001, 0x92100204, 0, 0x00400000, 0x00248000, 0], 768, 256),
            ([0x01000400, 0xc01c2080, 0x0001c001, 0x9010022c, 0, 0x00400000, 0x00248000, 0], 768, 256),
            ([0x01000400, 0xc01c0080, 0x00164027, 0x9020022c, 0, 0x00400000, 0x00248000, 0], 36864, 4096),
            ([0x01002000, 0xc0720080, 0x021bc3bf, 0x90300fac, 0, 0x00400000, 0x00248000, 0], 66_846_720, 65536),
        ] {
            let raw = bytes(base);
            let view = RadvImageView { descriptor: &raw, allocation_descriptor: &raw, va: 0xffff8000_01000000, size, alignment };
            let mut expected = base;
            expected[0] = (view.va >> 8) as u32;
            expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
            assert_eq!(relocate_gfx12_sampled_radv_image_view(view), Some(expected));
        }
        let base = [0x01002000u32, 0xc0720080, 0x0086c1df, 0x90000fac, 0x77f, 0x00400000, 0x00208000, 0];
        let raw = bytes(base);
        let view = RadvImageView { descriptor: &raw, allocation_descriptor: &raw, va: 0xffff8000_01000100, size: 8_294_400, alignment: 256 };
        let mut expected = base;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx12_sampled_radv_linear_colour_view(view, 0), Some(expected));
        assert!(relocate_gfx12_sampled_radv_linear_colour_view(view, 1).is_none());
        assert!(relocate_gfx12_sampled_radv_linear_colour_view(RadvImageView { size: view.size - 1, ..view }, 0).is_none());
        assert!(relocate_gfx12_sampled_radv_image_view(view).is_none());
    }

    #[test]
    fn gfx12_large_bc_material_requires_exact_footprint() {
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        for (format, word3, size) in [
            (110, 0x90358fac, 2_818_048),
            (115, 0x92358204, 2_818_048),
            (113, 0x90358fac, 5_636_096),
            (114, 0x90358fac, 5_636_096),
            (117, 0x9035822c, 5_636_096),
            (121, 0x90358fac, 5_636_096),
            (122, 0x90358fac, 5_636_096),
        ] {
            let base = [0x01002000, 0xc000b080 | (format << 17), 0x01ffc1ff, word3, 0, 0x00400000, 0x00248000, 0];
            let base_bytes = bytes(base);
            for mip in [0, 3, 11] {
                let mut descriptor = base;
                descriptor[1] |= mip << 25;
                let raw = bytes(descriptor);
                let view = RadvImageView { descriptor: &raw, allocation_descriptor: &base_bytes, va: 0xffff8000_01000000, size, alignment: 65536 };
                descriptor[0] = (view.va >> 8) as u32;
                descriptor[1] = (descriptor[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
                assert_eq!(relocate_gfx12_sampled_radv_image_view(view), Some(descriptor));
                assert!(relocate_gfx12_sampled_radv_image_view(RadvImageView { size: size - 1, ..view }).is_none());
                assert!(relocate_gfx12_sampled_radv_image_view(RadvImageView { alignment: 4096, ..view }).is_none());
            }
        }
    }

    #[test]
    fn gfx12_sampled_bc1_relocation_preserves_compression_and_mips() {
        // Actual 6866d656 gfx1201 native-queue BC1 stock view calibration.
        let base = [0x01000400u32, 0xc0da2080, 0x0001c001, 0x90100fac, 0, 0x00400000, 0x00248000, 0];
        let mut mip = base;
        mip[1] = 0xc4da2080;
        mip[3] = 0x90110fac;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let base_bytes = bytes(base);
        let mip_bytes = bytes(mip);
        let view = RadvImageView { descriptor: &mip_bytes, allocation_descriptor: &base_bytes, va: 0xffff8000_01000000, size: 768, alignment: 256 };
        let mut expected = mip;
        expected[0] = (view.va >> 8) as u32;
        expected[1] = (expected[1] & !0xff) | ((view.va >> 40) as u32 & 0xff);
        assert_eq!(relocate_gfx12_sampled_radv_image_view(view), Some(expected));
        assert!(relocate_radv_image_view(GfxLevel::Gfx12, view).is_none());
        assert!(relocate_gfx12_sampled_radv_image_view(RadvImageView { va: view.va + 1, ..view }).is_none());
        for (word, bits) in [(0, 16), (1, 1 << 17), (3, 1 << 20), (6, 1 << 20), (6, 1 << 21), (6, 1 << 22), (7, 1)] {
            let mut bad = mip;
            bad[word] ^= bits;
            assert!(relocate_gfx12_sampled_radv_image_view(RadvImageView { descriptor: &bytes(bad), ..view }).is_none());
        }
    }

    #[test]
    fn gfx12_sampled_bc_formats_relocate_actual_distinct_descriptors() {
        // Exact fa69a228 hardware-native mip view references; BC4 also has
        // a distinct BC_SWIZZLE and DST_SEL, which must remain intact.
        for (word1, word3) in [(0xc0dc2080u32, 0x90100facu32), (0xc0e62080, 0x92100204), (0xc0f22080, 0x90100fac), (0xc0f42080, 0x90100fac)] {
            let base = [0x01000400, word1, 0x0001c001, word3, 0, 0x00400000, 0x00248000, 0];
            let mut mip = base;
            mip[1] |= 2 << 25;
            mip[3] |= 2 << 15;
            let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
            let view = RadvImageView { descriptor: &bytes(mip), allocation_descriptor: &bytes(base), va: 0xffff8000_01000000, size: 768, alignment: 256 };
            let relocated = relocate_gfx12_sampled_radv_image_view(view).unwrap();
            assert_eq!(&relocated[2..], &mip[2..]);
            assert_eq!(relocated[1] & !0xff, mip[1] & !0xff);
        }
    }

    #[test]
    fn gfx12_sampled_volume_relocation_preserves_compression_depth_and_mips() {
        // Actual ea29baac gfx1201 native-queue RGBA8 3D stock view calibration.
        let base = [0x01000400u32, 0xc0542080, 0x0000c000, 0xa0000fac, 3, 0x00400000, 0x00208000, 0];
        let mut mip = base;
        mip[1] = 0xc4542080;
        mip[3] = 0xa0010fac;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let view = RadvImageView { descriptor: &bytes(mip), allocation_descriptor: &bytes(base), va: 0xffff8000_01000000, size: 7168, alignment: 256 };
        let relocated = relocate_gfx12_sampled_radv_image_view(view).unwrap();
        assert_eq!(&relocated[2..], &mip[2..]);
        assert_eq!(relocated[1] & !0xff, mip[1] & !0xff);
        let bc = [0x01000400u32, 0xc0da2080, 0x0001c001, 0x90100fac, 0, 0x00400000, 0x00248000, 0];
        assert!(relocate_gfx12_sampled_radv_image_view(RadvImageView { allocation_descriptor: &bytes(bc), ..view }).is_none());
    }

    #[test]
    fn radv_volume_view_keeps_mip_and_depth() {
        let base = [0x01000400u32, 0xc2a20080, 0x0000c000, 0xa1500fac, 3, 0x00400000, 0, 0];
        let mut mip = base;
        mip[3] = 0xa1511fac;
        let bytes = |words: [u32; 8]| words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let view = RadvImageView { descriptor: &bytes(mip), allocation_descriptor: &bytes(base), va: 0xffff8000_01000000, size: 4096, alignment: 4096 };
        let relocated = relocate_radv_image_view(GfxLevel::Gfx11_5, view).unwrap();
        assert_eq!(&relocated[2..], &mip[2..]);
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


// The graphics shadow currently uses two fixed executable slots. Code is
// published under the owning queue's lock, after prior work retired.
#[derive(Default)]
pub struct CodeSlots {
    words: [Vec<u32>; 2],
    generation: u64,
    submitted: u64,
}

impl CodeSlots {
    /// Record exact contents, returning whether the CPU must rewrite the slot.
    /// The first placement has never been fetched and needs no I$ invalidate.
    pub fn update(&mut self, slot: usize, words: &[u32]) -> bool {
        let previous = &mut self.words[slot];
        if previous.as_slice() == words {
            return false;
        }
        if !previous.is_empty() {
            self.generation = self.generation.checked_add(1).expect("code generation overflow");
        }
        previous.clear();
        previous.extend_from_slice(words);
        true
    }

    pub fn instruction_invalidate(&self) -> bool {
        self.generation != self.submitted
    }

    /// A successfully submitted IB contains any required invalidation. A
    /// refused draw or failed submission leaves it pending for the next IB.
    pub fn submitted(&mut self) {
        self.submitted = self.generation;
    }
}

#[cfg(test)]
mod slot_tests {
    use super::CodeSlots;

    #[test]
    fn reused_code_requires_invalidate_until_submitted() {
        let mut slots = CodeSlots::default();
        assert!(slots.update(0, &[1, 2]));
        assert!(slots.update(1, &[3, 4]));
        assert!(!slots.instruction_invalidate());
        assert!(!slots.update(0, &[1, 2]));
        assert!(slots.update(0, &[5]));
        assert!(slots.instruction_invalidate());
        assert!(!slots.update(0, &[5]));
        assert!(slots.instruction_invalidate());
        slots.submitted();
        assert!(!slots.instruction_invalidate());
        assert!(slots.update(1, &[3, 4, 6]));
        assert!(slots.instruction_invalidate());
    }
}
