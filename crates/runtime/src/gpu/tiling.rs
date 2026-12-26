//! gfx10 surface layouts: block dimensions, mip chains (mip tail first, mip
//! 0 last), and element addresses from the swizzle patterns.
//!
//! Follows Mesa addrlib (`src/amd/addrlib`, MIT; see docs/PROVENANCE.md):
//! `Gfx10Lib::ComputeSurfaceInfoMacroTiled`, `GetSwizzlePatternInfo`
//! (non-RB+ tables, as on gfx10.1 parts), `Lib::ComputeThinBlockDimension`,
//! `Lib::ComputeOffsetFromSwizzlePattern`. Thin (2D, array, cube) surfaces,
//! and thick 3D surfaces with standard swizzles and their mip chains
//! (`Lib::ComputeThickBlockDimension`, `Lib::GetMipTailDim`,
//! `Gfx10Lib::GetMaxNumMipsInTail`, `ComputeSurfaceAddrFromCoordMacroTiled`).

use super::swizzle_tables as t;

/// log2 of the GPU's pipe count (GB_ADDR_CONFIG.NUM_PIPES), used by the
/// XOR swizzle modes. Not known for the PS5 yet (`DS_GPU_PIPES_LOG2`).
pub fn pipes_log2() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DS_GPU_PIPES_LOG2").ok().and_then(|v| v.parse().ok()).unwrap_or(4).min(6))
}

/// Swizzle modes with an XOR of pipe/bank bits (pipe-count dependent).
pub fn is_xor(sw: u32) -> bool {
    (16..=27).contains(&sw)
}

fn block_log2(sw: u32) -> Option<u32> {
    Some(match sw {
        0 => 8,
        1..=3 => 8,
        4..=7 | 20..=23 => 12,
        8..=11 | 16..=19 | 24..=27 => 16,
        _ => return None,
    })
}

/// Extent of a single-slice, single-mip DCC allocation for a single-sample
/// gfx10 SW_64K_R_X colour surface (non-RB+ topology).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dcc2dLayout {
    pub block_width: u32,
    pub block_height: u32,
    pub block_bytes: u64,
    pub bytes: u64,
}

/// Mesa addrlib Gfx10Lib::GetMetaBlkSize / HwlComputeDccInfo, specialized
/// to SW_64K_R_X, single sample, non-RB+ and one 2D slice. Each 256-byte
/// compressed colour block uses one metadata byte. The pipe count and
/// interleave must come from a qualified guest topology; the approximate
/// texture-detiling default in `pipes_log2()` is not such a proof.
///
/// This calculates the layout only. Callers must separately establish the
/// resource's DCC enable, pipe alignment, single-mip/sample/layer geometry,
/// full range mapping and ownership before native access.
fn dcc_r_x_2d_layout(
    width: u32, height: u32, elem_log2: u32, pipe_aligned: bool,
    pipes_log2: u32, interleave_log2: u32,
) -> Option<Dcc2dLayout> {
    if width == 0 || height == 0 || elem_log2 > 4 || pipes_log2 > 6 || !(8..=11).contains(&interleave_log2) {
        return None;
    }
    let compression_pixels_log2 = 8 - elem_log2;
    let minimum_pipe_log2 = interleave_log2 + pipes_log2;
    let block_log2 = if !pipe_aligned {
        12
    } else if pipes_log2 < 4 {
        minimum_pipe_log2.max(12)
    } else {
        // With one fragment, both the microblock and compressed block are
        // 256 bytes; the non-RB+ overlap is max(pipes - log2(pixels), 0).
        let overlap = pipes_log2.saturating_sub(compression_pixels_log2);
        (6 + overlap + pipes_log2).max(minimum_pipe_log2)
    };
    let pixels_log2 = block_log2 + compression_pixels_log2;
    let block_width = 1u32 << pixels_log2.div_ceil(2);
    let block_height = 1u32 << (pixels_log2 / 2);
    let block_bytes = 1u64 << block_log2;
    let bytes = u64::from(width.div_ceil(block_width))
        .checked_mul(u64::from(height.div_ceil(block_height)))?
        .checked_mul(block_bytes)?;
    Some(Dcc2dLayout { block_width, block_height, block_bytes, bytes })
}

/// A qualified non-RB+ gfx10 guest topology for metadata sizing. There is
/// deliberately no default: guest pipe topology is not inferred from a host GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DccGuestTopology {
    pipes_log2: u32,
    interleave_log2: u32,
}

impl DccGuestTopology {
    /// Decode an independently established non-RB+ guest GB_ADDR_CONFIG.
    /// A host register or the texture-detiling default is not guest evidence.
    pub fn from_guest_non_rb_plus_addr_config(addr_config: u32) -> Option<Self> {
        let pipes_log2 = addr_config & 7;
        let interleave_log2 = 8 + ((addr_config >> 3) & 7);
        (pipes_log2 <= 6 && interleave_log2 <= 11).then_some(Self { pipes_log2, interleave_log2 })
    }
}

/// Exact tiled metadata layout of one proven colour attachment binding.
/// Identity fields are held private to prevent a T# caller from fabricating
/// a proof from an unrelated attachment of equal element size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DccTiledProof {
    data_base: u64,
    metadata_base: u64,
    format: super::hal::Format,
    width: u32,
    height: u32,
    pipe_aligned: bool,
    topology: DccGuestTopology,
    layout: Dcc2dLayout,
}

impl DccTiledProof {
    pub fn metadata_base(&self) -> u64 { self.metadata_base }
    pub fn layout(&self) -> Dcc2dLayout { self.layout }
}

/// Decode the colour attachment's DCC layout directly from the effective
/// guest register words and their decoded data/metadata addresses. Unsupported
/// classes refuse. The cache must invalidate this proof when the exact
/// metadata binding changes, and separately verify the mapped allocation.
pub fn dcc_layout_from_color_regs(
    data_base: u64, metadata_base: u64, info: u32, attrib: u32, attrib2: u32,
    attrib3: u32, view: u32, dcc_control: u32, topology: DccGuestTopology,
) -> Option<DccTiledProof> {
    // CB_COLOR_INFO.DCC_ENABLE; no multisampling, arrays, mip levels or
    // linear metadata. CB_COLOR_ATTRIB3 selects SW_64K_R_X and 2D.
    if info & (1 << 28) == 0 || attrib & (0x1f << 12) != 0
        || attrib2 >> 28 != 0 || attrib3 & 0x3fff != 0 || (attrib3 >> 14) & 31 != 27
        || (attrib3 >> 24) & 3 != 1 || (attrib3 >> 27) & 7 != 1 || view != 0
        || (dcc_control >> 2) & 3 != 2 || dcc_control & (1 << 22) != 0
    {
        return None;
    }
    let format = super::images::cb_format((info >> 2) & 31, (info >> 8) & 7, (info >> 11) & 3)?;
    let bytes = format.texel_bytes();
    if format.is_depth() || format.is_compressed() || !bytes.is_power_of_two() {
        return None;
    }
    let width = ((attrib2 >> 14) & 0x3fff) + 1;
    let height = (attrib2 & 0x3fff) + 1;
    let pipe_aligned = attrib3 & (1 << 30) != 0;
    let layout = dcc_r_x_2d_layout(width, height, bytes.trailing_zeros(), pipe_aligned,
        topology.pipes_log2, topology.interleave_log2)?;
    if data_base == 0 || data_base % 65536 != 0 || metadata_base == 0 || metadata_base % layout.block_bytes != 0
        || metadata_base.checked_add(layout.bytes).is_none() {
        return None;
    }
    Some(DccTiledProof { data_base, metadata_base, format, width, height, pipe_aligned, topology, layout })
}

/// Decode the same DCC class for a sampled/storage T# (one mip and array
/// slice). The T# encodes compression and pipe alignment, but has no
/// META_LINEAR bit. Require the exact, still-current tiled colour binding
/// from the cache; a T# alone or an unqualified fill cannot establish it.
pub fn dcc_layout_from_tsharp(
    t: &super::desc::Tsharp, format: super::hal::Format, proof: &DccTiledProof,
) -> Option<Dcc2dLayout> {
    let guest_format = rdna::format::gfx10(t.format)?;
    let bytes = guest_format.bytes();
    let pipe_aligned = t.raw[6] & (1 << 19) != 0;
    if t.metadata() != Some(proof.metadata_base) || t.base != proof.data_base
        || t.width != proof.width || t.height != proof.height || pipe_aligned != proof.pipe_aligned
        || format != proof.format || super::images::vk_format(t.format)? != format
        || t.ty != 9 || t.sw_mode != 27 || t.depth != 1 || t.base_array != 0
        || t.base_level != 0 || t.last_level != 0 || t.max_mip != 0
        || (t.raw[6] >> 15) & 3 != 2 || guest_format.block || !bytes.is_power_of_two()
        || format.is_depth() || format.is_compressed() || format.texel_bytes() != bytes
    {
        return None;
    }
    let topology = proof.topology;
    let layout = dcc_r_x_2d_layout(t.width, t.height, bytes.trailing_zeros(), pipe_aligned,
        topology.pipes_log2, topology.interleave_log2)?;
    (layout == proof.layout).then_some(layout)
}

/// Pattern info table of a thin swizzle mode (non-RB+).
fn pattern_table(sw: u32) -> Option<&'static [[u16; 5]]> {
    Some(match sw {
        1 => t::GFX10_SW_256_S_PATINFO,
        2 => t::GFX10_SW_256_D_PATINFO,
        5 => t::GFX10_SW_4K_S_PATINFO,
        6 => t::GFX10_SW_4K_D_PATINFO,
        9 => t::GFX10_SW_64K_S_PATINFO,
        10 => t::GFX10_SW_64K_D_PATINFO,
        17 => t::GFX10_SW_64K_S_T_PATINFO,
        18 => t::GFX10_SW_64K_D_T_PATINFO,
        21 => t::GFX10_SW_4K_S_X_PATINFO,
        22 => t::GFX10_SW_4K_D_X_PATINFO,
        24 => t::GFX10_SW_64K_Z_X_1xaa_PATINFO,
        25 => t::GFX10_SW_64K_S_X_PATINFO,
        26 => t::GFX10_SW_64K_D_X_PATINFO,
        27 => t::GFX10_SW_64K_R_X_1xaa_PATINFO,
        _ => return None,
    })
}

/// Full 20-bit swizzle pattern (ADDR_BIT_SETTING per address bit).
pub fn pattern(sw: u32, elem_log2: u32) -> Option<[u64; 20]> {
    let table = pattern_table(sw)?;
    let index = if is_xor(sw) { pipes_log2() * 5 + elem_log2 } else { elem_log2 } as usize;
    let info = table.get(index)?;
    let mut p = [0u64; 20];
    p[..8].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE01.get(info[1] as usize)?);
    p[8..12].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE2.get(info[2] as usize)?);
    p[12..16].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE3.get(info[3] as usize)?);
    p[16..20].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE4.get(info[4] as usize)?);
    Some(p)
}

/// Offset contribution of coordinate `v` through the masks of field `field`
/// (0 x, 1 y, 2 z, 3 sample) for the first `bits` address bits.
fn field_offset(p: &[u64; 20], bits: u32, field: u32, v: u32) -> u32 {
    let mut off = 0;
    for (i, &b) in p.iter().take(bits as usize).enumerate() {
        let mask = ((b >> (16 * field)) & 0xFFFF) as u32;
        if (mask & v).count_ones() & 1 != 0 {
            off |= 1 << i;
        }
    }
    off
}

/// Pattern info table of a 3D surface with a standard (thick) swizzle
/// (`Gfx10Lib::GetSwizzlePatternInfo`, non-RB+).
fn pattern_table_3d(sw: u32) -> Option<&'static [[u16; 5]]> {
    Some(match sw {
        5 => t::GFX10_SW_4K_S3_PATINFO,
        9 => t::GFX10_SW_64K_S3_PATINFO,
        17 => t::GFX10_SW_64K_S3_T_PATINFO,
        21 => t::GFX10_SW_4K_S3_X_PATINFO,
        25 => t::GFX10_SW_64K_S3_X_PATINFO,
        _ => return None,
    })
}

/// Whether a 3D surface with swizzle mode `sw` is thick (Z and standard
/// swizzles; display and render-target swizzles keep 2D slices).
pub fn is_thick_3d(sw: u32) -> bool {
    matches!(sw, 4 | 5 | 8 | 9 | 16 | 17 | 20 | 21 | 24 | 25)
}

/// Thick 3D layout of one mip: blocks of bw x bh x bd elements; the surface
/// is a stack of slabs of bd slices. With several mips each slab holds the
/// whole chain for its slices (the mip-tail block first, then the mips from
/// the smallest up), so a mip's slab k lies at `k * stride + base`.
#[derive(Clone, Debug)]
pub struct Layout3d {
    pub elem_log2: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_d: u32,
    pub block_log2: u32,
    pub pitch: u32,
    pub padded_height: u32,
    pub padded_depth: u32,
    /// Bytes from one slab of the mip chain to the next (the slab size when
    /// there is one mip).
    pub stride: u64,
    /// The mip's byte offset within a slab of the chain
    /// (addrlib's `macroBlockOffset`).
    pub base: u64,
    /// Element coordinates inside the mip-tail block (mips in the tail).
    pub tail: Option<(u32, u32)>,
    /// Slabs of the whole surface (mip 0's).
    pub slabs: u32,
    p: [u64; 20],
    /// Per-axis offset tables over the whole (padded) extent: the in-block
    /// offset is xs[x] ^ ys[y] ^ zs[z] (XOR swizzles take coordinate bits
    /// above the block's; a tail mip's x and y tables include its position).
    xs: Vec<u32>,
    ys: Vec<u32>,
    zs: Vec<u32>,
}

/// Single-mip thick 3D layout (standard swizzles), or None.
pub fn layout_3d(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32) -> Option<Layout3d> {
    layout_3d_mips(sw, elem_log2, width, height, depth, 1)?.pop()
}

/// Thick 3D layouts of every mip of a `levels`-mip chain (standard swizzles),
/// or None. Follows addrlib's `Gfx10Lib::ComputeSurfaceInfoMacroTiled` and
/// `ComputeSurfaceAddrFromCoordMacroTiled` (MIT): the tail holds the mips
/// from the first whose (ceil-shifted) width and height fit the tail
/// dimensions, while no more remain than the tail can hold; a slab of the
/// chain is the tail block, then the other mips' slabs from the smallest up.
pub fn layout_3d_mips(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32) -> Option<Vec<Layout3d>> {
    layout_3d_of(sw, elem_log2, width, height, depth, levels, false)
}

/// `layout_3d_mips` of a block-compressed volume (`bc`; `width` and `height` in texels): an
/// element is a block of 4x4 texels of one slice. The chain is laid out by the elements of mip 0
/// (addrlib's surface size), each mip holding the blocks its own texels need.
pub fn layout_3d_of(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32, bc: bool) -> Option<Vec<Layout3d>> {
    let texels = (width.max(1), height.max(1));
    let (width, height) = if bc { (width.div_ceil(4), height.div_ceil(4)) } else { (width, height) };
    if sw == 0 {
        // (A linear chain of blocks: not seen.)
        return (!bc || levels <= 1).then(|| linear_3d(elem_log2, width, height, depth, levels));
    }
    if !is_thick_3d(sw) {
        return thin_3d(sw, elem_log2, width, height, depth, levels);
    }
    let block_log2 = block_log2(sw)?;
    let table = pattern_table_3d(sw)?;
    let index = if is_xor(sw) { pipes_log2() * 5 + elem_log2 } else { elem_log2 } as usize;
    let info = table.get(index)?;
    let mut p = [0u64; 20];
    p[..8].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE01.get(info[1] as usize)?);
    p[8..12].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE2.get(info[2] as usize)?);
    p[12..16].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE3.get(info[3] as usize)?);
    p[16..20].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE4.get(info[4] as usize)?);
    // Lib::ComputeThickBlockDimension: 1 KiB blocks per element size, grown
    // evenly over the three dimensions (depth first, then height).
    const BLOCK_1K_3D: [(u32, u32, u32); 5] = [(16, 8, 8), (8, 8, 8), (8, 8, 4), (8, 4, 4), (4, 4, 4)];
    // Gfx10Lib::Block256_3d: the tail's mip positions are in these units.
    const BLOCK_256_3D: [(u32, u32); 5] = [(8, 4), (4, 4), (4, 4), (4, 2), (2, 2)];
    let (w0, h0, d0) = *BLOCK_1K_3D.get(elem_log2 as usize)?;
    let in_1k = block_log2.checked_sub(10)?;
    let (avg, rest) = (in_1k / 3, in_1k % 3);
    let (bw, bh, bd) = (w0 << avg, h0 << (avg + rest / 2), d0 << (avg + u32::from(rest != 0)));
    let (width, height, depth) = (width.max(1), height.max(1), depth.max(1));
    let levels = levels.max(1);
    let e = 1u64 << elem_log2;
    let block = 1u64 << block_log2;
    // Lib::GetMipTailDim (thick): the block halved along one axis by the
    // block size's log2 mod 3; Gfx10Lib::GetMaxNumMipsInTail (thick).
    let (tail_w, tail_h) = match block_log2 % 3 {
        0 => (bw, bh >> 1),
        1 => (bw >> 1, bh),
        _ => (bw, bh),
    };
    let eff = block_log2 - (block_log2 - 8) / 3;
    let max_in_tail = if eff <= 11 { 1 + (1 << (eff - 9)) } else { eff - 4 };
    let mut first_tail = levels;
    if levels > 1 {
        for i in 0..levels {
            if shift_ceil(width, i) <= tail_w && shift_ceil(height, i) <= tail_h && levels - i <= max_in_tail {
                first_tail = i;
                break;
            }
        }
    }
    // Per slab: each mip outside the tail takes pitch x padded height x bd.
    let mip_slab = |i: u32| shift_ceil(width, i).next_multiple_of(bw) as u64 * shift_ceil(height, i).next_multiple_of(bh) as u64 * bd as u64 * e;
    let mut bases = vec![0u64; levels as usize];
    let mut stride = if first_tail < levels { block } else { 0 };
    for i in (0..first_tail).rev() {
        bases[i as usize] = stride;
        stride += mip_slab(i);
    }
    let slabs = depth.next_multiple_of(bd) / bd;
    let mut out = Vec::with_capacity(levels as usize);
    let (ew, eh) = BLOCK_256_3D[elem_log2.min(4) as usize];
    let (mut tail_pitch, mut tail_ph) = (tail_w, tail_h);
    for i in 0..levels {
        // Logical sizes are max(1, size >> mip); padding uses the ceil-shifted ones.
        let (lw, lh, ld) = if bc {
            ((texels.0 >> i).max(1).div_ceil(4), (texels.1 >> i).max(1).div_ceil(4), (depth >> i).max(1))
        } else if levels > 1 {
            ((width >> i).max(1), (height >> i).max(1), (depth >> i).max(1))
        } else {
            (width, height, depth)
        };
        let (pw, ph, pd) = (shift_ceil(width, i), shift_ceil(height, i), shift_ceil(depth, i));
        let (tail, pitch, padded_height) = if i >= first_tail {
            let m = max_in_tail - 1 - (i - first_tail);
            let off = if m > 6 { 16u32 << m } else { m << 8 };
            let mut mx = ((off >> 9) & 1) | ((off >> 10) & 2) | ((off >> 11) & 4) | ((off >> 12) & 8) | ((off >> 13) & 16) | ((off >> 14) & 32);
            let mut my = ((off >> 8) & 1) | ((off >> 9) & 2) | ((off >> 10) & 4) | ((off >> 11) & 8) | ((off >> 12) & 16) | ((off >> 13) & 32);
            if block_log2 & 1 != 0 {
                std::mem::swap(&mut mx, &mut my);
                if elem_log2 & 1 != 0 {
                    my = (my << 1) | (mx & 1);
                    mx >>= 1;
                }
            }
            let r = (Some((mx * ew, my * eh)), tail_pitch, tail_ph);
            tail_pitch = (tail_pitch >> 1).max(ew);
            tail_ph = (tail_ph >> 1).max(eh);
            r
        } else {
            (None, pw.next_multiple_of(bw), ph.next_multiple_of(bh))
        };
        let (tx, ty) = tail.unwrap_or((0, 0));
        let xs = (0..lw.next_multiple_of(bw)).map(|x| field_offset(&p, block_log2, 0, x + tx)).collect();
        let ys = (0..lh.next_multiple_of(bh)).map(|y| field_offset(&p, block_log2, 1, y + ty)).collect();
        let padded_depth = pd.next_multiple_of(bd);
        let zs = (0..padded_depth).map(|z| field_offset(&p, block_log2, 2, z)).collect();
        let mut l = Layout3d {
            elem_log2,
            width: lw,
            height: lh,
            depth: ld,
            block_w: bw,
            block_h: bh,
            block_d: bd,
            block_log2,
            pitch,
            padded_height,
            padded_depth,
            stride,
            base: bases[i as usize],
            tail,
            slabs,
            p,
            xs,
            ys,
            zs,
        };
        if levels == 1 {
            l.stride = l.slab_size();
        }
        out.push(l);
    }
    Some(out)
}

/// Thin 3D surfaces (display and render-target swizzles, e.g. SW_64KB_R_X, mode 27): addrlib's
/// `Gfx10Lib::GetSwizzlePatternInfo` (MIT) gives a 3D resource with these modes the 2D pattern
/// and `ComputeSurfaceAddrFromCoordMacroTiled` puts slice z at z * sliceSize, the slice size a
/// 2D surface's (pitch x padded height, thin block dimensions), with no slice term in the pipe /
/// bank XOR: a stack of 2D slices. One mip only (a thin chain's slices hold the whole 2D chain
/// with its tail; not seen yet): None otherwise.
fn thin_3d(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32) -> Option<Vec<Layout3d>> {
    if levels > 1 {
        return None;
    }
    let block_log2 = block_log2(sw)?;
    let p = pattern(sw, elem_log2)?;
    let log2_num = block_log2.checked_sub(elem_log2)?;
    let log2_w = (log2_num + 1) / 2;
    let (bw, bh) = (1u32 << log2_w, 1u32 << (log2_num - log2_w));
    let (width, height, depth) = (width.max(1), height.max(1), depth.max(1));
    let (pitch, padded_height) = (width.next_multiple_of(bw), height.next_multiple_of(bh));
    let mut l = Layout3d {
        elem_log2,
        width,
        height,
        depth,
        block_w: bw,
        block_h: bh,
        block_d: 1,
        block_log2,
        pitch,
        padded_height,
        padded_depth: depth,
        stride: 0,
        base: 0,
        tail: None,
        slabs: depth,
        p,
        xs: (0..pitch).map(|x| field_offset(&p, block_log2, 0, x)).collect(),
        ys: (0..padded_height).map(|y| field_offset(&p, block_log2, 1, y)).collect(),
        zs: (0..depth).map(|z| field_offset(&p, block_log2, 2, z)).collect(),
    };
    l.stride = l.slab_size();
    Some(vec![l])
}

/// SW_LINEAR volumes (addrlib `Gfx10Lib::ComputeSurfaceInfoLinear`, MIT): each row's pitch
/// aligned to 256 bytes, no height padding; a slice holds the whole mip chain from the smallest
/// mip up (as linear 2D chains), and every mip keeps all the surface's slices (`mipDepth` is the
/// slice count), the slices one chain apart. Expressed as blocks of one 256-byte row piece, one
/// row and one slice deep, so the thick-3D upload and the GPU detiler read it unchanged.
fn linear_3d(elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32) -> Vec<Layout3d> {
    let block_log2 = 8u32;
    let e = elem_log2.min(block_log2);
    let mut p = [0u64; 20];
    for i in e..block_log2 {
        p[i as usize] = 1u64 << (i - e);
    }
    let bw = 1u32 << (block_log2 - e);
    let (width, height, depth) = (width.max(1), height.max(1), depth.max(1));
    let levels = levels.max(1);
    let size = |i: u32| ((width >> i).max(1), (height >> i).max(1));
    let mut bases = vec![0u64; levels as usize];
    let mut stride = 0u64;
    for i in (0..levels).rev() {
        let (w, h) = size(i);
        bases[i as usize] = stride;
        stride += w.next_multiple_of(bw) as u64 * h as u64 * (1u64 << elem_log2);
    }
    (0..levels)
        .map(|i| {
            let (w, h) = size(i);
            let d = if levels > 1 { (depth >> i).max(1) } else { depth };
            let pitch = w.next_multiple_of(bw);
            Layout3d {
                elem_log2,
                width: w,
                height: h,
                depth: d,
                block_w: bw,
                block_h: 1,
                block_d: 1,
                block_log2,
                pitch,
                padded_height: h,
                padded_depth: depth,
                stride,
                base: bases[i as usize],
                tail: None,
                slabs: depth,
                p,
                xs: (0..pitch).map(|x| field_offset(&p, block_log2, 0, x)).collect(),
                ys: vec![0; h as usize],
                zs: vec![0; depth as usize],
            }
        })
        .collect()
}

impl Layout3d {
    /// The GPU detiler's masks (`rdna::kernels::detile`: bit i of an element's in-block offset the
    /// parity of x mask_i & (x % block_w) and y mask_i & (y % block_h), the x mask in the low 16
    /// bits, the y mask in the high), or None when the layout's x or y bits above the block take
    /// part (a pipe XOR swizzle) or its blocks have more than 16 address bits: the CPU detiles
    /// those. A slice's depth part is `slice_xor`, its slab's offset `slab_offset`.
    pub fn gpu_masks(&self) -> Option<[u32; 16]> {
        if self.block_log2 > 16 || self.tail.is_some() {
            return None;
        }
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        let mut m = [0u32; 16];
        for (i, &b) in self.p.iter().take(self.block_log2 as usize).enumerate() {
            let (mx, my) = ((b & 0xFFFF) as u32, ((b >> 16) & 0xFFFF) as u32);
            if mx >> lw != 0 || my >> lh != 0 {
                return None;
            }
            m[i] = mx | my << 16;
        }
        Some(m)
    }

    /// Slice z's part of its elements' in-block offsets (`gpu_masks`).
    pub fn slice_xor(&self, z: u32) -> u32 {
        self.zs[z as usize]
    }

    /// The byte offset of slice z's slab.
    pub fn slab_offset(&self, z: u32) -> u64 {
        (z / self.block_d) as u64 * self.stride + self.base
    }

    /// Blocks in a row.
    pub fn pitch_blocks(&self) -> u32 {
        (self.pitch / self.block_w).max(1)
    }

    /// Slices z0..z1 detiled into `out` (packed, `(z1 - z0)` slices), from `src` holding the whole
    /// volume's tiled bytes (the GPU detiler's check).
    pub fn detile_slices(&self, src: &[u8], z0: u32, z1: u32, out: &mut [u8]) {
        let slice = self.width as usize * self.height as usize * (1usize << self.elem_log2);
        debug_assert_eq!(out.len(), slice * (z1 - z0) as usize);
        self.slices(src, z0 as usize, out);
    }

    /// Bytes of one slab of block_d slices.
    pub fn slab_size(&self) -> u64 {
        self.pitch as u64 * self.padded_height as u64 * self.block_d as u64 * (1u64 << self.elem_log2)
    }

    /// Total bytes of the surface (the whole mip chain).
    pub fn size(&self) -> u64 {
        self.stride * self.slabs as u64
    }

    /// Byte offset of element (x, y, z) of this mip.
    pub fn offset(&self, x: u32, y: u32, z: u32) -> u64 {
        let pb = (self.pitch / self.block_w).max(1) as u64;
        let blk = (y / self.block_h) as u64 * pb + (x / self.block_w) as u64;
        let (tx, ty) = self.tail.unwrap_or((0, 0));
        let inner = field_offset(&self.p, self.block_log2, 0, x + tx) ^ field_offset(&self.p, self.block_log2, 1, y + ty) ^ field_offset(&self.p, self.block_log2, 2, z);
        self.slab_offset(z) + (blk << self.block_log2) + inner as u64
    }

    /// The whole volume as tightly packed rows and slices.
    pub fn detile(&self, src: &[u8], dst: &mut Vec<u8>) {
        let e = 1usize << self.elem_log2;
        dst.clear();
        dst.resize(self.width as usize * self.height as usize * self.depth as usize * e, 0);
        self.detile_into(src, dst);
    }

    /// `detile` into `dst`, exactly the volume's packed size (the texture
    /// cache's staging memory), from per-axis offset tables and on several
    /// threads (slices) for volumes of 1 MiB and more; elements beyond `src`
    /// are written as zeros. (Per element through the swizzle pattern it
    /// took 100-230 ms for the title's 8-180 MB volumes, on the recording
    /// threads, 2026-10-24.)
    pub fn detile_into(&self, src: &[u8], dst: &mut [u8]) {
        let e = 1usize << self.elem_log2;
        let slice = self.width as usize * self.height as usize * e;
        debug_assert_eq!(dst.len(), slice * self.depth as usize);
        if slice == 0 {
            return;
        }
        let threads = if dst.len() >= 1 << 20 { super::pool::threads() } else { 1 };
        let per = (self.depth as usize).div_ceil(threads.max(1));
        if threads <= 1 || per == 0 {
            self.slices(src, 0, dst);
            return;
        }
        super::pool::for_each_chunk_mut(dst, per * slice, &|k, chunk| self.slices(src, k * per, chunk));
    }

    /// Detiles whole slices starting at slice `z0` into `out`.
    fn slices(&self, src: &[u8], z0: usize, out: &mut [u8]) {
        match self.elem_log2 {
            0 => self.slices_n::<1>(src, z0, out),
            1 => self.slices_n::<2>(src, z0, out),
            2 => self.slices_n::<4>(src, z0, out),
            3 => self.slices_n::<8>(src, z0, out),
            _ => self.slices_n::<16>(src, z0, out),
        }
    }

    fn slices_n<const N: usize>(&self, src: &[u8], z0: usize, out: &mut [u8]) {
        let (w, h) = (self.width as usize, self.height as usize);
        let (lw, lh, ld) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros(), self.block_d.trailing_zeros());
        let pitch_blocks = (self.pitch / self.block_w).max(1) as u64;
        for (r, orow) in out.chunks_exact_mut(w * N).enumerate() {
            let z = z0 + r / h;
            let y = r % h;
            let zy = self.zs[z] ^ self.ys[y];
            let rb = (z >> ld) as u64 * self.stride + self.base + (((y >> lh) as u64 * pitch_blocks) << self.block_log2);
            for x in 0..w {
                let o = (rb + (((x >> lw) as u64) << self.block_log2) + (self.xs[x] ^ zy) as u64) as usize;
                if o + N <= src.len() {
                    orow[x * N..x * N + N].copy_from_slice(&src[o..o + N]);
                } else {
                    orow[x * N..x * N + N].fill(0);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MipLayout {
    /// Logical size in elements (texels, or 4x4 blocks): what holds data.
    pub width: u32,
    pub height: u32,
    /// Logical size in texels (max(1, size >> mip)).
    pub texel_w: u32,
    pub texel_h: u32,
    /// Row pitch and padded height in elements.
    pub pitch: u32,
    pub padded_height: u32,
    /// Byte offset of the mip within a slice.
    pub offset: u64,
    /// Element coordinates inside the mip-tail block (mips in the tail).
    pub tail: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub sw: u32,
    pub elem_log2: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_log2: u32,
    /// Bytes per array slice (whole mip chain).
    pub slice_size: u64,
    pub mips: Vec<MipLayout>,
    /// Per-element offset tables within a block: offset = xs[x % bw] ^ ys[y % bh] ^ the block's
    /// [`Layout::block_xor`].
    xs: Vec<u32>,
    ys: Vec<u32>,
    /// The swizzle pattern when some of its address bits take coordinate bits above the block's
    /// (the pipe and bank XOR of the _X modes for 8- and 16-byte elements): addrlib applies the
    /// pattern to the whole coordinates (`ComputeOffsetFromSwizzlePattern` with x and y, masked
    /// to the block), so blocks differ by the XOR of those bits. None when no bit does.
    hi: Option<[u64; 20]>,
}

fn shift_ceil(v: u32, s: u32) -> u32 {
    (v + (1 << s) - 1) >> s
}

/// `width`/`height` in texels; `block`: 4x4-block compressed format (elements
/// are blocks). Padding follows addrlib (ceil-shifted element sizes); the
/// logical mip sizes are max(1, size >> mip) texels.
pub fn layout(sw: u32, elem_log2: u32, texel_w: u32, texel_h: u32, levels: u32, block: bool) -> Option<Layout> {
    let elems = |t: u32| if block { t.div_ceil(4) } else { t };
    let (width, height) = (elems(texel_w.max(1)), elems(texel_h.max(1)));
    let logical = |i: u32| {
        let (tw, th) = ((texel_w >> i).max(1), (texel_h >> i).max(1));
        (elems(tw), elems(th), tw, th)
    };
    let block_log2 = block_log2(sw)?;
    if sw == 0 {
        return Some(linear(elem_log2, width, height, texel_w, texel_h, levels, &logical));
    }
    let p = pattern(sw, elem_log2)?;
    // Thin block dimensions (1 sample): width takes the extra bit.
    let log2_num = block_log2 - elem_log2;
    let log2_w = (log2_num + 1) / 2;
    let (bw, bh) = (1u32 << log2_w, 1u32 << (log2_num - log2_w));
    let block = 1u64 << block_log2;
    let levels = levels.max(1);
    let mut mips: Vec<MipLayout> = Vec::new();
    let slice_size;
    if levels > 1 && block_log2 == 8 {
        // 256-byte blocks (SW_256B_*): addrlib's `Gfx10Lib::ComputeSurfaceInfoMicroTiled`, no mip
        // tail: each mip's pitch and height aligned to the block, the mips one after another
        // from the smallest up (mip 0 last). (Until 2026-12-12 these took the macro-tiled chain
        // with its tail block; KytyPS5's layout agrees with addrlib.)
        let mut offset = 0u64;
        let mut chain = Vec::with_capacity(levels as usize);
        for i in (0..levels).rev() {
            let (w, h) = (shift_ceil(width.max(1), i).max(1), shift_ceil(height.max(1), i).max(1));
            let (pitch, ph) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            let (lw, lh, tw, th) = logical(i);
            chain.push(MipLayout { width: lw, height: lh, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset, tail: None });
            offset += pitch as u64 * ph as u64 * (1u64 << elem_log2);
        }
        chain.reverse();
        mips = chain;
        slice_size = offset;
    } else if levels > 1 {
        // Mip tail: blocks of half the width (thin), the last mips stored at
        // fixed offsets inside one block at the start of the slice.
        let (tail_w, tail_h) = (bw >> 1, bh);
        let max_in_tail = if block_log2 <= 11 { 1 + (1 << block_log2.saturating_sub(9)) } else { block_log2 - 4 };
        let mut first_tail = levels;
        let mut sizes = vec![0u64; levels as usize];
        let mut chain = 0u64;
        for i in 0..levels {
            let (w, h) = (shift_ceil(width.max(1), i), shift_ceil(height.max(1), i));
            if w <= tail_w && h <= tail_h && levels - i <= max_in_tail {
                first_tail = i;
                chain += block;
                break;
            }
            let pitch = w.next_multiple_of(bw);
            let ph = h.next_multiple_of(bh);
            sizes[i as usize] = pitch as u64 * ph as u64 * (1u64 << elem_log2);
            chain += sizes[i as usize];
            let (lw, lh, tw, th) = logical(i);
            mips.push(MipLayout { width: lw, height: lh, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset: 0, tail: None });
        }
        slice_size = chain;
        // Offsets: the tail block first, then mips from the smallest up.
        let mut offset = if first_tail != levels { block } else { 0 };
        for i in (0..first_tail).rev() {
            mips[i as usize].offset = offset;
            offset += sizes[i as usize];
        }
        let b256: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
        let (mut pitch, mut ph) = (tail_w, tail_h);
        for i in first_tail..levels {
            let m = max_in_tail - 1 - (i - first_tail);
            let mip_off = if m > 6 { 16u32 << m } else { m << 8 };
            let mut mx = ((mip_off >> 9) & 1) | ((mip_off >> 10) & 2) | ((mip_off >> 11) & 4) | ((mip_off >> 12) & 8) | ((mip_off >> 13) & 16) | ((mip_off >> 14) & 32);
            let mut my = ((mip_off >> 8) & 1) | ((mip_off >> 9) & 2) | ((mip_off >> 10) & 4) | ((mip_off >> 11) & 8) | ((mip_off >> 12) & 16) | ((mip_off >> 13) & 32);
            if block_log2 & 1 != 0 {
                std::mem::swap(&mut mx, &mut my);
                if elem_log2 & 1 != 0 {
                    my = (my << 1) | (mx & 1);
                    mx >>= 1;
                }
            }
            let (ew, eh) = b256[elem_log2.min(4) as usize];
            let (lw, lh, tw, th) = logical(i);
            mips.push(MipLayout { width: lw, height: lh, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset: 0, tail: Some((mx * ew, my * eh)) });
            pitch = (pitch >> 1).max(ew);
            ph = (ph >> 1).max(eh);
        }
    } else {
        let pitch = width.max(1).next_multiple_of(bw);
        let ph = height.max(1).next_multiple_of(bh);
        slice_size = pitch as u64 * ph as u64 * (1u64 << elem_log2);
        mips.push(MipLayout { width, height, texel_w: texel_w.max(1), texel_h: texel_h.max(1), pitch, padded_height: ph, offset: 0, tail: None });
    }
    let xs = (0..bw).map(|x| field_offset(&p, block_log2, 0, x)).collect();
    let ys = (0..bh).map(|y| field_offset(&p, block_log2, 1, y)).collect();
    let hi = p.iter().take(block_log2 as usize).any(|&b| (b & 0xFFFF) as u32 >= bw || ((b >> 16) & 0xFFFF) as u32 >= bh).then_some(p);
    Some(Layout { sw, elem_log2, block_w: bw, block_h: bh, block_log2, slice_size, mips, xs, ys, hi })
}

/// SW_LINEAR (gfx10 addrlib, `Gfx10Lib::HwlComputeSurfaceInfoLinear`): rows of a mip one after
/// another, each row's pitch aligned to 256 bytes, no height padding; the mips follow each other
/// from the smallest up (mip 0 last, as Kyty's linear layout has it too), and the array slices
/// each whole chain. Expressed as blocks of one 256-byte row piece (`block_w` elements by 1), so
/// the tiled paths read it unchanged. (Until 2026-12-11 mip 0 came first.)
fn linear(elem_log2: u32, width: u32, height: u32, texel_w: u32, texel_h: u32, levels: u32, logical: &dyn Fn(u32) -> (u32, u32, u32, u32)) -> Layout {
    let block_log2 = 8;
    let bw = 1u32 << (block_log2 - elem_log2.min(block_log2));
    let mut mips = Vec::new();
    for i in 0..levels.max(1) {
        let (w, h) = (shift_ceil(width.max(1), i).max(1), shift_ceil(height.max(1), i).max(1));
        let pitch = w.next_multiple_of(bw);
        let (lw, lh, tw, th) = if levels > 1 { logical(i) } else { (width.max(1), height.max(1), texel_w.max(1), texel_h.max(1)) };
        mips.push(MipLayout { width: lw, height: lh, texel_w: tw, texel_h: th, pitch, padded_height: h, offset: 0, tail: None });
    }
    let mut offset = 0u64;
    for m in mips.iter_mut().rev() {
        m.offset = offset;
        offset += m.pitch as u64 * m.padded_height as u64 * (1u64 << elem_log2);
    }
    let xs = (0..bw).map(|x| x << elem_log2).collect();
    Layout { sw: 0, elem_log2, block_w: bw, block_h: 1, block_log2, slice_size: offset, mips, xs, ys: vec![0], hi: None }
}

/// One mip of a 96-bit (32_32_32) texture (`linear_96`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mip96 {
    /// Byte offset within an array slice.
    pub offset: u64,
    /// Bytes from one row to the next.
    pub row_bytes: u32,
    /// Logical size in texels.
    pub width: u32,
    pub height: u32,
}

/// The layout of a 96-bit texture: linear only (addrlib's `Gfx10Lib::ValidateSwModeParams`
/// refuses other swizzle modes for 96 bpp), laid out as PAL makes such a surface, a 32-bit
/// linear one three times as wide: a row is its dwords padded to 64 (256 bytes); the mips from
/// the smallest up as other linear chains. The mips and the bytes of an array slice.
pub fn linear_96(width: u32, height: u32, levels: u32) -> (Vec<Mip96>, u64) {
    let (width, height) = (width.max(1), height.max(1));
    let mut mips: Vec<Mip96> = (0..levels.max(1))
        .map(|i| {
            let dwords = shift_ceil(3 * width, i).max(1).next_multiple_of(64);
            let (w, h) = if levels > 1 { ((width >> i).max(1), (height >> i).max(1)) } else { (width, height) };
            Mip96 { offset: 0, row_bytes: dwords * 4, width: w, height: h }
        })
        .collect();
    let mut offset = 0u64;
    for (i, m) in mips.iter_mut().enumerate().rev() {
        m.offset = offset;
        offset += m.row_bytes as u64 * shift_ceil(height, i as u32).max(1) as u64;
    }
    (mips, offset)
}

impl Layout {
    /// The in-block offset bits block (bx, by) XORs into each of its elements' (0 unless the
    /// pattern takes coordinate bits above the block's, [`Layout::hi`]).
    #[inline]
    pub fn block_xor(&self, bx: u32, by: u32) -> u32 {
        match &self.hi {
            Some(p) => field_offset(p, self.block_log2, 0, bx * self.block_w) ^ field_offset(p, self.block_log2, 1, by * self.block_h),
            None => 0,
        }
    }

    /// Byte offset of element (x, y) of `mip` in array slice `slice`.
    pub fn offset(&self, mip: usize, slice: u32, x: u32, y: u32) -> u64 {
        let m = &self.mips[mip];
        let base = slice as u64 * self.slice_size + m.offset;
        let (x, y) = match m.tail {
            Some((tx, ty)) => (x + tx, y + ty),
            None => (x, y),
        };
        let (bx, by) = (x / self.block_w, y / self.block_h);
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        let block = (by as u64 * pitch_blocks + bx as u64) << self.block_log2;
        let inner = self.xs[(x % self.block_w) as usize] ^ self.ys[(y % self.block_h) as usize] ^ self.block_xor(bx, by);
        base + block + inner as u64
    }

    /// Copies `mip` of `slice` from tiled `src` into tightly packed rows
    /// (row ranges on several threads for mips of 1 MiB and more).
    pub fn detile(&self, src: &[u8], mip: usize, slice: u32, dst: &mut Vec<u8>) {
        let m = &self.mips[mip];
        let e = 1usize << self.elem_log2;
        dst.clear();
        dst.resize(m.width as usize * m.height as usize * e, 0);
        self.detile_into(src, mip, slice, dst);
    }

    /// `detile` into `dst`, exactly the mip's packed size (the texture
    /// cache's staging memory: no intermediate copies). Elements beyond
    /// `src` are written as zeros.
    pub fn detile_into(&self, src: &[u8], mip: usize, slice: u32, dst: &mut [u8]) {
        let m = &self.mips[mip];
        let e = 1usize << self.elem_log2;
        let (w, h) = (m.width as usize, m.height as usize);
        debug_assert_eq!(dst.len(), w * h * e);
        if w == 0 || h == 0 {
            return;
        }
        let threads = if dst.len() >= 1 << 20 { super::pool::threads() } else { 1 };
        if threads <= 1 {
            self.detile_rows(src, m, slice, 0, dst);
            return;
        }
        let rows = h.div_ceil(threads);
        super::pool::for_each_chunk_mut(dst, rows * w * e, &|k, chunk| self.detile_rows(src, m, slice, k * rows, chunk));
    }

    /// Detiles whole rows starting at row `y0` into `out`.
    fn detile_rows(&self, src: &[u8], m: &MipLayout, slice: u32, y0: usize, out: &mut [u8]) {
        match self.elem_log2 {
            0 => self.rows_n::<1>(src, m, slice, y0, out),
            1 => self.rows_n::<2>(src, m, slice, y0, out),
            2 => self.rows_n::<4>(src, m, slice, y0, out),
            3 => self.rows_n::<8>(src, m, slice, y0, out),
            _ => self.rows_n::<16>(src, m, slice, y0, out),
        }
    }

    /// Rows of a mip outside the tail block by blocks: a block row's rows
    /// block by block, so each block's source bytes (64 KiB at most) stay in
    /// the core's caches while its rows are written (row by row across the
    /// whole mip, a 2048-wide BC mip's 8 blocks were read again for each of
    /// their 64 rows: `detile_speed` 2.2-2.6x faster from the caches, 1.9x
    /// from memory; in play 13% less detiling time a MiB, FINDINGS.md
    /// 2026-11-02 night). Tail mips take `rows_any`.
    fn rows_n<const N: usize>(&self, src: &[u8], m: &MipLayout, slice: u32, y0: usize, out: &mut [u8]) {
        if m.tail.is_some() {
            return self.rows_any::<N>(src, m, slice, y0, out);
        }
        let w = m.width as usize;
        let rows = out.len() / (w * N).max(1);
        let base = slice as u64 * self.slice_size + m.offset;
        let lh = self.block_h.trailing_zeros();
        let (bw, mh) = (self.block_w as usize, self.block_h as usize - 1);
        let bsize = 1usize << self.block_log2;
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        let mut r = 0;
        while r < rows {
            let gy = y0 + r;
            let band = (mh + 1 - (gy & mh)).min(rows - r);
            let brow = base + (((gy >> lh) as u64 * pitch_blocks) << self.block_log2);
            for (bx, x0) in (0..w).step_by(bw).enumerate() {
                let xs = &self.xs[..bw.min(w - x0)];
                let blk = (brow + ((bx as u64) << self.block_log2)) as usize;
                let whole = src.get(blk..blk + bsize);
                let bxor = self.block_xor(bx as u32, (gy >> lh) as u32) as usize;
                for k in 0..band {
                    let ysv = self.ys[(gy + k) & mh] as usize ^ bxor;
                    let at = (r + k) * w * N + x0 * N;
                    let orow = &mut out[at..at + xs.len() * N];
                    match whole {
                        Some(sb) => {
                            for (d, &xo) in orow.chunks_exact_mut(N).zip(xs) {
                                let o = xo as usize ^ ysv;
                                d.copy_from_slice(&sb[o..o + N]);
                            }
                        }
                        None => {
                            for (d, &xo) in orow.chunks_exact_mut(N).zip(xs) {
                                let o = blk + (xo as usize ^ ysv);
                                match src.get(o..o + N) {
                                    Some(s) => d.copy_from_slice(s),
                                    None => d.fill(0),
                                }
                            }
                        }
                    }
                }
            }
            r += band;
        }
    }

    /// `offset` per element without divisions (block sizes are powers of
    /// two) and fixed-size element copies, row by row (any mip).
    fn rows_any<const N: usize>(&self, src: &[u8], m: &MipLayout, slice: u32, y0: usize, out: &mut [u8]) {
        let w = m.width as usize;
        let base = slice as u64 * self.slice_size + m.offset;
        let (tx, ty) = m.tail.map(|(a, b)| (a as usize, b as usize)).unwrap_or((0, 0));
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        let (mw, mh) = (self.block_w as usize - 1, self.block_h as usize - 1);
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        for (r, orow) in out.chunks_exact_mut(w * N).enumerate() {
            let gy = y0 + r + ty;
            let ysv = self.ys[gy & mh];
            let rb = base + (((gy >> lh) as u64 * pitch_blocks) << self.block_log2);
            for x in 0..w {
                let gx = x + tx;
                let bxor = self.block_xor((gx >> lw) as u32, (gy >> lh) as u32);
                let o = (rb + (((gx >> lw) as u64) << self.block_log2) + (self.xs[gx & mw] ^ ysv ^ bxor) as u64) as usize;
                if o + N <= src.len() {
                    orow[x * N..x * N + N].copy_from_slice(&src[o..o + N]);
                } else {
                    orow[x * N..x * N + N].fill(0);
                }
            }
        }
    }

    /// Total bytes of `slices` array slices.
    pub fn size(&self, slices: u32) -> u64 {
        self.slice_size * slices.max(1) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mip chains go from the smallest level up (level 0 last), so a full-size chain and the chain
    /// one level down at the SAME base share every level byte for byte: level k+1 of the big one is
    /// level k of the small one, at the same address, element for element. Wolverine samples its
    /// 1664x936 B10G11R11 target (swizzle mode 27) through T#s of 3328x1872 with 12 levels, and so
    /// for 2816/1408, 2560/1280, 2304/1152 (2026-12-26 diagnosis start).
    #[test]
    fn a_chain_and_the_chain_one_level_down_at_one_base_share_their_levels() {
        for &(w, h) in &[(3328u32, 1872u32), (2816, 1584), (2560, 1440), (2304, 1296)] {
            let n = 32 - (w.max(h)).leading_zeros();
            for &(sw, el) in &[(27u32, 2u32), (27, 3), (24, 2), (9, 2)] {
                let (Some(big), Some(small)) = (layout(sw, el, w, h, n, false), layout(sw, el, w / 2, h / 2, n - 1, false)) else { continue };
                assert_eq!(big.mips.len(), small.mips.len() + 1, "{w}x{h} sw {sw}");
                for k in 0..small.mips.len() {
                    let (b, s) = (&big.mips[k + 1], &small.mips[k]);
                    assert_eq!((b.width, b.height, b.pitch, b.padded_height, b.offset, b.tail), (s.width, s.height, s.pitch, s.padded_height, s.offset, s.tail), "{w}x{h} sw {sw} el {el} level {k}");
                    let step = |n: u32| (n / 7).max(1);
                    for y in (0..s.height).step_by(step(s.height) as usize).chain([s.height - 1]) {
                        for x in (0..s.width).step_by(step(s.width) as usize).chain([s.width - 1]) {
                            assert_eq!(big.offset(k + 1, 0, x, y), small.offset(k, 0, x, y), "{w}x{h} sw {sw} el {el} level {k} at {x},{y}");
                        }
                    }
                }
                // The big chain's level 0 is the only bytes past the small chain's end.
                assert!(big.mips[0].offset >= small.slice_size, "{w}x{h} sw {sw}: level 0 at {} inside the small chain ({})", big.mips[0].offset, small.slice_size);
            }
        }
    }

    #[test]
    fn dcc_single_sample_extent_matches_captured_fills() {
        let layout = |w, h, log2| dcc_r_x_2d_layout(w, h, log2, true, 4, 8).unwrap();
        assert_eq!(layout(3840, 2160, 3), Dcc2dLayout { block_width: 512, block_height: 256, block_bytes: 4096, bytes: 0x48000 });
        assert_eq!(layout(2560, 1440, 3).bytes, 0x1e000);
        assert_eq!(layout(2560, 1440, 2), Dcc2dLayout { block_width: 512, block_height: 512, block_bytes: 4096, bytes: 0xf000 });
        assert_eq!(layout(512, 256, 3).bytes, 4096);
        assert_eq!(layout(513, 257, 3).bytes, 16384);
        assert_eq!(dcc_r_x_2d_layout(3840, 2160, 3, true, 5, 8).unwrap().bytes, 0x50000);
        assert!(dcc_r_x_2d_layout(0, 720, 3, true, 4, 8).is_none());
        assert!(dcc_r_x_2d_layout(1280, 720, 5, true, 4, 8).is_none());
        assert!(dcc_r_x_2d_layout(1280, 720, 3, true, 7, 8).is_none());
    }

    #[test]
    fn dcc_layout_consensus_requires_effective_metadata_alignment() {
        // For a *qualified* zero-swizzle binding, addrlib requires its
        // metadata address to be aligned to the metadata block. Enumerate
        // every topology and retain only those consistent with all such
        // bindings. This fixture does not establish guest provenance.
        let base_and_size = [
            (0x3ac3f8000u64, 3840, 2160, 3),
            (0x3ac422000u64, 2560, 1440, 3),
            (0x3ac413000u64, 2560, 1440, 2),
        ];
        let candidates = |bindings: &[(u64, u32, u32, u32)]| {
            let mut results = Vec::new();
            for pipes in 0..=6 {
                for interleave in 8..=11 {
                    let layouts: Option<Vec<_>> = bindings.iter().map(|&(base, w, h, bpp)| {
                        let layout = dcc_r_x_2d_layout(w, h, bpp, true, pipes, interleave)?;
                        (base % layout.block_bytes == 0).then_some(layout)
                    }).collect();
                    if let Some(layouts) = layouts { results.push(layouts); }
                }
            }
            results
        };
        let ambiguous = candidates(&base_and_size[..1]);
        assert!(ambiguous.iter().any(|layouts| layouts != &ambiguous[0]));
        let agreed = candidates(&base_and_size);
        assert!(agreed.len() > 1); // no claim of a unique topology
        assert!(agreed.iter().all(|layouts| layouts == &agreed[0]));
        assert_eq!(agreed[0].iter().map(|layout| layout.bytes).collect::<Vec<_>>(),
            [0x48000, 0x1e000, 0xf000]);
        assert!(candidates(&[(0x3100, 256, 256, 3)]).is_empty());
    }

    #[test]
    fn dcc_register_and_descriptor_layout_agree() {
        let topology = DccGuestTopology::from_guest_non_rb_plus_addr_config(4).unwrap();
        let cb = |attrib, attrib3, control| dcc_layout_from_color_regs(0x382e50000, 0x3ac3f8000, 0x1004_0730, attrib,
            0x03bf_c86f, attrib3, 0, control, topology);
        let proof = cb(0, 0x4dc6_c000, 0x180028).unwrap();
        assert_eq!(proof.layout().bytes, 0x48000);
        assert!(cb(1 << 12, 0x4dc6_c000, 0x180028).is_none());
        assert!(cb(0, 0x4dc6_e000, 0x180028).is_none()); // META_LINEAR
        assert!(cb(0, 0x45c6_c000, 0x180028).is_none()); // RESOURCE_LEVEL
        assert!(cb(0, 0x4dc6_c000, 0x180024).is_none()); // 128B blocks
        let t = super::super::desc::Tsharp::decode(&[0x0382e500, 0xc4700000, 0x021bc3bf,
            0x91b00fac, 0, 0x00700000, 0x807b0000, 0x0003ac3f]);
        use super::super::hal::Format;
        assert_eq!(dcc_layout_from_tsharp(&t, Format::R16G16B16A16_SFLOAT, &proof), Some(proof.layout()));
        assert!(dcc_layout_from_tsharp(&t, Format::R16G16B16A16_UNORM, &proof).is_none());
        let mut invalid = t;
        invalid.max_mip = 1;
        assert!(dcc_layout_from_tsharp(&invalid, Format::R16G16B16A16_SFLOAT, &proof).is_none());
        invalid = t;
        invalid.raw[7] += 1;
        assert!(dcc_layout_from_tsharp(&invalid, Format::R16G16B16A16_SFLOAT, &proof).is_none());
        invalid = super::super::desc::Tsharp::decode(&[0x0382e501, 0xc4700000, 0x021bc3bf,
            0x91b00fac, 0, 0x00700000, 0x807b0000, 0x0003ac3f]);
        assert!(dcc_layout_from_tsharp(&invalid, Format::R16G16B16A16_SFLOAT, &proof).is_none());
        invalid = t;
        invalid.raw[6] ^= 1 << 19;
        assert!(dcc_layout_from_tsharp(&invalid, Format::R16G16B16A16_SFLOAT, &proof).is_none());
        invalid = t;
        assert_eq!(super::super::images::vk_format(65), Some(Format::R16G16B16A16_UNORM));
        invalid.format = 65; // same-size RGBA16 UNORM, not the CB's float format
        assert!(dcc_layout_from_tsharp(&invalid, Format::R16G16B16A16_SFLOAT, &proof).is_none());
        assert!(DccGuestTopology::from_guest_non_rb_plus_addr_config(7).is_none());
    }

    /// TILING_PROBE=<raw> [TILING_PROBE_WH=1024x512]: a host GPU's render of uvec2(gl_FragCoord.xy) into an
    /// RG32_UINT image in swizzle mode 27 (g1/tri.c coord). Counts the elements whose guest offset holds
    /// their own coordinates: equal layouts give all of them.
    #[test]
    #[ignore = "needs a host render (g1/tri.c coord)"]
    fn host_mode27_probe() {
        let raw = std::fs::read(std::env::var("TILING_PROBE").unwrap()).unwrap();
        let wh = std::env::var("TILING_PROBE_WH").unwrap_or("1024x512".into());
        let (w, h) = wh.split_once('x').map(|(a, b)| (a.parse::<u32>().unwrap(), b.parse::<u32>().unwrap())).unwrap();
        let l = layout(27, 3, w, h, 1, false).unwrap();
        let (mut ok, mut first_bad) = (0u64, None);
        for y in 0..h {
            for x in 0..w {
                let o = l.offset(0, 0, x, y) as usize;
                let got = (u32::from_le_bytes(raw[o..o + 4].try_into().unwrap()), u32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()));
                if got == (x, y) { ok += 1 } else { first_bad.get_or_insert((x, y, got)); }
            }
        }
        eprintln!("mode 27 probe (pipes_log2 {}): {ok} of {} elements match; first mismatch {first_bad:?}", pipes_log2(), w * h);
    }

    #[test]
    fn fast_detile_matches_offsets() {
        // Every swizzle mode, element size and mip (tails included), and an
        // array slice: the row detiler against the per-element offsets.
        for sw in [0u32, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27] {
            for el in 0..5u32 {
                for (tw, th, levels) in [(300u32, 200u32, 9u32), (1024, 512, 11), (64, 64, 7), (2048, 1024, 1)] {
                    let Some(l) = layout(sw, el, tw, th, levels, false) else { continue };
                    let size = l.size(2) as usize;
                    let full: Vec<u8> = (0..size).map(|i| (i * 2654435761usize >> 7) as u8).collect();
                    // (And a source that ends inside a block: zeros past it.)
                    for (mip, slice, cut) in (0..l.mips.len()).flat_map(|m| [(m, 0, size), (m, 1, size), (m, 1, size * 3 / 5 + 7)]) {
                        let src = &full[..cut];
                        let m = &l.mips[mip];
                        let e = 1usize << el;
                        let mut want = vec![0u8; m.width as usize * m.height as usize * e];
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let o = l.offset(mip, slice, x, y) as usize;
                                let d = (y as usize * m.width as usize + x as usize) * e;
                                if o + e <= src.len() {
                                    want[d..d + e].copy_from_slice(&src[o..o + e]);
                                }
                            }
                        }
                        let mut got = Vec::new();
                        l.detile(src, mip, slice, &mut got);
                        assert!(got == want, "sw {sw} elem {el} {tw}x{th} mip {mip} slice {slice} source {cut} of {size}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn detile_speed() {
        // `cargo test --release -p prism5 detile_speed -- --ignored
        // --nocapture`: a 2048x2048 BC7 texture's mips outside the tail (the
        // 64 KiB R_X swizzle of the title's streamed textures), on one
        // thread, by rows against by blocks, sources in the caches (one
        // texture) and not (12 textures, 65 MB, taken in turn).
        let l = layout(27, 4, 2048, 2048, 12, true).unwrap();
        let size = l.size(1) as usize;
        let srcs: Vec<Vec<u8>> = (0..12).map(|k| (0..size).map(|i| ((i + k) * 2654435761usize >> 7) as u8).collect()).collect();
        let mips: Vec<usize> = (0..l.mips.len()).filter(|&i| l.mips[i].tail.is_none()).collect();
        let bytes: usize = mips.iter().map(|&i| l.mips[i].width as usize * l.mips[i].height as usize * 16).sum();
        let run = |src: &[u8], out: &mut [u8], blocks: bool| {
            let mut off = 0;
            for &i in &mips {
                let m = &l.mips[i];
                let n = m.width as usize * m.height as usize * 16;
                if blocks {
                    l.rows_n::<16>(src, m, 0, 0, &mut out[off..off + n]);
                } else {
                    l.rows_any::<16>(src, m, 0, 0, &mut out[off..off + n]);
                }
                off += n;
            }
        };
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        for (blocks, rotate) in [(false, false), (true, false), (false, true), (true, true), (false, false), (true, false)] {
            let out = if blocks { &mut b } else { &mut a };
            run(&srcs[0], out, blocks);
            let t = std::time::Instant::now();
            for k in 0..24 {
                run(&srcs[if rotate { k % 12 } else { 0 }], out, blocks);
            }
            let s = t.elapsed().as_secs_f64() / 24.0;
            println!("{} {}: {:.2} ms, {:.2} GB/s", if blocks { "by blocks" } else { "by rows  " }, if rotate { "cold" } else { "warm" }, s * 1e3, bytes as f64 / s / 1e9);
        }
        assert!(a == b);
    }

    #[test]
    fn fast_detile_3d_matches_offsets() {
        // Thick swizzle modes, element sizes and odd sizes: the table-driven
        // slice detiler against the per-element offsets.
        for sw in [0u32, 5, 9, 17, 21, 25] {
            for el in 0..5u32 {
                for (w, h, d) in [(64u32, 32u32, 16u32), (100, 70, 9), (256, 64, 40), (33, 17, 5)] {
                    let Some(l) = layout_3d(sw, el, w, h, d) else { continue };
                    let size = l.size() as usize;
                    let src: Vec<u8> = (0..size).map(|i| (i * 2654435761usize >> 9) as u8).collect();
                    let e = 1usize << el;
                    let mut want = vec![0u8; w as usize * h as usize * d as usize * e];
                    let mut k = 0;
                    for z in 0..d {
                        for y in 0..h {
                            for x in 0..w {
                                let o = l.offset(x, y, z) as usize;
                                if o + e <= src.len() {
                                    want[k..k + e].copy_from_slice(&src[o..o + e]);
                                }
                                k += e;
                            }
                        }
                    }
                    let mut got = Vec::new();
                    l.detile(&src, &mut got);
                    assert!(got == want, "sw {sw} elem {el} {w}x{h}x{d}");
                }
            }
        }
    }

    #[test]
    fn standard_64k_block() {
        // 4-byte elements in 64 KiB blocks: 128 x 128.
        let l = layout(9, 2, 256, 256, 1, false).unwrap();
        assert_eq!((l.block_w, l.block_h), (128, 128));
        assert_eq!(l.slice_size, 256 * 256 * 4);
        // The element map within a block is a bijection onto element slots.
        let mut seen = vec![false; 128 * 128];
        for y in 0..128 {
            for x in 0..128 {
                let o = l.offset(0, 0, x, y) as usize;
                assert_eq!(o % 4, 0);
                assert!(!seen[o / 4]);
                seen[o / 4] = true;
            }
        }
    }

    #[test]
    fn thick_3d_mip_chain() {
        // addrlib (Gfx10Lib::ComputeSurfaceInfoMacroTiled) for RGBA8 in 64 KiB
        // thick blocks (32x32x16), 128x128x64 with 8 mips: the tail is
        // 16x32 (GetMipTailDim halves the width, log2 16 % 3 == 1) and holds
        // up to 10 mips, so mip 3 (16x16) starts it. A slab of the chain is the
        // tail block, mip 2 (64 KiB), mip 1 (256 KiB), mip 0 (1 MiB).
        let ls = layout_3d_mips(9, 2, 128, 128, 64, 8).unwrap();
        assert_eq!(ls.len(), 8);
        let stride = 0x10000 + 0x10000 + 0x40000 + 0x100000;
        for l in &ls {
            assert_eq!((l.stride, l.slabs), (stride, 4));
            assert_eq!(l.size(), stride * 4);
        }
        let bases: Vec<u64> = ls.iter().map(|l| l.base).collect();
        assert_eq!(bases, [0x60000, 0x20000, 0x10000, 0, 0, 0, 0, 0]);
        assert!(ls[..3].iter().all(|l| l.tail.is_none()));
        // Tail positions: mipOffset 16 << 9 for mip 3 -> x bit 2 of the
        // Block256_3d units (4x4), 16 << 8 for mip 4 -> y bit 2, then m << 8.
        assert_eq!(ls[3].tail, Some((16, 0)));
        assert_eq!(ls[4].tail, Some((0, 16)));
        assert_eq!((ls[1].width, ls[1].height, ls[1].depth), (64, 64, 32));
        assert_eq!((ls[7].width, ls[7].height, ls[7].depth), (1, 1, 1));
        // An element of mip 1 in slab 1: the chain's slab, the mip's base, then
        // block (1, 1) of its 2-block rows.
        let l = &ls[1];
        let inner = field_offset(&l.p, 16, 0, 40) ^ field_offset(&l.p, 16, 1, 33) ^ field_offset(&l.p, 16, 2, 17);
        assert_eq!(l.offset(40, 33, 17), stride + 0x20000 + (3 << 16) + inner as u64);
        // Tail mips: inside slab k's tail block at their position.
        let l = &ls[4];
        let inner = field_offset(&l.p, 16, 0, 3) ^ field_offset(&l.p, 16, 1, 16 + 2) ^ field_offset(&l.p, 16, 2, 1);
        assert_eq!(l.offset(3, 2, 1), inner as u64);
        // Every mip's elements land in distinct bytes inside the surface.
        let mut seen = vec![false; (stride * 4 / 4) as usize];
        for l in &ls {
            for z in 0..l.depth {
                for y in 0..l.height {
                    for x in 0..l.width {
                        let o = l.offset(x, y, z) as usize;
                        assert!(o % 4 == 0 && o < seen.len() * 4 && !seen[o / 4], "{x},{y},{z} of {}x{}x{}", l.width, l.height, l.depth);
                        seen[o / 4] = true;
                    }
                }
            }
        }
        // 4 KiB RGBA8 blocks (8x16x8): the tail is 8x8 (log2 12 % 3 == 0
        // halves the height) and holds up to 5 mips.
        let ls = layout_3d_mips(5, 2, 64, 64, 64, 7).unwrap();
        let first_tail = ls.iter().position(|l| l.tail.is_some()).unwrap();
        assert_eq!(first_tail, 3);
        assert_eq!(ls[0].stride, 0x1000 + 16 * 16 * 8 * 4 + 32 * 32 * 8 * 4 + 64 * 64 * 8 * 4);
        // One mip: the single-mip layout unchanged.
        let one = layout_3d_mips(9, 2, 100, 70, 9, 1).unwrap();
        assert_eq!((one[0].stride, one[0].base), (one[0].slab_size(), 0));
    }

    #[test]
    fn block_compressed_volumes_count_in_blocks() {
        // Wolverine's smoke and fire volumes (BC4, 256x256x64, 6 mips, SW_4KB_S) lie this far
        // apart in its memory.
        let ls = layout_3d_of(5, 3, 256, 256, 64, 6, true).unwrap();
        assert_eq!(ls[0].size(), 0x2B_0000);
        let sizes: Vec<_> = ls.iter().map(|l| (l.width, l.height, l.depth)).collect();
        assert_eq!(sizes, [(64, 64, 64), (32, 32, 32), (16, 16, 16), (8, 8, 8), (4, 4, 4), (2, 2, 2)]);
        // Sizes that are no multiple of a block: a mip holds the blocks of its own texels, and
        // every element of every mip lies in the volume, at a place of its own.
        for (w, h, d, n) in [(36u32, 20u32, 9u32, 5u32), (64, 256, 32, 4), (13, 7, 3, 1)] {
            let ls = layout_3d_of(5, 4, w, h, d, n, true).unwrap();
            let mut seen = std::collections::HashSet::new();
            for (i, l) in ls.iter().enumerate() {
                assert_eq!((l.width, l.height), ((w >> i).max(1).div_ceil(4), (h >> i).max(1).div_ceil(4)));
                for z in 0..l.depth {
                    for y in 0..l.height {
                        for x in 0..l.width {
                            let o = l.offset(x, y, z);
                            assert!(o + 16 <= ls[0].size() && seen.insert(o), "{w}x{h}x{d} mip {i} at ({x}, {y}, {z})");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_detile_3d_mips_match_offsets() {
        for sw in [0u32, 5, 9, 17, 21, 25] {
            for el in 0..5u32 {
                for (w, h, d, n) in [(64u32, 32u32, 16u32, 7u32), (100, 70, 9, 4), (33, 17, 40, 6)] {
                    let Some(ls) = layout_3d_mips(sw, el, w, h, d, n) else { continue };
                    let size = ls[0].size() as usize;
                    let src: Vec<u8> = (0..size).map(|i| (i * 2654435761usize >> 9) as u8).collect();
                    let e = 1usize << el;
                    for (i, l) in ls.iter().enumerate() {
                        let mut want = Vec::new();
                        for z in 0..l.depth {
                            for y in 0..l.height {
                                for x in 0..l.width {
                                    let o = l.offset(x, y, z) as usize;
                                    want.extend_from_slice(&src[o..o + e]);
                                }
                            }
                        }
                        let mut got = Vec::new();
                        l.detile(&src, &mut got);
                        assert!(got == want, "sw {sw} elem {el} {w}x{h}x{d} mip {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn thick_64k_standard() {
        // RGBA8 in 64 KiB thick blocks: 32 x 32 x 16 (addrlib Block1K_3d
        // (8, 8, 4) times 4 in each dimension); a bijection within a block.
        let l = layout_3d(9, 2, 128, 128, 128).unwrap();
        assert_eq!((l.block_w, l.block_h, l.block_d), (32, 32, 16));
        assert_eq!(l.size(), 128 * 128 * 128 * 4);
        let mut seen = vec![false; 32 * 32 * 16];
        for z in 0..16 {
            for y in 0..32 {
                for x in 0..32 {
                    let o = l.offset(x, y, z) as usize;
                    assert_eq!(o % 4, 0);
                    assert!(o < 65536 && !seen[o / 4]);
                    seen[o / 4] = true;
                }
            }
        }
        // RGBA16F: 32 x 16 x 16; 4 KiB blocks of RGBA8: 8 x 16 x 8.
        let l = layout_3d(9, 3, 214, 120, 72).unwrap();
        assert_eq!((l.block_w, l.block_h, l.block_d), (32, 16, 16));
        let l = layout_3d(5, 2, 64, 64, 64).unwrap();
        assert_eq!((l.block_w, l.block_h, l.block_d), (8, 16, 8));
    }

    /// The GPU detiler's addressing for thick 3D volumes (`rdna::kernels::detile` with
    /// `Layout3d::gpu_masks`, `slice_xor` and `slab_offset`: images.rs `upload_gpu_3d`), emulated
    /// here, against the CPU's `offset` for every element of volumes in each thick swizzle and
    /// element size; the non-XOR swizzles must all be covered.
    /// Linear volumes against addrlib's linear layout: a slice holds the mip chain from the
    /// smallest mip up, each mip's rows padded to 256 bytes, every mip with all the slices.
    #[test]
    fn linear_3d_matches_addrlib() {
        for el in 0..5u32 {
            for &(w, h, d, levels) in &[(240u32, 135u32, 64u32, 1u32), (48, 27, 64, 1), (37, 29, 19, 4), (64, 64, 8, 7)] {
                let mips = layout_3d_mips(0, el, w, h, d, levels).unwrap();
                let e = 1u64 << el;
                let align = 256 / e as u32;
                let row = |i: u32| ((w >> i).max(1).next_multiple_of(align)) as u64 * e;
                let mip_bytes = |i: u32| row(i) * (h >> i).max(1) as u64;
                let slice: u64 = (0..levels).map(mip_bytes).sum();
                for (i, l) in mips.iter().enumerate() {
                    let i = i as u32;
                    let off: u64 = (i + 1..levels).map(mip_bytes).sum();
                    assert_eq!(l.size(), slice * d as u64);
                    for z in [0, l.depth - 1] {
                        for y in [0, l.height / 2, l.height - 1] {
                            for x in [0, l.width / 3, l.width - 1] {
                                assert_eq!(l.offset(x, y, z), z as u64 * slice + off + y as u64 * row(i) + x as u64 * e, "element 2^{el}, {w}x{h}x{d} mip {i} at ({x}, {y}, {z})");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_masks_match_cpu_3d() {
        let parity = |v: u32| v.count_ones() & 1;
        let mut covered = 0;
        for sw in [0u32, 5, 9, 17, 21, 25] {
            for el in 0..5u32 {
                for &(w, h, d) in &[(37u32, 29u32, 19u32), (64, 64, 40), (214, 120, 72), (8, 8, 8)] {
                    let Some(l) = layout_3d(sw, el, w, h, d) else { continue };
                    let Some(m) = l.gpu_masks() else {
                        assert!(is_xor(sw), "swizzle {sw}, element 2^{el}: no GPU masks");
                        continue;
                    };
                    covered += 1;
                    let (lw, lh) = (l.block_w.trailing_zeros(), l.block_h.trailing_zeros());
                    let (mw, mh) = (l.block_w - 1, l.block_h - 1);
                    for z in 0..d {
                        let zx = l.slice_xor(z);
                        let slab = l.slab_offset(z);
                        for y in 0..h {
                            for x in 0..w {
                                let blk = (((y >> lh) * l.pitch_blocks() + (x >> lw)) as u64) << l.block_log2;
                                let mut inner = 0u32;
                                for (i, &mi) in m.iter().enumerate() {
                                    let (mx, my) = (mi & 0xFFFF, mi >> 16);
                                    inner |= (parity(mx & (x & mw)) ^ parity(my & (y & mh))) << i;
                                }
                                let gpu = slab + blk + (inner ^ zx) as u64;
                                assert_eq!(gpu, l.offset(x, y, z), "swizzle {sw}, element 2^{el}, {w}x{h}x{d} at ({x}, {y}, {z})");
                            }
                        }
                    }
                }
            }
        }
        assert!(covered >= 40, "{covered} layouts covered");
    }

    #[test]
    fn linear_chains_start_with_the_smallest_mip() {
        // RGBA8 64x16, 3 mips: rows of 64 texels (256 bytes); mip 2 (16x4) at 0, mip 1 (32x8)
        // after it, mip 0 last (addrlib Gfx10Lib::HwlComputeSurfaceInfoLinear).
        let l = layout(0, 2, 64, 16, 3, false).unwrap();
        let offs: Vec<u64> = l.mips.iter().map(|m| m.offset).collect();
        assert_eq!(offs, [256 * 4 + 256 * 8, 256 * 4, 0]);
        assert_eq!(l.slice_size, 256 * 4 + 256 * 8 + 256 * 16);
        // 96-bit: 100 texels are 300 dwords, padded to 320 (1280 bytes a row).
        let (m, size) = linear_96(100, 10, 1);
        assert_eq!((m[0].row_bytes, m[0].offset, size), (1280, 0, 12800));
        let (m, size) = linear_96(100, 10, 2);
        // Mip 1: 150 dwords -> 192 (768 bytes) by 5 rows, first.
        assert_eq!((m[1].offset, m[1].row_bytes, m[0].offset), (0, 768, 768 * 5));
        assert_eq!(size, 768 * 5 + 12800);
    }

    #[test]
    fn mip_chain_ends_with_mip0() {
        let l = layout(9, 2, 1024, 1024, 11, false).unwrap();
        // mip 0 is the last (largest offset) of the chain.
        assert!(l.mips[0].offset > l.mips[1].offset);
        assert_eq!(l.mips[0].offset + 1024 * 1024 * 4, l.slice_size);
    }
}

#[cfg(test)]
mod block_xor_tests {
    /// 64KB_R_X (27) and 64KB_Z_X (24) with 8- and 16-byte elements: elements past the first
    /// block row or column take the pipe and bank XOR of the block's coordinates. Addresses of a
    /// surface 4 blocks wide as the PS5 lays it out (KytyPS5's fixed Gen5 render-target and depth
    /// patterns give the same addresses as addrlib's 16-pipe tables over whole coordinates;
    /// compared over every element of 4x4-block surfaces, 2026-12-12).
    #[test]
    fn xor_modes_take_block_coordinates() {
        for (sw, el, x, y, want) in [
            (27u32, 3u32, 0u32, 64u32, 264192u64),
            (27, 3, 474, 77, 507440),
            (27, 3, 207, 97, 371064),
            (27, 4, 240, 77, 513824),
            (27, 4, 207, 194, 994768),
            (24, 3, 207, 97, 371128),
            (24, 3, 452, 116, 514688),
        ] {
            let b = super::layout(sw, el, 1, 1, 1, false).unwrap();
            let l = super::layout(sw, el, b.block_w * 4, b.block_h * 4, 1, false).unwrap();
            assert_eq!(l.offset(0, 0, x, y), want, "swizzle {sw}, element 2^{el}, ({x}, {y})");
        }
    }

    /// `offset` and the CPU detiler agree with the pattern applied to whole coordinates
    /// (addrlib), for every element of a 3x3-block surface of each thin mode and element size.
    #[test]
    fn offset_and_detile_match_whole_coordinates() {
        for sw in [1u32, 5, 9, 17, 21, 24, 25, 27] {
            for el in 0..5u32 {
                let Some(b) = super::layout(sw, el, 1, 1, 1, false) else { continue };
                let (w, h) = (b.block_w * 3, b.block_h * 3);
                let l = super::layout(sw, el, w, h, 1, false).unwrap();
                let p = super::pattern(sw, el).unwrap();
                let e = 1usize << el;
                let size = l.size(1) as usize;
                let src: Vec<u8> = (0..size).map(|i| (i * 7 + i / 251) as u8).collect();
                let mut out = Vec::new();
                l.detile(&src, 0, 0, &mut out);
                for y in 0..h {
                    for x in 0..w {
                        let blk = ((y / l.block_h) as u64 * 3 + (x / l.block_w) as u64) << l.block_log2;
                        let whole = blk + (super::field_offset(&p, l.block_log2, 0, x) ^ super::field_offset(&p, l.block_log2, 1, y)) as u64;
                        assert_eq!(l.offset(0, 0, x, y), whole, "swizzle {sw}, element 2^{el}, ({x}, {y})");
                        let o = whole as usize;
                        let d = (y as usize * w as usize + x as usize) * e;
                        assert_eq!(&out[d..d + e], &src[o..o + e], "detile: swizzle {sw}, element 2^{el}, ({x}, {y})");
                    }
                }
            }
        }
    }

    /// SW_256B_S mip chains have no tail (addrlib's micro-tiled path): every mip padded to the
    /// 256-byte block, from the smallest up. Offsets and slice sizes as KytyPS5's layout gives
    /// them (2 bytes and 16 bytes per element, and BC1 blocks).
    #[test]
    fn block_256b_mips_have_no_tail() {
        for (el, block, w, h, slice, offs) in [
            (1u32, false, 64u32, 64u32, 11776u64, &[3584u64, 1536, 1024, 768, 512, 256, 0][..]),
            (1, false, 100, 60, 20480, &[6144, 2048, 1024, 768, 512, 256, 0][..]),
            (4, false, 100, 60, 132864, &[36864, 10240, 3072, 1024, 512, 256, 0][..]),
            (3, true, 64, 64, 3840, &[1792, 1280, 1024, 768, 512, 256, 0][..]),
        ] {
            let l = super::layout(1, el, w, h, 7, block).unwrap();
            assert_eq!(l.slice_size, slice, "element 2^{el} {w}x{h}");
            assert!(l.mips.iter().all(|m| m.tail.is_none()));
            assert_eq!(l.mips.iter().map(|m| m.offset).collect::<Vec<_>>(), offs, "element 2^{el} {w}x{h}");
        }
    }
}

#[cfg(test)]
mod thin_3d_tests {
    /// A 3D surface with a thin swizzle (64KB_R_X, Ghost of Yotei's 1408x1408 RGBA16F volumes):
    /// slice z is the 2D surface's layout `z` slice sizes on, its offsets a 2D surface's of that
    /// size with the pattern's z bits XORed in (addrlib passes the slice as the equation's z),
    /// none in slice 0; a thin chain of several mips is not laid out (None).
    #[test]
    fn thin_volume_is_a_stack_of_2d_slices() {
        for (sw, el, w, h) in [(27u32, 3u32, 1408u32, 1408u32), (27, 3, 32, 128), (26, 2, 100, 60)] {
            let l3 = super::layout_3d_mips(sw, el, w, h, 4, 1).unwrap().pop().unwrap();
            let l2 = super::layout(sw, el, w, h, 1, false).unwrap();
            let slice = l2.size(1);
            assert_eq!(l3.stride, slice, "swizzle {sw} {w}x{h}");
            assert_eq!(l3.size(), slice * 4);
            for (x, y, z) in [(0, 0, 0), (w - 1, h - 1, 0), (w / 3, h / 2, 1), (7, h - 2, 3)] {
                let zx = super::field_offset(&l3.p, l3.block_log2, 2, z) as u64;
                assert_eq!(l3.offset(x, y, z), z as u64 * slice + (l2.offset(0, 0, x, y) ^ zx), "swizzle {sw} {w}x{h} ({x}, {y}, {z})");
                assert!(z != 0 || zx == 0);
            }
        }
        assert!(super::layout_3d_mips(27, 3, 64, 64, 4, 3).is_none());
    }
}
