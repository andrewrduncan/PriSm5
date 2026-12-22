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

use super::surface_patterns as t;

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
pub fn pattern(sw: u32, elem_log2: u32, pipes_log2: u32) -> Option<[u64; 20]> {
    let table = pattern_table(sw)?;
    let index = if is_xor(sw) { pipes_log2 * 5 + elem_log2 } else { elem_log2 } as usize;
    let info = table.get(index)?;
    let mut p = [0u64; 20];
    p[..8].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE01.get(info[1] as usize)?);
    p[8..12].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE2.get(info[2] as usize)?);
    p[12..16].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE3.get(info[3] as usize)?);
    p[16..20].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE4.get(info[4] as usize)?);
    Some(p)
}

/// The host's own GFX11 colour swizzle: GB_ADDR_CONFIG's NUM_PIPES and NUM_PKRS (log2). Memory
/// a native target or storage view wrote in an XOR mode holds this equation, not the guest's
/// (the evo's 64KB_R_X fixture: Mesa's "8 pipes (8 PKRs)" row bit for bit, no gfx10 row at all).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Gfx11Swizzle {
    pub pipes_log2: u32,
    pub pkrs_log2: u32,
}

impl Gfx11Swizzle {
    /// From the device's GB_ADDR_CONFIG; None for a topology addrlib does not tabulate.
    pub fn from_gb_addr_config(value: u32) -> Option<Self> {
        let (pipes_log2, pkrs_log2) = (value & 7, (value >> 8) & 7);
        (pipes_log2 <= 6 && pkrs_log2 <= pipes_log2 && pipes_log2 - pkrs_log2 <= 2).then_some(Self { pipes_log2, pkrs_log2 })
    }

    /// addrlib `Gfx11Lib::HwlInitGlobalParams` m_colorBaseIndex, in rows of five element sizes.
    fn group(self) -> u32 {
        self.pipes_log2 + if self.pkrs_log2 >= 2 { 2 * self.pkrs_log2 - 2 } else { 0 }
    }

    /// The 20-bit pattern of a 2D single-sample surface in XOR mode `sw` (4KB_D_X, 64KB_Z_X,
    /// 64KB_D_X, 64KB_R_X; `Gfx11Lib::GetSwizzlePatternInfo`), in this crate's bit encoding.
    pub fn pattern(self, sw: u32, elem_log2: u32) -> Option<[u64; 20]> {
        use super::surface_patterns_gfx11 as g;
        let table = match sw {
            22 => g::GFX11_SW_4K_D_X_PATINFO,
            24 | 27 => g::GFX11_SW_64K_ZR_X_1xaa_PATINFO,
            26 => g::GFX11_SW_64K_D_X_PATINFO,
            _ => return None,
        };
        let info = table.get((self.group() * 5 + elem_log2) as usize).filter(|_| elem_log2 < 5)?;
        let mut p = [0u64; 20];
        p[..8].copy_from_slice(g::GFX11_SW_PATTERN_NIBBLE01.get(info[1] as usize)?);
        p[8..12].copy_from_slice(g::GFX11_SW_PATTERN_NIBBLE2.get(info[2] as usize)?);
        p[12..16].copy_from_slice(g::GFX11_SW_PATTERN_NIBBLE3.get(info[3] as usize)?);
        p[16..20].copy_from_slice(g::GFX11_SW_PATTERN_NIBBLE4.get(info[4] as usize)?);
        Some(p)
    }
}

/// Which address equation a surface's bytes follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Equation {
    /// The guest's: gfx10.1 non-RB+ patterns with the guest pipe count (log2).
    Guest(u32),
    /// The host's own (memory a native GFX11 view wrote in an XOR mode).
    Gfx11(Gfx11Swizzle),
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
    /// Bytes from one slab of the mip chain to the next (the slab size when
    /// there is one mip).
    pub stride: u64,
    /// The mip's byte offset within a slab of the chain
    /// (addrlib's `macroBlockOffset`).
    pub base: u64,
    /// Slabs of the whole surface (mip 0's).
    pub slabs: u32,
    /// Per-axis offset tables over the whole (padded) extent: the in-block
    /// offset is xs[x] ^ ys[y] ^ zs[z] (XOR swizzles take coordinate bits
    /// above the block's; a tail mip's x and y tables include its position).
    xs: Vec<u32>,
    ys: Vec<u32>,
    zs: Vec<u32>,
}

/// Single-mip thick 3D layout (standard swizzles), or None.
pub fn layout_3d_of(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32, bc: bool, pipes_log2: u32) -> Option<Vec<Layout3d>> {
    let texels = (width.max(1), height.max(1));
    let (width, height) = if bc { (width.div_ceil(4), height.div_ceil(4)) } else { (width, height) };
    if sw == 0 {
        // (A linear chain of blocks: not seen.)
        return (!bc || levels <= 1).then(|| linear_3d(elem_log2, width, height, depth, levels));
    }
    if !is_thick_3d(sw) {
        return thin_3d(sw, elem_log2, width, height, depth, levels, pipes_log2);
    }
    let block_log2 = block_log2(sw)?;
    let table = pattern_table_3d(sw)?;
    let index = if is_xor(sw) { pipes_log2 * 5 + elem_log2 } else { elem_log2 } as usize;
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
            stride,
            base: bases[i as usize],
            slabs,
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
fn thin_3d(sw: u32, elem_log2: u32, width: u32, height: u32, depth: u32, levels: u32, pipes_log2: u32) -> Option<Vec<Layout3d>> {
    if levels > 1 {
        return None;
    }
    let block_log2 = block_log2(sw)?;
    let p = pattern(sw, elem_log2, pipes_log2)?;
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
        stride: 0,
        base: 0,
        slabs: depth,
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
                        stride,
                base: bases[i as usize],
                slabs: depth,
                    xs: (0..pitch).map(|x| field_offset(&p, block_log2, 0, x)).collect(),
                ys: vec![0; h as usize],
                zs: vec![0; depth as usize],
            }
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct MipLayout {
    /// Logical size in elements (texels, or 4x4 blocks): what holds data.
    pub width: u32,
    pub height: u32,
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
    /// The swizzle pattern when some of its in-block address bits take the array slice (the
    /// _X modes' pipe/bank XOR of slices): addrlib passes the slice to
    /// `ComputeOffsetFromSwizzlePattern` as z. None when no bit does.
    z: Option<[u64; 20]>,
}

fn shift_ceil(v: u32, s: u32) -> u32 {
    (v + (1 << s) - 1) >> s
}

/// `width`/`height` in texels; `block`: 4x4-block compressed format (elements
/// are blocks). Padding follows addrlib (ceil-shifted element sizes); the
/// logical mip sizes are max(1, size >> mip) texels.
pub fn layout(sw: u32, elem_log2: u32, texel_w: u32, texel_h: u32, levels: u32, block: bool, pipes_log2: u32) -> Option<Layout> {
    layout_in(sw, elem_log2, texel_w, texel_h, levels, block, Equation::Guest(pipes_log2))
}

/// `layout` in either equation. The host's (GFX11) is single-mip only: its mip tail is not
/// checked against addrlib here.
pub fn layout_in(sw: u32, elem_log2: u32, texel_w: u32, texel_h: u32, levels: u32, block: bool, equation: Equation) -> Option<Layout> {
    let elems = |t: u32| if block { t.div_ceil(4) } else { t };
    let (width, height) = (elems(texel_w.max(1)), elems(texel_h.max(1)));
    let logical = |i: u32| {
        let (tw, th) = ((texel_w >> i).max(1), (texel_h >> i).max(1));
        (elems(tw), elems(th))
    };
    let block_log2 = block_log2(sw)?;
    if sw == 0 {
        return Some(linear(elem_log2, width, height, levels, &logical));
    }
    let p = match equation {
        Equation::Guest(pipes_log2) => pattern(sw, elem_log2, pipes_log2)?,
        Equation::Gfx11(host) if levels <= 1 => host.pattern(sw, elem_log2)?,
        Equation::Gfx11(_) => return None,
    };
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
            let (lw, lh) = logical(i);
            chain.push(MipLayout { width: lw, height: lh, pitch, padded_height: ph, offset, tail: None });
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
            let (lw, lh) = logical(i);
            mips.push(MipLayout { width: lw, height: lh, pitch, padded_height: ph, offset: 0, tail: None });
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
            let (lw, lh) = logical(i);
            mips.push(MipLayout { width: lw, height: lh, pitch, padded_height: ph, offset: 0, tail: Some((mx * ew, my * eh)) });
            pitch = (pitch >> 1).max(ew);
            ph = (ph >> 1).max(eh);
        }
    } else {
        let pitch = width.max(1).next_multiple_of(bw);
        let ph = height.max(1).next_multiple_of(bh);
        slice_size = pitch as u64 * ph as u64 * (1u64 << elem_log2);
        mips.push(MipLayout { width, height, pitch, padded_height: ph, offset: 0, tail: None });
    }
    let xs = (0..bw).map(|x| field_offset(&p, block_log2, 0, x)).collect();
    let ys = (0..bh).map(|y| field_offset(&p, block_log2, 1, y)).collect();
    let hi = p.iter().take(block_log2 as usize).any(|&b| (b & 0xFFFF) as u32 >= bw || ((b >> 16) & 0xFFFF) as u32 >= bh).then_some(p);
    let z = p.iter().take(block_log2 as usize).any(|&b| (b >> 32) & 0xFFFF != 0).then_some(p);
    Some(Layout { block_w: bw, block_h: bh, block_log2, slice_size, mips, xs, ys, hi, z })
}

/// SW_LINEAR (gfx10 addrlib, `Gfx10Lib::HwlComputeSurfaceInfoLinear`): rows of a mip one after
/// another, each row's pitch aligned to 256 bytes, no height padding; the mips follow each other
/// from the smallest up (mip 0 last, as Kyty's linear layout has it too), and the array slices
/// each whole chain. Expressed as blocks of one 256-byte row piece (`block_w` elements by 1), so
/// the tiled paths read it unchanged. (Until 2026-12-11 mip 0 came first.)
fn linear(elem_log2: u32, width: u32, height: u32, levels: u32, logical: &dyn Fn(u32) -> (u32, u32)) -> Layout {
    let block_log2 = 8;
    let bw = 1u32 << (block_log2 - elem_log2.min(block_log2));
    let mut mips = Vec::new();
    for i in 0..levels.max(1) {
        let (w, h) = (shift_ceil(width.max(1), i).max(1), shift_ceil(height.max(1), i).max(1));
        let pitch = w.next_multiple_of(bw);
        let (lw, lh) = logical(i);
        mips.push(MipLayout { width: lw, height: lh, pitch, padded_height: h, offset: 0, tail: None });
    }
    let mut offset = 0u64;
    for m in mips.iter_mut().rev() {
        m.offset = offset;
        offset += m.pitch as u64 * m.padded_height as u64 * (1u64 << elem_log2);
    }
    let xs = (0..bw).map(|x| x << elem_log2).collect();
    Layout { block_w: bw, block_h: 1, block_log2, slice_size: offset, mips, xs, ys: vec![0], hi: None, z: None }
}

/// GFX12 uses 128-byte row pitch for texture accesses and 256-byte row pitch
/// for mip and slice offsets. Like the guest, the smallest mip starts at zero.
pub fn gfx12_linear(elem_log2: u32, width: u32, height: u32, levels: u32) -> Layout {
    let logical = |level: u32| ((width >> level).max(1), (height >> level).max(1));
    let mut layout = linear(elem_log2, width, height, levels, &logical);
    let row_elements = 128 >> elem_log2;
    for (level, mip) in layout.mips.iter_mut().enumerate() {
        let padded_width = shift_ceil(width, level as u32);
        mip.pitch = padded_width.next_multiple_of(row_elements);
    }
    layout
}

/// One mip of a 96-bit (32_32_32) texture (`linear_96`).
impl Layout3d {
    fn slab_size(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.padded_height) * u64::from(self.block_d) * (1 << self.elem_log2)
    }

    pub fn size(&self) -> u64 {
        self.stride * u64::from(self.slabs)
    }

    pub fn offset(&self, x: u32, y: u32, z: u32) -> u64 {
        let pitch_blocks = u64::from((self.pitch / self.block_w).max(1));
        let block = u64::from(y / self.block_h) * pitch_blocks + u64::from(x / self.block_w);
        let inner = self.xs[x as usize] ^ self.ys[y as usize] ^ self.zs[z as usize];
        u64::from(z / self.block_d) * self.stride + self.base + (block << self.block_log2) + u64::from(inner)
    }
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
        let mut inner = self.xs[(x % self.block_w) as usize] ^ self.ys[(y % self.block_h) as usize] ^ self.block_xor(bx, by);
        if let Some(p) = &self.z {
            inner ^= field_offset(p, self.block_log2, 2, slice);
        }
        base + block + inner as u64
    }

    /// A group of adjacent elements whose X contributions differ only by
    /// the low bits of their byte offsets. Check the actual equation once
    /// per transfer, including host XOR modes and compressed blocks.
    pub(super) fn run_elements(&self, element: usize) -> usize {
        let mut n = self.xs.len();
        while n > 1 {
            if self.xs.chunks_exact(n).all(|group| group.iter().enumerate()
                .all(|(i, &x)| x ^ group[0] == (i * element) as u32))
            {
                return n;
            }
            n /= 2;
        }
        1
    }

    /// Visit byte runs in increasing logical X order. Neither a tail nor
    /// a short last block may round a copy out into another mip or padding.
    pub(super) fn row_runs(
        &self, mip: usize, slice: u32, y: u32, element: usize, run: usize,
        mut visit: impl FnMut(usize, usize, usize) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let m = &self.mips[mip];
        let base = slice as u64 * self.slice_size + m.offset;
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        let y = y + ty;
        let by = y / self.block_h;
        let pitch = (m.pitch / self.block_w).max(1) as u64;
        let z = self.z.as_ref().map_or(0, |p| field_offset(p, self.block_log2, 2, slice));
        let yterm = self.ys[(y % self.block_h) as usize] ^ z;
        let mut x = tx;
        while x < tx + m.width {
            let bx = x / self.block_w;
            let block = base + ((by as u64 * pitch + bx as u64) << self.block_log2);
            let term = yterm ^ self.block_xor(bx, by);
            let stop = (tx + m.width).min((bx + 1) * self.block_w);
            while x < stop {
                let i = (x % self.block_w) as usize;
                let group = i & !(run - 1);
                let first = (term ^ self.xs[group]) as usize;
                // When aligned, XOR with the low X bits is addition.
                // Otherwise Y, Z or the block XOR reordered this group.
                let (inner, n) = if first & (run * element - 1) == 0 {
                    (first + (i - group) * element, (run - (i - group)).min((stop - x) as usize))
                } else {
                    ((term ^ self.xs[i]) as usize, 1)
                };
                visit(block as usize + inner, (x - tx) as usize * element, n * element)?;
                x += n as u32;
            }
        }
        Ok(())
    }

    /// `offset` for elements `0..width` of row `y` (as `offset(mip, slice, x, y)` for each x),
    /// with the slice term once and the block XOR once per block.
    pub fn row_offsets(&self, mip: usize, slice: u32, y: u32, width: u32, out: &mut Vec<u64>) {
        out.clear();
        let m = &self.mips[mip];
        let base = slice as u64 * self.slice_size + m.offset;
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        let y = y + ty;
        let by = y / self.block_h;
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        let z = self.z.as_ref().map_or(0, |p| field_offset(p, self.block_log2, 2, slice));
        let yterm = self.ys[(y % self.block_h) as usize] ^ z;
        let mut cached = (u32::MAX, 0u64);
        for x in 0..width {
            let x = x + tx;
            let bx = x / self.block_w;
            if cached.0 != bx {
                let block = (by as u64 * pitch_blocks + bx as u64) << self.block_log2;
                cached = (bx, base + block + u64::from(yterm ^ self.block_xor(bx, by)));
            }
            out.push(cached.1 ^ u64::from(self.xs[(x % self.block_w) as usize]));
        }
    }

    /// Total bytes of `slices` array slices.
    pub fn size(&self, slices: u32) -> u64 {
        self.slice_size * slices.max(1) as u64
    }
}

#[cfg(test)]
mod row_tests {
    use super::*;

    #[test]
    fn row_offsets_match_offset() {
        for &(sw, elem, w, h, levels) in &[(27u32, 2u32, 300u32, 200u32, 5u32), (9, 3, 128, 128, 8), (24, 4, 64, 40, 1), (22, 0, 100, 33, 3), (6, 2, 70, 70, 4)] {
            let l = layout(sw, elem, w, h, levels, false, 4).unwrap();
            let mut row = Vec::new();
            for (mip, m) in l.mips.iter().enumerate() {
                for slice in [0u32, 1, 5] {
                    for y in (0..m.height).step_by(7) {
                        l.row_offsets(mip, slice, y, m.width, &mut row);
                        for x in 0..m.width {
                            assert_eq!(row[x as usize], l.offset(mip, slice, x, y), "sw {sw} mip {mip} slice {slice} ({x}, {y})");
                        }
                    }
                }
            }
        }
    }
}
