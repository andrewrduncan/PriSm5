//! gfx10 surface layouts: block dimensions, mip chains (mip tail first, mip
//! 0 last), and element addresses from the swizzle patterns.
//!
//! Copied from runtime's 2D layout implementation, based on Mesa addrlib
//! (MIT; docs/PROVENANCE.md), for uncompressed thin gfx10 surfaces.

use super::swizzle_tables as t;

/// log2 of the GPU's pipe count (GB_ADDR_CONFIG.NUM_PIPES), used by the
/// XOR swizzle modes. Not known for the PS5 yet (`DS_GPU_PIPES_LOG2`).
pub fn pipes_log2() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("DS_GPU_PIPES_LOG2")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .min(6)
    })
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
    let index = if is_xor(sw) {
        pipes_log2() * 5 + elem_log2
    } else {
        elem_log2
    } as usize;
    assemble_pattern(table.get(index)?)
}

fn assemble_pattern(info: &[u16; 5]) -> Option<[u64; 20]> {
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
    /// Number of addressing elements per texel (three for linear RGB32).
    x_scale: u32,
    block_d: u32,
    z_offsets: Vec<u32>,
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

/// Uncompressed 2D surface layout. Mips use ceil-shifted padded sizes and
/// floor-shifted logical sizes.
pub fn layout(sw: u32, elem_log2: u32, width: u32, height: u32, levels: u32) -> Option<Layout> {
    let (width, height) = (width.max(1), height.max(1));
    let logical = |i: u32| ((width >> i).max(1), (height >> i).max(1));
    let block_log2 = block_log2(sw)?;
    if sw == 0 {
        return Some(linear(elem_log2, width, height, levels));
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
            let (w, h) = (
                shift_ceil(width.max(1), i).max(1),
                shift_ceil(height.max(1), i).max(1),
            );
            let (pitch, ph) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            let (lw, lh) = logical(i);
            chain.push(MipLayout {
                width: lw,
                height: lh,
                pitch,
                padded_height: ph,
                offset,
                tail: None,
            });
            offset += pitch as u64 * ph as u64 * (1u64 << elem_log2);
        }
        chain.reverse();
        mips = chain;
        slice_size = offset;
    } else if levels > 1 {
        // Mip tail: blocks of half the width (thin), the last mips stored at
        // fixed offsets inside one block at the start of the slice.
        let (tail_w, tail_h) = (bw >> 1, bh);
        let max_in_tail = if block_log2 <= 11 {
            1 + (1 << block_log2.saturating_sub(9))
        } else {
            block_log2 - 4
        };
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
            mips.push(MipLayout {
                width: lw,
                height: lh,
                pitch,
                padded_height: ph,
                offset: 0,
                tail: None,
            });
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
            let mut mx = ((mip_off >> 9) & 1)
                | ((mip_off >> 10) & 2)
                | ((mip_off >> 11) & 4)
                | ((mip_off >> 12) & 8)
                | ((mip_off >> 13) & 16)
                | ((mip_off >> 14) & 32);
            let mut my = ((mip_off >> 8) & 1)
                | ((mip_off >> 9) & 2)
                | ((mip_off >> 10) & 4)
                | ((mip_off >> 11) & 8)
                | ((mip_off >> 12) & 16)
                | ((mip_off >> 13) & 32);
            if block_log2 & 1 != 0 {
                std::mem::swap(&mut mx, &mut my);
                if elem_log2 & 1 != 0 {
                    my = (my << 1) | (mx & 1);
                    mx >>= 1;
                }
            }
            let (ew, eh) = b256[elem_log2.min(4) as usize];
            let (lw, lh) = logical(i);
            mips.push(MipLayout {
                width: lw,
                height: lh,
                pitch,
                padded_height: ph,
                offset: 0,
                tail: Some((mx * ew, my * eh)),
            });
            pitch = (pitch >> 1).max(ew);
            ph = (ph >> 1).max(eh);
        }
    } else {
        let pitch = width.max(1).next_multiple_of(bw);
        let ph = height.max(1).next_multiple_of(bh);
        slice_size = pitch as u64 * ph as u64 * (1u64 << elem_log2);
        mips.push(MipLayout {
            width,
            height,
            pitch,
            padded_height: ph,
            offset: 0,
            tail: None,
        });
    }
    let xs = (0..bw)
        .map(|x| field_offset(&p, block_log2, 0, x))
        .collect();
    let ys = (0..bh)
        .map(|y| field_offset(&p, block_log2, 1, y))
        .collect();
    let hi = p
        .iter()
        .take(block_log2 as usize)
        .any(|&b| (b & 0xFFFF) as u32 >= bw || ((b >> 16) & 0xFFFF) as u32 >= bh)
        .then_some(p);
    Some(Layout {
        block_w: bw,
        x_scale: 1,
        block_d: 1,
        z_offsets: Vec::new(),
        block_h: bh,
        block_log2,
        slice_size,
        mips,
        xs,
        ys,
        hi,
    })
}

/// One mip of a thick, standard SW_64KB_S volume. The 1 KiB block
/// dimensions grow by four on each axis to produce the 64 KiB block.
pub fn standard_volume(elem_log2: u32, width: u32, height: u32) -> Option<Layout> {
    const BLOCK_1K: [(u32, u32, u32); 5] =
        [(16, 8, 8), (8, 8, 8), (8, 8, 4), (8, 4, 4), (4, 4, 4)];
    let (w, h, d) = *BLOCK_1K.get(elem_log2 as usize)?;
    let (bw, bh, bd) = (w * 4, h * 4, d * 4);
    let p = assemble_pattern(t::GFX10_SW_64K_S3_PATINFO.get(elem_log2 as usize)?)?;
    let pitch = width.next_multiple_of(bw);
    let padded_height = height.next_multiple_of(bh);
    Some(Layout {
        block_w: bw,
        block_h: bh,
        block_d: bd,
        block_log2: 16,
        x_scale: 1,
        slice_size: u64::from(pitch) * u64::from(padded_height) * (1 << elem_log2),
        mips: vec![MipLayout { width, height, pitch, padded_height, offset: 0, tail: None }],
        xs: (0..bw).map(|x| field_offset(&p, 16, 0, x)).collect(),
        ys: (0..bh).map(|y| field_offset(&p, 16, 1, y)).collect(),
        z_offsets: (0..bd).map(|z| field_offset(&p, 16, 2, z)).collect(),
        hi: None,
    })
}

/// SW_LINEAR (gfx10 addrlib, `Gfx10Lib::HwlComputeSurfaceInfoLinear`): rows of a mip one after
/// another, each row's pitch aligned to 256 bytes, no height padding; the mips follow each other
/// from the smallest up (mip 0 last, as Kyty's linear layout has it too), and the array slices
/// each whole chain. Expressed as blocks of one 256-byte row piece (`block_w` elements by 1), so
/// the tiled paths read it unchanged. (Until 2026-12-11 mip 0 came first.)
fn linear(elem_log2: u32, width: u32, height: u32, levels: u32) -> Layout {
    let block_log2 = 8;
    let bw = 1u32 << (block_log2 - elem_log2.min(block_log2));
    let mut mips = Vec::new();
    for i in 0..levels.max(1) {
        let (w, h) = (
            shift_ceil(width.max(1), i).max(1),
            shift_ceil(height.max(1), i).max(1),
        );
        let pitch = w.next_multiple_of(bw);
        let (lw, lh) = ((width >> i).max(1), (height >> i).max(1));
        mips.push(MipLayout {
            width: lw,
            height: lh,
            pitch,
            padded_height: h,
            offset: 0,
            tail: None,
        });
    }
    let mut offset = 0u64;
    for m in mips.iter_mut().rev() {
        m.offset = offset;
        offset += m.pitch as u64 * m.padded_height as u64 * (1u64 << elem_log2);
    }
    let xs = (0..bw).map(|x| x << elem_log2).collect();
    Layout {
        block_w: bw,
        x_scale: 1,
        block_d: 1,
        z_offsets: Vec::new(),
        block_h: 1,
        block_log2,
        slice_size: offset,
        mips,
        xs,
        ys: vec![0],
        hi: None,
    }
}

/// A 96-bit texel is laid out as three consecutive dwords in a linear
/// surface. Each mip's pitch is based on the ceil-shifted dword width.
pub fn linear_96(width: u32, height: u32, levels: u32) -> Layout {
    let mut layout = linear(2, width * 3, height, levels);
    layout.x_scale = 3;
    for (level, mip) in layout.mips.iter_mut().enumerate() {
        mip.width = (width >> level).max(1);
    }
    layout
}

impl Layout {
    pub fn padded_slices(&self, slices: u32) -> u32 {
        slices.next_multiple_of(self.block_d)
    }

    pub fn thick(&self) -> bool {
        self.block_d > 1
    }

    /// Separable offsets for a single mip. Computing the coordinate XOR
    /// once per row or column avoids recomputing the pipe swizzle per texel.
    pub fn plane_offsets(&self, mip: usize, slice: u32) -> PlaneOffsets {
        let m = &self.mips[mip];
        let base = u64::from(slice / self.block_d * self.block_d) * self.slice_size + m.offset;
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        let pitch = u64::from((m.pitch / self.block_w).max(1));
        let z = self.z_offsets.get((slice % self.block_d) as usize).copied().unwrap_or(0);
        let axis = |coord: u32, field, block_width: u32, table: &[u32]| {
            let block = coord / block_width;
            let xor = self.hi.as_ref().map_or(0, |p| {
                field_offset(p, self.block_log2, field, block * block_width)
            }) ^ table[(coord % block_width) as usize];
            (block, xor)
        };
        let columns = (0..m.width).map(|x| {
            let (block, xor) = axis(x * self.x_scale + tx, 0, self.block_w, &self.xs);
            (u64::from(block) << self.block_log2, xor)
        }).collect();
        let rows = (0..m.height).map(|y| {
            let (block, xor) = axis(y + ty, 1, self.block_h, &self.ys);
            (base + ((u64::from(block) * pitch) << self.block_log2), xor ^ z)
        }).collect();
        PlaneOffsets { columns, rows }
    }

    /// Scalar address oracle for the staged transfer path.
    #[cfg(test)]
    pub fn offset(&self, mip: usize, slice: u32, x: u32, y: u32) -> u64 {
        let m = &self.mips[mip];
        let base = u64::from(slice / self.block_d * self.block_d) * self.slice_size + m.offset;
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        let (x, y) = (x * self.x_scale + tx, y + ty);
        let (bx, by) = (x / self.block_w, y / self.block_h);
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        let block = (by as u64 * pitch_blocks + bx as u64) << self.block_log2;
        let high = self.hi.as_ref().map_or(0, |p| {
            field_offset(p, self.block_log2, 0, bx * self.block_w)
                ^ field_offset(p, self.block_log2, 1, by * self.block_h)
        });
        let inner = self.xs[(x % self.block_w) as usize]
            ^ self.ys[(y % self.block_h) as usize]
            ^ high
            ^ self.z_offsets.get((slice % self.block_d) as usize).copied().unwrap_or(0);
        base + block + inner as u64
    }

}

pub struct PlaneOffsets {
    columns: Vec<(u64, u32)>,
    rows: Vec<(u64, u32)>,
}

impl PlaneOffsets {
    #[cfg(target_os = "macos")]
    pub fn upload_table(&self, plane_base: u64) -> Vec<[u64; 2]> {
        self.columns.iter().map(|&(block, xor)| [block, u64::from(xor)])
            .chain(self.rows.iter().map(|&(block, xor)| [block - plane_base, u64::from(xor)]))
            .collect()
    }

    pub fn row(&self, y: usize) -> impl Iterator<Item = usize> + '_ {
        let (row, row_xor) = self.rows[y];
        self.columns.iter().map(move |&(column, column_xor)| {
            (row + column + u64::from(row_xor ^ column_xor)) as usize
        })
    }
}

pub fn swizzle_name(sw: u32) -> &'static str {
    [
        "SW_LINEAR",
        "SW_256B_S",
        "SW_256B_D",
        "SW_256B_R",
        "SW_4KB_Z",
        "SW_4KB_S",
        "SW_4KB_D",
        "SW_4KB_R",
        "SW_64KB_Z",
        "SW_64KB_S",
        "SW_64KB_D",
        "SW_64KB_R",
        "reserved",
        "reserved",
        "reserved",
        "reserved",
        "SW_64KB_Z_T",
        "SW_64KB_S_T",
        "SW_64KB_D_T",
        "SW_64KB_R_T",
        "SW_4KB_Z_X",
        "SW_4KB_S_X",
        "SW_4KB_D_X",
        "SW_4KB_R_X",
        "SW_64KB_Z_X",
        "SW_64KB_S_X",
        "SW_64KB_D_X",
        "SW_64KB_R_X",
        "SW_VAR_Z_X",
        "SW_VAR_S_X",
        "SW_VAR_D_X",
        "SW_VAR_R_X",
    ]
    .get(sw as usize)
    .copied()
    .unwrap_or("unknown")
}
