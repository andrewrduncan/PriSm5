//! Guest auxiliary surface bounds. A range alone supplies no host descriptor
//! or information about the encoding of the bytes inside it.

use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetadataGeometry {
    pub block_width: u32,
    pub block_height: u32,
    pub block_bytes: u64,
    pub slice_bytes: u64,
}

impl MetadataGeometry {
    fn new(width: u32, height: u32, block_log2: u32, pixels_per_byte_log2: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let pixels_log2 = block_log2 + pixels_per_byte_log2;
        let block_width = 1u32.checked_shl(pixels_log2.div_ceil(2))?;
        let block_height = 1u32.checked_shl(pixels_log2 / 2)?;
        let block_bytes = 1u64.checked_shl(block_log2)?;
        let slice_bytes = u64::from(width.div_ceil(block_width))
            .checked_mul(u64::from(height.div_ceil(block_height)))?
            .checked_mul(block_bytes)?;
        Some(Self { block_width, block_height, block_bytes, slice_bytes })
    }

    pub fn range(self, base: u64, slices: u32) -> Option<Range<u64>> {
        if slices == 0 || base == 0 || base % self.block_bytes != 0 {
            return None;
        }
        let end = base.checked_add(self.slice_bytes.checked_mul(u64::from(slices))?)?;
        (end <= 1 << 48).then_some(base..end)
    }
}

/// Non-RB+ GFX10 address configuration, from independently known guest
/// settings. Host GB_ADDR_CONFIG must not be substituted.
#[derive(Clone, Copy, Debug)]
pub struct GuestMetadataTopology {
    pipes_log2: u32,
    interleave_log2: u32,
}

impl GuestMetadataTopology {
    pub fn non_rb_plus(addr_config: u32) -> Option<Self> {
        let pipes_log2 = addr_config & 7;
        let interleave_log2 = 8 + ((addr_config >> 3) & 7);
        (pipes_log2 <= 6 && interleave_log2 <= 11).then_some(Self { pipes_log2, interleave_log2 })
    }

    /// Tiled SW_64K_R_X color, one mip and sample, with 256-byte compression blocks.
    /// Derived from Mesa AddrLib Gfx10Lib::GetMetaBlkSize and HwlComputeDccInfo.
    pub fn dcc_r_x(self, width: u32, height: u32, element_bytes: u32, pipe_aligned: bool) -> Option<MetadataGeometry> {
        if !element_bytes.is_power_of_two() || element_bytes > 16 {
            return None;
        }
        let pixels_per_byte_log2 = 8 - element_bytes.trailing_zeros();
        let min_pipe = self.pipes_log2 + self.interleave_log2;
        let log2 = if !pipe_aligned {
            12
        } else if self.pipes_log2 < 4 {
            min_pipe.max(12)
        } else {
            let overlap = self.pipes_log2.saturating_sub(pixels_per_byte_log2);
            (6 + overlap + self.pipes_log2).max(min_pipe)
        };
        MetadataGeometry::new(width, height, log2, pixels_per_byte_log2)
    }
}

/// An exact guest HTILE footprint uses a qualified metadata block size
/// from AddrLib for the corresponding single-sample, single-mip depth layout.
/// There are four metadata bytes per 8x8 region.
pub fn htile_geometry(width: u32, height: u32, block_log2: u32) -> Option<MetadataGeometry> {
    if !(12..=47).contains(&block_log2) {
        return None;
    }
    MetadataGeometry::new(width, height, block_log2, 4)
}

/// A conservative bound for an aligned, single-sample guest HTILE allocation
/// when only the view is known. Use for overlap rejection, never for GPU writes.
pub fn htile_overlap_bound(base: u64, width: u32, height: u32) -> Option<Range<u64>> {
    if base == 0 || base >= 1 << 48 || base % 4096 != 0 {
        return None;
    }
    let bound = (12..=base.trailing_zeros())
        .filter_map(|log2| htile_geometry(width, height, log2))
        .map(|geometry| geometry.slice_bytes)
        .max()?
        .checked_mul(1 << 13)?;
    let end = base.checked_add(bound)?;
    (end <= 1 << 48).then_some(base..end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_geometry_checks_alignment_and_allocation_layers() {
        let topo = GuestMetadataTopology::non_rb_plus(4).unwrap();
        let dcc = topo.dcc_r_x(3840, 2160, 8, true).unwrap();
        assert_eq!((dcc.block_width, dcc.block_height, dcc.slice_bytes), (512, 256, 0x48000));
        assert_eq!(dcc.range(0x40000, 2), Some(0x40000..0xd0000));
        assert_eq!(dcc.range(0x40100, 1), None);
        let htile = htile_geometry(1920, 1080, 12).unwrap();
        assert_eq!((htile.block_width, htile.block_height, htile.slice_bytes), (256, 256, 0x28000));
        assert_eq!(htile_overlap_bound(0x40100, 1920, 1080), None);
        let bound = htile_overlap_bound(0x40000, 1920, 1080).unwrap();
        assert!(bound.end >= htile.range(0x40000, 8192).unwrap().end);
    }
}
