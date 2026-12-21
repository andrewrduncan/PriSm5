//! Attachment memory extents. These describe guest allocations separately
//! from the host CB/DB state that NATIVEC's draw path emits.

use super::{metadata::GuestMetadataTopology, surface};
use std::ops::Range;

#[derive(Clone, Copy, Debug)]
pub struct ColorRegs {
    pub base: u64,
    pub dcc_base: u64,
    pub info: u32,
    pub attrib: u32,
    pub attrib2: u32,
    pub attrib3: u32,
    pub view: u32,
    pub dcc_control: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DepthRegs {
    /// Programmed read and write base for each plane, in bytes.
    pub depth: [u64; 2],
    pub stencil: [u64; 2],
    pub htile_base: u64,
    pub z_info: u32,
    pub stencil_info: u32,
    pub size: u32,
    pub view: u32,
}

#[derive(Clone, Debug)]
pub struct AttachmentRanges {
    pub data: Vec<Range<u64>>,
    pub metadata: Option<Range<u64>>,
}

fn color_element_bytes(format: u32) -> Option<u32> {
    Some(match format {
        1 => 1,
        2 | 3 | 16..=19 => 2,
        4..=10 | 20 | 21 | 31 => 4,
        11 | 12 | 22 => 8,
        14 => 16,
        _ => return None,
    })
}

fn plane_range(
    base: u64, sw: u32, width: u32, height: u32, layers: u32, levels: u32, element_bytes: u32,
) -> Option<Range<u64>> {
    // Footprint geometry is independent of the pipe permutation. A zero
    // pipe/bank XOR base must be established before interpreting the bytes.
    let layout = surface::layout(sw, element_bytes.trailing_zeros(), width, height, levels, false, 0)?;
    if base == 0 || base % (1 << layout.block_log2) != 0 || layers == 0 {
        return None;
    }
    let end = base.checked_add(layout.size(layers))?;
    (end <= 1 << 48).then_some(base..end)
}

impl ColorRegs {
    /// Guest single-sampled 2D color, including arrays and mip chains. Tiled
    /// DCC is admitted here only for the qualified single-mip SW27 class.
    pub fn footprints(self, topology: Option<GuestMetadataTopology>) -> Result<AttachmentRanges, &'static str> {
        let element = color_element_bytes((self.info >> 2) & 31).ok_or("color format")?;
        let width = ((self.attrib2 >> 14) & 16383) + 1;
        let height = (self.attrib2 & 16383) + 1;
        let levels = (self.attrib2 >> 28) + 1;
        let layers = (self.attrib3 & 8191) + 1;
        let sw = (self.attrib3 >> 14) & 31;
        if (self.attrib3 >> 24) & 3 != 1 || self.attrib & (31 << 12) != 0
            || self.info & ((1 << 31) | (1 << 14) | (1 << 7)) != 0
            || (self.view & 8191) >= layers || ((self.view >> 13) & 8191) >= layers
            || ((self.view >> 26) & 15) >= levels
        {
            return Err("color sample, view or pitch layout");
        }
        let plane = plane_range(self.base, sw, width, height, layers, levels, element).ok_or("color plane range")?;
        let meta = if self.info & (1 << 28) != 0 {
            if levels != 1 || layers != 1 || sw != 27 || self.attrib3 & (1 << 13) != 0
                || self.dcc_control & (1 << 22) != 0 || (self.dcc_control >> 2) & 3 != 2
            {
                return Err("DCC color geometry");
            }
            let topo = topology.ok_or("DCC guest topology")?;
            let range = topo.dcc_r_x(width, height, element, self.attrib3 & (1 << 30) != 0)
                .and_then(|geometry| geometry.range(self.dcc_base, 1)).ok_or("DCC range")?;
            if overlaps(&plane, &range) {
                return Err("DCC overlaps color plane");
            }
            Some(range)
        } else if self.info & (1 << 13) != 0 {
            return Err("CMASK color geometry");
        } else {
            None
        };
        Ok(AttachmentRanges { data: vec![plane], metadata: meta })
    }
}

impl DepthRegs {
    /// Single-sampled depth and separate stencil planes. The view provides
    /// a conservative layer count for data through slice_max. For HTILE the
    /// caller supplies the actual allocation layer count and block size.
    pub fn footprints(self, htile: Option<(u32, u32)>) -> Result<AttachmentRanges, &'static str> {
        if self.z_info & (3 << 2 | 1 << 12) != 0 || self.stencil_info & (1 << 12) != 0 {
            return Err("depth samples or partial residency");
        }
        let width = (self.size & 16383) + 1;
        let height = ((self.size >> 16) & 16383) + 1;
        let start = self.view & 8191;
        let end = ((self.view >> 13) & 2047) | ((self.view >> 30) << 11);
        let layers = end + 1;
        let levels = ((self.z_info >> 16) & 15) + 1;
        if start > end || ((self.view >> 26) & 15) >= levels {
            return Err("depth view");
        }
        let mut data = Vec::new();
        let mut append_plane = |bases: [u64; 2], info: u32, element, levels| -> Result<(), &'static str> {
            let sw = (info >> 4) & 31;
            for (index, base) in bases.into_iter().enumerate() {
                if index > 0 && base == bases[0] {
                    continue;
                }
                let range = plane_range(base, sw, width, height, layers, levels, element).ok_or("depth or stencil plane range")?;
                if data.iter().any(|other| overlaps(other, &range)) {
                    return Err("depth or stencil plane overlap");
                }
                data.push(range);
            }
            Ok(())
        };
        match self.z_info & 3 {
            0 => {}
            1 => append_plane(self.depth, self.z_info, 2, levels)?,
            3 => append_plane(self.depth, self.z_info, 4, levels)?,
            _ => return Err("depth format"),
        }
        if self.stencil_info & 1 != 0 {
            append_plane(self.stencil, self.stencil_info, 1, levels)?;
        }
        let metadata = if self.z_info & (1 << 29) != 0 {
            let (block_log2, allocation_layers) = htile.ok_or("HTILE allocation geometry")?;
            if levels != 1 || allocation_layers < layers || self.z_info & 3 == 0 || (self.z_info >> 4) & 31 != 24 {
                return Err("HTILE depth geometry");
            }
            let range = super::metadata::htile_geometry(width, height, block_log2)
                .and_then(|geometry| geometry.range(self.htile_base, allocation_layers))
                .ok_or("HTILE range")?;
            if data.iter().any(|plane| overlaps(plane, &range)) {
                return Err("HTILE overlaps a data plane");
            }
            Some(range)
        } else {
            None
        };
        Ok(AttachmentRanges { data, metadata })
    }
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_rgba10_color_and_separate_depth_stencil_ranges() {
        let display = ColorRegs {
            base: 0x1000000, dcc_base: 0, info: 8 << 2, attrib: 0,
            attrib2: (3839 << 14) | 2159, attrib3: 1 << 24, view: 0, dcc_control: 0,
        };
        let result = display.footprints(None).unwrap();
        assert_eq!(result.data, [0x1000000..0x2fa4000]);
        assert_eq!(result.metadata, None);
        assert!(ColorRegs { info: display.info | (1 << 13), ..display }.footprints(None).is_err());
        let depth = DepthRegs {
            depth: [0x4000000; 2], stencil: [0x5000000; 2], htile_base: 0x6000000,
            z_info: (1 << 29) | (24 << 4) | 3, stencil_info: (24 << 4) | 1,
            size: (511 << 16) | 1023, view: 1 << 13,
        };
        assert!(depth.footprints(None).is_err());
        let result = depth.footprints(Some((12, 2))).unwrap();
        assert_eq!(result.data, [0x4000000..0x4400000, 0x5000000..0x5100000]);
        assert_eq!(result.metadata, Some(0x6000000..0x6010000));
        assert!(DepthRegs { htile_base: 0x5000000, ..depth }.footprints(Some((12, 2))).is_err());
    }
}
