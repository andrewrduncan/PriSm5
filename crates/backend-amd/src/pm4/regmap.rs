//! Guest gfx10.3 -> host register map for the graphics re-emitter (DESIGN.md §9.2).
//!
//! The table comes from Mesa's register databases (tools/native-graphics/gen_regmap.py): every
//! guest context, SH and UCONFIG register is a plain copy, a move to another host offset, a
//! conversion (field layout differs, handled by a converter here), or dropped (no host register).
//! A guest register the table does not know is an error, never a silent copy.

mod gfx115;
mod gfx12;

/// What the re-emitter does with one guest register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    /// Same offset and field layout on the host.
    Copy,
    /// Same field layout at another host offset.
    Moved(u32),
    /// The host register at `host` lays its fields out differently: each `(guest bit, host bit,
    /// width)` run moves; guest fields the host lacks are the `lost` bits (host-only fields are zero).
    Fields { host: u32, moves: &'static [(u8, u8, u8)], lost: u32 },
    /// No host register.
    Drop,
}

/// The map entry for the guest register at byte address `addr`, if the table knows it.
pub fn lookup(addr: u32) -> Option<Map> {
    lookup_table(gfx115::MAP, addr)
}

/// Mechanical GFX12 field mapping. The caller must supply the semantic
/// conversions for changed scissor, NGG and render-target fields.
pub fn lookup_gfx12(addr: u32) -> Option<Map> {
    lookup_table(gfx12::MAP, addr)
}

/// The GFX11.5 table: every known guest register and its mapping.
pub fn table() -> &'static [(u32, Map)] {
    gfx115::MAP
}

fn lookup_table(table: &[(u32, Map)], addr: u32) -> Option<Map> {
    table.binary_search_by_key(&addr, |&(a, _)| a).ok().map(|i| table[i].1)
}

enum SemanticOverride {
    ShaderStages,
    GeControl,
}

fn semantic_override(addr: u32) -> Option<SemanticOverride> {
    match addr {
        0x28b54 => Some(SemanticOverride::ShaderStages),
        0x3096c => Some(SemanticOverride::GeControl),
        _ => None,
    }
}

/// The legacy converter writes these registers unchanged and loses no fields.
pub(super) fn plain_copy_addresses() -> impl Iterator<Item = u32> {
    gfx115::MAP.iter().filter_map(|&(addr, map)| {
        (map == Map::Copy && semantic_override(addr).is_none()).then_some(addr)
    })
}

/// The host register write for guest register `addr` = `value`: `Ok(None)` when it is dropped;
/// `Err` for a register the table does not know. Lost bits (guest fields the host register lacks)
/// are returned with the write so the caller can count or refuse them.
pub fn convert(addr: u32, value: u32) -> Result<Option<Write>, Unknown> {
    let w = fields(addr, value)?;
    Ok(match semantic_override(addr) {
        // VGT_SHADER_STAGES_EN: a guest NGG pipeline without GS (PRIMGEN_EN, ES_EN and GS_EN 0) runs
        // its vertex shader as the host's real ES; gfx11 wants MAX_PRIMGRP_IN_WAVE 2 (as RADV sets).
        // DeS draw 8917: guest 0x02002000 -> host 0x02012010 (run byte-exact, 38410313).
        Some(SemanticOverride::ShaderStages) => w.map(|mut w| {
            let primgen = w.value & (1 << 13) != 0;
            if primgen && w.value & (3 << 3 | 1 << 5) == 0 {
                w.value |= 2 << 3;
            }
            if w.value & (15 << 15) == 0 {
                w.value |= 2 << 15;
            }
            w
        }),
        // GE_CNTL: gfx11 keeps the subgroup sizes and the EOI break in bits 0..19 under new names
        // (PRIMS/VERTS_PER_SUBGRP) and adds PRIM_GRP_SIZE (bits 21..29), 252 for NGG as RADV sets.
        // DeS: guest 0x8040 -> host 0x1f808040.
        Some(SemanticOverride::GeControl) => Some(Write { addr, value: (value & 0xf_ffff) | 252 << 21, lost: value & !0xf_ffff }),
        None => w,
    })
}

/// The table's conversion of one guest register, before the semantic overrides of `convert`.
fn fields(addr: u32, value: u32) -> Result<Option<Write>, Unknown> {
    map_fields(lookup(addr), addr, value)
}

/// Mechanical GFX12 field conversion, with the lost bits returned to the
/// semantic re-emitter. No GFX11-specific overrides are applied here.
pub fn fields_gfx12(addr: u32, value: u32) -> Result<Option<Write>, Unknown> {
    map_fields(lookup_gfx12(addr), addr, value)
}

fn map_fields(entry: Option<Map>, addr: u32, value: u32) -> Result<Option<Write>, Unknown> {
    Ok(match entry.ok_or(Unknown(addr))? {
        Map::Copy => Some(Write { addr, value, lost: 0 }),
        Map::Moved(host) => Some(Write { addr: host, value, lost: 0 }),
        Map::Fields { host, moves, lost } => {
            let mut v = 0;
            for &(g, h, w) in moves {
                let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
                v |= ((value >> g) & mask) << h;
            }
            Some(Write { addr: host, value: v, lost: value & lost })
        }
        Map::Drop => None,
    })
}

/// One host register write produced from a guest register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub addr: u32,
    pub value: u32,
    /// Bits of the guest value in fields the host register lacks.
    pub lost: u32,
}

/// A guest register address the map does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unknown(pub u32);

/// Table size by kind (copy, moved, convert, drop): for status lines.
pub fn summary() -> [usize; 4] {
    let mut n = [0; 4];
    for (_, m) in gfx115::MAP {
        n[match m { Map::Copy => 0, Map::Moved(_) => 1, Map::Fields { .. } => 2, Map::Drop => 3 }] += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_sorted_and_known_entries() {
        assert!(gfx115::MAP.windows(2).all(|w| w[0].0 < w[1].0));
        // CB_COLOR0_INFO: gfx11 moved FORMAT from bits 2..6 to 0..4 and dropped ENDIAN/compression.
        let w = convert(0x28c70, 0x0c << 2 | 7 << 8 | 1 << 17).unwrap().unwrap();
        assert_eq!(w, Write { addr: 0x28c70, value: 0x0c | 7 << 8 | 1 << 17, lost: 0 });
        assert_eq!(convert(0x28c70, 1 << 14).unwrap().unwrap().lost, 1 << 14); // COMPRESSION
        assert_eq!(convert(0xb120, 5), Ok(None));
        // Draw 8917's NGG state, guest -> host as run byte-exact.
        assert_eq!(convert(0x28b54, 0x02002000).unwrap().unwrap(), Write { addr: 0x28b54, value: 0x02012010, lost: 0 });
        assert_eq!(convert(0x3096c, 0x8040).unwrap().unwrap(), Write { addr: 0x3096c, value: 0x1f808040, lost: 0 });
        assert_eq!(convert(0x287fc, 0x40).unwrap().unwrap().value, 0x40);
        assert_eq!(convert(0x28a44, 0x10020040), Ok(None)); // VGT_GS_ONCHIP_CNTL: host takes GE_MAX_OUTPUT_PER_SUBGROUP
        assert_eq!(convert(0x1234, 5), Err(Unknown(0x1234)));
        assert_eq!(lookup(0xb120), Some(Map::Drop)); // SPI_SHADER_PGM_LO_VS: gfx11 has no VS stage
        assert_eq!(lookup(0x1234), None);
    }
}
