use crate::device::GfxLevel;

/// Relocate a GFX10 sampler's border-color entry when it uses the programmable
/// table. The caller owns the host table and its queue lifetime.
pub fn descriptor(gfx: GfxLevel, guest: [u32; 4], host_border_entry: Option<u16>) -> Option<[u32; 4]> {
    // Built-in borders occupy types 0..=2. Type 3 uses the programmed table.
    let border = guest[3] >> 30;
    let host_index = if border == 3 {
        u32::from(host_border_entry.filter(|&index| index < 4096)?)
    } else {
        0
    };
    // Guest PRT filtering has no backing in the standalone image path.
    if guest[2] & (1 << 30) != 0 {
        return None;
    }
    let mut host = [guest[0], guest[1], guest[2] & !(1 << 28), (border << 30) | (host_index << 18)];
    match gfx {
        GfxLevel::Gfx11 | GfxLevel::Gfx11_5 => {}
        GfxLevel::Gfx12 => {
            let max_lod = (guest[1] >> 12) & 4095;
            let perf_mip = (guest[1] >> 24) & 15;
            host[1] = (guest[1] & 4095) | (max_lod << 13) | (guest[1] & 0xf000_0000);
            host[2] |= (perf_mip & 3) << 30;
            host[3] |= perf_mip >> 2;
        }
        _ => return None,
    }
    Some(host)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_moves_border_pointer_and_gfx12_lod_fields() {
        let sampler = [0, 0x9d32_1103, 0, 0xc000_002b];
        assert_eq!(descriptor(GfxLevel::Gfx11_5, sampler, None), None);
        assert_eq!(descriptor(GfxLevel::Gfx11_5, sampler, Some(0x58)).unwrap()[3], 0xc160_0000);
        let gfx12 = descriptor(GfxLevel::Gfx12, sampler, Some(0x58)).unwrap();
        assert_eq!(gfx12[1], 0x9064_2103);
        assert_eq!(gfx12[2], 1 << 30);
        assert_eq!(gfx12[3], 0xc160_0003);
    }
}
