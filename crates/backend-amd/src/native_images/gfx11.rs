//! Bounds on memory touched by a GFX11/GFX11.5 image descriptor that uses
//! the guest address directly. Geometry follows Mesa AddrLib Gfx11Lib.

use super::GuestTexture;
use std::ops::Range;

impl GuestTexture {
    /// Entire host-visible data extent, conservatively rounding each mip to
    /// full blocks rather than sharing mip-tail blocks. Plain 2D linear
    /// descriptors may use a custom pitch; sparse, DCC and MSAA need their
    /// own complete bounds. The caller still validates VM coverage under
    /// guest mapping exclusion and establishes producer/consumer ordering.
    pub fn gfx11_data_range(self) -> Result<Range<u64>, &'static str> {
        let [_, _, _, w3, w4, w5, w6, w7] = self.words;
        if w5 & (1 << 26 | 1 << 23 | 15) != 0 || w6 & 0x0030_7fff != 0 || w7 != 0 {
            return Err("gfx11 image has sparse, auxiliary or overridden layout");
        }
        let (kind, sw) = (w3 >> 28, (w3 >> 20) & 31);
        let (base_mip, end_mip, levels) = ((w3 >> 12) & 15, (w3 >> 16) & 15, ((w5 >> 4) & 15) + 1);
        if base_mip > end_mip || end_mip >= levels {
            return Err("gfx11 image mip range");
        }
        if !matches!(self.format(), 1..=71 | 75..=77 | 128..=130 | 169..=182) {
            return Err("gfx11 image format");
        }
        let format = rdna::format::gfx10(self.format()).ok_or("gfx11 image format")?;
        let byte = format.bytes();
        if !byte.is_power_of_two() || byte > 16 {
            return Err("gfx11 image element size");
        }
        let (width, height) = self.dimensions();
        let (depth, first_layer) = ((w4 & 8191) + 1, (w4 >> 16) & 8191);
        let (slices, is_volume) = match kind {
            8 | 9 if w4 & 0xffff_c000 == 0 => (1, false),
            10 if first_layer == 0 && w4 & !8191 == 0 && !format.block => (depth, true),
            11 if first_layer == 0 && w4 & !8191 == 0 => (depth * 6, false),
            12 | 13 if first_layer < depth && w4 & !0x1fff_1fff == 0 => (depth, false),
            _ => return Err("gfx11 image dimension or array geometry"),
        };
        let valid_swizzle = match kind {
            8 | 12 => height == 1 && !format.block && matches!(sw, 0 | 24 | 27),
            10 => matches!(sw, 0 | 5 | 9 | 17 | 21 | 24..=29 | 31),
            _ => matches!(sw, 0 | 2 | 6 | 10 | 18 | 22 | 24 | 26..=28 | 30 | 31),
        };
        if !valid_swizzle || (matches!(sw, 24 | 28) && (format.block || byte > 8)) {
            return Err("gfx11 image resource/swizzle class");
        }

        // GFX11's supported swizzle encodings and block dimensions. R/Z
        // volumes remain thin; standard and display swizzles use thick blocks.
        let block_log2 = match sw {
            0 | 2 => 8,
            5 | 6 | 21 | 22 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            28..=31 => 18,
            _ => return Err("gfx11 image swizzle"),
        };
        let element_log2 = byte.trailing_zeros() as usize;
        let (bw, bh, bd) = if sw == 0 {
            (256 / byte, 1, 1)
        } else if is_volume && !matches!(sw, 24 | 27 | 28 | 31) {
            const BLOCK_4K: [(u32, u32, u32); 5] = [(4,4,4),(3,4,4),(3,4,3),(3,3,3),(2,3,3)];
            const BLOCK_64K: [(u32, u32, u32); 5] = [(6,5,5),(5,5,5),(5,5,4),(5,4,4),(4,4,4)];
            const BLOCK_256K: [(u32, u32, u32); 5] = [(6,6,6),(5,6,6),(5,6,5),(5,5,5),(4,5,5)];
            let (x, y, z) = match block_log2 {
                12 => BLOCK_4K[element_log2],
                16 => BLOCK_64K[element_log2],
                18 => BLOCK_256K[element_log2],
                _ => return Err("gfx11 volume swizzle"),
            };
            (1 << x, 1 << y, 1 << z)
        } else {
            let bits = block_log2 - byte.trailing_zeros();
            (1 << bits.div_ceil(2), 1 << (bits / 2), 1)
        };

        let custom_pitch = if matches!(kind, 8 | 9) && w4 != 0 {
            let pitch = (w4 & 16383) + 1;
            if sw != 0 || levels != 1 || format.block || pitch < width || (pitch * byte) % 256 != 0 {
                return Err("gfx11 image custom pitch");
            }
            Some(pitch)
        } else {
            None
        };
        let alignment = 1u64 << block_log2;
        let base = self.base();
        if base == 0 || base % alignment != 0 {
            return Err("gfx11 image base or tile XOR");
        }
        let texels_per_element = if format.block { 4 } else { 1 };
        let width = width.div_ceil(texels_per_element);
        let height = height.div_ceil(texels_per_element);
        let mut slice_bytes = 0;
        for mip in 0..levels {
            let mip_pitch = custom_pitch.unwrap_or_else(|| width.div_ceil(1 << mip).next_multiple_of(bw));
            let mip_height = height.div_ceil(1 << mip).next_multiple_of(bh);
            slice_bytes += u64::from(mip_pitch) * u64::from(mip_height) * u64::from(byte);
        }
        // GFX11 thick mips share an aligned slab; upper bound with the full
        // rounded level-0 depth at every level, including linear 3D.
        let end = slice_bytes.checked_mul(u64::from(slices.next_multiple_of(bd)))
            .and_then(|size| base.checked_add(size))
            .filter(|&end| end <= 1 << 48).ok_or("gfx11 image range overflow")?;
        Ok(base..end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_range_accounts_for_host_array_bounds_and_custom_pitch() {
        let base = 0x3000_0000;
        let words = [base >> 8, 0xc1600000, 0x0005c00b, 0xd0a21204, 0x10001, 0x20, 0, 0];
        assert_eq!(GuestTexture::decode(words).gfx11_data_range().unwrap(), 0x30000000..0x30060000);

        let mut words = [base >> 8, 0xc1600000, 0x0005c00b, 0x90000204, 127, 0, 0, 0];
        assert_eq!(GuestTexture::decode(words).gfx11_data_range().unwrap(), 0x30000000..0x30003000);
        words[4] += 1;
        assert!(GuestTexture::decode(words).gfx11_data_range().is_err());
        words[4] = 127;
        words[6] = 1 << 21;
        assert!(GuestTexture::decode(words).gfx11_data_range().is_err());
    }
}
