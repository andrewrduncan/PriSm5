//! BC7 (BPTC unorm) blocks into RGBA8, for linear shadows of BC7 textures the host cannot
//! sample in the guest's layout. A port of Mesa's `fetch_rgba_unorm_from_block`
//! (src/util/format/texcompress_bptc_tmp.h, MIT): the same mode table, partition tables,
//! anchors and interpolation, decoding a whole block at once.

/// (subsets, partition bits, rotation bits, index selection bit, colour bits, alpha bits,
/// endpoint p-bits, shared p-bits, index bits, secondary index bits)
struct Mode(u32, u32, bool, bool, u32, u32, bool, bool, u32, u32);

const MODES: [Mode; 8] = [
    Mode(3, 4, false, false, 4, 0, true, false, 3, 0),
    Mode(2, 6, false, false, 6, 0, false, true, 3, 0),
    Mode(3, 6, false, false, 5, 0, false, false, 2, 0),
    Mode(2, 6, false, false, 7, 0, true, false, 2, 0),
    Mode(1, 0, true, true, 5, 6, false, false, 2, 3),
    Mode(1, 0, true, false, 7, 8, false, false, 2, 2),
    Mode(1, 0, false, false, 7, 7, true, false, 4, 0),
    Mode(2, 6, false, false, 5, 5, true, false, 2, 0),
];

/// Two-subset partitions, 2 bits a texel.
pub(super) const PARTITION2: [u32; 64] = [
    0x50505050, 0x40404040, 0x54545454, 0x54505040, 0x50404000, 0x55545450, 0x55545040, 0x54504000,
    0x50400000, 0x55555450, 0x55544000, 0x54400000, 0x55555440, 0x55550000, 0x55555500, 0x55000000,
    0x55150100, 0x00004054, 0x15010000, 0x00405054, 0x00004050, 0x15050100, 0x05010000, 0x40505054,
    0x00404050, 0x05010100, 0x14141414, 0x05141450, 0x01155440, 0x00555500, 0x15014054, 0x05414150,
    0x44444444, 0x55005500, 0x11441144, 0x05055050, 0x05500550, 0x11114444, 0x41144114, 0x44111144,
    0x15055054, 0x01055040, 0x05041050, 0x05455150, 0x14414114, 0x50050550, 0x41411414, 0x00141400,
    0x00041504, 0x00105410, 0x10541000, 0x04150400, 0x50410514, 0x41051450, 0x05415014, 0x14054150,
    0x41050514, 0x41505014, 0x40011554, 0x54150140, 0x50505500, 0x00555050, 0x15151010, 0x54540404,
];

/// Three-subset partitions, 2 bits a texel.
pub(super) const PARTITION3: [u32; 64] = [
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
    0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
    0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
    0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
    0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254,
];

/// Anchor texels: the second subset of two; the second and the third subset of three.
pub(super) const ANCHORS: [[u8; 64]; 3] = [
    [
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
        15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
        15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
        6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
    ],
    [
        3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
        3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
        8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
        3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
    ],
    [
        15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
        15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
        15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
        15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
    ],
];

fn bits(block: u128, offset: u32, n: u32) -> u32 {
    if n == 0 { 0 } else { ((block >> offset) & ((1u128 << n) - 1)) as u32 }
}

fn expand(v: u32, n: u32) -> u32 {
    (v << (8 - n) | v >> (2 * n - 8)) & 0xff
}

fn interpolate(a: u32, b: u32, index: u32, index_bits: u32) -> u8 {
    const W2: [u32; 4] = [0, 21, 43, 64];
    const W3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
    const W4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    let w = match index_bits {
        2 => W2[index as usize],
        3 => W3[index as usize],
        _ => W4[index as usize],
    };
    (((64 - w) * a + w * b + 32) >> 6) as u8
}

fn is_anchor(subsets: u32, partition: usize, texel: u32) -> bool {
    texel == 0 || match subsets {
        2 => u32::from(ANCHORS[0][partition]) == texel,
        3 => u32::from(ANCHORS[1][partition]) == texel || u32::from(ANCHORS[2][partition]) == texel,
        _ => false,
    }
}

fn anchors_before(subsets: u32, partition: usize, texel: u32) -> u32 {
    if texel == 0 {
        return 0;
    }
    1 + match subsets {
        2 => u32::from(texel > u32::from(ANCHORS[0][partition])),
        3 => u32::from(texel > u32::from(ANCHORS[1][partition])) + u32::from(texel > u32::from(ANCHORS[2][partition])),
        _ => 0,
    }
}

/// The 16 texels of one 16-byte BC7 block, row-major, RGBA8. Reserved mode 8: zeros.
pub(super) fn decode(block: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    let block = u128::from_le_bytes(block[..16].try_into().unwrap());
    let first = block as u8;
    if first == 0 {
        return out;
    }
    let mode_num = first.trailing_zeros();
    let Mode(subsets, partition_bits, rotation_bits, selection_bit, colour_bits, alpha_bits, endpoint_pbits, shared_pbits, index_bits, index2_bits) =
        MODES[mode_num as usize];
    let mut at = mode_num + 1;
    let partition = bits(block, at, partition_bits) as usize;
    at += partition_bits;
    let table = match subsets {
        2 => PARTITION2[partition],
        3 => PARTITION3[partition],
        _ => 0,
    };
    let rotation = if rotation_bits { at += 2; bits(block, at - 2, 2) } else { 0 };
    let selection = if selection_bit { at += 1; bits(block, at - 1, 1) } else { 0 };
    let mut ends = [[0u32; 4]; 6];
    for c in 0..3 {
        for e in 0..(2 * subsets) as usize {
            ends[e][c] = bits(block, at, colour_bits);
            at += colour_bits;
        }
    }
    let components = if alpha_bits > 0 {
        for end in ends.iter_mut().take((2 * subsets) as usize) {
            end[3] = bits(block, at, alpha_bits);
            at += alpha_bits;
        }
        4
    } else {
        ends.iter_mut().for_each(|e| e[3] = 255);
        3
    };
    if endpoint_pbits {
        for end in ends.iter_mut().take((2 * subsets) as usize) {
            let p = bits(block, at, 1);
            at += 1;
            end[..components].iter_mut().for_each(|v| *v = *v << 1 | p);
        }
    } else if shared_pbits {
        for s in 0..subsets as usize {
            let p = bits(block, at, 1);
            at += 1;
            for end in &mut ends[2 * s..2 * s + 2] {
                end[..components].iter_mut().for_each(|v| *v = *v << 1 | p);
            }
        }
    }
    let pbit = u32::from(endpoint_pbits || shared_pbits);
    for end in ends.iter_mut().take((2 * subsets) as usize) {
        end[..3].iter_mut().for_each(|v| *v = expand(*v, colour_bits + pbit));
        if alpha_bits > 0 {
            end[3] = expand(end[3], alpha_bits + pbit);
        }
    }
    for texel in 0..16u32 {
        let before = anchors_before(subsets, partition, texel);
        let index2_at = at + 16 * index_bits - subsets + index2_bits * texel - before;
        let index_at = at + index_bits * texel - before;
        let subset = ((table >> (texel * 2)) & 3) as usize;
        let anchor = u32::from(is_anchor(subsets, partition, texel));
        let indices = [
            bits(block, index_at, index_bits - anchor),
            if index2_bits > 0 { bits(block, index2_at, index2_bits - anchor) } else { 0 },
        ];
        let (colour_index, colour_bits_used) = if selection == 1 { (indices[1], index2_bits) } else { (indices[0], index_bits) };
        let (alpha_index, alpha_bits_used) = if index2_bits > 0 && selection == 0 { (indices[1], index2_bits) } else { (indices[0], index_bits) };
        let (e0, e1) = (ends[subset * 2], ends[subset * 2 + 1]);
        let px = &mut out[texel as usize * 4..texel as usize * 4 + 4];
        for c in 0..3 {
            px[c] = interpolate(e0[c], e1[c], colour_index, colour_bits_used);
        }
        px[3] = interpolate(e0[3], e1[3], alpha_index, alpha_bits_used);
        if rotation != 0 {
            px.swap(rotation as usize - 1, 3);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_anchor_lies_in_its_subset_and_texel_zero_in_the_first() {
        for p in 0..64 {
            let subset = |t: &[u32; 64], texel: u8| (t[p] >> (2 * u32::from(texel))) & 3;
            assert_eq!(subset(&PARTITION2, 0), 0);
            assert_eq!(subset(&PARTITION3, 0), 0);
            assert_eq!(subset(&PARTITION2, ANCHORS[0][p]), 1, "two subsets, partition {p}");
            assert_eq!(subset(&PARTITION3, ANCHORS[1][p]), 1, "three subsets, partition {p}");
            assert_eq!(subset(&PARTITION3, ANCHORS[2][p]), 2, "three subsets, partition {p}");
        }
    }

    #[test]
    fn mode_6_solid_block_and_reserved_mode() {
        // Mode 6 (bit 6), both endpoints R=G=B=A=0x7f with p-bit 1 -> 0xff; all indices 0.
        let mut block: u128 = 1 << 6;
        let mut at = 7;
        for _ in 0..8 {
            block |= 0x7f << at;
            at += 7;
        }
        block |= 0b11 << at; // the two endpoint p-bits
        let texels = decode(&block.to_le_bytes());
        assert!(texels.iter().all(|&b| b == 0xff), "{texels:?}");
        assert_eq!(decode(&[0u8; 16]), [0u8; 64]);
    }

    #[test]
    fn mode_5_interpolates_and_rotates() {
        // Mode 5 (bit 5): rotation 1 (swap R and A); colour R 0 -> 127 (7 bits, expands to 255),
        // G, B 0; alpha 0 -> 0; texel indices all 3 (the second endpoint) except texel 0 (anchor, 1 bit).
        let mut block: u128 = 1 << 5;
        let mut at = 6;
        block |= 1 << at; // rotation 1
        at += 2;
        let fields: [(u128, u32); 8] = [(0, 7), (127, 7), (0, 7), (0, 7), (0, 7), (0, 7), (0, 8), (0, 8)];
        for (v, n) in fields {
            block |= v << at;
            at += n;
        }
        // Colour indices: texel 0 one bit (1 = index 1), the rest 2 bits each = 3.
        block |= 1 << at;
        at += 1;
        for _ in 1..16 {
            block |= 3 << at;
            at += 2;
        }
        let t = decode(&block.to_le_bytes());
        // Texel 0: index 1 of 2 bits, weight 21: R = (21*255+32)>>6 = 84; rotation puts it in A.
        assert_eq!(&t[..4], &[0, 0, 0, 84]);
        // Others: R 255 -> A; A 0 -> R.
        assert_eq!(&t[4..8], &[0, 0, 0, 255]);
    }
}
