//! gfx10 resource descriptors: buffer (V#), image (T#) and sampler (S#).
//!
//! Field layouts from Mesa `src/amd/registers/gfx10-rsrc.json` (MIT; see
//! docs/PROVENANCE.md and docs/RENDERER.md).

fn bits(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1u32 << n) - 1)
}

/// Buffer descriptor (4 dwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vsharp {
    pub base: u64,
    pub stride: u32,
    pub num_records: u32,
    pub dst_sel: u16,
    pub format: u8,
    pub add_tid: bool,
    /// Range check: 0 structured (index and offset), 1 structured (index),
    /// 2 none, 3 raw (byte offset). Values from LLVM's MLIR AMDGPU lowering
    /// (makeBufferRsrc: "0 = structured, 1 = check index, 2 = none, 3 =
    /// either swizzles or testing against offset field"); the title's raw
    /// buffers use 3.
    pub oob_select: u8,
    pub raw: [u32; 4],
}

impl Vsharp {
    pub fn decode(w: &[u32]) -> Vsharp {
        Vsharp {
            base: w[0] as u64 | ((bits(w[1], 0, 16) as u64) << 32),
            stride: bits(w[1], 16, 14),
            num_records: w[2],
            dst_sel: bits(w[3], 0, 12) as u16,
            format: bits(w[3], 12, 7) as u8,
            add_tid: bits(w[3], 23, 1) != 0,
            oob_select: bits(w[3], 28, 2) as u8,
            raw: [w[0], w[1], w[2], w[3]],
        }
    }

    /// Bytes addressable through the descriptor (None: no bounds check).
    pub fn byte_size(&self) -> Option<u64> {
        if self.oob_select == 2 {
            return None;
        }
        Some(self.extent())
    }

    /// Bytes the descriptor describes (whatever its range check).
    pub fn extent(&self) -> u64 {
        if self.stride == 0 { self.num_records as u64 } else { self.num_records as u64 * self.stride as u64 }
    }

    /// Records an index may address (structured range checks: an index at
    /// or beyond reads 0 and drops writes); u32::MAX when not checked.
    pub fn index_limit(&self) -> u32 {
        if self.oob_select <= 1 && self.stride != 0 { self.num_records } else { u32::MAX }
    }
}

/// Image descriptor (8 dwords).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tsharp {
    pub base: u64,
    pub min_lod: u32,
    pub format: u16,
    pub width: u32,
    pub height: u32,
    pub dst_sel: u16,
    pub base_level: u32,
    pub last_level: u32,
    pub sw_mode: u32,
    /// 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array, 14 2D MSAA, 15 2D MSAA array.
    pub ty: u32,
    pub depth: u32,
    pub base_array: u32,
    /// Mip count of the resource - 1 (word5[7:4]).
    pub max_mip: u32,
    pub raw: [u32; 8],
}

impl Tsharp {
    pub fn decode(w: &[u32]) -> Tsharp {
        let ty = bits(w[3], 28, 4);
        // A multisampled texture (types 14 and 15) has one level: LAST_LEVEL and MAX_MIP hold
        // log2 of its samples. Taken for levels, a rendered 2-sample target was not found again
        // when a shader read it, and zeros were uploaded from guest memory instead.
        let level = |v: u32| if matches!(ty, 14 | 15) { 0 } else { v };
        Tsharp {
            base: ((w[0] as u64) << 8) | ((bits(w[1], 0, 8) as u64) << 40),
            min_lod: bits(w[1], 8, 12),
            format: bits(w[1], 20, 9) as u16,
            width: (bits(w[1], 30, 2) | (bits(w[2], 0, 12) << 2)) + 1,
            height: bits(w[2], 14, 14) + 1,
            dst_sel: bits(w[3], 0, 12) as u16,
            base_level: level(bits(w[3], 12, 4)),
            last_level: level(bits(w[3], 16, 4)),
            sw_mode: bits(w[3], 20, 5),
            ty,
            depth: bits(w[4], 0, 13) + 1,
            base_array: bits(w[4], 16, 13),
            max_mip: level(bits(w[5], 4, 4)),
            raw: [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]],
        }
    }

    /// A cube T#'s first layer and face count: BASE_ARRAY to DEPTH, the last layer it names, as for
    /// an array. With fewer than six faces from BASE_ARRAY on no cube is left, and the whole
    /// image is taken.
    pub fn cube_faces(&self) -> (u32, u32) {
        match self.depth.saturating_sub(self.base_array) {
            n if n >= 6 => (self.base_array, n),
            _ => (0, self.depth),
        }
    }

    /// The shader's kind of this image: a cube of more than one cube's faces is a cube array, the
    /// same choice as its view's (`Images::view`).
    pub fn dim(&self) -> Option<rdna::translate::ImageDim> {
        rdna::translate::ImageDim::from_type(self.ty, if self.ty == 11 { self.cube_faces().1 } else { self.depth })
    }

    /// Whether the T# has an address an image can be at: not zero, and below the end of guest
    /// memory. Nothing is ever mapped past it, so such a T# (stale words read as one) reads 0 as
    /// a null one does: Demon's Souls had one of 11325x10304, 17 layers, at 0xc0640323500, whose
    /// image of zeros took 10 GiB for the rest of the run (2026-12-22).
    pub fn has_address(&self) -> bool {
        self.base != 0 && self.base < crate::mem::GUEST_END
    }

    /// Whether this is a multisampled target's sample map (FORMAT 156 to 168, the FMASK8 to
    /// FMASK64 formats), which says for each sample of a pixel which stored colour it has.
    /// Targets are rendered with one sample here and have no such map in guest memory: read as
    /// 0, it names colour 0 for every sample, the one there is.
    pub fn is_fmask(&self) -> bool {
        matches!(self.format, 156..=168)
    }

    /// The address of the image's DCC metadata, when its reads are compressed (COMPRESSION_EN,
    /// word 6 bit 21; META_DATA_ADDRESS, bits 8 to 47 from bit 24 on).
    pub fn metadata(&self) -> Option<u64> {
        let at = (bits(self.raw[6], 24, 8) as u64) << 8 | (self.raw[7] as u64) << 16;
        (bits(self.raw[6], 21, 1) == 1 && at != 0).then_some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A cube view starts at the T#'s first layer, and view and shader agree on cube or cube array.
    #[test]
    fn a_cube_starts_at_its_base_array() {
        use rdna::translate::ImageDim;
        let cube = |last: u32, base: u32| Tsharp::decode(&[0x1000, 0, 0, 11 << 28, last | base << 16, 0, 0, 0]);
        for (last, base, faces, dim) in [
            (5, 0, (0, 6), ImageDim::Cube),
            (23, 0, (0, 24), ImageDim::CubeArray),
            (17, 12, (12, 6), ImageDim::Cube),
            (23, 12, (12, 12), ImageDim::CubeArray),
            (7232, 7227, (7227, 6), ImageDim::Cube),
            (7, 4, (0, 8), ImageDim::CubeArray),
            (5, 9, (0, 6), ImageDim::Cube),
        ] {
            let t = cube(last, base);
            assert_eq!((t.cube_faces(), t.dim()), (faces, Some(dim)), "{last} {base}");
        }
    }

    #[test]
    fn a_texture_past_guest_memory_has_no_address() {
        let at = |base: u64| Tsharp::decode(&[(base >> 8) as u32, (base >> 40) as u32 & 0xFF | 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        assert_eq!(at(0xc0640323500).base, 0xc0640323500);
        for (base, has) in [(0, false), (0x100, true), (0xc0640323500, false), (crate::mem::GUEST_END, false), (crate::mem::GUEST_END - 0x100, true)] {
            assert_eq!(at(base).has_address(), has, "{base:#x}");
        }
    }

    /// The upper half of a 128-bit T# (MIMG R128) is 0: one layer from the first, no metadata, and
    /// the levels LAST_LEVEL names (MAX_MIP is 0: `images`' layout then goes by LAST_LEVEL).
    #[test]
    fn a_128_bit_tsharp() {
        let t = Tsharp::decode(&[0xaaca3800, 0xcb100000, 0x001fc01f, 0x90570b6c, 0, 0, 0, 0]);
        assert_eq!((t.width, t.height, t.depth, t.base_array), (128, 128, 1, 0));
        assert_eq!((t.last_level, t.max_mip, t.metadata()), (7, 0, None));
    }

    #[test]
    fn tsharp_metadata() {
        // A 3840x2160 RGBA16F target read back compressed, and an image without metadata.
        let t = Tsharp::decode(&[0x11de2600, 0xc4700000, 0x021bc3bf, 0x91b00fac, 0, 0x00700000, 0x006b0000, 0x0011e222]);
        assert_eq!((t.base, t.metadata()), (0x11_de26_0000, Some(0x11_e222_0000)));
        let t = Tsharp::decode(&[0x12134000, 0xc0e00000, 0x021bc3bf, 0x91b0022c, 0, 0x00700000, 0, 0]);
        assert_eq!(t.metadata(), None);
    }

    #[test]
    fn multisampled_tsharp() {
        // A 2-sample 3840x2160 B10G11R11 target read by a tone mapping pass, and its sample map.
        let t = Tsharp::decode(&[0x010f2300, 0xc2400008, 0x021bc3bf, 0xe1b103ac, 0, 0x00700010, 0, 0]);
        assert_eq!((t.ty, t.format, t.width, t.height), (14, 36, 3840, 2160));
        assert_eq!((t.base_level, t.last_level, t.max_mip, t.is_fmask()), (0, 0, 0, false));
        let m = Tsharp::decode(&[0x01132100, 0xc9f00008, 0x021bc3bf, 0x91800004, 0, 0x00700000, 0, 0]);
        assert_eq!((m.ty, m.format, m.is_fmask()), (9, 159, true));
        // The same words as a plain 2D texture keep their levels; BC1 (169) is no sample map.
        let d = Tsharp::decode(&[0x010f2300, 0xca900008, 0x021bc3bf, 0x91b103ac, 0, 0x00700010, 0, 0]);
        assert_eq!((d.format, d.last_level, d.max_mip, d.is_fmask()), (169, 1, 1, false));
    }

    #[test]
    fn vsharp_from_capture() {
        // Fill kernel V# from the captured frame: 16-byte stride, 0x800
        // records, 32_32_32_32_UINT, identity swizzle.
        let v = Vsharp::decode(&[0xf6670000, 0x00100010, 0x00000800, 0x0004bfac]);
        assert_eq!(v.base, 0x10_f667_0000);
        assert_eq!(v.stride, 16);
        assert_eq!(v.format, 75);
        assert_eq!(v.dst_sel, 0xFAC);
        assert_eq!(v.byte_size(), Some(0x8000));
    }
}
