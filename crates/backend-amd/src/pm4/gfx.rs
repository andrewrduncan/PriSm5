//! Host graphics PM4 for gfx11 (DESIGN.md §9): register writes on the GFX ring and the context
//! preamble. The preamble is RADV's gfx1151 one, generated from its IB dump by
//! native-engine-session/g1/gen.py, so the native GFX context starts where RADV's does.

use super::{pkt3, Ib};

pub const SET_CONTEXT_REG: u32 = 0x69;
pub const SET_UCONFIG_REG: u32 = 0x79;
pub const SET_UCONFIG_REG_INDEX: u32 = 0x7A;
pub const DRAW_INDEX_AUTO: u32 = 0x2D;
pub const NUM_INSTANCES: u32 = 0x2F;
pub const DRAW_INDEX_2: u32 = 0x27;

impl Ib {
    /// SET_CONTEXT_REG at byte offset `reg` (0x28000..0x29000).
    pub fn ctx(&mut self, reg: u32, vals: &[u32]) {
        debug_assert!((0x28000..0x29000).contains(&reg) && !vals.is_empty());
        self.w.push(pkt3(SET_CONTEXT_REG, vals.len() as u32));
        self.w.push((reg - 0x28000) / 4);
        self.w.extend_from_slice(vals);
    }

    /// SET_SH_REG for graphics stages (no SHADER_TYPE_CS bit).
    pub fn sh_gfx(&mut self, reg: u32, vals: &[u32]) {
        debug_assert!((0xB000..0xC000).contains(&reg) && !vals.is_empty());
        self.w.push(pkt3(super::SET_SH_REG, vals.len() as u32));
        self.w.push((reg - 0xB000) / 4);
        self.w.extend_from_slice(vals);
    }

    /// SET_UCONFIG_REG at byte offset `reg` (0x30000..0x40000).
    pub fn uconfig(&mut self, reg: u32, vals: &[u32]) {
        debug_assert!((0x30000..0x40000).contains(&reg) && !vals.is_empty());
        self.w.push(pkt3(SET_UCONFIG_REG, vals.len() as u32));
        self.w.push((reg - 0x30000) / 4);
        self.w.extend_from_slice(vals);
    }

    /// SET_UCONFIG_REG_INDEX (VGT_PRIMITIVE_TYPE and the other indexed uconfig registers).
    pub fn uconfig_index(&mut self, reg: u32, index: u32, val: u32) {
        self.w.extend_from_slice(&[pkt3(SET_UCONFIG_REG_INDEX, 1), ((reg - 0x30000) / 4) | (index << 28), val]);
    }

    /// NUM_INSTANCES + DRAW_INDEX_AUTO (auto-generated indices, `count` vertices).
    pub fn draw_auto(&mut self, count: u32, instances: u32) {
        self.w.extend_from_slice(&[pkt3(NUM_INSTANCES, 0), instances]);
        // VGT_DRAW_INITIATOR: SOURCE_SELECT 2 = auto index
        self.w.extend_from_slice(&[pkt3(DRAW_INDEX_AUTO, 1), count, 2]);
    }

    /// VGT_INDEX_TYPE (SET_UCONFIG_REG_INDEX index 2, as RADV on gfx9+), NUM_INSTANCES and
    /// DRAW_INDEX_2: `count` indices of `size` bytes (1, 2 or 4) at `va`, at most `max` of them.
    pub fn draw_indexed(&mut self, va: u64, max: u32, count: u32, size: u32, instances: u32) {
        let ty = match size {
            1 => 2,
            4 => 1,
            _ => 0,
        };
        self.uconfig_index(0x3090C, 2, ty);
        self.w.extend_from_slice(&[pkt3(NUM_INSTANCES, 0), instances]);
        // VGT_DRAW_INITIATOR: SOURCE_SELECT 0 = DMA (index buffer)
        self.w.extend_from_slice(&[pkt3(DRAW_INDEX_2, 4), max, va as u32, (va >> 32) as u32, count, 0]);
    }

    /// End-of-draw flush before CPU or another queue reads the colour target: RADV's
    /// FLUSH_AND_INV_CB_META then CACHE_FLUSH_AND_INV_TS at end of pipe.
    pub fn flush_cb(&mut self) {
        self.w.extend_from_slice(&[pkt3(super::EVENT_WRITE, 0), 0x2e]);
        self.w.extend_from_slice(&[pkt3(super::RELEASE_MEM, 6), 0x8040052d, 0, 0, 0, 0, 0, 0]);
    }
}

/// The gfx11 GFX context preamble (gfx1151 values). `code_va`: any address in the 1 TiB window
/// the graphics programs are placed in (SPI_SHADER_PGM_HI_ES/LS take its high byte);
/// `attr_ring_va`: the attribute ring (64 KiB aligned, at least 1.375 MiB: RADV's size field).
pub fn preamble_gfx11(ib: &mut Ib, code_va: u64, attr_ring_va: u64) {
    assert!(attr_ring_va & 0xffff == 0, "attribute ring must be 64 KiB aligned");
    let code_hi = (code_va >> 40) as u32 & 0xff;
    let attr_ring_base = (attr_ring_va >> 16) as u32;
    // Generated from RADV 26.2.4 (RADV_DEBUG=dumpibs,noibchaining) by g1/gen.py: shader-pointer,
    // border-colour and compute registers left out.
    ib.w.extend_from_slice(&[pkt3(0x28, 1), 0x80000000, 0x80000000]); // CONTEXT_CONTROL
    ib.sh_gfx(0x0b01c, &[0x007f03ff]); // SPI_SHADER_PGM_RSRC3_PS
    ib.sh_gfx(0x0b0c0, &[0x00000007]); // SPI_SHADER_REQ_CTRL_PS
    ib.sh_gfx(0x0b0c8, &[0x00000000, 0x00000000, 0x00000000, 0x00000000]); // SPI_SHADER_USER_ACCUM_PS_0..
    ib.sh_gfx(0x0b2c8, &[0x00000000, 0x00000000, 0x00000000, 0x00000000]); // SPI_SHADER_USER_ACCUM_ESGS_0..
    ib.sh_gfx(0x0b324, &[code_hi]); // SPI_SHADER_PGM_HI_ES
    ib.sh_gfx(0x0b41c, &[0xffff003f]); // SPI_SHADER_PGM_RSRC3_HS
    ib.sh_gfx(0x0b4c8, &[0x00000000, 0x00000000, 0x00000000, 0x00000000]); // SPI_SHADER_USER_ACCUM_LSHS_0..
    ib.sh_gfx(0x0b524, &[code_hi]); // SPI_SHADER_PGM_HI_LS
    ib.ctx(0x28030, &[0x00000000]); // PA_SC_SCREEN_SCISSOR_TL
    ib.ctx(0x28240, &[0x80000000, 0x40004000]); // PA_SC_GENERIC_SCISSOR_TL PA_SC_GENERIC_SCISSOR_BR
    ib.ctx(0x2835c, &[0x00000000]); // PA_SC_TILE_STEERING_OVERRIDE
    ib.ctx(0x283e4, &[0x00000000]); // PA_SC_VRS_RATE_CACHE_CNTL
    ib.ctx(0x28428, &[0x00000000]); // CB_COVERAGE_OUT_CONTROL
    ib.ctx(0x286dc, &[0x00000000]); // SPI_BARYC_SSAA_CNTL
    ib.ctx(0x287d4, &[0x00000000, 0x00000000, 0x00000000, 0x00000000]); // PA_CL_POINT_X_RAD..
    ib.ctx(0x28820, &[0x00000000, 0x00000000]); // PA_CL_NANINF_CNTL PA_SU_LINE_STIPPLE_CNTL
    ib.ctx(0x2883c, &[0x00000000, 0x00000000]); // PA_SU_OVER_RASTERIZATION_CNTL PA_STEREO_CNTL
    ib.ctx(0x28a50, &[0x00000000]); // VGT_ENHANCE
    ib.ctx(0x28a8c, &[0x00000000]); // VGT_PRIMITIVEID_RESET
    ib.ctx(0x28ab4, &[0x00000000]); // VGT_REUSE_OFF
    ib.ctx(0x28c40, &[0x00000000]); // PA_SC_SHADER_CONTROL
    ib.ctx(0x2807c, &[0x002a0055, 0x00000000, 0x00000000]); // DB_RMI_L2_CACHE_CONTROL TA_BC_BASE_ADDR TA_BC_BASE_ADDR_HI
    ib.ctx(0x28410, &[0x00aa0015]); // CB_RMI_GL2_CACHE_CONTROL
    ib.ctx(0x28750, &[0x000000ff]); // SX_PS_DOWNCONVERT_CONTROL
    ib.ctx(0x28830, &[0x00000001]); // PA_SU_SMALL_PRIM_FILTER_CNTL
    ib.ctx(0x28a18, &[0x42800000, 0x00000000]); // VGT_HOS_MAX_TESS_LEVEL VGT_HOS_MIN_TESS_LEVEL
    ib.ctx(0x28aac, &[0x00000001]); // VGT_ESGS_RING_ITEMSIZE
    ib.ctx(0x28b50, &[0xd8808080]); // VGT_TESS_DISTRIBUTION
    ib.ctx(0x28c48, &[0x03ff0010]); // PA_SC_BINNER_CNTL_1
    ib.ctx(0x28c54, &[0x00000000]); // PA_SC_BINNER_CNTL_2
    ib.ctx(0x28c50, &[0x00000010]); // PA_SC_NGG_MODE_CNTL
    ib.uconfig(0x30924, &[0x00000000, 0x00000000, 0x00000004]); // GE_MIN_VTX_INDX GE_INDX_OFFSET GE_MULTI_PRIM_IB_RESET_EN
    ib.uconfig(0x30964, &[0xffffffff, 0x00000000]); // GE_MAX_VTX_INDX VGT_INSTANCE_BASE_ID
    ib.uconfig(0x3097c, &[0x00000000]); // GE_STEREO_CNTL
    ib.uconfig(0x30988, &[0x00000000]); // GE_USER_VGPR_EN
    ib.uconfig(0x30a00, &[0x00000000, 0x00000000]); // PA_SU_LINE_STIPPLE_VALUE PA_SC_LINE_STIPPLE_STATE
    ib.w.extend_from_slice(&[pkt3(0x46, 2), 0x00000138, 0x0007fc00, 0x00000000]); // EVENT_WRITE
    ib.ctx(0x282d0, &[0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000, 0x00000000, 0x3f800000]); // PA_SC_VPORT_ZMIN_0..
    ib.ctx(0x28230, &[0xaaaaaaaa]); // PA_SC_EDGERULE
    ib.ctx(0x28838, &[0x00000078]); // PA_CL_NGG_CNTL
    ib.ctx(0x28a00, &[0x00080008, 0xffff0000]); // PA_SU_POINT_SIZE PA_SU_POINT_MINMAX
    ib.ctx(0x28830, &[0x00000041]); // PA_SU_SMALL_PRIM_FILTER_CNTL
    ib.ctx(0x286d4, &[0x0000086b]); // SPI_INTERP_CONTROL_0
    ib.ctx(0x28be4, &[0x0000002d]); // PA_SU_VTX_CNTL
    ib.ctx(0x28818, &[0x0000043f]); // PA_CL_VTE_CNTL
    ib.ctx(0x28828, &[0x3f800000]); // PA_SU_LINE_STIPPLE_SCALE
    ib.w.extend_from_slice(&[pkt3(0x49, 6), 0x80000528, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]); // RELEASE_MEM
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00022800, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00000000]); // ACQUIRE_MEM
    ib.uconfig(0x31110, &[0x12355123, 0x0001544d, attr_ring_base, 0x00020015]); // SPI_GS_THROTTLE_CNTL1..
    ib.w.extend_from_slice(&[pkt3(0x58, 6), 0x00000000, 0xffffffff, 0x00ffffff, 0x00000000, 0x00000000, 0x0000000a, 0x0000c3b1]); // ACQUIRE_MEM
    ib.w.extend_from_slice(&[pkt3(0x46, 0), 0x00000019]); // EVENT_WRITE
}

/// Attribute ring size RADV programs on gfx1151 (SPI_ATTRIBUTE_RING_SIZE.MEM_SIZE 0x15: 22 x 64 KiB).
pub const ATTR_RING_BYTES: u64 = 22 << 16;

/// The gfx11 attribute ring's whole size: SPI_ATTRIBUTE_RING_SIZE (the preamble's 0x15) gives
/// one shader engine's slice and the hardware puts SE n at base + n x slice, so the buffer and
/// its descriptor span every SE (Mesa: attribute_ring_size_per_se * max_se). A one-slice ring
/// let SE 1 write past the end: the evo's TCP write faults at exactly ring end, then a gfx hang.
pub fn attr_ring_bytes(num_se: u32) -> u64 {
    ATTR_RING_BYTES * u64::from(num_se.max(1))
}

/// The gfx11 attribute ring's buffer descriptor (Mesa ac_build_attr_ring_descriptor): 32_32_32_32_FLOAT,
/// 16-byte swizzle, index stride 32 elements, OOB_SELECT structured-with-offset. The NGG program sets
/// the stride itself (RADV's code ORs 16 into word 1).
pub fn attr_ring_descriptor(va: u64, size: u32) -> [u32; 4] {
    const FORMAT_32_32_32_32_FLOAT: u32 = 63; // GFX11_FORMAT
    let dst_sel = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [va as u32, ((va >> 32) as u32 & 0xffff) | (3 << 30), size, dst_sel | (FORMAT_32_32_32_32_FLOAT << 12) | (2 << 21)]
}

/// Exact stock gfx1201 graphics preamble (RADV 26.3.1, unchained IB dump).
/// The GFX12 attribute, position and primitive rings occupy one 11 MiB BO.
/// The per-context table lives in the same executable window as the shaders.
pub const GFX12_ATTR_RING_BYTES: u64 = 0x580000;
pub const GFX12_POS_RING_BYTES: u64 = 0x400000;
pub const GFX12_RING_BYTES: u64 = 11 << 20;

/// GFX12 attribute rings are per shader engine. Position and primitive ring
/// storage covers every producer/consumer SE pair. The register sizes stay per SE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gfx12Rings {
    pos_offset: u64,
    prim_offset: u64,
    size: u64,
}

impl Gfx12Rings {
    pub fn new(max_se: u32) -> Option<Self> {
        let se = u64::from(max_se);
        let pos_offset = ATTR_RING_BYTES * se;
        if se == 0 || pos_offset > 16 << 20 {
            return None;
        }
        let pairs = se * se;
        let prim_offset = pos_offset + ((16384 * 16) * pairs).next_multiple_of(1 << 16);
        let size = prim_offset + ((16368 * 4) * pairs).next_multiple_of(1 << 16);
        Some(Self { pos_offset, prim_offset, size })
    }

    pub const NAVI48: Self = Self {
        pos_offset: GFX12_ATTR_RING_BYTES,
        prim_offset: GFX12_ATTR_RING_BYTES + GFX12_POS_RING_BYTES,
        size: 0xa8_0000,
    };

    pub fn size(self) -> u64 {
        self.size
    }
}

pub fn preamble_gfx12(ib: &mut Ib, code_va: u64, table_va: u64, ring_va: u64) {
    preamble_gfx12_with_rings(ib, code_va, table_va, ring_va, Gfx12Rings::NAVI48);
}

pub(super) fn preamble_gfx12_with_rings(ib: &mut Ib, code_va: u64, table_va: u64, ring_va: u64, rings: Gfx12Rings) {
    assert_eq!(ring_va & 0xffff, 0);
    let code_hi = (code_va >> 40) as u32 & 0xff;
    let table_lo = table_va as u32;
    let table_hi = (table_va >> 32) as u32;
    let attr_base = (ring_va >> 16) as u32;
    let pos_base = ((ring_va + rings.pos_offset) >> 16) as u32;
    let prim_base = ((ring_va + rings.prim_offset) >> 16) as u32;

    // CONTEXT_CONTROL
    ib.w.extend_from_slice(&[
        0xc0012800, 0x80000000, 0x80000000,
    ]);
    // SET_SH_REG_PAIRS SPI_SHADER_PGM_RSRC3_PS, SPI_SHADER_REQ_CTRL_PS, SPI_SHADER_USER_ACCUM_PS_0, SPI_SHADER_USER_ACCUM_PS_1 …
    ib.w.extend_from_slice(&[
        0xc025ba04, 0x00000006, 0x0000ffff, 0x00000030, 0x00000007, 0x00000032, 0x00000000, 0x00000033,
        0x00000000, 0x00000034, 0x00000000, 0x00000035, 0x00000000, 0x00000086, code_hi, 0x00000087,
        0xfffffdfd, 0x000000b2, 0x00000000, 0x000000b3, 0x00000000, 0x000000b4, 0x00000000, 0x000000b5,
        0x00000000, 0x00000106, code_hi, 0x00000107, 0xffffffff, 0x00000132, 0x00000000, 0x00000133,
        0x00000000, 0x00000134, 0x00000000, 0x00000135, 0x00000000, 0x00000009, code_hi,
    ]);
    // SET_CONTEXT_REG_PAIRS DB_GL1_INTERFACE_CONTROL, DB_MEM_TEMPORAL, DB_VIEWPORT_CONTROL, DB_SPI_VRS_CENTER_LOCATION …
    ib.w.extend_from_slice(&[
        0xc06bb804, 0x00000010, 0x00000000, 0x00000012, 0x00000924, 0x00000019, 0x00000000, 0x0000001a,
        0x00000000, 0x00000020, 0x00000000, 0x00000021, 0x00000000, 0x00000023, 0x00000101, 0x0000003e,
        0x00000000, 0x0000003f, 0x00000015, 0x00000060, 0x00000000, 0x00000061, 0xffffffff, 0x00000081,
        0x00000000, 0x00000090, 0x00000000, 0x00000091, 0xffffffff, 0x000000d6, 0x00000000, 0x000000d7,
        0x00000000, 0x000000f8, 0x00000000, 0x00000104, 0x00800004, 0x000001b9, 0x00000004, 0x000001d4,
        0x000000ff, 0x000001f5, 0x00000000, 0x000001f6, 0x00000000, 0x000001f7, 0x00000000, 0x000001f8,
        0x00000000, 0x00000208, 0x00000000, 0x00000209, 0x00000000, 0x0000020a, 0x00000000, 0x0000020c,
        0x00000041, 0x0000020f, 0x00000000, 0x00000210, 0x00000002, 0x00000286, 0x42800000, 0x00000287,
        0x00000000, 0x00000294, 0x00000000, 0x0000029c, 0x00000000, 0x000002a0, 0x00000000, 0x000002a7,
        0x00000000, 0x000002a8, 0x00000000, 0x000002af, 0x00000000, 0x000002d4, 0xd8808080, 0x000002e6,
        0x00000000, 0x000002f0, 0x00000000, 0x00000310, 0x00000800, 0x00000312, 0x01ff00fe, 0x00000313,
        0x00800000, 0x00000314, 0x00000040, 0x00000316, 0x00000001, 0x000003c0, 0x00000024, 0x000003c1,
        0x00000024, 0x000003c2, 0x00000024, 0x000003c3, 0x00000024, 0x000003c4, 0x00000024, 0x000003c5,
        0x00000024, 0x000003c6, 0x00000024, 0x000003c7, 0x00000024,
    ]);
    // SET_UCONFIG_REG_PAIRS GE_MIN_VTX_INDX, GE_INDX_OFFSET, GE_MULTI_PRIM_IB_RESET_EN, GE_GS_THROTTLE …
    ib.w.extend_from_slice(&[
        0xc017be04, 0x00000249, 0x00000000, 0x0000024a, 0x00000000, 0x0000024b, 0x00000004, 0x00000254,
        0x7f9a80e1, 0x00000259, 0xffffffff, 0x0000025a, 0x00000000, 0x0000025f, 0x00000000, 0x00000260,
        0x00000000, 0x0000026d, 0x00000000, 0x00000263, 0x00000000, 0x00000280, 0x00000000, 0x00000281,
        0x00000000,
    ]);
    // SET_CONTEXT_REG_PAIRS PA_SU_PRIM_FILTER_CNTL
    ib.w.extend_from_slice(&[
        0xc001b804, 0x0000020b, 0x00000000,
    ]);
    // SET_UCONFIG_REG_PAIRS SPI_GRP_LAUNCH_GUARANTEE_ENABLE, SPI_GRP_LAUNCH_GUARANTEE_CTRL
    ib.w.extend_from_slice(&[
        0xc003be04, 0x0000044a, 0x00008a4d, 0x0000044b, 0x00401123,
    ]);
    // EVENT_WRITE
    ib.w.extend_from_slice(&[
        0xc0024600, 0x00000138, 0x07fffc00, 0x00000000,
    ]);
    // SET_CONTEXT_REG_PAIRS PA_CL_UCP_0_X, PA_CL_UCP_0_Y, PA_CL_UCP_0_Z, PA_CL_UCP_0_W …
    ib.w.extend_from_slice(&[
        0xc053b804, 0x000000b4, 0x00000000, 0x000000b5, 0x3f800000, 0x000000b6, 0x00000000, 0x000000b7,
        0x3f800000, 0x000000b8, 0x00000000, 0x000000b9, 0x3f800000, 0x000000ba, 0x00000000, 0x000000bb,
        0x3f800000, 0x000000bc, 0x00000000, 0x000000bd, 0x3f800000, 0x000000be, 0x00000000, 0x000000bf,
        0x3f800000, 0x000000c0, 0x00000000, 0x000000c1, 0x3f800000, 0x000000c2, 0x00000000, 0x000000c3,
        0x3f800000, 0x000000c4, 0x00000000, 0x000000c5, 0x3f800000, 0x000000c6, 0x00000000, 0x000000c7,
        0x3f800000, 0x000000c8, 0x00000000, 0x000000c9, 0x3f800000, 0x000000ca, 0x00000000, 0x000000cb,
        0x3f800000, 0x000000cc, 0x00000000, 0x000000cd, 0x3f800000, 0x000000ce, 0x00000000, 0x000000cf,
        0x3f800000, 0x000000d0, 0x00000000, 0x000000d1, 0x3f800000, 0x000000d2, 0x00000000, 0x000000d3,
        0x3f800000, 0x0000008c, 0xaaaaaaaa, 0x0000020e, 0x00000078, 0x00000280, 0x00080008, 0x00000281,
        0xffff0000, 0x0000020c, 0x00000041, 0x00000191, 0x0000086b, 0x000002f9, 0x0000002d, 0x00000205,
        0x0000043f, 0x0000020a, 0x3f800000, 0x00000000, 0x00000000,
    ]);
    // SET_UCONFIG_REG_PAIRS TA_CS_BC_BASE_ADDR, TA_CS_BC_BASE_ADDR_HI
    ib.w.extend_from_slice(&[
        0xc003be04, 0x00000380, 0x00000000, 0x00000381, 0x00000000,
    ]);
    // SET_SH_REG_PAIRS COMPUTE_PERFCOUNT_ENABLE, COMPUTE_PGM_HI, COMPUTE_DISPATCH_PKT_ADDR_LO, COMPUTE_DISPATCH_PKT_ADDR_HI …
    ib.w.extend_from_slice(&[
        0xc029ba04, 0x0000020b, 0x00000000, 0x0000020d, code_hi, 0x0000020e, 0x00000000, 0x0000020f,
        0x00000000, 0x00000216, 0xffffffff, 0x00000217, 0xffffffff, 0x00000219, 0xffffffff, 0x0000021a,
        0xffffffff, 0x00000223, 0x00000000, 0x00000224, 0x00000000, 0x00000225, 0x00000000, 0x00000226,
        0x00000000, 0x00000227, 0x00000000, 0x0000022b, 0x00000000, 0x0000022c, 0x00000000, 0x0000022d,
        0x00000000, 0x0000022e, 0x00000000, 0x0000027d, 0x00000000, 0x00000204, 0x00000000, 0x00000205,
        0x00000000, 0x00000206, 0x00000000,
    ]);
    // SET_SH_REG_INDEX COMPUTE_DISPATCH_INTERLEAVE
    ib.w.extend_from_slice(&[
        0xc0019b00, 0x2000022f, 0x00000040,
    ]);
    // RELEASE_MEM
    ib.w.extend_from_slice(&[
        0xc0064900, 0x80000528, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    ]);
    // ACQUIRE_MEM
    ib.w.extend_from_slice(&[
        0xc0065800, 0x00022800, 0xffffffff, 0x01ffffff, 0x00000000, 0x00000000, 0x80000000, 0x00000000,
    ]);
    // SET_UCONFIG_REG SPI_GS_THROTTLE_CNTL1, SPI_GS_THROTTLE_CNTL2, SPI_ATTRIBUTE_RING_BASE, SPI_ATTRIBUTE_RING_SIZE
    ib.w.extend_from_slice(&[
        0xc0047900, 0x00000444, 0x12355123, 0x0001544d, attr_base, 0x00020015,
    ]);
    // SET_UCONFIG_REG GE_POS_RING_BASE, GE_POS_RING_SIZE, GE_PRIM_RING_BASE, GE_PRIM_RING_SIZE
    ib.w.extend_from_slice(&[
        0xc0047900, 0x00000268, pos_base, 0x00002000, prim_base, 0x0c6e07fe,
    ]);
    // UPDATE_DB_SUMMARIZER_TIMEOUT
    ib.w.extend_from_slice(&[
        0xc000ef00, 0x00000000,
    ]);
    // SET_SH_REG SPI_SHADER_USER_DATA_PS_0, SPI_SHADER_USER_DATA_PS_1
    ib.w.extend_from_slice(&[
        0xc0027600, 0x0000000c, table_lo, table_hi,
    ]);
    // SET_SH_REG SPI_SHADER_PGM_LO_HS, SPI_SHADER_PGM_HI_HS
    ib.w.extend_from_slice(&[
        0xc0027600, 0x00000104, table_lo, table_hi,
    ]);
    // SET_SH_REG SPI_SHADER_PGM_LO_GS, SPI_SHADER_PGM_HI_GS
    ib.w.extend_from_slice(&[
        0xc0027600, 0x00000084, table_lo, table_hi,
    ]);
    // EVENT_WRITE
    ib.w.extend_from_slice(&[
        0xc0004600, 0x00000019,
    ]);
    // ACQUIRE_MEM
    ib.w.extend_from_slice(&[
        0xc0065800, 0x80000000, 0xffffffff, 0x00ffffff, 0x00000000, 0x00000000, 0x0000000a, 0x0000c181,
    ]);
}

/// Exact stock GFX12 colour flush and acquire after a draw. Completion is
/// signalled by the caller's subsequent release to its label.
pub fn flush_cb_gfx12(ib: &mut Ib) {
    ib.w.extend_from_slice(&[0xc0064900, 0x8040052d, 0, 0, 0, 0, 0, 0]);
    ib.w.extend_from_slice(&[0xc0065800, 0x00022800, 0xffffffff, 0x01ffffff, 0, 0, 0x80000000, 0]);
}

#[cfg(test)]
mod attr_ring_tests {
    use super::*;

    #[test]
    fn the_attribute_ring_spans_every_shader_engine() {
        // gfx1151 (2 SEs): 2 x 1400 KiB rounded to 64 KiB, as RADV allocates.
        assert_eq!(attr_ring_bytes(2), 0x2c0000);
        assert_eq!(attr_ring_bytes(0), ATTR_RING_BYTES);
        // The size register stays one slice: MEM_SIZE = slice / 64 KiB - 1 = 0x15.
        assert_eq!((ATTR_RING_BYTES >> 16) - 1, 0x15);
    }
}
