//! GFX12 state conversion for the explicitly proved vertex-only preallocated
//! NGG form. This path is restricted to direct, single-instance, single-color
//! draws with one interpolated parameter and no active depth/stencil surface.
//! The caller supplies the compiler's preallocated vertex-input ABI proof.

use super::{CacheInvalidate, Cmp, Ib, gfx::{Gfx12Rings, flush_cb_gfx12, preamble_gfx12_with_rings},
    regmap, reemit::{Program, State}};
use std::{cell::RefCell, collections::BTreeMap, sync::{Arc, OnceLock}};

// Final register values of the exact unchained stock GFX12 RGBA16F
// interpolation capture. Keep host-only policy/defaults from RADV and
// overlay explicit guest state for the supported draw.
const STOCK_PREAMBLE_REGS: &[(u32, u32)] = &[
    (0x0b018, 0x0000ffff), // SPI_SHADER_PGM_RSRC3_PS
    (0x0b024, 0x00000080), // SPI_SHADER_PGM_HI_PS
    (0x0b030, 0x00015000), // SPI_SHADER_USER_DATA_PS_0
    (0x0b034, 0xffff8001), // SPI_SHADER_USER_DATA_PS_1
    (0x0b0c0, 0x00000007), // SPI_SHADER_REQ_CTRL_PS
    (0x0b0c8, 0x00000000), // SPI_SHADER_USER_ACCUM_PS_0
    (0x0b0cc, 0x00000000), // SPI_SHADER_USER_ACCUM_PS_1
    (0x0b0d0, 0x00000000), // SPI_SHADER_USER_ACCUM_PS_2
    (0x0b0d4, 0x00000000), // SPI_SHADER_USER_ACCUM_PS_3
    (0x0b210, 0x00015000), // SPI_SHADER_PGM_LO_GS
    (0x0b214, 0xffff8001), // SPI_SHADER_PGM_HI_GS
    (0x0b218, 0x00000080), // SPI_SHADER_PGM_HI_ES
    (0x0b21c, 0xfffffdfd), // SPI_SHADER_PGM_RSRC3_GS
    (0x0b2c8, 0x00000000), // SPI_SHADER_USER_ACCUM_ESGS_0
    (0x0b2cc, 0x00000000), // SPI_SHADER_USER_ACCUM_ESGS_1
    (0x0b2d0, 0x00000000), // SPI_SHADER_USER_ACCUM_ESGS_2
    (0x0b2d4, 0x00000000), // SPI_SHADER_USER_ACCUM_ESGS_3
    (0x0b410, 0x00015000), // SPI_SHADER_PGM_LO_HS
    (0x0b414, 0xffff8001), // SPI_SHADER_PGM_HI_HS
    (0x0b418, 0x00000080), // SPI_SHADER_PGM_HI_LS
    (0x0b41c, 0xffffffff), // SPI_SHADER_PGM_RSRC3_HS
    (0x0b4c8, 0x00000000), // SPI_SHADER_USER_ACCUM_LSHS_0
    (0x0b4cc, 0x00000000), // SPI_SHADER_USER_ACCUM_LSHS_1
    (0x0b4d0, 0x00000000), // SPI_SHADER_USER_ACCUM_LSHS_2
    (0x0b4d4, 0x00000000), // SPI_SHADER_USER_ACCUM_LSHS_3
    (0x0b810, 0x00000000), // COMPUTE_START_X
    (0x0b814, 0x00000000), // COMPUTE_START_Y
    (0x0b818, 0x00000000), // COMPUTE_START_Z
    (0x0b82c, 0x00000000), // COMPUTE_PERFCOUNT_ENABLE
    (0x0b834, 0x00000080), // COMPUTE_PGM_HI
    (0x0b838, 0x00000000), // COMPUTE_DISPATCH_PKT_ADDR_LO
    (0x0b83c, 0x00000000), // COMPUTE_DISPATCH_PKT_ADDR_HI
    (0x0b858, 0xffffffff), // COMPUTE_DESTINATION_EN_SE0
    (0x0b85c, 0xffffffff), // COMPUTE_DESTINATION_EN_SE1
    (0x0b864, 0xffffffff), // COMPUTE_DESTINATION_EN_SE2
    (0x0b868, 0xffffffff), // COMPUTE_DESTINATION_EN_SE3
    (0x0b88c, 0x00000000), // COMPUTE_STATIC_THREAD_MGMT_SE8
    (0x0b890, 0x00000000), // COMPUTE_USER_ACCUM_0
    (0x0b894, 0x00000000), // COMPUTE_USER_ACCUM_1
    (0x0b898, 0x00000000), // COMPUTE_USER_ACCUM_2
    (0x0b89c, 0x00000000), // COMPUTE_USER_ACCUM_3
    (0x0b8ac, 0x00000000), // COMPUTE_STATIC_THREAD_MGMT_SE4
    (0x0b8b0, 0x00000000), // COMPUTE_STATIC_THREAD_MGMT_SE5
    (0x0b8b4, 0x00000000), // COMPUTE_STATIC_THREAD_MGMT_SE6
    (0x0b8b8, 0x00000000), // COMPUTE_STATIC_THREAD_MGMT_SE7
    (0x0b8bc, 0x00000040), // COMPUTE_DISPATCH_INTERLEAVE
    (0x0b9f4, 0x00000000), // COMPUTE_DISPATCH_TUNNEL
    (0x28000, 0x00000000), // DB_RENDER_CONTROL
    (0x28040, 0x00000000), // DB_GL1_INTERFACE_CONTROL
    (0x28048, 0x00000924), // DB_MEM_TEMPORAL
    (0x28064, 0x00000000), // DB_VIEWPORT_CONTROL
    (0x28068, 0x00000000), // DB_SPI_VRS_CENTER_LOCATION
    (0x28080, 0x00000000), // TA_BC_BASE_ADDR
    (0x28084, 0x00000000), // TA_BC_BASE_ADDR_HI
    (0x2808c, 0x00000101), // DB_STENCIL_OPVAL
    (0x280f8, 0x00000000), // SC_MEM_TEMPORAL
    (0x280fc, 0x00000015), // SC_MEM_SPEC_READ
    (0x28180, 0x00000000), // PA_SC_SCREEN_SCISSOR_TL
    (0x28184, 0xffffffff), // PA_SC_SCREEN_SCISSOR_BR
    (0x28204, 0x00000000), // PA_SC_WINDOW_SCISSOR_TL
    (0x28230, 0xaaaaaaaa), // PA_SC_EDGERULE
    (0x28240, 0x00000000), // PA_SC_GENERIC_SCISSOR_TL
    (0x28244, 0xffffffff), // PA_SC_GENERIC_SCISSOR_BR
    (0x282d0, 0x00000000), // PA_CL_UCP_0_X
    (0x282d4, 0x3f800000), // PA_CL_UCP_0_Y
    (0x282d8, 0x00000000), // PA_CL_UCP_0_Z
    (0x282dc, 0x3f800000), // PA_CL_UCP_0_W
    (0x282e0, 0x00000000), // PA_CL_UCP_1_X
    (0x282e4, 0x3f800000), // PA_CL_UCP_1_Y
    (0x282e8, 0x00000000), // PA_CL_UCP_1_Z
    (0x282ec, 0x3f800000), // PA_CL_UCP_1_W
    (0x282f0, 0x00000000), // PA_CL_UCP_2_X
    (0x282f4, 0x3f800000), // PA_CL_UCP_2_Y
    (0x282f8, 0x00000000), // PA_CL_UCP_2_Z
    (0x282fc, 0x3f800000), // PA_CL_UCP_2_W
    (0x28300, 0x00000000), // PA_CL_UCP_3_X
    (0x28304, 0x3f800000), // PA_CL_UCP_3_Y
    (0x28308, 0x00000000), // PA_CL_UCP_3_Z
    (0x2830c, 0x3f800000), // PA_CL_UCP_3_W
    (0x28310, 0x00000000), // PA_CL_UCP_4_X
    (0x28314, 0x3f800000), // PA_CL_UCP_4_Y
    (0x28318, 0x00000000), // PA_CL_UCP_4_Z
    (0x2831c, 0x3f800000), // PA_CL_UCP_4_W
    (0x28320, 0x00000000), // PA_CL_UCP_5_X
    (0x28324, 0x3f800000), // PA_CL_UCP_5_Y
    (0x28328, 0x00000000), // PA_CL_UCP_5_Z
    (0x2832c, 0x3f800000), // PA_CL_UCP_5_W
    (0x28330, 0x00000000), // PA_CL_PROG_NEAR_CLIP_Z
    (0x28334, 0x3f800000), // PA_RATE_CNTL
    (0x28338, 0x00000000), // register
    (0x2833c, 0x3f800000), // register
    (0x28340, 0x00000000), // register
    (0x28344, 0x3f800000), // register
    (0x28348, 0x00000000), // register
    (0x2834c, 0x3f800000), // register
    (0x28358, 0x00000000), // PA_SC_SCREEN_EXTENT_CONTROL
    (0x2835c, 0x00000000), // PA_SC_TILE_STEERING_OVERRIDE
    (0x283e0, 0x00000000), // PA_SC_VRS_INFO
    (0x28410, 0x00800004), // CB_RMI_GL2_CACHE_CONTROL
    (0x28644, 0x0000086b), // SPI_INTERP_CONTROL_0
    (0x286e4, 0x00000004), // SPI_BARYC_SSAA_CNTL
    (0x28750, 0x000000ff), // SX_PS_DOWNCONVERT_CONTROL
    (0x287d4, 0x00000000), // PA_CL_POINT_X_RAD
    (0x287d8, 0x00000000), // PA_CL_POINT_Y_RAD
    (0x287dc, 0x00000000), // PA_CL_POINT_SIZE
    (0x287e0, 0x00000000), // PA_CL_POINT_CULL_RAD
    (0x28814, 0x0000043f), // PA_CL_VTE_CNTL
    (0x28820, 0x00000000), // PA_CL_NANINF_CNTL
    (0x28824, 0x00000000), // PA_SU_LINE_STIPPLE_CNTL
    (0x28828, 0x3f800000), // PA_SU_LINE_STIPPLE_SCALE
    (0x2882c, 0x00000000), // PA_SU_PRIM_FILTER_CNTL
    (0x28830, 0x00000041), // PA_SU_SMALL_PRIM_FILTER_CNTL
    (0x28838, 0x00000078), // PA_CL_NGG_CNTL
    (0x2883c, 0x00000000), // PA_SU_OVER_RASTERIZATION_CNTL
    (0x28840, 0x00000002), // PA_STEREO_CNTL
    (0x28a00, 0x00080008), // PA_SU_POINT_SIZE
    (0x28a04, 0xffff0000), // PA_SU_POINT_MINMAX
    (0x28a18, 0x42800000), // VGT_HOS_MAX_TESS_LEVEL
    (0x28a1c, 0x00000000), // VGT_HOS_MIN_TESS_LEVEL
    (0x28a50, 0x00000000), // GE_SE_ENHANCE
    (0x28a70, 0x00000000), // GE_IA_ENHANCE
    (0x28a80, 0x00000000), // GE_WD_ENHANCE
    (0x28a9c, 0x00000000), // VGT_REUSE_OFF
    (0x28aa0, 0x00000000), // VGT_DRAW_PAYLOAD_CNTL
    (0x28abc, 0x00000000), // DB_HTILE_SURFACE
    (0x28b50, 0xd8808080), // VGT_TESS_DISTRIBUTION
    (0x28b98, 0x00000000), // PA_SC_HIS_INFO
    (0x28bc0, 0x00000000), // PA_SC_HISZ_RENDER_OVERRIDE
    (0x28be4, 0x0000002d), // PA_SU_VTX_CNTL
    (0x28c40, 0x00000800), // PA_SC_BINNER_OUTPUT_TIMEOUT_COUNTER
    (0x28c48, 0x01ff00fe), // PA_SC_BINNER_CNTL_1
    (0x28c4c, 0x00800000), // PA_SC_BINNER_CNTL_2
    (0x28c50, 0x00000040), // PA_SC_NGG_MODE_CNTL
    (0x28c58, 0x00000001), // PA_SC_SHADER_CONTROL
    (0x28f00, 0x00000024), // CB_MEM0_INFO
    (0x28f04, 0x00000024), // CB_MEM1_INFO
    (0x28f08, 0x00000024), // CB_MEM2_INFO
    (0x28f0c, 0x00000024), // CB_MEM3_INFO
    (0x28f10, 0x00000024), // CB_MEM4_INFO
    (0x28f14, 0x00000024), // CB_MEM5_INFO
    (0x28f18, 0x00000024), // CB_MEM6_INFO
    (0x28f1c, 0x00000024), // CB_MEM7_INFO
    (0x30924, 0x00000000), // GE_MIN_VTX_INDX
    (0x30928, 0x00000000), // GE_INDX_OFFSET
    (0x3092c, 0x00000004), // GE_MULTI_PRIM_IB_RESET_EN
    (0x30950, 0x7f9a80e1), // GE_GS_THROTTLE
    (0x30964, 0xffffffff), // GE_MAX_VTX_INDX
    (0x30968, 0x00000000), // VGT_INSTANCE_BASE_ID
    (0x3097c, 0x00000000), // GE_STEREO_CNTL
    (0x30980, 0x00000000), // GE_USER_VGPR_EN
    (0x3098c, 0x00000000), // GE_VRS_RATE
    (0x309a0, 0x80000078), // GE_POS_RING_BASE
    (0x309a4, 0x00002000), // GE_POS_RING_SIZE
    (0x309a8, 0x800000b8), // GE_PRIM_RING_BASE
    (0x309ac, 0x0c6e07fe), // GE_PRIM_RING_SIZE
    (0x309b4, 0x00000000), // VGT_PRIMITIVEID_RESET
    (0x30a00, 0x00000000), // PA_SU_LINE_STIPPLE_VALUE
    (0x30a04, 0x00000000), // PA_SC_LINE_STIPPLE_STATE
    (0x30e00, 0x00000000), // TA_CS_BC_BASE_ADDR
    (0x30e04, 0x00000000), // TA_CS_BC_BASE_ADDR_HI
    (0x31110, 0x12355123), // SPI_GS_THROTTLE_CNTL1
    (0x31114, 0x0001544d), // SPI_GS_THROTTLE_CNTL2
    (0x31118, 0x80000020), // SPI_ATTRIBUTE_RING_BASE
    (0x3111c, 0x00020015), // SPI_ATTRIBUTE_RING_SIZE
    (0x31128, 0x00008a4d), // SPI_GRP_LAUNCH_GUARANTEE_ENABLE
    (0x3112c, 0x00401123), // SPI_GRP_LAUNCH_GUARANTEE_CTRL
];

const STOCK_DRAW_REGS: &[(u32, u32)] = &[
    (0x0b01c, 0x000307ff), // SPI_SHADER_PGM_RSRC4_PS
    (0x0b020, 0x00000002), // SPI_SHADER_PGM_LO_PS
    (0x0b028, 0x000cc002), // SPI_SHADER_PGM_RSRC1_PS
    (0x0b02c, 0x00000004), // SPI_SHADER_PGM_RSRC2_PS
    (0x0b0c4, 0x00000800), // SPI_SHADER_GS_OUT_CONFIG_PS
    (0x0b220, 0x027f0bff), // SPI_SHADER_PGM_RSRC4_GS
    (0x0b224, 0x00000000), // SPI_SHADER_PGM_LO_ES
    (0x0b228, 0x000c0002), // SPI_SHADER_PGM_RSRC1_GS
    (0x0b22c, 0x00000004), // SPI_SHADER_PGM_RSRC2_GS
    (0x0b230, 0x00000000), // SPI_SHADER_USER_DATA_GS_0
    (0x0b234, 0x00000000), // SPI_SHADER_USER_DATA_GS_1
    (0x2800c, 0x00001000), // DB_RENDER_OVERRIDE
    (0x28010, 0x08000000), // DB_RENDER_OVERRIDE2
    (0x28018, 0x00000000), // DB_Z_INFO
    (0x2801c, 0x20000000), // DB_STENCIL_INFO
    (0x28060, 0x00000000), // DB_COUNT_CONTROL
    (0x28064, 0x00000001), // DB_VIEWPORT_CONTROL
    (0x2806c, 0x00000010), // DB_SHADER_CONTROL
    (0x28070, 0x00700770), // DB_DEPTH_CONTROL
    (0x28078, 0x00110000), // DB_EQAA
    (0x2807c, 0x00018700), // DB_ALPHA_TO_MASK
    (0x28184, 0x021c0780), // PA_SC_SCREEN_SCISSOR_BR
    (0x28204, 0x00000000), // PA_SC_WINDOW_SCISSOR_TL
    (0x28208, 0x021b077f), // PA_SC_WINDOW_SCISSOR_BR
    (0x2820c, 0x0000ffff), // PA_SC_CLIPRECT_RULE
    (0x28234, 0x0010003c), // PA_SU_HARDWARE_SCREEN_OFFSET
    (0x28250, 0x00000000), // PA_SC_VPORT_SCISSOR_0_TL
    (0x28254, 0x021b077f), // PA_SC_VPORT_SCISSOR_0_BR
    (0x283d0, 0x00000000), // PA_SC_VRS_OVERRIDE_CNTL
    (0x2842c, 0x42f29f4a), // PA_CL_GB_VERT_CLIP_ADJ
    (0x28430, 0x3f800000), // PA_CL_GB_VERT_DISC_ADJ
    (0x28434, 0x42088889), // PA_CL_GB_HORZ_CLIP_ADJ
    (0x28438, 0x3f800000), // PA_CL_GB_HORZ_DISC_ADJ
    (0x2843c, 0x44700000), // PA_CL_VPORT_XSCALE
    (0x28440, 0x44700000), // PA_CL_VPORT_XOFFSET
    (0x28444, 0x43870000), // PA_CL_VPORT_YSCALE
    (0x28448, 0x43870000), // PA_CL_VPORT_YOFFSET
    (0x2844c, 0x3f800000), // PA_CL_VPORT_ZSCALE
    (0x28450, 0x00000000), // PA_CL_VPORT_ZOFFSET
    (0x28454, 0x00000000), // PA_SC_VPORT_ZMIN_0
    (0x28458, 0x3f800000), // PA_SC_VPORT_ZMAX_0
    (0x28640, 0x00000000), // SPI_PS_IN_CONTROL
    (0x28648, 0x00000001), // SPI_SHADER_IDX_FORMAT
    (0x2864c, 0x00000004), // SPI_SHADER_POS_FORMAT
    (0x28650, 0x00000000), // SPI_SHADER_Z_FORMAT
    (0x28654, 0x00000004), // SPI_SHADER_COL_FORMAT
    (0x28658, 0x00000000), // SPI_BARYC_CNTL
    (0x2865c, 0x00000002), // SPI_PS_INPUT_ENA
    (0x28660, 0x00000002), // SPI_PS_INPUT_ADDR
    (0x28664, 0x00000000), // SPI_PS_INPUT_CNTL_0
    (0x28754, 0x00000001), // SX_PS_DOWNCONVERT
    (0x28758, 0x00000000), // SX_BLEND_OPT_EPSILON
    (0x2875c, 0x00000000), // SX_BLEND_OPT_CONTROL
    (0x28760, 0x06000600), // SX_MRT0_BLEND_OPT
    (0x28764, 0x06000600), // SX_MRT1_BLEND_OPT
    (0x28768, 0x06000600), // SX_MRT2_BLEND_OPT
    (0x2876c, 0x06000600), // SX_MRT3_BLEND_OPT
    (0x28770, 0x06000600), // SX_MRT4_BLEND_OPT
    (0x28774, 0x06000600), // SX_MRT5_BLEND_OPT
    (0x28778, 0x06000600), // SX_MRT6_BLEND_OPT
    (0x2877c, 0x06000600), // SX_MRT7_BLEND_OPT
    (0x28780, 0x00000000), // CB_BLEND0_CONTROL
    (0x28784, 0x00000000), // CB_BLEND1_CONTROL
    (0x28788, 0x00000000), // CB_BLEND2_CONTROL
    (0x2878c, 0x00000000), // CB_BLEND3_CONTROL
    (0x28790, 0x00000000), // CB_BLEND4_CONTROL
    (0x28794, 0x00000000), // CB_BLEND5_CONTROL
    (0x28798, 0x00000000), // CB_BLEND6_CONTROL
    (0x2879c, 0x00000000), // CB_BLEND7_CONTROL
    (0x287fc, 0x00000080), // GE_MAX_OUTPUT_PER_SUBGROUP
    (0x28810, 0x01080000), // PA_CL_CLIP_CNTL
    (0x28818, 0x00000000), // PA_CL_VS_OUT_CNTL
    (0x2881c, 0x00000240), // PA_SU_SC_MODE_CNTL
    (0x28848, 0x00000000), // PA_CL_VRS_CNTL
    (0x28850, 0x0000000f), // CB_TARGET_MASK
    (0x28854, 0x0000000f), // CB_SHADER_MASK
    (0x28858, 0x00cc0010), // CB_COLOR_CONTROL
    (0x28a08, 0x00000008), // PA_SU_LINE_CNTL
    (0x28a0c, 0x00ff0000), // PA_SC_LINE_STIPPLE
    (0x28a44, 0x00000002), // PA_SC_LINE_STIPPLE_RESET
    (0x28a48, 0x00000022), // PA_SC_MODE_CNTL_0
    (0x28a4c, 0x060201bc), // PA_SC_MODE_CNTL_1
    (0x28a98, 0x04000000), // VGT_SHADER_STAGES_EN
    (0x28aa0, 0x00000040), // VGT_DRAW_PAYLOAD_CNTL
    (0x28b3c, 0x00000004), // VGT_GS_INSTANCE_CNT
    (0x28b4c, 0x00000001), // GE_NGG_SUBGRP_CNTL
    (0x28b78, 0x00000000), // PA_SU_POLY_OFFSET_DB_FMT_CNTL
    (0x28b7c, 0x00000000), // PA_SU_POLY_OFFSET_CLAMP
    (0x28b80, 0x00000000), // PA_SU_POLY_OFFSET_FRONT_SCALE
    (0x28b84, 0x00000000), // PA_SU_POLY_OFFSET_FRONT_OFFSET
    (0x28b88, 0x00000000), // PA_SU_POLY_OFFSET_BACK_SCALE
    (0x28b8c, 0x00000000), // PA_SU_POLY_OFFSET_BACK_OFFSET
    (0x28b94, 0x00000000), // PA_SC_HIZ_INFO
    (0x28bbc, 0x00000002), // PA_SC_HISZ_CONTROL
    (0x28bdc, 0x00000000), // PA_SC_LINE_CNTL
    (0x28be0, 0x00000000), // PA_SC_AA_CONFIG
    (0x28bf0, 0x00000000), // PA_SC_CENTROID_PRIORITY_0
    (0x28bf4, 0x00000000), // PA_SC_CENTROID_PRIORITY_1
    (0x28bf8, 0x00000000), // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0
    (0x28c08, 0x00000000), // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y0_0
    (0x28c18, 0x00000000), // PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y1_0
    (0x28c28, 0x00000000), // PA_SC_AA_SAMPLE_LOCS_PIXEL_X1Y1_0
    (0x28c38, 0xffffffff), // PA_SC_AA_MASK_X0Y0_X1Y0
    (0x28c3c, 0xffffffff), // PA_SC_AA_MASK_X0Y1_X1Y1
    (0x28c44, 0x19fc0130), // PA_SC_BINNER_CNTL_0
    (0x28c54, 0x00100000), // PA_SC_CONSERVATIVE_RASTERIZATION_CNTL
    (0x28c5c, 0x00000000), // PA_SC_SAMPLE_PROPERTIES
    (0x28c60, 0x01002000), // CB_COLOR0_BASE
    (0x28c64, 0x00000000), // CB_COLOR0_VIEW
    (0x28c68, 0x00000000), // CB_COLOR0_VIEW2
    (0x28c6c, 0x00000000), // CB_COLOR0_ATTRIB
    (0x28c70, 0x10000004), // CB_COLOR0_FDCC_CONTROL
    (0x28c78, 0x077f021b), // CB_COLOR0_ATTRIB2
    (0x28c7c, 0x01000000), // CB_COLOR0_ATTRIB3
    (0x28e40, 0x00000080), // CB_COLOR0_BASE_EXT
    (0x28ec0, 0x0006070c), // CB_COLOR0_INFO
    (0x28ec4, 0x00000000), // CB_COLOR1_INFO
    (0x28ec8, 0x00000000), // CB_COLOR2_INFO
    (0x28ecc, 0x00000000), // CB_COLOR3_INFO
    (0x28ed0, 0x00000000), // CB_COLOR4_INFO
    (0x28ed4, 0x00000000), // CB_COLOR5_INFO
    (0x28ed8, 0x00000000), // CB_COLOR6_INFO
    (0x28edc, 0x00000000), // CB_COLOR7_INFO
    (0x30908, 0x00000004), // VGT_PRIMITIVE_TYPE
    (0x3096c, 0xa0010080), // GE_CNTL
    (0x30988, 0x00000000), // VGT_PRIMITIVEID_EN
    (0x3098c, 0x00000000), // GE_VRS_RATE
    (0x30998, 0x00000002), // VGT_GS_OUT_PRIM_TYPE
];

/// Host target layout for the proved GFX12 RGBA16F class. The caller
/// verifies the backing identity, format, allocation and layout before emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColorLayout {
    /// Tight width*8-byte rows.
    Linear,
    /// Tight packed A2B10G10R10 scanout rows with FDCC disabled.
    LinearRgb10,
    /// A mapped linear colour view with a translated GFX12 CB_COLOR_INFO word.
    LinearColour { info: u32, bytes: u8 },
    /// Calibrated optimal SW_64KB allocation for the 1920x540 class.
    Optimal64Kb,
    /// Calibrated optimal 4K colour allocation.
    OptimalDcc64Kb(ResolvedDccColour),
}

/// The guest DCC register identity paired with the actual 4K host attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedDccColour {
    guest_meta: u64,
    host_va: u64,
}

impl ResolvedDccColour {
    /// # Safety
    /// The caller must establish the current guest binding and clear state,
    /// validate the GFX12 backing at `host_va`, and retain both until the
    /// submitted work retires. `guest_meta` identifies the binding.
    pub unsafe fn new(guest_meta: u64, host_va: u64) -> Self {
        Self { guest_meta, host_va }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColorTarget {
    pub va: u64,
    pub width: u32,
    pub height: u32,
    pub layout: ColorLayout,
}

impl ColorTarget {
    pub fn bytes_per_pixel(self) -> u64 {
        match self.layout {
            ColorLayout::LinearRgb10 => 4,
            ColorLayout::LinearColour { bytes, .. } => u64::from(bytes),
            _ => 8,
        }
    }
}

fn scissor(r: impl Fn(u32) -> u32, width: u32, height: u32) -> Result<([u32; 2], [u32; 2]), String> {
    if r(0x28200) != 0 {
        return Err("GFX12 window offset is unproved".into());
    }
    let mut lo = [0, 0];
    let mut hi = [width, height];
    // Guest rectangles use exclusive BR, and the guest TL disable bit is
    // separate from its coordinate. The GFX12 window/vport BR is inclusive.
    for (tl, br) in [(0x28030, 0x28034), (0x28204, 0x28208), (0x28240, 0x28244), (0x28250, 0x28254)] {
        let tl = r(tl);
        let br = r(br);
        lo[0] = lo[0].max(tl & 0x7fff);
        lo[1] = lo[1].max((tl >> 16) & 0x7fff);
        hi[0] = hi[0].min(br & 0x7fff);
        hi[1] = hi[1].min((br >> 16) & 0x7fff);
    }
    if lo[0] >= hi[0] || lo[1] >= hi[1] {
        return Err("GFX12 empty scissor".into());
    }
    Ok((lo, hi))
}

fn pair(x: u32, y: u32) -> u32 {
    x | y << 16
}

fn host_owned(a: u32) -> bool {
    matches!(a,
        0xb000..=0xbfff | 0x28c60..=0x28efc |
        0x28000 | 0x28004 | 0x28008 | 0x28014 | 0x2801c | 0x28038 |
        0x28040..=0x28078 | 0x28430 | 0x28434 | 0x28800 | 0x28abc |
        0x28210..=0x2822c | 0x2836c | 0x2840c | 0x28454..=0x285bc |
        0x282d8..=0x2834c | 0x28b50 | 0x28b78 |
        0x28830 | 0x28840 | 0x28a48 | 0x28a4c | 0x28b70 | 0x28c44 | 0x28c48 | 0x28c4c | 0x28c50 |
        0x28b6c | 0x28b7c | 0x28b80..=0x28b8c |
        0x28644..=0x286c0 | 0x286d4 | 0x286e0 | 0x28814 |
        0x28030 | 0x28034 | 0x28204 | 0x28208 | 0x28240..=0x282cc |
        0x28234 | 0x28238 | 0x2823c | 0x28424 | 0x286c4 | 0x286d8 |
        0x28780..=0x2879c | 0x28a44 | 0x28aac | 0x28a98 | 0x28b54 |
        0x28b90 | 0x287fc | 0x28b4c | 0x3096c)
}

fn allowed_lost(a: u32, lost: u32) -> bool {
    // KEEP_TOGETHER_ENABLE and the guest small-primitive-filter hint have
    // no counterpart. The admitted draw does not depend on those hints.
    matches!((a, lost), (0x28814, 0x0100_0000) | (0x28830, 0x20))
}

fn validate_guest(r: impl Fn(u32) -> u32, target: ColorTarget, count: u32, depth_only: bool) -> Result<(), String> {
    let dcc = matches!(target.layout, ColorLayout::OptimalDcc64Kb(_));
    match target.layout {
        ColorLayout::Optimal64Kb if (target.width, target.height) != (1920, 540) || target.va & 0xffff != 0 =>
            return Err("GFX12 optimal color extent or address outside the proved class".into()),
        ColorLayout::OptimalDcc64Kb(proof) => {
            if (target.width, target.height) != (3840, 2160) || target.va & 0xffff != 0 || depth_only {
                return Err("GFX12 DCC color extent or address outside the calibrated class".into());
            }
            let guest_meta = u64::from(r(0x28c94)) << 8 | u64::from(r(0x28ea0) & 0xff) << 40;
            if guest_meta == 0 || guest_meta != proof.guest_meta || target.va != proof.host_va {
                return Err("GFX12 DCC resolved attachment proof does not match the metadata or allocation".into());
            }
        }
        _ => {}
    }
    let primitive = r(0x30908);
    let list = primitive == 4 && count != 0 && count <= 128 && count % 3 == 0;
    // Stock gfx1201 captured the identical rectangle as a four-vertex strip:
    // only VGT_PRIMITIVE_TYPE and the draw packet's vertex count differ.
    let strip = primitive == 6 && count == 4;
    if !strip && (dcc || !list) {
        return Err("GFX12 requires a direct triangle list or calibrated four-vertex strip".into());
    }
    // The GFX10.3 passthrough, wave64 and original subgroup settings of the
    // proved vertex-only form. Other stages and preallocation are separate proofs.
    if r(0x28b54) != 0x0200_2000 || r(0x3096c) != 0x8040
        || r(0x28a44) != 0x1002_0040 || r(0x28b4c) != 1
        || r(0x28a98) != 0 || r(0x28b90) != 0
    {
        return Err("GFX12 guest NGG state is outside the preallocated vertex-only form".into());
    }
    if depth_only {
        // The first depth-only class preserves stencil, with no HTILE,
        // queries, depth bounds or programmable depth/stencil exports.
        let control = r(0x28800);
        if r(0x28040) & 0x200f_000f != 3 || r(0x28044) & 1 == 0
            || r(0x28008) != 0 || r(0x28000) != 0 || r(0x28004) != 0
            || control & !0x76 != 0 || control & 6 != 6
            || r(0x28238) != 0 || r(0x2823c) != 0xf || r(0x28714) != 4
            || r(0x28710) != 0 || r(0x2880c) != 0x10
            || r(0x2800c) != 0 || r(0x28010) != 0
        {
            return Err("GFX12 D32S8 depth-only state outside the proved class".into());
        }
    } else {
        if r(0x28040) & 3 != 0 || r(0x28044) & 1 != 0 || r(0x28000) != 0 {
            return Err("GFX12 depth/stencil surface or clear".into());
        }
        // COL_FORMAT 4 enables just export 0. Stale masks on other targets
        // cannot create an export and must not veto this single-target draw.
        if r(0x28238) & r(0x2823c) & 0xf != 0xf || r(0x28714) != 4 || r(0x28710) != 0
            || r(0x28808) != 0x00cc_0010 || r(0x2880c) != 0x10
            || if dcc { r(0x28780) != 0x6501_0501 } else { r(0x28780) & (1 << 30) != 0 }
        {
            return Err("GFX12 blend or RGBA16F export state outside calibrated class".into());
        }
        let cb = r(0x28c70);
        let dims = r(0x28ec0);
        let expected_cb = match target.layout {
            ColorLayout::LinearRgb10 => 0x0000_8024,
            ColorLayout::OptimalDcc64Kb(_) => 0x1004_0730,
            _ => 0x0004_0730,
        };
        if cb != expected_cb
            || dcc && r(0x28c78) != 0x0018_0028
            || r(0x28c6c) != 0 || r(0x28ee0) & 0x1fff != 0
            || r(0x28ee0) >> 24 & 3 != 1
            || dims >> 28 != 0 || (dims & 0x3fff) + 1 != target.height
            || (dims >> 14 & 0x3fff) + 1 != target.width
            || target.width == 0 || target.height == 0 || u64::from(target.width) * target.bytes_per_pixel() % 256 != 0 || target.va & 0xff != 0
        {
            return Err("GFX12 color target is outside the proved one-layer colour class".into());
        }
    }
    if r(0x286d8) != 1 || r(0x286cc) != 2 || r(0x286d0) != 2
        || r(0x286d4) != 1 || r(0x286c4) != 0 || r(0x2881c) != 0
        || r(0x28644) != 0 || r(0x286e0) != 0x0100_0000
    {
        return Err("GFX12 requires one perspective-center interpolated parameter".into());
    }
    // No MSAA or user clip planes; the guest's near/far clip enables remain
    // in the converted register. Fill triangles only, no culling or offset.
    if r(0x28be0) != 0 || r(0x28810) & !((1 << 19) | (1 << 26) | (1 << 27)) != 0
        || r(0x28810) & (1 << 19) == 0
        || r(0x28708) != 1 || r(0x2870c) != 4
        || r(0x28b70) & 1 != 0 || r(0x28c4c) & !0x6000 != 0
        || r(0x28830) & !0x20 != 1 || r(0x28840) & !0x0400_0000 != 0
        || r(0x28a48) != 2 || r(0x28a4c) != 0x0602_0000
        || r(0x28814) & !0x0100_0248 != 0
        || r(0x28814) & 0x240 != 0x240 || r(0x2820c) != 0xffff
    {
        return Err("GFX12 raster state is outside the proved fill-triangle class".into());
    }
    let viewport = [r(0x2843c), r(0x28440), r(0x28444), r(0x28448), r(0x2844c), r(0x28450)].map(f32::from_bits);
    if viewport.iter().any(|v| !v.is_finite()) || viewport[0] == 0.0 || viewport[2] == 0.0
        || [0x28be8, 0x28bec, 0x28bf0, 0x28bf4].iter().any(|&a| {
            let v = f32::from_bits(r(a));
            !v.is_finite() || v <= 0.0
        })
    {
        return Err("GFX12 invalid viewport or guard band".into());
    }
    Ok(())
}

/// Convert the narrow GFX12 state; no graphics work is submitted here.
/// The caller must additionally prove the draw is non-indexed, unpredicated,
/// uses one instance and only the vertex ID, and has no shader memory writes.
pub fn preallocated_state(
    guest: &[(u32, u32)], target: ColorTarget, es: &Program, ps: &Program,
    es_bytes: u32, ps_bytes: u32, count: u32,
) -> Result<State, String> {
    prepare_preallocated_draw(guest, target, count)?.bind(target, es, ps, es_bytes, ps_bytes)
}

/// Validated fixed-function state for one resolved preallocated draw.
/// Target extent, layout and guest register proof are held through rebinding.
#[derive(Clone)]
pub struct PreallocatedDraw {
    state: std::sync::Arc<State>,
    target: ColorTarget,
    count: u32,
    depth_only: bool,
    bringup: bool,
}

/// Prepare fixed-function state from the actual guest draw. The same
/// caller-side launch proof required by `preallocated_state` applies.
pub fn prepare_preallocated_draw(
    guest: &[(u32, u32)], target: ColorTarget, count: u32,
) -> Result<PreallocatedDraw, String> {
    prepare_observing(guest, target, count, false, |_| {})
}

/// Experimental standalone route. A register observation can limit
/// fidelity, but only a missing executable binding or memory proof blocks it.
pub fn prepare_bringup_draw(
    guest: &[(u32, u32)], target: ColorTarget, count: u32,
) -> Result<PreallocatedDraw, String> {
    if matches!(target.layout, ColorLayout::OptimalDcc64Kb(_)) {
        return Err("GFX12 DCC colour draw quarantined".into());
    }
    let guest: BTreeMap<u32, u32> = guest.iter().copied().collect();
    let read = |addr| guest.get(&addr).copied().unwrap_or(0);
    prepare_fixed(guest.iter().filter(|&(a, _)| !host_owned(*a)).map(|(&a, &v)| (a, v)),
                  read, target, count, false, true)
}

/// `prepare_bringup_draw`, memoized (REUSE-MAP P8/P31: Vulkan's stage templates and pipeline maps,
/// keyed by the registers they read). The key is every register the conversion can see: the
/// shader bank (0xB000-0xBFFF: user data and program addresses, new at nearly every draw) is host
/// owned, so it is left out; the target counts by size and layout, which is what `bind` checks.
/// Whole keys are compared, a digest alone is no identity.
#[derive(Default)]
pub(crate) struct TemplateCache {
    map: std::collections::HashMap<u64, (Vec<(u32, u32)>, PreallocatedDraw)>,
}

impl TemplateCache {
    pub(crate) fn get(&mut self, guest: &[(u32, u32)], target: ColorTarget, count: u32) -> Result<PreallocatedDraw, String> {
        // (A DCC proof is tied to its address and metadata: never from the cache.)
        if matches!(target.layout, ColorLayout::OptimalDcc64Kb(_) | ColorLayout::Optimal64Kb) {
            return prepare_bringup_draw(guest, target, count);
        }
        let seen = || guest.iter().copied().filter(|&(a, _)| !(0xb000..=0xbfff).contains(&a));
        let mix = |h: u64, v: u64| (h.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
        let digest = seen().fold(mix(u64::from(target.width), u64::from(target.height)), |h, (a, v)| mix(h, u64::from(a) << 32 | u64::from(v)));
        if let Some((key, draw)) = self.map.get(&digest)
            && (draw.target.width, draw.target.height, draw.target.layout) == (target.width, target.height, target.layout)
            && seen().eq(key.iter().copied())
        {
            return Ok(PreallocatedDraw { target, count, ..draw.clone() });
        }
        let draw = prepare_bringup_draw(guest, target, count)?;
        if self.map.len() >= 4096 {
            self.map.clear();
        }
        self.map.insert(digest, (seen().collect(), draw.clone()));
        Ok(draw)
    }
}

pub(crate) fn warn_bringup(message: String) {
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let mut seen = SEEN.get_or_init(Default::default).lock().unwrap();
    if seen.len() < 128 && seen.insert(message.clone()) {
        eprintln!("GFX12 draw warning: {message}");
    }
}

fn prepare_observing(
    guest: &[(u32, u32)], target: ColorTarget, count: u32, depth_only: bool, on_read: impl Fn(u32),
) -> Result<PreallocatedDraw, String> {
    // Retain the existing guest-state admission rules for unknown registers
    // and active unsupported guest features before converting to GFX12.
    let (legacy, report) = State::from_guest(guest.iter().copied());
    for &(addr, ..) in &report.lost {
        on_read(addr);
    }
    for &(addr, _) in &report.unknown {
        on_read(addr);
    }
    report.admit_with_reader(|addr| {
        on_read(addr);
        legacy.regs.get(&addr).copied().unwrap_or(0)
    })?;
    let guest: BTreeMap<u32, u32> = guest.iter().copied().collect();
    let fixed = guest.iter().filter_map(|(&addr, &value)| {
        if host_owned(addr) || depth_only && matches!(addr, 0x2842c | 0x28710 | 0x28714 | 0x28808) {
            return None;
        }
        on_read(addr);
        Some((addr, value))
    });
    prepare_fixed(fixed, |addr| {
        on_read(addr);
        guest.get(&addr).copied().unwrap_or(0)
    }, target, count, depth_only, false)
}

fn prepare_fixed(
    fixed: impl Iterator<Item = (u32, u32)>, r: impl Fn(u32) -> u32 + Copy, target: ColorTarget, count: u32, depth_only: bool, bringup: bool,
) -> Result<PreallocatedDraw, String> {
    if let Err(error) = validate_guest(r, target, count, depth_only) {
        if !bringup {
            return Err(error);
        }
        warn_bringup(error);
    }
    let mut state = State::default();
    state.regs.extend(STOCK_DRAW_REGS.iter().copied());
    for (a, v) in fixed {
        if v == 0 {
            continue;
        }
        if bringup {
            match regmap::fields_gfx12(a, v) {
                Ok(Some(w)) => {
                    if w.lost != 0 {
                        warn_bringup(format!("register {a:#x} loses bits {:#x}", w.lost));
                    }
                    state.set(w.addr, &[w.value]);
                }
                _ => warn_bringup(format!("untranslated register {a:#x}")),
            }
            continue;
        }
        match regmap::fields_gfx12(a, v) {
            Ok(Some(w)) if w.lost == 0 || allowed_lost(a, w.lost) => {
                let dynamic = matches!(a, 0x2843c..=0x28450 | 0x282d0 | 0x282d4 | 0x28be8..=0x28bf4 | 0x28810 | 0x30908);
                if dynamic || state.regs.get(&w.addr) == Some(&w.value) {
                    state.set(w.addr, &[w.value]);
                } else if STOCK_PREAMBLE_REGS.iter().any(|&(addr, value)| addr == w.addr && value == w.value) {
                    // The exact context preamble supplies this invariant.
                } else {
                    return Err(format!("GFX12 unmapped stock state at {a:#x} -> {:#x} = {:#x}", w.addr, w.value));
                }
            },
            Ok(None) => return Err(format!("GFX12 unproved dropped register {a:#x} = {v:#x}")),
            Ok(Some(w)) => return Err(format!("GFX12 unproved lost register bits {a:#x} = {:#x}", w.lost)),
            Err(_) if matches!(a, 0x283ac | 0x283b0) => (),
            Err(_) => return Err(format!("GFX12 unknown guest register {a:#x} = {v:#x}")),
        }
    }
    let (lo, hi) = match scissor(r, target.width, target.height) {
        Ok(scissor) => scissor,
        Err(error) if bringup => {
            warn_bringup(error);
            ([0, 0], [target.width, target.height])
        }
        Err(error) => return Err(error),
    };
    let tl = pair(lo[0], lo[1]);
    let br = pair(hi[0] - 1, hi[1] - 1);
    state.set(0x28180, &[0, pair(target.width, target.height)]);
    state.set(0x28204, &[tl, br]);
    state.set(0x28250, &[tl, br]);
    state.set(0x28234, &[r(0x28234) & 0x01ff_01ff]);
    // Write all viewport/guard-band words, including guest zeros; the
    // stock baseline must not supply a missing dynamic offset.
    state.set(0x2843c, &[r(0x2843c), r(0x28440), r(0x28444), r(0x28448), r(0x2844c), r(0x28450), r(0x282d0), r(0x282d4)]);
    state.set(0x2842c, &[r(0x28be8), r(0x28bec), r(0x28bf0), r(0x28bf4)]);
    let cb_mask = if bringup && r(0x28714) & 15 == 0 { 0 } else if bringup { r(0x28238) & r(0x2823c) & 15 } else { 15 };
    state.set(0x28850, &[cb_mask]); // CB_TARGET_MASK
    state.set(0x28854, &[cb_mask]); // CB_SHADER_MASK

    // The stock preallocated NGG state (same draw limit and vertex ABI as the
    // fixture), with one interpolant and no primitive-ID payload.
    state.set(0x28a98, &[0x0400_0000]);
    state.set(0x3096c, &[0xa001_0080]);
    state.set(0x287fc, &[128]);
    state.set(0x28b4c, &[1]);
    state.set(0x28aa0, &[0x40]);
    state.set(0x28b3c, &[4]);
    state.set(0xb0c4, &[0x800]);
    state.set(0x28640, &[0]);
    state.set(0x28644, &[0x86b]); // stock controls, no flat or point-sprite input
    state.set(0x28658, &[0]); // no front-face input in the admitted PS
    state.set(0x28664, &[0]);
    state.set(0x2881c, &[0x240]); // fill triangles, no culling or depth bias
    state.set(0x28810, &[r(0x28810) | 1 << 24]);

    // GFX12 CB layout moves bases, dimensions, info and removes separate
    // DCC/CMASK addresses. FDCC_CONTROL and ATTRIB3 are the only two stock
    // draw-state words that differ between the calibrated host layouts.
    let (fdcc, attrib3) = match target.layout {
        ColorLayout::Linear | ColorLayout::LinearRgb10 | ColorLayout::LinearColour { .. } => (0x1000_0004, 0x0100_0000),
        ColorLayout::Optimal64Kb | ColorLayout::OptimalDcc64Kb(_) => (0x1000_0044, 0x0101_8000),
    };
    state.set(0x28c60, &[0, 0, 0, 0, fdcc]);
    state.set(0x28c78, &[pair(target.height - 1, target.width - 1), attrib3]);
    // GFX12 moves FORMAT to bits 0..4. The scanout view is 2_10_10_10
    // UNORM, standard component order, with the guest's clamp bit.
    let colour_info = match target.layout {
        ColorLayout::LinearRgb10 => 0x0000_8009,
        ColorLayout::LinearColour { info, .. } => info,
        _ => 0x0006_070c,
    };
    state.set(0x28ec0, &[colour_info, 0, 0, 0, 0, 0, 0, 0]);
    state.set(0x28780, &[0; 8]);
    if bringup {
        for slot in 0..8 {
            let blend = 0x28780 + 4 * slot;
            // Stock gfx1201 used one factor pair for both RGB and alpha when
            // the guest selected the same premultiplied factors separately.
            if r(blend) == 0x6501_0501 {
                state.set(blend, &[0x4000_0501]);
                state.set(0x28760 + 4 * slot, &[0x0151_0151]);
            } else if let Some((control, opt)) = blend_gfx12(r(blend)) {
                state.set(blend, &[control]);
                state.set(0x28760 + 4 * slot, &[opt]);
            }
        }
    }
    if matches!(target.layout, ColorLayout::OptimalDcc64Kb(_)) {
        state.set(0x28780, &[0x4000_0501]);
        state.set(0x28760, &[0x0151_0151]);
        state.set(0x28414, &[0; 4]);
    }
    state.set(0x28018, &[0, 0x2000_0000]);
    state.set(0x28010, &[0x0800_0000]);
    state.set(0x28060, &[0]);
    state.set(0x28070, &[0x0070_0770]);

    if depth_only {
        // Keep the calibrated MRT0 export format and shader mask for the
        // direct PS ABI. Disable target writes independently.
        state.set(0x28654, &[4]);
        state.set(0x28850, &[0, 0xf, 0x00cc_0000]);
        state.set(0x28c60, &[0; 9]);
        state.set(0x28e40, &[0; 8]);
        state.set(0x28ec0, &[0; 8]);
        state.set(0x28070, &[r(0x28800), 0]);
    }
    if bringup {
        state.set(0x3096c, &[ge_cntl_one_wave(r(0x3096c))]);
        state.set(0x28654, &[r(0x28714) & 15]); // deliver the actual MRT0 export format
        state.set(0x2865c, &[r(0x286cc), r(0x286d0)]);
        state.set(0x28644, &[r(0x286d4) & 0x7fff]);
        state.set(0x28658, &[r(0x286e0) & 0x0113_1111]);
        // Cull, winding and interpolation controls retain their bit positions.
        // Offset coefficients and the guest KEEP_TOGETHER hint stay excluded.
        state.set(0x2881c, &[r(0x28814) & 0x00f9_07ff]);
        let num_interp = (r(0x286d8) & 63).min(32);
        state.set(0xb0c4, &[num_interp << 11]);
        for input in 0..num_interp {
            // OFFSET, default, flat and FP16 fields agree across the chips.
            // GFX10 CYL_WRAP must not become a reserved or GFX12-only bit.
            let control = r(0x28644 + input * 4) & 0x03fe_073f;
            state.set(0x28664 + input * 4, &[control]);
        }
        state.set(0x30908, &[r(0x30908)]);
    }
    Ok(PreallocatedDraw { state: std::sync::Arc::new(state), target, count, depth_only, bringup })
}

/// CB_BLEND_CONTROL and SX_MRT_BLEND_OPT for the guest's blend equation; None when it does not
/// blend. The fields are the same, but GFX12 numbers the factors past SRC_ALPHA_SATURATE two
/// lower (GFX10 has BOTH_SRC_ALPHA and BOTH_INV_SRC_ALPHA there). The SX is told to skip no
/// pixel for its colour (PRESERVE_ALL_IGNORE_NONE), which holds for every equation.
fn blend_gfx12(guest: u32) -> Option<(u32, u32)> {
    if guest & 1 << 30 == 0 {
        return None;
    }
    let half = |bits: u32| {
        let factor = |f: u32| match f & 31 { f @ 13..=20 => f - 2, f => f };
        let function = bits >> 5 & 7;
        // DST_PLUS_SRC, SRC_MINUS_DST, MIN, MAX, DST_MINUS_SRC as OPT_COMB_*.
        let opt = [1, 2, 3, 4, 5].get(function as usize).copied().unwrap_or(1);
        (factor(bits) | function << 5 | factor(bits >> 8) << 8, 0x11 | opt << 8)
    };
    let (colour, colour_opt) = half(guest);
    let separate = guest & 1 << 29 != 0;
    let (alpha, alpha_opt) = half(if separate { guest >> 16 } else { guest });
    let control = 1 << 30 | colour | if separate { 1 << 29 | alpha << 16 } else { 0 };
    Some((control, colour_opt | alpha_opt << 16))
}

/// GE_CNTL for a guest passthrough primitive shader, from the guest's (primitives in bits 0..9,
/// vertices in 9..18, both generations). The shader makes its lane masks as -1 >> (64 - count),
/// which holds for 1 to 64 of each: with larger subgroups a second wave may have no primitives
/// or no vertices, the shift of 64 then enables every lane, and the exports beyond the
/// subgroup's allocation stop the geometry engine for good.
fn ge_cntl_one_wave(guest: u32) -> u32 {
    let size = |shift: u32, least: u32| match (guest >> shift) & 0x1ff {
        n if (least..=64).contains(&n) => n,
        _ => 64,
    };
    0xa000_0000 | size(0, 1) | size(9, 3) << 9
}

const ES_USER_BASE: u32 = 0xb230;
const PS_USER_BASE: u32 = 0xb030;
const ES_USER_WORDS: usize = 12;
const PS_USER_MASK: u32 = 0x3e | (1 << 27);

pub(crate) fn ps_user_sgprs(rsrc2: u32) -> usize {
    (((rsrc2 >> 1) & 31) | ((rsrc2 >> 22) & 32)) as usize
}

pub(crate) fn ps_user_rsrc2(rsrc2: u32) -> u32 {
    rsrc2 & PS_USER_MASK
}
const CB0_BASE: u32 = 0x28c60;
const CB0_BASE_HI: u32 = 0x28e40;

// Candidate exclusions come from the conversion path: host-owned words are
// skipped by fixed-state emission, and identity copies cannot change the
// legacy report. Removing every observed read preserves the accepted path
// even when an omitted word is added or changes in a later draw.
fn unobserved_host_words(reads: &[u32]) -> Vec<u64> {
    static UNREAD: OnceLock<Vec<u64>> = OnceLock::new();
    let mut mask = UNREAD.get_or_init(|| {
        let mut mask = Vec::new();
        for addr in regmap::plain_copy_addresses().filter(|&addr| host_owned(addr)) {
            let index = (addr >> 8) as usize;
            if mask.len() <= index {
                mask.resize(index + 1, 0);
            }
            mask[index] |= 1 << (addr >> 2 & 63);
        }
        mask
    }).clone();
    for &addr in reads {
        if let Some(word) = mask.get_mut((addr >> 8) as usize) {
            *word &= !(1 << (addr >> 2 & 63));
        }
    }
    mask
}

fn fixed_words<'a>(guest: &'a [(u32, u32)], ignored: &'a [u64]) -> impl Iterator<Item = (u32, u32)> + 'a {
    guest.iter().copied().filter(|&(addr, _)| {
        addr & 3 != 0 || ignored.get((addr >> 8) as usize).is_none_or(|word| *word & (1 << (addr >> 2 & 63)) == 0)
    })
}

/// Exact fixed-state comparison for the last validated register class.
pub struct CachedPreallocatedDraw {
    count: u32,
    fixed: Vec<(u32, u32)>,
    ignored: Vec<u64>,
    draw: Arc<PreallocatedDraw>,
}

impl CachedPreallocatedDraw {
    pub fn prepare(guest: &[(u32, u32)], target: ColorTarget, count: u32) -> Result<Self, String> {
        let reads = RefCell::new(Vec::new());
        let draw = prepare_observing(guest, target, count, false, |addr| reads.borrow_mut().push(addr))?;
        let ignored = unobserved_host_words(&reads.into_inner());
        let fixed = fixed_words(guest, &ignored).collect();
        Ok(Self { count, fixed, ignored, draw: Arc::new(draw) })
    }

    pub fn prepared(&self) -> Arc<PreallocatedDraw> {
        self.draw.clone()
    }

    pub fn reuse(&self, guest: &[(u32, u32)], target: ColorTarget, count: u32) -> Option<Arc<PreallocatedDraw>> {
        let old = self.draw.target;
        (self.count == count
            && (old.width, old.height, old.layout, old.va) == (target.width, target.height, target.layout, target.va)
            && fixed_words(guest, &self.ignored).eq(self.fixed.iter().copied()))
            .then(|| self.prepared())
    }
}

impl PreallocatedDraw {
    /// Bind the actual program and colour backing with the validated geometry.
    pub fn bind(
        &self, target: ColorTarget, es: &Program, ps: &Program, es_bytes: u32, ps_bytes: u32,
    ) -> Result<State, String> {
        let alignment = match target.layout {
            ColorLayout::Linear | ColorLayout::LinearRgb10 | ColorLayout::LinearColour { .. } => 256,
            ColorLayout::Optimal64Kb | ColorLayout::OptimalDcc64Kb(_) => 65536,
        };
        if (target.width, target.height, target.layout) != (self.target.width, self.target.height, self.target.layout)
            || target.va % alignment != 0
            || matches!(target.layout, ColorLayout::OptimalDcc64Kb(proof) if target.va != proof.host_va)
        {
            return Err("GFX12 colour target changed since fixed-function preparation".into());
        }
        let es_vgprs = es.rsrc1 & 0x3f;
        let ps_vgprs = ps.rsrc1 & 0x3f;
        let ps_limit = if target.layout == ColorLayout::LinearRgb10 { 7 } else { 2 };
        let calibrated_es = es.user.len() == ES_USER_WORDS
            || (target.layout == ColorLayout::LinearRgb10 && es.user.len() == 4);
        if es.user.len() > 32 || ps.user.len() > 32 || ps.user.len() != ps_user_sgprs(ps.rsrc2)
            || (!self.bringup && (!calibrated_es || es_vgprs > 3 || ps_vgprs > ps_limit
                || ps.rsrc2 != ps_user_rsrc2(ps.rsrc2)))
            || !(1..=0xff00).contains(&es_bytes) || !(1..=0xff00).contains(&ps_bytes)
            || es.va & 0xff != 0 || ps.va & 0xff != 0
            || es.va >> 40 != ps.va >> 40
        {
            return Err("GFX12 shader allocation or user data outside validated class".into());
        }
        let mut state = State::clone(&self.state);
        if !self.depth_only {
            state.set(CB0_BASE, &[(target.va >> 8) as u32]);
            state.set(CB0_BASE_HI, &[(target.va >> 40) as u32 & 0xff]);
        }
        let prefetch = |bytes: u32| (bytes + 3 * 64).div_ceil(128).min(128);
        state.set(0xb224, &[(es.va >> 8) as u32]);
        // The host program's VGPR fields are calculated at lift placement. GFX12
        // RADV leaves the RSRC1.SGPRS field clear and encodes user data in RSRC2.
        let es_rsrc2 = if self.bringup { ps_user_rsrc2(es.rsrc2) } else { (es.user.len() as u32) << 1 };
        state.set(0xb228, &[0x000c_0000 | es_vgprs, es_rsrc2]);
        state.set(0xb220, &[0x007f_0bff | prefetch(es_bytes) << 23]);
        state.set(ES_USER_BASE, &es.user);
        state.set(0xb020, &[(ps.va >> 8) as u32]);
        state.set(0xb028, &[0x000c_c000 | ps_vgprs, ps.rsrc2]);
        state.set(0xb01c, &[0x0000_07ff | prefetch(ps_bytes) << 16]);
        state.set(PS_USER_BASE, &ps.user);
        Ok(state)
    }
}

/// The two planes in the dedicated gfx1201 D32S8 writer allocation.
/// DB addresses are relative to the allocation in the submitting VM.
pub struct D32S8Target {
    pub va: u64,
    pub size: u64,
    pub stencil_offset: u64,
}

impl D32S8Target {
    /// Overlay only the stock attachment registers. The caller supplies
    /// separately validated depth/stencil operations and retains both planes.
    pub fn bind(&self, state: &mut State) -> Result<(), String> {
        const DEPTH_BYTES: u64 = 0x00f0_0000;
        const TOTAL_BYTES: u64 = 0x012c_0000;
        let stencil_va = self.va.checked_add(self.stencil_offset)
            .ok_or("GFX12 stencil address overflow")?;
        if self.va == 0 || self.va & 0xffff != 0 || self.stencil_offset != DEPTH_BYTES
            || self.size != TOTAL_BYTES || !gfx12_va_span(self.va, TOTAL_BYTES)
        {
            return Err("GFX12 D32S8 backing outside the stock writer layout".into());
        }
        let base = |va: u64| [(va >> 8) as u32, (va >> 40) as u32 & 0xff];
        state.set(0x28004, &[0, 0]); // DB_DEPTH_VIEW, DB_DEPTH_VIEW1
        state.set(0x28010, &[0x0800_0000]); // DB_RENDER_OVERRIDE2
        state.set(0x28014, &[0x059f_09ff, 0x33, 0x2000_0031]);
        state.set(0x28020, &base(self.va)); // depth read
        state.set(0x28028, &base(self.va)); // depth write
        state.set(0x28030, &base(stencil_va)); // stencil read
        state.set(0x28038, &base(stencil_va)); // stencil write
        state.set(0x28b94, &[0, 0]); // PA_SC_HIZ_INFO, PA_SC_HIS_INFO
        Ok(())
    }
}

/// A private depth and stencil surface of any size in the 64 KiB 2D mode, without HiZ, and the
/// guest's tests on it (gfx10.3 register values).
pub struct DepthTarget {
    pub z: Option<u64>,
    pub stencil: Option<u64>,
    /// 1: D16, 3: D32.
    pub z_format: u32,
    pub width: u32,
    pub height: u32,
    /// First and last.
    pub slices: (u32, u32),
    /// DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK and _BF, DB_DEPTH_BOUNDS.
    pub control: u32,
    pub stencil_control: u32,
    pub stencil_masks: [u32; 2],
    pub bounds: [u32; 2],
}

impl DepthTarget {
    pub fn writes_z(&self) -> bool {
        self.z.is_some() && self.control & 6 == 6
    }

    fn bind(&self, state: &mut State) {
        let base = |va: Option<u64>| {
            let va = va.unwrap_or(0);
            [(va >> 8) as u32, (va >> 40) as u32 & 0xff]
        };
        // The colour-write bits on top have no counterpart; tests of a plane that is not there
        // (its base is 0) go.
        let mut control = self.control & 0x0070_07ff;
        if self.z.is_none() { control &= !0xe; }
        if self.stencil.is_none() { control &= !1; }
        let z_info = if self.z.is_some() { self.z_format | 3 << 4 } else { 0 };
        let stencil_info = 0x2000_0000 | if self.stencil.is_some() { 1 | 3 << 4 } else { 0 };
        state.set(0x28004, &[pair(self.slices.0, self.slices.1), 0]); // DB_DEPTH_VIEW, DB_DEPTH_VIEW1
        state.set(0x2800c, &[0x1000, 0x0800_0000]); // DB_RENDER_OVERRIDE, the stock draw's
        state.set(0x28014, &[pair(self.width - 1, self.height - 1), z_info, stencil_info]);
        for (address, va) in [(0x28020, self.z), (0x28028, self.z), (0x28030, self.stencil), (0x28038, self.stencil)] {
            state.set(address, &base(va)); // read and write bases of each plane
        }
        state.set(0x28050, &self.bounds);
        state.set(0x28070, &[control, self.stencil_control & 0x00ff_ffff]);
        // The guest's front and back words hold (reference, read mask, write mask, op value);
        // GFX12 has one register for each, front then back.
        let both = |shift: u32| (self.stencil_masks[0] >> shift & 255) | (self.stencil_masks[1] >> shift & 255) << 8;
        state.set(0x28088, &[both(0), both(24), both(8), both(16)]);
        state.set(0x28b94, &[0, 0]); // PA_SC_HIZ_INFO, PA_SC_HIS_INFO
    }
}

/// RADV's gfx1201 D32S8 attachment-to-transfer write visibility sequence.
pub fn flush_d32s8_gfx12(ib: &mut Ib) {
    ib.w.extend_from_slice(&[0xc0064900, 0xc0704514, 0, 0, 0, 0, 0, 0]);
    ib.w.extend_from_slice(&[0xc0065800, 0x00022000, 0xffffffff, 0x01ffffff, 0, 0, 0x80000000, 0]);
}

/// One already proved direct draw with its live programs and colour backing.
pub struct PreallocatedPieceDraw<'a> {
    pub template: &'a PreallocatedDraw,
    pub target: ColorTarget,
    pub es: &'a Program,
    pub ps: &'a Program,
    pub es_bytes: u32,
    pub ps_bytes: u32,
}

/// GPU addresses and first sequence value reserved by the piece owner.
/// The label allocation holds the final status at `label_va` and a private
/// 32-bit inter-draw scratch label eight bytes later.
#[derive(Clone, Copy)]
pub struct PreallocatedPieceContext {
    pub code_va: u64,
    pub table_va: u64,
    pub ring_va: u64,
    pub label_va: u64,
    pub first_label: u32,
}

/// Build one GFX12 IB for linear RGBA16F draws or one qualified DCC draw.
/// The caller supplies placed code, initialized rings and labels, and verified
/// resource mappings. It retains them through completion and serializes
/// reuse of both label addresses. This function
/// only emits packets. The returned sequence is the expected final label.
pub fn encode_preallocated_piece(
    ctx: PreallocatedPieceContext, draws: &[PreallocatedPieceDraw<'_>],
) -> Result<(Ib, u32), String> {
    encode_preallocated_piece_for_rings(ctx, draws, Gfx12Rings::NAVI48)
}

pub fn encode_preallocated_piece_for_rings(
    ctx: PreallocatedPieceContext, draws: &[PreallocatedPieceDraw<'_>], rings: Gfx12Rings,
) -> Result<(Ib, u32), String> {
    encode_preallocated_piece_with_depth(ctx, draws, None, rings, None)
}

/// Emit the scoped depth-only draw without a colour allocation.
pub fn encode_preallocated_d32s8_piece(
    ctx: PreallocatedPieceContext, guest: &[(u32, u32)], count: u32,
    depth: &D32S8Target, es: &Program, ps: &Program, es_bytes: u32, ps_bytes: u32,
) -> Result<(Ib, u32), String> {
    let geometry = ColorTarget { va: 0, width: 2560, height: 1440, layout: ColorLayout::Linear };
    let template = prepare_observing(guest, geometry, count, true, |_| {})?;
    encode_preallocated_piece_with_depth(ctx,
        &[PreallocatedPieceDraw { template: &template, target: geometry, es, ps, es_bytes, ps_bytes }], Some(depth), Gfx12Rings::NAVI48, None)
}

fn gfx12_va_span(start: u64, bytes: u64) -> bool {
    // CB, DB, shader and ring register fields encode at most 48 VA bits.
    let canonical = |va: u64| ((va << 16) as i64 >> 16) as u64 == va;
    bytes.checked_sub(1).and_then(|last| start.checked_add(last))
        .is_some_and(|end| canonical(start) && canonical(end) && (start >> 47) == (end >> 47))
}

/// Native bindings for a single best-effort draw. Missing attachments have
/// no base or write mask, including guest targets with quarantined DCC.
pub(crate) struct BringupBindings {
    pub colours: [Option<ColorTarget>; 8],
    pub target_mask: u32,
    pub shader_mask: u32,
    pub exports: u32,
    pub instances: u32,
    pub index: Option<(u64, u32, u32)>,
    pub indirect: Option<BringupIndirect>,
    pub param_exports: u32,
    pub depth: Option<DepthTarget>,
}

pub(crate) struct BringupIndirect {
    pub args: u64,
    pub locations: guest_gpu::ir::Locations,
    pub multi: Option<BringupIndirectMulti>,
}

pub(crate) struct BringupIndirectMulti {
    pub draw_index: Option<u32>,
    pub max_count: u32,
    pub count_address: u64,
    pub stride: u32,
}

impl BringupIndirect {
    pub(crate) fn emit(&self, ib: &mut Ib, index: Option<(u64, u32, u32)>, es_user_words: usize) {
        use guest_gpu::opcodes::op;
        let user_reg = |location: u32| {
            let start = (ES_USER_BASE - 0xb000) / 4;
            if (start..start + es_user_words as u32).contains(&location) {
                location
            } else {
                if location != 0 {
                    warn_bringup("ignoring indirect SGPR outside host ES user data".into());
                }
                0
            }
        };
        let initiator = if let Some((va, max, size)) = index {
            let index_type = match size { 1 => 2, 4 => 1, _ => 0 };
            ib.uconfig_index(0x3090c, 2, index_type);
            ib.w.extend([super::pkt3(op::INDEX_BASE, 1), va as u32, (va >> 32) as u32]);
            ib.w.extend([super::pkt3(op::INDEX_BUFFER_SIZE, 0), max]);
            0
        } else {
            2
        };
        ib.w.extend([super::pkt3(op::SET_BASE, 2), 1, self.args as u32, (self.args >> 32) as u32]);
        let vertex = user_reg(self.locations.base_vertex);
        let instance = user_reg(self.locations.start_instance);
        if let Some(multi) = &self.multi {
            let opcode = if index.is_some() { op::DRAW_INDEX_INDIRECT_MULTI } else { op::DRAW_INDIRECT_MULTI };
            let draw_index = user_reg(multi.draw_index.unwrap_or(0));
            let control = draw_index | (u32::from(draw_index != 0) << 31)
                | (u32::from(multi.count_address != 0) << 30);
            ib.w.extend([super::pkt3(opcode, 8), 0, vertex, instance, control,
                multi.max_count, multi.count_address as u32, (multi.count_address >> 32) as u32,
                multi.stride, initiator]);
        } else {
            let opcode = if index.is_some() { op::DRAW_INDEX_INDIRECT } else { op::DRAW_INDIRECT };
            ib.w.extend([super::pkt3(opcode, 3), 0, vertex, instance, initiator]);
        }
    }
}

impl BringupBindings {
    fn bind(&self, state: &mut State) {
        // GFX12 combines the pixel NUM_INTERP and the primitive shader's
        // VS_EXPORT_COUNT here. A one-interpolant fixture is not a draw ABI.
        let interpolants = state.regs[&0xb0c4];
        let exports = self.param_exports.min(32);
        let no_export = u32::from(exports == 0) << 10;
        state.set(0xb0c4, &[interpolants | no_export | exports.saturating_sub(1)]);
        let mut writable = 0;
        for (slot, target) in self.colours.iter().enumerate() {
            let slot = slot as u32;
            let cb = CB0_BASE + 0x24 * slot;
            let (va, dims, attr, info) = match target {
                Some(target) => {
                    writable |= 15 << (4 * slot);
                    let info = match target.layout {
                        ColorLayout::Linear => 0x0006_070c,
                        ColorLayout::LinearRgb10 => 0x0000_8009,
                        ColorLayout::LinearColour { info, .. } => info,
                        _ => unreachable!("bring-up only binds linear targets"),
                    };
                    (target.va, pair(target.height - 1, target.width - 1), 0x0100_0000, info)
                }
                None => (0, 0, 0, 0),
            };
            state.set(cb, &[(va >> 8) as u32, 0, 0, 0, 0x1000_0004]);
            state.set(cb + 0x18, &[dims, attr]);
            state.set(CB0_BASE_HI + 4 * slot, &[(va >> 40) as u32 & 255]);
            state.set(0x28ec0 + 4 * slot, &[info]);
        }
        // Shader exports remain live with a zero target mask, including
        // depth-only draws and draws whose colour storage is quarantined.
        state.set(0x28654, &[self.exports]);
        state.set(0x28850, &[self.target_mask & writable, self.shader_mask]);
        if let Some(depth) = &self.depth {
            depth.bind(state);
        }
    }
}

/// Where a single draw's words hold what a run of draws needs only once (DS_NATIVE_DRAW_RUNS,
/// R2 09:13): the head's cache acquire `[acquire.0, acquire.1)` (one at the run's start) and,
/// from `tail` on, the flushes, the label release and (added by the caller) the wait on it (one
/// at the run's end).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawMarks {
    pub acquire: (usize, usize),
    pub tail: usize,
}

pub(crate) fn encode_bringup_draw(
    ctx: PreallocatedPieceContext, draw: PreallocatedPieceDraw<'_>,
    rings: Gfx12Rings, bindings: &BringupBindings,
) -> Result<(Ib, u32, DrawMarks), String> {
    let mut marks = DrawMarks::default();
    let (ib, label) = encode_marked(ctx, &[draw], None, rings, Some(bindings), Some(&mut marks))?;
    Ok((ib, label, marks))
}

fn encode_preallocated_piece_with_depth(
    ctx: PreallocatedPieceContext, draws: &[PreallocatedPieceDraw<'_>], depth: Option<&D32S8Target>,
    rings: Gfx12Rings, bringup: Option<&BringupBindings>,
) -> Result<(Ib, u32), String> {
    encode_marked(ctx, draws, depth, rings, bringup, None)
}

fn encode_marked(
    ctx: PreallocatedPieceContext, draws: &[PreallocatedPieceDraw<'_>], depth: Option<&D32S8Target>,
    rings: Gfx12Rings, bringup: Option<&BringupBindings>, mut marks: Option<&mut DrawMarks>,
) -> Result<(Ib, u32), String> {
    const MAX_DRAWS: usize = 16;
    if draws.is_empty() || draws.len() > MAX_DRAWS {
        return Err("GFX12 piece requires 1 to 16 draws".into());
    }
    let last_index = (draws.len() - 1) as u32;
    let final_label = ctx.first_label.checked_add(last_index).filter(|_| ctx.first_label != 0)
        .ok_or("GFX12 piece label sequence exhausted")?;
    let inter_draw_label = ctx.label_va.checked_add(8).ok_or("GFX12 piece label address overflow")?;
    if ctx.code_va == 0 || ctx.table_va == 0 || ctx.ring_va == 0 || ctx.label_va == 0
        || (ctx.code_va | ctx.table_va) & 0xff != 0 || ctx.code_va >> 40 != ctx.table_va >> 40
        || !gfx12_va_span(ctx.code_va, 1) || !gfx12_va_span(ctx.table_va, 1)
        || ctx.ring_va & 0xffff != 0 || !gfx12_va_span(ctx.ring_va, rings.size())
        || ctx.label_va & 7 != 0 || !gfx12_va_span(ctx.label_va, 12)
    {
        return Err("GFX12 piece backing addresses outside the preallocated layout".into());
    }
    let in_code_window = |program: &Program, bytes: u32| {
        program.va != 0 && program.va >> 40 == ctx.code_va >> 40
            && gfx12_va_span(program.va, u64::from(bytes))
            && bytes.checked_sub(1).and_then(|last| program.va.checked_add(u64::from(last)))
                .is_some_and(|end| end >> 40 == ctx.code_va >> 40)
    };
    let mut ib = Ib::new(true);
    if last_index != 0 {
        // A serialized prior piece can still have the same label value.
        // Confirm the reset before any equal-wait can observe that old value.
        ib.write_data(inter_draw_label, &[0]);
    }
    for (index, draw) in draws.iter().enumerate() {
        let supported_layout = match draw.target.layout {
            ColorLayout::Linear | ColorLayout::LinearRgb10 | ColorLayout::LinearColour { .. } => true,
            ColorLayout::OptimalDcc64Kb(_) => draws.len() == 1 && depth.is_none(),
            ColorLayout::Optimal64Kb => false,
        };
        let colour_range_valid = if bringup.is_some() || depth.is_some() {
            true
        } else {
            let surface_bytes = match draw.target.layout {
                ColorLayout::OptimalDcc64Kb(_) => Some(66_846_720),
                _ => (u64::from(draw.target.width) * u64::from(draw.target.height)).checked_mul(draw.target.bytes_per_pixel()),
            };
            draw.target.va != 0 && surface_bytes.is_some_and(|bytes| gfx12_va_span(draw.target.va, bytes))
        };
        if draw.template.depth_only != depth.is_some() || !supported_layout
            || !colour_range_valid
            || !in_code_window(draw.es, draw.es_bytes) || !in_code_window(draw.ps, draw.ps_bytes)
        {
            return Err("GFX12 piece draw outside its qualified backing or code window".into());
        }
        let mut state = draw.template.bind(draw.target, draw.es, draw.ps, draw.es_bytes, draw.ps_bytes)?;
        if let Some(depth) = depth {
            depth.bind(&mut state)?;
        }
        if let Some(bindings) = bringup {
            bindings.bind(&mut state);
        }
        preamble_gfx12_with_rings(&mut ib, ctx.code_va, ctx.table_va, ctx.ring_va, rings);
        let acquire_start = ib.w.len();
        ib.acquire_cache(CacheInvalidate { instruction: index == 0, ..CacheInvalidate::CONSERVATIVE });
        if let Some(m) = marks.as_deref_mut() {
            m.acquire = (acquire_start, ib.w.len());
        }
        state.emit(&mut ib);
        if let Some(bindings) = bringup {
            if let Some(indirect) = &bindings.indirect {
                indirect.emit(&mut ib, bindings.index, draw.es.user.len());
            } else if let Some((va, max, size)) = bindings.index {
                ib.draw_indexed(va, max, draw.template.count, size, bindings.instances);
            } else {
                ib.draw_auto(draw.template.count, bindings.instances);
            }
        } else {
            ib.draw_auto(draw.template.count, 1);
        }
        if let Some(m) = marks.as_deref_mut() {
            m.tail = ib.w.len();
        }
        if depth.is_some() {
            flush_d32s8_gfx12(&mut ib);
        } else {
            if bringup.is_some_and(|bindings| bindings.depth.is_some()) {
                flush_d32s8_gfx12(&mut ib);
            }
            flush_cb_gfx12(&mut ib);
        }
        if index < last_index as usize {
            let sequence = ctx.first_label + index as u32;
            // The calibrated colour flush precedes the EOP signal; GFX12
            // BOP writes the label without a cache operation. The ME wait
            // orders the next context preamble and GL2 acquire behind it.
            ib.release(inter_draw_label, Some(u64::from(sequence)), false, false);
            ib.wait_mem(inter_draw_label, sequence, u32::MAX, Cmp::Equal);
        }
    }
    ib.release(ctx.label_va, Some(u64::from(final_label)), false, false);
    Ok((ib, final_label))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::gfx::preamble_gfx12;

    #[test]
    fn a_guest_subgroup_fits_the_one_wave_its_shader_masks() {
        // The guest's 64 and 64 (menu hang 3f3b4831-053411: 7296 indices drawn with 128 and 128).
        assert_eq!(ge_cntl_one_wave(0x8040), 0xa000_8040);
        assert_eq!(ge_cntl_one_wave(30 << 9 | 10), 0xa000_0000 | 30 << 9 | 10);
        for guest in [0, 0x1_0080, u32::MAX] {
            assert_eq!(ge_cntl_one_wave(guest), 0xa000_8040, "{guest:#x}");
        }
    }

    #[test]
    fn gfx12_ring_bases_follow_the_device_shader_engines() {
        assert_eq!(Gfx12Rings::new(4), Some(Gfx12Rings::NAVI48));
        assert!(Gfx12Rings::new(0).is_none());
        let rings = Gfx12Rings::new(2).unwrap();
        assert_eq!(rings.size(), 0x400000);
        let mut ib = Ib::new(true);
        preamble_gfx12_with_rings(&mut ib, 0x10000, 0x20000, 0x30000, rings);
        assert!(ib.w.windows(6).any(|w| w == [0xc0047900, 0x268, 0x2f, 0x2000, 0x3f, 0x0c6e07fe]));
    }

    #[test]
    fn gfx12_pixel_user_data_matches_the_program_rsrc2() {
        let guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        let target = ColorTarget { va: 0x4000_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let template = prepare_preallocated_draw(&guest, target, 6).unwrap();
        let es = Program { va: 0x10000, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: vec![0; 12] };
        let mut ps = Program { va: 0x20000, rsrc1: 0x022c_0001, rsrc2: 0, user: Vec::new() };
        for (count, rsrc2) in [(0, 0), (4, 8), (12, 24), (32, 1 << 27)] {
            ps.rsrc2 = rsrc2;
            ps.user = (1..=count as u32).collect();
            let state = template.bind(target, &es, &ps, 280, 412).unwrap();
            assert_eq!(state.regs[&0xb02c], rsrc2);
            for (index, value) in ps.user.iter().enumerate() {
                assert_eq!(state.regs[&(PS_USER_BASE + index as u32 * 4)], *value);
            }
        }
        ps.user.pop();
        assert!(template.bind(target, &es, &ps, 280, 412).is_err());
    }

    #[test]
    fn gfx12_single_export_ignores_inactive_mrt_masks() {
        let mut guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        let target = ColorTarget { va: 0x4000_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        guest.retain(|(address, _)| !matches!(*address, 0x28238 | 0x2823c));
        guest.extend([(0x28238, u32::MAX), (0x2823c, u32::MAX)]);
        let template = prepare_preallocated_draw(&guest, target, 6).unwrap();
        assert_eq!(template.state.regs[&0x28850], 0xf);
        assert_eq!(template.state.regs[&0x28854], 0xf);
        guest.retain(|(address, _)| *address != 0x28714);
        guest.push((0x28714, 0x44));
        assert!(prepare_preallocated_draw(&guest, target, 6).is_err());
    }

    #[test]
    fn bringup_translates_out_of_class_state_without_enabling_fdcc() {
        let mut guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        guest.retain(|&(addr, _)| addr != 0x28714);
        guest.push((0x28714, 9));
        let target = ColorTarget { va: 0x319f00000, width: 3840, height: 2160, layout: ColorLayout::LinearRgb10 };
        assert!(prepare_preallocated_draw(&guest, target, 4).is_err());
        let draw = prepare_bringup_draw(&guest, target, 4).unwrap();
        assert_eq!(draw.state.regs[&0x28654], 9);
        assert_eq!(draw.state.regs[&0x28c70] & (3 << 26), 0);
        assert_eq!(draw.state.regs[&0x28ec0], 0x8009);
        assert_eq!(draw.state.regs[&0x3096c], 0xa000_8040); // the guest's one-wave subgroups
    }

    /// REUSE-MAP P8's trap (a key without COMP_SWAP gave GTA VI blank clipped lists): every
    /// register that changes the converted state misses, and a hit equals a fresh conversion.
    #[test]
    fn a_memoized_template_equals_a_fresh_one_whatever_register_changes() {
        let base = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        let target = ColorTarget { va: 0x4000_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let mut cache = TemplateCache::default();
        let mut check = |guest: &[(u32, u32)], target: ColorTarget, count: u32| {
            let (got, fresh) = (cache.get(guest, target, count).unwrap(), prepare_bringup_draw(guest, target, count).unwrap());
            assert_eq!(got.state.regs, fresh.state.regs);
            assert_eq!((got.target.va, got.target.width, got.target.height, got.target.layout, got.count, got.bringup, got.depth_only),
                (fresh.target.va, fresh.target.width, fresh.target.height, fresh.target.layout, fresh.count, fresh.bringup, fresh.depth_only));
        };
        check(&base, target, 4);
        for i in 0..base.len() {
            for flip in [1, 0x100, 0x4000_0000, u32::MAX] {
                let mut guest = base.clone();
                guest[i].1 ^= flip;
                check(&guest, target, 4);
            }
            let mut guest = base.clone();
            guest.remove(i);
            check(&guest, target, 4);
        }
        check(&base, target, 6);
        check(&base, ColorTarget { va: 0x5000_0000, ..target }, 4);
        check(&base, ColorTarget { width: 1280, ..target }, 4);
        check(&base, ColorTarget { layout: ColorLayout::LinearRgb10, ..target }, 4);
        // (Only user data and program addresses differ: one entry.)
        let mut guest = base.clone();
        guest.retain(|&(a, _)| a != 0xb230);
        guest.push((0xb230, 0x1234));
        let before = cache.map.len();
        cache.get(&guest, target, 4).unwrap();
        assert_eq!(cache.map.len(), before);
    }

    #[test]
    fn bringup_keeps_calibrated_premultiplied_blend_per_slot() {
        let target = ColorTarget { va: 0x4000_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let guest = [(0x28780, 0x6501_0501), (0x28784, 0x6501_0601), (0x28788, 0x6501_0501)];
        let template = prepare_bringup_draw(&guest, target, 4).unwrap();
        for slot in [0, 2] {
            assert_eq!(template.state.regs[&(0x28780 + 4 * slot)], 0x4000_0501);
            assert_eq!(template.state.regs[&(0x28760 + 4 * slot)], 0x0151_0151);
        }
        assert_eq!(template.state.regs[&0x28784], 0x6501_0601); // (ONE, DST_ALPHA: blends too)
    }

    #[test]
    fn bringup_masks_quarantined_slot_and_emits_indexed_instances() {
        let guest = [(0x28714, 0x44), (0x28238, 0xff), (0x2823c, 0xff),
            (0x286d8, 2), (0x28644, 0), (0x28648, 1), (0x28814, 0x0108_0248),
            (0x286d4, 1), (0x286e0, 0x0100_0000)];
        let target = ColorTarget { va: 0x4000_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let template = prepare_bringup_draw(&guest, target, 6).unwrap();
        let bindings = BringupBindings {
            colours: [None, Some(target), None, None, None, None, None, None],
            target_mask: 0xff, shader_mask: 0xff, exports: 0x44,
            instances: 3, index: Some((0x9000_0000, 8, 2)), indirect: None, param_exports: 2, depth: None,
        };
        let ctx = PreallocatedPieceContext {
            code_va: 0x1000_0000, table_va: 0x2000_0000, ring_va: 0x3000_0000,
            label_va: 0x5000_0000, first_label: 1,
        };
        let es = Program { va: ctx.code_va, rsrc1: 0, rsrc2: 24, user: vec![0; 12] };
        let ps = Program { va: ctx.code_va + 256, rsrc1: 0, rsrc2: 8, user: vec![0; 4] };
        let mut state = template.bind(target, &es, &ps, 64, 64).unwrap();
        bindings.bind(&mut state);
        assert_eq!(state.regs[&0x28850], 0xf0);
        assert_eq!(state.regs[&0x28854], 0xff);
        assert_eq!(state.regs[&0xb0c4], 0x1001);
        assert_eq!(state.regs[&0x28664], 0);
        assert_eq!(state.regs[&0x28668], 1);
        assert_eq!(state.regs[&0x2881c], 0x0008_0248);
        assert_eq!(state.regs[&0x28644], 1);
        assert_eq!(state.regs[&0x28658], 0x0100_0000);
        assert_eq!(state.regs[&0x28c60], 0);
        assert_eq!(state.regs[&0x28c84], (target.va >> 8) as u32);
        assert_eq!(state.regs[&0x28c94] & (3 << 26), 0);

        let draw = PreallocatedPieceDraw {
            template: &template, target, es: &es, ps: &ps, es_bytes: 64, ps_bytes: 64,
        };
        let (ib, _, _) = encode_bringup_draw(ctx, draw, Gfx12Rings::NAVI48, &bindings).unwrap();
        let mut expected = Ib::new(true);
        expected.draw_indexed(0x9000_0000, 8, 6, 2, 3);
        assert!(ib.w.windows(expected.w.len()).any(|words| words == expected.w));
    }

    #[test]
    fn d32s8_writer_relocates_both_planes() {
        let mut state = State::default();
        let mut target = D32S8Target { va: 0xffff_8001_0020_0000, size: 0x012c_0000, stencil_offset: 0xf0_0000 };
        target.bind(&mut state).unwrap();
        for (a, value) in [(0x28010, 0x0800_0000), (0x28014, 0x059f_09ff),
            (0x28018, 0x33), (0x2801c, 0x2000_0031), (0x28020, 0x0100_2000),
            (0x28024, 0x80), (0x28028, 0x0100_2000), (0x28030, 0x0101_1000),
            (0x28034, 0x80), (0x28038, 0x0101_1000), (0x28b94, 0)]
        {
            assert_eq!(state.regs.get(&a), Some(&value));
        }
        target.stencil_offset -= 65536;
        assert!(target.bind(&mut state).is_err());
        target.stencil_offset += 65536;
        target.size -= 1;
        assert!(target.bind(&mut state).is_err());
        target.size += 1;
        target.va += 256;
        assert!(target.bind(&mut state).is_err());
    }

    #[test]
    fn a_blend_equation_moves_with_its_factors_renumbered() {
        // Text over its neighbour: SRC_ALPHA, ONE_MINUS_SRC_ALPHA; alpha ONE, ONE_MINUS_SRC_ALPHA.
        assert_eq!(blend_gfx12(0x6501_0504), Some((0x6501_0504, 0x0111_0111)));
        assert_eq!(blend_gfx12(0x4000_0504), Some((0x4000_0504, 0x0111_0111)));
        assert_eq!(blend_gfx12(0x2501_0504), None); // not enabled
        // CONSTANT_COLOR and its inverse (13, 14), then SRC1_ALPHA (17) added to nothing; MAX.
        assert_eq!(blend_gfx12(0x4000_0e0d), Some((0x4000_0c0b, 0x0111_0111)));
        assert_eq!(blend_gfx12(0x6000_0000 | 0x0011 << 16 | 0x0161), Some((0x6000_0000 | 0x000f << 16 | 0x0161, 0x0111_0411)));
        // ... and the draw's state has it.
        let guest = [(0x28780, 0x6501_0504)];
        let target = ColorTarget { va: 0xffff_8001_0020_0000, width: 256, height: 256, layout: ColorLayout::Linear };
        let draw = prepare_bringup_draw(&guest, target, 6).unwrap();
        assert_eq!([draw.state.regs[&0x28780], draw.state.regs[&0x28760]], [0x6501_0504, 0x0111_0111]);
    }

    #[test]
    fn a_private_depth_surface_takes_the_guest_tests() {
        let mut state = State::default();
        let mut depth = DepthTarget {
            z: Some(0xffff_8001_0020_0000), stencil: Some(0xffff_8001_0110_0000), z_format: 3, width: 2560, height: 1440, slices: (2, 3),
            control: 0xc010_0777, stencil_control: 0x0012_3456, stencil_masks: [0x01ff_fe02, 0x0403_0405], bounds: [0, 0x3f80_0000],
        };
        assert!(depth.writes_z());
        depth.bind(&mut state);
        // The planes as the calibrated D32S8 layout binds them.
        for (a, value) in [(0x28004, 0x0003_0002), (0x28014, 0x059f_09ff), (0x28018, 0x33), (0x2801c, 0x2000_0031), (0x28020, 0x0100_2000),
            (0x28024, 0x80), (0x28028, 0x0100_2000), (0x28030, 0x0101_1000), (0x28034, 0x80), (0x28b94, 0),
            (0x28070, 0x0010_0777), (0x28074, 0x0012_3456), (0x28088, 0x0502), (0x2808c, 0x0401),
            (0x28090, 0x04fe), (0x28094, 0x03ff)]
        {
            assert_eq!(state.regs.get(&a), Some(&value), "{a:#x}");
        }
        (depth.stencil, depth.z_format) = (None, 1);
        depth.bind(&mut state);
        assert_eq!([state.regs[&0x28018], state.regs[&0x2801c], state.regs[&0x28070]], [0x31, 0x2000_0000, 0x0010_0776]);
    }

    #[test]
    fn d32s8_piece_disables_colour_and_flushes_depth_before_the_label() {
        let mut guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        for (address, value) in [(0x2801c, 0x059f_09ff), (0x28040, 0x183), (0x28044, 0x181),
            (0x28004, 0), (0x28008, 0), (0x2800c, 0), (0x28010, 0), (0x28238, 0), (0x28800, 0x76)]
        {
            guest.retain(|&(a, _)| a != address);
            guest.push((address, value));
        }
        let ctx = PreallocatedPieceContext { code_va: 0xffff_8000_0000_0000, table_va: 0xffff_8000_0020_0000,
            ring_va: 0xffff_8000_0100_0000, label_va: 0xffff_8000_0200_0000, first_label: 7 };
        let es = Program { va: ctx.code_va, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: vec![0; 12] };
        let ps = Program { va: ctx.code_va + 0x10000, rsrc1: 0x022c_0001, rsrc2: 8, user: vec![0; 4] };
        let depth = D32S8Target { va: 0xffff_8001_0020_0000, size: 0x012c_0000, stencil_offset: 0xf0_0000 };
        let geometry = ColorTarget { va: 0, width: 2560, height: 1440, layout: ColorLayout::Linear };
        let template = prepare_observing(&guest, geometry, 6, true, |_| {}).unwrap();
        let mut state = template.bind(ColorTarget { va: depth.va, ..geometry }, &es, &ps, 280, 412).unwrap();
        depth.bind(&mut state).unwrap();
        for (address, value) in [(0x28c60, 0), (0x28c78, 0), (0x28e40, 0), (0x28ec0, 0),
            (0x28850, 0), (0x28854, 0xf), (0x28858, 0x00cc_0000),
            (0x28654, 4), (0x28070, 0x76), (0x28b94, 0), (0x28b98, 0)]
        {
            assert_eq!(state.regs.get(&address), Some(&value));
        }
        let (ib, label) = encode_preallocated_d32s8_piece(ctx, &guest, 6, &depth, &es, &ps, 280, 412).unwrap();
        assert_eq!(label, 7);
        let mut end = Ib::new(true);
        flush_d32s8_gfx12(&mut end);
        end.release(ctx.label_va, Some(7), false, false);
        assert!(ib.w.ends_with(&end.w));
        for (address, value) in [(0x28000, 1), (0x28040, 0x2000_0183), (0x28040, 0x1_0183),
            (0x28040, 0x187), (0x28800, 0x77), (0x28800, 0x7e), (0x28800, 0x72),
            (0x28004, 1), (0x2880c, 0x11), (0x28238, 0xf), (0x2823c, 0), (0x28714, 0)]
        {
            let mut invalid = guest.clone();
            invalid.retain(|&(a, _)| a != address);
            invalid.push((address, value));
            assert!(encode_preallocated_d32s8_piece(ctx, &invalid, 6, &depth, &es, &ps, 280, 412).is_err(),
                "accepted {address:#x} = {value:#x}");
        }
    }

    #[test]
    fn only_unobserved_identity_copies_are_excluded() {
        let words = [(PS_USER_BASE, 1), (CB0_BASE, 2), (0x3096c, 3), (PS_USER_BASE + 1, 4)];
        let observed = unobserved_host_words(&[CB0_BASE]);
        assert_eq!(fixed_words(&words, &observed).collect::<Vec<_>>(), words[1..]);
    }

    #[test]
    fn piece_preserves_single_draw_packets_and_orders_the_following_draw() {
        let guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        let target = ColorTarget { va: 0xffff_8001_0020_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let template = prepare_preallocated_draw(&guest, target, 6).unwrap();
        let ctx = PreallocatedPieceContext { code_va: 0xffff_8000_0000_0000, table_va: 0xffff_8000_0020_0000,
            ring_va: 0xffff_8000_0100_0000, label_va: 0xffff_8000_0200_0000, first_label: 7 };
        let es = Program { va: ctx.code_va, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: vec![0; 12] };
        let ps = Program { va: ctx.code_va + 0x10000, rsrc1: 0x022c_0001, rsrc2: 8, user: vec![0; 4] };
        let es_next = Program { va: es.va + 0x20000, ..es.clone() };
        let ps_next = Program { va: ps.va + 0x20000, ..ps.clone() };
        let next_target = ColorTarget { va: target.va + 0x1000000, ..target };
        let first = PreallocatedPieceDraw { template: &template, target, es: &es, ps: &ps, es_bytes: 280, ps_bytes: 412 };
        let second = PreallocatedPieceDraw { template: &template, target: next_target, es: &es_next, ps: &ps_next,
            es_bytes: 280, ps_bytes: 412 };
        let expected_draw = |target, es, ps, instruction| {
            let mut ib = Ib::new(true);
            preamble_gfx12(&mut ib, ctx.code_va, ctx.table_va, ctx.ring_va);
            ib.acquire_cache(CacheInvalidate { instruction, ..CacheInvalidate::CONSERVATIVE });
            preallocated_state(&guest, target, es, ps, 280, 412, 6).unwrap().emit(&mut ib);
            ib.draw_auto(6, 1);
            flush_cb_gfx12(&mut ib);
            ib
        };
        let (single, label) = encode_preallocated_piece(ctx, std::slice::from_ref(&first)).unwrap();
        let mut expected_single = expected_draw(target, &es, &ps, true);
        expected_single.release(ctx.label_va, Some(7), false, true);
        assert_eq!(label, 7);
        assert_eq!(single.w, expected_single.w);

        let draws = [first, second];
        assert!(encode_preallocated_piece(PreallocatedPieceContext { first_label: 0, ..ctx }, &draws).is_err());
        assert!(encode_preallocated_piece(PreallocatedPieceContext { first_label: u32::MAX, ..ctx }, &draws).is_err());
        assert!(encode_preallocated_piece(PreallocatedPieceContext { label_va: u64::MAX - 7, ..ctx }, &draws).is_err());
        let noncanonical = 1 << 48;
        assert!(encode_preallocated_piece(PreallocatedPieceContext { ring_va: noncanonical, ..ctx }, &draws).is_err());
        let crossing_ring = (1 << 47) - 65536;
        assert!(encode_preallocated_piece(PreallocatedPieceContext { ring_va: crossing_ring, ..ctx }, &draws).is_err());
        let crossing_label = (1 << 47) - 8;
        assert!(encode_preallocated_piece(PreallocatedPieceContext { label_va: crossing_label, ..ctx }, &draws).is_err());
        let (piece, label) = encode_preallocated_piece(ctx, &draws).unwrap();
        let mut expected_piece = Ib::new(true);
        expected_piece.write_data(ctx.label_va + 8, &[0]);
        expected_piece.w.extend(expected_draw(target, &es, &ps, true).w);
        expected_piece.release(ctx.label_va + 8, Some(7), false, true);
        expected_piece.wait_mem(ctx.label_va + 8, 7, u32::MAX, Cmp::Equal);
        expected_piece.w.extend(expected_draw(next_target, &es_next, &ps_next, false).w);
        expected_piece.release(ctx.label_va, Some(8), false, true);
        assert_eq!(label, 8);
        assert_eq!(piece.w, expected_piece.w);

        let outside = Program { va: es.va ^ (1 << 40), ..es.clone() };
        let wrong_window = PreallocatedPieceDraw { template: &template, target, es: &outside, ps: &ps,
            es_bytes: 280, ps_bytes: 412 };
        assert!(encode_preallocated_piece(ctx, &[wrong_window]).is_err());
        let invalid_target = PreallocatedPieceDraw {
            template: &template, target: ColorTarget { va: noncanonical, ..target }, es: &es, ps: &ps,
            es_bytes: 280, ps_bytes: 412,
        };
        assert!(encode_preallocated_piece(ctx, &[invalid_target]).is_err());
        assert!(encode_preallocated_piece(ctx, &[]).is_err());
    }

    #[test]
    fn captured_dcc_4k_blend_state() {
        let mut guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset13.txt"), 13).unwrap();
        let va = 0xffff_8001_0020_0000;
        // The test exercises only register conversion, so no lease is submitted.
        let proof = unsafe { ResolvedDccColour::new(0x3ac3f8000, va) };
        let target = ColorTarget { va, width: 3840, height: 2160, layout: ColorLayout::OptimalDcc64Kb(proof) };
        let es = Program { va: 0xffff_8000_0000_0000, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: vec![0; 12] };
        let ps = Program { va: 0xffff_8000_0000_2000, rsrc1: 0x022c_0001, rsrc2: 8, user: vec![0; 4] };
        let state = preallocated_state(&guest, target, &es, &ps, 280, 412, 4).unwrap();
        assert_eq!(state.regs[&0x28c70], 0x10000044);
        assert_eq!(state.regs[&0x28c7c], 0x01018000);
        assert_eq!(state.regs[&0x28c78], 0x0eff086f);
        assert_eq!(state.regs[&0x28780], 0x40000501);
        assert_eq!(state.regs[&0x28760], 0x01510151);
        assert_eq!(state.regs[&0x30908], 6);
        assert_eq!(state.regs[&0x2875c], 0);
        assert_eq!(state.regs[&0x28754], 1);
        assert_eq!(state.regs[&0x28858], 0x00cc0010);

        let ctx = PreallocatedPieceContext { code_va: es.va, table_va: es.va + 0x8000,
            ring_va: 0xffff_8000_0100_0000, label_va: 0xffff_8000_0200_0000, first_label: 7 };
        let template = prepare_preallocated_draw(&guest, target, 4).unwrap();
        let draw = || PreallocatedPieceDraw {
            template: &template, target, es: &es, ps: &ps, es_bytes: 280, ps_bytes: 412,
        };
        let (piece, label) = encode_preallocated_piece(ctx, &[draw()]).unwrap();
        assert_eq!(label, 7);
        let mut tail = Ib::new(true);
        flush_cb_gfx12(&mut tail);
        tail.release(ctx.label_va, Some(7), false, false);
        assert!(piece.w.ends_with(&tail.w));
        assert!(encode_preallocated_piece(ctx, &[draw(), draw()]).is_err());

        let reject = |g: &[(u32, u32)], t: ColorTarget, count: u32, reason: &str| {
            let error = preallocated_state(g, t, &es, &ps, 280, 412, count).err().unwrap();
            assert!(error.contains(reason), "unexpected refusal: {error}");
        };
        reject(&guest, ColorTarget { layout: ColorLayout::Optimal64Kb, ..target }, 4, "optimal color extent");
        reject(&guest, ColorTarget { width: 1920, height: 540, ..target }, 4, "DCC color extent");
        let original = guest.clone();
        guest.iter_mut().find(|(a, _)| *a == 0x30908).unwrap().1 = 4;
        reject(&guest, target, 6, "triangle list or calibrated four-vertex strip");
        guest = original.clone();
        guest.iter_mut().find(|(a, _)| *a == 0x28c94).unwrap().1 = 0;
        reject(&guest, target, 4, "DCC resolved attachment proof");
        guest = original.clone();
        guest.iter_mut().find(|(a, _)| *a == 0x28c70).unwrap().1 = 0x00040730;
        reject(&guest, target, 4, "color");
        guest = original;
        guest.iter_mut().find(|(a, _)| *a == 0x28780).unwrap().1 = 0x65010601;
        reject(&guest, target, 4, "blend or RGBA16F");
    }

    #[test]
    fn captured_rgba16f_preallocated_state() {
        let guest = super::super::reemit::parse_regset(include_str!("../../tests/data/des-2809-regset15.txt"), 15).unwrap();
        let target = ColorTarget { va: 0xffff_8001_0020_0000, width: 1920, height: 540, layout: ColorLayout::Linear };
        let es = Program { va: 0xffff_8000_0000_0000, rsrc1: 0x622c_0083, rsrc2: 0x30018, user: vec![0; 12] };
        let ps = Program { va: 0xffff_8000_0000_2000, rsrc1: 0x022c_0001, rsrc2: 8, user: vec![0; 4] };
        let state = preallocated_state(&guest, target, &es, &ps, 280, 412, 6).unwrap();
        let neutral_target = ColorTarget { va: 0, ..target };
        let template = prepare_preallocated_draw(&guest, neutral_target, 6).unwrap();
        let reuse = template.clone().bind(target, &es, &ps, 280, 412).unwrap();
        assert_eq!(reuse.regs, state.regs);
        let bad_extent = ColorTarget { width: target.width + 32, ..target };
        assert!(template.clone().bind(bad_extent, &es, &ps, 280, 412).is_err());
        assert!(template.bind(ColorTarget { va: target.va + 4, ..target }, &es, &ps, 280, 412).is_err());
        assert_eq!(state.regs[&0xb228], 0x000c_0003);
        assert_eq!(state.regs[&0xb028], 0x000c_c001);
        let smaller_es = Program { rsrc1: 0x622c_0081, ..es.clone() };
        let larger_ps = Program { rsrc1: 0x022c_0002, ..ps.clone() };
        let changed = preallocated_state(&guest, target, &smaller_es, &larger_ps, 280, 412, 6).unwrap();
        let mut expected = state.regs.clone();
        expected.insert(0xb228, 0x000c_0001);
        expected.insert(0xb028, 0x000c_c002);
        assert_eq!(changed.regs, expected);
        // A dynamic smaller attachment must intersect every guest scissor
        // with its actual extent, even when the captured viewport is larger.
        let mut small_guest = guest.clone();
        small_guest.iter_mut().find(|r| r.0 == 0x28ec0).unwrap().1 = (63 << 14) | 36;
        let small = ColorTarget { width: 64, height: 37, ..target };
        let small_state = preallocated_state(&small_guest, small, &es, &ps, 280, 412, 6).unwrap();
        assert_eq!(small_state.regs[&0x28184], pair(64, 37));
        assert_eq!(small_state.regs[&0x28208], pair(63, 36));
        assert_eq!(small_state.regs[&0x28254], pair(63, 36));
        small_guest.push((0x28200, 1));
        assert!(preallocated_state(&small_guest, small, &es, &ps, 280, 412, 6).is_err());
        let optimal = ColorTarget { layout: ColorLayout::Optimal64Kb, ..target };
        let optimal_state = preallocated_state(&guest, optimal, &es, &ps, 280, 412, 6).unwrap();
        let mut optimal_expected = state.regs.clone();
        optimal_expected.insert(0x28c70, 0x1000_0044);
        optimal_expected.insert(0x28c7c, 0x0101_8000);
        assert_eq!(optimal_state.regs, optimal_expected);
        assert!(preallocated_state(&guest, ColorTarget { va: optimal.va + 256, ..optimal }, &es, &ps, 280, 412, 6).is_err());
        assert_eq!(state.regs[&0x28a98], 0x0400_0000);
        assert_eq!(state.regs[&0x3096c], 0xa001_0080);
        assert_eq!(state.regs[&0x28c78], 0x077f_021b);
        assert_eq!(state.regs[&0x28208], 0x021b_077f);
        assert_eq!(state.regs[&0xb220], 0x027f_0bff);
        assert_eq!(state.regs[&0xb01c], 0x0005_07ff);
        if let Ok(path) = std::env::var("GFX12_STATE_DUMP") {
            let mut ib = super::super::Ib::new(true);
            super::super::gfx::preamble_gfx12(&mut ib, es.va, 0xffff_8001_0001_5000, 0xffff_8000_0020_0000);
            state.emit(&mut ib);
            ib.draw_auto(6, 1);
            super::super::gfx::flush_cb_gfx12(&mut ib);
            std::fs::write(path, ib.w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        }
        assert_eq!(state.regs[&0x28184], 0x021c_0780);
        assert!(!state.regs.contains_key(&0x28034)); // depth read base, not screen scissor
        assert!(preallocated_state(&guest, target, &es, &ps, 280, 412, 129).is_err());
        let mut strip = guest.clone();
        strip.iter_mut().find(|(addr, _)| *addr == 0x30908).unwrap().1 = 6;
        let strip_state = preallocated_state(&strip, target, &es, &ps, 280, 412, 4).unwrap();
        assert_eq!(strip_state.regs[&0x30908], 6);
        let mut expected = state.regs.clone();
        expected.insert(0x30908, 6);
        assert_eq!(strip_state.regs, expected);
        assert!(preallocated_state(&strip, target, &es, &ps, 280, 412, 6).is_err());

        let mut viewport = guest.clone();
        viewport.retain(|&(addr, _)| !matches!(addr, 0x28440 | 0x28250));
        viewport.push((0x28250, 0x8000_0002));
        let changed = preallocated_state(&viewport, target, &es, &ps, 280, 412, 6).unwrap();
        assert_eq!(changed.regs[&0x28440], 0); // guest offset absent means zero
        assert_eq!(changed.regs[&0x28204], 2);
        assert_eq!(changed.regs[&0x28250], 2);
        viewport.push((0x28000, 1));
        assert!(preallocated_state(&viewport, target, &es, &ps, 280, 412, 6).is_err());
    }
}
