//! RDNA (gfx10) -> SPIR-V translation.
//!
//! Ported from the earlier native port's GCN translator and re-keyed by gfx10
//! instruction names. Execution model: each SPIR-V invocation emulates one
//! hardware lane as a wave of one. Scalar registers are per-invocation copies
//! (scalar inputs are uniform, so the copies agree across lanes); EXEC/VCC and
//! compare masks keep this lane's bit in bit 0. VALU results are written only
//! when the lane is active. Branchy programs run in a loop + switch
//! dispatcher over basic blocks. Cross-lane operations within 32 lanes (DPP
//! rows, permlane, swizzles) use subgroup operations; wave64 operations that
//! cross 32-lane halves are approximated and reported as warnings.
//!
//! Hardware lanes of a wave execute in lockstep, and shaders rely on it:
//! lanes exchange data through LDS without barriers. Invocations do not run
//! in lockstep, so LDS accesses get workgroup barriers wherever another
//! lane's earlier access could conflict (in blocks every invocation executes
//! alike).
//!
//! Programs whose loops nest (each loop a contiguous address range from its
//! header to its last back edge, entered only at the header) need no
//! dispatcher: their blocks are emitted in address order, each run when the
//! next address is its start, and each loop range as a structured loop that
//! repeats while the next address is its header (an invocation's path visits
//! the blocks of one iteration in increasing order; exits, early ends and
//! jumps to an outer header fall through the remaining guards). The driver
//! then sees structured control flow instead of one loop over a switch.
//! Others (overlapping or irreducible loops) keep the dispatcher. Compute programs that use LDS run in *lockstep mode* when their
//! workgroup is a single wave, or when no scalar value can differ between
//! its waves (no v_readlane / v_readfirstlane, no wave id): lane-dependent
//! branches are decided for the whole workgroup by a vote (as the hardware
//! decides them for each wave), so every block is uniform and all LDS
//! accesses are ordered. With several waves a wave whose lanes are all
//! inactive runs a region with EXEC empty instead of skipping it.
//! Single-wave compute programs that read compare masks as values (ballots
//! they store or count: [`crate::wavemask::reads_mask_values`]) run in
//! lockstep mode as well, with or without LDS.
//!
//! Outside lockstep mode invocations that took different paths reach a
//! uniform block after different numbers of dispatcher steps, so the
//! workgroup barriers placed there (LDS ordering, wave64 lane exchanges,
//! s_barrier) would be different dynamic instances: invalid in Vulkan, and on
//! NVIDIA a warp whose threads arrive at different steps passes the barrier
//! early (a 64-lane luminance reduction raced and the exposure came out
//! wrong, depending on timing). Such blocks are *sync blocks*: the dispatcher
//! runs in rounds, and an invocation that reaches a sync block after other
//! blocks of its round ends the round there; every invocation then starts
//! the next round at that block together (see `emit_dispatch_loop`).
//!
//! Single-wave lockstep programs run in *wave-mask mode*: lane masks (EXEC,
//! VCC, compare results) have the hardware layout, bit i for lane i, so
//! masks used as values (ballots kept in LDS, counted, scanned with s_ff1)
//! and the scalar state derived from them agree across invocations, and
//! branches need no votes. A compare computes its own lane's bit; a ballot
//! through workgroup memory completes the mask wherever it may be read as a
//! whole (see [`crate::wavemask`]); elsewhere an invocation keeps a partial
//! mask whose own bit is right.
//!
//! *Subgroup waves* (`Spec::sg_waves`) run wave-mask mode per subgroup, for
//! wave64 programs without LDS whose results do not depend on how many lanes
//! a wave has (the runtime lists them, each checked by reading its code):
//! each subgroup is a wave of its own, its invocations lanes 0 to its size
//! - 1 (`SubgroupLocalInvocationId`), the wave's other lanes absent (their
//! mask bits 0, lane reads of them 0). Subgroup ballots complete the masks,
//! and no workgroup barrier is needed.

mod active;
mod alu;
mod bvh;
pub use alu::{native_f16, native_float, native_float_session, set_native_f16, set_native_float};
pub mod gs;
pub mod link;
pub mod corners;
pub mod mesh;
mod mem;
pub use mem::exports_fit;
pub mod tess;
pub mod native;
pub(crate) mod relative;
mod softf64;
pub use relative::loops_count;
#[cfg(test)]
mod wellformed;

use crate::analysis::{Plan, ResKind};
use crate::{Enc, Inst};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// NGG primitive shader (merged ES/GS) run as a Vulkan vertex shader:
    /// per-vertex work only; primitive exports are dropped.
    Vertex,
    Fragment,
    Compute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    D2Msaa,
    D2MsaaArray,
    CubeArray,
    /// Compute: a sampled resource its instructions address as 3D, bound
    /// with a 3D or a 2D texture (the title binds 2D textures where an
    /// effect's program samples a 3D one: its dispatches alternated between
    /// two pipelines). The shader holds a 3D and a 2D variable
    /// (`BindingKind::Image`, `BindingKind::ImageAlt`) and picks by the T#'s
    /// TYPE when it runs; a 2D texture is addressed at (x, y), as the
    /// hardware's address unit does. The runtime binds the other one null.
    D3OrD2,
}

impl ImageDim {
    /// From a T# TYPE field (word3[31:28]) and its layer count (cube
    /// descriptors count faces: more than 6 make a cube array).
    pub fn from_type(t: u32, layers: u32) -> Option<ImageDim> {
        Some(match t {
            8 => ImageDim::D1,
            9 => ImageDim::D2,
            10 => ImageDim::D3,
            11 if layers > 6 => ImageDim::CubeArray,
            11 => ImageDim::Cube,
            12 => ImageDim::D1Array,
            13 => ImageDim::D2Array,
            14 => ImageDim::D2Msaa,
            15 => ImageDim::D2MsaaArray,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumClass {
    Float,
    Sint,
    Uint,
}

/// Fragment output / export conversion for one MRT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MrtSpec {
    /// SPI_SHADER_COL_FORMAT value for this target (0 = none).
    pub export_format: u8,
    /// 0 float, 1 sint, 2 uint (render target number type, [`MrtSpec::num_class`]); MRT1 with
    /// [`MrtSpec::SOURCE1`] set too: dual-source blending. Bits 3 to 6: the colour target the
    /// output goes to ([`MrtSpec::target`]).
    pub class: u8,
    /// The export component each output channel takes ([`MrtSpec::perm`]), packed two bits per
    /// channel from R and XORed with the identity's packing, so 0 is the identity. A target's
    /// COMP_SWAP and a host format that holds the guest layout's components in another order
    /// (`gpu::images::cb_layout`) both reorder the exports.
    pub swizzle: u8,
}

/// Packing of the identity permutation (`MrtSpec::swizzle` is XORed with it).
const SWIZZLE_IDENTITY: u8 = 0b11_10_01_00;

impl MrtSpec {
    /// Dual-source blending, how a runtime asks for it: call [`MrtSpec::apply_dual_source`] on a
    /// pixel stage's MRT specs with the draw's CB_BLEND0_CONTROL, after filling them from the
    /// colour registers. Nothing else is needed from the caller; what the translation then gives:
    ///
    /// - The MRT1 export is the fragment output at location 0, **index 1** (SPIR-V
    ///   `Decoration::Index`), in target 0's number type and channel order: the second source of
    ///   target 0's blend, as on the hardware, where MRT1 is then no render target of its own.
    /// - A program that exports no MRT1 still has that output, holding zeros (the hardware's
    ///   second source is undefined then; Vulkan and Metal need the output for the pipeline).
    /// - `Output::mrt_mask` leaves bit 1 clear, so a runtime binding targets by it binds only
    ///   target 0 (dual-source blending allows one colour target on Vulkan and Metal).
    ///
    /// Without this, the MRT1 export went to location 1 and Metal refused the pipeline ("does not
    /// write to render target color(0), index(1) that is required for blending": Madden 27's
    /// volumetric fog and four other passes, every frame); Vulkan's result was undefined.
    ///
    /// (Representation: bit [`MrtSpec::SOURCE1`] of MRT1's `class`, so it is part of the spec's
    /// hash and of the precompile lines' `m` field without a new field; read it with
    /// [`MrtSpec::source1`], and the number type with [`MrtSpec::num_class`].)
    pub fn apply_dual_source(mrt: &mut [MrtSpec; 8], cb_blend0_control: u32) -> bool {
        if !Self::blend_reads_source1(cb_blend0_control) {
            return false;
        }
        mrt[1] = MrtSpec { export_format: mrt[1].export_format, class: mrt[0].num_class() | Self::SOURCE1, swizzle: mrt[0].swizzle };
        true
    }

    /// Whether CB_BLENDn_CONTROL `b` blends with a factor of source 1 (SRC1_COLOR,
    /// ONE_MINUS_SRC1_COLOR, SRC1_ALPHA, ONE_MINUS_SRC1_ALPHA: 15-18; the alpha factors only
    /// with SEPARATE_ALPHA_BLEND), blending enabled.
    pub fn blend_reads_source1(b: u32) -> bool {
        if b & (1 << 30) == 0 {
            return false;
        }
        let s1 = |f: u32| (15..=18).contains(&(f & 0x1F));
        s1(b) || s1(b >> 8) || (b & (1 << 29) != 0 && (s1(b >> 16) || s1(b >> 24)))
    }

    /// The colour target each pixel output goes to. The outputs are packed: the n-th with a format
    /// in SPI_SHADER_COL_FORMAT goes to the n-th target named in CB_SHADER_MASK, whatever its
    /// number (radv packs its exports the same way, `radv_compact_spi_shader_col_format`). A
    /// title whose material writes targets 0-4 and 7 exports 0-5; one whose wet-ground decals leave
    /// target 0 alone still exports from 0 on (formats 0x44, mask 0xff0). None: an output without a
    /// format, or more outputs than targets.
    ///
    /// Where that moves no output, every output keeps its own number, those without a target
    /// too, so such programs translate as they always did. So they do where a format is missing
    /// between two outputs ([`MrtSpec::formats_gap`]): no title has shown yet whether the empty
    /// one counts.
    pub fn targets(col_format: u32, shader_mask: u32) -> [Option<u8>; 8] {
        let own = std::array::from_fn(|n| Some(n as u8));
        if Self::formats_gap(col_format) {
            return own;
        }
        let named = |r: u32, n: u8| (r >> (4 * n)) & 0xF != 0;
        let mut left = (0..8u8).filter(|&t| named(shader_mask, t));
        let to: [Option<u8>; 8] = std::array::from_fn(|n| if named(col_format, n as u8) { left.next() } else { None });
        if to.iter().enumerate().all(|(n, t)| t.is_none_or(|t| t as usize == n)) {
            return own;
        }
        to
    }

    /// Whether SPI_SHADER_COL_FORMAT `col_format` leaves out an output before its last one.
    pub fn formats_gap(col_format: u32) -> bool {
        let last = (32 - col_format.leading_zeros()).div_ceil(4);
        (0..last).any(|n| (col_format >> (4 * n)) & 0xF == 0)
    }

    /// Output `n`'s spec with its colour target (`targets`), kept in `class` as the difference
    /// from its own number: 0, as before, where the output isn't moved. (So the spec's hash and
    /// the precompile lines carry it without a new field, as for `SOURCE1`.)
    pub fn with_target(mut self, n: u8, target: Option<u8>) -> MrtSpec {
        self.class = self.class & (3 | Self::SOURCE1) | target.map_or(Self::NO_TARGET, |t| ((t ^ n) & 7) << 3);
        self
    }

    /// The colour target output `n` goes to, which is its Location; None: it is dropped.
    pub fn target(&self, n: u8) -> Option<u8> {
        (self.class & Self::NO_TARGET == 0).then_some(n ^ (self.class >> 3 & 7))
    }

    /// `class` bit of an output that goes to no target (`with_target`).
    const NO_TARGET: u8 = 1 << 6;

    /// `class` bit of MRT1 marking it as target 0's second blend source (`apply_dual_source`).
    pub const SOURCE1: u8 = 4;

    /// The render target number type: 0 float, 1 sint, 2 uint (`class` without its flags).
    pub fn num_class(&self) -> u8 {
        self.class & 3
    }

    /// Whether this is MRT1 exported as target 0's second blend source (`apply_dual_source`).
    pub fn source1(&self) -> bool {
        self.class & Self::SOURCE1 != 0
    }

    /// `perm[c]`: the export component (0 R .. 3 A) output channel `c` takes.
    pub fn perm(&self) -> [u8; 4] {
        let p = self.swizzle ^ SWIZZLE_IDENTITY;
        std::array::from_fn(|c| (p >> (2 * c)) & 3)
    }

    /// The `swizzle` value of `perm` (0 for the identity).
    pub fn pack_perm(perm: [u8; 4]) -> u8 {
        perm.iter().enumerate().fold(0u8, |a, (c, &s)| a | (s & 3) << (2 * c)) ^ SWIZZLE_IDENTITY
    }
}

// (By hand: a target without a reordering hashes as it did before `swizzle` existed, so keys of
// translations made without one stay the same.)
impl std::hash::Hash for MrtSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.export_format.hash(state);
        self.class.hash(state);
        if self.swizzle != 0 {
            self.swizzle.hash(state);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PsInput {
    /// Vertex parameter index feeding this attribute (SPI_PS_INPUT_CNTL.OFFSET).
    pub param: u8,
    pub flat: bool,
    /// Use a constant default instead of a vertex output (0..3 per DEFAULT_VAL).
    pub default: Option<u8>,
    /// A custom-interpolated input (32-bit, semantic bit 24, `sceAgcCreateInterpolantMapping`):
    /// the program interpolates it itself, so v_interp_mov reads each vertex's raw value (as
    /// for a flat-shaded input) while v_interp_p1/p2 interpolate it (it is never flat-shaded;
    /// KytyPS5's custom interpolation: per-triangle constant normals otherwise, Astro Bot's
    /// desert). Not a register field: the runtime takes it from the pixel program's
    /// semantics.
    pub custom: bool,
}

/// `ResSpec::Buffer` format: the V#'s FORMAT and DST_SEL are read from its
/// word 3 when the program runs and decoded through [`rt_format_entry`]'s
/// table (`dst_sel` unused), so one translation serves every typed buffer
/// format the title binds there (the runtime's compute stages, buffers the
/// program only loads formatted).
pub const FORMAT_RT: u8 = 0xFF;

/// [`FORMAT_RT`]'s table entry of a unified format: the component widths
/// (6 bits each from bit 0, component X first) and the number class (bits
/// 24-26: 0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5 SINT, 6 FLOAT),
/// bit 31 set; 0 for a format the decoder does not read (block-compressed,
/// sRGB, floats other than 16 and 32 bits, components across dwords, sizes
/// other than 1, 2, 4, 8, 12 and 16 bytes): such a binding keeps its format
/// in the spec.
pub fn rt_format_entry(id: u16) -> u32 {
    use crate::format::Num;
    let Some(f) = crate::format::gfx10(id) else { return 0 };
    if f.block || f.components() == 0 {
        return 0;
    }
    let class = match f.num {
        Num::Unorm => 0,
        Num::Snorm => 1,
        Num::Uscaled => 2,
        Num::Sscaled => 3,
        Num::Uint => 4,
        Num::Sint => 5,
        Num::Float => 6,
        _ => return 0,
    };
    let (mut e, mut off) = (0u32, 0u32);
    for (c, &w) in f.bits.iter().enumerate() {
        let w = w as u32;
        if w == 0 {
            break;
        }
        if class == 6 && w != 16 && w != 32 || off / 32 != (off + w - 1) / 32 {
            return 0;
        }
        e |= w << (6 * c);
        off += w;
    }
    if off % 8 != 0 || !matches!(off / 8, 1 | 2 | 4 | 8 | 12 | 16) {
        return 0;
    }
    e | class << 24 | 1 << 31
}

/// Per-resource specialization resolved from descriptors at draw time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResSpec {
    /// V#: unified FORMAT (word3[18:12]) and DST_SEL_XYZW (word3[11:0]).
    Buffer { format: u8, dst_sel: u16 },
    /// `depth`: bound as a depth/stencil view (depth-comparison sampling
    /// works; on color views it is emulated, see `mem::compare_texels`).
    /// `order`: the T#'s DST_SEL_XYZW where a storage view cannot apply it (host storage views
    /// take no swizzle and no host format holds the order), so that stores and loads through the
    /// view reorder the components themselves; 0 where the view gives memory's order.
    Image { dim: ImageDim, class: NumClass, depth: bool, order: u16 },
    Sampler,
    /// A sampler whose S# has FORCE_UNNORMALIZED: its instructions give coordinates in texels, not
    /// in 0..1 (`mem::sample`).
    TexelSampler,
    /// Base address of GLOBAL instructions (bound like a raw buffer).
    Global,
    /// A read-only descriptor table published before its first use in the shared image heap.
    /// Its instructions look up their actual T# words; no per-program image array is bound.
    ResidentImage { dim: ImageDim, class: NumClass },
}

/// On which side of the interpolated depth a pixel program's own lies (`Spec::depth_side`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DepthSide {
    #[default]
    Any,
    /// At or below it.
    Less,
    /// At or above it.
    Greater,
}

impl DepthSide {
    /// From DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT.
    pub fn of(field: u32) -> Self {
        match field {
            1 => DepthSide::Less,
            2 => DepthSide::Greater,
            _ => DepthSide::Any,
        }
    }
}

/// Which image tables bind the entries their program was seen to use (`Spec::learn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Learn {
    No,
    /// Those read at offsets nothing lists. The number: how often the tables have grown
    /// ([`Learn::len`]).
    Tables(u8),
    /// Those too whose offsets come from any record of a buffer: a pool of thousands, of which a
    /// program that shades what its rays hit reads a few.
    Pools(u8),
}

impl Learn {
    /// The most growth steps of a table.
    pub const MOST: u8 = 2;

    pub fn growth(self) -> u8 {
        match self {
            Learn::No => 0,
            Learn::Tables(g) | Learn::Pools(g) => g,
        }
    }

    /// The same tables, grown `g` times.
    pub fn grown(self, g: u8) -> Learn {
        match self {
            Learn::No => Learn::No,
            Learn::Tables(_) => Learn::Tables(g),
            Learn::Pools(_) => Learn::Pools(g),
        }
    }

    /// Entries a learned table binds, the last one empty: [`IMAGE_TABLE_LEN`], four times as many
    /// with each growth. (The RE Engine shades every surface on the screen in one draw a material
    /// program: it reads hundreds of textures from a table, and those past the 63 bound were black.)
    pub fn len(self) -> u32 {
        IMAGE_TABLE_LEN << (2 * self.growth())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub stage: Stage,
    /// Number of user-data dwords.
    pub user_sgprs: u16,
    /// First SGPR receiving user data (8 for NGG shaders, 0 otherwise).
    pub user_base: u16,
    /// The program's address. Translations do not depend on it (the
    /// shader reads it from the SGPR data, `code_base_offset`), except for
    /// the DS_WAVEMASK diagnosis filter.
    pub code_base: u64,
    /// Wave64 (else wave32): lane numbering for cross-lane operations.
    pub wave64: bool,
    pub ps_input_addr: u32,
    pub ps_inputs: Vec<PsInput>,
    /// Fragment barycentrics and per-vertex inputs are available
    /// (VK_KHR_fragment_shader_barycentric): the barycentric VGPRs hold the
    /// real (i, j) and v_interp_mov reads each vertex's value.
    pub barycentric: bool,
    /// Without them: a generated geometry shader hands a pixel stage that
    /// reads per vertex each vertex's values and the barycentrics as inputs
    /// (`gs::bary_gs`; `Output::bary_gs` names their locations).
    pub bary_gs: bool,
    pub mrt: [MrtSpec; 8],
    pub cs_local_size: [u32; 3],
    /// COMPUTE_PGM_RSRC2 (TGID enables, TG size, TIDIG count, LDS size).
    pub cs_rsrc2: u32,
    pub resources: Vec<ResSpec>,
    /// Binding index of the first binding (stages share one descriptor set).
    pub binding_base: u32,
    /// Debugging: (pc, register): the value of the register after the
    /// instruction at `pc` replaces the color of every MRT export ((v, v, v,
    /// 1) as float), or (compute) the data of every image and buffer store.
    /// The register is a VGPR number, or an SGPR with PROBE_SGPR; with
    /// PROBE_UINT / PROBE_SINT its integer value is converted to float.
    /// A probed pixel program discards nothing: every covered pixel shows
    /// its value (0 where the instruction did not run).
    pub probe: Option<(u32, u32)>,
    /// Debugging (compute): (pc, workgroup id): after each execution of the
    /// instruction at pc, the invocations of that workgroup write their
    /// registers to the debug binding (see [`DUMP_STRIDE`]). Vertex stage:
    /// (pc, [first vertex index, instance index, instances n]): the
    /// invocations of the n instances from that one with vertex indices from
    /// the first one do (8192 / n slots per instance; n 0 counts as 1). With
    /// [`DUMP_POS`] in n, at a position export: only the exported position,
    /// four dwords per slot, 64 vertex slots per instance (n & !DUMP_POS
    /// instances, up to 16384).
    pub dump: Option<(u32, [u32; 3])>,
    /// The loop-and-switch dispatcher instead of structured control flow:
    /// for every program, or for programs with loops only (A/B comparisons).
    pub force_dispatcher: bool,
    pub dispatcher_for_loops: bool,
    /// Structured control flow with each block inside the guarded region of
    /// its immediate dominator (`emit_nested`): its guard is tested only in
    /// passes where the dominator ran, instead of every block's guard on
    /// every pass.
    pub dom_nest: bool,
    /// One variable per register (programs without relative addressing),
    /// else the register files as arrays (the earlier form, for A/B).
    pub reg_vars: bool,
    /// Runs of vector instructions that only touch their own lane's
    /// registers (`lane_local`) are translated inside one lane guard (`if`
    /// this lane is active) with plain register writes, instead of a select
    /// against the old value for every write (smaller programs: compile time
    /// grows with their size).
    pub lane_guards: bool,
    /// Storage images whose instructions select mip levels (image_store_mip,
    /// image_load_mip) are bound one view per level
    /// (`BindingKind::StorageImageMips`); else as one view of the T#'s base
    /// level that every level is written to (the earlier form, for A/B).
    pub mip_views: bool,
    /// Hardware LOD statistics (`sceAgcDcbGetLodStats`, the title's texture
    /// streaming feedback): sampling instructions on textures whose T#
    /// enables counting record the finest mip they sample and a count in
    /// the T#'s counter bank (`BindingKind::LodStats`, [`LOD_INFO_ENABLED`]).
    pub lod_stats: bool,
    /// With `lod_stats`: a bank's mip is stored only when it is finer than
    /// the one the bank holds (read first: banks only get finer between
    /// resets, so a stale read costs an atomic at most), and counts go to
    /// the count slot the subgroup's position selects (`LOD_COUNT_SLOTS`):
    /// the statistics cost the vista 4% of its GPU time as one min and one
    /// add on one address per bank and subgroup (FINDINGS.md 2026-10-30).
    pub lod_lean: bool,
    /// Image tables with more entries than are bound and no list of records to pick them
    /// ([`learned_table`]) bind the entries the program was seen to use: each has the list of
    /// their offsets ([`learn_info_offset`]), and a lane that finds its own missing reads the
    /// last entry (none) and notes the offset in `BindingKind::Missed`.
    pub learn: Learn,
    /// Pixel stage: the depth and stencil tests run before the shader
    /// (DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER, D3D's [earlydepthstencil]), so
    /// fragments that fail them do not run it and its image and buffer stores
    /// do not happen (`EarlyFragmentTests`; not with a depth export). Without
    /// it a Vulkan fragment shader with stores runs for every rasterized
    /// fragment: the courtyard's decal volumes (stencil-marked boxes whose
    /// shader rewrites the G-buffer through image stores) darkened the whole
    /// screen rectangle of a box instead of the ground inside it.
    pub early_tests: bool,
    /// Pixel stage: the title's state lets the depth and stencil tests run
    /// before a program that writes no memory and exports no depth without
    /// changing what it draws (the hardware tests early there): the program
    /// cannot kill (DB_SHADER_CONTROL.KILL_ENABLE clear, no coverage or
    /// depth export) or the draw writes neither depth nor stencil (a kill then
    /// undoes nothing a test wrote), and no alpha to coverage while it does.
    /// Such programs declare EarlyFragmentTests when they write no memory
    /// themselves (`writes_memory`): the LOD statistics' atomics (and any
    /// side effect of ours) otherwise make the driver run them for every
    /// rasterized fragment, hidden ones too (the Arcade's G-buffer passes
    /// through its ivy: 1.2 ms a draw, FINDINGS.md 2026-10-30). A kill at a
    /// valid-mask export then drops the fragment's colors only, as the
    /// hardware's export without KILL_ENABLE does.
    pub early_ok: bool,
    /// Pixel stage: what the title promises of the depth its program exports
    /// (DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT, D3D's SV_DepthLessEqual and
    /// SV_DepthGreaterEqual). With the promise the hardware drops what is
    /// hidden before the program runs, as it does for a program without a
    /// depth export; without it every covered pixel runs the program.
    pub depth_side: DepthSide,
    /// Compute: translate per lane, each invocation a wave of one, even when
    /// the program would run in lockstep or wave-mask mode: for programs
    /// whose cross-lane operations only scalarize per-lane work (their
    /// lane masks OR-reduced across the wave and walked with s_ff1, values
    /// broadcast with v_readlane / v_readfirstlane in waterfall loops, LDS
    /// slots addressed by lane): walking only this lane's part gives each
    /// lane the same result. The runtime decides per program (its list of
    /// verified programs).
    pub per_lane: bool,
    /// Per lane: EXEC and VCC branches are decided for the 32-lane subgroup
    /// (`branch_cond`), for programs whose cross-lane reads (after saving
    /// EXEC and enabling all lanes) must find lanes EXEC masked off earlier.
    /// It costs time where lanes would have skipped a region alone.
    pub lane_votes: bool,
    /// Compute: no lockstep (and wave-mask) mode although cross-lane
    /// operations sit in code the invocations may not all run, for programs
    /// whose such reads are waterfall loops (v_readfirstlane: each 32-lane
    /// subgroup walks its own lanes' values), wave-wide OR reductions of
    /// per-lane masks walked with s_ff1 under per-lane tests (each subgroup
    /// walks its own half) and DPP within quads and rows, and that use no
    /// LDS: each subgroup then gives its lanes the wave's results. The
    /// runtime decides per program (its list of verified programs).
    pub lockstep_off: bool,
    /// The translation switches this spec is translated with ([`tr_set`]'s bits), where the
    /// session gives them itself (the runtime's `tune tr_set`, which changes while a title runs);
    /// 0: as the environment says. Kept with a stored spec (words written before it read as 0).
    pub tr_set: u32,
    /// Compute, wave-mask mode: subgroup waves (see the module
    /// documentation): each subgroup a wave of its own, no workgroup
    /// barriers. For wave64 programs without LDS whose lane-0 elections,
    /// appends and reductions are per wave and that use no lane index as
    /// data, so that two waves of 32 lanes give what one of 64 gives. The
    /// runtime decides per program (its list of verified programs).
    pub sg_waves: bool,
    /// Compute: wave-aggregated appends done per subgroup ([`Appends`]),
    /// when all of the program's are of that form (the runtime sets it for
    /// programs with one, `has_append`).
    pub sg_appends: bool,
    /// Per-invocation translations (not lockstep, wave-mask mode or lane
    /// votes): where this invocation's EXEC bit is known set
    /// ([`active::known_active`]), register writes are plain (no select, no
    /// lane guard) and stores unguarded.
    pub known_active: bool,
    /// Scalar buffer loads (`s_buffer_load`, a dynamic `s_load` through a
    /// binding) of buffers that only scalar loads read, without a range check
    /// of each dword (`Output::unchecked_res`): the device reads 0 past a
    /// binding's range (robustness2's robustBufferAccess2), and the runtime
    /// binds such a buffer to end where the checks did, and an empty or
    /// unmapped resource as a null descriptor.
    pub hw_bounds: bool,
    /// Every `image_bvh*_intersect_ray` answers "nothing hit" without reading the tree
    /// (the runtime's `DS_BVH_MISS`, a trick that switches ray tracing off: the program's walk
    /// ends at its first node, and what it writes is its no-hit result).
    pub bvh_miss: bool,
    /// Every `image_bvh*_intersect_ray` runs as the device's own instruction ([`BVH_SET`]) instead
    /// of the test in arithmetic: the device offers it and reads nodes in the console's format.
    /// Set only for programs that test rays, so every other translation keeps its key.
    pub bvh_hw: bool,
    /// Vertex stage of a draw whose arguments the GPU reads (indexed
    /// indirect draws, see the runtime's `DrawArgs::gpu_args`): this SGPR
    /// receives the start instance (`gl_BaseInstance`), as the command
    /// processor writes it into the user SGPR the packet names, and the
    /// instance id VGPR counts from 0.
    pub base_instance_sgpr: Option<u16>,
    /// The SGPR data binding covers many commands' data and this stage reads
    /// its own from a dword offset in a push constant at this byte offset
    /// ([`sgpr_pc_offset`]): the runtime binds its ring once per batch and
    /// pushes each command's offset, so a command whose resources equal the
    /// one before pushes no descriptors. None: the binding starts at the
    /// command's data.
    pub sgpr_pc: Option<u32>,
    /// Buffer resources are read and written through device addresses
    /// (`PhysicalStorageBuffer64`): each is listed as `BindingKind::Address`
    /// without a descriptor, and the runtime writes its range's address and
    /// size into the SGPR data's address block ([`addr_info_offset`]).
    /// Accesses outside the range read 0 (the block's zero page) and do not
    /// write, as robust buffer access did for descriptors.
    pub addresses: bool,
    /// Compute, with `addresses`: one dispatch runs consecutive dispatches of
    /// the program (`BATCH_ENTRY_DWORDS` per workgroup): the push constant
    /// at byte 0 holds the dword offset of a table in the SGPR data binding
    /// (the whole ring), and workgroup x's entry gives its command's SGPR
    /// data offset and its workgroup x within that command.
    /// Vertex and pixel stages, with `addresses`: one multi-draw runs
    /// consecutive draws of the programs (`BATCH_DRAW_ENTRY_DWORDS` per
    /// draw): the vertex stage reads the table's offset from push constant
    /// byte 0 and its draw's entry by `DrawIndex` (its own SGPR data offset
    /// and the pixel stage's), and hands the pixel stage its offset in a
    /// flat varying at `BATCH_VARYING`.
    pub batched: bool,
    /// Mirror mode (the runtime's `DS_RESIDENT=2`): every buffer store and
    /// atomic also sets the bits of the dwords it writes in the written-bit
    /// map (`BindingKind::Marks`: one bit per dword of the mirror), from its
    /// resource's first map word in dword 3 of the resource's address-block
    /// entry (u32::MAX: not marked; a marked binding starts at a multiple of
    /// 128 bytes of the mirror). Only dwords inside the bound range count.
    pub write_marks: bool,
    /// With `write_marks`, timing only (the runtime's `tune mark_touch 0`):
    /// stores set their dwords' bits but do not enter their pages in the
    /// touched-page list (`touch_page`), so write-backs find nothing to
    /// write and GPU writes never reach guest memory.
    pub marks_untouched: bool,
    /// With `write_marks` (the runtime's front end 2): a store reads its
    /// page's touched bit first and sets it (the atomic whose result decides
    /// the list append) only when it finds it clear, and the mark words one
    /// store sets in one page touch that page once (`touch_page`).
    pub touch_test: bool,
    /// With `write_marks`, an exact ballast (the runtime's `tune tr_ballast`
    /// bit 0): every store's marking is done twice. The second sets the
    /// same bits and finds its pages touched, so what reaches guest memory
    /// is the same and only the marking's cost doubles: what it takes from
    /// live frames prices a leaner form.
    pub mark_twice: bool,
    /// Exact ballast (diagnosis, the runtime's `tune tr_ballast` bit 2):
    /// each store's page-touch test (`touch_test`: the load of the page's
    /// touched bit and the branch on it) done twice, both loads volatile.
    pub touch_twice: bool,
    /// Exact ballast (diagnosis, `tune tr_ballast` bit 3): each store's
    /// partitioned reduction and its leader's OR into the map done twice
    /// (`marks_part`; not the page touch).
    pub part_twice: bool,
    /// Exact ballast (diagnosis): two dependent loads of the SGPR data
    /// before the user SGPRs, whose loads then depend on them (zero offsets
    /// at run time): what fetching a stage's descriptors from memory at its
    /// start would cost the GPU.
    pub dep_loads: bool,
    /// With `write_marks`, the lanes of a store that mark one map word OR
    /// their bits by a partitioned reduction (OpGroupNonUniformPartitionEXT:
    /// the device offers VK_NV_shader_subgroup_partitioned), the
    /// partition's lowest lane storing them: the same bits and pages as the
    /// subgroup ORs over up to five words and the per-lane path, in one
    /// reduction per word.
    pub marks_part: bool,
    /// With `write_marks`, stores into pages whose bit is set in the map's
    /// held region (`kernels::MARK_HELD_AT`: front end 4's held pages) set
    /// no marks and touch no page (C5: a held page's release copies it
    /// whole from the mirror, so its words need no marks).
    pub marks_held: bool,
    /// With `write_marks` and without `marks_part`: each lane of a store ORs its own bits into
    /// the map, after a load that tells whether they are set already, instead of the subgroup's
    /// lanes combining theirs in up to five reductions: the same bits and pages, in far fewer
    /// instructions.
    pub marks_lean: bool,
    /// How the SGPR data binding is declared: 0 a storage buffer (u32
    /// array), 1 a uniform buffer (`BindingKind::SgprUniform`: a std140
    /// array of uvec4 sized to the plan's SGPR data) where the binding is the
    /// command's own range (not with `sgpr_pc` or `batched`, whose binding is
    /// the whole ring; at most [`SGPR_UBO_MAX_DWORDS`]), else a storage
    /// buffer decorated NonWritable; 2 a storage buffer decorated
    /// NonWritable; 3 as 1, and batched compute translations read a uniform
    /// buffer of [`SGPR_WINDOW_DWORDS`] (the runtime binds a window of the
    /// ring holding the run's table and its commands' SGPR data, the table
    /// offset and the entries relative to it). NVIDIA reads uniform buffers
    /// through the constant cache (operands and uniform registers instead of
    /// per-lane loads).
    pub sgpr_ubo: u8,
    /// GPU-resolved chains (RENDERER.md "GPU-resolved item passes"; needs
    /// `addresses`): bit k set, the plan's load k is read by the shader
    /// itself from the address its base SGPRs hold when it runs, through the
    /// guest page table (the address block's header dwords 2-3 hold the
    /// table's device address; [`PT_BASE`]); its words are not taken from
    /// the SGPR data. Pages the table does not map read 0.
    pub gpu_loads: u64,
    /// Bit r set: buffer resource r (read-only) is addressed through the V#
    /// its instructions' SGPRs hold when they run and the guest page table:
    /// base, stride and range from the V# (as `Vsharp::extent` and
    /// `index_limit`), bytes outside the range read 0; its info block and
    /// address entry are unused with `addresses`. On macOS without it, the per-resource
    /// address entry holds a draw-time V# snapshot and only these buffers use
    /// physical addresses.
    pub gpu_res: u64,
    /// GPU-resolved buffers (`gpu_res`) read one buffer that holds
    /// [PT_BASE, PT_END) at guest offsets (front end 2's mirror) instead of
    /// going through the page table: the device address of guest PT_BASE in
    /// it is in the resource's address entry (dwords 0-1, unused otherwise),
    /// addresses outside the span read 0, and their reads are not counted.
    /// GPU-resolved scalar loads read the mirror too (its address in the
    /// address block's header, dwords 2-3), outside the span the zero page,
    /// uncounted (`report_miss`).
    pub pt_linear: bool,
    /// Compute: the LDS lives in device memory (`BindingKind::LdsSlices`), a slice per running
    /// workgroup, instead of workgroup memory: for a host whose workgroup memory is smaller than
    /// the program's LDS (Metal: 32 KiB, the console up to 64 KiB).
    pub lds_device: bool,
    /// Pixel: the device orders overlapping fragments' critical sections
    /// (`VK_EXT_fragment_shader_interlock`, pixel interlock): a program with primitive-ordered
    /// pixel shading waits (`pops_waits`) then runs its body as one ordered critical section
    /// (`PixelInterlockOrderedEXT`), as the console orders them; without it the waits only pass.
    pub pops_interlock: bool,
    /// Multisampled resources (T# types 14/15, instruction dims 6/7) are multisampled images on
    /// the host (the runtime's `tune msaa_real`): declared `MS`, and every access names its sample
    /// (the instruction's fragment coordinate, sample 0 for sampling instructions). false: they are
    /// single-sampled images, and a sample index reads and writes the one texel (`mem::image`).
    pub ms_real: bool,
    /// Compute: the device's subgroups can be the program's waves: 32 lanes, or 64 for a module
    /// that asks for them ([`WAVE_SUBGROUPS_MARK`]), and it reconverges maximally (`VK_KHR_shader_maximal_reconvergence`): the invocations a block
    /// runs together are the lanes EXEC has on. A single wave whose lockstep comes only from
    /// cross-lane operations in code not every lane runs then runs without it where each such
    /// operation is exact over the invocations present ([`wave_subgroup_plan`]): steps of a
    /// whole-wave reduction ([`crate::wavered`]), done as one subgroup reduction; DPP without
    /// fetch-inactive and first-lane reads outside whole-wave code. The runtime sets it from
    /// the device.
    pub wave_sg64: bool,
    /// Compute: the device runs compute programs in subgroups of exactly 32 lanes, each 32
    /// consecutive invocations of the workgroup (Metal's SIMD groups; Vulkan where pipelines
    /// require 32-lane subgroups). Where subgroups of 64 are missing (`wave_sg64` off), a wave64
    /// program of several waves that needs whole lane masks then runs each wave as a *pair* of
    /// subgroups ([`T::pair`]) instead of with masks each lane sees only its own bit of. A
    /// device capability, set once by the runtime; part of the key.
    pub pair_waves: bool,
    /// Compute: the dispatch is sized in threads (`COMPUTE_DISPATCH_INITIATOR.
    /// USE_THREAD_DIMENSIONS`) and may end inside a workgroup. The hardware starts the last
    /// workgroup with only the threads asked for; here whole workgroups run, and the lanes past
    /// the size in the SGPR data ([`thread_limit_offset`]) start with their EXEC bit off.
    pub partial: bool,
    /// Diagnosis (vertex stage): (a threshold as f32 bits, the program's code hash): every
    /// vertex whose exported position is finite with |x|, |y| or |w| above the threshold counts
    /// in the debug binding's slot of the hash ([`outlier_slot`], [`OUTLIER_STRIDE`]): the
    /// hash, a count, the largest magnitude and a sample position.
    pub outlier: Option<(u32, u64)>,
    /// Vertex stage: what the console's clipper and viewport transform do with the exported
    /// position that the host's fixed ones do not, applied to the position (`POS_*` bits; 0
    /// none). The draw sets the host viewport to match (`gpu::exec::draw::window_transform`).
    ///
    /// From bit 8 on: the clip and cull distances among its exports ([`clip_bits`]).
    pub pos_xform: u32,
    /// Vertex stage: an NGG primitive shader that makes its own primitives (it asks for its
    /// output with GS_ALLOC_REQ and exports them), run as a mesh stage ([`mesh::ngg_to_mesh`])
    /// for point-list draws. The program runs as the console's subgroup does, a workgroup of
    /// [`mesh::NGG_THREADS`] threads with its LDS in workgroup memory (`cs_rsrc2`'s LDS size,
    /// [`mesh::ngg_rsrc2`]).
    pub ngg_mesh: bool,
    /// Vertex stage: the byte offset from the program's start of the back half of a fused pair
    /// (sceAgcFuseShaderHalves: an export stage's front half and a geometry back half, its own
    /// code linked in at that offset); 0 none. The front half ends with `s_setpc_b64 s[6:7]`, the
    /// address the hardware gives merged stages (a text program), so s[6:7] start as the
    /// back half's address. [`MERGED`]: a geometry stage whose halves are one program already.
    pub fused_back: u32,
    /// A pass of a tessellated draw ([`tess::Tess`] packed; 0: none): the merged LS-HS program
    /// as a compute stage or the domain program as a vertex stage, with the console's input
    /// registers for them.
    pub tess: u64,
}

/// `Spec::pos_xform`: clip-space z from -w to w (PA_CL_CLIP_CNTL.DX_CLIP_SPACE_DEF clear) moved
/// to the host's 0..w: z' = (z + w) / 2. The viewport's depth range then spans
/// [offset - scale, offset + scale].
pub const POS_GL_Z: u32 = 1;
/// `Spec::pos_xform`: a negative viewport X scale (a mirrored viewport; host viewports have
/// positive widths): x' = -x, the viewport then |scale| wide. The mirrored screen-space winding
/// is the console's.
pub const POS_NEG_X: u32 = 2;
/// `Spec::pos_xform`: pre-transformed X and Y (PA_CL_VTE_CNTL without the X and Y scale and
/// offset): x / w and y / w are already screen coordinates. The host viewport is
/// [`SCREEN_EXTENT`] square from the origin: x' = 2x / SCREEN_EXTENT - w.
pub const POS_SCREEN: u32 = 4;
/// `Spec::pos_xform` with [`POS_SCREEN`]: VTX_XY_FMT, X and Y not divided by w either:
/// x' = w (2x / SCREEN_EXTENT - 1).
pub const POS_XY_RAW: u32 = 8;
/// `Spec::pos_xform`: VTX_Z_FMT, z not divided by w: z' = z w (before [`POS_GL_Z`]).
pub const POS_Z_RAW: u32 = 16;
/// The part of `Spec::pos_xform` that PA_CL_VS_OUT_CNTL gives: which of the eight distances clip
/// (bits 0..8 of the register) and cull (8..16), and the vectors exported beside the position
/// (21: point size, layer and viewport; 22 and 23: distances 0..4 and 4..8). 0 without any
/// distance in use.
pub fn clip_bits(vs_out_cntl: u32) -> u32 {
    let vectors = vs_out_cntl >> 22 & 3;
    let exported = (vectors & 1) * 0x0F0F | (vectors >> 1) * 0xF0F0;
    match vs_out_cntl & exported {
        0 => 0,
        used => (used | vs_out_cntl & 0xE0_0000) << 8,
    }
}

/// `Spec::pos_xform`: the vertices choose their render target layer (PA_CL_VS_OUT_CNTL
/// USE_VTX_RENDER_TARGET_INDX, bit 18, with the miscellaneous vector exported, bit 21). Set for a
/// fused geometry stage alone (`Spec::fused_back`): its mesh stage writes each primitive's layer.
pub const POS_LAYER: u32 = 1 << 26;

/// `Spec::ps_input_addr` beside the register's bits, with `Spec::ms_real`: the draw iterates its
/// samples (PA_SC_MODE_CNTL_1 PS_ITER_SAMPLE with DB_EQAA PS_ITER_SAMPLES): the ancillary input carries
/// the sample (the program then runs once a sample); without it the sample there is 0 and the
/// program runs once a pixel, as on the console.
pub const PS_ITER_SAMPLES: u32 = 1 << 29;

/// `Spec::ps_input_addr` beside the register's bits: the ancillary input (bit 13) carries the layer
/// drawn into (0 without the mark, as before 2026-12-22: no draw had chosen one).
pub const PS_LAYER: u32 = 1 << 31;

/// [`POS_LAYER`] and the vector it lies in, as PA_CL_VS_OUT_CNTL has them (0: no layer chosen).
pub fn layer_bits(vs_out_cntl: u32) -> u32 {
    if vs_out_cntl >> 18 & 1 != 0 && vs_out_cntl >> 21 & 1 != 0 { POS_LAYER | 1 << 29 } else { 0 }
}

/// [`clip_bits`] with the distances that cull made distances that clip, for devices that have
/// clip distances alone (Metal: MSL has no cull distance). A triangle all of whose corners are
/// behind such a distance is gone either way; one that crosses it is cut at the crossing instead
/// of drawn whole.
pub fn cull_as_clip(bits: u32) -> u32 {
    bits & !0x00FF_0000 | bits >> 8 & 0xFF00
}

/// For position export `n` (1..4) under `Spec::pos_xform` `x`: the first of the four distances it
/// holds, None when it holds something else.
fn clip_export(x: u32, n: u32) -> Option<u32> {
    let has = |bit: u32| x >> (8 + bit) & 1;
    let at = n.checked_sub(1 + has(21))?;
    match (has(22), has(23), at) {
        (1, _, 0) => Some(0),
        (0, 1, 0) | (1, 1, 1) => Some(4),
        _ => None,
    }
}

/// The host viewport's side for [`POS_SCREEN`] (a power of two: the scaling is exact; at least
/// any target's size, so the host's viewport clipping cuts nothing a target holds).
pub const SCREEN_EXTENT: f32 = 16384.0;

/// The extended instruction set of RADV's experimental VK_MESAX_shader_bvh_intersect_ray
/// (`drivers/radv-bvh`), whose one instruction, [`BVH_INTERSECT_RAY`], is the hardware's
/// `image_bvh64_intersect_ray` (`Spec::bvh_hw`).
pub const BVH_SET: &str = "SPV_MESAX_shader_bvh_intersect_ray";
/// `BvhIntersectRayMESAX`: descriptor (uvec4, one for the subgroup), node pointer (uvec2), extent,
/// origin, direction, inverse direction; the four result dwords (uvec4).
pub const BVH_INTERSECT_RAY: u32 = 1;

/// The guest page table of GPU-resolved chains (`Spec::gpu_loads`,
/// `gpu_res`): per 4 KiB page of [PT_BASE, PT_END) a u64, the device address
/// where the page's contents are for the GPU (0: none).
#[cfg(not(target_os = "macos"))]
pub const PT_BASE: u64 = 0x3_0000_0000;
#[cfg(not(target_os = "macos"))]
pub const PT_END: u64 = 0x18_0000_0000;
/// (macOS: the guest's mappings land from 0x70_0000_0000, `gpu::resident::MIRROR_BASE`.)
#[cfg(target_os = "macos")]
pub const PT_BASE: u64 = 0x70_0000_0000;
#[cfg(target_os = "macos")]
pub const PT_END: u64 = 0x78_0000_0000;
pub const PT_PAGE_SHIFT: u32 = 12;
/// Byte offset, from the table's address, of the u64 device address of
/// its feedback words (u32: reads through unmapped pages, then the last
/// such guest address, low and high).
pub const PT_FEEDBACK: u64 = ((PT_END - PT_BASE) >> PT_PAGE_SHIFT) * 8;
/// Byte offset, from the table's address, of the mirror's device address (u64: that of guest
/// PT_BASE in the buffer that holds the whole span at guest offsets).
pub const PT_MIRROR: u64 = PT_FEEDBACK + 8;
/// Set in an entry (a page's address, its low bits free): the mirror holds the page current, for
/// reads. The write-back stores to the entry's address all the same.
pub const PT_IN_MIRROR: u64 = 1;
/// Set in an entry: the runtime knows that programs read the page's region (below). A program that
/// finds it clear in a mapped entry stores 1 into the region's word, so reads cost that only until
/// the runtime has looked.
pub const PT_KNOWN: u64 = 2;
/// The entry's bits that are no address.
pub const PT_FLAGS: u64 = PT_IN_MIRROR | PT_KNOWN;
/// The regions reads are reported by: 256 KiB each, a u32 per region from [`PT_REGIONS`] bytes into
/// the feedback words. (64 pages, what front end 2 checks for CPU writes at a time: every page of a
/// region read once is checked before each such command from then on.)
pub const PT_REGION_SHIFT: u32 = 18;
pub const PT_REGIONS: u64 = PT_MISSES + 8 * PT_MISS_SLOTS;
/// Byte offset into the feedback words of the last guest address read unmapped in each of
/// [`PT_MISS_SLOTS`] groups of 64 KiB blocks (u64; 0: none since the runtime took it). With the
/// last address alone, a program that keeps reading where the title has no memory hid every page
/// the runtime could have imported.
pub const PT_MISSES: u64 = 64;
/// Diagnosis ([`pt_count`]): byte offset into the feedback words of a u32 per 64 MiB chunk of
/// guest memory ([`PT_COUNT_SHIFT`], [`PT_COUNT_CHUNKS`] of them): the lookups through the table at
/// addresses in it, wrapping. Behind the regions' words.
pub const PT_CHUNK_READS: u64 = PT_REGIONS + 4 * ((PT_END - PT_BASE) >> PT_REGION_SHIFT);
pub const PT_COUNT_SHIFT: u32 = 26;
pub const PT_COUNT_CHUNKS: u64 = PT_SPACE >> PT_COUNT_SHIFT;
/// One page in this many is counted (a power of two): the counts are a sample, times this.
pub const PT_COUNT_SAMPLE: u64 = 64;
/// (A power of two.)
pub const PT_MISS_SLOTS: u64 = 64;
/// Byte offset into the feedback words of the odd u64 that deals the blocks out to the slots
/// ([`miss_slot`]): another one each time the runtime takes the slots. By the address's own bits,
/// two blocks that met in a slot met there for good, and one read a million times a frame hid the
/// other: a table of addresses not imported yet reads as zeros, the program then reads at those
/// zeros, and the table's page was never named.
pub const PT_MISS_MIX: u64 = 16;
/// Byte offset into the feedback words of a u64 nobody reads: reads below [`PT_MISS_FLOOR`].
pub const PT_MISS_NONE: u64 = 24;
/// No title has memory below: a zero base and a 32-bit offset. Such reads are counted, but take no
/// slot.
pub const PT_MISS_FLOOR: u64 = 1 << 32;
/// `Spec::ps_input_addr` beside the register's bits: SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS, so the
/// front-face input (bit 12) reads 0xFFFFFFFF for a front face and 0 for a back face, rather than
/// +1.0 and -1.0. Programs test it as an integer then (`v_cmp_eq_u32 0`: back).
pub const PS_FRONT_FACE_ALL_BITS: u32 = 1 << 30;

/// What a slot is picked by: the address's 64 KiB block.
pub const PT_MISS_SHIFT: u32 = 16;

/// The slot of a read at `guest` while the feedback words hold `mix` (what `report_miss` computes);
/// None below [`PT_MISS_FLOOR`].
pub fn miss_slot(guest: u64, mix: u64) -> Option<u64> {
    (guest >= PT_MISS_FLOOR).then(|| (guest >> PT_MISS_SHIFT).wrapping_mul(mix) >> (64 - PT_MISS_SLOTS.trailing_zeros()))
}
/// Byte offset, from the table's address, of the directory of the guest addresses outside
/// [PT_BASE, PT_END): per 2 MiB below `PT_SPACE` a u64, the device address of a leaf (512
/// entries, one per 4 KiB page, as the table's) or 0. Where a title's memory lands is the
/// title's choice (fixed mappings); one flat table over all of it would take 2 GiB. Entry 0
/// stays 0: what has no entry is looked up there.
pub const PT_DIR: u64 = PT_FEEDBACK + 256;
/// Guest memory a directory entry covers (log2).
pub const PT_DIR_SHIFT: u32 = 21;
/// The end of the guest addresses the directory covers (its size: 34 MiB): that of all guest
/// memory, which the runtime's table checks as it is compiled. GTA VI maps its
/// streamed memory from 0x400_0000_0000 up: with an end of 1 << 40 no program could read it, each
/// read gave 0 whatever was imported, and its culling programs left every mesh out (2026-12-18).
/// NBA 2K27 keeps its heaps in the fixed area of the Memory Manager, 8 to 8.5 TiB.
pub const PT_SPACE: u64 = 0x880_0000_0000;

/// The block (`gpu::block`): one reservation that holds the mirror, behind it the zero page
/// ([`block_zero`]) and 2 MiB on the guest page table ([`block_table`]), so that its address alone
/// reaches all three. It comes in two sizes, one a session ([`set_block_packed`]): the mirror holds
/// all of guest [PT_BASE, PT_END) at guest offsets, or, for a driver that makes no buffer so large,
/// only the two areas titles use, the second right behind the first ([`mirror_offset`]). What lies in
/// neither goes through the page table alone, as memory past PT_END does.
///
/// The areas, as offsets from PT_BASE: the system's area (from PT_BASE on, 22 GiB) and the
/// application's (from 64 GiB on, 20 GiB; titles map there by addresses of their own).
#[cfg(not(target_os = "macos"))]
pub const MIRROR_AREAS: [(u64, u64); 2] = [(0, 22 << 30), (0x10_0000_0000 - PT_BASE, 20 << 30)];
/// (macOS: the whole span is 32 GiB, one area.)
#[cfg(target_os = "macos")]
pub const MIRROR_AREAS: [(u64, u64); 2] = [(0, PT_END - PT_BASE), (PT_END - PT_BASE, 0)];
/// How far the second area lies below its guest offset in the packed mirror.
pub const MIRROR_MOVED: u64 = MIRROR_AREAS[1].0 - MIRROR_AREAS[0].1;
const _: () = assert!(MIRROR_AREAS[0].0 == 0 && MIRROR_AREAS[1].0 >= MIRROR_AREAS[0].1 && MIRROR_AREAS[1].0 + MIRROR_AREAS[1].1 <= PT_END - PT_BASE);

static BLOCK_PACKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Has the session's block be the small one. Before the first translation and the first use of the
/// mirror; part of every program's key.
pub fn set_block_packed(on: bool) {
    BLOCK_PACKED.store(on, std::sync::atomic::Ordering::Release);
}

#[inline]
pub fn block_packed() -> bool {
    #[cfg(test)]
    if let Some(b) = TEST_BLOCK_PACKED.with(|c| c.get()) {
        return b;
    }
    BLOCK_PACKED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's session setting for [`block_packed`] on its own thread.
    static TEST_BLOCK_PACKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Where the mirror holds the byte `rel` past PT_BASE, None where it doesn't. The one place that
/// says so to the runtime; programs and kernels work out the same ([`mem::mirror_place`] and the
/// write-back's `build_scatter`), and the tests hold the three against each other.
#[inline]
pub fn mirror_offset(rel: u64) -> Option<u64> {
    if !block_packed() {
        return (rel < PT_END - PT_BASE).then_some(rel);
    }
    let [(_, first), (at, second)] = MIRROR_AREAS;
    if rel < first {
        Some(rel)
    } else if rel.wrapping_sub(at) < second {
        Some(rel - MIRROR_MOVED)
    } else {
        None
    }
}

/// The byte past PT_BASE that the mirror's byte `off` holds ([`mirror_offset`]'s inverse).
#[inline]
pub fn mirror_rel(off: u64) -> u64 {
    if block_packed() && off >= MIRROR_AREAS[0].1 { off + MIRROR_MOVED } else { off }
}

/// The mirror's size, and so the zero page's place in the block.
#[inline]
pub fn block_zero() -> u64 {
    if block_packed() { MIRROR_AREAS[0].1 + MIRROR_AREAS[1].1 } else { PT_END - PT_BASE }
}

/// The page table's place in the block (at the same place within a large page as the zero page).
#[inline]
pub fn block_table() -> u64 {
    block_zero() + (2 << 20)
}

/// The largest SGPR data a uniform-buffer binding holds (`Spec::sgpr_ubo`;
/// Vulkan guarantees maxUniformBufferRange >= 16 KiB).
pub const SGPR_UBO_MAX_DWORDS: u32 = 4096;
/// A batched compute translation's uniform window of the ring
/// (`Spec::sgpr_ubo` 3; needs maxUniformBufferRange >= 64 KiB).
pub const SGPR_WINDOW_DWORDS: u32 = 16384;

/// Dwords per workgroup in a batched dispatch's table (`Spec::batched`):
/// the command's SGPR data offset, the workgroup's x in its command.
pub const BATCH_ENTRY_DWORDS: u32 = 2;
/// A batched translation's push constant with this bit set holds the
/// command's own SGPR data offset (a dispatch of its own, no table).
pub const BATCH_SINGLE: u32 = 1 << 31;
/// Dwords per draw in a batched draw's table (`Spec::batched`): the vertex
/// and the pixel stage's SGPR data offsets.
pub const BATCH_DRAW_ENTRY_DWORDS: u32 = 2;
/// The location of the flat varying that carries a batched draw's pixel
/// stage's SGPR data offset (the vertex stage's parameters must leave it
/// free: `Output::param_mask` bit 28; a pixel stage reading a parameter
/// there is not translated batched). 28 keeps the interface within the
/// 128-component limits with the built-ins (a pixel stage's up to 12:
/// 28 * 4 + 1 + 12 = 125); at 31 the validation layer reported the batched
/// stages over maxVertexOutputComponents and maxFragmentInputComponents
/// (2026-11-18, while the GPU-resolved draws lost the device).
pub const BATCH_VARYING: u32 = 28;
/// The locations a stage's interface may use (`bary_gs_io`'s free ones lie
/// below it).
pub const VARYING_LOCATIONS: u32 = 31;

/// The byte offset of a stage's SGPR data offset in the push constants
/// (`Spec::sgpr_pc`): the vertex and pixel stages of a draw push both.
pub fn sgpr_pc_offset(stage: Stage) -> u32 {
    match stage {
        Stage::Fragment => 4,
        Stage::Vertex | Stage::Compute => 0,
    }
}

/// As derived, except that `base_instance_sgpr`, `sgpr_pc` and the later
/// switches are hashed only when set: translations and pipelines keyed by
/// the hash of a spec without them keep their keys (pipeline cache files
/// are named by them).
/// Software bounds for descriptor buffer accesses (set once, before any translation, by a
/// runtime whose device lacks robustBufferAccess2, e.g. MoltenVK on Metal): every dword a
/// shader reads or writes through a storage-buffer binding is checked against the binding's
/// length (`OpArrayLength`); reads past it give 0 and writes and atomics past it do nothing,
/// as the hardware and robust drivers do. Part of every spec's hash.
pub static SOFT_BOUNDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn soft_bounds() -> bool {
    SOFT_BOUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// No per-vertex fragment inputs (set once, before any translation, for MoltenVK: Metal's
/// shading language has no PerVertexKHR): an attribute the pixel stage reads per vertex is an
/// ordinary interpolated (or flat) input: v_interp_mov's P0 its interpolated value and P10/P20
/// zero (or, `PV_DERIVATIVES`, recovered from screen-space derivatives); a flat input's every
/// vertex is the provoking vertex's. Part of every spec's hash.
pub static NO_PER_VERTEX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn no_per_vertex() -> bool {
    NO_PER_VERTEX.load(std::sync::atomic::Ordering::Relaxed)
}

/// `NO_PER_VERTEX`: a vertex stage also writes parameter p (p < `FLAT_COPIES`) at location
/// `FLAT_COPY_BASE + p`, and a pixel stage reading p both interpolated and flat (an ID or bits
/// packed in a float beside interpolated values) takes the flat reads there, declared flat: the
/// provoking vertex's exact bits. (Interpolating three equal values rounds, and the bits read
/// as an integer were garbage: a different material per triangle, 2026-12-07.) Below
/// `BATCH_VARYING`; only when the vertex stage writes no parameter at the copies' locations.
pub const FLAT_COPY_BASE: u32 = 16;
pub const FLAT_COPIES: u32 = BATCH_VARYING - FLAT_COPY_BASE;

/// Whether vertex program `code` exports no parameter at or above `FLAT_COPY_BASE`.
fn flat_copy_fits(code: &[Inst]) -> bool {
    code.iter().filter(|i| i.enc == Enc::Exp).all(|i| !(32..64).contains(&i.exp_target()) || i.exp_target() - 32 < FLAT_COPY_BASE)
}

/// With `NO_PER_VERTEX`: P10 and P20 recovered from screen-space derivatives (a 2x2 solve per
/// quad) instead of zero. Exact in theory, but small and thin triangles amplify rounding into a
/// different wrong shade per triangle (2026-12-07: characters and foliage came out faceted), so
/// off by default: P0 = the interpolated value and P10 = P20 = 0 give the interpolated value
/// exactly to P0 + i*P10 + j*P20, the title's use. Part of every spec's hash.
pub static PV_DERIVATIVES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn pv_derivatives() -> bool {
    PV_DERIVATIVES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pixel stages translated with `Spec::bary_gs` read the other vertices' values as per-primitive
/// inputs (`PerPrimitiveEXT`) written by a mesh stage (`mesh::vertex_to_mesh`) instead of flat
/// inputs a geometry shader writes: the Metal backend on GPUs without per-vertex fragment inputs
/// or geometry shaders (Apple7-9). Part of every spec's hash.
pub static BARY_MESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn bary_mesh() -> bool {
    #[cfg(test)]
    if let Some(v) = BARY_MESH_HERE.with(|c| c.get()) {
        return v;
    }
    BARY_MESH.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// Tests: `vs_first_lane_own` as given, whatever the environment says.
    static VS_FIRST_LANE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A vertex stage's v_readfirstlane reads the lane's own value (`T::wave_read_first`): what the
/// console's wave packing gives where the title relies on it making the value uniform per wave.
/// `DS_VS_FIRST_LANE=subgroup`: the subgroup's first active lane as before (among the translator's
/// switches, `trcache::TRANSLATOR_ENV`).
pub fn vs_first_lane_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    VS_FIRST_LANE_TEST.with(|c| c.get()).unwrap_or_else(|| *ON.get_or_init(|| std::env::var("DS_VS_FIRST_LANE").ok().as_deref() != Some("subgroup")))
}

thread_local! {
    /// Tests: `vs_reductions_own` as given.
    static VS_REDUCTIONS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A vertex stage's MinU is its own head only for a proved bounded, independent list walk
/// ([`crate::wavered::minimum_walks_list`]), with dead partials and no live result SCC. Other
/// operations and unproved uses retain their steps. On by default with [`vs_first_lane_own`];
/// `DS_VS_REDUCTIONS=steps` disables it, `=proved` enables it as described on any platform, `=own`
/// without asking for the proof ([`vs_reductions_need_proof`]).
pub fn vs_reductions_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    vs_first_lane_own() && VS_REDUCTIONS_TEST.with(|c| c.get()).unwrap_or_else(|| *ON.get_or_init(|| match std::env::var("DS_VS_REDUCTIONS").ok().as_deref() {
        Some("steps") => false,
        _ => true,
    }))
}

/// Whether [`vs_reductions_own`] takes proved list walks only. Not on macOS, where subgroups do not
/// follow the waves and the steps of an unproved one end in the loop watchdog; `DS_VS_REDUCTIONS`
/// (`own`, `proved`) says otherwise. Tests that set the switch ask for the proof.
fn vs_reductions_need_proof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    VS_REDUCTIONS_TEST.with(|c| c.get()).is_some() || *ON.get_or_init(|| match std::env::var("DS_VS_REDUCTIONS").ok().as_deref() {
        Some("own") => false,
        Some("proved") => true,
        _ => !cfg!(target_os = "macos"),
    })
}

/// Vertex-stage first-lane reads translated as the lane's own value this run (`vs_first_lane_own`;
/// translations loaded from the store not counted).
pub static VS_OWN_LANE_SITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Programs and buffers this run translated with a V# over a whole heap read through the guest
/// page table (`analysis::address_windows`; translations loaded from the store not counted). The
/// rule acts in every title: a page not yet imported reads 0 until the next flip (R3).
pub static HEAP_WINDOWS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(test)]
thread_local! {
    /// `BARY_MESH` for one test's thread (tests run in parallel).
    pub(crate) static BARY_MESH_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Translation variable (`DS_FMA_CONTRACT=1`; off by default): float adds, subtracts and
/// multiplies are left without `NoContraction`, so the driver may fuse them into FMAs. Faster
/// shaders, but results can differ in the last bit from the hardware's unfused v_mad/v_mac (see
/// where the decoration is made). Part of every spec's hash, so its translations and pipelines
/// never mix with the default's.
pub fn fma_contract() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FMA_CONTRACT").ok().as_deref() == Some("1"))
}

/// [`Spec::tr_set`]'s bits.
pub mod tr_set {
    /// The set is given: every switch below is as its bit says, whatever the environment says.
    pub const GIVEN: u32 = 1;
    /// `DS_NATIVE_WAVES=1`.
    pub const NATIVE_WAVES: u32 = 2;
    /// `DS_NATIVE_MASKS`.
    pub const NATIVE_MASKS: u32 = 4;
    /// `DS_UNDEF_REGS=1`.
    pub const UNDEF_REGS: u32 = 8;
    /// `DS_SCALAR_READS=1`.
    pub const SCALAR_READS: u32 = 16;
    /// `DS_WATCHDOG_SGPRS=0`.
    pub const NO_WATCHDOG_SGPRS: u32 = 32;
    /// `DS_TR_NATIVE_FLOAT=1023`, where the device's float instructions are on at all.
    pub const NATIVE_FLOAT: u32 = 64;
    /// Once the fixed addresses (gone 2026-12-23: programs are handed the bases). Means nothing
    /// now; taken out of every set in force (the runtime's `tr_set_in_force`), so that [`SEVEN`]
    /// and [`ALL`] keep their values and no key differs by it.
    pub const RETIRED: u32 = 128;
    /// `DS_BUF_RUNS`'s two bits, from this one up.
    pub const BUF_RUNS: u32 = 256;
    /// The seven the rig measured together (2026-12-19: the card busy 50.6 ms a flip against
    /// 59.9), given.
    pub const SEVEN: u32 = 254;
    /// The eight above on.
    pub const ALL: u32 = 1023;
    /// [`super::mark_runs`].
    pub const MARK_RUNS: u32 = 1024;
    /// [`super::info_once`].
    pub const INFO_ONCE: u32 = 2048;
    /// Diagnosis: retain the unrounded host group for partial-wave programs.
    pub const NO_WHOLE_WAVES: u32 = 4096;
    /// Device contract: compute invocations can be required to use exactly 32-lane subgroups.
    /// Independent of GIVEN; applied by the runtime, serialized with the specialization.
    pub const EXACT_WAVE32: u32 = 8192;
    /// This program's watchdog record keeps the stopped invocation's SGPRs and VGPRs
    /// (`DS_WATCHDOG_REGS`, the runtime's), with a given set or without: diagnosis of one program,
    /// which leaves every other one's translation as it is.
    pub const WATCHDOG_REGS: u32 = 1 << 18;
    /// Split-word page-table span checks and entry offsets ([`super::pt_index32`]).
    pub const PT_INDEX32: u32 = 1 << 19;
    /// Runtime binding policy: read-only DIM0 tables use one two-dimensional view.
    /// Kept in the specialization so reference and keyed bindings never share a store key.
    pub const TABLE_DIM_KEYS: u32 = 1 << 20;
    /// Diagnosis only: vertex, pixel and compute programs (this bit and the next two) don't report
    /// the pages they miss or first read ([`super::page_reports`]), to measure what the reports'
    /// stores and atomics cost.
    pub const NO_PAGE_REPORTS: u32 = 1 << 21;
    /// Bounded relative destinations with conservative relative sources, independent of GIVEN.
    pub const RELATIVE_MIXED: u32 = 1 << 24;
    /// Reference path for relative registers, independent of GIVEN and the session default.
    pub const RELATIVE_ARRAYS: u32 = 1 << 25;
    /// Programs that test rays in arithmetic take the walk paths of those with the device's
    /// instruction ([`super::bvh::walk_paths`]), independent of GIVEN.
    pub const WALK_PATHS: u32 = 1 << 26;
    /// The ray test in arithmetic finds a box node's second half by the first one's look-up
    /// ([`super::bvh::whole_nodes`]), independent of GIVEN.
    pub const WHOLE_NODES: u32 = 1 << 27;
}

thread_local! {
    /// The [`Spec::tr_set`] of the spec being hashed or translated on this thread.
    static TR_SET: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with the translation switches as `set` says ([`Spec::tr_set`]): the switches are read
/// all over the translator, and a spec made under one set may be translated on another thread
/// after the session's set changed.
pub fn with_tr_set<R>(set: u32, f: impl FnOnce() -> R) -> R {
    struct Back(u32);
    impl Drop for Back {
        fn drop(&mut self) {
            TR_SET.with(|c| c.set(self.0));
        }
    }
    let _back = Back(TR_SET.with(|c| c.replace(set)));
    f()
}

/// `DS_TR_PICK=<lo>-<hi>,...` (hex program addresses, both ends in; diagnosis): of a given set
/// ([`Spec::tr_set`]) only the programs at these addresses keep the bits `DS_TR_PICK_BITS` names
/// (default 70: native waves, native masks, the float conversions); every other program is
/// translated without them. For finding the one program a switch breaks, by halves, in whole
/// runs. None: no such filter.
fn tr_pick() -> Option<&'static (Vec<(u64, u64)>, u32)> {
    static PICK: std::sync::OnceLock<Option<(Vec<(u64, u64)>, u32)>> = std::sync::OnceLock::new();
    PICK.get_or_init(|| {
        let v = std::env::var("DS_TR_PICK").ok()?;
        let hex = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        let ranges = v.split([',', ';']).filter(|r| !r.trim().is_empty()).map(|r| match r.split_once('-') {
            Some((lo, hi)) => Some((hex(lo)?, hex(hi)?)),
            None => hex(r).map(|a| (a, a)),
        });
        let ranges: Vec<(u64, u64)> = ranges.collect::<Option<_>>()?;
        let bits = std::env::var("DS_TR_PICK_BITS").ok().and_then(|b| b.trim().parse().ok()).unwrap_or(tr_set::NATIVE_WAVES | tr_set::NATIVE_MASKS | tr_set::NATIVE_FLOAT);
        Some((ranges, bits & !tr_set::GIVEN))
    })
    .as_ref()
}

/// [`tr_pick`] applied: `set` for the program at `addr`.
fn tr_picked(set: u32, addr: u64, pick: Option<&(Vec<(u64, u64)>, u32)>) -> u32 {
    match pick {
        Some((ranges, bits)) if set & tr_set::GIVEN != 0 && !ranges.iter().any(|&(lo, hi)| lo <= addr && addr <= hi) => set & !bits,
        _ => set,
    }
}

impl Spec {
    /// The translation switches this spec is translated and hashed with: its set, less what
    /// `DS_TR_PICK` keeps for other programs.
    pub fn set_in_force(&self) -> u32 {
        tr_picked(self.tr_set, self.code_base, tr_pick())
    }
}

/// The set in force on this thread (0: none given, the environment's switches).
pub(crate) fn tr_set_now() -> u32 {
    TR_SET.with(|c| c.get())
}

/// Bounded relative writes may share register variables with unknown relative reads.
/// Explicit reference/fast bits keep card comparisons independent of other translation switches.
pub fn relative_mixed() -> bool {
    let set = tr_set_now();
    if set & tr_set::RELATIVE_ARRAYS != 0 { return false; }
    if set & tr_set::RELATIVE_MIXED != 0 { return true; }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RELATIVE_MIXED").ok().as_deref() != Some("0"))
}

/// Partial compute waves keep every hardware lane available. The diagnostic switch is
/// included in the specialization hash, including when selected through `tr_set`.
fn whole_waves() -> bool {
    if let Some(off) = tr_set_says(tr_set::NO_WHOLE_WAVES) {
        return !off;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WHOLE_WAVES").ok().as_deref() != Some("0"))
}

/// A partial last wave needs real invocations when lanes can be read or EXEC widened.
/// EXEC restores are conservatively included: their saved mask may have been computed.
fn whole_wave_workgroup(spec: &Spec, code: &[Inst]) -> bool {
    spec.stage == Stage::Compute && !spec.ngg_mesh
        && with_tr_set(spec.set_in_force(), whole_waves)
        && partial_wave::needs_lanes(code, spec.wave64, spec.cs_local_size)
}

/// Partial-wave selection proof and read-only census API.
pub mod partial_wave;

/// Translation variable ([`tr_set::MARK_RUNS`] of a given set; on otherwise since 2026-12-28): a store's write
/// marks use what the invocation knows from its earlier stores (`mem::marks::mark_runs`): no load
/// of a map word it marked last, none of a page's touched bit it saw last. Part of every spec's
/// hash. Without a given set: `DS_MARK_RUNS=0` turns it off.
pub fn mark_runs() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    tr_set_says(tr_set::MARK_RUNS).unwrap_or_else(|| *ENV.get_or_init(|| std::env::var("DS_MARK_RUNS").ok().as_deref() != Some("0")))
}

/// Translation variable ([`tr_set::INFO_ONCE`] of a given set; on otherwise since 2026-12-28): the words about
/// its resources (bounds, addresses, mark words) that a program reads from its data are loaded
/// once, at its start (`T::info_word`). Part of every spec's hash.
pub fn info_once() -> bool {
    // (Without a given set: `DS_INFO_ONCE=0` turns it off.)
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    tr_set_says(tr_set::INFO_ONCE).unwrap_or_else(|| *ENV.get_or_init(|| std::env::var("DS_INFO_ONCE").ok().as_deref() != Some("0")))
}

/// Translation variable: with a given set's [`tr_set::PT_INDEX32`], the page-table span check
/// and byte offset use 32-bit address halves. Without a given set: on since 2026-12-28 (measured on
/// Metal only), `DS_PT_INDEX32=0` turns it off. Part of every spec's hash.
pub(crate) fn pt_index32() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    tr_set_says(tr_set::PT_INDEX32).unwrap_or_else(|| *ENV.get_or_init(|| std::env::var("DS_PT_INDEX32").ok().as_deref() != Some("0")))
}

/// Whether programs tell the runtime of pages they read that aren't mapped or known. Not with a
/// given set's [`tr_set::NO_PAGE_REPORTS`], which is for measuring a scene whose pages are all
/// there: a page first read under it stays unmapped. Part of every spec's hash.
pub(crate) fn page_reports(stage: Stage) -> bool {
    !tr_set_says(tr_set::NO_PAGE_REPORTS << stage as u32).unwrap_or(false)
}

/// What the set in force says of one of its switches, if a set is given.
fn tr_set_says(bit: u32) -> Option<bool> {
    let s = tr_set_now();
    (s & tr_set::GIVEN != 0).then_some(s & bit != 0)
}

/// Translation variable (`DS_NATIVE_WAVES=1`; off by default): a workgroup of one wave runs on the
/// device's own EXEC, without lockstep, where its subgroup is the wave ([`Spec::wave_sg64`]), for
/// waves of 32 lanes as well as 64 and for programs that use LDS ([`wave_subgroup_plan`]). In
/// lockstep every lane runs every block and each vector write selects between the new value and
/// the old one by the lane's EXEC bit: GTA VI's dearest compute programs came out at 2.5 to 4
/// times the console's instructions, most of them these selects, and half of its lockstep programs
/// were there only for their register spills to LDS (`ds_write_addtid_b32`, each lane its own).
/// Part of every spec's hash.
pub fn native_waves() -> bool {
    #[cfg(test)]
    if let Some(v) = NATIVE_WAVES_HERE.with(|c| c.get()) {
        return v;
    }
    if let Some(v) = tr_set_says(tr_set::NATIVE_WAVES) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (On since 2026-12-20, with five more switches measured together on GTA VI, sgd / sgx:
    // 0.85 of the GPU time per command in compute and draws alike. `DS_NATIVE_WAVES=0`: not.)
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WAVES").ok().as_deref() != Some("0"))
}

/// Translation variable (on; `DS_UNDEF_REGS=0`: not): a compute program's VGPRs start
/// without a value instead of zero. On the console they hold whatever ran before, so a program
/// cannot mean anything by one it has not written; zeros made each a value the driver carries
/// through every loop and select until the first real write. Part of every spec's hash.
pub fn undef_regs() -> bool {
    if let Some(v) = tr_set_says(tr_set::UNDEF_REGS) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_UNDEF_REGS").ok().as_deref() != Some("0"))
}

/// The parts of [`native_masks`] (`DS_NATIVE_MASKS_PARTS`, diagnosis; all by default): 1 every
/// compare's mask is the subgroup's ballot, 2 a lane's bit is read by an inverse ballot (only
/// with 1: it needs whole masks), 4 the long lane guards ([`long_run`]). Other parts than all are
/// part of a spec's hash.
fn native_masks_parts() -> u32 {
    static PARTS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let p = *PARTS.get_or_init(|| std::env::var("DS_NATIVE_MASKS_PARTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(7) & 7);
    if p & 1 == 0 { p & !2 } else { p }
}

/// Whether part `bit` of [`native_masks`] is on ([`native_masks_parts`]).
fn native_masks_part(bit: u32) -> bool {
    native_masks() && native_masks_parts() & bit != 0
}

/// Translation variable (on; `DS_NATIVE_MASKS=0`: not): where a wave is one subgroup and
/// keeps whole lane masks ([`T::sg_waves`]), every compare's mask is the subgroup's ballot, and a
/// lane's bit of a mask is read by an inverse ballot: both are what the card does with masks by
/// itself, where a shift, an AND and a compare a lane stood for each read. Part of every spec's
/// hash.
pub fn native_masks() -> bool {
    #[cfg(test)]
    if let Some(v) = NATIVE_WAVES_HERE.with(|c| c.get()) {
        return v;
    }
    if let Some(v) = tr_set_says(tr_set::NATIVE_MASKS) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (On since 2026-12-31: eleven recorded dispatches of GTA VI write the same bytes either way,
    // none slower. Off before for square blocks in its picture, `docs/translation-overhead.md`.)
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MASKS").ok().as_deref() != Some("0"))
}

#[cfg(test)]
thread_local! {
    /// `native_waves` for one test's thread (tests run in parallel).
    pub(crate) static NATIVE_WAVES_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl std::hash::Hash for Spec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        with_tr_set(self.set_in_force(), || self.hash_as_set(state))
    }
}

impl Spec {
    /// The hash, the switches as [`Spec::tr_set`] says: a given set hashes as the environment's
    /// same switches do, so both share their translations.
    fn hash_as_set<H: std::hash::Hasher>(&self, state: &mut H) {
        use std::hash::Hash;
        // (The float parts are not in the hash otherwise: they are the session's, and in the
        // stored translation's name.)
        let conversions = self.tr_set & tr_set::GIVEN != 0 && self.tr_set & tr_set::NATIVE_FLOAT != 0;
        if conversions {
            0x5452_4e47_u32.hash(state);
        }
        // (A given set's parts are its own, `alu::native_float`: where they are not the
        // session's, nor the ones the marker above stands for, they are in the hash, or a
        // session started with other parts would take one set's translation for another's.)
        let (parts, session) = (alu::native_float(), alu::native_float_session());
        if parts != if conversions && parts != 0 { alu::NATIVE_PARTS_CONVERT } else { session } {
            (0x5452_4e48_u32, parts).hash(state);
        }
        if mark_runs() {
            0x4d4b_5255_u32.hash(state);
        }
        if info_once() {
            0x494e_464f_u32.hash(state);
        }
        if !page_reports(self.stage) {
            "no-page-reports".hash(state);
        }
        if pt_index32() {
            0x5054_4932_u32.hash(state);
        }
        if self.tr_set & tr_set::WATCHDOG_REGS != 0 {
            0x5744_5247_u32.hash(state);
        }
        if self.tr_set & tr_set::TABLE_DIM_KEYS != 0 {
            0x5442_4c32_u32.hash(state);
        }
        if self.tr_set & tr_set::WALK_PATHS != 0 {
            (0x5254_5041_u32, bvh::paths()).hash(state);
        }
        if self.tr_set & tr_set::WHOLE_NODES != 0 {
            0x5254_4e4f_u32.hash(state);
        }
        if native_waves() {
            0x0a71_4e3a_u32.hash(state);
        }
        if !watchdog_sgprs() {
            0x3a7c_4d06_u32.hash(state);
        }
        if undef_regs() {
            0x0de5_e695_u32.hash(state);
        }
        if native_masks() {
            0x0a71_3a5d_u32.hash(state);
            if native_masks_parts() != 7 {
                (0x0a71_3a00_u32 | native_masks_parts()).hash(state);
            }
        }
        if fma_contract() {
            0xf3a0_c0de_u32.hash(state);
        }
        if soft_bounds() {
            0x5b0f_7b0e_u32.hash(state);
        }
        if bary_mesh() {
            0x3e54_b4a1_u32.hash(state);
        }
        if no_per_vertex() {
            if pv_derivatives() { 0x9e7b_0a12_u32 } else { 0x9e7b_0a14_u32 }.hash(state);
        }
        if wait_idle() > 0 {
            (0x1d1e_u32, wait_idle()).hash(state);
        }
        // (Only when set: translations without one keep their keys.)
        if self.pos_xform != 0 {
            (0x7057_0000_u32 | self.pos_xform & 0xFF).hash(state);
            if self.pos_xform > 0xFF {
                (self.pos_xform >> 8).hash(state);
            }
        }
        if self.stage == Stage::Compute && !self.wave64 && self.tr_set & tr_set::EXACT_WAVE32 != 0 {
            0x5733_3245u32.hash(state);
        }
        if self.stage == Stage::Compute && !whole_waves() {
            0x5756_4f46u32.hash(state);
        }
        self.stage.hash(state);
        self.user_sgprs.hash(state);
        self.user_base.hash(state);
        self.code_base.hash(state);
        self.wave64.hash(state);
        self.ps_input_addr.hash(state);
        self.ps_inputs.hash(state);
        self.barycentric.hash(state);
        self.mrt.hash(state);
        self.cs_local_size.hash(state);
        self.cs_rsrc2.hash(state);
        self.resources.hash(state);
        self.binding_base.hash(state);
        self.probe.hash(state);
        self.dump.hash(state);
        self.force_dispatcher.hash(state);
        self.dispatcher_for_loops.hash(state);
        self.reg_vars.hash(state);
        if relative_mixed() { 0x7265_6c6d_u32.hash(state); }
        self.lane_guards.hash(state);
        self.mip_views.hash(state);
        self.lod_stats.hash(state);
        self.lod_lean.hash(state);
        if self.learn != Learn::No {
            // (Tables that have not grown keep the keys they had.)
            let kind = if matches!(self.learn, Learn::Pools(_)) { 2 } else { 1 };
            (0x4C45_4151u32 + kind + ((self.learn.growth() as u32) << 8)).hash(state);
        }
        self.early_tests.hash(state);
        if self.early_ok {
            0x4541_524Cu32.hash(state);
        }
        if self.depth_side != DepthSide::Any {
            (0x4453_4944u32, self.depth_side).hash(state);
        }
        self.per_lane.hash(state);
        self.lane_votes.hash(state);
        if self.lockstep_off {
            0x4C4F_4646u32.hash(state);
        }
        if self.sg_waves {
            0x5347_5756u32.hash(state);
        }
        if self.hw_bounds {
            0x4842_4E44u32.hash(state);
        }
        if self.bvh_miss {
            0x4256_484Du32.hash(state);
        }
        if fresh_header_insts() != FRESH_HEADER_INSTS {
            (0x4652_4553u32, fresh_header_insts()).hash(state);
        }
        if scalar_reads() {
            0x5343_5244u32.hash(state);
        }
        // (Off, `DS_EXEC_VALUES=0`: the default's keys have no marker.)
        if !crate::wavemask::exec_values() {
            0x4558_5630u32.hash(state);
        }
        if mem::buf_runs() != 0 {
            (0x4252_554Eu32, mem::buf_runs()).hash(state);
        }
        // (Where it's pushed: the layout, not an address, so one key serves every start; and
        // the long programs' way, which depends on the driver.)
        if let Some(b) = base_push() {
            (0x4250_5348u32, BASE_PUSH_OFFSET, block_zero(), block_table(), b).hash(state);
        }
        if self.bvh_hw {
            0x4256_4857u32.hash(state);
            bvh::paths().hash(state);
        }
        if bvh::list_end(self) {
            0x4256_4C45u32.hash(state);
        }
        if self.dom_nest {
            0x444F_4D4Eu32.hash(state);
        }
        if let Some(s) = self.base_instance_sgpr {
            s.hash(state);
        }
        if self.ngg_mesh {
            0x4E47_474Du32.hash(state);
        }
        if self.fused_back != 0 {
            0x4655_5342u32.hash(state);
            self.fused_back.hash(state);
        }
        if self.tess != 0 {
            0x5445_5353u32.hash(state);
            self.tess.hash(state);
        }
        if let Some(o) = self.sgpr_pc {
            0x5350_4330u32.hash(state);
            o.hash(state);
        }
        if self.addresses {
            0x4144_4452u32.hash(state);
        }
        if self.batched {
            0x4241_5443u32.hash(state);
        }
        if self.write_marks {
            0x4D41_524Bu32.hash(state);
        }
        if self.marks_untouched {
            0x4D55_4E54u32.hash(state);
        }
        if self.mark_twice {
            0x4D32_5458u32.hash(state);
        }
        if self.touch_twice {
            0x5454_5754u32.hash(state);
        }
        if self.part_twice {
            0x5054_5754u32.hash(state);
        }

        if self.dep_loads {
            0x4445_504Cu32.hash(state);
        }
        if self.marks_part {
            0x4D50_5254u32.hash(state);
        }
        if self.marks_held {
            0x4D48_4C44u32.hash(state);
        }
        if self.marks_lean {
            0x4D4C_454Eu32.hash(state);
        }
        if self.touch_test {
            0x5454_5354u32.hash(state);
        }
        if self.sgpr_ubo != 0 {
            (0x5542_4F00u32 | self.sgpr_ubo as u32).hash(state);
        }
        if self.gpu_loads != 0 || self.gpu_res != 0 {
            0x4750_5552u32.hash(state);
            self.gpu_loads.hash(state);
            self.gpu_res.hash(state);
            if self.pt_linear {
                0x4C49_4E52u32.hash(state);
            }
        }
        if self.lds_device {
            0x4C44_5356u32.hash(state);
        }
        if self.wave_sg64 {
            0x5347_3634u32.hash(state);
        }
        // (Only wave64 compute programs, and mesh stages made as such, can translate otherwise with
        // it: others keep their keys.)
        if self.pair_waves && self.wave64 && (self.stage == Stage::Compute || self.ngg_mesh) {
            0x5041_4952u32.hash(state);
        }
        if self.partial {
            0x5041_5254u32.hash(state);
        }
        if self.sg_appends {
            0x5347_4150u32.hash(state);
        }
        if self.known_active {
            0x4B41_4354u32.hash(state);
        }
        if self.bary_gs {
            0x4247_5348u32.hash(state);
        }
        if let Some((t, tag)) = self.outlier {
            0x4F55_544Cu32.hash(state);
            t.hash(state);
            tag.hash(state);
        }
    }
}

/// [`Spec::fused_back`] of a geometry stage compiled as one program (no offset a back half can lie
/// at): it takes its vertices and counts its output as a joined pair does, with nothing to join.
pub const MERGED: u32 = 1;

/// Spill slots of a stage without LDS (`T::spill_var`): one dword per
/// 128 bytes of LDS address (a spill slot holds a dword per lane, 128 bytes
/// for wave32 and 256 for wave64), the first 8 KiB.
pub const SPILL_SLOTS: u32 = 64;

/// Dwords of scratch memory per lane (`T::scratch_var`). A wave's scratch is private to each
/// lane, so a private array is exact while the program stays within it; the program's real
/// size (COMPUTE_TMPRING_SIZE) is not in the spec. Compilers spill and keep local arrays
/// there: hundreds of bytes per lane is usual.
pub const SCRATCH_DWORDS: u32 = 1024;
/// The upper half of FLAT addresses in LDS (`src_shared_base`) and in scratch memory
/// (`src_private_base`): the console's, which its compiler also writes as literals.
pub const SHARED_BASE: u32 = 0x8000_0000;
pub const PRIVATE_BASE: u32 = 0x7000_0000;

/// Entries of an image table bound as one array of sampled images
/// (`ResKind::ImageTable`); later entries are not reachable.
/// Of a table with more, the last bound one is left empty for all past it (63 textures): an entry
/// more for that would change every translation.
pub const IMAGE_TABLE_LEN: u32 = 64;

/// Run-time images (`ResKind::RuntimeImage`): the descriptor set of the heap of image views,
/// shared by every program that has one (binding 0 the directory, `RUNTIME_DIR_*`; binding
/// `1 + runtime_heap_class` each class's array of `RUNTIME_HEAP_LEN` sampled views). Entry 0 of
/// every array is a view that reads zeros: what a T# not in the directory reads.
pub const RUNTIME_SET: u32 = 1;
/// Views in each class's array of the image heap.
pub const RUNTIME_HEAP_LEN: u32 = 16384;
/// Directory entries (a power of two): four dwords each, (key low, key high, heap slot, class),
/// open-addressed from `runtime_image_start`; a T# is looked for in `RUNTIME_DIR_PROBES` of them.
pub const RUNTIME_DIR_ENTRIES: u32 = 16384;
pub const RUNTIME_DIR_PROBES: u32 = 8;
/// After the entries: dword 0 the miss ring's count, 1 the misses noted (both rising, cleared by the
/// runtime when it reads the ring), then `RUNTIME_NOTED` pairs (keys noted missed, against repeats),
/// then the ring: `RUNTIME_RING` records of 12 dwords (the T#'s 8 words, its class, 3 unused).
pub const RUNTIME_NOTED: u32 = 1024;
/// Set and binding of the command's generation (its first word, through a dynamic offset chosen
/// when the command binds it; a set of its own, as a layout with bindings updated after they are
/// bound may have no dynamic buffer): a directory entry's class word holds the class in bits 0-7
/// and the generation it was learned in above; a probe takes only entries not newer than its
/// command's, so a command never uses a slot whose image is not kept with it.
pub const RUNTIME_GEN_SET: u32 = 2;
pub const RUNTIME_GEN_BINDING: u32 = 0;
/// Run-time samplers (`Plan::runtime_samplers`): their array in `RUNTIME_SET` (`RUNTIME_HEAP_LEN`
/// samplers, entry 0 the default S#'s), and the heap class their directory entries and ring
/// records carry (the S#'s four words, then four zeros, keyed as a T#).
pub const RUNTIME_SAMPLER_BINDING: u32 = 17;
pub const RUNTIME_SAMPLER_CLASS: u32 = 15;
pub const RUNTIME_RING: u32 = 256;
pub const RUNTIME_DIR_HEADER: u32 = 4 * RUNTIME_DIR_ENTRIES;
pub const RUNTIME_DIR_NOTED: u32 = RUNTIME_DIR_HEADER + 4;
pub const RUNTIME_DIR_RING: u32 = RUNTIME_DIR_NOTED + 2 * RUNTIME_NOTED;
pub const RUNTIME_DIR_DWORDS: u32 = RUNTIME_DIR_RING + 12 * RUNTIME_RING;

/// A run-time image's directory key: its T#'s first word (the base address's bits 8-39) and a mix
/// of the other seven. The translation computes the same in the program (`mem::image::runtime_slot`):
/// change both together.
pub fn runtime_image_key(t: &[u32; 8]) -> (u32, u32) {
    let mut h = t[1];
    for &w in &t[2..] {
        h = (h ^ w).wrapping_mul(0x0100_0193);
    }
    (t[0], h)
}

/// The first directory entry a key is looked for at (then the next ones, wrapping).
pub fn runtime_image_start(key: (u32, u32)) -> u32 {
    (key.0.wrapping_mul(0x9E37_79B1) ^ key.1) >> (32 - RUNTIME_DIR_ENTRIES.trailing_zeros())
}

/// The heap class of an image view: which array of the image heap holds it (dimension x number
/// class); its binding in `RUNTIME_SET` is one more.
pub fn runtime_heap_class(dim: ImageDim, class: NumClass) -> u32 {
    let d = match dim {
        ImageDim::D1 | ImageDim::D2 | ImageDim::D2Msaa => 0,
        ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray => 1,
        ImageDim::D3 | ImageDim::D3OrD2 => 2,
        ImageDim::Cube => 3,
        ImageDim::CubeArray => 4,
    };
    d * 3 + match class {
        NumClass::Float => 0,
        NumClass::Uint => 1,
        NumClass::Sint => 2,
    }
}

/// Numeric classes of all nine-bit gfx10 image formats, in two 512-bit masks.
/// The first mask names unsigned formats, the second signed; all others are float.
pub fn resident_format_masks() -> [[u32; 16]; 2] {
    let mut masks = [[0; 16]; 2];
    for fmt in 0..512u16 {
        let class = match crate::format::gfx10(fmt).map(|f| f.num) {
            Some(crate::format::Num::Uint) => 0,
            Some(crate::format::Num::Sint) => 1,
            _ => continue,
        };
        masks[class][fmt as usize >> 5] |= 1 << (fmt & 31);
    }
    masks
}

/// Declare immutable numeric masks once per module. Public for the card oracle, which
/// checks this exact lookup emitter against the previous comparison chain for all formats.
pub fn resident_format_mask_vars(b: &mut Builder) -> [Word; 2] {
    let u = b.type_int(32, 0);
    let n = b.constant_bit32(u, 16);
    let arr = b.type_array(u, n);
    let ptr = b.type_pointer(None, StorageClass::Private, arr);
    resident_format_masks().map(|words| {
        let words: Vec<_> = words.into_iter().map(|w| b.constant_bit32(u, w)).collect();
        let init = b.constant_composite(arr, words);
        let var = b.id();
        b.module_mut().types_global_values.push(rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr), Some(var), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(init)]));
        var
    })
}

/// `fmt` is a nine-bit FORMAT value. Each class takes one constant-word lookup and bit test.
pub fn resident_format_conditions(b: &mut Builder, masks: [Word; 2], fmt: Word) -> R<[Word; 2]> {
    let u = b.type_int(32, 0);
    let bt = b.type_bool();
    let ptr = b.type_pointer(None, StorageClass::Private, u);
    let five = b.constant_bit32(u, 5);
    let low = b.constant_bit32(u, 31);
    let one = b.constant_bit32(u, 1);
    let zero = b.constant_bit32(u, 0);
    let word = e(b.shift_right_logical(u, None, fmt, five))?;
    let bit = e(b.bitwise_and(u, None, fmt, low))?;
    let mut conditions = [0; 2];
    for (i, mask) in masks.into_iter().enumerate() {
        let p = e(b.access_chain(ptr, None, mask, [word]))?;
        let mask = e(b.load(u, None, p, None, []))?;
        let shifted = e(b.shift_right_logical(u, None, mask, bit))?;
        let set = e(b.bitwise_and(u, None, shifted, one))?;
        conditions[i] = e(b.i_not_equal(bt, None, set, zero))?;
    }
    Ok(conditions)
}

/// Views bound for a storage image whose program selects mip levels
/// (`BindingKind::StorageImageMips`).
pub const MIP_VIEWS: u32 = 16;

/// Count slots per counter bank of the LOD-statistics binding: with
/// `Spec::lod_lean` a subgroup adds its lanes to the slot its position
/// selects (one address per bank held every subgroup's atomic in turn), the
/// CPU sums them.
pub const LOD_COUNT_SLOTS: u32 = 8;
/// The LOD-statistics binding (`Spec::lod_stats`): per counter bank the
/// finest mip sampled (dwords 0..256; 15: none), then LOD_COUNT_SLOTS
/// counts of sampling lanes (dwords 256 + 256 * slot + bank; slot 0 alone
/// without `Spec::lod_lean`).
pub const LOD_STATS_DWORDS: u32 = 256 + 256 * LOD_COUNT_SLOTS;
/// Slots of the binding for table entries found missing (`Spec::learn`).
pub const MISSED_SLOTS: u32 = 1024;
/// Its dwords: the number of notes since the CPU last looked, one unused, then per slot the
/// table's number and the offset.
pub const MISSED_DWORDS: u32 = 2 + 2 * MISSED_SLOTS;

/// The slot a note goes to (the CPU drops one found in another: half of it is another note's).
pub fn missed_slot(table: u32, off: u32) -> u32 {
    ((off >> 2).wrapping_mul(0x9E37_79B1) ^ table.wrapping_mul(0x85EB_CA6B)) >> 22
}
/// LOD information of a sampled image, filled from its T# when binding
/// (resource info dword 0 of an image; one dword per entry of an image
/// table from [`lod_info_offset`]): counting enabled (T# word 5 bit 25,
/// LOD_HDW_CNT_EN) in bit 31, the T#'s base level in bits 8..11, the
/// counter bank (word 6 bits 0..7) in bits 0..7.
pub const LOD_INFO_ENABLED: u32 = 1 << 31;

/// Probe register flags (see `Spec::probe`).
pub const PROBE_SGPR: u32 = 1 << 12;
pub const PROBE_UINT: u32 = 1 << 13;
pub const PROBE_SINT: u32 = 1 << 14;

/// Dwords per invocation in the debug binding: VGPRs 0..256, SGPRs at 256
/// (128), SCC at 384, execution count at 385.
pub const DUMP_STRIDE: u32 = 512;
/// Size of the debug binding in dwords (up to 8192 invocations: a vertex
/// of each of thousands of instances).
pub const DUMP_DWORDS: u32 = 8192 * DUMP_STRIDE;
/// Flag in a vertex dump's instance count: positions only (see `Spec::dump`).
pub const DUMP_POS: u32 = 1 << 31;
/// Vertex slots per instance of a positions-only dump.
pub const DUMP_POS_VERTICES: u32 = 64;

/// The vertex outlier census (`Spec::outlier`): slots of the debug binding, `OUTLIER_STRIDE`
/// dwords each: [code hash low, high, vertices counted, the largest magnitude (f32 bits), a
/// sample position x, y, z, w (f32 bits), the sample's first two user-data SGPRs (or the
/// `DS_VS_OUTLIER_REGS` registers, [`outlier_regs`]), zeros].
pub const OUTLIER_SLOTS: u32 = 32768;
pub const OUTLIER_STRIDE: u32 = 20;
/// Registers a census sample can hold (`DS_VS_OUTLIER_REGS`).
pub const OUTLIER_REGS: usize = 12;

/// Diagnosis (`DS_VS_OUTLIER_REGS=v17,s20,...`, at most [`OUTLIER_REGS`]): a census sample holds
/// those registers' values at the position export instead of the first two user-data SGPRs
/// (true: a VGPR).
pub fn outlier_regs() -> Option<&'static [(bool, u32)]> {
    static R: std::sync::OnceLock<Option<Vec<(bool, u32)>>> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let v = std::env::var("DS_VS_OUTLIER_REGS").ok()?;
        let r: Vec<(bool, u32)> = v
            .split([',', ';'])
            .filter_map(|x| {
                let x = x.trim();
                let (vg, n) = if let Some(n) = x.strip_prefix('v') { (true, n) } else { (false, x.strip_prefix('s')?) };
                let n: u32 = n.parse().ok()?;
                (n < if vg { 256 } else { 106 }).then_some((vg, n))
            })
            .take(OUTLIER_REGS)
            .collect();
        (!r.is_empty()).then_some(r)
    })
    .as_deref()
}

/// The census slot of a program's code hash (`Spec::outlier`).
pub fn outlier_slot(tag: u64) -> u32 {
    (tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 49) as u32 & (OUTLIER_SLOTS - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    /// u32 array: user data, resolved scalar loads, resource info blocks
    /// (see [`SGPR_DATA_USER`], [`load_offsets`], [`res_info_offset`]).
    SgprData,
    /// The same data as a uniform buffer (`Spec::sgpr_ubo`): uvec4 array.
    SgprUniform,
    /// Raw u32 storage buffer: a V# range or a global base address.
    Buffer(usize),
    Image(usize),
    /// The 2D variable of an `ImageDim::D3OrD2` resource (`Image` holds
    /// its 3D one).
    ImageAlt(usize),
    /// Cube faces as a 2D-array sampled view for integer texel loads (SPIR-V forbids cube fetch).
    CubeFaces(usize),
    /// IMAGE_TABLE_LEN sampled images: the entries of a table of cubes as 2D-array views, for
    /// texel loads from it (`CubeFaces` of a table).
    CubeFacesArray(usize),
    StorageImage(usize),
    /// MIP_VIEWS storage images, one view per mip level from the T#'s base
    /// level (views past its last level repeat the last): image_store_mip
    /// and image_load_mip select one by their mip operand, the other
    /// instructions use the first.
    StorageImageMips(usize),
    /// IMAGE_TABLE_LEN sampled images: the entries of an image table.
    ImageArray(usize),
    /// IMAGE_TABLE_LEN storage images: the entries of an image table that is written, those its
    /// list of records names (levels of one image; `table_listed`).
    StorageImageArray(usize),
    /// A sampler resource's S# for its instructions without depth comparison.
    Sampler(usize),
    /// The same S# with depth comparison enabled, for its depth-compare
    /// instructions (Vulkan samplers compare only for Dref instructions and
    /// must not be used otherwise; the title uses some samplers both ways).
    CompareSampler(usize),
    /// u32 array: the global data share (GDS_BYTES), shared by all shaders.
    Gds,
    /// u32 array of DUMP_DWORDS: register dumps (`Spec::dump`).
    Debug,
    /// u32 array of WATCHDOG_DWORDS: the loop watchdog's record (see [`LOOP_LIMIT`]).
    Watchdog,
    /// u32 array of LOD_STATS_DWORDS: the LOD statistics (`Spec::lod_stats`).
    LodStats,
    /// u32 array of MISSED_DWORDS: offsets of table entries not bound (`Spec::learn`).
    Missed,
    /// A buffer resource read through its device address (`Spec::addresses`):
    /// no descriptor (its `binding` is unused); the runtime places it as a
    /// `Buffer` and writes the address block.
    Address(usize),
    /// u32 array: mirror mode's written-bit map (`Spec::write_marks`).
    Marks,
    /// u32 array of LDS_SLICES_BYTES: device-memory LDS (`Spec::lds_device`): a bitmap of the
    /// LDS_SLOTS slots in use (LDS_SLOT_HEADER dwords), then a slice of LDS_SLICE_DWORDS per slot.
    LdsSlices,
}

/// Slots of device-memory LDS (`Spec::lds_device`): workgroups running at once that can each hold
/// one (one takes a free slot when it starts and frees it when it ends; with none free it shares
/// one).
pub const LDS_SLOTS: u32 = 512;
/// Dwords of the slot bitmap before the slices.
pub const LDS_SLOT_HEADER: u32 = LDS_SLOTS / 32;
/// Dwords of one slot's slice: the most LDS a program can ask for (64 KiB).
pub const LDS_SLICE_DWORDS: u32 = 16384;
/// Bytes of the `BindingKind::LdsSlices` buffer.
pub const LDS_SLICES_BYTES: u64 = 4 * (LDS_SLOT_HEADER as u64 + LDS_SLOTS as u64 * LDS_SLICE_DWORDS as u64);

/// Device-memory LDS of a translation (`T::lds_dev`).
#[derive(Clone, Copy, Debug)]
pub struct LdsDevice {
    /// The slot (u32) and whether it was taken (u32 0/1): Workgroup variables.
    pub slot: Word,
    pub taken: Word,
    /// This workgroup's first dword in the slices buffer.
    pub base: Word,
}

/// Size of the global data share.
pub const GDS_BYTES: u32 = 64 << 10;
/// Words past the global data share the translation keeps for itself: the ordered-count turns
/// (`ds_ordered_count`, one per ordered counter index), bound with it.
pub const GDS_ORDER_BYTES: u32 = 256;

/// Loop watchdog: an invocation of a program with backward branches leaves
/// after this many blocks. A lane that never leaves a loop would otherwise
/// run until the driver declares the device lost (seen in Outpost Passage),
/// which also stalls other applications' GPU work. A stopped invocation adds
/// 1 to dword 0 of the watchdog binding and stores its program address
/// (from the SGPR data, `code_base_offset`) in dwords 1 (low) and 2 (high)
/// and its SGPRs s0-s31 in dwords 4-35 (the last stopped invocation's).
/// 2^16 since 2026-11-11 (2^20 before): a culling program's plane loop
/// running on a wrong count took ~450 ms of GPU to reach 2^20 blocks (~430
/// ns a block), a walk's 584 ms frame; level loads (2026-10-12/13) and a
/// 9-level tour (2026-11-11) at 2^14 stopped nothing.
/// Whether f64 VALU operations translate as Float64 arithmetic (the runtime sets it once with
/// the device's `shaderFloat64`; Metal has none); else in 64-bit integers ([`softf64`]; the square
/// roots are unsupported there, a warning).
static FLOAT64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_float64(on: bool) {
    FLOAT64.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn float64() -> bool {
    FLOAT64.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether 64-bit buffer atomics (`*_x2`) translate as such (`Int64Atomics` on a u64 view of the
/// buffer; the runtime sets it once with the device's `shaderBufferInt64Atomics`); else each is a
/// read and a write of two dwords, which other waves' atomics can come between.
static BUFFER_INT64_ATOMICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_buffer_int64_atomics(on: bool) {
    BUFFER_INT64_ATOMICS.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn buffer_int64_atomics() -> bool {
    BUFFER_INT64_ATOMICS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Device clock ticks (`OpReadClockKHR`, device scope) per tick of the console GPU's 100 MHz
/// clock, for `s_memrealtime`; 0: the device has no such clock and the instruction gives 0. The
/// runtime sets it once, and writes the title's GPU timestamps in the same clock.
static SHADER_CLOCK_DIV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub fn set_shader_clock_div(ticks: u32) {
    SHADER_CLOCK_DIV.store(ticks, std::sync::atomic::Ordering::Relaxed);
}
pub fn shader_clock_div() -> u32 {
    SHADER_CLOCK_DIV.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether every device address has its upper 17 bits set (RADV's do): loads can then tell an
/// address from anything else (`mem::paging::checked_address`). The runtime sets it once.
static HIGH_ADDRESSES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_high_addresses(on: bool) {
    HIGH_ADDRESSES.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn high_addresses() -> bool {
    HIGH_ADDRESSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Diagnosis: programs count their lookups through the page table by 64 MiB chunk of guest memory
/// ([`PT_CHUNK_READS`]): what of them a runtime's own placement of such memory would serve.
static PT_COUNT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_pt_count(on: bool) {
    PT_COUNT.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn pt_count() -> bool {
    PT_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the runtime may flag pages [`PT_IN_MIRROR`] (its front end 2's mirror holds them
/// current). Off, guest loads take the page's own address and stores go there alone: no load of
/// the mirror's address, no select and no second store per access (macOS, where front end 2 is
/// off: those cost Demon's Souls ~4 ms a frame, 2026-12-18). On by default; the runtime sets it
/// once, before translating.
static MIRROR_PAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_mirror_pages(on: bool) {
    MIRROR_PAGES.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn mirror_pages() -> bool {
    MIRROR_PAGES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bytes of a program's push constants that hold the block's device address where the session
/// pushes it ([`set_base_push`]): the mirror's first byte, the zero page [`block_zero`] and the page
/// table [`block_table`] bytes on.
pub const BASE_PUSH_OFFSET: u32 = 32;
pub const BASE_PUSH_BYTES: u32 = 8;
/// The push-constant bytes a translated pipeline's layout covers where bases are pushed (one range
/// with all its stages: a layout names a stage in one range only).
pub const PUSH_BYTES_WITH_BASES: u32 = BASE_PUSH_OFFSET + BASE_PUSH_BYTES;

/// How the session hands programs the base address: as start values,
/// pushed with every translated dispatch and draw ([`BASE_PUSH_OFFSET`]). Programs then hold no
/// address and their keys none, so one translation serves every start.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BasePush {
    /// Long programs ([`FRESH_HEADER_INSTS`]) read them anew from the header at each use instead
    /// (RADV: a start value lives in a register its compiler may spill and can't make anew).
    pub long_from_header: bool,
}

static BASE_PUSH: std::sync::OnceLock<BasePush> = std::sync::OnceLock::new();

/// Has programs take the base addresses from push constants (part of every program's key). Once,
/// before the first translation.
pub fn set_base_push(b: BasePush) {
    let _ = BASE_PUSH.set(b);
}

/// The session's pushed bases, if any (none: programs read them from their data's header).
pub fn base_push() -> Option<BasePush> {
    #[cfg(test)]
    if let Some(b) = TEST_BASE_PUSH.with(|c| c.get()) {
        return b;
    }
    BASE_PUSH.get().copied()
}

#[cfg(test)]
thread_local! {
    /// A test's session setting for [`base_push`] on its own thread (Some(None): none).
    static TEST_BASE_PUSH: std::cell::Cell<Option<Option<BasePush>>> = const { std::cell::Cell::new(None) };
}

/// Scalar reads (on where the addresses are handed in as start values; `DS_SCALAR_READS=0`: not): what a program only reads, through pointers, is said to be read only: the
/// page table's entries, and the guest memory its scalar loads read ([`T::read_ptr`]). RADV reads
/// at one address for all lanes by scalar loads only then; else by vector loads, whose results lie
/// in vector registers, and with them all that is computed from them: the address of the next
/// lookup, its checks, the V# it gives.
fn scalar_reads() -> bool {
    // (A given set: only with the addresses fixed or handed in. With header reads alone it moves
    // the addresses into scalar registers and more of them spill, 2,921 in one program; the tie
    // was register pressure, not correctness (R2, 2026-12-23): what a program only reads is read
    // only wherever its base came from.)
    let addressed = base_push().is_some();
    if let Some(v) = tr_set_says(tr_set::SCALAR_READS) {
        return v && addressed;
    }
    // (On where the addresses are fixed or handed in, `DS_SCALAR_READS=0`: not; `=1` also
    // without them.)
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| std::env::var("DS_SCALAR_READS").ok().map(|v| v == "1")).unwrap_or(addressed)
}

/// Programs translated [with scalar reads, long ones without them] (`T::scalar_reads_here`).
pub static SCALAR_PROGRAMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The status line's words for scalar reads: none where they're off.
pub fn scalar_reads_line() -> String {
    if !scalar_reads() {
        return String::new();
    }
    let n = |i: usize| SCALAR_PROGRAMS[i].load(std::sync::atomic::Ordering::Relaxed);
    format!("scalar reads in {} programs, {} long ones without (their bases from the header)", n(0), n(1))
}

/// `T::vec_view`'s element count for the view of 64-bit integers.
pub(crate) const U64_VIEW: u32 = 64;
/// And for the view scalar loads read through (`T::scalar_view`).
const SCALAR_VIEW: u32 = 65;

/// Whether 64-bit image atomics (dmask 0x3, cmpswap 0xF) translate as such
/// (`Int64ImageEXT` on an R64 view; the runtime sets it once with the device's
/// `shaderImageInt64Atomics`); else they act on the texel's low 32 bits.
static IMAGE_INT64_ATOMICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_image_int64_atomics(on: bool) {
    IMAGE_INT64_ATOMICS.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn image_int64_atomics() -> bool {
    IMAGE_INT64_ATOMICS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the device's 64-bit image atomics are Metal's: an unsigned minimum or maximum that
/// returns nothing (Apple8 and later), the others on the texel's low 32 bits as without any.
/// The runtime sets it once, with [`set_image_int64_atomics`].
static IMAGE_INT64_MINMAX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_image_int64_minmax(on: bool) {
    IMAGE_INT64_MINMAX.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub fn image_int64_minmax() -> bool {
    image_int64_atomics() && IMAGE_INT64_MINMAX.load(std::sync::atomic::Ordering::Relaxed)
}

/// With [`image_int64_minmax`], the second component of the 64-bit texel write that stands for a
/// minimum or a maximum of the first: SPIRV-Cross takes no 64-bit atomic, so the Metal backend
/// makes the atomic of the write in the MSL.
pub const TEXEL_MIN64: u64 = 0xA70A_1C64_0000_0001;
pub const TEXEL_MAX64: u64 = 0xA70A_1C64_0000_0002;

/// Whether the device has 64-bit image atomic `i` as such.
fn has_image_atomic64(i: &Inst) -> bool {
    image_int64_atomics() && (!image_int64_minmax() || matches!(i.name(), Some("image_atomic_umin" | "image_atomic_umax")) && !i.glc())
}

/// `code`'s 64-bit atomics this device has no instruction for, by how they are translated:
/// [on buffers, as a read and a write of two dwords that other waves' atomics can come between;
/// through flat or global memory, left out (a warning); on images, on the texel's low 32 bits].
/// All zero where the device has 64-bit buffer and image atomics (`buffer_int64_atomics`,
/// `image_int64_atomics`; Metal has the images' minimum and maximum alone, `image_int64_minmax`).
pub fn atomic64_fallbacks(code: &[Inst], plan: &Plan, spec: &Spec) -> [u32; 3] {
    let wide = image_atomic64_res(code, plan, spec);
    let mut n = [0u32; 3];
    let buffers = buffer_int64_atomics();
    for i in code {
        let Some(name) = i.name() else { continue };
        if name.starts_with("buffer_atomic_") && name.ends_with("_x2") && !buffers {
            // (Sums and bits are kept by an atomic on each half.)
            n[0] += !["add", "sub", "and", "or", "xor"].iter().any(|op| name.strip_prefix("buffer_atomic_").and_then(|x| x.strip_suffix("_x2")) == Some(op)) as u32;
        } else if (name.starts_with("global_atomic_") || name.starts_with("flat_atomic_")) && name.ends_with("_x2") && !buffers {
            n[1] += 1;
        } else if name.starts_with("image_atomic_") && is_image_atomic64(i) && !plan.inst_res.get(&i.pc).is_some_and(|&(ri, _)| ri < 64 && wide & (1 << ri) != 0) {
            n[2] += 1;
        }
    }
    n
}

/// Whether image atomic `i` is a 64-bit one (two data dwords; cmpswap four).
pub fn is_image_atomic64(i: &Inst) -> bool {
    match i.name() {
        Some("image_atomic_cmpswap") => i.mimg_dmask() == 0xF,
        Some(n) if n.starts_with("image_atomic_") => i.mimg_dmask() == 0x3,
        _ => false,
    }
}

/// Image resources (bit n: resource n) that `code`'s 64-bit image atomics use,
/// declared R64 when [`image_int64_atomics`] (bound through an R64 view). Not one that also takes
/// an atomic the device lacks ([`image_int64_minmax`]), and there no signed one: Metal has them on
/// textures made RG32Uint, as its backend makes the float ones too, none on RG32Sint.
pub fn image_atomic64_res(code: &[Inst], plan: &Plan, spec: &Spec) -> u64 {
    if !image_int64_atomics() {
        return 0;
    }
    let of = |has: bool| {
        code.iter()
            .filter(|i| i.name().is_some_and(|n| n.starts_with("image_atomic_")) && (is_image_atomic64(i) && has_image_atomic64(i)) == has)
            .filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri))
            .filter(|&ri| ri < 64 && (!image_int64_minmax() || matches!(spec.resources.get(ri), Some(ResSpec::Image { class: NumClass::Uint | NumClass::Float, .. }))))
            .fold(0u64, |m, ri| m | 1 << ri)
    };
    if image_int64_minmax() { of(true) & !of(false) } else { of(true) }
}

/// Image resources (bit n: resource n) of float images that 32-bit image atomics use: declared
/// R32 unsigned and bound through an R32_UINT view of their texels (the runtime's
/// `view_as_format`). The hardware's image atomics act on the texel's 32 bits: the integer
/// ones (add, min, cmpswap...) on its bits, fmin / fmax / fcmpswap on them as a float, whatever
/// the T#'s number format. A Vulkan float image takes no integer atomics and its float ones
/// need device extensions (add, min / max): through an integer view they are integer atomics,
/// the float ones compare-exchange loops (`atomic_emulated`).
pub fn image_atomic_float_res(code: &[Inst], plan: &Plan, spec: &Spec) -> u64 {
    let wide = image_atomic64_res(code, plan, spec);
    code.iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_atomic_")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri))
        .filter(|&ri| ri < 64 && wide & (1 << ri) == 0 && matches!(spec.resources.get(ri), Some(ResSpec::Image { class: NumClass::Float, .. })))
        .fold(0, |m, ri| m | 1 << ri)
}

pub const LOOP_LIMIT: u32 = 1 << 16;
/// How long a loop that reads the clock (`s_memrealtime`) runs, in its ticks of 10 ns: 1 s. Such
/// a loop waits for a time, in as many rounds as fit, so that a count of rounds would end it
/// early; its rounds don't count for the program's other loops.
pub const CLOCK_LOOP_TICKS: u32 = 100_000_000;
/// The rounds that end such a loop all the same (a clock that stands still).
pub const CLOCK_LOOP_ROUNDS: u32 = 1 << 26;
/// How many times `loop_limit` passes a loop that waits for other waves gets ([`waits_on_others`]).
/// Resident Evil Requiem's culling kernels take clusters from a ring all waves share and leave
/// when no wave works any more; the idle ones passed the header 2^16 times in the ~35 ms the work
/// takes on an M4. A wave stopped there never counts itself out, so every other one then spun to
/// its own limit (up to 72 million stops a run), and the join (`WATCHDOG_JOIN`) stopped those
/// still at work: the clusters they held were missing from the picture.
pub const WAIT_LIMIT: u32 = 8;
/// The limit translations use: LOOP_LIMIT unless set (`set_loop_limit`;
/// diagnosis of device losses, `DS_LOOP_LIMIT`: a lower limit names a
/// shader whose every invocation loops long instead of losing the device).
static LOOP_LIMIT_SET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_loop_limit(n: u32) {
    LOOP_LIMIT_SET.store(n, std::sync::atomic::Ordering::Relaxed);
}

pub fn loop_limit() -> u32 {
    match LOOP_LIMIT_SET.load(std::sync::atomic::Ordering::Relaxed) {
        0 => LOOP_LIMIT,
        n => n,
    }
}
/// Consecutive idle passes (none of the loops inside went round) after which a wave leaves a loop
/// that waits for others (`waits_on_others`); 0: it stays for as long as the program lets it. For
/// titles whose idle waves hold no work and have nothing left to do after the loop: on a GPU that
/// runs fewer waves at once than the console they take the time of those that work.
static WAIT_IDLE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub fn set_wait_idle(n: u32) {
    WAIT_IDLE.store(n, std::sync::atomic::Ordering::Relaxed);
}
pub fn wait_idle() -> u32 {
    WAIT_IDLE.load(std::sync::atomic::Ordering::Relaxed)
}
/// Past this many blocks an invocation of a looping program also stops when
/// another invocation has been stopped (the watchdog record's count, which the
/// runtime clears after each batch), checking every [`WATCHDOG_JOIN_EVERY`]
/// blocks. A pass whose every invocation loops (a list walk on a list with a
/// cycle) otherwise runs each to `LOOP_LIMIT`: Astro Bot's 1920x1080 G-buffer
/// pass, ~43,700 invocations stopped a draw, held the queue past the kernel's
/// timeout (device lost) at 2^16 blocks each. The join only acts once some
/// invocation of the batch has reached the full limit, so a sound long loop
/// in a batch where nothing was stopped runs as before.
pub const WATCHDOG_JOIN: u32 = 1 << 14;
/// How often (in blocks) a long-looping invocation reads the record.
pub const WATCHDOG_JOIN_EVERY: u32 = 1 << 12;
/// Size of the watchdog binding in dwords (`LOOP_LIMIT`'s record).
pub const WATCHDOG_DWORDS: u32 = WATCHDOG_VGPRS_AT + WATCHDOG_VGPRS;
/// The first of the record's VGPR dwords (`watchdog_vgprs`).
pub const WATCHDOG_VGPRS_AT: u32 = WATCHDOG_SGPRS_AT + WATCHDOG_SGPRS;
/// VGPRs the record keeps with `DS_WATCHDOG_VGPRS=1`: v0-v127 of the stopped invocation.
pub const WATCHDOG_VGPRS: u32 = 128;

/// `DS_WATCHDOG_VGPRS=1` (diagnosis): the watchdog record also keeps the stopped invocation's
/// VGPRs (a loop bound or step held per lane). Off by default: reading every VGPR after the
/// program keeps them all live through it.
pub fn watchdog_vgprs() -> bool {
    if tr_set_now() & tr_set::WATCHDOG_REGS != 0 {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WATCHDOG_VGPRS").ok().as_deref() == Some("1"))
}
/// Translation variable (`DS_WATCHDOG_SGPRS=1`: kept; not by default): the loop watchdog's record
/// without the stopped invocation's SGPRs. They are stored at the end of the program, so each of
/// the 108 is alive from its last write through every branch and loop after it: registers the
/// program is done with fill the card's, and where lanes branch on their own each takes a VGPR and
/// moves around the branches. Part of every spec's hash.
pub fn watchdog_sgprs() -> bool {
    if tr_set_now() & tr_set::WATCHDOG_REGS != 0 {
        return true;
    }
    if let Some(v) = tr_set_says(tr_set::NO_WATCHDOG_SGPRS) {
        return !v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (Off since 2026-12-20: `DS_WATCHDOG_SGPRS=1` for the record of a program the watchdog
    // stops.)
    *ON.get_or_init(|| std::env::var("DS_WATCHDOG_SGPRS").ok().as_deref() == Some("1"))
}

/// The first of the watchdog record's SGPR dwords.
pub const WATCHDOG_SGPRS_AT: u32 = 4;
/// SGPRs the watchdog record keeps (s0-s105, VCC included: a list walk's
/// links and loop bounds sit in high SGPRs as often as in low ones).
pub const WATCHDOG_SGPRS: u32 = 108;
/// The watchdog record's dword holding where the stopped invocation was:
/// the header of the loop it stopped in (the code-relative address).
pub const WATCHDOG_PC_AT: u32 = 3;

#[derive(Clone, Debug)]
pub struct Binding {
    pub binding: u32,
    pub kind: BindingKind,
    /// Descriptors in it (image tables and storage images bound per mip level are arrays).
    pub count: u32,
}

impl Binding {
    /// A binding of `kind` with as many descriptors as its kind has.
    pub fn new(binding: u32, kind: BindingKind) -> Self {
        let count = match kind {
            BindingKind::ImageArray(_) | BindingKind::StorageImageArray(_) | BindingKind::CubeFacesArray(_) => IMAGE_TABLE_LEN,
            BindingKind::StorageImageMips(_) => MIP_VIEWS,
            _ => 1,
        };
        Binding { binding, kind, count }
    }

    /// Plan resource index of a resource binding.
    pub fn kind_resource(&self) -> Option<usize> {
        match self.kind {
            BindingKind::Buffer(i) | BindingKind::Address(i) | BindingKind::Image(i) | BindingKind::ImageAlt(i) | BindingKind::CubeFaces(i) | BindingKind::CubeFacesArray(i) | BindingKind::StorageImage(i) | BindingKind::StorageImageMips(i) | BindingKind::ImageArray(i) | BindingKind::StorageImageArray(i) | BindingKind::Sampler(i) | BindingKind::CompareSampler(i) => Some(i),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Output {
    pub spirv: Vec<u32>,
    pub bindings: Vec<Binding>,
    /// Run-time images (`RUNTIME_SET`): bit 0 the directory, bit `1 + runtime_heap_class` each
    /// class's heap array the program reads; 0 for a program without one.
    pub runtime_heaps: u32,
    /// Number of vertex parameters exported (vertex) / highest attribute read (fragment).
    pub params: u32,
    /// Bit mask of MRTs written (fragment).
    pub mrt_mask: u32,
    /// Bit mask of parameter locations exported (vertex).
    pub param_mask: u32,
    pub writes_depth: bool,
    pub warnings: Vec<String>,
    /// The stage reads its SGPR data offset from the push constants at this
    /// byte offset (`Spec::sgpr_pc`).
    pub sgpr_pc: Option<u32>,
    /// `Spec::batched`: the SGPR data binding is the whole ring and the push
    /// constant at byte 0 the dword offset of the workgroups' table.
    pub batched: bool,
    /// Lane-dependent branches lockstep mode decided without a vote
    /// (`masked_skip`).
    pub masked_skips: u32,
    /// The lane model translated (statistics): lockstep, and wave-mask mode
    /// within it.
    pub lockstep: bool,
    pub wave_masks: bool,
    /// Wave-mask mode per subgroup (`Spec::sg_waves`).
    pub sg_waves: bool,
    /// Each wave a pair of subgroups of 32 ([`T::pair`]).
    pub pair_waves: bool,
    /// Wave-aggregated appends done per subgroup ([`Appends`]).
    pub sg_appends: u32,
    /// Instructions known active (`Spec::known_active`).
    pub known_active: u32,
    /// Buffer resources (bit n: resource n) whose scalar loads have no range
    /// check (`Spec::hw_bounds`): bound with a range ending where the checks
    /// did, dword (bias + o) / 4 in range exactly when o < size, for any bias
    /// (the binding's bias rounded down to a dword plus the size rounded up).
    pub unchecked_res: u64,
    /// The input Locations the stage declares (bit n = Location n; a pixel
    /// stage's: a rect-list draw's geometry shader outputs each of them).
    pub in_mask: u32,
    /// (sampler resource, image resource) pairs its instructions sample with: a texture bound
    /// without its top levels (the runtime's `images::dropped`) is sampled through samplers whose
    /// least level of detail keeps off them where views have none (Metal).
    pub sampler_images: Vec<(u32, u32)>,
    /// Image resources (bit n: resource n) read outside a sampler's level-of-detail clamp
    /// (texel loads, gathers): a texture without its top levels is made whole for them.
    pub lod_free: u64,
    /// A pixel stage translated with `Spec::bary_gs` that reads per vertex:
    /// the locations its geometry shader writes (`gs::bary_gs`).
    pub bary_gs: Option<gs::BaryIo>,
    /// The program reads or writes guest memory at addresses it computes (GLOBAL/FLAT with a
    /// 64-bit VGPR address, s_load from an address the plan could not resolve) through the guest
    /// page table: the runtime fills the address block's header (the zero page, the table's
    /// device address) for it. Pages the table does not map read 0 and count as misses.
    pub guest_reads: bool,
    /// The fixed addresses all of `guest_reads`' accesses start from ([`hook_loads`]; empty: others
    /// too): while none is mapped, the program reads no memory its bindings do not list.
    pub hook_loads: Vec<u64>,
}

/// Dwords of user data at the start of the SGPR data buffer.
pub const SGPR_DATA_USER: u32 = 32;
/// Dwords per resource info block: [byte bias of the resource base within
/// the bound range, stride, bound bytes, records an index may address
/// (structured range check; u32::MAX: none)]. Resident image tables instead use words 1
/// and 2 for their publication generation and immutable directory offset in dwords.
pub const RES_INFO_DWORDS: u32 = 4;

/// Offsets (in dwords) of each scalar load in the SGPR data buffer.
pub fn load_offsets(plan: &Plan) -> Vec<u32> {
    let mut v = Vec::with_capacity(plan.loads.len());
    let mut off = SGPR_DATA_USER;
    for l in &plan.loads {
        v.push(off);
        off += l.dwords;
    }
    v
}

/// Dword offset of the first resource info block in the SGPR data buffer.
pub fn res_info_offset(plan: &Plan) -> u32 {
    layout(plan).res_info
}

/// What the offsets in a plan's SGPR data are made of, counted once a plan (`Plan::layout`): the
/// runtime asks for them at every draw and dispatch, and counting them anew each time (with a
/// look into `Plan::table_picks` per image table) was 1.5 to 2 % of the recording threads' time
/// in GTA VI, whose shading programs have 125 resources and 20 tables.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DataLayout {
    res_info: u32,
    /// Per resource, and once more for all of them: how many before it are image tables, image
    /// tables with picked entries, picked buffers, tables learned under `Learn::Tables` and
    /// under `Learn::Pools`.
    before: Vec<[u32; 5]>,
    /// Per resource: whether it is each of the last four.
    is: Vec<[bool; 4]>,
}

impl DataLayout {
    fn of(plan: &Plan) -> Self {
        let mut l = DataLayout { res_info: SGPR_DATA_USER + plan.loads.iter().map(|l| l.dwords).sum::<u32>(), before: Vec::with_capacity(plan.resources.len() + 1), is: Vec::with_capacity(plan.resources.len()) };
        let mut n = [0u32; 5];
        for (r, x) in plan.resources.iter().enumerate() {
            l.before.push(n);
            let is = [picked_table(plan, x), x.picked, learned_table_of(plan, r, Learn::Tables(0)), learned_table_of(plan, r, Learn::Pools(0))];
            n[0] += (x.kind == ResKind::ImageTable) as u32;
            for k in 0..4 {
                n[k + 1] += is[k] as u32;
            }
            l.is.push(is);
        }
        l.before.push(n);
        l
    }

    fn all(&self) -> &[u32; 5] {
        self.before.last().expect("one past the resources")
    }
}

/// `Plan::layout`, counted at the first question. (A plan is not changed after its analysis; the
/// crate's own tests, which build plans by hand, check that here.)
fn layout(plan: &Plan) -> &DataLayout {
    let l = plan.layout.get_or_init(|| DataLayout::of(plan));
    #[cfg(any(test, debug_assertions))]
    assert!(*l == DataLayout::of(plan), "a plan was changed after its data's offsets were asked for");
    l
}

fn learn_slot(learn: Learn) -> Option<usize> {
    match learn {
        Learn::No => None,
        Learn::Tables(_) => Some(0),
        Learn::Pools(_) => Some(1),
    }
}

/// Dword offset of the program's address (low, high dword) in the SGPR
/// data buffer, after the resource info blocks: s_getpc_b64 and the loop
/// watchdog read it, so one translation serves every copy of a program
/// (the title loads the same code at several addresses, and streamed
/// shaders land at different addresses in every run).
pub fn code_base_offset(plan: &Plan) -> u32 {
    res_info_offset(plan) + RES_INFO_DWORDS * plan.resources.len() as u32
}

/// Dword offset of the image tables' LOD information (IMAGE_TABLE_LEN
/// dwords per image table resource, in plan order; [`LOD_INFO_ENABLED`]),
/// after the program's address.
pub fn lod_info_offset(plan: &Plan) -> u32 {
    code_base_offset(plan) + 2
}

/// Position of image table resource `r` among the plan's image tables.
pub fn table_slot(plan: &Plan, r: usize) -> u32 {
    layout(plan).before[r][0]
}

/// Dword offset of the offsets that the entries of image table resource `r` lie at in the table
/// (IMAGE_TABLE_LEN dwords, rising, the rest u32::MAX), for a table whose entries are picked
/// (`Plan::table_picks`): after the LOD information. None for other tables.
pub fn pick_info_offset(plan: &Plan, r: usize) -> Option<u32> {
    let l = layout(plan);
    l.is[r][0].then(|| lod_info_offset(plan) + IMAGE_TABLE_LEN * (l.all()[0] + l.before[r][1]))
}

/// Whether `x` is an image table whose entries a draw's records pick (`Plan::table_picks`), or a
/// dispatch's workgroups (`Plan::group_tables`), or a proven finite scalar range.
fn picked_table(plan: &Plan, x: &crate::analysis::Resource) -> bool {
    x.kind == ResKind::ImageTable && x.table.is_some_and(|pc| plan.table_picks.contains_key(&pc) || plan.group_tables.contains_key(&pc) || x.written && plan.finite_tables.contains_key(&pc) || plan.table_choices.contains_key(&pc))
}

/// Dwords per resource in the address block (`Spec::addresses`): the
/// address of the bound range (low, high dword), its size in bytes, and its
/// first word in the written-bit map (`Spec::write_marks`).
pub const ADDR_INFO_DWORDS: u32 = 4;
/// Dwords before the resources' entries in the address block: the zero
/// page's address (low, high; out-of-range reads load from it), the page
/// table's.
pub const ADDR_HEADER_DWORDS: u32 = 4;

/// Dword offset of the address block in the SGPR data buffer, after the
/// image tables' LOD information (the earlier layout ended there).
pub fn addr_info_offset(plan: &Plan) -> u32 {
    let n = layout(plan).all();
    lod_info_offset(plan) + IMAGE_TABLE_LEN * (n[1] + n[0])
}

/// Dword offset of the dispatch's size in threads (x, y, z; 0: that dimension has no limit), for
/// `Spec::partial`: after the address block.
pub fn thread_limit_offset(plan: &Plan) -> u32 {
    addr_info_offset(plan) + ADDR_HEADER_DWORDS + ADDR_INFO_DWORDS * plan.resources.len() as u32
}

/// The instructions from which on a program reads the addresses in its data's header anew at each
/// use, and checks the addresses it loads from (`mem::paging::checked_address`). A
/// driver's compiler spills registers of programs this long by the hundred, and RADV (Mesa 26.2.4)
/// then uses the table's address from a register that holds something else by then: seen in the
/// programs of 5600 instructions with which Marvel's Wolverine shades what its rays hit.
const FRESH_HEADER_INSTS: usize = 3000;

/// The words about its resources a program loads at its start with [`info_once`]: each is a
/// scalar register held to its last use, and a program has about a hundred of them.
const INFO_ONCE_WORDS: usize = 24;

/// [`FRESH_HEADER_INSTS`], or `DS_FRESH_HEADER_INSTS` (an experiment; another number is part of
/// every program's key). The reads anew are dear where a program looks much up: GTA VI's shading
/// programs of 16,000 instructions make 2,400 of them, each a vector load, and as many checks; its
/// ray walks read 5 times a step. But without them a program RADV compiles wrongly loses the device.
fn fresh_header_insts() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_FRESH_HEADER_INSTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(FRESH_HEADER_INSTS))
}

/// Dword offset of the first two words of the V# bound for buffer resource `r`, one the program
/// picks (`Resource::picked`): after the thread limits. None for other resources.
pub fn picked_info_offset(plan: &Plan, r: usize) -> Option<u32> {
    plan.resources[r].picked.then(|| thread_limit_offset(plan) + 3 + 2 * layout(plan).before[r][2])
}

/// Total dwords of the SGPR data buffer.
pub fn sgpr_data_dwords(plan: &Plan) -> u32 {
    thread_limit_offset(plan) + 3 + 2 * layout(plan).all()[2]
}

/// Whether the entries of image table resource `r` are learned under `Spec::learn`: a table in a
/// V#'s range that is read at offsets nothing lists, and with `Learn::Pools` one whose records may
/// be any of a buffer's (`RecordWord::from` and `first` are 0).
pub fn learned_table(plan: &Plan, r: usize, learn: Learn) -> bool {
    learn_slot(learn).is_some_and(|k| layout(plan).is[r][2 + k])
}

/// `learned_table`, from the plan itself.
fn learned_table_of(plan: &Plan, r: usize, learn: Learn) -> bool {
    let x = &plan.resources[r];
    let table = learn != Learn::No && x.kind == ResKind::ImageTable && !x.written && x.dwords.len() == 4 && x.layout.count.is_none();
    let pool = || {
        let w = x.table.and_then(|pc| plan.table_picks.get(&pc)).and_then(|l| l.reg.record());
        w.is_some_and(|w| w.from == crate::analysis::Prov::Const(0) && w.first == crate::analysis::Prov::Const(0))
    };
    // (A table picked by a branch-bounded record, `BufLoad::by_branch`: its picks fill the list
    // when they can be read, and learning does when not, as before.)
    let by_branch = || x.table.and_then(|pc| plan.table_picks.get(&pc)).is_some_and(|l| l.by_branch());
    table && (!picked_table(plan, x) || matches!(learn, Learn::Tables(_)) && by_branch() || matches!(learn, Learn::Pools(_)) && pool())
}

/// Entries the binding of image table resource `r` has.
pub fn table_len(plan: &Plan, r: usize, learn: Learn) -> u32 {
    if learned_table(plan, r, learn) { learn.len() } else { IMAGE_TABLE_LEN }
}

/// Dwords of one learned table's list: its offsets and its number, and once it has grown its
/// entries' LOD information (`lod_info_offset` has room for IMAGE_TABLE_LEN a table).
fn learn_stride(learn: Learn) -> u32 {
    learn.len() + 1 + if learn.growth() > 0 { learn.len() } else { 0 }
}

/// Dword offset of image table resource `r`'s LOD information: with the others', or for a learned
/// table that has grown after its own list.
pub fn table_lod_offset(plan: &Plan, r: usize, learn: Learn) -> u32 {
    match learn_info_offset(plan, r, learn).filter(|_| learn.growth() > 0) {
        Some(list) => list + learn.len() + 1,
        None => lod_info_offset(plan) + IMAGE_TABLE_LEN * table_slot(plan, r),
    }
}

/// Dword offset of learned table `r`'s list under `Spec::learn`: [`Learn::len`] offsets as
/// `pick_info_offset`'s, then the table's number (0: its misses are not noted). After all else.
pub fn learn_info_offset(plan: &Plan, r: usize, learn: Learn) -> Option<u32> {
    let k = learn_slot(learn)?;
    let l = layout(plan);
    l.is[r][2 + k].then(|| sgpr_data_dwords(plan) + learn_stride(learn) * l.before[r][3 + k])
}

/// Dwords of the lists of `learn_info_offset`.
pub fn learn_dwords(plan: &Plan, learn: Learn) -> u32 {
    learn_slot(learn).map_or(0, |k| learn_stride(learn) * layout(plan).all()[3 + k])
}

/// Where a tessellation pass's parameters start in its data when they are appended to it
/// (`tess::Tess::appended`): after the scalar-load data and the learned tables' words. The data
/// holds `Tess::params` more words then.
pub fn tess_params_at(plan: &Plan, learn: Learn) -> u32 {
    sgpr_data_dwords(plan) + learn_dwords(plan, learn)
}

/// The words a stage's data holds beyond `tess_params_at`: the appended parameters of a
/// tessellation pass (`Spec::tess`), else none.
pub fn tess_appended_dwords(spec: &Spec) -> u32 {
    tess::Tess::unpack(spec.tess).filter(|t| t.appended).map_or(0, |t| t.params())
}

pub(crate) struct Types {
    pub bool_: Word,
    pub u32: Word,
    pub i32: Word,
    pub f32: Word,
    pub u64: Word,
    pub v2f: Word,
    pub v3f: Word,
    pub v4f: Word,
    pub v2u: Word,
    pub v3u: Word,
    pub v4u: Word,
    pub v4i: Word,
    pub v2i: Word,
    pub v3i: Word,
    pub fn_u32: Word,
    pub fn_bool: Word,
    pub sb_u32: Word,
}

#[derive(Clone, Copy)]
pub(crate) struct ImageRes {
    pub var: Word,
    pub img_ty: Word,
    pub dim: ImageDim,
    pub class: NumClass,
    pub storage: bool,
    /// Bound as a depth/stencil view (`ResSpec::Image::depth`).
    pub depth: bool,
    /// Bound as MIP_VIEWS views, one per mip level (`var` is their array).
    pub mips: bool,
}

pub(crate) struct T<'a> {
    pub b: Builder,
    pub t: Types,
    pub glsl: Word,
    pub spec: &'a Spec,
    pub plan: &'a Plan,
    /// Register files as arrays (programs with relative addressing,
    /// s_movrel* / v_movrel*), else 0 ...
    pub sgpr: Word,
    pub vgpr: Word,
    /// ... and one variable per register instead (no access chain per use:
    /// the arrays made about a third of the translated modules' words).
    pub sregs: Vec<Word>,
    pub vregs: Vec<Word>,
    /// The values M0 takes at each VGPR relative move (by pc) where the register files stay
    /// variables of their own (`relative::m0_sets`): each move selects among its candidates.
    pub m0_sets: std::collections::HashMap<u32, Vec<u32>>,
    /// The registers relative reads at unknown offsets select among, ascending
    /// (`relative::read_candidates`), where those files stay variables too.
    pub rel_reads: relative::Reads,
    /// This lane's EXEC bit as computed in a block (function, block): reused
    /// there until EXEC is written (it was recomputed for every VGPR write).
    active_cache: Option<((usize, usize), Word)>,
    pub scc: Word,
    pub consts: HashMap<(Word, u32), Word>,
    pub interface: Vec<Word>,
    pub sgpr_data: Word,
    /// The SGPR data is a uniform buffer (`Spec::sgpr_ubo`): the pointer
    /// type of its dwords (Uniform u32).
    pub sgpr_ub: Option<Word>,
    /// The command's offset into the SGPR data binding (`Spec::sgpr_pc`),
    /// loaded in the entry block.
    pub sgpr_base: Option<Word>,
    pub load_offsets: Vec<u32>,
    pub res_info: u32,
    /// Offset of the program's address in the SGPR data.
    pub code_base_at: u32,
    pub buffers: HashMap<usize, Word>,
    pub images: HashMap<usize, ImageRes>,
    /// `ImageDim::D3OrD2` resources' 2D variables (`images` holds the 3D
    /// one).
    pub image_alts: HashMap<usize, ImageRes>,
    /// Image resources declared with 64-bit texels (`image_atomic64_res`).
    pub image64: std::collections::HashSet<usize>,
    /// A glc load is being translated: its memory reads are Volatile (no cache keeps
    /// another workgroup's writes from it: persistent kernels' work-queue polls).
    pub volatile_loads: bool,
    pub cube_faces: HashMap<usize, ImageRes>,
    /// Image tables: resource -> pc of the load that reads its T#, and the
    /// byte offset each such load used (Function variables).
    pub image_tables: HashMap<usize, u32>,
    pub table_offsets: HashMap<u32, Word>,
    /// Run-time images (`ResKind::RuntimeImage`): resource -> its heap class; the directory
    /// variable; the heap bindings used (`Output::runtime_heaps`); each class's heap variable.
    pub runtime_images: HashMap<usize, u32>,
    pub resident_images: BTreeSet<usize>,
    pub resident_variants: HashMap<(usize, NumClass), ImageRes>,
    pub resident_format_masks: Option<[Word; 2]>,
    pub runtime_dir: Option<Word>,
    /// The batch's generation (`RUNTIME_GEN_BINDING`).
    pub runtime_gen: Option<Word>,
    pub runtime_heaps: u32,
    pub heap_vars: HashMap<u32, Word>,
    /// Sampler resources, and their variables (declared at first use) for
    /// plain and for depth-compare instructions.
    pub sampler_res: BTreeSet<usize>,
    pub samplers: HashMap<usize, Word>,
    pub compare_sampler_vars: HashMap<usize, Word>,
    pub sampler_ty: Word,
    pub bindings: Vec<Binding>,
    pub next_binding: u32,
    // stage interface
    /// `Spec::ngg_mesh`: the private inputs the mesh stage fills (`mesh::NGG_IN`: the
    /// subgroup's first vertex index, its input points, the instance), the primitive export
    /// (private) and GS_ALLOC_REQ's M0 (workgroup), named for `mesh::ngg_to_mesh`.
    pub ngg: Option<[Word; 3]>,
    pub out_pos: Option<Word>,
    /// The clip and the cull distances (`clip_bits`), arrays of those in use.
    pub out_clip: [Option<Word>; 2],
    /// The layer the vertex chooses ([`POS_LAYER`]).
    pub out_layer: Option<Word>,
    pub out_params: HashMap<u32, Word>,
    pub out_mrt: HashMap<u32, (Word, Word)>,
    /// `Output::guest_reads`: decided from the code before translation ([`guest_access`]).
    pub guest_access: bool,
    /// The program has SCRATCH instructions (FLAT addresses may then lead there too).
    pub has_scratch: bool,
    pub out_depth: Option<Word>,
    /// Fragment inputs by location (vertex parameter): one variable per
    /// location, shared by the attributes that read it.
    pub in_attrs: HashMap<u32, Word>,
    /// Locations read per vertex (`per_vertex_locations`, with
    /// `Spec::barycentric`), and their per-vertex input arrays.
    pub per_vertex_locs: BTreeSet<u32>,
    pub per_vertex_in: HashMap<u32, Word>,
    /// Pixel stage: the v_interp_p1/p2 (by pc) whose barycentric operand is a LINEAR_* (i, j)
    /// pair, and the locations only such reads interpolate (declared NoPerspective;
    /// `linear_interps`).
    pub linear_pcs: BTreeSet<u32>,
    pub linear_locs: BTreeSet<u32>,
    /// `NO_PER_VERTEX`: the flat copies of per-vertex locations a pixel stage reads exactly
    /// (location L's at `FLAT_COPY_BASE + L`), and whether a vertex stage writes them.
    pub per_vertex_flat: HashMap<u32, Word>,
    pub flat_copy: bool,
    /// `Spec::bary_gs`: where the geometry shader puts each vertex's values
    /// and the barycentrics, and the three flat inputs of each per-vertex
    /// location.
    pub bary_io: Option<gs::BaryIo>,
    pub per_vertex_gs: HashMap<u32, [Word; 3]>,
    /// BaryCoordKHR / BaryCoordNoPerspKHR inputs (loaded at entry).
    pub bary: Option<(Word, Word)>,
    pub frag_coord: Option<Word>,
    pub lds: Option<Word>,
    /// Device-memory LDS (`Spec::lds_device`): this workgroup's slot (Workgroup variable, read
    /// after the start's barrier), its first dword in `lds` (a storage buffer then), and whether
    /// the slot was taken (freed at the end, `emit_return`).
    pub lds_dev: Option<LdsDevice>,
    /// The first dword of the locks after the program's LDS that its 64-bit atomics take
    /// (`mem::atomics::lds_locked_x2`), where it has such atomics and there is room.
    pub lds_locks: Option<u32>,
    /// The program has such atomics.
    pub lds_wide: bool,
    /// Register spills of stages without LDS (`spill_var`), and of a compute program that uses
    /// LDS for nothing else (`spill_slots`).
    pub spill: Option<Word>,
    /// [`lane_spills`]: the slot of each LDS access, all of them the lanes' own spills; empty
    /// where LDS is memory.
    pub spill_slots: crate::HashMap<u32, u32>,
    /// Per-lane scratch memory (`scratch_var`).
    pub scratch: Option<Word>,
    /// GDS storage buffer (when the program uses GDS instructions).
    pub gds: Option<Word>,
    /// The written-bit map binding (`Spec::write_marks`, programs with
    /// written buffers).
    pub marks: Option<Word>,
    /// With [`mark_runs`]: the invocation's variables for the map word it marked last, the bits
    /// it knows set there and the page it last saw touched (`mem::marks`).
    pub mark_last: Option<[Word; 3]>,
    /// With [`info_once`]: the words about resources loaded at the program's start, by their
    /// index in the SGPR data (`T::info_word`).
    pub info_words: HashMap<u32, Word>,
    /// Where they are loaded: the function, its block and the instruction in it before which
    /// the next goes, after the prologue has the data's offset.
    pub info_at: Option<(usize, usize, usize)>,
    /// Hardware lane index within the wave (compute: from the local index).
    pub lane_id: Option<Word>,
    /// LocalInvocationIndex (compute).
    pub local_index: Option<Word>,
    /// Workgroup array for wave64 lane exchanges (created on first use).
    pub xchg: Option<Word>,
    /// Workgroup array for wave64 first-lane reads: values, then flags.
    pub xchg_first: Option<Word>,
    /// Which of the two slots of `xchg` / `xchg_first` the next wave64 exchange uses (0 or 1,
    /// toggled by every exchange; wave64 compute programs).
    pub xchg_ctr: Option<Word>,
    /// Blocks every invocation of the workgroup executes alike (barriers allowed).
    pub uniformity: crate::uniform::Uniformity,
    /// Host group includes the otherwise absent lanes of its last hardware wave.
    pub whole_wave: bool,
    /// Lockstep mode (see the module documentation).
    pub lockstep: bool,
    /// Lockstep ballots: workgroup u32[6] (three rotating (lo, hi) slots)
    /// and this invocation's ballot counter (mod 3).
    pub vote: Option<Word>,
    pub vote_ctr: Option<Word>,
    /// `DS_LANE_FAST=actmask`: the subgroup ballot of the invocations present, for the block it
    /// was made in (function, block).
    pub present: Option<((usize, usize), Word)>,
    /// `DS_LANE_FAST=xchg`: the last wave64 lane exchange (`wave_read`): the pc after its
    /// v_readlane, its VGPR, the block, and the slot's offset.
    pub last_xchg: Option<(u32, u32, (usize, usize), Word)>,
    /// Workgroup barriers emitted, by why (`Why`): the census of `DS_BARRIER_CENSUS`.
    pub barriers: [u32; WHY_N],
    /// Memory barriers ordering LDS in divergent code (`lds_memory_barrier`).
    pub lds_fences: u32,
    /// Sync blocks (see the module documentation) and the dispatcher steps
    /// of the current round.
    pub sync_starts: Vec<u32>,
    pub sync_steps: Option<Word>,
    /// LDS accesses since the last workgroup barrier: bit 0 reads, bit 1
    /// writes (3 at block entry: unknown).
    pub lds_state: u8,
    /// Inside a lane guard (`emit_block_body`): this lane is active, so
    /// register writes need no select and `active` is true.
    pub lane_guard: bool,
    /// `DS_SUBGROUP_VOTES=1`: lane-dependent branches each subgroup decides for itself, or that
    /// need no vote ([`crate::subvote`]).
    pub subvotes: crate::HashMap<u32, crate::subvote::Form>,
    /// The vote being emitted is a subgroup's (`wave_any`).
    pub vote_subgroup: bool,
    /// The regions (branch pc, target) of `subvotes`' `Subgroup` branches.
    pub sub_regions: Vec<(u32, u32)>,
    /// Lane-dependent branches decided without a vote (`masked_skip`).
    pub masked_skips: u32,
    /// Inside a lane guard, for the current block only (values made in a
    /// nested construct do not dominate the code after it): VGPR values
    /// written or loaded there, and bitcast pairs (f32 <-> u32) made there,
    /// reused instead of another load or a bitcast back.
    vcache: HashMap<u32, Word>,
    /// The block's runs of loads from one base address, by pc, and the pages of those begun
    /// (`mem::page_runs`).
    pub page_runs: HashMap<u32, mem::Member>,
    /// Reads of a tree's leaf lists ([`bvh::list_reads`]; empty without [`bvh::list_end`]).
    pub bvh_lists: crate::HashSet<u32>,
    pub page_spans: HashMap<u32, mem::Span>,
    /// Casts made in this block, by the type asked for and the value ([`T::bitcast_cached`]).
    bitcasts: HashMap<(Word, Word), Word>,
    /// SPV_AMD_shader_trinary_minmax's import, made at its first use.
    trinary: Option<Word>,
    /// SPV_KHR_fma is declared (`alu::fma`).
    strict_fma: bool,
    vcache_block: Option<(usize, usize)>,
    /// SubgroupLocalInvocationId input (created on first use).
    pub sg_lane_var: Option<Word>,
    /// `SubgroupSize` input (made on first use, `subgroup_size`).
    pub sg_size_var: Option<Word>,
    /// (vgpr, lane) slots written by v_writelane with constant lanes (SGPR
    /// spills): per-invocation copies of those lanes' values.
    pub lane_slots: HashMap<(u32, u32), Word>,
    /// Lane reads that take the invocation's own value (see
    /// [`atomic_result_reads`]).
    pub own_lane_reads: BTreeSet<u32>,
    /// Lane reads whose lane is the first set bit of a lane mask (`s_ff1` of the
    /// mask SGPR pair, [`first_lane_reads`]): v_readlane pc -> the mask's first SGPR.
    /// Outside wave-mask mode masks hold only the invocation's own bit (bit 0), so
    /// such a lane index is no hardware lane; the read takes the value of the
    /// subgroup's first invocation whose bit of the mask is set.
    pub first_lane_reads: HashMap<u32, u16>,
    /// Lane-0 elections: compare pc -> source operand (0/1) holding the lane
    /// index, compared as lane 0 (see [`lane0_elections`]).
    pub elections: HashMap<u32, usize>,
    /// Wave-aggregated appends done per subgroup ([`Appends`]), and the
    /// subgroup index of the invocation adding the count (`subgroup_leader`).
    pub sg: Appends,
    pub leader: Option<Word>,
    /// Pcs at whose start this invocation's EXEC bit is known set
    /// (`Spec::known_active`), and the instruction being translated.
    pub known_active: crate::HashSet<u32>,
    pub cur_pc: u32,
    /// Buffers only scalar loads read (`Spec::hw_bounds`), and those whose
    /// loads went unchecked (`Output::unchecked_res`).
    pub scalar_only: u64,
    pub unchecked_res: u64,
    /// Input Locations declared (`Output::in_mask`).
    pub in_locs: u32,
    /// Wave-mask mode (see the module documentation).
    pub wave_masks: bool,
    /// Subgroup waves (`Spec::sg_waves`).
    pub sg_waves: bool,
    /// Pair waves ([`Spec::pair_waves`], [`pair_waves_refusal`]): subgroup waves where each
    /// wave64 is two subgroups of 32, invocations 64w..64w+31 and 64w+32..64w+63 of the
    /// workgroup. Lanes are numbered in the wave (`local index & 63`); whole-wave operations
    /// complete across the two through [`T::pair_xchg`]: ballots (so masks, and the scalars
    /// derived from them, are the wave's in both halves, which therefore take the same branches
    /// and reach the same exchanges), lane reads, and the LDS order a wave's lanes keep.
    pub pair: bool,
    /// Pair waves: the exchange slots in workgroup memory, [`PAIR_SLOT`] words per half of
    /// each wave ([`T::pair_xchg`]).
    pub pair_buf: Option<Word>,
    /// Pair waves: this invocation's count of rounds so far (every subgroup joins every round, so
    /// all counts agree).
    pub pair_ctr: Option<Word>,
    /// Pair waves: this invocation's count of s_barriers so far ([`T::pair_gather`]).
    pub pair_bar: Option<Word>,
    /// The module asks for subgroups that hold its whole wave ([`wants_wave_subgroups`],
    /// [`WavePlan`]).
    pub wave_sg: bool,
    /// A single wave that is one subgroup and runs on the device's EXEC ([`native_waves`]): its
    /// lanes are ordered by subgroup barriers, which divergent code may hold.
    pub native_wave: bool,
    /// With `native_wave`: the workgroup is several waves, so the program's s_barrier is the
    /// workgroup's.
    pub native_group: bool,
    /// [`WavePlan`]: its reductions by the pc of their inputs and results, and the divergent
    /// first-lane reads done as the subgroup's first invocation.
    pub(crate) wave_red: HashMap<u32, WaveRed>,
    pub wave_firsts: crate::HashSet<u32>,
    /// [`FORMAT_RT`] buffers: [`rt_format_entry`]'s table (a private array
    /// of 128 entries, made when the spec has such a buffer), and what the
    /// instruction's V# says while a typed access is translated.
    pub fmt_table: Option<Word>,
    pub rt_format: Option<mem::RtFormat>,
    /// The block's accesses that share a V#'s format, by pc (`mem::format_runs`), and the formats
    /// of those begun.
    pub rt_format_runs: HashMap<u32, (u32, usize)>,
    pub rt_formats: HashMap<u32, mem::RtFormat>,
    /// Wave-mask mode: pcs of the mask writes that produce complete masks.
    pub complete: crate::HashSet<u32>,
    /// Wave-mask mode: whether this lane's bit lies in the high dword of a
    /// mask, and its position in that dword.
    pub own_bit: Option<(Word, Word)>,
    /// The primitive-ordered pixel shading waits' compares, by pc: their result once every earlier
    /// wave has left (`pops_waits`).
    pub pops_passed: crate::HashMap<u32, bool>,
    /// The adds that read the exiting-wave counter for those compares (`pops_waits`).
    pub pops_adds: crate::HashSet<u32>,
    pub warnings: Vec<String>,
    pub params: u32,
    pub mrt_mask: u32,
    pub pc_var: Word,
    /// Probe value (see `Spec::probe`).
    pub probe_var: Option<Word>,
    /// Loop watchdog binding and this invocation's block counter (programs
    /// with backward branches; see [`LOOP_LIMIT`]).
    pub watchdog: Option<Word>,
    pub loop_ctr: Option<Word>,
    /// Passes of the loops that wait for other waves (`waits_on_others`, `polls`); `loop_ctr`
    /// then counts from the last of them on, and no wave stops because another did.
    pub wait_ctr: Option<Word>,
    /// Their consecutive idle passes (with `wait_idle`).
    pub idle_ctr: Option<Word>,
    /// Function u32: the header of the loop the watchdog stopped (structured
    /// loops; the record's address of where an invocation stopped).
    pub stop_at: Option<Word>,
    /// Debug binding (see `Spec::dump`) and WorkgroupId (compute).
    pub dump_buf: Option<Word>,
    /// The LOD-statistics binding (`Spec::lod_stats`).
    pub lod_stats_var: Option<Word>,
    pub missed_var: Option<Word>,
    /// gl_HelperInvocation (fragment LOD statistics skip helper lanes).
    pub helper_var: Option<Word>,
    pub wg_id: Option<Word>,
    /// VertexIndex and InstanceIndex (vertex stage; register dumps).
    pub vertex_ids: Option<(Word, Word)>,
    pub sb_struct: Option<Word>,
    /// Binding of each raw buffer variable, and its uvec2/uvec4 views
    /// (aliases of the same binding for aligned 8/16-byte accesses).
    pub buffer_binding: HashMap<Word, u32>,
    pub buffer_views: HashMap<(Word, u32), Word>,
    /// Block struct types of the vector views (created once: types are deduplicated).
    pub view_structs: HashMap<u32, Word>,
    /// The pointer types of [`T::read_ptr`] by the type read: to a block with one member of it that
    /// is not written, and to that member.
    pub read_blocks: HashMap<Word, (Word, Word)>,
    /// A scalar load is being translated (none that asks for coherence, in a program that never
    /// drops the scalar cache): what it reads counts as read only ([`scalar_reads`]).
    pub scalar_load: bool,
    /// The program drops the scalar cache (`s_dcache_inv`): its scalar loads may be meant to see
    /// what its dispatch wrote.
    pub drops_scalar_cache: bool,
    /// `Spec::addresses`: the resource index of each buffer resource's
    /// placeholder id (stands for the resource where a variable would).
    pub buffer_res: HashMap<Word, usize>,
    /// Dword offset of the address block in the SGPR data.
    pub addr_info_at: u32,
    /// Address-mode resources' base address (u64) and range, and the zero
    /// page's address, loaded once in the entry block (`mem::preload_addresses`):
    /// loaded at every access they put three dependent reads before each
    /// load and store (the gate ran 35% slower, GPU-bound).
    pub addr_vals: HashMap<usize, (Word, Word)>,
    /// The address block's header (the zero page, the guest page table) is read anew at each use
    /// ([`FRESH_HEADER_INSTS`]), not kept in registers.
    pub fresh_header: bool,
    /// Addresses are checked before loads from them (`mem::paging::checked_address`).
    pub check_addresses: bool,
    /// Such a read is being made.
    pub volatile_data: bool,
    pub zero_addr: Option<Word>,
    /// The block's device address as pushed ([`set_base_push`]), loaded in the entry block: the
    /// mirror, with the zero page and the page table at fixed distances ([`block_zero`]).
    pub base: Option<Word>,
    /// The ray intersection function, once an instruction calls it (`bvh`).
    pub bvh_fn: Option<bvh::BvhFn>,
    /// Whether the program tests rays ([`bvh::tests_rays`]).
    pub tests_rays: bool,
    /// The f64 operations made of integers ([`softf64`]) this program calls.
    f64_fns: softf64::Functions,
    /// [`BVH_SET`]'s import, once an instruction uses it.
    pub bvh_set: Option<Word>,
    /// `Spec::batched`: this workgroup's x within its command, and its
    /// WorkgroupId as loaded (loaded once in the entry block).
    pub batch_wg: Option<(Word, Word)>,
    /// GPU-resolved chains: the guest page table's device address (loaded
    /// in the entry block), the V# of the buffer instruction being
    /// translated when its resource is GPU-resolved (resource, base u64,
    /// stride, index limit, range in bytes), and u64 constants.
    pub pt_addr: Option<Word>,
    /// The mirror's device address ([`PT_MIRROR`]), once loaded where every use sees it.
    pub mirror_addr: Option<Word>,
    /// Experiment (`bvh::paths` 4): the device address of guest address 0, were all memory in one piece.
    pub one_piece: Option<Word>,
    /// Set while a lookup in the page table is to tell whether the next page lies behind its own
    /// (`mem::pt_translate_on`), then its answer.
    pub next_page: Option<Word>,
    pub rt_vsharp: Option<RtVsharp>,
    /// While a store through `rt_vsharp` is made in both places that hold its page
    /// (`mem::access::both_copies`): the one its pointers lead to. Else the one reads take.
    pub rt_copy: Option<mem::Side>,
    /// While a buffer load of a run is translated (`mem::buf_span`): the run's pages, the offset in
    /// the V#'s range it begins at (u32), and its length in bytes.
    pub rt_span: Option<(mem::Span, Word, u32)>,
    /// `DS_TR_COUNTS=1`: per mnemonic, the guest instructions translated and the SPIR-V
    /// instructions they made ([`spirv_counts`]).
    pub counts: HashMap<String, (u32, u32)>,
    pub consts64: HashMap<u64, Word>,
}

/// A GPU-resolved buffer resource's V# as its instruction reads it.
#[derive(Clone, Copy)]
pub(crate) struct RtVsharp {
    pub r: usize,
    /// The V#'s base aligned down to 16 bytes, and the bytes it was moved
    /// (offsets are from the aligned base, as the CPU path's placements).
    pub base: Word,
    pub bias: Word,
    pub stride: Word,
    pub limit: Word,
    pub range: Word,
}

pub type R<T> = Result<T, String>;

pub(crate) fn e<E: std::fmt::Debug>(r: Result<Word, E>) -> R<Word> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}

pub(crate) fn ok<E: std::fmt::Debug>(r: Result<(), E>) -> R<()> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}

impl<'a> T<'a> {
    pub fn u(&mut self, v: u32) -> Word {
        let ty = self.t.u32;
        *self.consts.entry((ty, v)).or_insert_with(|| self.b.constant_bit32(ty, v))
    }
    pub fn u64c(&mut self, v: u64) -> Word {
        let ty = self.t.u64;
        *self.consts64.entry(v).or_insert_with(|| self.b.constant_bit64(ty, v))
    }
    pub fn i(&mut self, v: i32) -> Word {
        let ty = self.t.i32;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| self.b.constant_bit32(ty, v as u32))
    }
    pub fn f(&mut self, v: f32) -> Word {
        let ty = self.t.f32;
        *self.consts.entry((ty, v.to_bits())).or_insert_with(|| self.b.constant_bit32(ty, v.to_bits()))
    }
    pub fn bool_c(&mut self, v: bool) -> Word {
        let ty = self.t.bool_;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| if v { self.b.constant_true(ty) } else { self.b.constant_false(ty) })
    }

    fn reg_ptr(&mut self, file: Word, idx: u32) -> R<Word> {
        let i = self.u(idx);
        let pt = self.t.fn_u32;
        e(self.b.access_chain(pt, None, file, [i]))
    }

    fn sreg_ptr(&mut self, idx: u32) -> R<Word> {
        match self.sregs.get(idx as usize) {
            Some(&v) => Ok(v),
            None => self.reg_ptr(self.sgpr, idx),
        }
    }
    fn vreg_ptr(&mut self, idx: u32) -> R<Word> {
        match self.vregs.get(idx as usize) {
            Some(&v) => Ok(v),
            None => self.reg_ptr(self.vgpr, idx),
        }
    }

    /// Raw 32-bit value of a scalar register slot (0..127; NULL reads 0).
    pub fn sreg(&mut self, idx: u32) -> R<Word> {
        if idx == crate::OP_NULL as u32 || idx >= 128 {
            return Ok(self.u(0));
        }
        let p = self.sreg_ptr(idx)?;
        e(self.b.load(self.t.u32, None, p, None, []))
    }
    pub fn set_sreg(&mut self, idx: u32, v: Word) -> R<()> {
        if idx >= 128 || idx == crate::OP_NULL as u32 {
            return Ok(()); // writes to constants / null are ignored
        }
        if idx == crate::OP_EXEC_LO as u32 || idx == crate::OP_EXEC_HI as u32 {
            self.active_cache = None;
        }
        let p = self.sreg_ptr(idx)?;
        ok(self.b.store(p, v, None, []))
    }
    pub fn vreg(&mut self, idx: u32) -> R<Word> {
        if self.lane_guard && self.vcache_here() {
            if let Some(&v) = self.vcache.get(&(idx & 255)) {
                return Ok(v);
            }
        }
        let p = self.vreg_ptr(idx & 255)?;
        let v = e(self.b.load(self.t.u32, None, p, None, []))?;
        if self.lane_guard {
            self.vcache.insert(idx & 255, v);
        }
        Ok(v)
    }
    /// Unconditional VGPR write (initialization, lane-exact writes).
    pub fn set_vreg_raw(&mut self, idx: u32, v: Word) -> R<()> {
        let p = self.vreg_ptr(idx & 255)?;
        ok(self.b.store(p, v, None, []))?;
        if self.lane_guard && self.vcache_here() {
            self.vcache.insert(idx & 255, v);
        }
        Ok(())
    }
    /// Whether the lane guard's caches hold for the block being emitted
    /// (else they are emptied and tied to it).
    fn vcache_here(&mut self) -> bool {
        let here = self.b.selected_function().zip(self.b.selected_block());
        if here.is_some() && here == self.vcache_block {
            return true;
        }
        self.vcache.clear();
        self.bitcasts.clear();
        self.vcache_block = here;
        false
    }
    /// The label of the block being emitted (a phi's predecessor after code
    /// that may have opened blocks).
    pub fn current_label(&self) -> R<Word> {
        let (f, bi) = self.b.selected_function().zip(self.b.selected_block()).ok_or("no block being emitted")?;
        self.b.module_ref().functions[f].blocks[bi].label.as_ref().and_then(|l| l.result_id).ok_or_else(|| "a block without its label".into())
    }

    /// Empties the lane guard's caches (a guard begins or ends).
    pub fn reset_vcache(&mut self) {
        self.vcache.clear();
        self.bitcasts.clear();
        self.vcache_block = None;
    }
    /// VGPR write predicated on this lane being active.
    pub fn set_vreg(&mut self, idx: u32, v: Word) -> R<()> {
        if self.lane_guard {
            return self.set_vreg_raw(idx, v);
        }
        let act = self.active()?;
        if act == self.bool_c(true) {
            return self.set_vreg_raw(idx, v);
        }
        let old = self.vreg(idx)?;
        let nv = e(self.b.select(self.t.u32, None, act, v, old))?;
        self.set_vreg_raw(idx, nv)
    }
    pub fn active(&mut self) -> R<Word> {
        if self.lane_guard || self.known_active.contains(&self.cur_pc) {
            return Ok(self.bool_c(true));
        }
        let here = self.b.selected_function().zip(self.b.selected_block());
        if let (Some((at, v)), Some(h)) = (self.active_cache, here) {
            if at == h {
                return Ok(v);
            }
        }
        let lo = self.sreg(crate::OP_EXEC_LO as u32)?;
        let hi = if self.own_bit.is_some() { self.sreg(crate::OP_EXEC_HI as u32)? } else { self.u(0) };
        let v = self.mask_bit(lo, hi)?;
        // Not with relative addressing: a v/s_movreld could write EXEC
        // through the array.
        if self.sregs.is_empty() {
            self.active_cache = None;
        } else if let Some(h) = here {
            self.active_cache = Some((h, v));
        }
        Ok(v)
    }

    /// This lane's bit of a lane mask (lo, hi): bit 0, or in wave-mask mode
    /// the bit of the lane's index.
    pub fn mask_bit(&mut self, lo: Word, hi: Word) -> R<Word> {
        let u = self.t.u32;
        if self.sg_waves && !self.pair && self.own_bit.is_some() && native_masks_part(2) {
            // (Whole masks in every invocation, as an inverse ballot requires: `lane_mask`.)
            self.b.capability(Capability::GroupNonUniformBallot);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let z = self.u(0);
            let m = e(self.b.composite_construct(self.t.v4u, None, [lo, hi, z, z]))?;
            return e(self.b.group_non_uniform_inverse_ballot(self.t.bool_, None, sg, m));
        }
        let w = match self.own_bit {
            Some((in_hi, sh)) => {
                let w = e(self.b.select(u, None, in_hi, hi, lo))?;
                e(self.b.shift_right_logical(u, None, w, sh))?
            }
            None => lo,
        };
        let one = self.u(1);
        let zero = self.u(0);
        let b = e(self.b.bitwise_and(u, None, w, one))?;
        e(self.b.i_not_equal(self.t.bool_, None, b, zero))
    }

    /// Lane mask (lo, hi) of a per-lane condition written at `pc` (lanes
    /// outside EXEC 0): this lane's bit alone (bit 0; in wave-mask mode the
    /// bit of its index), or in wave-mask mode the complete mask where the
    /// value may be read as a whole (a ballot).
    pub fn lane_mask(&mut self, pc: u32, c: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let z = self.u(0);
        if c == self.bool_c(false) {
            return Ok((z, z));
        }
        let act = self.active()?;
        let c = e(self.b.logical_and(self.t.bool_, None, c, act))?;
        match self.own_bit {
            // (Pair waves: a mask only its lanes read needs no exchange with the other half, a
            // barrier of the whole workgroup: this half's ballot in its place. Those that a branch,
            // EXEC or a scalar reads are whole, so that both halves branch alike.)
            Some(_) if self.pair && !pair_masks_whole() && !self.complete.contains(&pc) => {
                self.b.capability(Capability::GroupNonUniformBallot);
                let sg = self.u(spirv::Scope::Subgroup as u32);
                let m = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, c))?;
                let mine = e(self.b.composite_extract(u, None, m, [0]))?;
                let upper = self.pair_upper()?;
                let lo = e(self.b.select(u, None, upper, z, mine))?;
                let hi = e(self.b.select(u, None, upper, mine, z))?;
                Ok((lo, hi))
            }
            Some(_) if self.complete.contains(&pc) || self.pair || self.sg_waves && native_masks_part(1) => {
                if self.sg_waves {
                    self.subgroup_ballot(c)
                } else {
                    self.wave_ballot(c)
                }
            }
            Some((in_hi, sh)) => {
                let one = self.u(1);
                let bit = e(self.b.shift_left_logical(u, None, one, sh))?;
                let m = e(self.b.select(u, None, c, bit, z))?;
                let lo = e(self.b.select(u, None, in_hi, z, m))?;
                let hi = e(self.b.select(u, None, in_hi, m, z))?;
                Ok((lo, hi))
            }
            None if self.sg.ballots.contains(&pc) => self.subgroup_ballot(c),
            None => Ok((self.bool_to_u(c)?, z)),
        }
    }

    /// The mask of the subgroup's invocations with `c` in the hardware
    /// layout (bit i for lane i of the wave; other subgroups' lanes 0): an
    /// append's ballot done per subgroup ([`Appends`]), or a complete mask
    /// of subgroup waves.
    pub fn subgroup_ballot(&mut self, c: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        if self.pair {
            // (Pair waves: this half's ballot, the other half's through the pair.)
            self.b.capability(Capability::GroupNonUniformBallot);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let m = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, c))?;
            let mine = e(self.b.composite_extract(u, None, m, [0]))?;
            let other = self.pair_xchg(mine)?;
            let upper = self.pair_upper()?;
            let lo = e(self.b.select(u, None, upper, other, mine))?;
            let hi = e(self.b.select(u, None, upper, mine, other))?;
            return Ok((lo, hi));
        }
        if self.sg_waves {
            // (Lanes are the subgroup's own: its ballot is the mask.)
            self.b.capability(Capability::GroupNonUniformBallot);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let m = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, c))?;
            let lo = e(self.b.composite_extract(u, None, m, [0]))?;
            let hi = if self.spec.wave64 { e(self.b.composite_extract(u, None, m, [1]))? } else { self.u(0) };
            return Ok((lo, hi));
        }
        let lane = self.lane()?;
        let one = self.u(1);
        let k31 = self.u(31);
        let pos = e(self.b.bitwise_and(u, None, lane, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, pos))?;
        let z = self.u(0);
        let mine = e(self.b.select(u, None, c, bit, z))?;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        if !self.spec.wave64 {
            let lo = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, mine, None))?;
            return Ok((lo, z));
        }
        let k32 = self.u(32);
        let lower = e(self.b.u_less_than(self.t.bool_, None, lane, k32))?;
        let lo_part = e(self.b.select(u, None, lower, mine, z))?;
        let hi_part = e(self.b.select(u, None, lower, z, mine))?;
        let lo = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_part, None))?;
        let hi = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_part, None))?;
        Ok((lo, hi))
    }

    /// Pair waves: whether this invocation is in its wave's upper half (lanes 32..63).
    pub fn pair_upper(&mut self) -> R<Word> {
        let lane = self.lane()?;
        let k32 = self.u(32);
        e(self.b.u_greater_than_equal(self.t.bool_, None, lane, k32))
    }

    /// Pair waves ([`T::pair`]): the other half of this wave's value of `x`, which must be the
    /// same in every invocation of this subgroup (a ballot word, a lane read). Both halves of a
    /// wave call this at the same points in the same order (their masks, and so their scalars and
    /// branches, are the wave's).
    ///
    /// Metal promises a subgroup its turn only at barriers. Halves that polled for each other
    /// (until 2026-12-27) held the GPU's cores against the very halves they waited for, until they
    /// gave up a million polls later with a stale value: GTA VI's tile sort took 416 ms. So every
    /// wait here is a workgroup barrier, a *round*, which all the subgroups of the workgroup join
    /// whatever each is waiting for: an exchange takes one round; the program's s_barrier, and its
    /// end, take rounds until the others are there too ([`T::pair_gather`]). The waves then need
    /// not take the same branches, and the halves of one wave, making the same waits, are always
    /// in the same round.
    ///
    /// One invocation writes `x` to its half's data word n mod 2 for round n. Two words suffice: a
    /// half writes that word again only after round n + 1, which the other joins once it has read.
    pub fn pair_xchg(&mut self, x: Word) -> R<Word> {
        let (u, bt) = (self.t.u32, self.t.bool_);
        let (n, mine) = self.pair_next()?;
        let one = self.u(1);
        let par = e(self.b.bitwise_and(u, None, n, one))?;
        self.b.capability(Capability::GroupNonUniform);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let elected = e(self.b.group_non_uniform_elect(bt, None, sg))?;
        self.guarded(elected, &mut |tr| {
            let p = tr.pair_word(mine, par)?;
            ok(tr.b.store(p, x, None, []))
        })?;
        self.pair_round(n)?;
        let slot = self.u(PAIR_SLOT);
        let theirs = e(self.b.bitwise_xor(u, None, mine, slot))?;
        let p = self.pair_word(theirs, par)?;
        e(self.b.load(u, None, p, None, []))
    }

    /// Pair waves: the number of the next round, and the first word of this half's slot.
    fn pair_next(&mut self) -> R<(Word, Word)> {
        let u = self.t.u32;
        let (Some(ctr), Some(li)) = (self.pair_ctr, self.local_index) else {
            return Err("pair exchange outside pair waves".into());
        };
        let (one, k5, slot) = (self.u(1), self.u(5), self.u(PAIR_SLOT));
        let n = e(self.b.load(u, None, ctr, None, []))?;
        let n = e(self.b.i_add(u, None, n, one))?;
        let sgi = e(self.b.shift_right_logical(u, None, li, k5))?;
        Ok((n, e(self.b.i_mul(u, None, sgi, slot))?))
    }

    /// Pair waves: a pointer to word `at + k` of the slots.
    fn pair_word(&mut self, at: Word, k: Word) -> R<Word> {
        let buf = self.pair_buf.ok_or("pair waves without their slots")?;
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, self.t.u32);
        let i = e(self.b.i_add(self.t.u32, None, at, k))?;
        e(self.b.access_chain(p_wg, None, buf, [i]))
    }

    /// Pair waves: round `n`, the barrier of the whole workgroup.
    fn pair_round(&mut self, n: Word) -> R<()> {
        let ctr = self.pair_ctr.ok_or("pair round outside pair waves")?;
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY | self.lds_semantics()).bits());
        ok(self.b.control_barrier(wg, wg, sem))?;
        ok(self.b.store(ctr, n, None, []))
    }

    /// Pair waves: rounds until every wave of the workgroup is at this s_barrier (or has ended), or
    /// with `end` until every one has ended (the last thing a wave does: a subgroup that returned
    /// would be missing from the others' rounds).
    ///
    /// Each half notes which s_barrier it is at and the round it joins there. A wave may arrive
    /// while others still look at the round before, so only arrivals of a round that is over
    /// count: every half sees the same ones, and all leave in the same round. (The note of
    /// s_barrier m is in one of two places by m mod 2, as those looking for m may still be reading
    /// when a faster wave arrives at m + 1.)
    pub fn pair_gather(&mut self, end: bool) -> R<()> {
        let (u, bt) = (self.t.u32, self.t.bool_);
        let (n0, mine) = self.pair_next()?;
        let (z, one) = (self.u(0), self.u(1));
        // (The words of the slot: s_barrier number and round by m mod 2, then the round ended in.)
        let k_done = self.u(6);
        let (m, k_m, k_r) = if end {
            (z, k_done, k_done)
        } else {
            let var = self.pair_bar.ok_or("pair waves without their barrier count")?;
            let m = e(self.b.load(u, None, var, None, []))?;
            let m = e(self.b.i_add(u, None, m, one))?;
            ok(self.b.store(var, m, None, []))?;
            let par = e(self.b.bitwise_and(u, None, m, one))?;
            let twice = e(self.b.shift_left_logical(u, None, par, one))?;
            let (k2, k3) = (self.u(2), self.u(3));
            (m, e(self.b.i_add(u, None, twice, k2))?, e(self.b.i_add(u, None, twice, k3))?)
        };
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let relaxed = self.u(0);
        let fence = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        let elected = e(self.b.group_non_uniform_elect(bt, None, sg))?;
        self.guarded(elected, &mut |tr| {
            let p = tr.pair_word(mine, k_r)?;
            ok(tr.b.atomic_store(p, wg, relaxed, n0))?;
            if !end {
                // (The round before the number: who sees the number sees its round.)
                ok(tr.b.memory_barrier(wg, fence))?;
                let p = tr.pair_word(mine, k_m)?;
                ok(tr.b.atomic_store(p, wg, relaxed, m))?;
            }
            Ok(())
        })?;
        // (Lane k of each subgroup looks at subgroup k: at most 32 of them, `pair_waves_refusal`.)
        let li = self.local_index.ok_or("pair waves without the local index")?;
        let k31 = self.u(31);
        let look = e(self.b.bitwise_and(u, None, li, k31))?;
        let threads: u32 = self.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let (halves, slot) = (self.u(threads / 32), self.u(PAIR_SLOT));
        let none = e(self.b.u_greater_than_equal(bt, None, look, halves))?;
        // (Those without one look at the first: no access past the slots.)
        let look = e(self.b.select(u, None, none, z, look))?;
        let at = e(self.b.i_mul(u, None, look, slot))?;
        let pre = self.current_label()?;
        let (hdr, body, cont, merge) = (self.b.id(), self.b.id(), self.b.id(), self.b.id());
        ok(self.b.branch(hdr))?;
        e(self.b.begin_block(Some(hdr)))?;
        let next = self.b.id();
        let n = e(self.b.phi(u, None, [(n0, pre), (next, cont)]))?;
        ok(self.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
        ok(self.b.branch(body))?;
        e(self.b.begin_block(Some(body)))?;
        self.pair_round(n)?;
        let p = self.pair_word(at, k_done)?;
        let done = e(self.b.atomic_load(u, None, p, wg, relaxed))?;
        let ended = e(self.b.i_not_equal(bt, None, done, z))?;
        let over = e(self.b.u_less_than_equal(bt, None, done, n))?;
        let mut here = e(self.b.logical_and(bt, None, ended, over))?;
        if !end {
            let p = self.pair_word(at, k_m)?;
            let theirs = e(self.b.atomic_load(u, None, p, wg, relaxed))?;
            ok(self.b.memory_barrier(wg, fence))?;
            let p = self.pair_word(at, k_r)?;
            let round = e(self.b.atomic_load(u, None, p, wg, relaxed))?;
            let same = e(self.b.i_equal(bt, None, theirs, m))?;
            let over = e(self.b.u_less_than_equal(bt, None, round, n))?;
            let arrived = e(self.b.logical_and(bt, None, same, over))?;
            here = e(self.b.logical_or(bt, None, here, arrived))?;
        }
        let here = e(self.b.logical_or(bt, None, here, none))?;
        let all = e(self.b.group_non_uniform_all(bt, None, sg, here))?;
        ok(self.b.branch(cont))?;
        e(self.b.begin_block(Some(cont)))?;
        e(self.b.i_add(u, Some(next), n, one))?;
        ok(self.b.branch_conditional(all, merge, hdr, []))?;
        e(self.b.begin_block(Some(merge)))?;
        Ok(())
    }

    /// Pair waves: a point both halves of the wave pass together, each seeing the other's
    /// workgroup-memory writes from before it (an exchange of nothing).
    pub fn pair_sync(&mut self) -> R<()> {
        let z = self.u(0);
        self.pair_xchg(z).map(|_| ())
    }

    /// Pair waves: `v` in wave lane `l` (0..63, the same in every invocation of the wave): each
    /// half reads its lane `l` mod 32, and the half that holds lane `l` gives its value.
    pub fn pair_read(&mut self, v: Word, l: Word) -> R<Word> {
        let u = self.t.u32;
        let k31 = self.u(31);
        let sl = e(self.b.bitwise_and(u, None, l, k31))?;
        let (own, _) = self.lane_fetch(v, sl)?;
        let other = self.pair_xchg(own)?;
        let k32 = self.u(32);
        let l_hi = e(self.b.u_greater_than_equal(self.t.bool_, None, l, k32))?;
        let upper = self.pair_upper()?;
        let here = e(self.b.logical_equal(self.t.bool_, None, l_hi, upper))?;
        e(self.b.select(u, None, here, own, other))
    }

    /// Pair waves: the wave's first lane with its bit set in the whole mask (lo, hi), and whether
    /// any is.
    pub fn pair_first(&mut self, lo: Word, hi: Word) -> R<(Word, Word)> {
        let (u, bt) = (self.t.u32, self.t.bool_);
        let z = self.u(0);
        let lo_any = e(self.b.i_not_equal(bt, None, lo, z))?;
        let hi_any = e(self.b.i_not_equal(bt, None, hi, z))?;
        let any = e(self.b.logical_or(bt, None, lo_any, hi_any))?;
        let l = self.glsl1(self.t.i32, spirv::GlslStd450Op::FindILsb, lo)?;
        let l = self.to_u(l)?;
        let h = self.glsl1(self.t.i32, spirv::GlslStd450Op::FindILsb, hi)?;
        let h = self.to_u(h)?;
        let k32 = self.u(32);
        let h = e(self.b.i_add(u, None, h, k32))?;
        let first = e(self.b.select(u, None, lo_any, l, h))?;
        let first = e(self.b.select(u, None, any, first, z))?;
        Ok((first, any))
    }

    /// Whether this invocation is the first of its subgroup with its lane
    /// active (EXEC): the one that adds an append's count ([`Appends`]). Its
    /// subgroup index is kept for `leader_read`.
    pub fn subgroup_leader(&mut self) -> R<Word> {
        let u = self.t.u32;
        let bt = self.t.bool_;
        let act = self.active()?;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformBallot);
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, act))?;
        let first = e(self.b.group_non_uniform_ballot_find_lsb(u, None, sg, ballot))?;
        let id = self.subgroup_lane()?;
        let me = e(self.b.i_equal(bt, None, id, first))?;
        let lead = e(self.b.logical_and(bt, None, act, me))?;
        // (None active: no leader; reads then take invocation 0's value.)
        let any = e(self.b.group_non_uniform_any(bt, None, sg, act))?;
        let z = self.u(0);
        let first = e(self.b.select(u, None, any, first, z))?;
        let Some(var) = self.leader else { return Err("append leader without its variable".into()) };
        ok(self.b.store(var, first, None, []))?;
        Ok(lead)
    }

    /// `v`'s value in the invocation `subgroup_leader` chose last: a lane
    /// read of an append's result ([`Appends`]).
    pub fn leader_read(&mut self, v: Word) -> R<Word> {
        let Some(var) = self.leader else { return Err("append result read without a leader".into()) };
        let id = e(self.b.load(self.t.u32, None, var, None, []))?;
        let (x, _) = self.lane_fetch(v, id)?;
        Ok(x)
    }
    pub fn get_scc(&mut self) -> R<Word> {
        e(self.b.load(self.t.bool_, None, self.scc, None, []))
    }
    pub fn set_scc(&mut self, v: Word) -> R<()> {
        ok(self.b.store(self.scc, v, None, []))
    }

    /// A vertex stage run as the API's vertex shader, whose lanes read their own values where the
    /// program asks for one of the wave's ([`vs_first_lane_own`]).
    pub(crate) fn vs_own_lane(&self) -> bool {
        self.spec.stage == Stage::Vertex && !self.spec.ngg_mesh && vs_first_lane_own()
    }

    /// `x` reduced by `op` over the subgroup's invocations present ([`WavePlan`]).
    pub(crate) fn subgroup_reduce(&mut self, op: crate::wavered::RedOp, x: Word) -> R<Word> {
        use crate::wavered::RedOp;
        // (A vertex stage: each lane a wave of its own, as its first-lane reads, `wave_read_first`.)
        if self.vs_own_lane() {
            return Ok(x);
        }
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let (u, i) = (self.t.u32, self.t.i32);
        let red = spirv::GroupOperation::Reduce;
        Ok(match op {
            RedOp::Or => e(self.b.group_non_uniform_bitwise_or(u, None, sg, red, x, None))?,
            RedOp::And => e(self.b.group_non_uniform_bitwise_and(u, None, sg, red, x, None))?,
            RedOp::Add => e(self.b.group_non_uniform_i_add(u, None, sg, red, x, None))?,
            RedOp::MaxU => e(self.b.group_non_uniform_u_max(u, None, sg, red, x, None))?,
            RedOp::MinU => e(self.b.group_non_uniform_u_min(u, None, sg, red, x, None))?,
            RedOp::MaxI | RedOp::MinI => {
                let xi = e(self.b.bitcast(i, None, x))?;
                let r = if op == RedOp::MaxI { e(self.b.group_non_uniform_s_max(i, None, sg, red, xi, None))? } else { e(self.b.group_non_uniform_s_min(i, None, sg, red, xi, None))? };
                e(self.b.bitcast(u, None, r))?
            }
        })
    }

    /// 32-bit value of an operand (SGPR, VGPR, inline constant, literal, special).
    pub fn operand(&mut self, ins: &Inst, op: u16) -> R<Word> {
        Ok(match op {
            0..=127 => self.sreg(op as u32)?,
            128..=192 => self.u((op - 128) as u32),
            193..=208 => self.u((-((op - 192) as i32)) as u32),
            240 => self.u(0.5f32.to_bits()),
            241 => self.u((-0.5f32).to_bits()),
            242 => self.u(1.0f32.to_bits()),
            243 => self.u((-1.0f32).to_bits()),
            244 => self.u(2.0f32.to_bits()),
            245 => self.u((-2.0f32).to_bits()),
            246 => self.u(4.0f32.to_bits()),
            247 => self.u((-4.0f32).to_bits()),
            248 => self.u(0x3E22_F983), // 1 / (2 * pi)
            crate::OP_VCCZ | crate::OP_EXECZ => {
                let r = if op == crate::OP_VCCZ { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
                let lo = self.sreg(r)?;
                let hi = if self.spec.wave64 { self.sreg(r + 1)? } else { self.u(0) };
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                self.bool_to_u(c)?
            }
            crate::OP_SCC => {
                let s = self.get_scc()?;
                self.bool_to_u(s)?
            }
            crate::OP_LITERAL => self.u(ins.lit.unwrap_or(0)),
            // (The apertures' 64-bit values have their base in the upper half: `alu::s64`.)
            235 | 237 => self.u(0),
            256..=511 => self.vreg((op - 256) as u32)?,
            // (The exiting-wave counter of a matched POPS wait: its compare reads as passed.)
            239 if self.pops_adds.contains(&ins.pc) => self.u(0),
            _ => {
                self.warn(format!("{:#x}: unsupported operand {}", ins.pc, crate::operand_name(op)));
                self.u(0)
            }
        })
    }

    pub fn to_f(&mut self, v: Word) -> R<Word> {
        self.bitcast_cached(self.t.f32, v)
    }
    pub fn to_u(&mut self, v: Word) -> R<Word> {
        self.bitcast_cached(self.t.u32, v)
    }
    /// A bitcast to f32 or u32; inside a lane guard the value it was made from when that is of
    /// the type asked for. (An i32's u32 was once given back as its float: an operand of a type
    /// its instruction does not take, invalid SPIR-V.)
    fn bitcast_cached(&mut self, ty: Word, v: Word) -> R<Word> {
        if self.lane_guard && self.vcache_here() {
            if let Some(&x) = self.bitcasts.get(&(ty, v)) {
                return Ok(x);
            }
            let from = self.type_in_block(v);
            let x = e(self.b.bitcast(ty, None, v))?;
            self.bitcasts.insert((ty, v), x);
            if let Some(from) = from {
                self.bitcasts.insert((from, x), v);
            }
            return Ok(x);
        }
        e(self.b.bitcast(ty, None, v))
    }
    /// The type of `v` when one of the last instructions of the block being emitted made it.
    fn type_in_block(&self, v: Word) -> Option<Word> {
        let (f, b) = self.b.selected_function().zip(self.b.selected_block())?;
        let made = self.b.module_ref().functions[f].blocks[b].instructions.iter().rev().take(64).find(|i| i.result_id == Some(v))?;
        made.result_type
    }
    pub fn to_i(&mut self, v: Word) -> R<Word> {
        e(self.b.bitcast(self.t.i32, None, v))
    }
    /// SPV_AMD_shader_trinary_minmax's instructions (`alu::native_med3`).
    pub fn trinary_set(&mut self) -> Word {
        if let Some(x) = self.trinary {
            return x;
        }
        self.b.extension("SPV_AMD_shader_trinary_minmax");
        let x = self.b.ext_inst_import("SPV_AMD_shader_trinary_minmax");
        self.trinary = Some(x);
        x
    }
    pub fn glsl1(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a)]))
    }
    pub fn glsl2(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c)]))
    }
    pub fn glsl3(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word, d: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c), Operand::IdRef(d)]))
    }
    pub fn bool_to_u(&mut self, c: Word) -> R<Word> {
        let one = self.u(1);
        let z = self.u(0);
        e(self.b.select(self.t.u32, None, c, one, z))
    }
    pub fn warn(&mut self, s: String) {
        if !self.warnings.contains(&s) {
            self.warnings.push(s);
        }
    }

    /// The per-invocation private array holding a stage's register spills
    /// through the lane-addressed LDS forms when the stage has no LDS
    /// (vertex, pixel; `mem::ds`), made at its first use.
    pub fn spill_var(&mut self) -> Word {
        if let Some(v) = self.spill {
            return v;
        }
        let n = self.u(SPILL_SLOTS);
        let arr = self.b.type_array(self.t.u32, n);
        let pt = self.b.type_pointer(None, StorageClass::Private, arr);
        let v = self.global_var(pt, StorageClass::Private);
        self.spill = Some(v);
        v
    }

    /// Per-lane scratch memory of the SCRATCH instructions (`mem::scratch`): a private array
    /// of [`SCRATCH_DWORDS`] dwords per invocation, and one more past them that accesses out
    /// of range go to. Made at its first use.
    pub fn scratch_var(&mut self) -> Word {
        if let Some(v) = self.scratch {
            return v;
        }
        let n = self.u(SCRATCH_DWORDS + 1);
        let arr = self.b.type_array(self.t.u32, n);
        let pt = self.b.type_pointer(None, StorageClass::Private, arr);
        let v = self.global_var(pt, StorageClass::Private);
        self.scratch = Some(v);
        v
    }

    /// Reads dword `idx` of the SGPR data buffer.
    pub fn sgpr_data(&mut self, idx: u32) -> R<Word> {
        if let (Some(pt), false) = (self.sgpr_ub, self.spec.batched) {
            // A command's own uniform buffer (no command base): constant
            // element and component.
            let z = self.u(0);
            let q = self.u(idx / 4);
            let r = self.u(idx % 4);
            let p = e(self.b.access_chain(pt, None, self.sgpr_data, [z, q, r]))?;
            return e(self.b.load(self.t.u32, None, p, self.data_access(), []));
        }
        let i = self.u(idx);
        let i = self.sgpr_index(i)?;
        self.sgpr_raw(i)
    }

    /// Reads dword `i` of the SGPR data binding itself (no command offset).
    pub fn sgpr_raw(&mut self, i: Word) -> R<Word> {
        let z = self.u(0);
        if let Some(pt) = self.sgpr_ub {
            let two = self.u(2);
            let three = self.u(3);
            let q = e(self.b.shift_right_logical(self.t.u32, None, i, two))?;
            let r = e(self.b.bitwise_and(self.t.u32, None, i, three))?;
            let p = e(self.b.access_chain(pt, None, self.sgpr_data, [z, q, r]))?;
            return e(self.b.load(self.t.u32, None, p, self.data_access(), []));
        }
        let p = e(self.b.access_chain(self.t.sb_u32, None, self.sgpr_data, [z, i]))?;
        e(self.b.load(self.t.u32, None, p, self.data_access(), []))
    }

    /// How SGPR data is read: Volatile while the address block's header is (`fresh_header`).
    fn data_access(&self) -> Option<spirv::MemoryAccess> {
        self.volatile_data.then_some(spirv::MemoryAccess::VOLATILE)
    }

    /// The SGPR data binding's index of dword `i` of the command's data:
    /// offset by the command's base with `Spec::sgpr_pc`.
    pub fn sgpr_index(&mut self, i: Word) -> R<Word> {
        if self.spec.sgpr_pc.is_none() && !self.spec.batched {
            return Ok(i);
        }
        let base = self.sgpr_base.ok_or("SGPR data read before its offset was loaded")?;
        e(self.b.i_add(self.t.u32, None, base, i))
    }

    /// The program's address (low, high dword) from the SGPR data.
    pub fn code_base(&mut self) -> R<(Word, Word)> {
        let i = self.code_base_at;
        Ok((self.sgpr_data(i)?, self.sgpr_data(i + 1)?))
    }

    /// Dword `k` of resource `r`'s info block (0 bias, 1 stride, 2 num_records).
    pub fn res_info(&mut self, r: usize, k: u32) -> R<Word> {
        let idx = self.res_info + RES_INFO_DWORDS * r as u32 + k;
        self.info_word(idx)
    }

    /// Dword `idx` of the SGPR data, a word about a resource. With [`info_once`] it is loaded at
    /// the program's start, once (at `info_at`, where the prologue has the data's offset), in
    /// programs short enough to read their header once too, and for [`INFO_ONCE_WORDS`] words at
    /// most: an access then finds its resource's words in registers. Loaded where the access is,
    /// each load is waited for before the access can go on, and the driver joins only the loads
    /// of one block and of the blocks it leads to: a store in a loop loaded four words an
    /// iteration.
    fn info_word(&mut self, idx: u32) -> R<Word> {
        let Some((f, block, at)) = self.info_at.filter(|_| info_once() && !self.fresh_header && !self.volatile_data) else {
            return self.sgpr_data(idx);
        };
        if self.b.selected_function() != Some(f) {
            return self.sgpr_data(idx);
        }
        if let Some(&v) = self.info_words.get(&idx) {
            return Ok(v);
        }
        if self.info_words.len() >= INFO_ONCE_WORDS {
            return self.sgpr_data(idx);
        }
        // (As `sgpr_data` reads it.)
        let (u, data, z, k) = (self.t.u32, self.sgpr_data, self.u(0), self.u(idx));
        let (two, three, q0, r0) = (self.u(2), self.u(3), self.u(idx / 4), self.u(idx % 4));
        let based = self.spec.sgpr_pc.is_some() || self.spec.batched;
        let base = if based { Some(self.sgpr_base.ok_or("SGPR data read before its offset was loaded")?) } else { None };
        let mut new = Vec::new();
        let mut ins = |b: &mut Builder, op: spirv::Op, ty: Word, ops: &[Word]| {
            let id = b.id();
            new.push(rspirv::dr::Instruction::new(op, Some(ty), Some(id), ops.iter().map(|&x| Operand::IdRef(x)).collect()));
            id
        };
        let i = match base {
            Some(base) => ins(&mut self.b, spirv::Op::IAdd, u, &[base, k]),
            None => k,
        };
        let ptr = match (self.sgpr_ub, base) {
            (Some(pt), None) => ins(&mut self.b, spirv::Op::AccessChain, pt, &[data, z, q0, r0]),
            (Some(pt), Some(_)) => {
                let q = ins(&mut self.b, spirv::Op::ShiftRightLogical, u, &[i, two]);
                let r = ins(&mut self.b, spirv::Op::BitwiseAnd, u, &[i, three]);
                ins(&mut self.b, spirv::Op::AccessChain, pt, &[data, z, q, r])
            }
            (None, _) => ins(&mut self.b, spirv::Op::AccessChain, self.t.sb_u32, &[data, z, i]),
        };
        let v = ins(&mut self.b, spirv::Op::Load, u, &[ptr]);
        let n = new.len();
        let list = &mut self.b.module_mut().functions[f].blocks.get_mut(block).ok_or("the prologue's block is gone")?.instructions;
        list.splice(at..at, new);
        self.info_at = Some((f, block, at + n));
        self.info_words.insert(idx, v);
        Ok(v)
    }

    /// Dword `k` of resource `r`'s address entry (`Spec::addresses`: 0, 1
    /// the address of its bound range, 2 the range's size in bytes).
    pub fn addr_info(&mut self, r: usize, k: u32) -> R<Word> {
        let idx = self.addr_info_at + ADDR_HEADER_DWORDS + ADDR_INFO_DWORDS * r as u32 + k;
        self.info_word(idx)
    }

    /// Dword `k` of the address block's header (0, 1: the zero page).
    pub fn addr_header(&mut self, k: u32) -> R<Word> {
        let idx = self.addr_info_at + k;
        if !self.fresh_header {
            return self.sgpr_data(idx);
        }
        self.volatile_data = true;
        let v = self.sgpr_data(idx);
        self.volatile_data = false;
        v
    }

    /// Creates a module-scope OpVariable (never inside the current block).
    pub fn global_var(&mut self, ptr_ty: Word, sc: StorageClass) -> Word {
        let id = self.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]);
        self.b.module_mut().types_global_values.push(inst);
        id
    }

    /// The run-time heap's directory and generation variables (`RUNTIME_SET` binding 0 and
    /// `RUNTIME_GEN_SET`), declared at the first run-time image or sampler.
    pub fn runtime_directory(&mut self) {
        if self.runtime_dir.is_some() {
            return;
        }
        let d = self.sb_var();
        self.b.decorate(d, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_SET)]);
        self.b.decorate(d, Decoration::Binding, [Operand::LiteralBit32(0)]);
        self.runtime_dir = Some(d);
        self.runtime_heaps |= 1;
        let g = self.sb_var();
        self.b.decorate(g, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_GEN_SET)]);
        self.b.decorate(g, Decoration::Binding, [Operand::LiteralBit32(RUNTIME_GEN_BINDING)]);
        self.runtime_gen = Some(g);
    }

    /// The run-time heap's array of samplers (`RUNTIME_SAMPLER_BINDING`), declared at first use.
    pub fn runtime_sampler_heap(&mut self) -> Word {
        if let Some(&v) = self.heap_vars.get(&RUNTIME_SAMPLER_CLASS) {
            return v;
        }
        self.runtime_directory();
        self.b.extension("SPV_EXT_descriptor_indexing");
        self.b.capability(Capability::ShaderNonUniform);
        self.b.capability(Capability::SampledImageArrayNonUniformIndexing);
        let n = self.u(RUNTIME_HEAP_LEN);
        let arr = self.b.type_array(self.sampler_ty, n);
        let pt = self.b.type_pointer(None, StorageClass::UniformConstant, arr);
        let v = self.global_var(pt, StorageClass::UniformConstant);
        self.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_SET)]);
        self.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(RUNTIME_SAMPLER_BINDING)]);
        self.heap_vars.insert(RUNTIME_SAMPLER_CLASS, v);
        self.runtime_heaps |= 1 << RUNTIME_SAMPLER_BINDING;
        v
    }

    /// The variable of sampler resource `i` for instructions with (`compare`)
    /// or without depth comparison, declared and bound at its first use.
    pub fn sampler_var(&mut self, i: usize, compare: bool) -> R<Word> {
        let known = if compare { self.compare_sampler_vars.get(&i) } else { self.samplers.get(&i) };
        if let Some(&v) = known {
            return Ok(v);
        }
        if !self.sampler_res.contains(&i) {
            return Err(format!("resource {i} is not a sampler"));
        }
        let pt = self.b.type_pointer(None, StorageClass::UniformConstant, self.sampler_ty);
        let v = self.global_var(pt, StorageClass::UniformConstant);
        let bnd = self.alloc_binding(if compare { BindingKind::CompareSampler(i) } else { BindingKind::Sampler(i) });
        self.decorate_binding(v, bnd);
        if compare {
            self.compare_sampler_vars.insert(i, v);
        } else {
            self.samplers.insert(i, v);
        }
        Ok(v)
    }

    fn alloc_binding(&mut self, kind: BindingKind) -> u32 {
        let n = self.spec.binding_base + self.next_binding;
        self.next_binding += 1;
        let mut b = Binding::new(n, kind);
        if let BindingKind::ImageArray(r) | BindingKind::CubeFacesArray(r) = kind {
            b.count = table_len(&self.plan, r, self.spec.learn);
        }
        self.bindings.push(b);
        n
    }

    fn decorate_binding(&mut self, var: Word, binding: u32) {
        self.b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
        self.b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }

    /// Uniform buffer `struct { uvec4 data[n]; }` variable holding `dwords`
    /// (`Spec::sgpr_ubo`; std140: 16-byte array stride). Its array and
    /// struct types are its own (layout decorations on shared types would
    /// reach other uses).
    fn sgpr_ubo_var(&mut self, dwords: u32) -> Word {
        let n = self.u(dwords.div_ceil(4).max(1));
        let arr = self.b.id();
        self.b.type_array_id(Some(arr), self.t.v4u, n);
        self.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);
        let st = self.b.id();
        self.b.type_struct_id(Some(st), [arr]);
        self.b.decorate(st, Decoration::Block, []);
        self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let pt = self.b.type_pointer(None, StorageClass::Uniform, st);
        self.global_var(pt, StorageClass::Uniform)
    }

    /// Storage buffer `struct { uint data[]; }` variable.
    fn sb_var(&mut self) -> Word {
        // rspirv deduplicates identical types: create and decorate the block type once.
        let st = match self.sb_struct {
            Some(s) => s,
            None => {
                let rta = self.b.type_runtime_array(self.t.u32);
                self.b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
                let st = self.b.type_struct([rta]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.sb_struct = Some(st);
                st
            }
        };
        let pt = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        self.global_var(pt, StorageClass::StorageBuffer)
    }

    /// Whether this program declares its reads read-only ([`scalar_reads`]): not a long program
    /// that reads the bases from its header where the others are handed them (RADV's split,
    /// `uses_pushed_bases`): there the addresses lie in scalar registers and more of them spill
    /// (R2's condition, 2026-12-23).
    fn scalar_reads_here(&self) -> bool {
        scalar_reads() && !(base_push().is_some() && !uses_pushed_bases(self))
    }

    /// The variable a scalar load reads buffer variable `var` through: with [`scalar_reads`] one of
    /// the same binding that is said not to be written. (A driver takes every buffer of a program
    /// that stores to any, be it our own watchdog's record, for written: RADV then makes vector
    /// loads of scalar ones, as behind pointers.)
    pub fn scalar_view(&mut self, var: Word) -> Word {
        if !self.scalar_reads_here() {
            return var;
        }
        if let Some(&v) = self.buffer_views.get(&(var, SCALAR_VIEW)) {
            return v;
        }
        let Some(&binding) = self.buffer_binding.get(&var) else { return var };
        let v = self.sb_var();
        self.decorate_binding(v, binding);
        self.b.decorate(v, Decoration::Aliased, []);
        self.b.decorate(v, Decoration::NonWritable, []);
        self.buffer_views.insert((var, SCALAR_VIEW), v);
        v
    }

    /// A pointer to the `ty` at device address `at`, to be read through only. With
    /// [`scalar_reads`] it is the member of a block decorated NonWritable.
    pub fn read_ptr(&mut self, ty: Word, at: Word) -> R<Word> {
        let sc = StorageClass::PhysicalStorageBuffer;
        if !self.scalar_reads_here() {
            let pt = self.b.type_pointer(None, sc, ty);
            return e(self.b.convert_u_to_ptr(pt, None, at));
        }
        let (block, member) = match self.read_blocks.get(&ty) {
            Some(&t) => t,
            None => {
                // (An id of its own: a struct of the same member elsewhere is another type.)
                let id = self.b.id();
                let st = self.b.type_struct_id(Some(id), [ty]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.b.member_decorate(st, 0, Decoration::NonWritable, []);
                let t = (self.b.type_pointer(None, sc, st), self.b.type_pointer(None, sc, ty));
                self.read_blocks.insert(ty, t);
                t
            }
        };
        let p = e(self.b.convert_u_to_ptr(block, None, at))?;
        let zero = self.u(0);
        e(self.b.access_chain(member, None, p, [zero]))
    }

    /// A pointer to the `ty` at device address `at` for a guest access: [`T::read_ptr`] in a scalar
    /// load.
    pub fn guest_access_ptr(&mut self, ty: Word, at: Word) -> R<Word> {
        if self.scalar_load {
            return self.read_ptr(ty, at);
        }
        let pt = self.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
        e(self.b.convert_u_to_ptr(pt, None, at))
    }

    /// `struct { uvecN data[]; }` view (N = 2 or 4; `U64_VIEW`: of u64) of the binding of raw
    /// buffer variable `var`, for aligned 8/16-byte accesses.
    pub fn vec_view(&mut self, var: Word, n: u32) -> Option<Word> {
        if let Some(&v) = self.buffer_views.get(&(var, n)) {
            return Some(v);
        }
        let binding = *self.buffer_binding.get(&var)?;
        let st = match self.view_structs.get(&n) {
            Some(&s) => s,
            None => {
                let vt = match n {
                    U64_VIEW => self.t.u64,
                    2 => self.t.v2u,
                    _ => self.t.v4u,
                };
                let words = if n == U64_VIEW { 2 } else { n };
                let rta = self.b.type_runtime_array(vt);
                self.b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4 * words)]);
                let st = self.b.type_struct([rta]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.view_structs.insert(n, st);
                st
            }
        };
        let pt = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        let v = self.global_var(pt, StorageClass::StorageBuffer);
        self.decorate_binding(v, binding);
        self.b.decorate(v, Decoration::Aliased, []);
        self.buffer_views.insert((var, n), v);
        Some(v)
    }

    /// This invocation's index in its subgroup (for cross-lane operations).
    pub fn subgroup_lane(&mut self) -> R<Word> {
        self.b.capability(Capability::GroupNonUniform);
        let var = match self.sg_lane_var {
            Some(v) => v,
            None => {
                let v = self.input(self.t.u32, Some(BuiltIn::SubgroupLocalInvocationId), None);
                if self.spec.stage == Stage::Fragment {
                    self.b.decorate(v, Decoration::Flat, []);
                }
                self.sg_lane_var = Some(v);
                v
            }
        };
        e(self.b.load(self.t.u32, None, var, None, []))
    }

    /// The subgroup's size (`SubgroupSize`; for cross-lane operations whose exactness depends on
    /// whether the subgroup holds the whole wave).
    pub fn subgroup_size(&mut self) -> R<Word> {
        self.b.capability(Capability::GroupNonUniform);
        let var = match self.sg_size_var {
            Some(v) => v,
            None => {
                let v = self.input(self.t.u32, Some(BuiltIn::SubgroupSize), None);
                if self.spec.stage == Stage::Fragment {
                    self.b.decorate(v, Decoration::Flat, []);
                }
                self.sg_size_var = Some(v);
                v
            }
        };
        e(self.b.load(self.t.u32, None, var, None, []))
    }

    /// The subgroup index of hardware lane `l` of a wave64 program's wave: lane `l` itself where
    /// the subgroup holds the wave (64 lanes: exact), else lane `l` mod 32 of this invocation's
    /// 32-lane subgroup (the other half's lanes are not reachable there).
    pub fn wave64_lane(&mut self, l: Word) -> R<Word> {
        let u = self.t.u32;
        let n = self.subgroup_size()?;
        let one = self.u(1);
        let k = e(self.b.i_sub(u, None, n, one))?;
        let k63 = self.u(63);
        let k = e(self.b.bitwise_and(u, None, k, k63))?;
        e(self.b.bitwise_and(u, None, l, k))
    }

    /// Hardware lane index of this invocation within its wave.
    pub fn lane(&mut self) -> R<Word> {
        match self.lane_id {
            Some(l) => Ok(l),
            None => self.subgroup_lane(),
        }
    }

    /// Value of `v` in subgroup lane `src` (subgroup shuffle).
    /// Value of `v` in subgroup lane `src` and whether that invocation is
    /// executing here. Invocations that diverged away read as 0 (shuffles
    /// from them are undefined), like hardware lanes outside EXEC under
    /// whole-wave mode.
    pub fn lane_fetch(&mut self, v: Word, src: Word) -> R<(Word, Word)> {
        // (Pair waves: a subgroup holds half a wave; callers pass a lane of their own half, as
        // its index in the wave or the subgroup. The other half's lanes: `pair_read`.)
        let src = if self.pair {
            let k31 = self.u(31);
            e(self.b.bitwise_and(self.t.u32, None, src, k31))?
        } else {
            src
        };
        self.b.capability(Capability::GroupNonUniformShuffle);
        self.b.capability(Capability::GroupNonUniformBallot);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let ballot = self.present_ballot()?;
        let live = e(self.b.group_non_uniform_ballot_bit_extract(self.t.bool_, None, sg, ballot, src))?;
        let x = e(self.b.group_non_uniform_shuffle(self.t.u32, None, sg, v, src))?;
        let z = self.u(0);
        let x = e(self.b.select(self.t.u32, None, live, x, z))?;
        Ok((x, live))
    }

    /// The subgroup ballot of the invocations present (`true`): once a block with
    /// `DS_LANE_FAST=actmask` (the same invocations run all of a block), else each time.
    fn present_ballot(&mut self) -> R<Word> {
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let here = self.b.selected_function().zip(self.b.selected_block());
        let fast = lane_fast("actmask");
        if fast {
            if let (Some((at, w)), Some(h)) = (self.present, here) {
                if at == h {
                    return Ok(w);
                }
            }
        }
        let t = self.bool_c(true);
        let w = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, t))?;
        if fast {
            self.present = here.map(|h| (h, w));
        }
        Ok(w)
    }

    /// Value of `v` in the subgroup's first invocation whose bit of the lane mask (lo, hi) is
    /// set ([`T::first_lane_reads`]); the invocation's own value where none has it.
    pub fn first_masked_read(&mut self, v: Word, lo: Word, hi: Word) -> R<Word> {
        if self.pair {
            // (The mask is the wave's: its first lane, in whichever half.)
            let (first, any) = self.pair_first(lo, hi)?;
            let x = self.pair_read(v, first)?;
            return e(self.b.select(self.t.u32, None, any, x, v));
        }
        self.b.capability(Capability::GroupNonUniformBallot);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let bit = self.mask_bit(lo, hi)?;
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, bit))?;
        let idx = e(self.b.group_non_uniform_ballot_find_lsb(self.t.u32, None, sg, ballot))?;
        let any = e(self.b.group_non_uniform_any(self.t.bool_, None, sg, bit))?;
        self.b.capability(Capability::GroupNonUniformVote);
        let (x, _) = self.lane_fetch(v, idx)?;
        e(self.b.select(self.t.u32, None, any, x, v))
    }

    /// Lane fetch that also requires the source lane's EXEC bit.
    pub fn lane_fetch_active(&mut self, v: Word, src: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let src = if self.pair {
            let k31 = self.u(31);
            e(self.b.bitwise_and(u, None, src, k31))?
        } else {
            src
        };
        if self.sg_waves && self.known_active.contains(&self.cur_pc) {
            // (Every lane of the wave is here and on; the callers' lanes are within it.)
            self.b.capability(Capability::GroupNonUniformShuffle);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let x = e(self.b.group_non_uniform_shuffle(u, None, sg, v, src))?;
            return Ok((x, self.bool_c(true)));
        }
        let (x, live) = self.lane_fetch(v, src)?;
        let act = self.active()?;
        let one = self.u(1);
        let z = self.u(0);
        let exb = e(self.b.select(u, None, act, one, z))?;
        let sex = if lane_fast("actmask") {
            // (The source's presence is `live` already: an absent one reads 0 either way.)
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let s = e(self.b.group_non_uniform_shuffle(u, None, sg, exb, src))?;
            e(self.b.select(u, None, live, s, z))?
        } else {
            self.lane_fetch(exb, src)?.0
        };
        let act = e(self.b.i_not_equal(self.t.bool_, None, sex, z))?;
        let ok_ = e(self.b.logical_and(self.t.bool_, None, live, act))?;
        let x = e(self.b.select(u, None, ok_, x, z))?;
        Ok((x, ok_))
    }

    /// Value of `v` in hardware lane `lane` of this invocation's wave. Wave32
    /// waves are subgroups. Wave64 compute code in uniform blocks (see
    /// [`crate::uniform`]) exchanges values through workgroup memory between
    /// barriers; elsewhere wave64 reads stay within the 32-lane subgroup
    /// (reported).
    pub fn wave_read(&mut self, ins: &Inst, v: Word, lane: Word) -> R<Word> {
        let u = self.t.u32;
        // (Diagnosis, `DS_BARRIER_DIAG=read`: within the subgroup, inexact.)
        let exchange = !self.sg_waves && !self.wave_sg && self.spec.wave64 && self.spec.stage == Stage::Compute && self.uniformity.is_uniform(ins.pc) && self.local_index.is_some() && !barrier_diag(Why::Read);
        if exchange {
            self.lds_state = 0;
        }
        if !exchange {
            if self.spec.wave64 && !self.sg_waves {
                // (Exact in subgroups of 64: `wave_sg` asks for them.)
                if !self.wave_sg {
                    self.warn(format!("{:#x}: wave64 lane read within the 32-lane subgroup", ins.pc));
                }
                let l = self.wave64_lane(lane)?;
                return Ok(self.lane_fetch(v, l)?.0);
            }
            // (Subgroup waves: lanes past the subgroup are absent, read 0.)
            let k = self.u(if self.sg_waves { 63 } else { 31 });
            let l = e(self.b.bitwise_and(u, None, lane, k))?;
            if self.pair {
                return self.pair_read(v, l);
            }
            return Ok(self.lane_fetch(v, l)?.0);
        }
        let li = self.local_index.unwrap();
        // (`DS_LANE_FAST=xchg`: a v_readlane right after one of the same VGPR, in the same block,
        // reads the slot that one filled: the VGPR has not changed, no exchange came between.)
        let here = self.b.selected_function().zip(self.b.selected_block());
        let src_vgpr = (ins.base_name() == Some("v_readlane_b32") && ins.src(0) >= crate::OP_VGPR0).then(|| (ins.src(0) - crate::OP_VGPR0) as u32);
        let fast = lane_fast("xchg");
        if fast {
            if let (Some((next, vg, at, off)), Some(sv), Some(h)) = (self.last_xchg, src_vgpr, here) {
                if next == ins.pc && vg == sv && at == h {
                    self.last_xchg = Some((ins.pc + 4 * ins.len as u32, sv, h, off));
                    let xchg = self.xchg.ok_or("lane exchange reuse without its array")?;
                    let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
                    let m = self.u(!63);
                    let base = e(self.b.bitwise_and(u, None, li, m))?;
                    let k63 = self.u(63);
                    let l = e(self.b.bitwise_and(u, None, lane, k63))?;
                    let idx = e(self.b.i_add(u, None, base, l))?;
                    let idx = e(self.b.i_add(u, None, off, idx))?;
                    let src = e(self.b.access_chain(p_wg, None, xchg, [idx]))?;
                    return e(self.b.load(u, None, src, None, []));
                }
            }
        }
        let xchg = match self.xchg {
            Some(x) => x,
            None => {
                // Two slots (`xchg_slot`).
                let len = self.u(2 * self.xchg_len());
                let arr = self.b.type_array(u, len);
                let pt = self.b.type_pointer(None, StorageClass::Workgroup, arr);
                let x = self.global_var(pt, StorageClass::Workgroup);
                self.xchg = Some(x);
                x
            }
        };
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        // (The scope constant made first, as before: the module's constants keep their order.)
        let _wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        let n = self.xchg_len();
        let off = self.xchg_slot(n)?;
        if off.is_none() {
            self.barrier(Why::Read, sem)?;
        }
        let off = match off {
            Some(o) => o,
            None => self.u(0),
        };
        self.last_xchg = match (fast, src_vgpr, here) {
            (true, Some(sv), Some(h)) => Some((ins.pc + 4 * ins.len as u32, sv, h, off)),
            _ => None,
        };
        let at = e(self.b.i_add(u, None, off, li))?;
        let mine = e(self.b.access_chain(p_wg, None, xchg, [at]))?;
        ok(self.b.store(mine, v, None, []))?;
        self.barrier(Why::Read, sem)?;
        let m = self.u(!63);
        let base = e(self.b.bitwise_and(u, None, li, m))?;
        let k63 = self.u(63);
        let l = e(self.b.bitwise_and(u, None, lane, k63))?;
        let idx = e(self.b.i_add(u, None, base, l))?;
        let idx = e(self.b.i_add(u, None, off, idx))?;
        let src = e(self.b.access_chain(p_wg, None, xchg, [idx]))?;
        e(self.b.load(u, None, src, None, []))
    }

    /// Entries of one slot of `xchg`: the workgroup's invocations, at least a wave.
    pub fn host_threads(&self) -> u32 {
        let n = self.spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>();
        if self.whole_wave { n.next_multiple_of(if self.spec.wave64 { 64 } else { 32 }) } else { n }
    }

    fn xchg_len(&self) -> u32 {
        self.host_threads().max(64)
    }

    /// The offset (`len` entries a slot) of the slot this wave64 exchange uses, toggling the
    /// counter; None without a counter (the exchange then keeps its leading barrier). Two slots
    /// make the barrier before an exchange's stores unnecessary: a slot is written again two
    /// exchanges later, after the next exchange's barrier, which every invocation reaches only
    /// once it has read this one (exchanges are in uniform blocks: every invocation runs the
    /// same ones in the same order).
    fn xchg_slot(&mut self, len: u32) -> R<Option<Word>> {
        let Some(ctr) = self.xchg_ctr else { return Ok(None) };
        if std::env::var("DS_XCHG_SLOTS").ok().as_deref() == Some("0") {
            return Ok(None);
        }
        let u = self.t.u32;
        let k = e(self.b.load(u, None, ctr, None, []))?;
        let one = self.u(1);
        let kn = e(self.b.bitwise_xor(u, None, k, one))?;
        ok(self.b.store(ctr, kn, None, []))?;
        let l = self.u(len);
        Ok(Some(e(self.b.i_mul(u, None, k, l))?))
    }

    /// v_readfirstlane: the value of `v` in the first active lane of this
    /// invocation's wave (lane 0 when EXEC is empty), the same in every lane.
    /// Exact within a subgroup; wave64 compute code in uniform blocks
    /// combines the two 32-lane halves through workgroup memory; elsewhere a
    /// wave64 read stays within the 32-lane subgroup (reported).
    pub fn wave_read_first(&mut self, ins: &Inst, v: Word) -> R<Word> {
        // A vertex stage run as a Vulkan vertex shader: the lane's own value. Its subgroups are the
        // driver's packing, not the console's waves: one may hold vertices of two instances or
        // parts where the title's packing made the value uniform per wave (a table slot read from
        // per-vertex data), and the second's lanes took the first's slot: a title's players lost
        // body parts or vanished (with it 3 launches of 3 whole, without 0 of 2, 2026-12-23). (A
        // mesh stage's workgroup is the console's wave: exact as it is.) Counted
        // (`VS_OWN_LANE_SITES`) and named per site; `DS_VS_FIRST_LANE=subgroup`: as before.
        if self.vs_own_lane() {
            VS_OWN_LANE_SITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // (Named per site, program and pc in its translation's warnings: a title that reads
            // a first lane to share a value it computed differently per lane would read its own.)
            self.warn(format!("{:#x}: vertex-stage first-lane read: the lane's own value", ins.pc));
            return Ok(v);
        }
        let u = self.t.u32;
        let bt = self.t.bool_;
        self.b.capability(Capability::GroupNonUniformBallot);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let one = self.u(1);
        let z = self.u(0);
        let act = self.active()?;
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, act))?;
        if self.pair {
            // Pair waves: the wave's first active lane, from the whole EXEC.
            let lo = self.sreg(crate::OP_EXEC_LO as u32)?;
            let hi = self.sreg(crate::OP_EXEC_HI as u32)?;
            let (first, _) = self.pair_first(lo, hi)?;
            return self.pair_read(v, first);
        }
        if self.sg_waves {
            // Subgroup waves: the subgroup's first active invocation.
            self.b.capability(Capability::GroupNonUniformVote);
            let any = e(self.b.group_non_uniform_any(bt, None, sg, act))?;
            let lsb = e(self.b.group_non_uniform_ballot_find_lsb(u, None, sg, ballot))?;
            let first = e(self.b.select(u, None, any, lsb, z))?;
            return Ok(self.lane_fetch(v, first)?.0);
        }
        let bits = e(self.b.composite_extract(u, None, ballot, [0]))?;
        let lsb = self.glsl1(self.t.i32, spirv::GlslStd450Op::FindILsb, bits)?;
        let lsb = self.to_u(lsb)?;
        let (any, lsb) = if self.spec.wave64 {
            // A wave64 program: the subgroup's first active lane of the two halves (the
            // second's bits are 0 in a subgroup of 32; in one of 64 the read is exact).
            let hi = e(self.b.composite_extract(u, None, ballot, [1]))?;
            let both = e(self.b.bitwise_or(u, None, bits, hi))?;
            let any = e(self.b.i_not_equal(bt, None, both, z))?;
            let lo_any = e(self.b.i_not_equal(bt, None, bits, z))?;
            let hlsb = self.glsl1(self.t.i32, spirv::GlslStd450Op::FindILsb, hi)?;
            let hlsb = self.to_u(hlsb)?;
            let k32 = self.u(32);
            let hlsb = e(self.b.i_add(u, None, hlsb, k32))?;
            (any, e(self.b.select(u, None, lo_any, lsb, hlsb))?)
        } else {
            (e(self.b.i_not_equal(bt, None, bits, z))?, lsb)
        };
        let first = e(self.b.select(u, None, any, lsb, z))?;
        let (val, _) = self.lane_fetch(v, first)?;
        let threads = self.host_threads();
        let compute = self.spec.stage == Stage::Compute;
        if !self.spec.wave64 || (compute && threads <= 32) {
            return Ok(val);
        }
        // (Subgroups of 64: the first lane's read above is exact.)
        if !(compute && self.uniformity.is_uniform(ins.pc) && self.local_index.is_some()) || self.wave_sg {
            if !self.wave_sg {
                self.warn(format!("{:#x}: wave64 first-lane read within the 32-lane subgroup", ins.pc));
            }
            return Ok(val);
        }
        if barrier_diag(Why::ReadFirst) {
            // (Diagnosis, `DS_BARRIER_DIAG=readfirst`: the subgroup's first active lane, inexact.)
            return Ok(val);
        }
        // Each lane publishes its half's candidate and whether that half has
        // an active lane; the wave takes the lower half's unless it has none.
        self.lds_state = 0;
        let li = self.local_index.unwrap();
        let n = threads.next_multiple_of(64);
        let xf = match self.xchg_first {
            Some(x) => x,
            None => {
                // Two slots of 2n (`xchg_slot`).
                let len = self.u(4 * n);
                let arr = self.b.type_array(u, len);
                let pt = self.b.type_pointer(None, StorageClass::Workgroup, arr);
                let x = self.global_var(pt, StorageClass::Workgroup);
                self.xchg_first = Some(x);
                x
            }
        };
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        let _wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        let kn = self.u(n);
        let off = self.xchg_slot(2 * n)?;
        if off.is_none() {
            self.barrier(Why::ReadFirst, sem)?;
        }
        let off = off.unwrap_or(z);
        let li = e(self.b.i_add(u, None, off, li))?;
        let p = e(self.b.access_chain(p_wg, None, xf, [li]))?;
        ok(self.b.store(p, val, None, []))?;
        let anyu = e(self.b.select(u, None, any, one, z))?;
        let i = e(self.b.i_add(u, None, kn, li))?;
        let p = e(self.b.access_chain(p_wg, None, xf, [i]))?;
        ok(self.b.store(p, anyu, None, []))?;
        self.barrier(Why::ReadFirst, sem)?;
        let m = self.u(!63);
        let li0 = self.local_index.unwrap();
        let base = e(self.b.bitwise_and(u, None, li0, m))?;
        let k32 = self.u(32);
        let upper = e(self.b.i_add(u, None, base, k32))?;
        // (Lanes past the end of a partial last wave: tested on the unshifted index below.)
        let upper_raw = upper;
        let base = e(self.b.i_add(u, None, off, base))?;
        let upper = e(self.b.i_add(u, None, off, upper))?;
        let load = |tr: &mut Self, idx: Word| -> R<Word> {
            let p = e(tr.b.access_chain(p_wg, None, xf, [idx]))?;
            e(tr.b.load(u, None, p, None, []))
        };
        let lower_val = load(self, base)?;
        let upper_val = load(self, upper)?;
        let i = e(self.b.i_add(u, None, kn, base))?;
        let lower_any = load(self, i)?;
        let i = e(self.b.i_add(u, None, kn, upper))?;
        let upper_any = load(self, i)?;
        // Lanes past the end of a partial last wave do not exist.
        let kt = self.u(threads);
        let exists = e(self.b.u_less_than(bt, None, upper_raw, kt))?;
        let lower_none = e(self.b.i_equal(bt, None, lower_any, z))?;
        let upper_some = e(self.b.i_not_equal(bt, None, upper_any, z))?;
        let use_upper = e(self.b.logical_and(bt, None, lower_none, upper_some))?;
        let use_upper = e(self.b.logical_and(bt, None, use_upper, exists))?;
        e(self.b.select(u, None, use_upper, upper_val, lower_val))
    }

    fn input(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        let pt = self.b.type_pointer(None, StorageClass::Input, ty);
        let v = self.global_var(pt, StorageClass::Input);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
            if l < 32 {
                self.in_locs |= 1 << l;
            }
        }
        self.interface.push(v);
        v
    }

    fn output(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        let pt = self.b.type_pointer(None, StorageClass::Output, ty);
        let v = self.global_var(pt, StorageClass::Output);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
        }
        self.interface.push(v);
        v
    }

    /// A colour output at `location` with blend source `index` (`Decoration::Index`, dual-source
    /// blending).
    fn output_indexed(&mut self, ty: Word, location: u32, index: u32) -> Word {
        let v = self.output(ty, None, Some(location));
        self.b.decorate(v, Decoration::Index, [Operand::LiteralBit32(index)]);
        v
    }

    /// Data VGPR of a store; a compute probe replaces it (see `Spec::probe`).
    pub fn store_vreg(&mut self, idx: u32) -> R<Word> {
        match (self.spec.stage, self.probe_var) {
            (Stage::Compute, Some(pv)) => e(self.b.load(self.t.u32, None, pv, None, [])),
            _ => self.vreg(idx),
        }
    }

    /// Workgroup barrier ordering workgroup memory (uniform blocks only), for `why`.
    pub fn workgroup_barrier(&mut self, why: Why) -> R<()> {
        let _wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | self.lds_semantics()).bits());
        self.barrier(why, sem)?;
        self.lds_state = 0;
        Ok(())
    }

    /// Every workgroup barrier of a translation, with its memory semantics: counted by why
    /// (`DS_BARRIER_CENSUS`). Diagnosis only, inexact: `DS_BARRIER_DIAG=<why>[,...]` drops the
    /// cross-subgroup part of that kind, the upper bound of what an exact analysis could save
    /// for it: LDS ordering (and init, s_barrier) gets subgroup barriers, each 32-lane half
    /// ordered within itself; votes, ballots and lane reads are decided within the subgroup
    /// (`wave_any`, `wave_ballot`, `wave_read`, `wave_read_first`).
    pub fn barrier(&mut self, why: Why, sem: Word) -> R<()> {
        self.barriers[why as usize] += 1;
        if self.pair && why != Why::Init {
            // (Its waves take their own branches: a barrier of theirs alone would meet the others' rounds.)
            return if why == Why::SBarrier { self.pair_gather(false) } else { Err("a lockstep barrier in pair waves".into()) };
        }
        // (`crate::subvote` keeps barriers out of the regions subgroups decide for themselves:
        // one there would be reached by some subgroups only.)
        if !self.subvotes.is_empty() {
            let pc = self.cur_pc;
            if self.sub_regions.iter().any(|&(lo, hi)| lo < pc && pc < hi) {
                return Err(format!("{pc:#x}: workgroup barrier in a region subgroups decide for themselves").into());
            }
        }
        // (Votes, ballots and lane reads diagnosed so decide within the subgroup instead, as
        // their callers do: with a subgroup barrier their workgroup slots would race.)
        let scope = if self.native_wave && !self.native_group && why == Why::SBarrier || barrier_diag(why) && matches!(why, Why::Lds | Why::Init | Why::SBarrier) { spirv::Scope::Subgroup } else { spirv::Scope::Workgroup };
        let sc = self.u(scope as u32);
        ok(self.b.control_barrier(sc, sc, sem))
    }

    /// The memory the LDS is in, as barrier semantics: workgroup memory, or device memory too
    /// (`Spec::lds_device`).
    pub fn lds_semantics(&self) -> spirv::MemorySemantics {
        if self.lds_dev.is_some() {
            spirv::MemorySemantics::WORKGROUP_MEMORY | spirv::MemorySemantics::UNIFORM_MEMORY
        } else {
            spirv::MemorySemantics::WORKGROUP_MEMORY
        }
    }

    /// A pointer to LDS dword `i` (a dword index): in the workgroup array, or in this
    /// workgroup's slice of device memory (`Spec::lds_device`).
    pub fn lds_ptr(&mut self, i: Word) -> R<Word> {
        let lds = self.lds.ok_or("no LDS")?;
        match self.lds_dev {
            Some(d) => {
                let u = self.t.u32;
                let k = e(self.b.i_add(u, None, d.base, i))?;
                let z = self.u(0);
                e(self.b.access_chain(self.t.sb_u32, None, lds, [z, k]))
            }
            None => {
                let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, self.t.u32);
                e(self.b.access_chain(p_wg, None, lds, [i]))
            }
        }
    }

    /// A memory barrier (no execution barrier) on workgroup memory, at subgroup scope for a
    /// wave32 and workgroup scope for a wave64 (`lds_order` in divergent code).
    pub fn lds_memory_barrier(&mut self) -> R<()> {
        let scope = if self.spec.wave64 { spirv::Scope::Workgroup } else { spirv::Scope::Subgroup };
        let sc = self.u(scope as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | self.lds_semantics()).bits());
        self.lds_fences += 1;
        ok(self.b.memory_barrier(sc, sem))
    }

    /// Orders an LDS access after other lanes' earlier accesses, as lockstep
    /// hardware lanes are: a barrier before a read that follows writes, or a
    /// write that follows any access, since the last barrier.
    pub fn lds_order(&mut self, pc: u32, write: bool) -> R<()> {
        if self.spec.stage != Stage::Compute {
            return Ok(());
        }
        if self.sg_waves || self.native_wave {
            // Each wave one subgroup, its branches its own: the order its lanes keep is the
            // subgroup's. Between waves only the program's s_barrier orders, as on the hardware.
            if if write { self.lds_state != 0 } else { self.lds_state & 2 != 0 } {
                self.lds_fences += 1;
                if self.pair {
                    // (Pair waves: the wave's other half too, as its lanes keep the order.)
                    self.pair_sync()?;
                } else {
                    let sc = self.u(spirv::Scope::Subgroup as u32);
                    let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | self.lds_semantics()).bits());
                    ok(self.b.control_barrier(sc, sc, sem))?;
                }
                self.lds_state = 0;
            }
            self.lds_state |= if write { 2 } else { 1 };
            return Ok(());
        }
        if !self.uniformity.is_uniform(pc) {
            // Lanes of a hardware wave run in lockstep: once a lane's LDS write completes
            // (s_waitcnt lgkmcnt), the wave's later LDS accesses see it. Divergent code can hold
            // no execution barrier, so a memory barrier orders this invocation's accesses and
            // makes the writes of the lanes running with it visible: the subgroup's for a wave32
            // (a subgroup holds the wave), the workgroup's for a wave64 (its halves may be two).
            let need = if write { self.lds_state != 0 } else { self.lds_state & 2 != 0 };
            if need {
                self.lds_memory_barrier()?;
                self.lds_state = 0;
            }
            self.lds_state |= if write { 2 } else { 1 };
            return Ok(());
        }
        // `DS_LDS_BARRIERS=1` (diagnosis): a barrier before every LDS access, whatever came before.
        static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let all = *ALL.get_or_init(|| std::env::var("DS_LDS_BARRIERS").ok().as_deref() == Some("1"));
        let need = all || if write { self.lds_state != 0 } else { self.lds_state & 2 != 0 };
        if need {
            self.workgroup_barrier(Why::Lds)?;
        }
        self.lds_state |= if write { 2 } else { 1 };
        Ok(())
    }

    /// `guarded` for an LDS atomic. The hardware serves a wave's lanes in lane order, and
    /// programs rely on the values that come back (`returns`): the old counts rank a radix
    /// sort's keys, whose order among equal digits the later passes keep. A wave64 runs as two
    /// subgroups of 32 that would reach the memory in either order, so where every lane arrives
    /// the lower half goes first and a barrier holds the upper one back. Divergent code can hold
    /// no barrier: there the halves stay unordered.
    pub fn in_lane_order(&mut self, pc: u32, returns: bool, act: Word, f: &mut dyn FnMut(&mut T) -> R<()>) -> R<()> {
        let threads = self.host_threads();
        if self.pair && returns {
            // Pair waves: the lower half first, then (after the pair passes, so its atomics are
            // done) the upper. Both halves are here: their branches are the wave's.
            let b = self.t.bool_;
            let upper = self.pair_upper()?;
            let lower = e(self.b.logical_not(b, None, upper))?;
            let first = e(self.b.logical_and(b, None, act, lower))?;
            self.guarded(first, f)?;
            self.pair_sync()?;
            let second = e(self.b.logical_and(b, None, act, upper))?;
            self.guarded(second, f)?;
            self.lds_state |= 2;
            return Ok(());
        }
        let halves = returns && self.spec.stage == Stage::Compute && self.spec.wave64 && !self.sg_waves && !self.native_wave && threads > 32;
        if !halves || !self.uniformity.is_uniform(pc) {
            return self.guarded(act, f);
        }
        let b = self.t.bool_;
        let lane = self.lane()?;
        let k32 = self.u(32);
        let lower = e(self.b.u_less_than(b, None, lane, k32))?;
        let upper = e(self.b.logical_not(b, None, lower))?;
        let first = e(self.b.logical_and(b, None, act, lower))?;
        self.guarded(first, f)?;
        self.workgroup_barrier(Why::Lds)?;
        let second = e(self.b.logical_and(b, None, act, upper))?;
        self.guarded(second, f)?;
        self.lds_state |= 2;
        Ok(())
    }

    /// The vote slot after `k` (0, 1, 2 in turn: the counter starts at 0 and only these step it).
    fn ring_next(&mut self, k: Word) -> R<Word> {
        let u = self.t.u32;
        let one = self.u(1);
        let kn = e(self.b.i_add(u, None, k, one))?;
        if lane_fast("ring") {
            let two = self.u(2);
            let z = self.u(0);
            let wrap = e(self.b.i_equal(self.t.bool_, None, k, two))?;
            return e(self.b.select(u, None, wrap, z, kn));
        }
        let three = self.u(3);
        e(self.b.u_mod(u, None, kn, three))
    }

    /// The vote slot before `k` ((k + 2) mod 3).
    fn ring_prev(&mut self, k: Word) -> R<Word> {
        let u = self.t.u32;
        let two = self.u(2);
        if lane_fast("ring") {
            let one = self.u(1);
            let z = self.u(0);
            let first = e(self.b.i_equal(self.t.bool_, None, k, z))?;
            let km = e(self.b.i_sub(u, None, k, one))?;
            return e(self.b.select(u, None, first, two, km));
        }
        let three = self.u(3);
        let old = e(self.b.i_add(u, None, k, two))?;
        e(self.b.u_mod(u, None, old, three))
    }

    /// Ballot of a per-lane condition over the workgroup (lockstep mode: the
    /// workgroup is one wave): (lo, hi) lane masks. Each subgroup ORs its
    /// lanes' bits of either half and one of its invocations adds them to a
    /// slot. Three rotating slots of workgroup memory need one barrier per
    /// ballot: a slot is cleared (by lane 0) after the barrier of the ballot
    /// following its use, when every lane has read it, and reused after the
    /// next barrier.
    pub fn wave_ballot(&mut self, c: Word) -> R<(Word, Word)> {
        let (Some(vote), Some(ctr), Some(li)) = (self.vote, self.vote_ctr, self.local_index) else {
            return Err("wave ballot outside lockstep mode".into());
        };
        let u = self.t.u32;
        let k = e(self.b.load(u, None, ctr, None, []))?;
        let one = self.u(1);
        let two = self.u(2);
        let _three = self.u(3);
        let kn = self.ring_next(k)?;
        ok(self.b.store(ctr, kn, None, []))?;
        let base = e(self.b.i_mul(u, None, k, two))?;
        let k31 = self.u(31);
        let pos = e(self.b.bitwise_and(u, None, li, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, pos))?;
        let z = self.u(0);
        let mine = e(self.b.select(u, None, c, bit, z))?;
        let k32 = self.u(32);
        let lower = e(self.b.u_less_than(self.t.bool_, None, li, k32))?;
        let lo_part = e(self.b.select(u, None, lower, mine, z))?;
        let hi_part = e(self.b.select(u, None, lower, z, mine))?;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let (lo_sum, hi_sum) = if lane_fast("ballot") {
            self.subgroup_wave_bits(c, li, lo_part, hi_part)?
        } else {
            let lo_sum = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_part, None))?;
            let hi_sum = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_part, None))?;
            (lo_sum, hi_sum)
        };
        if barrier_diag(Why::Ballot) {
            // (Diagnosis, `DS_BARRIER_DIAG=ballot`: the subgroup's own lanes' bits only, inexact.
            // The slot counter still steps, unused.)
            return Ok((lo_sum, hi_sum));
        }
        let elected = e(self.b.group_non_uniform_elect(self.t.bool_, None, sg))?;
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        self.guarded(elected, &mut |tr| {
            let scope = tr.u(spirv::Scope::Workgroup as u32);
            let sem = tr.u(0);
            let p = e(tr.b.access_chain(p_wg, None, vote, [base]))?;
            e(tr.b.atomic_or(u, None, p, scope, sem, lo_sum))?;
            let base1 = e(tr.b.i_add(u, None, base, one))?;
            let p = e(tr.b.access_chain(p_wg, None, vote, [base1]))?;
            e(tr.b.atomic_or(u, None, p, scope, sem, hi_sum))?;
            Ok(())
        })?;
        self.workgroup_barrier(Why::Ballot)?;
        let p = e(self.b.access_chain(p_wg, None, vote, [base]))?;
        let lo = e(self.b.load(u, None, p, None, []))?;
        let base1 = e(self.b.i_add(u, None, base, one))?;
        let p = e(self.b.access_chain(p_wg, None, vote, [base1]))?;
        let hi = e(self.b.load(u, None, p, None, []))?;
        let old = self.ring_prev(k)?;
        let old = e(self.b.i_mul(u, None, old, two))?;
        let first = e(self.b.i_equal(self.t.bool_, None, li, z))?;
        self.guarded(first, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [old]))?;
            ok(tr.b.store(p, z, None, []))?;
            let old1 = e(tr.b.i_add(u, None, old, one))?;
            let p = e(tr.b.access_chain(p_wg, None, vote, [old1]))?;
            ok(tr.b.store(p, z, None, []))
        })?;
        Ok((lo, hi))
    }

    /// The subgroup's lanes' bits of a wave ballot (`DS_LANE_FAST=ballot`): where the subgroup's
    /// invocations are consecutive local indices (`li` minus the subgroup index the same in
    /// all of them, which every device so far gives), its subgroup ballot of `c` shifted to the
    /// first one's local index; otherwise the OR reductions of `lo_part` and `hi_part` as before.
    /// The same bits either way: invocation `base + i` holds ballot bit `i`, and its own bit is
    /// `1 << (base + i)` of the wave mask.
    fn subgroup_wave_bits(&mut self, c: Word, li: Word, lo_part: Word, hi_part: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let bt = self.t.bool_;
        self.b.capability(Capability::GroupNonUniformVote);
        self.b.capability(Capability::GroupNonUniformBallot);
        self.b.capability(Capability::Int64);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let sid = self.subgroup_lane()?;
        let base = e(self.b.i_sub(u, None, li, sid))?;
        let same = e(self.b.group_non_uniform_all_equal(bt, None, sg, base))?;
        let (merge, fast_b, slow_b) = (self.b.id(), self.b.id(), self.b.id());
        ok(self.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(self.b.branch_conditional(same, fast_b, slow_b, []))?;
        e(self.b.begin_block(Some(fast_b)))?;
        let bal = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, c))?;
        let bx = e(self.b.composite_extract(u, None, bal, [0]))?;
        let by = e(self.b.composite_extract(u, None, bal, [1]))?;
        let v = e(self.b.composite_construct(self.t.v2u, None, [bx, by]))?;
        let wide = e(self.b.bitcast(self.t.u64, None, v))?;
        let k63 = self.u(63);
        let sh = e(self.b.bitwise_and(u, None, base, k63))?;
        let m = e(self.b.shift_left_logical(self.t.u64, None, wide, sh))?;
        let mv = e(self.b.bitcast(self.t.v2u, None, m))?;
        let f_lo = e(self.b.composite_extract(u, None, mv, [0]))?;
        let f_hi = e(self.b.composite_extract(u, None, mv, [1]))?;
        ok(self.b.branch(merge))?;
        e(self.b.begin_block(Some(slow_b)))?;
        let s_lo = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_part, None))?;
        let s_hi = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_part, None))?;
        ok(self.b.branch(merge))?;
        e(self.b.begin_block(Some(merge)))?;
        let lo = e(self.b.phi(u, None, [(f_lo, fast_b), (s_lo, slow_b)]))?;
        let hi = e(self.b.phi(u, None, [(f_hi, fast_b), (s_hi, slow_b)]))?;
        Ok((lo, hi))
    }

    /// Whether any invocation of the workgroup has `c` (lockstep mode; the
    /// slot protocol of `wave_ballot` with one dword).
    pub fn wave_any(&mut self, c: Word) -> R<Word> {
        if self.vote_subgroup || barrier_diag(Why::Vote) {
            // (`crate::subvote`: this subgroup's invocations decide for themselves. Diagnosis,
            // `DS_BARRIER_DIAG=vote`: every vote so, inexact.)
            self.b.capability(Capability::GroupNonUniform);
            self.b.capability(Capability::GroupNonUniformVote);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            return e(self.b.group_non_uniform_any(self.t.bool_, None, sg, c));
        }
        let (Some(vote), Some(ctr), Some(li)) = (self.vote, self.vote_ctr, self.local_index) else {
            return Err("vote outside lockstep mode".into());
        };
        let u = self.t.u32;
        let k = e(self.b.load(u, None, ctr, None, []))?;
        let one = self.u(1);
        let two = self.u(2);
        let _three = self.u(3);
        let kn = self.ring_next(k)?;
        ok(self.b.store(ctr, kn, None, []))?;
        let idx = e(self.b.i_mul(u, None, k, two))?;
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        // One atomic a subgroup, as `wave_ballot`: the subgroup's vote first, then its elected
        // invocation adds it (an atomic from every invocation with `c` contended for the one
        // word: up to 64 serialized atomics a vote).
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let any = e(self.b.group_non_uniform_any(self.t.bool_, None, sg, c))?;
        let elected = e(self.b.group_non_uniform_elect(self.t.bool_, None, sg))?;
        let add = e(self.b.logical_and(self.t.bool_, None, any, elected))?;
        self.guarded(add, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [idx]))?;
            let scope = tr.u(spirv::Scope::Workgroup as u32);
            let sem = tr.u(0);
            e(tr.b.atomic_or(u, None, p, scope, sem, one))?;
            Ok(())
        })?;
        self.workgroup_barrier(Why::Vote)?;
        let p = e(self.b.access_chain(p_wg, None, vote, [idx]))?;
        let x = e(self.b.load(u, None, p, None, []))?;
        let old = self.ring_prev(k)?;
        let old = e(self.b.i_mul(u, None, old, two))?;
        let z = self.u(0);
        let first = e(self.b.i_equal(self.t.bool_, None, li, z))?;
        self.guarded(first, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [old]))?;
            ok(tr.b.store(p, z, None, []))
        })?;
        e(self.b.i_not_equal(self.t.bool_, None, x, z))
    }

    /// Whether `c` holds in every active invocation of the subgroup.
    pub fn subgroup_all(&mut self, c: Word) -> R<Word> {
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        e(self.b.group_non_uniform_all(self.t.bool_, None, sg, c))
    }

    /// Emits `f` in a block executed only when `cond` holds.
    pub fn guarded(&mut self, cond: Word, f: &mut dyn FnMut(&mut T) -> R<()>) -> R<()> {
        let merge = self.b.id();
        let body = self.b.id();
        ok(self.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(self.b.branch_conditional(cond, body, merge, []))?;
        e(self.b.begin_block(Some(body)))?;
        f(self)?;
        ok(self.b.branch(merge))?;
        e(self.b.begin_block(Some(merge)))?;
        Ok(())
    }
}

/// Lane reads (v_readlane / v_readfirstlane) of a value an atomic has just
/// returned: the wave-aggregated atomic (a ballot counts the lanes, one lane
/// adds the count, every lane takes the old value from that lane and adds
/// its v_mbcnt prefix). Each invocation is a wave of one here (its ballot
/// holds only its own bit, its prefix is 0), so it ran the atomic for itself
/// and the result to take is its own; another lane's would make all lanes
/// share one slot.
fn atomic_result_reads(code: &[Inst]) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for (i, ins) in code.iter().enumerate() {
        if !matches!(ins.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) {
            continue;
        }
        let s = ins.src(0);
        if s < crate::OP_VGPR0 {
            continue;
        }
        let v = s - crate::OP_VGPR0;
        for p in code[..i].iter().rev().take(32) {
            match vgpr_def(p, v) {
                Some(atomic) => {
                    if atomic {
                        out.insert(ins.pc);
                    }
                    break;
                }
                None => {}
            }
        }
    }
    out
}

/// Lane-0 elections of wave-aggregated atomics that count with popcounts of
/// lane masks. Pattern (the deferred lighting's tile classification appends
/// each 8x8 block of tiles this way):
///
///   v_cmp_lg_u32 vcc, 0, vL            ; vL: the lane's index in the group
///   s_not_b64 vcc, vcc                 ; (or v_cmp_eq_u32 directly)
///   s_mov_b64 exec, vcc                ; lane 0 only
///   v_bcnt_u32_b32 vN, sMaskHi, 0      ; lanes taking part
///   v_bcnt_u32_b32 vN, sMaskLo, vN
///   buffer_atomic_add vN, ... glc      ; lane 0 reserves their slots
///   v_readlane_b32 sBase, vN, 0        ; every lane takes the base ...
///   ... v_mbcnt (mask) + sBase         ; ... plus its prefix
///
/// The workgroup is a single wave, so vL is its lane index. Here every
/// invocation is a wave of one: its masks hold only its own bit and its
/// prefix is 0, so it must reserve its own slot (with its own count) and read
/// its own result (`atomic_result_reads`). The compare therefore takes lane
/// 0's result in every lane. Lane-0 work that adds a count gathered across
/// lanes (DPP sums read with v_readlane) is left alone.
/// Returns compare pc -> index of the source operand holding vL.
fn lane0_elections(code: &[Inst], spec: &Spec) -> HashMap<u32, usize> {
    use crate::{OP_EXEC_LO, OP_VCC_LO, OP_VGPR0};
    let mut out = HashMap::default();
    let wave = if spec.wave64 { 64 } else { 32 };
    let [sx, sy, sz] = spec.cs_local_size.map(|x| x.max(1));
    if spec.stage != Stage::Compute || sx * sy * sz != wave {
        return out;
    }
    // Writes of VGPR v anywhere in the program (pcs).
    let writes = |v: u16| -> Vec<usize> { code.iter().enumerate().filter(|(_, p)| vgpr_def(p, v).is_some()).map(|(i, _)| i).collect() };
    // Whether VGPR v holds the lane index (the linear local invocation index
    // of a single-wave group) at instruction `at`.
    let lane_index = |v: u16, at: usize| -> bool {
        let w = writes(v);
        if w.iter().any(|&i| i >= at) && w.len() != 1 {
            return false;
        }
        match w.as_slice() {
            [] => v == 0 && sy == 1 && sz == 1,
            [i] if *i < at => {
                let p = &code[*i];
                // v_lshl_add_u32 vL, v1, log2(sx), v0 with v0/v1 still the
                // local invocation id.
                let k = p.src(1);
                p.base_name() == Some("v_lshl_add_u32")
                    && p.src(0) == OP_VGPR0 + 1
                    && p.src(2) == OP_VGPR0
                    && (129..=192).contains(&k)
                    && 1u32 << (k - 128) == sx
                    && sz == 1
                    && writes(0).iter().chain(writes(1).iter()).all(|&j| j >= *i)
            }
            _ => false,
        }
    };
    // Compare operands and destination: (cmp, src0, src1, sdst).
    let cmp_parts = |p: &Inst| -> Option<(&'static str, u16, u16, u16)> {
        let name = p.base_name()?;
        let rest = name.strip_prefix("v_cmp_")?;
        let cmp = match rest {
            "eq_u32" | "eq_i32" => "eq",
            "lg_u32" | "lg_i32" | "ne_u32" | "ne_i32" => "ne",
            _ => return None,
        };
        match (p.enc, p.ext) {
            (crate::Enc::Vopc, crate::Ext::Sdwa(d)) => {
                let s0 = if d >> 23 & 1 != 0 { (d & 0xFF) as u16 } else { OP_VGPR0 + (d & 0xFF) as u16 };
                let s1 = if d >> 31 & 1 != 0 { (p.w0 >> 9 & 0xFF) as u16 } else { OP_VGPR0 + (p.w0 >> 9 & 0xFF) as u16 };
                Some((cmp, s0, s1, p.sdwa_sdst().unwrap_or(OP_VCC_LO)))
            }
            (crate::Enc::Vopc, _) => Some((cmp, p.src(0), p.src(1), OP_VCC_LO)),
            (crate::Enc::Vop3, _) => Some((cmp, p.src(0), p.src(1), p.vdst())),
            _ => None,
        }
    };
    for (ia, a) in code.iter().enumerate() {
        let name = a.base_name().unwrap_or("");
        if !(name.starts_with("buffer_atomic_add") || name.starts_with("global_atomic_add")) || !a.glc() {
            continue;
        }
        let d = a.vdst();
        // The data: a popcount of SGPR lane masks.
        let Some(id) = (0..ia).rev().take(24).find(|&i| vgpr_def(&code[i], d).is_some()) else { continue };
        let def = &code[id];
        if def.base_name() != Some("v_bcnt_u32_b32") || def.src(0) >= 106 {
            continue;
        }
        // The result is read with v_readlane / v_readfirstlane.
        let read = code[ia + 1..].iter().take(8).any(|p| matches!(p.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) && p.src(0) == OP_VGPR0 + d);
        if !read {
            continue;
        }
        // EXEC at the atomic: s_mov_b64 exec, X.
        let Some(ie) = (0..ia).rev().take(24).find(|&i| writes_sgpr(&code[i], OP_EXEC_LO)) else { continue };
        let e = &code[ie];
        if e.base_name() != Some("s_mov_b64") || e.sdst() != OP_EXEC_LO {
            continue;
        }
        // X from a compare, possibly inverted by s_not_b64.
        let mut want = e.ssrc0();
        let mut from = ie;
        let mut negated = false;
        let mut found = None;
        for _ in 0..3 {
            let Some(ix) = (0..from).rev().take(24).find(|&i| writes_sgpr(&code[i], want)) else { break };
            let x = &code[ix];
            if x.base_name() == Some("s_not_b64") && x.sdst() == want {
                negated = !negated;
                want = x.ssrc0();
                from = ix;
                continue;
            }
            if let Some((cmp, s0, s1, sd)) = cmp_parts(x) {
                if sd == want {
                    found = Some((ix, cmp, s0, s1));
                }
            }
            break;
        }
        let Some((ix, cmp, s0, s1)) = found else { continue };
        // Lane 0 must end up active: (0 == vL) or not(0 != vL).
        if (cmp == "eq") == negated {
            continue;
        }
        let zero = 128u16;
        let lane_op = if s0 == zero && s1 >= OP_VGPR0 && lane_index(s1 - OP_VGPR0, ix) {
            1
        } else if s1 == zero && s0 >= OP_VGPR0 && lane_index(s0 - OP_VGPR0, ix) {
            0
        } else {
            continue;
        };
        out.insert(code[ix].pc, lane_op);
    }
    out
}

/// Whether `p` may write SGPR `s` (pairs count both halves).
/// Per-lane mode (each invocation emulates a wave of its own lane, EXEC's bit 0; not wave-mask
/// mode or subgroup waves): a scalar instruction's EXEC write keeps only that bit, as a vector
/// compare's does (`lane_mask`). A wave-wide mask (an NGG program's `s_bfe_u64 exec, -1, n`)
/// otherwise stays in EXEC and the SGPRs it is saved to, and the mask arithmetic over it never
/// ends: a waterfall loop (`v_readfirstlane`, `v_cmpx_eq` writing this lane's bit,
/// `s_andn2_b64 s[k], s[k], exec`, `s_cbranch_scc1`) left 0xfffffffe_ffffffff in s[k] and spun
/// until the loop watchdog stopped it (Astro Bot's vertex programs 0x500a9c400, 0x500ac0c00,
/// 0x500ab8100, 0x500aa8e00). Which lanes run does not change: `active` reads bit 0.
fn own_lane_exec(tr: &mut T, ins: &Inst) -> R<()> {
    use crate::{OP_EXEC_HI, OP_EXEC_LO};
    if tr.own_bit.is_some() || tr.wave_masks || tr.sg_waves {
        return Ok(());
    }
    if writes_sgpr(ins, OP_EXEC_LO) {
        let lo = tr.sreg(OP_EXEC_LO as u32)?;
        let one = tr.u(1);
        let bit = e(tr.b.bitwise_and(tr.t.u32, None, lo, one))?;
        tr.set_sreg(OP_EXEC_LO as u32, bit)?;
    }
    if writes_sgpr(ins, OP_EXEC_HI) || writes_sgpr(ins, OP_EXEC_LO) {
        let z = tr.u(0);
        tr.set_sreg(OP_EXEC_HI as u32, z)?;
    }
    Ok(())
}

pub(crate) fn writes_sgpr(p: &Inst, s: u16) -> bool {
    use crate::{OP_EXEC_LO, OP_VCC_LO};
    let name = p.base_name().unwrap_or("");
    let pair = |d: u16| s == d || s == d + 1;
    match p.enc {
        crate::Enc::Sop1 | crate::Enc::Sop2 | crate::Enc::Sopk => {
            let d = p.sdst();
            d == s || (name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name == "s_bitreplicate_b64_b32") && d + 1 == s || name.contains("saveexec") && pair(OP_EXEC_LO)
        }
        crate::Enc::Smem => p.sdst() <= s && s < p.sdst() + 16,
        crate::Enc::Vopc => {
            if name.starts_with("v_cmpx") {
                pair(OP_EXEC_LO)
            } else {
                pair(p.sdwa_sdst().unwrap_or(OP_VCC_LO))
            }
        }
        crate::Enc::Vop3 if name.starts_with("v_cmpx") => pair(OP_EXEC_LO),
        crate::Enc::Vop3 if name.starts_with("v_cmp") => pair(p.vdst()),
        crate::Enc::Vop3 if p.is_vop3b() => pair(p.vop3_sdst()),
        crate::Enc::Vop3 if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") => p.vdst() == s,
        crate::Enc::Vop1 if name == "v_readfirstlane_b32" => p.vdst() == s,
        crate::Enc::Vop2 => (name.contains("_co_") || name.contains("_ci_")) && pair(OP_VCC_LO),
        _ => false,
    }
}

/// Wave-aggregated appends done per subgroup (`Spec::sg_appends`). On the
/// hardware a ballot of the lanes taking part is counted (v_bcnt), one lane
/// adds the count to a counter with an atomic returning the old value, every
/// lane reads that lane's result (v_readlane / v_readfirstlane) and adds its
/// rank among the lanes taking part (v_mbcnt of the ballot):
///
///   v_cmp_lg_u32 s[0:1], 0, v15        ; the lanes taking part
///   s_and_b64 s16, exec, 1             ; lane 0 (or a compare with the lane index)
///   s_mov_b64 exec, s16
///   v_bcnt_u32_b32 v1, s1, 0           ; the count ...
///   v_bcnt_u32_b32 v1, s0, v1
///   v_mul_u32_u24 v1, 3, v1            ; (scaled)
///   buffer_atomic_add v1, ... glc      ; ... added by lane 0
///   v_readlane_b32 vcc_lo, v1, 0       ; the old value for every lane
///   s_mov_b64 exec, -1
///   v_cmpx_lg_u32 0, v15
///   v_mbcnt_hi_u32_b32 v0, s1, 0       ; plus the lane's rank
///   v_mbcnt_lo_u32_b32 v0, s0, v0
///
/// (the title's triangle culls into index buffers, cs 0x1008994d00 and its
/// siblings; the deferred lighting's tile classification cs 0x10088ab000).
/// Exact, such ballots need wave-mask mode: lockstep, with a workgroup
/// barrier for each. Instead each
/// subgroup does the same for its own lanes: the ballot is the mask of the
/// subgroup's lanes in the hardware layout (other subgroups' lanes 0), so
/// v_bcnt counts the subgroup's lanes and v_mbcnt ranks a lane among them;
/// the EXEC write before the atomic leaves the subgroup's first active
/// invocation alone, which adds the subgroup's count; the result's lane
/// reads take that invocation's value. Every lane gets a slot of its own and
/// the counter the total; a subgroup's slots are contiguous and the
/// subgroups' ranges come in the order of their atomics (a wave's on the
/// hardware, in the order of the waves'). The election itself (s16 above)
/// stays exact for its other uses (cs 0x1008994d00's lane 0 of group 0
/// writes the draw's arguments with it).
///
/// Found when every append of the program has that form and nothing else
/// reads the ballots (`wavemask::ballots_for`); each append's ballots, its
/// election and its EXEC write in one uniform block with no other EXEC
/// write between them; the result's reads in uniform blocks, read only lane
/// by lane (`wavemask::read_by_lanes_only`: the subgroups' values differ).
/// The translation must be structured (no dispatcher), so that a subgroup
/// runs those blocks together.
#[derive(Default)]
pub struct Appends {
    /// The ballots' compares.
    pub ballots: crate::HashSet<u32>,
    /// v_mbcnt of the ballots (the mask taken as it is).
    pub ranks: crate::HashSet<u32>,
    /// `s_and_b64 X, exec, 1` elections (made exact: lane 0's bit).
    pub lane0: crate::HashSet<u32>,
    /// Compares with the lane index that elect lane 0 (left exact, not
    /// [`lane0_elections`]).
    pub lane0_compares: crate::HashSet<u32>,
    /// The EXEC writes before the atomics.
    pub leaders: crate::HashSet<u32>,
    /// Lane reads of the atomics' results.
    pub results: crate::HashSet<u32>,
}

/// An atomic of a wave-aggregated append: `buffer_atomic_add` /
/// `global_atomic_add` returning the old value whose data is a popcount of
/// SGPR masks (v_bcnt_u32_b32, accumulated, perhaps then scaled in place by
/// a constant): (the v_bcnt pcs, their SGPRs).
fn append_count(code: &[Inst], ia: usize) -> Option<(Vec<u32>, Vec<u16>)> {
    let a = &code[ia];
    if !matches!(a.base_name(), Some("buffer_atomic_add" | "global_atomic_add")) || !a.glc() {
        return None;
    }
    let d = a.vdst();
    let def_of = |before: usize| (0..before).rev().take(24).find(|&i| vgpr_def(&code[i], d).is_some());
    let mut at = def_of(ia)?;
    let p = &code[at];
    let constant = |op: u16| (128..=208).contains(&op) || op == crate::OP_LITERAL;
    if matches!(p.base_name(), Some("v_mul_u32_u24" | "v_mul_lo_u32")) && p.vdst() == d {
        let (s0, s1) = (p.src(0), p.src(1));
        if !(constant(s0) && s1 == crate::OP_VGPR0 + d || constant(s1) && s0 == crate::OP_VGPR0 + d) {
            return None;
        }
        at = def_of(at)?;
    }
    let (mut pcs, mut masks) = (Vec::new(), Vec::new());
    loop {
        let p = &code[at];
        if p.base_name() != Some("v_bcnt_u32_b32") || p.vdst() != d || vgpr_def(p, d) != Some(false) {
            return None;
        }
        let s = p.src(0);
        if s > crate::OP_VCC_LO + 1 {
            return None;
        }
        pcs.push(p.pc);
        masks.push(s);
        match p.src(1) {
            128 => break,
            x if x == crate::OP_VGPR0 + d => at = def_of(at)?,
            _ => return None,
        }
    }
    Some((pcs, masks))
}

/// Lane reads (v_readlane of lane 0, v_readfirstlane) of the result of the
/// atomic `code[ia]` within the next 8 instructions.
fn append_result_reads(code: &[Inst], ia: usize) -> Vec<usize> {
    let d = code[ia].vdst();
    let mut out = Vec::new();
    for (j, p) in code.iter().enumerate().skip(ia + 1).take(8) {
        match p.base_name() {
            Some("v_readlane_b32") if p.src(0) == crate::OP_VGPR0 + d && p.src(1) == 128 => out.push(j),
            Some("v_readfirstlane_b32") if p.src(0) == crate::OP_VGPR0 + d => out.push(j),
            _ => {}
        }
        if vgpr_def(p, d).is_some() {
            break;
        }
    }
    out
}

/// Whether the program has an atomic of a wave-aggregated append whose
/// result is read back (the runtime's cheap test before `Spec::sg_appends`).
pub fn has_append(code: &[Inst]) -> bool {
    (0..code.len()).any(|ia| append_count(code, ia).is_some() && !append_result_reads(code, ia).is_empty())
}

/// The program's wave-aggregated appends when all of them can be done per
/// subgroup (see [`Appends`]), or why not.
pub fn subgroup_appends(code: &[Inst], spec: &Spec) -> Result<Appends, &'static str> {
    use crate::{OP_EXEC_LO, OP_VCC_LO};
    if spec.stage != Stage::Compute || code.is_empty() {
        return Err("not a compute program");
    }
    let wave64 = spec.wave64;
    let u = crate::uniform::analyze_with(code, wave_dependent_sgprs(spec), starts_full(spec, code));
    let starts = block_starts(code);
    // Whether code[i..j] lies in one block.
    let one_block = |i: usize, j: usize| code[i + 1..=j].iter().all(|p| !starts.contains(&p.pc));
    let writes_exec = |p: &Inst| writes_sgpr(p, OP_EXEC_LO);
    let targets: crate::HashSet<u32> = code.iter().filter_map(|p| p.branch_target()).collect();
    let le = lane0_elections(code, spec);
    let mut out = Appends::default();
    let mut reads = crate::HashSet::default();
    // Each append's EXEC write (index), for the ballots' check below.
    let mut execs = Vec::new();
    for ia in 0..code.len() {
        let Some((bcnts, mut masks)) = append_count(code, ia) else { continue };
        masks.sort();
        let pair = if wave64 { masks.len() == 2 && masks[0] % 2 == 0 && masks[1] == masks[0] + 1 } else { masks.len() == 1 };
        let results = append_result_reads(code, ia);
        if !pair {
            return Err("a count of other than the ballot's two halves");
        }
        if results.is_empty() || results.iter().any(|&j| !u.is_uniform(code[j].pc)) {
            return Err("its result not read back in a uniform block");
        }
        // EXEC at the atomic: s_mov X, from an election in its block.
        let Some(ie) = (0..ia).rev().take(24).find(|&i| writes_exec(&code[i])) else { return Err("no EXEC write before the atomic") };
        let e = &code[ie];
        let x = e.ssrc0();
        let mov = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
        // (Reached from it alone: no branch lands between.)
        if e.base_name() != Some(mov) || e.sdst() != OP_EXEC_LO || x > OP_VCC_LO || !u.is_uniform(e.pc) || code[ie + 1..=ia].iter().any(|p| targets.contains(&p.pc)) {
            return Err("the atomic's EXEC not a uniform copy reaching it alone");
        }
        let Some(ix) = (0..ie).rev().take(24).find(|&i| writes_sgpr(&code[i], x)) else { return Err("no election before the atomic's EXEC") };
        let xd = &code[ix];
        let and = if wave64 { "s_and_b64" } else { "s_and_b32" };
        let (s0, s1) = (xd.ssrc0(), xd.ssrc1());
        if xd.base_name() == Some(and) && xd.sdst() == x && (s0 == OP_EXEC_LO && s1 == 129 || s1 == OP_EXEC_LO && s0 == 129) {
            if !one_block(ix, ie) || code[ix + 1..ie].iter().any(writes_exec) {
                return Err("the election apart from the atomic's EXEC");
            }
            out.lane0.insert(xd.pc);
        } else {
            // A compare with the lane index, perhaps inverted.
            let (mut want, mut from, mut found) = (x, ie, None);
            for _ in 0..3 {
                let Some(k) = (0..from).rev().take(24).find(|&i| writes_sgpr(&code[i], want)) else { break };
                let p = &code[k];
                if matches!(p.base_name(), Some("s_not_b64" | "s_not_b32")) && p.sdst() == want {
                    want = p.ssrc0();
                    from = k;
                    continue;
                }
                if le.contains_key(&p.pc) {
                    found = Some(k);
                }
                break;
            }
            let Some(k) = found else { return Err("an election of another form") };
            if !one_block(k, ie) || code[k + 1..ie].iter().any(writes_exec) {
                return Err("the election apart from the atomic's EXEC");
            }
            out.lane0_compares.insert(code[k].pc);
        }
        out.leaders.insert(e.pc);
        out.results.extend(results.iter().map(|&j| code[j].pc));
        reads.extend(bcnts);
        // The ranks: v_mbcnt of the ballot's SGPRs after the atomic.
        for p in code.iter().skip(ia + 1).take(48) {
            if matches!(p.base_name(), Some("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")) && masks.contains(&p.src(0)) {
                out.ranks.insert(p.pc);
                reads.insert(p.pc);
            }
        }
        execs.push(ie);
    }
    if out.leaders.is_empty() {
        return Err("no append");
    }
    let Some(ballots) = crate::wavemask::ballots_for(code, wave64, &reads) else { return Err("a ballot read otherwise, or a count of other values") };
    // Each ballot in an append's block before its EXEC write, no other EXEC
    // write between.
    for (ib, b) in code.iter().enumerate().filter(|(_, b)| ballots.contains(&b.pc)) {
        if !execs.iter().any(|&ie| ib < ie && one_block(ib, ie) && !code[ib + 1..ie].iter().any(writes_exec)) {
            return Err("a ballot apart from its atomic's EXEC");
        }
        if !u.is_uniform(b.pc) {
            return Err("a ballot in a divergent block");
        }
    }
    if !crate::wavemask::read_by_lanes_only(code, wave64, &out.results) {
        return Err("a result read by scalar code");
    }
    out.ballots = ballots;
    Ok(out)
}

/// The ballots and ranks of a compute program whose workgroup is several waves of 32 lanes
/// (one wave has wave-mask mode, [`lockstep_mode`]). On the hardware each wave compacts its
/// lanes' items: a compare gives the mask of the lanes with one, v_mbcnt ranks a lane among
/// them, the last lane adds its rank and its own item to a count in LDS, every lane reads that
/// lane's result (v_readlane) and adds its rank. The subgroups of compute programs have 32
/// lanes, each one wave, so the subgroup's ballot is the wave's mask: the compares' masks are
/// those (`Appends::ballots`), read as they are by the ranks and counts (`Appends::ranks`).
///
/// `None` unless such reads are the only ones of a mask as a value, see masks of nothing else
/// (`wavemask::ballots_for`), and the ballots and their reads sit in blocks every invocation
/// runs. (Found when an engine's ray compaction, groups of 16x16, kept one ray per wave: each
/// lane ranked itself among its own bit alone.)
fn wave_ranks(code: &[Inst], spec: &Spec) -> Option<Appends> {
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    if spec.stage != Stage::Compute || spec.wave64 || threads <= 32 || spec.per_lane {
        return None;
    }
    let reads: crate::HashSet<u32> =
        code.iter().filter(|i| matches!(i.base_name(), Some("v_mbcnt_lo_u32_b32" | "v_bcnt_u32_b32")) && i.src(0) <= crate::OP_VCC_LO + 1).map(|i| i.pc).collect();
    if reads.is_empty() {
        return None;
    }
    let ballots = crate::wavemask::ballots_for(code, false, &reads)?;
    let u = crate::uniform::analyze_with(code, wave_dependent_sgprs(spec), starts_full(spec, code));
    if !ballots.iter().chain(&reads).all(|&pc| u.is_uniform(pc)) || crate::wavemask::reads_mask_values_except(code, false, &ballots) {
        return None;
    }
    Some(Appends { ballots, ranks: reads, ..Default::default() })
}

/// Pixel stage: which v_interp_p1/p2 read their barycentric (i or j) from a LINEAR_* pair of
/// the hardware's input VGPRs (SPI_PS_INPUT_ADDR's layout) rather than a PERSP_* one. The host
/// interpolates the attributes, so their interpolation must follow the pair the guest chose
/// (as KytyPS5's `KYTY_INTERP_MODES` does): screen-space values interpolated perspective-correct
/// do not meet along triangle edges. Each VGPR's origin (an input VGPR, through v_mov_b32
/// copies) is followed in program order up to the first backward branch; any other write ends
/// it (a read of an unknown origin counts as perspective, as before). Returns the linear reads'
/// pcs, the non-flat locations read only linearly, and those read both ways.
fn linear_interps(code: &[Inst], spec: &Spec) -> (BTreeSet<u32>, BTreeSet<u32>, BTreeSet<u32>) {
    let addr = if spec.ps_input_addr == 0 { 0x2 } else { spec.ps_input_addr };
    // The address bit each input VGPR belongs to.
    let mut bit_of: Vec<u32> = Vec::new();
    for bit in 0..16u32 {
        if addr & (1 << bit) != 0 {
            for _ in 0..PS_INPUT_VGPR_COUNTS[bit as usize] {
                bit_of.push(bit);
            }
        }
    }
    let (mut pcs, mut kinds) = (BTreeSet::new(), BTreeMap::<u32, (bool, bool)>::new());
    if addr & 0x70 == 0 {
        return (pcs, BTreeSet::new(), BTreeSet::new());
    }
    let mut origin: [Option<u8>; 256] = [None; 256];
    for (v, o) in origin.iter_mut().enumerate().take(bit_of.len()) {
        *o = Some(v as u8);
    }
    let kill = |origin: &mut [Option<u8>; 256], v: u16, n: u16| {
        for k in 0..n {
            origin[((v + k) & 255) as usize] = None;
        }
    };
    for ins in code {
        if ins.branch_target().is_some_and(|t| t <= ins.pc) {
            break;
        }
        let name = ins.base_name().unwrap_or("");
        match ins.enc {
            Enc::Vintrp => {
                if name == "v_interp_p1_f32" || name == "v_interp_p2_f32" {
                    let linear = origin[ins.intrp_vsrc() as usize].map(|o| bit_of[o as usize]).is_some_and(|b| (4..=6).contains(&b));
                    if let Some((loc, flat)) = attr_location(spec, ins.intrp_attr())
                        && !flat
                    {
                        let k = kinds.entry(loc).or_default();
                        if linear {
                            k.1 = true;
                        } else {
                            k.0 = true;
                        }
                    }
                    if linear {
                        pcs.insert(ins.pc);
                    }
                }
                kill(&mut origin, ins.vdst(), 1);
            }
            Enc::Vop3 if ins.interp16().is_some() => {
                // (Its i or j is SRC1. The location is read per vertex whatever the pair.)
                let o = ins.src(1).checked_sub(256).and_then(|v| origin[v as usize & 255]);
                if o.is_some_and(|o| (4..=6).contains(&bit_of[o as usize])) {
                    pcs.insert(ins.pc);
                }
                kill(&mut origin, ins.vdst(), 1);
            }
            Enc::Vop1 if name == "v_mov_b32" && ins.src(0) >= 256 => {
                origin[ins.vdst() as usize] = origin[(ins.src(0) - 256) as usize];
            }
            Enc::Vopc => {}
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
                if !(name.starts_with("v_cmp") || name.starts_with("v_readlane") || name.starts_with("v_readfirstlane")) {
                    // (Two VGPRs for 64-bit results: any "64" in the name, conservatively.)
                    kill(&mut origin, ins.vdst(), 1 + name.contains("64") as u16);
                }
            }
            Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => kill(&mut origin, ins.vdst(), 5),
            _ => {}
        }
    }
    let only = kinds.iter().filter(|(_, k)| k.1 && !k.0).map(|(l, _)| *l).collect();
    let mixed = kinds.iter().filter(|(_, k)| k.1 && k.0).map(|(l, _)| *l).collect();
    (pcs, only, mixed)
}

/// VGPRs of each SPI_PS_INPUT_ADDR bit (the hardware's input VGPR layout).
const PS_INPUT_VGPR_COUNTS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

/// Attributes that v_interp_mov_f32 reads as P10 or P20: the title
/// interpolates packed 16-bit attributes itself (flat-shaded inputs whose
/// parameter cache holds each vertex's value, combined with the barycentric
/// VGPRs through v_fma_mix_f32), e.g. the UVs of alpha-tested foliage.
fn per_vertex_attrs(code: &[Inst]) -> BTreeSet<u32> {
    code.iter().filter(|i| i.enc == Enc::Vintrp && i.base_name() == Some("v_interp_mov_f32") && i.intrp_vsrc() & 3 != 2).map(|i| i.intrp_attr()).collect()
}

/// Vertex parameter (location) of attribute `attr` and whether it is
/// flat-shaded; None for an attribute with a constant default.
pub(crate) fn attr_location(spec: &Spec, attr: u32) -> Option<(u32, bool)> {
    match spec.ps_inputs.get(attr as usize) {
        Some(pi) if pi.default.is_some() => None,
        Some(pi) => Some((pi.param as u32, pi.flat)),
        None => Some((attr, false)),
    }
}

/// Locations a fragment shader reads through per-vertex input arrays: those
/// of attributes read per vertex (`per_vertex_attrs`), of interpolated
/// attributes read as P0 (vertex 0's value), and locations that attributes
/// read both flat and interpolated. Each location is a single input
/// variable: Vulkan has no aliasing of a location's flat, interpolated and
/// per-vertex inputs (the title maps two attributes to one parameter, one
/// read per vertex, one flat: the G-buffer shaders of World 4-1's cliffs,
/// whose UVs became constant per triangle).
fn per_vertex_locations(code: &[Inst], spec: &Spec) -> BTreeSet<u32> {
    let mut out: BTreeSet<u32> = per_vertex_attrs(code).into_iter().filter_map(|a| attr_location(spec, a).map(|(loc, _)| loc)).collect();
    let mut kinds: HashMap<u32, (bool, bool)> = HashMap::default();
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp) {
        let Some((loc, flat)) = attr_location(spec, i.intrp_attr()) else { continue };
        if !flat && i.base_name() == Some("v_interp_mov_f32") {
            out.insert(loc);
        }
        let k = kinds.entry(loc).or_default();
        if flat {
            k.0 = true;
        } else {
            k.1 = true;
        }
    }
    out.extend(kinds.into_iter().filter(|(_, (f, s))| *f && *s).map(|(l, _)| l));
    // (Packed 16-bit attributes, `mem::interp16`: each vertex's halves unpacked, then weighted.)
    out.extend(code.iter().filter_map(|i| i.interp16()).filter_map(|(a, _, _)| attr_location(spec, a)).filter(|(_, flat)| !flat).map(|(l, _)| l));
    out
}

/// Where a pixel stage reading the per-vertex locations `pv` gets them
/// without fragment barycentrics (`Spec::bary_gs`): each location keeps
/// vertex 0's value, vertices 1 and 2 and the two barycentrics take free
/// locations below `VARYING_LOCATIONS` other than `BATCH_VARYING` (None
/// when too few are free: the stage keeps vertex 0's values, faceted).
fn bary_gs_io(code: &[Inst], spec: &Spec, pv: &BTreeSet<u32>) -> Option<gs::BaryIo> {
    let mut used: u32 = if spec.batched { 1 << BATCH_VARYING } else { 0 };
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp) {
        if let Some((loc, _)) = attr_location(spec, i.intrp_attr()) {
            used |= 1u32.checked_shl(loc).unwrap_or(0);
        }
    }
    for (a, _, _) in code.iter().filter_map(|i| i.interp16()) {
        if let Some((loc, _)) = attr_location(spec, a) {
            used |= 1u32.checked_shl(loc).unwrap_or(0);
        }
    }
    for &l in pv {
        used |= 1u32.checked_shl(l).unwrap_or(0);
    }
    let mut free = (0..VARYING_LOCATIONS).filter(|l| used & (1 << l) == 0);
    let mut per_vertex = Vec::new();
    for &l in pv {
        per_vertex.push((l, [free.next()?, free.next()?]));
    }
    let bary = [free.next()?, free.next()?];
    Some(gs::BaryIo { per_vertex, bary })
}

/// Whether `p` may write VGPR `v`: Some(true) for an atomic returning the
/// previous value into it, Some(false) for any other (possible) write.
pub(crate) fn vgpr_def(p: &Inst, v: u16) -> Option<bool> {
    let (defs, returns) = vgpr_defs(p)?;
    defs.contains(&v).then_some(returns && defs.start == v)
}

/// The VGPRs `p` may write, and whether it is an atomic returning the previous value into the
/// first of them (`vgpr_def` for all registers at once: it goes by the instruction's name).
pub(crate) fn vgpr_defs(p: &Inst) -> Option<(std::ops::Range<u16>, bool)> {
    let name = p.base_name().unwrap_or("");
    let d = p.vdst();
    match p.enc {
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Global | Enc::Flat | Enc::Scratch | Enc::Ds => {
            let atomic = name.contains("atomic") && (p.enc == Enc::Ds || p.glc()) || name.contains("_rtn");
            let returns = atomic && (p.enc != Enc::Ds || name.contains("_rtn"));
            let store = name.contains("store") || name.contains("write") || name.contains("atomic") && !returns;
            (!store).then_some((d..d + 4, returns))
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => {
            // Compares and lane reads write SGPRs; 64-bit results two
            // registers (v_mqsad_u32_u8 four), others one (a v_mov_b32 v0
            // counted as a write of v1 hid cs 0x1008994d00's append count).
            if name.starts_with("v_cmp") || matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                return None;
            }
            let n = if name.starts_with("v_mqsad_u32") {
                4
            } else if name.contains("64") || name.contains("qsad") {
                2
            } else {
                1
            };
            Some((d..d + n, false))
        }
        _ => None,
    }
}

/// Splits the program into basic blocks: returns block start pcs.
pub(crate) fn block_starts(code: &[Inst]) -> BTreeSet<u32> {
    let mut s = BTreeSet::new();
    s.insert(code[0].pc);
    // Calls, returns and computed jumps (`crate::pcflow`).
    if let Some(f) = crate::pcflow::PcFlow::of(code) {
        s.extend(f.starts);
    }
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            s.insert(t);
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
        if ins.is_endpgm() {
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
    }
    s
}

/// Whether the program moves the program counter through SGPRs or calls to code the translation
/// has (`crate::pcflow`), which takes the dispatcher. A call none of whose callees could be
/// linked is skipped (`PcFlow::successors`), so a program with only such calls runs straight
/// through them and keeps its structured control flow: in the dispatcher every register lives
/// across every block, and the driver spills what a large program does not fit.
fn has_pc_ops(code: &[Inst]) -> bool {
    let mut ops = code.iter().filter(|i| crate::pcflow::is_pc_op(i)).peekable();
    if ops.peek().is_none() {
        return false;
    }
    !ops.all(|i| i.name() == Some("s_swappc_b64")) || crate::pcflow::PcFlow::of(code).is_some_and(|f| !f.regions.is_empty())
}

impl Spec {
    /// A wave64 compute stage with `local` workgroup size, two user SGPRs and no resources, every
    /// option at its default.
    pub fn compute(local: [u32; 3]) -> Spec {
        Spec {
            stage: Stage::Compute,
            user_sgprs: 2,
            user_base: 0,
            code_base: 0x1000,
            wave64: true,
            ps_input_addr: 0,
            ps_inputs: Vec::new(),
            barycentric: false,
            bary_gs: false,
            mrt: [MrtSpec::default(); 8],
            cs_local_size: local,
            cs_rsrc2: 0,
            resources: Vec::new(),
            binding_base: 0,
            probe: None,
            dump: None,
            force_dispatcher: false,
            dispatcher_for_loops: false,
            dom_nest: false,
            reg_vars: true,
            lane_guards: true,
            mip_views: true,
            lod_stats: false,
            lod_lean: false,
            learn: Learn::No,
            early_tests: false,
            early_ok: false,
            depth_side: DepthSide::Any,
            per_lane: false,
            lane_votes: false,
            lockstep_off: false,
            tr_set: 0,
            sg_waves: false,
            sg_appends: false,
            known_active: false,
            hw_bounds: false,
            bvh_miss: false,
            bvh_hw: false,
            base_instance_sgpr: None,
            sgpr_pc: None,
            addresses: false,
            batched: false,
            write_marks: false,
            marks_untouched: false,
            touch_test: false,
            mark_twice: false,
            touch_twice: false,
            part_twice: false,
            dep_loads: false,
            marks_part: false,
            marks_held: false,
            marks_lean: false,
            sgpr_ubo: 0,
            gpu_loads: 0,
            gpu_res: 0,
            pt_linear: false,
            lds_device: false,
            pops_interlock: false,
            ms_real: false,
            wave_sg64: false,
            pair_waves: false,
            partial: false,
            outlier: None,
            pos_xform: 0,
            ngg_mesh: false,
            fused_back: 0,
            tess: 0,
        }
    }
}

/// The compares of primitive-ordered pixel shading (POPS) waits, with the result that leaves the
/// wait, and the adds that read the counter for them. A POPS pixel shader sets its packer
/// (s_setreg of HW_REG_POPS_PACKER), then waits in a loop until the hardware's exiting-wave
/// counter (operand `src_pops_exiting_wave_id`) passes its own wave: it adds the counter to a
/// base and compares that sum with its own id, unsigned. We have no such counter and no value
/// read for it ends every wave's wait (the ids wrap), so the wait's compares read as passed: the
/// exiting id taken as infinitely far ahead. Overlapping pixels then run unordered (possible
/// blending-order artifacts) instead of a possible endless loop, or in order with pixel interlock
/// (`Spec::pops_interlock`).
///
/// Only the exact shape is matched, so no ordinary compare is forced: after the packer set,
/// - the loop: `T: s_sleep/s_nop*; A: s_add/s_sub sR, .., counter; A+4: s_cmp sR (or its other
///   operand); A+8: s_cbranch_scc0/1 T`, its back edge (passed: the result that does not branch);
/// - its entry test, optional: `s_add/s_sub sR' .. counter; s_cmp; s_cbranch_scc0/1 past the
///   loop's back edge`, right before T (passed: the result that branches past the loop).
/// The add is the instruction before its compare, so nothing else writes the sum in between.
/// Anything else reading the counter keeps reading 0 and is reported as unsupported.
pub(crate) fn pops_waits(code: &[Inst]) -> (crate::HashMap<u32, bool>, crate::HashSet<u32>) {
    const EXITING: u16 = 239;
    const HW_REG_POPS_PACKER: u16 = 25;
    let (mut cmps, mut adds) = (crate::HashMap::default(), crate::HashSet::default());
    // (Neither the compare nor its branch may be a jump target: the sum would be another value.)
    let starts = block_starts(code);
    let name = |i: &Inst| i.name().unwrap_or("");
    let packer = code.iter().position(|i| name(i).starts_with("s_setreg") && i.simm16() & 0x3f == HW_REG_POPS_PACKER);
    let Some(packer) = packer else { return (cmps, adds) };
    let at = |pc: u32| code.binary_search_by_key(&pc, |i| i.pc).ok();
    // (An add of the counter into a register and the compare right after reading it: the compare's
    // pc and whether the sum is its second operand.)
    let sum_cmp = |k: usize| -> Option<bool> {
        let (add, cmp) = (code.get(k)?, code.get(k + 1)?);
        let n = name(add);
        if add.enc != Enc::Sop2 || !(n.starts_with("s_add_") || n.starts_with("s_sub_")) || (add.ssrc0() != EXITING && add.ssrc1() != EXITING) {
            return None;
        }
        let c = name(cmp).strip_prefix("s_cmp_")?;
        if !(c.ends_with("_u32") || c.ends_with("_i32")) {
            return None;
        }
        let d = add.sdst();
        match (cmp.ssrc0() == d, cmp.ssrc1() == d) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    };
    for k in packer + 1..code.len() {
        if sum_cmp(k).is_none() {
            continue;
        }
        let Some(br) = code.get(k + 2) else { continue };
        if starts.contains(&code[k + 1].pc) || starts.contains(&br.pc) {
            continue;
        }
        let bn = name(br);
        let (Some(t), true) = (br.branch_target(), bn == "s_cbranch_scc0" || bn == "s_cbranch_scc1") else { continue };
        // The loop: back to T, T..A only sleeps or no-ops.
        let Some(ti) = at(t) else { continue };
        if ti > k || !code[ti..k].iter().all(|i| matches!(name(i), "s_sleep" | "s_nop")) || ti <= packer {
            continue;
        }
        // Passed: the compare's result that falls out of the loop.
        cmps.insert(code[k + 1].pc, bn == "s_cbranch_scc0");
        adds.insert(code[k].pc);
        // Its entry test, right before T, branching just past the back edge.
        if ti >= 3 && ti - 3 > packer && sum_cmp(ti - 3).is_some() {
            let eb = &code[ti - 1];
            let en = name(eb);
            if (en == "s_cbranch_scc0" || en == "s_cbranch_scc1") && eb.branch_target() == Some(br.pc + 4) && !starts.contains(&code[ti - 2].pc) && !starts.contains(&eb.pc) {
                cmps.insert(code[ti - 2].pc, en == "s_cbranch_scc1");
                adds.insert(code[ti - 3].pc);
            }
        }
    }
    (cmps, adds)
}

/// Whether the program runs as one ordered critical section (`Spec::pops_interlock`): a pixel
/// program with POPS waits on a device with pixel interlock. Begun at the body's top level and
/// ended at the return, both reached once by every invocation: the translation's one early exit,
/// the kill at the valid-mask export, demotes there instead (`mem::export`; the device's
/// shaderDemoteToHelperInvocation is part of `Spec::pops_interlock`). Its waits still read as
/// passed: the interlock already orders.
pub(crate) fn pops_ordered(tr: &T) -> bool {
    tr.spec.pops_interlock && tr.spec.stage == Stage::Fragment && !tr.pops_passed.is_empty()
}

pub fn translate(code: &[Inst], plan: &Plan, spec: &Spec) -> R<Output> {
    with_tr_set(spec.set_in_force(), || {
        let mut out = translate_as_set(code, plan, spec)?;
        if plan.heap_windows > 0 {
            HEAP_WINDOWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            HEAP_WINDOWS[1].fetch_add(u64::from(plan.heap_windows), std::sync::atomic::Ordering::Relaxed);
            out.warnings.push(format!("{} buffer(s) over a whole heap read through the guest page table", plan.heap_windows));
        }
        // (Review C34: a compute program of waves of 64 whose lane reads would stay within
        // subgroups of 32, lane 63 read as lane 31 of the reader's half, is translated again
        // asking for subgroups of 64 where the device has them, `Spec::wave_sg64`: the reads
        // are then of the wave's lanes. GTA VI's 0x10719c9e00 sums a wave by DPP, reads lanes
        // 31 and 63 and adds them: it got twice the lower half's sum.)
        // First as real waves (each wave a subgroup, every lane of it there with whole masks:
        // the steps of a sum over the wave are the hardware's also where lanes 31 or 63 are
        // off, a partial last wave); where that mode refuses the program, each lane for
        // itself in subgroups of 64 (`DS_WAVE_SG_READS=2`: that alone).
        let wrapped = |o: &Output| o.warnings.iter().any(|w| w.contains("within the 32-lane subgroup"));
        if wave_sg_reads() != 0 && spec.stage == Stage::Compute && spec.wave64 && spec.wave_sg64 && FORCE_WAVE_SG.with(|c| c.get()) == 0 && wrapped(&out) {
            let as_forced = |how: u8| {
                FORCE_WAVE_SG.with(|c| c.set(how));
                let again = translate_as_set(code, plan, spec);
                FORCE_WAVE_SG.with(|c| c.set(0));
                again
            };
            if wave_sg_reads() == 1 {
                if let Ok(real) = as_forced(1) {
                    if real.sg_waves && !wrapped(&real) {
                        return Ok(real);
                    }
                }
            }
            return as_forced(2);
        }
        Ok(out)
    })
}

thread_local! {
    /// The translation in hand is a second one for lane reads that would wrap ([`translate`]):
    /// 1 as real waves though the workgroup holds several, 2 asking for subgroups of 64.
    static FORCE_WAVE_SG: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// `DS_WAVE_SG_READS=0`: no second translation for wrapped lane reads, as before 2026-12-20;
/// 2: never as real waves.
fn wave_sg_reads() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WAVE_SG_READS").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

fn translate_as_set(code: &[Inst], plan: &Plan, spec: &Spec) -> R<Output> {
    // An NGG primitive shader making its own primitives: translated as a workgroup of
    // `mesh::NGG_THREADS` threads, then made a mesh stage (`Spec::ngg_mesh`).
    if spec.ngg_mesh && spec.stage == Stage::Vertex {
        let mut s = spec.clone();
        s.stage = Stage::Compute;
        // (Its draws' triangles assembled, `mesh::NGG_TRI_THREADS`, or points.)
        let tris = s.cs_local_size[0] == mesh::NGG_TRI_THREADS;
        s.cs_local_size = [if tris { mesh::NGG_TRI_THREADS } else { mesh::NGG_THREADS }, 1, 1];
        s.sgpr_pc = None;
        s.base_instance_sgpr = None;
        // (`wave_sg64` on a primitive shader says only that the device gives its mesh stage
        // subgroups of 64: the translation is as before, and one whose wave64 lane reads would
        // stay within subgroups of 32 is made again asking for them, as a compute program's,
        // review C34. GTA VI's face programs read lanes 31 and 63 of a wave of vertices: one
        // eyelid, half a mouth moved.)
        // (A fused pair keeps it: its geometry half counts its output with ballots, right only in
        // real waves, `masked_waves`. So does any program that counts its lanes.)
        let sg64 = if s.fused_back != 0 || mesh::counts_lanes(code, s.wave64) { false } else { std::mem::take(&mut s.wave_sg64) };
        let mut out = translate(code, plan, &s)?;
        let wrapped = out.warnings.iter().any(|w| w.contains("within the 32-lane subgroup"));
        // (Subgroups of 64, each lane for itself: `FORCE_WAVE_SG` 2.)
        if sg64 && wave_sg_reads() != 0 && s.wave64 && wrapped && FORCE_WAVE_SG.with(|c| c.get()) == 0 {
            FORCE_WAVE_SG.with(|c| c.set(2));
            let again = translate(code, plan, &s);
            FORCE_WAVE_SG.with(|c| c.set(0));
            out = again?;
        }
        out.spirv = mesh::ngg_to_mesh(&out.spirv, tris)?;
        return Ok(out);
    }
    if !subgroup_votes_on() {
        return translate_with(code, plan, spec, false);
    }
    // (A barrier in a region subgroups decide for themselves would be a fault of
    // `crate::subvote`'s analysis: then every branch keeps its workgroup vote.)
    match translate_with(code, plan, spec, true) {
        Err(e) if e.contains("subgroups decide for themselves") => {
            let mut out = translate_with(code, plan, spec, false)?;
            out.warnings.push(format!("subgroup votes left out: {e}"));
            Ok(out)
        }
        r => r,
    }
}

/// `translate` with the subgroup-decided branches of `crate::subvote` on or off, whatever
/// `DS_SUBGROUP_VOTES` says (tests of the two forms; on, a region the analysis got wrong is an
/// error here, not a fallback).
pub fn translate_forms(code: &[Inst], plan: &Plan, spec: &Spec, subgroup_votes: bool) -> R<Output> {
    translate_with(code, plan, spec, subgroup_votes)
}

/// Address VGPR `k` of an image instruction (the emulator's way to it).
pub(crate) fn address_vgpr(ins: &Inst, k: u32) -> u32 {
    mem::addr_vgpr(ins, k)
}

/// Whether the program reaches guest memory at addresses only known when it runs
/// (`Output::guest_reads`): GLOBAL without an SGPR base the plan bound, FLAT, or an s_load whose
/// address the plan could not resolve.
pub fn guest_access(code: &[Inst], plan: &Plan) -> bool {
    plan.resources.iter().any(|r| r.runtime) || code.iter().any(|i| reads_guest(i, plan))
}

/// The fixed addresses a program's accesses to guest memory all start from (`Output::hook_loads`):
/// an s_load at an address made of constants (a debugger's or a profiler's hook the title's
/// libraries look for), and s_buffer_loads through the V# it returned. With no memory at those
/// addresses each of them reads 0. Empty: an access whose address comes from elsewhere, or none.
pub fn hook_loads(code: &[Inst], plan: &Plan) -> Vec<u64> {
    if plan.resources.iter().any(|r| r.runtime) {
        return Vec::new();
    }
    let targets: std::collections::HashSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    // (What is known of registers holds along straight code of few kinds of instructions.)
    let mut consts: HashMap<u16, u32> = HashMap::default();
    let mut hooked: std::collections::HashSet<u16> = Default::default();
    let mut found = Vec::new();
    for i in code {
        if targets.contains(&i.pc) {
            consts.clear();
            hooked.clear();
        }
        let name = i.name().unwrap_or("");
        if i.enc == Enc::Smem && (name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")) {
            let (base, d) = (i.smem_sbase(), i.sdst());
            let mut hook = false;
            if reads_guest(i, plan) {
                if i.smem_soffset() != crate::OP_NULL {
                    return Vec::new();
                }
                if name.starts_with("s_load_dword") {
                    let (Some(&lo), Some(&hi)) = (consts.get(&base), consts.get(&(base + 1))) else { return Vec::new() };
                    found.push(((lo as u64 | (hi as u64 & 0xFFFF) << 32) as i64).wrapping_add(i.smem_offset() as i64) as u64 & !3);
                } else if !(base..base + 4).all(|r| hooked.contains(&r)) {
                    return Vec::new();
                }
                hook = true;
            }
            for r in d..d + mem::smem_dwords(name) as u16 {
                consts.remove(&r);
                hooked.remove(&r);
                if hook {
                    hooked.insert(r);
                }
            }
            continue;
        }
        if reads_guest(i, plan) {
            return Vec::new();
        }
        match name {
            "s_mov_b32" => {
                let d = i.sdst();
                consts.remove(&d);
                hooked.remove(&d);
                match (i.w0 & 0xFF) as u16 {
                    crate::OP_LITERAL => consts.extend(i.lit.map(|v| (d, v))),
                    s @ 128..=192 => consts.extend([(d, s as u32 - 128)]),
                    _ => {}
                }
            }
            "s_nop" | "s_waitcnt" => {}
            n if n.starts_with("s_cmp_") || n.starts_with("s_cbranch_") => {}
            _ => {
                consts.clear();
                hooked.clear();
            }
        }
    }
    found
}

/// Whether the instruction reaches guest memory through the page table (`guest_access`).
fn reads_guest(i: &Inst, plan: &Plan) -> bool {
    match i.enc {
        Enc::Global => !plan.inst_res.contains_key(&i.pc),
        Enc::Flat => true,
        // (Ray intersection reads tree nodes at addresses in registers.)
        Enc::Mimg => i.name().is_some_and(|n| n.starts_with("image_bvh")),
        Enc::Smem => i.name().is_some_and(|n| n.starts_with("s_load_dword")) && !plan.inst_load.contains_key(&i.pc) && !plan.inst_res.contains_key(&i.pc) || i.name().is_some_and(|n| n.starts_with("s_buffer_load_dword")) && !plan.inst_res.contains_key(&i.pc),
        _ => false,
    }
}

/// `Output::sampler_images` and `Output::lod_free` of `code` (also for a translation kept across
/// runs, whose store holds neither).
pub fn sampled_images(code: &[Inst], plan: &Plan) -> (Vec<(u32, u32)>, u64) {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut free = 0u64;
    for ins in code {
        let name = ins.name().unwrap_or("");
        if !name.starts_with("image_") {
            continue;
        }
        let Some(&(ri, si)) = plan.inst_res.get(&ins.pc) else { continue };
        if let Some(s) = si {
            if !pairs.contains(&(s as u32, ri as u32)) {
                pairs.push((s as u32, ri as u32));
            }
        }
        if (name.starts_with("image_load") || name.starts_with("image_gather4")) && ri < 64 {
            free |= 1 << ri;
        }
    }
    (pairs, free)
}

fn translate_with(code: &[Inst], plan: &Plan, spec: &Spec, subvotes: bool) -> R<Output> {
    let out = translate_unchecked(code, plan, spec, subvotes)?;
    // (In tests every translation is checked, whatever the test is about.)
    #[cfg(test)]
    wellformed::check(&out.spirv)?;
    Ok(out)
}

/// Whether this program takes the base addresses from its push constants ([`set_base_push`]).
fn uses_pushed_bases(tr: &T) -> bool {
    base_push().is_some_and(|b| !(tr.fresh_header && b.long_from_header))
}

/// Declares the program's one push-constant block (an entry point may use one): a u32 at byte
/// `word` when given; with pushed bases, a mesh stage's words at
/// [`mesh::NGG_PUSH_OFFSET`] (members 0-5, read by `mesh::ngg_to_mesh`, which keeps this block)
/// and the block's address at [`BASE_PUSH_OFFSET`], loaded into `tr.base`. Returns the
/// u32's value. Call in the entry block.
fn push_block(tr: &mut T, word: Option<u32>) -> R<Option<Word>> {
    let bases = uses_pushed_bases(tr);
    let ngg = bases && tr.spec.ngg_mesh;
    if ngg && word.is_some() {
        return Err("a mesh stage's push constants with an SGPR data offset".into());
    }
    let (u32t, u64t) = (tr.t.u32, tr.t.u64);
    // (Members in increasing offset order.)
    let mut members: Vec<(Word, u32)> = Vec::new();
    if let Some(w) = word {
        members.push((u32t, w));
    }
    if ngg {
        members.extend((0..mesh::NGG_PUSH_BYTES / 4).map(|k| (u32t, mesh::NGG_PUSH_OFFSET + 4 * k)));
    }
    let first_base = members.len() as u32;
    if bases {
        members.push((u64t, BASE_PUSH_OFFSET));
    }
    if members.is_empty() {
        return Ok(None);
    }
    // (A struct type of its own: rspirv merges identical ones, and the offsets are this stage's.)
    let st = tr.b.id();
    tr.b.type_struct_id(Some(st), members.iter().map(|m| m.0));
    tr.b.decorate(st, Decoration::Block, []);
    for (k, &(_, off)) in members.iter().enumerate() {
        tr.b.member_decorate(st, k as u32, Decoration::Offset, [Operand::LiteralBit32(off)]);
    }
    let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
    let var = tr.global_var(pt, StorageClass::PushConstant);
    let value = match word {
        Some(_) => {
            let pu = tr.b.type_pointer(None, StorageClass::PushConstant, u32t);
            let z = tr.u(0);
            let p = e(tr.b.access_chain(pu, None, var, [z]))?;
            Some(e(tr.b.load(u32t, None, p, None, []))?)
        }
        None => None,
    };
    if bases {
        let pu = tr.b.type_pointer(None, StorageClass::PushConstant, u64t);
        let i = tr.u(first_base);
        let p = e(tr.b.access_chain(pu, None, var, [i]))?;
        tr.base = Some(e(tr.b.load(u64t, None, p, None, []))?);
    }
    Ok(value)
}

fn translate_unchecked(code: &[Inst], plan: &Plan, spec: &Spec, subvotes: bool) -> R<Output> {
    let resident: BTreeSet<usize> = spec.resources.iter().enumerate().filter_map(|(i, s)| matches!(s, ResSpec::ResidentImage { .. }).then_some(i)).collect();
    let mut normalized;
    let spec = if resident.is_empty() {
        spec
    } else {
        normalized = spec.clone();
        for &i in &resident {
            let r = plan.resources.get(i).ok_or("resident image resource is absent")?;
            if r.kind != ResKind::ImageTable || r.written || spec.learn != Learn::No {
                return Err("resident image requires a read-only table without miss learning".into());
            }
            if let ResSpec::ResidentImage { dim, class } = spec.resources[i] {
                if matches!(dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray | ImageDim::D3OrD2)
                    || matches!(dim, ImageDim::Cube | ImageDim::CubeArray) && code.iter().any(|x| plan.inst_res.get(&x.pc).is_some_and(|u| u.0 == i) && matches!(x.name(), Some("image_load" | "image_load_mip"))) {
                    return Err("unsupported resident image dimension or cube texel alias".into());
                }
                normalized.resources[i] = ResSpec::Image { dim, class, depth: false, order: 0 };
            }
        }
        &normalized
    };

    if code.is_empty() {
        return Err("empty program".into());
    }
    // (GPU-resolved buffers without addresses take their V# from a draw-time snapshot in the
    // address block, `mem::paging::rt_vsharp`; not with front end 2's mirror.)
    if !spec.addresses && (spec.gpu_loads != 0 || spec.gpu_res != 0 && spec.pt_linear) {
        return Err("GPU-resolved chains need device addresses (`Spec::addresses`)".into());
    }
    if let Some(r) = (0..plan.resources.len().min(64)).find(|&r| spec.gpu_res & (1u64 << r) != 0 && (plan.resources[r].atomic || plan.resources[r].kind != ResKind::Buffer)) {
        return Err(format!("GPU-resolved resource {r} is not a buffer read or stored to without atomics"));
    }
    // (A stored one: each store looks its page up and is dropped where the table maps none, as
    // those through a V# in registers are. Not with front end 2's mirror as the table.)
    if spec.pt_linear && let Some(r) = (0..plan.resources.len().min(64)).find(|&r| spec.gpu_res & (1u64 << r) != 0 && plan.resources[r].written) {
        return Err(format!("GPU-resolved resource {r} is written, which the mirror as page table does not take"));
    }
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::ImageQuery);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::Int64);
    b.capability(Capability::Sampled1D);
    b.capability(Capability::Image1D);
    b.capability(Capability::SampledCubeArray);
    b.capability(Capability::ImageCubeArray);
    b.capability(Capability::ImageGatherExtended);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    // (A hull pass reads its indexed draw's index buffer through the guest page table:
    // `tess_hs_inputs`; a domain pass its patches' factors: `tess_ds_inputs`.)
    let tess_reads = tess::Tess::unpack(spec.tess).is_some_and(|t| if t.mode == tess::MODE_HS { matches!(t.index_size, 2 | 4) } else { t.cull });
    let guest_access = guest_access(code, plan) || tess_reads;
    let physical = spec.addresses || spec.gpu_res != 0 || guest_access;
    if physical {
        b.capability(Capability::PhysicalStorageBufferAddresses);
        b.extension("SPV_KHR_physical_storage_buffer");
    }
    let glsl = b.ext_inst_import("GLSL.std.450");
    let addressing = if physical { spirv::AddressingModel::PhysicalStorageBuffer64 } else { spirv::AddressingModel::Logical };
    b.memory_model(addressing, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let u64t = b.type_int(64, 0);
    let v2f = b.type_vector(f32t, 2);
    let v3f = b.type_vector(f32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let v2u = b.type_vector(u32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let v2i = b.type_vector(i32t, 2);
    let v3i = b.type_vector(i32t, 3);
    let v4i = b.type_vector(i32t, 4);
    let t = Types {
        bool_,
        u32: u32t,
        i32: i32t,
        f32: f32t,
        u64: u64t,
        v2f,
        v3f,
        v4f,
        v2u,
        v3u,
        v4u,
        v2i,
        v3i,
        v4i,
        fn_u32: b.type_pointer(None, StorageClass::Function, u32t),
        fn_bool: b.type_pointer(None, StorageClass::Function, bool_),
        sb_u32: b.type_pointer(None, StorageClass::StorageBuffer, u32t),
    };
    let sampler_ty = b.type_sampler();
    // Wave-aggregated appends per subgroup: structured translations only
    // (each subgroup runs the appends' blocks together).
    let structured = {
        let starts = block_starts(code);
        !has_pc_ops(code) && (starts.len() == 1 || matches!(loop_ranges(code, &starts), Some(loops) if !spec.force_dispatcher && (loops.is_empty() || !spec.dispatcher_for_loops)))
    };
    let (sg, sg_why) = match spec.sg_appends {
        false => (Appends::default(), None),
        true if !structured => (Appends::default(), Some("a dispatcher translation")),
        true => match subgroup_appends(code, spec) {
            Ok(a) => (a, None),
            Err(why) => (Appends::default(), Some(why)),
        },
    };
    // Ballots several waves of 32 lanes count and rank (`wave_ranks`): the masks are the waves',
    // so lane reads and elections are the hardware's.
    let ranked = if sg.leaders.is_empty() && structured { wave_ranks(code, spec) } else { None };
    let exact_waves = ranked.is_some();
    let sg = ranked.unwrap_or(sg);
    let (lockstep, one_wave) = lockstep_mode(spec, code, &sg.ballots);
    // A mesh stage's program that needs its waves whole: a joined pair, or one counting its lanes.
    let mesh_waves = spec.ngg_mesh && (spec.fused_back != 0 || mesh::counts_lanes(code, spec.wave64));
    // A single wave in subgroups of 64 whose cross-lane operations they cover: no lockstep.
    let native_partial = spec.stage == Stage::Compute && native_waves() && partial_wave::needs_lanes(code, spec.wave64, spec.cs_local_size);
    let subgroup_exact = spec.wave_sg64 || native_partial && !spec.wave64 && spec.tr_set & tr_set::EXACT_WAVE32 != 0;
    let wave_plan = if (lockstep || native_partial) && (one_wave || native_waves()) && subgroup_exact && !spec.partial && !mesh_waves { wave_subgroup_plan(spec, code, structured, &sg.ballots).ok() } else { None };
    let lockstep = lockstep && wave_plan.is_none();
    // Wave-mask mode for a single wave that reads a lane mask as a value
    // (a ballot it stores or counts); one that reads none runs on votes, as
    // several waves do: each vote one workgroup barrier at a lane-dependent
    // branch, `masked_skip` sparing most, against a ballot at every compare
    // whose mask reaches EXEC or a branch (single-wave passes 2.2x faster at
    // most, the same shots: FINDINGS.md 2026-11-03 early morning).
    let needs_masks = || crate::wavemask::reads_mask_values_except(code, spec.wave64, &sg.ballots) || crate::wavemask::lane_arith_exec(code) || crate::wavemask::lane_patterns(code, spec.wave64);
    // A workgroup of several waves that needs whole masks: each wave one subgroup (of 64 lanes
    // for a wave64, of the 32 every compute program has for a wave32).
    // (A mesh stage's program opens by turning on its lanes: no mask read. One that reads masks
    // as values, a geometry half counting its output with ballots (a text program), runs in real
    // waves where its subgroups are its waves of 64, `Spec::wave_sg64`, or pair waves without
    // those: Gran Turismo 7's text on Metal.)
    // (Pair waves also for lane reads where the waves have parted: only blocks the whole workgroup
    // runs exchange between barriers, `T::wave_read`, and elsewhere a read stayed in its own half.)
    let parted_reads = || {
        spec.wave64
            && !spec.wave_sg64
            && pair_waves_refusal(spec, code, structured, one_wave).is_none()
            && {
                let u = crate::uniform::analyze_with(code, wave_dependent_sgprs(spec), starts_full(spec, code));
                code.iter().any(|i| matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) && !u.is_uniform(i.pc))
            }
    };
    // (And a single wave of 64 started with lanes off that would run in lockstep, as real waves do
    // below: counts of its EXEC took in one lane alone.)
    let parted_pair = one_wave && lockstep && spec.partial && spec.wave64 && !spec.wave_sg64 && pair_waves_refusal(spec, code, structured, one_wave).is_none();
    let masked_waves = spec.stage == Stage::Compute && (!spec.ngg_mesh || (spec.wave_sg64 || spec.pair_waves) && mesh_waves) && !exact_waves && (parted_pair || !one_wave && (needs_masks() || parted_reads()));
    let masked_waves_why = if masked_waves { real_waves_refusal(spec, code, structured, one_wave) } else { None };
    // Without subgroups of 64: each wave a pair of subgroups of 32, where it can be.
    let (pair, pair_why) = match masked_waves_why {
        Some("no subgroups of 64") if spec.pair_waves => match pair_waves_refusal(spec, code, structured, one_wave) {
            None => (true, None),
            why => (false, why),
        },
        _ => (false, None),
    };
    let masked_waves_why = if pair { None } else { masked_waves_why };
    // So does any other program that would run in lockstep: no workgroup barriers for its lanes.
    // (Waves of 32 also where the device has no subgroups of 64 but gives exactly 32 lanes,
    // `Spec::pair_waves`: each is a subgroup there. Until 2026-12-27 these ran in lockstep on
    // Metal, GTA VI's ray packet tracers among them.)
    let waves_are_subgroups = subgroup_exact || !spec.wave64 && spec.pair_waves;
    let real_waves = (masked_waves && masked_waves_why.is_none())
        || (spec.stage == Stage::Compute && !spec.ngg_mesh && lockstep && waves_are_subgroups && real_waves_on() && real_waves_refusal(spec, code, structured, one_wave).is_none());
    let lockstep = lockstep || real_waves;
    let wave_masks = real_waves || lockstep && one_wave && wave_masks_wanted(spec.code_base) && needs_masks();
    // (In wave-mask mode the appends are exact.)
    let sg_why = if wave_masks && !sg.leaders.is_empty() { Some("other masks read as values") } else { sg_why };
    let sg = if wave_masks { Appends::default() } else { sg };
    // Subgroup waves for the programs the runtime lists (`DS_SGWAVE`: others
    // too, by address), where the translation allows.
    let sg_waves_asked = spec.sg_waves || sg_waves_wanted(spec.code_base);
    let sg_waves_why = if !sg_waves_asked {
        None
    } else if !wave_masks {
        Some("not in wave-mask mode")
    } else {
        sg_waves_refusal(spec, code, structured)
    };
    let sg_waves = real_waves || sg_waves_asked && sg_waves_why.is_none();
    let pv_locs = if (spec.barycentric || spec.bary_gs) && spec.stage == Stage::Fragment { per_vertex_locations(code, spec) } else { BTreeSet::new() };
    let bary_io = if spec.bary_gs && !spec.barycentric && !pv_locs.is_empty() { bary_gs_io(code, spec, &pv_locs) } else { None };
    // (Too few free locations for the geometry shader: vertex 0's values.)
    let pv_locs = if spec.barycentric || bary_io.is_some() { pv_locs } else { BTreeSet::new() };
    // Linear (screen-space) interpolation: the reads whose (i, j) are a LINEAR pair; a location
    // read both ways is read per vertex (each read with its own barycentrics) when the device
    // gives them, else perspective-correct as before (the geometry shader's per-vertex
    // locations, `bary_gs_io`, are chosen above).
    let (linear_pcs, linear_locs, pv_locs) = if spec.stage == Stage::Fragment {
        let (pcs, only, mixed) = linear_interps(code, spec);
        let mut pv = pv_locs;
        if spec.barycentric {
            pv.extend(mixed);
        }
        (pcs, only.into_iter().filter(|l| !pv.contains(l)).collect(), pv)
    } else {
        (BTreeSet::new(), BTreeSet::new(), pv_locs)
    };
    let pops = pops_waits(code);
    let mut tr = T {
        b,
        t,
        glsl,
        spec,
        plan,
        sgpr: 0,
        vgpr: 0,
        sregs: Vec::new(),
        vregs: Vec::new(),
        m0_sets: Default::default(),
        rel_reads: Default::default(),
        active_cache: None,
        scc: 0,
        consts: HashMap::default(),
        interface: Vec::new(),
        sgpr_data: 0,
        sgpr_ub: None,
        sgpr_base: None,
        load_offsets: load_offsets(plan),
        res_info: res_info_offset(plan),
        code_base_at: code_base_offset(plan),
        buffers: HashMap::default(),
        images: HashMap::default(),
        image_alts: HashMap::default(),
        image64: Default::default(),
        volatile_loads: false,
        cube_faces: HashMap::default(),
        sampler_res: BTreeSet::new(),
        samplers: HashMap::default(),
        compare_sampler_vars: HashMap::default(),
        sampler_ty,
        bindings: Vec::new(),
        next_binding: 0,
        ngg: None,
        out_pos: None,
        out_clip: [None; 2],
        out_layer: None,
        out_params: HashMap::default(),
        out_mrt: HashMap::default(),
        guest_access,
        has_scratch: code.iter().any(|i| i.enc == Enc::Scratch),
        out_depth: None,
        in_attrs: HashMap::default(),
        per_vertex_locs: pv_locs,
        per_vertex_in: HashMap::default(),
        linear_pcs,
        linear_locs,
        per_vertex_flat: HashMap::default(),
        flat_copy: spec.stage == Stage::Vertex && no_per_vertex() && flat_copy_fits(code),
        bary_io,
        per_vertex_gs: HashMap::default(),
        bary: None,
        frag_coord: None,
        lds: None,
        lds_dev: None,
        lds_locks: None,
        lds_wide: code.iter().any(|i| i.enc == Enc::Ds && !i.ds_gds() && i.name().is_some_and(mem::needs_lds_locks)),
        spill: None,
        spill_slots: lane_spills(spec, code),
        scratch: None,
        gds: None,
        marks: None,
        mark_last: None,
        info_words: HashMap::default(),
        info_at: None,
        lane_id: None,
        local_index: None,
        xchg: None,
        xchg_first: None,
        xchg_ctr: None,
        uniformity: crate::uniform::analyze_with(code, wave_dependent_sgprs(&spec), starts_full(&spec, code)),
        whole_wave: whole_wave_workgroup(spec, code),
        lockstep: false,
        fmt_table: None,
        rt_format: None,
        rt_format_runs: HashMap::default(),
        rt_formats: HashMap::default(),
        vote: None,
        vote_ctr: None,
        present: None,
        last_xchg: None,
        barriers: [0; WHY_N],
        lds_fences: 0,
        sync_starts: Vec::new(),
        sync_steps: None,
        lds_state: 0,
        lane_guard: false,
        masked_skips: 0,
        subvotes: crate::HashMap::default(),
        vote_subgroup: false,
        sub_regions: Vec::new(),
        vcache: HashMap::default(),
        page_runs: HashMap::default(),
        page_spans: HashMap::default(),
        bitcasts: HashMap::default(),
        trinary: None,
        strict_fma: false,
        vcache_block: None,
        sg_lane_var: None,
        sg_size_var: None,
        lane_slots: HashMap::default(),
        image_tables: HashMap::default(),
        runtime_images: HashMap::default(),
        resident_images: resident.clone(),
        resident_variants: HashMap::default(),
        resident_format_masks: None,
        runtime_dir: None,
        runtime_gen: None,
        runtime_heaps: 0,
        heap_vars: HashMap::default(),
        table_offsets: HashMap::default(),
        // In wave-mask mode lane reads and elections are exact.
        own_lane_reads: if wave_masks || exact_waves { BTreeSet::new() } else { atomic_result_reads(code).into_iter().filter(|pc| !sg.results.contains(pc)).collect() },
        first_lane_reads: if wave_masks || exact_waves { HashMap::default() } else { first_lane_reads(code, spec.wave64) },
        elections: if wave_masks { HashMap::default() } else { lane0_elections(code, spec).into_iter().filter(|(pc, _)| !sg.lane0_compares.contains(pc)).collect() },
        sg,
        leader: None,
        known_active: crate::HashSet::default(),
        scalar_only: 0,
        unchecked_res: 0,
        cur_pc: 0,
        in_locs: 0,
        wave_masks,
        sg_waves,
        pair,
        pair_buf: None,
        pair_ctr: None,
        pair_bar: None,
        // (Pair waves ask for no subgroups of 64: their subgroups are the device's 32.)
        wave_sg: wants_wave_subgroups(code, spec) || (wave_plan.is_some() || real_waves && !pair) && spec.wave64 || FORCE_WAVE_SG.with(|c| c.get()) == 2,
        native_wave: wave_plan.is_some() && native_waves(),
        native_group: !one_wave,
        wave_red: HashMap::default(),
        wave_firsts: wave_plan.as_ref().map(|p| p.firsts.clone()).unwrap_or_default(),
        complete: if pair {
            crate::wavemask::complete_masks_exec(code, spec.wave64)
        } else if wave_masks {
            crate::wavemask::complete_masks(code, spec.wave64)
        } else {
            Default::default()
        },
        own_bit: None,
        pops_passed: pops.0,
        pops_adds: pops.1,
        warnings: Vec::new(),
        params: 0,
        mrt_mask: 0,
        pc_var: 0,
        probe_var: None,
        watchdog: None,
        loop_ctr: None,
        wait_ctr: None,
        idle_ctr: None,
        stop_at: None,
        dump_buf: None,
        lod_stats_var: None,
        missed_var: None,
        helper_var: None,
        wg_id: None,
        vertex_ids: None,
        sb_struct: None,
        buffer_binding: HashMap::default(),
        buffer_views: HashMap::default(),
        view_structs: HashMap::default(),
        read_blocks: HashMap::default(),
        scalar_load: false,
        drops_scalar_cache: code.iter().any(|i| matches!(i.name(), Some("s_dcache_inv" | "s_gl1_inv"))),
        buffer_res: HashMap::default(),
        addr_info_at: addr_info_offset(plan),
        addr_vals: HashMap::default(),
        fresh_header: code.len() >= fresh_header_insts(),
        check_addresses: code.len() >= fresh_header_insts(),
        volatile_data: false,
        zero_addr: None,
        base: None,
        bvh_fn: None,
        tests_rays: bvh::tests_rays(code),
        f64_fns: Default::default(),
        bvh_set: None,
        bvh_lists: if bvh::list_end(spec) { bvh::list_reads(code) } else { Default::default() },
        batch_wg: None,
        pt_addr: None,
        mirror_addr: None,
        one_piece: None,
        next_page: None,
        rt_vsharp: None,
        rt_copy: None,
        rt_span: None,
        counts: HashMap::default(),
        consts64: HashMap::default(),
    };
    for n in &plan.notes {
        tr.warn(n.clone());
    }
    // Fragment programs in subgroups of their waves (64 lanes: `wants_wave_subgroups`; 32: the
    // runtime's size for the others): each whole-wave reduction as one subgroup reduction too. Lanes without a fragment are absent from the subgroup and
    // read 0 there, where the hardware's lanes outside EXEC give the operation's identity: a
    // minimum walked to its end found 0 forever (the light lists of Ghost of Yotei and, in waves
    // of 32, Marvel's Wolverine: tiles of a face left black by the loop watchdog).
    // Vertex stages: only a proved independent list's minimum is the lane's own head (on macOS any
    // reduction with dead partials: `vs_reductions_need_proof`). Its
    // steps read lanes 31 and 63, which a
    // subgroup of the driver's packing does not have: Black Flag's depth of plants walks each
    // vertex's list by the wave's least entry, which was never one of its own, so every vertex
    // ran to the loop watchdog (2 s a frame).
    let own = tr.vs_own_lane() && vs_reductions_own();
    if own || spec.stage == Stage::Fragment && (tr.wave_sg || !spec.wave64) {
        let secs: Vec<_> = crate::wavered::find(code, spec.wave64).into_iter().filter(|s| crate::wavered::partials_dead(code, s) && result_scc_ok(code, s) && (!own || !vs_reductions_need_proof() || crate::wavered::minimum_walks_list(code, s))).collect();
        // (With nothing found nothing is declared either: a vertex program then stays as it was. A
        // fragment program has always had the type.)
        let pt = if own && secs.is_empty() { 0 } else { tr.b.type_pointer(None, StorageClass::Private, tr.t.u32) };
        for sec in &secs {
            let var = tr.global_var(pt, StorageClass::Private);
            tr.wave_red.insert(code[sec.input].pc, WaveRed::Input { op: sec.op, vgpr: sec.input_vgpr, var });
            let scc = crate::uniform::writes_scc(&code[sec.result]);
            tr.wave_red.insert(code[sec.result].pc, WaveRed::Result { dst: sec.dst, var, scc: scc && matches!(code[sec.result].base_name(), Some("s_or_b32" | "s_and_b32" | "s_xor_b32")) });
        }
        if own && !secs.is_empty() {
            tr.warn(format!("vertex stage: {} whole-wave reduction(s) as the lane's own value", secs.len()));
        } else if !secs.is_empty() {
            tr.warn(format!("fragment program in subgroups of {}: {} whole-wave reduction(s) as subgroup reductions", if spec.wave64 { 64 } else { 32 }, secs.len()));
        }
    }
    if let Some(p) = &wave_plan {
        let pt = tr.b.type_pointer(None, StorageClass::Private, tr.t.u32);
        for sec in &p.sections {
            let var = tr.global_var(pt, StorageClass::Private);
            tr.wave_red.insert(code[sec.input].pc, WaveRed::Input { op: sec.op, vgpr: sec.input_vgpr, var });
            let scc = crate::uniform::writes_scc(&code[sec.result]);
            tr.wave_red.insert(code[sec.result].pc, WaveRed::Result { dst: sec.dst, var, scc: scc && matches!(code[sec.result].base_name(), Some("s_or_b32" | "s_and_b32" | "s_xor_b32")) });
        }
        tr.warn(format!("a single wave in subgroups of {}, not in lockstep: {} whole-wave reduction(s), {} first-lane read(s)", if spec.wave64 { 64 } else { 32 }, p.sections.len(), p.firsts.len()));
    }
    if let Some(why) = sg_why {
        tr.warn(format!("wave-aggregated appends left as they were ({why})"));
    }
    if let Some(why) = masked_waves_why {
        let pair = pair_why.map(|p| format!("; not as pairs of subgroups: {p}")).unwrap_or_default();
        tr.warn(format!("several waves read lane masks as values, each lane seeing its own bit alone ({why}{pair})"));
    }
    if let Some(why) = sg_waves_why {
        tr.warn(format!("subgroup waves left out ({why})"));
    }
    let mut elected: Vec<u32> = tr.elections.keys().copied().collect();
    elected.sort();
    for pc in elected {
        tr.warn(format!("{pc:#x}: lane-0 election of a wave-aggregated atomic taken by every lane (each appends itself)"));
    }
    // SGPR data buffer (binding base + 0).
    let sgpr_dwords = tess_params_at(plan, spec.learn) + tess_appended_dwords(spec);
    let window = spec.sgpr_ubo == 3 && spec.batched && spec.stage == Stage::Compute;
    let ubo = window || (spec.sgpr_ubo & 1 == 1 && !spec.batched && spec.sgpr_pc.is_none() && sgpr_dwords <= SGPR_UBO_MAX_DWORDS);
    let sd = if ubo { tr.sgpr_ubo_var(if window { SGPR_WINDOW_DWORDS } else { sgpr_dwords }) } else { tr.sb_var() };
    let bnd = tr.alloc_binding(if ubo { BindingKind::SgprUniform } else { BindingKind::SgprData });
    tr.decorate_binding(sd, bnd);
    if !ubo && (spec.addresses || spec.gpu_res != 0 || spec.sgpr_ubo != 0) {
        // Read-only: its loads need not wait for device-pointer stores.
        tr.b.decorate(sd, Decoration::NonWritable, []);
    }
    tr.sgpr_data = sd;
    if ubo {
        tr.sgpr_ub = Some(tr.b.type_pointer(None, StorageClass::Uniform, tr.t.u32));
    }
    if code.iter().any(|i| i.enc == Enc::Ds && i.ds_gds()) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Gds);
        tr.decorate_binding(v, bnd);
        tr.gds = Some(v);
    }
    if spec.write_marks && plan.resources.iter().any(|r| r.written) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Marks);
        tr.decorate_binding(v, bnd);
        tr.marks = Some(v);
    }
    if code.iter().any(|i| i.branch_target().is_some_and(|t| t <= i.pc)) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Watchdog);
        tr.decorate_binding(v, bnd);
        tr.watchdog = Some(v);
    }
    if (spec.dump.is_some() && matches!(spec.stage, Stage::Compute | Stage::Vertex)) || (spec.outlier.is_some() && (matches!(spec.stage, Stage::Vertex) || spec.ngg_mesh)) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Debug);
        tr.decorate_binding(v, bnd);
        tr.dump_buf = Some(v);
    }
    if spec.lod_stats && code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_sample"))) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::LodStats);
        tr.decorate_binding(v, bnd);
        tr.lod_stats_var = Some(v);
    }
    if (0..plan.resources.len()).any(|r| learned_table(plan, r, spec.learn)) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Missed);
        tr.decorate_binding(v, bnd);
        tr.missed_var = Some(v);
    }
    // Images whose instructions select a mip level (bound one view per level
    // when they are storage images).
    let mip_res: BTreeSet<usize> = code
        .iter()
        .filter(|i| matches!(i.name(), Some("image_store_mip" | "image_load_mip")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri))
        .collect();
    // Images with 64-bit atomics: declared R64 (`image_int64_atomics`).
    let atomic64 = image_atomic64_res(code, plan, spec);
    let atomic_float = image_atomic_float_res(code, plan, spec);
    // Images with atomics: declared R32 (a texel pointer needs a 32-bit format).
    let atomic_res: BTreeSet<usize> = code
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_atomic_")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri))
        .collect();
    // Resource bindings in plan order.
    for (i, r) in plan.resources.iter().enumerate() {
        let kind = if resident.contains(&i) { ResKind::RuntimeImage } else { r.kind };
        match (kind, spec.resources.get(i)) {
            (ResKind::RuntimeImage, sp) => {
                // The heap array of its class, in `RUNTIME_SET` (one variable a class for every
                // such resource), and the directory. Dimension: the instructions' own (a T# the
                // CPU never saw); number class: the spec's, else float.
                let first = code.iter().find(|x| x.enc == Enc::Mimg && plan.inst_res.get(&x.pc).is_some_and(|u| u.0 == i));
                let dim = match sp {
                    Some(ResSpec::Image { dim, .. }) => *dim,
                    _ => first.map_or(ImageDim::D2, |x| mem::image::inst_dim(x.mimg_dim())),
                };
                let class = match sp {
                    Some(ResSpec::Image { class, .. }) => *class,
                    _ => NumClass::Float,
                };
                let classes: &[NumClass] = if resident.contains(&i) { &[NumClass::Float, NumClass::Uint, NumClass::Sint] } else { std::slice::from_ref(&class) };
                for &variant in classes {
                    let hc = runtime_heap_class(dim, variant);
                    let (sampled_ty, (sd, arrayed)) = (
                        match variant {
                            NumClass::Float => tr.t.f32,
                            NumClass::Sint => tr.t.i32,
                            NumClass::Uint => tr.t.u32,
                        },
                        match dim {
                            ImageDim::D1 | ImageDim::D2 | ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0),
                            ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0),
                            ImageDim::Cube => (spirv::Dim::DimCube, 0),
                            ImageDim::CubeArray => (spirv::Dim::DimCube, 1),
                            ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1),
                        },
                    );
                    tr.b.extension("SPV_EXT_descriptor_indexing");
                    tr.b.capability(Capability::ShaderNonUniform);
                    tr.b.capability(Capability::SampledImageArrayNonUniformIndexing);
                    let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, 0, 1, spirv::ImageFormat::Unknown, None);
                    let v = match tr.heap_vars.get(&hc) {
                        Some(&v) => v,
                        None => {
                            let n = tr.u(RUNTIME_HEAP_LEN);
                            let arr = tr.b.type_array(img_ty, n);
                            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, arr);
                            let v = tr.global_var(pt, StorageClass::UniformConstant);
                            tr.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(RUNTIME_SET)]);
                            tr.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(1 + hc)]);
                            tr.heap_vars.insert(hc, v);
                            tr.runtime_heaps |= 1 << (1 + hc);
                            v
                        }
                    };
                    tr.runtime_directory();
                    let image = ImageRes { var: v, img_ty, dim, class: variant, storage: false, depth: false, mips: false };
                    if resident.contains(&i) { tr.resident_variants.insert((i, variant), image); }
                    if variant == class { tr.images.insert(i, image); tr.runtime_images.insert(i, hc); }
                }
            }
            (ResKind::Buffer, _) if r.runtime => {
                // (No binding: each access takes the V# from its SGPRs.)
                let v = tr.b.id();
                tr.buffer_res.insert(v, i);
                tr.buffers.insert(i, v);
            }
            (ResKind::Buffer | ResKind::Global, _) if spec.addresses || tr.spec.gpu_res.checked_shr(i as u32).unwrap_or(0) & 1 != 0 => {
                // A placeholder id in place of a variable (`T::buffer_res`).
                let v = tr.b.id();
                tr.bindings.push(Binding::new(u32::MAX, BindingKind::Address(i)));
                tr.buffer_res.insert(v, i);
                tr.buffers.insert(i, v);
            }
            (ResKind::Buffer | ResKind::Global, _) => {
                let v = tr.sb_var();
                let bnd = tr.alloc_binding(BindingKind::Buffer(i));
                tr.decorate_binding(v, bnd);
                // Vector views of the same binding alias it.
                tr.b.decorate(v, Decoration::Aliased, []);
                tr.buffer_binding.insert(v, bnd);
                tr.buffers.insert(i, v);
            }
            (ResKind::Image, Some(ResSpec::Image { dim: ImageDim::D3OrD2, class, depth, .. })) if !r.written => {
                let (class, depth) = (*class, *depth);
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                };
                for (alt, sd, dim) in [(false, spirv::Dim::Dim3D, ImageDim::D3), (true, spirv::Dim::Dim2D, ImageDim::D2)] {
                    let img_ty = tr.b.type_image(sampled_ty, sd, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
                    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                    let v = tr.global_var(pt, StorageClass::UniformConstant);
                    let bnd = tr.alloc_binding(if alt { BindingKind::ImageAlt(i) } else { BindingKind::Image(i) });
                    tr.decorate_binding(v, bnd);
                    let res = ImageRes { var: v, img_ty, dim, class, storage: false, depth, mips: false };
                    if alt {
                        tr.image_alts.insert(i, res);
                    } else {
                        tr.images.insert(i, res);
                    }
                }
            }
            (ResKind::Image, Some(ResSpec::Image { dim, class, depth, .. })) => {
                let (dim, class, depth) = (*dim, *class, *depth);
                // (A float image with 32-bit atomics: its raw bits, `image_atomic_float_res`.)
                // (And one with 64-bit atomics: its texel's two dwords, `image_atomic64_res`. GTA VI's
                // hair keeps the nearest strand's motion vectors by a 64-bit umax on a 32_32_FLOAT
                // image.)
                let class = if class == NumClass::Float && r.written && i < 64 && (atomic_float | atomic64) & (1 << i) != 0 { NumClass::Uint } else { class };
                let wide = i < 64 && atomic64 & (1 << i) != 0;
                let sampled_ty = match class {
                    _ if wide => {
                        tr.b.extension("SPV_EXT_shader_image_int64");
                        tr.b.capability(Capability::Int64ImageEXT);
                        tr.b.capability(Capability::Int64Atomics);
                        tr.image64.insert(i);
                        tr.b.type_int(64, (class == NumClass::Sint) as u32)
                    }
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                };
                // 1D images are 2D images of height 1 on the host (so they can
                // alias other images); coordinates get a zero y component.
                let (sd, arrayed, ms) = match dim {
                    ImageDim::D1 | ImageDim::D2 => (spirv::Dim::Dim2D, 0, 0),
                    ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0, 0),
                    ImageDim::Cube => (spirv::Dim::DimCube, 0, 0),
                    ImageDim::CubeArray => (spirv::Dim::DimCube, 1, 0),
                    ImageDim::D1Array | ImageDim::D2Array => (spirv::Dim::Dim2D, 1, 0),
                    // (Without `ms_real`, multisampled resources are single-sampled images on the
                    // host: a multisampled declaration would not match the image bound. Sample
                    // fetches read level 0, `mem::ms_fetch`. With it they are multisampled.)
                    ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0, tr.spec.ms_real as u32),
                    ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1, tr.spec.ms_real as u32),
                };
                let storage = r.written;
                if ms == 1 && storage {
                    tr.b.capability(Capability::StorageImageMultisample);
                    if arrayed == 1 {
                        tr.b.capability(Capability::ImageMSArray);
                    }
                }
                let mips = storage && spec.mip_views && mip_res.contains(&i);
                let format = match (atomic_res.contains(&i), class) {
                    _ if wide && class == NumClass::Uint => spirv::ImageFormat::R64ui,
                    _ if wide => spirv::ImageFormat::R64i,
                    (false, _) => spirv::ImageFormat::Unknown,
                    (true, NumClass::Uint) => spirv::ImageFormat::R32ui,
                    (true, NumClass::Sint) => spirv::ImageFormat::R32i,
                    (true, NumClass::Float) => spirv::ImageFormat::R32f,
                };
                let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, ms, if storage { 2 } else { 1 }, format, None);
                let var_ty = if mips {
                    // Indexed by each lane's mip operand.
                    tr.b.extension("SPV_EXT_descriptor_indexing");
                    tr.b.capability(Capability::ShaderNonUniform);
                    tr.b.capability(Capability::StorageImageArrayNonUniformIndexing);
                    let n = tr.u(MIP_VIEWS);
                    tr.b.type_array(img_ty, n)
                } else {
                    img_ty
                };
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, var_ty);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let bnd = tr.alloc_binding(if mips {
                    BindingKind::StorageImageMips(i)
                } else if storage {
                    BindingKind::StorageImage(i)
                } else {
                    BindingKind::Image(i)
                });
                tr.decorate_binding(v, bnd);
                tr.images.insert(i, ImageRes { var: v, img_ty, dim, class, storage, depth, mips });
            }
            (ResKind::Sampler, _) => {
                // Bound at first use (`sampler_var`), plain or comparing.
                tr.sampler_res.insert(i);
            }
            (ResKind::ImageTable, Some(ResSpec::Image { dim, class, .. })) => {
                // (Written, its entries are storage images: those records name, so that an index
                // that is none of theirs is known and writes nothing.)
                let storage = r.written;
                if storage && (pick_info_offset(&tr.plan, i).is_none() || atomic_res.contains(&i)) {
                    return Err(format!("image table {i} is written (storage tables without a list of entries, or with atomics, unsupported)"));
                }
                // (Its entries are storage images of one level each.)
                let other = |x: &&Inst| x.enc == Enc::Mimg && plan.inst_res.get(&x.pc).is_some_and(|u| u.0 == i) && !matches!(x.base_name(), Some("image_store" | "image_load" | "image_get_resinfo"));
                if let Some(x) = code.iter().find(other).filter(|_| storage) {
                    return Err(format!("image table {i} is written, and {:#x}: {} cannot use a storage table", x.pc, x.name().unwrap_or("?")));
                }
                let (dim, class) = (*dim, *class);
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                };
                let (sd, arrayed) = match dim {
                    ImageDim::D1 | ImageDim::D2 | ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0),
                    ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0),
                    ImageDim::Cube => (spirv::Dim::DimCube, 0),
                    ImageDim::CubeArray => (spirv::Dim::DimCube, 1),
                    ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1),
                };
                tr.b.extension("SPV_EXT_descriptor_indexing");
                tr.b.capability(Capability::ShaderNonUniform);
                tr.b.capability(if storage { Capability::StorageImageArrayNonUniformIndexing } else { Capability::SampledImageArrayNonUniformIndexing });
                // (With `ms_real` a table of multisampled resources holds multisampled images, as a
                // single one is: the runtime binds each entry's image or a multisampled dummy.)
                let ms = (tr.spec.ms_real && matches!(dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray)) as u32;
                if ms == 1 && storage {
                    tr.b.capability(Capability::StorageImageMultisample);
                    if arrayed == 1 {
                        tr.b.capability(Capability::ImageMSArray);
                    }
                }
                let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, ms, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None);
                let n = tr.u(if storage { IMAGE_TABLE_LEN } else { table_len(&tr.plan, i, spec.learn) });
                let arr = tr.b.type_array(img_ty, n);
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, arr);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let bnd = tr.alloc_binding(if storage { BindingKind::StorageImageArray(i) } else { BindingKind::ImageArray(i) });
                tr.decorate_binding(v, bnd);
                tr.images.insert(i, ImageRes { var: v, img_ty, dim, class, storage, depth: false, mips: false });
                tr.image_tables.insert(i, r.table.ok_or("image table without its load")?);
            }
            (ResKind::Image | ResKind::ImageTable, _) => return Err(format!("image resource {i} has no specialization")),
        }
    }
    // Function.
    let fn_ty = tr.b.type_function(void, []);
    let func = e(tr.b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty))?;
    e(tr.b.begin_block(None))?;
    let arr_s = {
        let n = tr.u(128);
        tr.b.type_array(tr.t.u32, n)
    };
    let arr_v = {
        let n = tr.u(256);
        tr.b.type_array(tr.t.u32, n)
    };
    let p_arr_s = tr.b.type_pointer(None, StorageClass::Function, arr_s);
    let p_arr_v = tr.b.type_pointer(None, StorageClass::Function, arr_v);
    // A file addressed relatively needs to be an array; otherwise one variable per register (zero).
    let relative = |file: &str| code.iter().any(|i| i.name().is_some_and(|n| n.starts_with(file)));
    let (rel_s, rel_v) = (relative("s_movrel"), relative("v_movrel"));
    // (Unless each relative move's M0 has few known values: then they select among their
    // candidate registers, `relative::m0_sets`; arrays went to scratch memory.)
    let mut mixed_registers = false;
    let mut sets = if rel_v && spec.reg_vars { relative::m0_sets(code) } else { None };
    let mut reads = if rel_v && spec.reg_vars && sets.is_none() { relative::read_candidates(code) } else { None };
    if rel_v && spec.reg_vars && sets.is_none() && reads.is_none() && relative_mixed() {
        if let Some((writes, sources)) = relative::mixed(code, |pc| {
            // branch_cond votes over divergent SCC in this mode. A wave's decision is not
            // a comparison fact for every invocation that follows it.
            !(lockstep && !wave_masks && tr.uniformity.divergent_branches.contains(&pc))
        }) {
            mixed_registers = true;
            sets = Some(writes);
            reads = Some(sources);
        }
    }
    let z = tr.u(0);
    if rel_s || !spec.reg_vars {
        tr.sgpr = tr.b.variable(p_arr_s, None, StorageClass::Function, None);
    } else {
        tr.sregs = (0..128).map(|_| tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z))).collect();
    }
    if (rel_v && sets.is_none() && reads.is_none()) || !spec.reg_vars {
        tr.vgpr = tr.b.variable(p_arr_v, None, StorageClass::Function, None);
    } else {
        // The reference array starts zero even with UNDEF_REGS: keep that contract.
        let unset = (mixed_registers || !(undef_regs() && spec.stage == Stage::Compute)).then_some(z);
        tr.vregs = (0..256).map(|_| tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, unset)).collect();
        tr.m0_sets = sets.unwrap_or_default();
        tr.rel_reads = reads.unwrap_or_default();
    }
    tr.scc = tr.b.variable(tr.t.fn_bool, None, StorageClass::Function, None);
    tr.pc_var = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
    if tr.spec.write_marks && tr.spec.marks_lean && !tr.spec.marks_part && !tr.spec.marks_untouched && mark_runs() {
        // (No map word and no page: the first store looks.)
        let none = tr.u(u32::MAX);
        let z = tr.u(0);
        let v = [none, z, none].map(|init| tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(init)));
        tr.mark_last = Some(v);
    }
    if tr.watchdog.is_some() {
        let z = tr.u(0);
        tr.loop_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
        tr.stop_at = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
        // (Structured loops only: the dispatcher knows no headers.)
        // (Those that share out work only with `wait_idle`, which bounds such a loop's idle waves: the
        // longer limit without `watchdog_join` could hold the queue past the driver's timeout in a
        // title not looked at. A poll keeps a join of its own, `poll_join`.)
        if matches!(spec.stage, Stage::Compute) && !has_pc_ops(code) && !spec.force_dispatcher && !spec.dispatcher_for_loops {
            let loops = loop_ranges(code, &block_starts(code)).unwrap_or_default();
            let shares = wait_idle() > 0 && loops.iter().any(|&l| waits_on_others(code, &loops, l));
            if shares || loops.iter().any(|&l| polls(code, &loops, l)) {
                tr.wait_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
            }
            if shares {
                tr.idle_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
            }
        }
    }
    if tr.spec.probe.is_some() {
        let z = tr.u(0);
        tr.probe_var = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    let mut table_pcs: Vec<u32> = tr.image_tables.values().chain(tr.plan.inst_tables.values()).copied().collect();
    table_pcs.sort();
    table_pcs.dedup();
    for pc in table_pcs {
        let z = tr.u(0);
        let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z));
        tr.table_offsets.insert(pc, v);
    }
    // Lockstep mode (see the module documentation).
    tr.lockstep = lockstep;
    if spec.known_active && !spec.partial && !tr.lockstep && !tr.wave_masks && !spec.lane_votes {
        tr.known_active = if tr.whole_wave {
            active::known_active_partial(code, spec.wave64, !tr.sg_waves, &tr.sg)
        } else { active::known_active(code, spec.wave64, !tr.sg_waves, &tr.sg) };
    }
    // Subgroup waves the workgroup fills: where every lane is on.
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    if spec.known_active && tr.sg_waves && !spec.partial {
        if tr.whole_wave {
            tr.known_active = active::wave_active_partial(code, spec.wave64);
        } else if starts_full(spec, code) && threads % if spec.wave64 { 64 } else { 32 } == 0 {
            tr.known_active = active::wave_active(code, spec.wave64);
        }
    }
    if spec.wave64 && spec.stage == Stage::Compute && !tr.sg_waves {
        let z = tr.u(0);
        tr.xchg_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    if tr.pair {
        // (Pair waves' counts of rounds and barriers, `T::pair_xchg`: function variables, so declared here.)
        let z = tr.u(0);
        tr.pair_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
        tr.pair_bar = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    if tr.lockstep {
        // (Subgroup waves vote nowhere: no workgroup memory.)
        if !tr.sg_waves {
            let z = tr.u(0);
            tr.vote_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
            let len = tr.u(6);
            let arr = tr.b.type_array(tr.t.u32, len);
            let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
            tr.vote = Some(tr.global_var(pt, StorageClass::Workgroup));
        }
        tr.uniformity.set_lockstep();
        if subvotes && !tr.wave_masks && !tr.sg_waves {
            tr.subvotes = crate::subvote::plan(code, spec.wave64, structured, &tr.uniformity.divergent_branches);
            tr.sub_regions = code
                .iter()
                .filter(|i| tr.subvotes.get(&i.pc) == Some(&crate::subvote::Form::Subgroup))
                .filter_map(|i| Some((i.pc, i.branch_target()?)))
                .collect();
        }
    }
    if tr.spec.resources.iter().any(|r| matches!(r, ResSpec::Buffer { format: FORMAT_RT, .. })) {
        let n = tr.u(128);
        let arr = tr.b.type_array(tr.t.u32, n);
        let entries: Vec<Word> = (0..128u16).map(|id| tr.u(rt_format_entry(id))).collect();
        let init = tr.b.constant_composite(arr, entries);
        let pt = tr.b.type_pointer(None, StorageClass::Private, arr);
        // (Module scope, with its initializer.)
        let id = tr.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(pt), Some(id), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(init)]);
        tr.b.module_mut().types_global_values.push(inst);
        tr.fmt_table = Some(id);
    }
    for ins in code {
        if let Some((true, vgpr, lane)) = ins.const_lane_op() {
            if !tr.lane_slots.contains_key(&(vgpr as u32, lane)) {
                let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                tr.lane_slots.insert((vgpr as u32, lane), v);
            }
        }
    }
    if !tr.sg.leaders.is_empty() {
        let z = tr.u(0);
        tr.leader = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    tr.sync_starts = sync_starts(&tr, code);
    if !tr.sync_starts.is_empty() {
        let z = tr.u(0);
        tr.sync_steps = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    // The command's SGPR data offset (`Spec::sgpr_pc`), loaded once in the
    // entry block (after its variables), which dominates every read.
    if spec.batched && spec.stage == Stage::Compute {
        // The table's offset (push constant byte 0), this workgroup's entry:
        // its command's SGPR data offset and its x within that command.
        let pc = push_block(&mut tr, Some(0))?.ok_or("no push constant")?;
        let z = tr.u(0);
        let wid = tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None);
        let w = e(tr.b.load(tr.t.v3u, None, wid, None, []))?;
        let gx = e(tr.b.composite_extract(tr.t.u32, None, w, [0]))?;
        // [`BATCH_SINGLE`] set: a dispatch of its own, the value its SGPR
        // data offset (indirect dispatches, ones the runtime does not batch).
        let flag = tr.u(BATCH_SINGLE);
        let low = tr.u(!BATCH_SINGLE);
        let fl = e(tr.b.bitwise_and(tr.t.u32, None, pc, flag))?;
        let single = e(tr.b.i_not_equal(tr.t.bool_, None, fl, z))?;
        let own = e(tr.b.bitwise_and(tr.t.u32, None, pc, low))?;
        let k = tr.u(BATCH_ENTRY_DWORDS);
        let at = e(tr.b.i_mul(tr.t.u32, None, gx, k))?;
        let at = e(tr.b.i_add(tr.t.u32, None, at, pc))?;
        let at = e(tr.b.select(tr.t.u32, None, single, z, at))?;
        let one = tr.u(1);
        let at1 = e(tr.b.i_add(tr.t.u32, None, at, one))?;
        let base = tr.sgpr_raw(at)?;
        let local = tr.sgpr_raw(at1)?;
        let base = e(tr.b.select(tr.t.u32, None, single, own, base))?;
        let local = e(tr.b.select(tr.t.u32, None, single, gx, local))?;
        tr.sgpr_base = Some(base);
        tr.batch_wg = Some((local, w));
    } else if spec.batched && spec.stage == Stage::Vertex {
        // A batched draw: the table's offset (push constant byte 0), this
        // draw's entry by its draw index (DrawParameters is core in SPIR-V
        // 1.3): its SGPR data offset, and the pixel stage's for the varying.
        tr.b.capability(Capability::DrawParameters);
        let pc = push_block(&mut tr, Some(0))?.ok_or("no push constant")?;
        let dv = tr.input(tr.t.u32, Some(BuiltIn::DrawIndex), None);
        let di = e(tr.b.load(tr.t.u32, None, dv, None, []))?;
        let k = tr.u(BATCH_DRAW_ENTRY_DWORDS);
        let at = e(tr.b.i_mul(tr.t.u32, None, di, k))?;
        let at = e(tr.b.i_add(tr.t.u32, None, at, pc))?;
        let one = tr.u(1);
        let at1 = e(tr.b.i_add(tr.t.u32, None, at, one))?;
        let own = tr.sgpr_raw(at)?;
        let ps = tr.sgpr_raw(at1)?;
        tr.sgpr_base = Some(own);
        let out = tr.output(tr.t.u32, None, Some(BATCH_VARYING));
        ok(tr.b.store(out, ps, None, []))?;
    } else if spec.batched && spec.stage == Stage::Fragment {
        // A batched draw's pixel stage: its SGPR data offset from the
        // vertex stage (not when one of its own inputs is that location:
        // the runtime then prepares the pair unbatched).
        if spec.ps_inputs.iter().any(|i| i.default.is_none() && i.param as u32 == BATCH_VARYING) {
            return Err(format!("a batched pixel stage reads parameter {BATCH_VARYING}, the batched draw's varying"));
        }
        let v = tr.input(tr.t.u32, None, Some(BATCH_VARYING));
        tr.b.decorate(v, Decoration::Flat, []);
        tr.sgpr_base = Some(e(tr.b.load(tr.t.u32, None, v, None, []))?);
        push_block(&mut tr, None)?;
    } else if let Some(off) = spec.sgpr_pc {
        tr.sgpr_base = Some(push_block(&mut tr, Some(off))?.ok_or("no push constant")?);
    } else {
        // (Only the bases, where they're pushed.)
        push_block(&mut tr, None)?;
    }
    // (`T::info_word`: from here the data's offset is known, and everything after is led to
    // from here.)
    if let (Some(f), Some(block)) = (tr.b.selected_function(), tr.b.selected_block()) {
        let at = tr.b.module_ref().functions[f].blocks[block].instructions.len();
        tr.info_at = Some((f, block, at));
    }
    // Initial state: all registers defined (zero), this lane active.
    let f = tr.bool_c(false);
    tr.set_scc(f)?;
    let zero = tr.u(0);
    if tr.sregs.is_empty() {
        let zs = tr.b.constant_null(arr_s);
        ok(tr.b.store(tr.sgpr, zs, None, []))?;
    }
    if tr.vregs.is_empty() {
        let zv = tr.b.constant_null(arr_v);
        ok(tr.b.store(tr.vgpr, zv, None, []))?;
    }
    // EXEC holds this lane's bit (bit 0) only; in wave-mask mode the lanes
    // of the wave (subgroup waves: of the subgroup).
    let (exec_lo, exec_hi) = if tr.pair {
        // (Pair waves: whole waves, every lane on; `start_partial` turns off those past the end.)
        (tr.u(u32::MAX), tr.u(u32::MAX))
    } else if tr.sg_waves {
        let t = tr.bool_c(true);
        tr.subgroup_ballot(t)?
    } else if tr.wave_masks {
        let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let lo = if threads >= 32 { u32::MAX } else { (1u32 << threads) - 1 };
        let hi = if !spec.wave64 || threads <= 32 { 0 } else if threads >= 64 { u32::MAX } else { (1u32 << (threads - 32)) - 1 };
        (tr.u(lo), tr.u(hi))
    } else {
        (tr.u(1), zero)
    };
    tr.set_sreg(crate::OP_EXEC_LO as u32, exec_lo)?;
    tr.set_sreg(crate::OP_EXEC_HI as u32, exec_hi)?;
    // (`Spec::dep_loads`: the program address's high dword shifted right
    // by 16, zero for every user-space address (below 2^47), read twice, the
    // second at an index the first gives, offsets every user SGPR's index.)
    let dep = if spec.dep_loads {
        let hi = tr.code_base_at + 1;
        let eight = tr.u(16);
        let k1 = tr.u(hi);
        let k1 = tr.sgpr_index(k1)?;
        let w1 = tr.sgpr_raw(k1)?;
        let d1 = e(tr.b.shift_right_logical(tr.t.u32, None, w1, eight))?;
        let k2 = tr.u(hi);
        let k2 = e(tr.b.i_add(tr.t.u32, None, k2, d1))?;
        let k2 = tr.sgpr_index(k2)?;
        let w2 = tr.sgpr_raw(k2)?;
        Some(e(tr.b.shift_right_logical(tr.t.u32, None, w2, eight))?)
    } else {
        None
    };
    for i in 0..spec.user_sgprs.min(SGPR_DATA_USER as u16) as u32 {
        let v = match dep {
            Some(d) => {
                let k = tr.u(i);
                let k = e(tr.b.i_add(tr.t.u32, None, k, d))?;
                let k = tr.sgpr_index(k)?;
                tr.sgpr_raw(k)?
            }
            None => tr.sgpr_data(i)?,
        };
        tr.set_sreg(spec.user_base as u32 + i, v)?;
    }
    if spec.fused_back > MERGED {
        let (lo, hi) = pc_address(&mut tr, spec.fused_back)?;
        tr.set_sreg(6, lo)?;
        tr.set_sreg(7, hi)?;
    }
    if spec.addresses || spec.gpu_res != 0 {
        mem::preload_addresses(&mut tr)?;
    } else if spec.bvh_hw && tr.guest_access && !spec.pt_linear && !tr.fresh_header && tr.base.is_none() {
        mem::preload_table(&mut tr)?;
    }
    mem::stage_inputs(&mut tr)?;
    if tr.wave_masks {
        let lane = tr.lane()?;
        let k32 = tr.u(32);
        let k31 = tr.u(31);
        let in_hi = e(tr.b.u_greater_than_equal(tr.t.bool_, None, lane, k32))?;
        let sh = e(tr.b.bitwise_and(tr.t.u32, None, lane, k31))?;
        tr.own_bit = Some((in_hi, sh));
    }
    if let (Some(vote), Some(li)) = (tr.vote, tr.local_index) {
        // Ballot slots start cleared.
        let z = tr.u(0);
        let first = e(tr.b.i_equal(tr.t.bool_, None, li, z))?;
        let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, tr.t.u32);
        tr.guarded(first, &mut |tr| {
            for k in 0..6 {
                let i = tr.u(k);
                let p = e(tr.b.access_chain(p_wg, None, vote, [i]))?;
                ok(tr.b.store(p, z, None, []))?;
            }
            Ok(())
        })?;
        tr.workgroup_barrier(Why::Init)?;
    }
    if tr.pair {
        // Pair waves' exchange slots ([`T::pair_xchg`]), cleared by the invocations whose
        // index they are, before any wave exchanges.
        let li = tr.local_index.ok_or("pair waves without the local index")?;
        let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let words = threads / 32 * PAIR_SLOT;
        let len = tr.u(words);
        let arr = tr.b.type_array(tr.t.u32, len);
        let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
        let buf = tr.global_var(pt, StorageClass::Workgroup);
        tr.pair_buf = Some(buf);
        let z = tr.u(0);
        let inside = e(tr.b.u_less_than(tr.t.bool_, None, li, len))?;
        let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, tr.t.u32);
        tr.guarded(inside, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, buf, [li]))?;
            ok(tr.b.store(p, z, None, []))?;
            Ok(())
        })?;
        tr.workgroup_barrier(Why::Init)?;
    }

    if tr.whole_wave {
        // Scalar instructions and barriers run in added invocations too. Only EXEC starts off.
        let idx = tr.local_index.ok_or("padded workgroup without local index")?;
        let n = tr.u(spec.cs_local_size.iter().map(|&x| x.max(1)).product());
        let on = e(tr.b.u_less_than(tr.t.bool_, None, idx, n))?;
        if tr.sg_waves {
            let (lo, hi) = tr.subgroup_ballot(on)?;
            tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
            tr.set_sreg(crate::OP_EXEC_HI as u32, hi)?;
        } else if !tr.wave_masks {
            let (one, zero) = (tr.u(1), tr.u(0));
            let lo = e(tr.b.select(tr.t.u32, None, on, one, zero))?;
            tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
            tr.set_sreg(crate::OP_EXEC_HI as u32, zero)?;
        }
        // Single-wave mask mode already starts with exactly the guest thread bits.
    }
    if spec.partial && spec.stage == Stage::Compute {
        start_partial(&mut tr)?;
    }

    // Buffers only scalar loads read (`Spec::hw_bounds`: their loads go
    // unchecked; a buffer vector instructions also access keeps its checks,
    // as one binding's range cannot end where both kinds' checks do when
    // its base is off a dword boundary).
    if spec.hw_bounds {
        let (mut scalar, mut other) = (0u64, 0u64);
        for ins in code {
            if let Some(&(r, _)) = plan.inst_res.get(&ins.pc) {
                if r >= 64 {
                    continue;
                }
                let load = ins.enc == Enc::Smem && ins.name().is_some_and(|n| n.starts_with("s_buffer_load_dword") || n.starts_with("s_load_dword"));
                if load {
                    scalar |= 1u64 << r;
                } else {
                    other |= 1u64 << r;
                }
            }
        }
        tr.scalar_only = scalar & !other;
    }

    // Body. (A pixel program with POPS waits on a device with pixel interlock: the whole body is
    // its ordered critical section, begun here at the top level and ended at the return,
    // `pops_ordered`.)
    if !tr.pops_passed.is_empty() {
        let how = if pops_ordered(&tr) { "ordered by pixel interlock" } else { "unordered" };
        tr.warn(format!("POPS wait passed, {how} ({} compares)", tr.pops_passed.len()));
    }
    if pops_ordered(&tr) {
        tr.b.extension("SPV_EXT_fragment_shader_interlock");
        tr.b.capability(Capability::FragmentShaderPixelInterlockEXT);
        ok(tr.b.begin_invocation_interlock_ext())?;
    }
    let starts = block_starts(code);
    if has_pc_ops(code) {
        // Jumps to addresses in SGPRs: only the dispatcher follows them.
        let ops: Vec<String> = code.iter().filter(|i| crate::pcflow::is_pc_op(i)).take(4).map(|i| format!("{:#x}: {}", i.pc, crate::disasm(i))).collect();
        tr.warn(format!("dispatcher translation (calls or computed jumps: {})", ops.join(", ")));
        emit_dispatch_loop(&mut tr, code, &starts)?;
    } else if starts.len() == 1 {
        tr.page_runs = mem::page_runs(code.iter(), &|i| mem::run_load(&tr, i));
        tr.rt_format_runs = mem::format_runs(code.iter());
        for ins in code {
            if ins.is_endpgm() {
                break;
            }
            translate_inst(&mut tr, ins)?;
        }
        emit_return(&mut tr)?;
    } else {
        match loop_ranges(code, &starts) {
            Some(loops) if !spec.force_dispatcher && (loops.is_empty() || !spec.dispatcher_for_loops) => emit_structured(&mut tr, code, &starts, &loops)?,
            _ => {
                tr.warn("dispatcher translation (its loops do not nest)".into());
                emit_dispatch_loop(&mut tr, code, &starts)?;
            }
        }
    }
    ok(tr.b.end_function())?;
    bvh::emit_function(&mut tr)?;
    softf64::emit_functions(&mut tr)?;

    let model = match spec.stage {
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Fragment => ExecutionModel::Fragment,
        Stage::Compute => ExecutionModel::GLCompute,
    };
    let mut iface = tr.interface.clone();
    // Per-primitive inputs (`bary_mesh`) need SPIR-V 1.4, whose entry points list every global
    // variable the stage uses.
    if bary_mesh() && !tr.per_vertex_gs.is_empty() {
        tr.b.set_version(1, 4);
        iface = tr.b.module_ref().types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.operands.first() != Some(&Operand::StorageClass(StorageClass::Function))).filter_map(|i| i.result_id).collect();
    }
    tr.b.entry_point(model, func, "main", iface);
    // Hardware rounds every float multiply and add (v_mad_f32 / v_mac_f32
    // are not fused): keep the driver from contracting them into FMAs, which
    // changes results in the last bit (texture coordinates on texel
    // boundaries select other texels).
    // The multiply-adds, minima, maxima and medians likewise: without the decoration a driver may
    // rewrite them by rules that hold only for ordinary numbers (RADV splits GLSL's Fma into a
    // multiply and an add, and folds medians whose operands may be NaN).
    // (`fma_contract`: none of those, the translation variable.)
    // The conversions to integers left to the device (`alu::native_convert`) too: a driver may
    // take `float(int(x))` for a truncation (Mesa's `~i2f(f2i(a))` rule), and then a NaN stays
    // one where the instructions give 0, and a number past the range is not held at its end.
    let (arith, convert) = (!fma_contract(), alu::native_convert());
    let ids: Vec<Word> = tr
        .b
        .module_ref()
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instructions.iter())
        .filter(|i| match i.class.opcode {
            spirv::Op::FAdd | spirv::Op::FSub | spirv::Op::FMul | spirv::Op::FmaKHR | spirv::Op::ExtInst => arith,
            spirv::Op::ConvertFToS | spirv::Op::ConvertFToU => convert,
            _ => false,
        })
        .filter_map(|i| i.result_id)
        .collect();
    for id in ids {
        tr.b.decorate(id, Decoration::NoContraction, []);
    }
    match spec.stage {
        Stage::Fragment => {
            tr.b.execution_mode(func, ExecutionMode::OriginUpperLeft, []);
            if pops_ordered(&tr) {
                tr.b.execution_mode(func, ExecutionMode::PixelInterlockOrderedEXT, []);
            }
            if tr.out_depth.is_some() {
                tr.b.execution_mode(func, ExecutionMode::DepthReplacing, []);
                match spec.depth_side {
                    DepthSide::Any => {}
                    DepthSide::Less => tr.b.execution_mode(func, ExecutionMode::DepthLess, []),
                    DepthSide::Greater => tr.b.execution_mode(func, ExecutionMode::DepthGreater, []),
                }
            } else if spec.early_tests || (spec.early_ok && !writes_memory(code)) {
                tr.b.execution_mode(func, ExecutionMode::EarlyFragmentTests, []);
            }
        }
        Stage::Compute => {
            let l = if tr.whole_wave { [tr.host_threads(), 1, 1] } else { spec.cs_local_size };
            tr.b.execution_mode(func, ExecutionMode::LocalSize, [l[0].max(1), l[1].max(1), l[2].max(1)]);
        }
        Stage::Vertex => {}
    }
    if barrier_census_on() && tr.barriers.iter().any(|&n| n > 0) {
        let (inb, head) = redundant_barriers(tr.b.module_ref());
        let by: Vec<String> = WHY_NAMES.iter().zip(tr.barriers).filter(|x| x.1 > 0).map(|(n, k)| format!("{n} {k}")).collect();
        let mut votes = String::new();
        if tr.lockstep && !tr.wave_masks {
            let div = &tr.uniformity.divergent_branches;
            let plan = crate::subvote::plan(code, spec.wave64, structured, div);
            let back: Vec<(u32, u32)> = code.iter().filter_map(|i| i.branch_target().filter(|&t| t <= i.pc).map(|t| (t, i.pc))).collect();
            let mut why: std::collections::BTreeMap<&str, (u32, u32)> = std::collections::BTreeMap::new();
            for (k, ins) in code.iter().enumerate() {
                if !div.contains(&ins.pc) || ins.branch_target().is_none() || (masked_skip_on() && masked_skip(code, k).is_some()) {
                    continue;
                }
                let w = match plan.get(&ins.pc) {
                    Some(crate::subvote::Form::Subgroup) => "subgroup",
                    Some(crate::subvote::Form::Always(_)) => "always taken",
                    None => crate::subvote::why_not(code, k, spec.wave64, structured, div, &plan),
                };
                let in_loop = back.iter().any(|&(h, e)| h <= ins.pc && ins.pc <= e);
                let x = why.entry(w).or_default();
                x.0 += 1;
                x.1 += in_loop as u32;
            }
            let list: Vec<String> = why.iter().map(|(w, (n, l))| format!("{w} {n} ({l} in loops)")).collect();
            votes = format!("; votes by form: {}", list.join(", "));
        }
        tr.warnings.push(format!("barrier census: {}; with no memory access since the barrier before (same block {inb}, every predecessor {head}){votes}", by.join(", ")));
    }
    if tr.wave_sg {
        tr.b.module_processed(WAVE_SUBGROUPS_MARK);
    }
    if spirv_counts() {
        print_spirv_counts(&tr, code.len());
    }
    // (Counted: programs with scalar reads, and the long ones left without them, `scalar_reads_line`.)
    if scalar_reads() {
        SCALAR_PROGRAMS[usize::from(!tr.scalar_reads_here())].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let spirv = tr.b.module().assemble();
    let (sampler_images, lod_free) = sampled_images(code, plan);
    let param_mask = tr.out_params.keys().filter(|&&p| p < 32).fold(0u32, |m, &p| m | 1 << p);
    // Batched translations bind the whole ring as their SGPR data (their
    // offsets come from a table): the runtime takes that from `sgpr_pc`.
    let batched = spec.batched;
    let sgpr_pc = if batched { Some(sgpr_pc_offset(spec.stage)) } else { spec.sgpr_pc };
    Ok(Output { spirv, bindings: tr.bindings, params: tr.params, mrt_mask: tr.mrt_mask, param_mask, writes_depth: tr.out_depth.is_some(), warnings: tr.warnings, sgpr_pc, batched, masked_skips: tr.masked_skips, lockstep: tr.lockstep, wave_masks: tr.wave_masks, sg_waves: tr.sg_waves, pair_waves: tr.pair, sg_appends: tr.sg.leaders.len() as u32, known_active: tr.known_active.len() as u32, unchecked_res: tr.unchecked_res, in_mask: tr.in_locs, bary_gs: tr.bary_io, guest_reads: tr.guest_access, hook_loads: hook_loads(code, plan), sampler_images, lod_free, runtime_heaps: tr.runtime_heaps })
}

/// Wave-mask mode for the shader at `addr` (diagnosis: `DS_WAVEMASK=0`
/// disables it, `DS_WAVEMASK=<hex address>[,...]` keeps it for those
/// shaders only).
fn wave_masks_wanted(addr: u64) -> bool {
    match std::env::var("DS_WAVEMASK") {
        Err(_) => true,
        Ok(v) => v.split(',').any(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).is_ok_and(|x| x == addr && x != 0)),
    }
}

/// [`WAVE_SUBGROUPS_MARK`]'s `OpModuleProcessed` string.
pub const WAVE_SUBGROUPS_MARK: &str = "rdna: subgroups of 64 lanes, each a wave";

/// Whether a wave64 pixel program reads lanes of its wave that lanes elsewhere in the wave hold
/// other values of (`v_readlane_b32`, `v_readfirstlane_b32` of lane-dependent values,
/// `v_writelane_b32`): exact only where its subgroups hold the whole wave, 64 lanes, which the
/// module then asks for ([`WAVE_SUBGROUPS_MARK`], [`asks_wave_subgroups`]; a device that cannot
/// give them runs it in its subgroups of 32 as before, each lane reading its own half).
pub fn wants_wave_subgroups(code: &[Inst], spec: &Spec) -> bool {
    if spec.stage != Stage::Fragment || !spec.wave64 || std::env::var("DS_WAVE_SUBGROUPS").ok().as_deref() == Some("0") {
        return false;
    }
    let starts = block_starts(code);
    code.iter().enumerate().any(|(k, i)| match i.base_name() {
        Some("v_writelane_b32") => true,
        Some("v_readlane_b32" | "v_readfirstlane_b32") => !uniform_lane_read(code, &starts, k),
        _ => false,
    })
}

/// Whether a translated module asks for subgroups of 64 lanes ([`wants_wave_subgroups`]): its
/// `OpModuleProcessed` [`WAVE_SUBGROUPS_MARK`], among the debug instructions before the first
/// annotation.
/// Whether a translation declares a variable in `RUNTIME_SET` (its pipeline layout then has
/// the run-time image heap's set there).
pub fn uses_runtime_set(spirv: &[u32]) -> bool {
    const OP_DECORATE: u32 = 71;
    const DESCRIPTOR_SET: u32 = 34;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return false;
    }
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return false;
        }
        if op == OP_DECORATE && wc >= 4 && spirv[i + 2] == DESCRIPTOR_SET && spirv[i + 3] == RUNTIME_SET {
            return true;
        }
        // (Decorations come before the types and functions.)
        if op == 54 {
            return false;
        }
        i += wc;
    }
    false
}

pub fn asks_wave_subgroups(spirv: &[u32]) -> bool {
    const OP_MODULE_PROCESSED: u32 = 330;
    const OP_DECORATE: u32 = 71;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return false;
    }
    let mark = WAVE_SUBGROUPS_MARK.as_bytes();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() || op == OP_DECORATE || (op >= 19 && op <= 39) {
            return false;
        }
        if op == OP_MODULE_PROCESSED {
            let s: Vec<u8> = spirv[i + 1..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
            if s == mark {
                return true;
            }
        }
        i += wc;
    }
    false
}

/// `DS_SGWAVE=<hex,...>`: subgroup waves for these programs too (by code
/// address; diagnosis, e.g. with `rdnadis --translate`).
fn sg_waves_wanted(addr: u64) -> bool {
    match std::env::var("DS_SGWAVE") {
        Err(_) => false,
        Ok(v) => v.split([',', ';']).any(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).is_ok_and(|x| x == addr && x != 0)),
    }
}

/// Why a wave-mask program cannot run as subgroup waves, if it cannot:
/// they are wave64 compute programs translated structured (each subgroup's
/// invocations take its branches together), with no LDS (the waves would
/// address the workgroup's alike) or lane exchange through it, and no
/// s_barrier.
fn sg_waves_refusal(spec: &Spec, code: &[Inst], structured: bool) -> Option<&'static str> {
    if spec.stage != Stage::Compute || !spec.wave64 {
        return Some("not a wave64 compute program");
    }
    if !structured {
        return Some("a dispatcher translation");
    }
    if code.iter().any(|i| i.enc == Enc::Ds) {
        return Some("LDS or a lane exchange through it");
    }
    if code.iter().any(|i| i.base_name() == Some("s_barrier")) {
        return Some("s_barrier");
    }
    None
}

/// Why a workgroup of several waves that reads lane masks as values (or computes with EXEC)
/// cannot run each wave as one subgroup of its size, if it cannot. Where it can, it runs in
/// wave-mask mode as subgroup waves (`T::sg_waves`), and since a subgroup is then exactly a wave,
/// every ballot, count, rank, election and lane read is the hardware's, whatever form the
/// program gives them ([`subgroup_appends`] knows some forms only).
///
/// (Found with an engine's shadow page lists: groups of 256 threads append each wave's threads
/// with one atomic, the lane elected by `s & -s` of a saved mask. Seeing its own bit alone, every
/// lane elected itself and added 64, the list was filled past its end at its creation, and the
/// shadows flickered for the rest of the run.)
fn real_waves_refusal(spec: &Spec, code: &[Inst], structured: bool, one_wave: bool) -> Option<&'static str> {
    if spec.wave64 && !spec.wave_sg64 {
        return Some("no subgroups of 64");
    }
    waves_refusal(spec, code, structured, one_wave)
}

/// What real waves and pair waves both refuse ([`real_waves_refusal`], [`pair_waves_refusal`]).
fn waves_refusal(spec: &Spec, code: &[Inst], structured: bool, one_wave: bool) -> Option<&'static str> {
    if spec.per_lane || spec.lockstep_off {
        return Some("another mode asked for");
    }
    if !one_wave && spec.cs_rsrc2 & (1 << 10) != 0 {
        return Some("the wave's number in its group");
    }
    // (Plain LDS accesses and s_barrier are the hardware's here: `T::lds_order`. A swizzle and a
    // backward permute read another lane of the wave, so of the subgroup.)
    if code.iter().any(|i| i.enc == Enc::Ds && !i.name().is_some_and(|n| plain_lds(n) || matches!(n, "ds_swizzle_b32" | "ds_bpermute_b32"))) {
        return Some("a forward permute or append through LDS");
    }
    (!structured).then_some("a dispatcher translation")
}

/// Why a wave64 workgroup of several waves that needs whole lane masks cannot run each wave as a
/// pair of 32-lane subgroups ([`T::pair`]) where the device has no subgroups of 64, if it cannot:
/// as [`real_waves_refusal`], with these besides. The device must give exactly 32 consecutive
/// invocations a subgroup (`Spec::pair_waves`), and every wave must be whole (two subgroups), so
/// the workgroup a multiple of 64. (A dispatch that ends inside a workgroup, [`Spec::partial`],
/// still runs whole ones, the lanes past its end off in EXEC from the start.)
/// GFX10's DPP, permlane16/x16 and ds_bpermute stay within 32 lanes; v_readlane, v_readfirstlane,
/// ballots and appends go through the pair ([`T::pair_xchg`]).
///
/// (GTA VI's ray tracing library builds its trees with both, a ds_bpermute and workgroups cut
/// short: refused until 2026-12-26, its waves' upper halves missed the lower ones' sums, the
/// trees' links ran in circles, and the walks up them hung the GPU.)
fn pair_waves_refusal(spec: &Spec, code: &[Inst], structured: bool, one_wave: bool) -> Option<&'static str> {
    if !spec.wave64 || spec.wave_sg64 {
        return Some("not a wave64 program without subgroups of 64");
    }
    if !spec.pair_waves {
        return Some("no subgroups of exactly 32");
    }
    if !pair_waves_on() {
        return Some("DS_PAIR_WAVES=0");
    }
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    if threads % 64 != 0 {
        return Some("a wave that is not whole");
    }
    if threads > 1024 {
        return Some("over 32 subgroups");
    }
    // (Appends are whole-wave operations the pair does: `wave_append` over whole masks.)
    let code: Vec<Inst> = code.iter().filter(|i| !(i.enc == Enc::Ds && !i.ds_gds() && i.name().is_some_and(|n| n == "ds_append" || n == "ds_consume"))).cloned().collect();
    waves_refusal(spec, &code, structured, one_wave)
}

/// Words of a pair-wave half's slot: two data words ([`T::pair_xchg`]), then where it waits
/// ([`T::pair_gather`]). A power of two: the other half's slot is the exclusive or.
pub const PAIR_SLOT: u32 = 8;

/// `DS_PAIR_WAVES=0` (diagnosis): no pair waves ([`pair_waves_refusal`]); such programs keep masks
/// each lane sees only its own bit of, as before.
fn pair_waves_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAIR_WAVES").ok().as_deref() != Some("0"))
}

/// `DS_PAIR_MASKS=whole`: pair waves exchange every lane mask between their halves, also those only
/// the lanes themselves read (before 2026-12-29, always; `T::lane_mask`).
fn pair_masks_whole() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAIR_MASKS").ok().as_deref() == Some("whole"))
}

/// `DS_REAL_WAVES=0` (diagnosis; also `rdnadis`): programs that need lockstep keep the portable
/// form, votes and ballots through workgroup memory, where subgroups could be their waves.
fn real_waves_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_REAL_WAVES").ok().as_deref() != Some("0"))
}

/// Whether a DS instruction is an access at each lane's own address (not a lane exchange, an
/// append or an ordered count).
fn plain_lds(name: &str) -> bool {
    !["ds_swizzle", "ds_permute", "ds_bpermute", "ds_append", "ds_consume", "ds_ordered", "ds_gws"].iter().any(|p| name.starts_with(p))
}

/// Why a compute program runs in lockstep mode (diagnosis, the compile bench's
/// `DS_CB_LOCKSTEP_CENSUS`): whether it does, and its triggers as `lockstep_mode` weighs them:
/// LDS, lane masks read as values, and the cross-lane operations in blocks its invocations may
/// not all run ([`divergent_lane_ops`]) by kind (`readlane`, `readfirstlane`, `dpp`,
/// `permlane`, `swizzle`).
pub fn lockstep_census(spec: &Spec, code: &[Inst]) -> String {
    with_tr_set(spec.set_in_force(), || lockstep_census_as_set(spec, code))
}

fn lockstep_census_as_set(spec: &Spec, code: &[Inst]) -> String {
    let (lockstep, one_wave) = lockstep_mode(spec, code, &crate::HashSet::default());
    let uses_lds = code.iter().any(|i| i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")));
    let mask_values = one_wave && !uses_lds && crate::wavemask::reads_mask_values_except(code, spec.wave64, &crate::HashSet::default());
    let mut kinds: std::collections::BTreeMap<&str, usize> = Default::default();
    let ops = divergent_lane_ops(code);
    for i in code.iter().filter(|i| ops.contains(&i.pc)) {
        let k = match (i.base_name(), &i.ext) {
            (_, crate::Ext::Dpp16(_) | crate::Ext::Dpp8(..)) => "dpp",
            (Some("v_readlane_b32"), _) => "readlane",
            (Some("v_readfirstlane_b32"), _) => "readfirstlane",
            (Some("v_permlane16_b32" | "v_permlanex16_b32"), _) => "permlane",
            _ => "swizzle",
        };
        *kinds.entry(k).or_default() += 1;
    }
    let kinds: Vec<String> = kinds.iter().map(|(k, n)| format!("{k}={n}")).collect();
    let cover = sg64_cover(spec, code, &ops);
    let (secs, live_partials, left) = (cover.sections, cover.live_partials, cover.left);
    let left: Vec<String> = left.iter().map(|(k, n)| format!("{k}={n}")).collect();
    format!(
        "lockstep={} one_wave={one_wave} wave64={} lds={uses_lds} mask_values={mask_values} divergent=[{}] sections={} live_partials={live_partials} sg64_left=[{}]",
        lockstep as u8,
        spec.wave64 as u8,
        kinds.join(" "),
        secs.len(),
        left.join(" ")
    ) + &{
        let starts = block_starts(code);
        let structured = !has_pc_ops(code) && (starts.len() == 1 || matches!(loop_ranges(code, &starts), Some(loops) if !spec.force_dispatcher && (loops.is_empty() || !spec.dispatcher_for_loops)));
        format!(" plan=[{}]", wave_subgroup_plan(spec, code, structured, &Default::default()).err().unwrap_or("native"))
    } + &crate::wavered::refusals(code, spec.wave64).iter().map(|(w, at, why)| format!(" refused@{w:#x}:{at:#x}:{}", why.replace(' ', "_"))).collect::<String>()
        + &{
            // Branches a wave takes as one on a condition its lanes differ in (VCC or the
            // condition code, not EXEC): each lane alone takes them for itself.
            let u = crate::uniform::analyze_with(code, wave_dependent_sgprs(spec), starts_full(spec, code));
            let at: Vec<u32> = code
                .iter()
                .filter(|i| u.divergent_branches.contains(&i.pc) && matches!(i.base_name(), Some("s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_scc0" | "s_cbranch_scc1")))
                .map(|i| i.pc)
                .collect();
            format!(" wave_branches={}{}", at.len(), at.first().map_or(String::new(), |pc| format!("@{pc:#x}")))
        }
        + &{
            // First-lane reads by shape whose mask is not proved one ([`ff1_of_masks`]).
            let proved = first_lane_reads_as(code, spec.wave64, true);
            let mut at: Vec<u32> = first_lane_reads_as(code, spec.wave64, false).into_keys().filter(|pc| !proved.contains_key(pc)).collect();
            at.sort();
            format!(" ff1_unproved={}{}", at.len(), at.iter().take(4).map(|pc| format!("@{pc:#x}")).collect::<String>())
        }
}

/// What subgroups of 64 lanes ([`Spec::wave_sg64`]) cover of a single wave's divergent
/// cross-lane operations ([`divergent_lane_ops`], given as `ops`).
pub(crate) struct Sg64Cover {
    /// Whole-wave reductions ([`crate::wavered`]) whose partial values are dead after them, and
    /// how many others there were.
    pub sections: Vec<crate::wavered::Section>,
    pub live_partials: usize,
    /// The divergent first-lane reads outside whole-wave code: exact as the subgroup's first
    /// invocation present.
    pub firsts: crate::HashSet<u32>,
    /// Kinds of the divergent operations covered neither way, and how many.
    pub left: std::collections::BTreeMap<&'static str, usize>,
}

pub(crate) fn sg64_cover(spec: &Spec, code: &[Inst], ops: &[u32]) -> Sg64Cover {
    // The divergent ops that are neither steps of a whole-wave reduction nor exact over the
    // invocations present (DPP without fetch-inactive and first-lane reads, outside whole-wave
    // code) stay in lockstep.
    let all_secs = crate::wavered::find(code, spec.wave64);
    let n_all = all_secs.len();
    let sections: Vec<_> = all_secs.into_iter().filter(|s| crate::wavered::partials_dead(code, s) && result_scc_ok(code, s)).collect();
    let live_partials = n_all - sections.len();
    let in_sec: crate::HashSet<u32> = sections.iter().flat_map(|s| s.steps.iter().map(|&k| code[k].pc)).collect();
    let wide = whole_wave_pcs(code);
    let mut left: std::collections::BTreeMap<&'static str, usize> = Default::default();
    let mut firsts = crate::HashSet::default();
    // (On the device's EXEC, `native_waves`: a lane read at the first lane of a mask, a waterfall
    // loop's, is the first invocation present holding the mask's bit, `T::first_masked_read`.)
    let masked_firsts = if native_waves() { first_lane_reads(code, spec.wave64) } else { HashMap::default() };
    for i in code.iter().filter(|i| ops.contains(&i.pc) && !in_sec.contains(&i.pc)) {
        let present_exact = !wide.contains(&i.pc)
            && match (i.base_name(), &i.ext) {
                (_, crate::Ext::Dpp16(d)) => crate::bits(*d, 18, 1) == 0,
                (_, crate::Ext::Dpp8(_, fi)) => !fi,
                (Some("v_readfirstlane_b32"), _) => {
                    firsts.insert(i.pc);
                    true
                }
                (Some("v_readlane_b32"), _) => masked_firsts.contains_key(&i.pc),
                _ => false,
            };
        if !present_exact {
            let k: &'static str = match (i.base_name(), &i.ext) {
                (_, crate::Ext::Dpp16(_) | crate::Ext::Dpp8(..)) => if wide.contains(&i.pc) { "dpp-wide" } else { "dpp-fi" },
                (Some("v_readlane_b32"), _) => "v_readlane_b32",
                (Some("v_readfirstlane_b32"), _) => "v_readfirstlane_b32",
                (Some("v_writelane_b32"), _) => "v_writelane_b32",
                (Some("v_permlane16_b32"), _) => "v_permlane16_b32",
                (Some("v_permlanex16_b32"), _) => "v_permlanex16_b32",
                (Some(_), _) => "other",
                _ => "?",
            };
            *left.entry(k).or_default() += 1;
        }
    }
    Sg64Cover { sections, live_partials, firsts, left }
}

/// Whether what a section's result instruction leaves in SCC is reproduced from the reduction:
/// s_or / s_and / s_xor set it to `dst != 0`; otherwise every way on from the result must write
/// SCC again, or end the program, before it reads it.
fn result_scc_ok(code: &[Inst], s: &crate::wavered::Section) -> bool {
    let r = &code[s.result];
    if !crate::uniform::writes_scc(r)
        || matches!(r.base_name(), Some("s_or_b32" | "s_and_b32" | "s_xor_b32"))
    {
        return true;
    }
    let cfg = crate::uniform::Cfg::new(code);
    // From instruction `k` to the end of its block: whether SCC is read (or cannot be followed),
    // written again, or still what it was there.
    let run = |k: usize, end: usize| -> Option<bool> {
        for i in &code[k..end] {
            let n = i.base_name().unwrap_or("");
            // (Hints, waits and branches on EXEC or VCC preserve SCC. FP MODE writes do too: every
            // RedOp here is integer, and the original instructions remain in their original order.)
            let keeps = matches!(
                n,
                "s_waitcnt"
                    | "s_nop"
                    | "s_inst_prefetch"
                    | "s_clause"
                    | "s_waitcnt_depctr"
                    | "s_round_mode"
                    | "s_denorm_mode"
                    | "s_branch"
                    | "s_cbranch_execz"
                    | "s_cbranch_execnz"
                    | "s_cbranch_vccz"
                    | "s_cbranch_vccnz"
            );
            if keeps {
                continue;
            }
            if i.is_endpgm() {
                return Some(true);
            }
            let reads = n.starts_with("s_cselect")
                || n.starts_with("s_cmov")
                || matches!(n, "s_addc_u32" | "s_subb_u32")
                || match i.enc {
                    Enc::Sop1 => i.ssrc0() == crate::OP_SCC,
                    Enc::Sop2 | Enc::Sopc => i.ssrc0() == crate::OP_SCC || i.ssrc1() == crate::OP_SCC,
                    Enc::Vop3 | Enc::Vop3p => (0..3).any(|a| i.src(a) == crate::OP_SCC),
                    Enc::Vop1 | Enc::Vop2 | Enc::Vopc => i.src(0) == crate::OP_SCC,
                    _ => false,
                };
            // (Jumps to computed addresses and calls are not followed.)
            let jumps = ["s_setpc", "s_swappc", "s_rfe", "s_call", "s_subvector"].iter().any(|p| n.starts_with(p));
            if n.is_empty() || reads || jumps || i.enc == Enc::Sopp {
                return Some(false);
            }
            if crate::uniform::writes_scc(i) {
                return Some(true);
            }
        }
        None
    };
    let nb = cfg.starts.len();
    let first = cfg.starts.partition_point(|&x| x <= s.result) - 1;
    let (mut seen, mut todo) = (vec![false; nb], vec![(first, s.result + 1)]);
    while let Some((b, k)) = todo.pop() {
        match run(k, cfg.end(b)) {
            Some(false) => return false,
            Some(true) => {}
            None => {
                for &t in &cfg.succ[b] {
                    // (Past the program without its end: not followed.)
                    if t >= nb {
                        return false;
                    }
                    if !std::mem::replace(&mut seen[t], true) {
                        todo.push((t, cfg.starts[t]));
                    }
                }
            }
        }
    }
    true
}

/// A single wave that runs outside lockstep in subgroups of 64 ([`Spec::wave_sg64`]).
pub(crate) struct WavePlan {
    pub sections: Vec<crate::wavered::Section>,
    pub firsts: crate::HashSet<u32>,
}

/// The plan for a single wave whose lockstep comes only from divergent cross-lane operations
/// ([`lockstep_mode`]), when subgroups of 64 cover each of them ([`sg64_cover`]); or why not.
pub(crate) fn wave_subgroup_plan(spec: &Spec, code: &[Inst], structured: bool, ballots: &crate::HashSet<u32>) -> Result<WavePlan, &'static str> {
    let native = native_waves();
    let exact32 = !spec.wave64 && spec.tr_set & tr_set::EXACT_WAVE32 != 0 && partial_wave::needs_lanes(code, false, spec.cs_local_size);
    if !(spec.wave_sg64 || exact32) || spec.stage != Stage::Compute || !spec.wave64 && !native {
        return Err("no exact subgroup width");
    }
    if spec.ngg_mesh {
        return Err("a mesh stage");
    }
    if !structured {
        return Err("a dispatcher translation");
    }
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    let wave: u32 = if spec.wave64 { 64 } else { 32 };
    let padded = whole_wave_workgroup(spec, code);
    let physical = if padded { threads.next_multiple_of(wave) } else { threads };
    if physical > wave {
        // (Each wave one subgroup: its lanes' order is its own, `T::lds_order`, and only the
        // program's s_barrier orders waves, where every invocation must come by.)
        if !native || physical % wave != 0 || spec.cs_rsrc2 & (1 << 10) != 0 {
            return Err("several waves");
        }
        let u = crate::uniform::analyze(code);
        if code.iter().any(|i| i.base_name() == Some("s_barrier") && !u.is_uniform(i.pc)) {
            return Err("several waves, a barrier some may pass by");
        }
    }
    // (The wave's lanes keep their order at LDS through subgroup barriers, `T::lds_order`; appends,
    // ordered counts and GWS are not such accesses.)
    let lds = |i: &Inst| i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"));
    if code.iter().any(|i| lds(i) && !(native && i.name().is_some_and(plain_lds))) {
        return Err("LDS");
    }
    if crate::wavemask::reads_mask_values_except(code, spec.wave64, ballots) {
        return Err("lane masks read as values");
    }
    if native {
        // (Each lane holds its own bit of EXEC, in bit 0: nothing may count it, take its lowest
        // lane, or make it from a pattern of lanes.)
        if crate::wavemask::reads_first_exec(code, spec.wave64) {
            return Err("EXEC read as a value");
        }
        if crate::wavemask::lane_arith_exec(code) {
            return Err("EXEC computed with");
        }
        if crate::wavemask::lane_patterns(code, spec.wave64) {
            return Err("a pattern of lanes");
        }
    }
    let ops = divergent_lane_ops(code);
    if ops.is_empty() && !native {
        return Err("no divergent cross-lane operations");
    }
    let cover = sg64_cover(spec, code, &ops);
    if !cover.left.is_empty() {
        return Err("cross-lane operations subgroups do not cover");
    }
    if padded && !cover.sections.is_empty() {
        // Folded reductions still assume all input lanes started active. Keep subgroup-wave
        // execution as the fallback instead of silently folding a partial input mask.
        return Err("partial initial mask in a folded reduction");
    }
    Ok(WavePlan { sections: cover.sections, firsts: cover.firsts })
}

/// A whole-wave reduction done as one subgroup reduction ([`WavePlan`]): at its input, the
/// reduction of the input VGPR over the invocations present, into `var`; at its result, `var`
/// into `dst` (and SCC as the result's op leaves it, [`result_scc_ok`]).
#[derive(Clone, Copy)]
pub(crate) enum WaveRed {
    Input { op: crate::wavered::RedOp, vgpr: u16, var: Word },
    Result { dst: u16, var: Word, scc: bool },
}

/// Pcs of instructions that may run with EXEC widened past the lanes that reached them: from an
/// EXEC write that may turn lanes on (any but the narrowing saveexec forms and v_cmpx) to the
/// end of its block, unless a move restores EXEC first.
pub fn whole_wave_pcs(code: &[Inst]) -> crate::HashSet<u32> {
    let starts = block_starts(code);
    let mut out = crate::HashSet::default();
    let mut wide = false;
    for i in code {
        if starts.contains(&i.pc) {
            wide = false;
        }
        if wide {
            out.insert(i.pc);
        }
        let n = i.base_name().unwrap_or("");
        let writes_exec = matches!(i.enc, Enc::Sop1 | Enc::Sop2) && i.sdst() == crate::OP_EXEC_LO;
        if writes_exec || n.contains("saveexec") {
            // (Both widths: a wave32's else, `s_andn2_b32 exec_lo, s_saved, exec_lo`, is one.)
            let narrows = matches!(
                n,
                "s_and_saveexec_b64" | "s_and_saveexec_b32" | "s_andn2_b64" | "s_andn2_b32" | "s_and_b64" | "s_and_b32" | "s_andn2_saveexec_b64" | "s_andn2_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_saveexec_b32"
            );
            // (A move back from an SGPR or VCC: the saved EXEC, as the sections restore it and as
            // wave-aggregated appends do after their election, `s_mov_b32 exec_lo, vcc_lo`; a
            // wave32 keeps it in `vcc_hi` as in any other register.)
            let restores = matches!(n, "s_mov_b64" | "s_mov_b32") && i.ssrc0() <= crate::OP_VCC_LO + 1;
            if restores {
                wide = false;
            } else if !narrows {
                wide = true;
            }
        }
    }
    // (2, a candidate: a move from an SGPR or VCC is taken for a restore without proof, as
    // within the block; what lasts past the block is `s_mov exec, -1` and the like.)
    match wide_exec_blocks() {
        0 => {}
        mode => widened_past_block(code, mode == 2, &mut out),
    }
    out
}

/// `DS_WIDE_EXEC_BLOCKS` (off): [`whole_wave_pcs`] follows a widened EXEC past its block
/// ([`widened_past_block`], review C30). 1: a mask moved back to EXEC must be proved the lanes'
/// own (taken after the branches, or a waterfall's kept mask); 2: a move from an SGPR or VCC is
/// taken for a restore, as within the block, and only `s_mov exec, -1` and the like last. Both
/// count only branches that depend on the lane ([`crate::uniform`]). With them 350 and 239 of
/// GTA VI's 1,021 learned compute programs leave the native plan (census 2026-12-20; 18 and 11
/// of its 45 heaviest): their loops set EXEC whole at the merge points of branches the analysis
/// takes for lane-dependent, with first-lane reads behind. No fault is known from the hole, so
/// it is off until the lanes present are followed as a set, block by block.
fn wide_exec_blocks() -> u32 {
    #[cfg(test)]
    if WIDE_EXEC_HERE.with(|c| c.get()) {
        return 1;
    }
    static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_WIDE_EXEC_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[cfg(test)]
thread_local! {
    static WIDE_EXEC_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`whole_wave_pcs`] past the block of the write. Out of lockstep a lane that a branch sends on
/// (its own bit of EXEC or VCC is off) is not there until the branch's target, and a lane that
/// left a loop is not in its later turns: an EXEC write between that may turn such a lane on
/// widens EXEC past the lanes present for everything up to where the outermost such branch
/// comes down (or its loop ends), whichever block that is in. Not a write that gives back a mask
/// taken after those branches (`s_or` or `s_xor exec, exec, s` or a move from `s`, `s` written last by a
/// saveexec, a move from EXEC or a compare, with no way into the code between that passes the
/// taking by): the lanes it turns on were on after the branches, so they are there.
fn widened_past_block(code: &[Inst], moves_restore: bool, out: &mut crate::HashSet<u32>) {
    let is_exec = |r: u16| r == crate::OP_EXEC_LO || r == crate::OP_EXEC_HI;
    // (from, to, loop): a forward branch at `from` to `to` (the code between is skipped), or a
    // loop from its head `from` to the instruction after its backward branch.
    let mut regions: Vec<(u32, u32, bool)> = Vec::new();
    // (Only a branch that depends on the lane parts them, `crate::uniform`: one on a compare of
    // scalars, `s_cmp_lt_u32 s3, s2; s_cbranch_scc0`, sends every lane the same way. A loop
    // parts them when its backward branch does or such a branch leaves it; a jump over an else
    // part when such a branch comes into that part.)
    let divergent = crate::uniform::analyze(code).divergent_branches;
    for (k, i) in code.iter().enumerate() {
        let Some(t) = i.branch_target() else { continue };
        let next = code.get(k + 1).map_or(i.pc + 4, |n| n.pc);
        let parts = if t > i.pc {
            divergent.contains(&i.pc) || i.base_name() == Some("s_branch") && code.iter().any(|b| divergent.contains(&b.pc) && b.branch_target().is_some_and(|bt| i.pc < bt && bt < t))
        } else {
            divergent.contains(&i.pc) || code.iter().any(|b| divergent.contains(&b.pc) && t <= b.pc && b.pc < next && b.branch_target().is_some_and(|bt| bt < t || bt >= next))
        };
        if !parts {
            continue;
        }
        if t > i.pc {
            regions.push((i.pc, t, false));
        } else {
            regions.push((t, next, true));
        }
    }
    if regions.is_empty() {
        return;
    }
    let holds = |&(from, to, lp): &(u32, u32, bool), pc: u32| if lp { from <= pc && pc < to } else { from < pc && pc < to };
    for (k, i) in code.iter().enumerate() {
        let n = i.base_name().unwrap_or("");
        let writes_exec = matches!(i.enc, Enc::Sop1 | Enc::Sop2) && is_exec(i.sdst());
        if !(writes_exec || n.contains("saveexec")) {
            continue;
        }
        let narrows = matches!(
            n,
            "s_and_saveexec_b64" | "s_and_saveexec_b32" | "s_andn2_b64" | "s_andn2_b32" | "s_and_b64" | "s_and_b32" | "s_andn2_saveexec_b64" | "s_andn2_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_saveexec_b32"
        );
        if narrows {
            continue;
        }
        let around: Vec<&(u32, u32, bool)> = regions.iter().filter(|r| holds(r, i.pc)).collect();
        if around.is_empty() {
            continue;
        }
        let saved = match (n, i.enc) {
            // (EXEC with a mask: no lane but EXEC's and the mask's. The exclusive or is a waterfall
            // loop's step to the lanes left, `s_xor_b64 exec, exec, s`.)
            ("s_or_b64" | "s_or_b32" | "s_xor_b64" | "s_xor_b32", Enc::Sop2) if is_exec(i.ssrc0()) && i.ssrc1() < crate::OP_EXEC_LO => Some(i.ssrc1()),
            ("s_or_b64" | "s_or_b32" | "s_xor_b64" | "s_xor_b32", Enc::Sop2) if is_exec(i.ssrc1()) && i.ssrc0() < crate::OP_EXEC_LO => Some(i.ssrc0()),
            ("s_mov_b64" | "s_mov_b32", Enc::Sop1) if i.ssrc0() < crate::OP_EXEC_LO => Some(i.ssrc0()),
            _ => None,
        };
        let given_back = saved.is_some_and(|r| {
            let writes = |x: &Inst| may_write_sgpr(x, r) || n.ends_with("_b64") && may_write_sgpr(x, r + 1);
            // (The mask with lanes taken out of it, `s_andn2 r, r, x`, `s_and r, r, x`: no lane more.)
            let narrows_itself = |x: &Inst| {
                x.enc == Enc::Sop2
                    && x.sdst() == r
                    && match x.base_name() {
                        Some("s_andn2_b64" | "s_andn2_b32") => x.ssrc0() == r,
                        Some("s_and_b64" | "s_and_b32") => x.ssrc0() == r || x.ssrc1() == r,
                        _ => false,
                    }
            };
            // (Where the mask was taken: its last writer that is not such a narrowing.)
            let Some(at) = code[..k].iter().rposition(|x| writes(x) && !narrows_itself(x)) else { return false };
            let w = &code[at];
            let wn = w.base_name().unwrap_or("");
            let of_exec = wn.contains("saveexec") && w.sdst() == r || matches!(wn, "s_mov_b64" | "s_mov_b32") && is_exec(w.ssrc0()) || matches!(w.enc, Enc::Vopc);
            // A loop that keeps its lanes in the mask (a waterfall: `s_mov s, exec` before it; in
            // it `s_andn2 s, s, exec`, `s_mov exec, s`, `s_cbranch_execnz` back): the lanes that
            // go round again are the mask's, the mask only loses lanes in the loop, and there is
            // no other way out of the loop or into it. A lane the mask turns on is in the loop.
            let kept = |&&(head, to, lp): &&(u32, u32, bool)| {
                let inside = |pc: u32| head <= pc && pc < to;
                let Some(back) = code.iter().rposition(|x| inside(x.pc)) else { return false };
                let exec_at_back = code[..back].iter().rev().take_while(|x| inside(x.pc)).find(|x| may_write_sgpr(x, crate::OP_EXEC_LO) || may_write_sgpr(x, crate::OP_EXEC_HI));
                lp && w.pc < head
                    && matches!(code[back].base_name(), Some("s_cbranch_execz" | "s_cbranch_execnz"))
                    && exec_at_back.is_some_and(|x| matches!(x.base_name(), Some("s_mov_b64" | "s_mov_b32")) && x.ssrc0() == r)
                    && code.iter().filter(|x| inside(x.pc)).all(|x| !writes(x) || narrows_itself(x))
                    && code.iter().enumerate().all(|(m, b)| m == back || b.branch_target().is_none_or(|t| inside(b.pc) == inside(t)))
            };
            // (The latest point a lane may have left at: the branches' own pcs, the loops' heads.)
            let left_at = around.iter().filter(|r| !kept(r)).map(|r| r.0).max();
            let back_of_kept = |b: &Inst| around.iter().filter(|r| kept(r)).any(|r| b.branch_target() == Some(r.0) && r.0 <= b.pc && b.pc < r.1);
            // (No way in between the taking and the giving back but from between them.)
            let straight = code.iter().all(|b| b.branch_target().is_none_or(|t| !(w.pc < t && t <= i.pc) || w.pc < b.pc && b.pc < i.pc) || back_of_kept(b));
            of_exec && left_at.is_none_or(|l| w.pc > l) && straight
        });
        let restores = moves_restore && matches!(n, "s_mov_b64" | "s_mov_b32") && i.ssrc0() <= crate::OP_VCC_LO + 1;
        if given_back || restores {
            continue;
        }
        let from = around.iter().filter(|r| r.2).map(|r| r.0).min().map_or(i.pc + 1, |h| h.min(i.pc + 1));
        let to = around.iter().map(|r| r.1).max().unwrap_or(i.pc);
        out.extend(code.iter().filter(|x| from <= x.pc && x.pc < to && x.pc != i.pc).map(|x| x.pc));
    }
}

/// EXEC at the start of a dispatch sized in threads (`Spec::partial`): on in the lanes whose
/// thread lies inside the dispatch, as the hardware starts a partial workgroup.
fn start_partial(tr: &mut T) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let w = tr.wg_id.ok_or("a partial workgroup without its id")?;
    let idx = tr.local_index.ok_or("a partial workgroup without lane indices")?;
    let at = thread_limit_offset(tr.plan);
    let z = tr.u(0);
    let size = tr.spec.cs_local_size.map(|x| x.max(1));
    let mut on = tr.bool_c(true);
    let mut stride = 1;
    for k in 0..3 {
        // (The lane's thread id in this dimension, from its index: x fastest.)
        let (s, n) = (tr.u(stride), tr.u(size[k as usize]));
        let l = e(tr.b.u_div(u, None, idx, s))?;
        let l = e(tr.b.u_mod(u, None, l, n))?;
        stride *= size[k as usize];
        let g = e(tr.b.composite_extract(u, None, w, [k]))?;
        let g = e(tr.b.i_mul(u, None, g, n))?;
        let id = e(tr.b.i_add(u, None, g, l))?;
        let limit = tr.sgpr_data(at + k)?;
        let inside = e(tr.b.u_less_than(bt, None, id, limit))?;
        let none = e(tr.b.i_equal(bt, None, limit, z))?;
        let ok_ = e(tr.b.logical_or(bt, None, inside, none))?;
        on = e(tr.b.logical_and(bt, None, on, ok_))?;
    }
    if tr.whole_wave {
        let n = tr.u(size.iter().product());
        let inside = e(tr.b.u_less_than(bt, None, idx, n))?;
        on = e(tr.b.logical_and(bt, None, on, inside))?;
    }
    let (lo, hi) = if tr.sg_waves {
        tr.subgroup_ballot(on)?
    } else if tr.wave_masks {
        tr.wave_ballot(on)?
    } else {
        let one = tr.u(1);
        (e(tr.b.select(u, None, on, one, z))?, z)
    };
    tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
    tr.set_sreg(crate::OP_EXEC_HI as u32, hi)
}

/// Lockstep mode, and whether the workgroup is a single wave (see the
/// module documentation).
fn lockstep_mode(spec: &Spec, code: &[Inst], sg_ballots: &crate::HashSet<u32>) -> (bool, bool) {
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    let uses_lds = code.iter().any(|i| i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")));
    let uses_lds = uses_lds && (lane_spills_part() < 2 || lane_spills(spec, code).is_empty());
    let one_wave = threads <= if spec.wave64 { 64 } else { 32 };
    let wave_scalars = spec.cs_rsrc2 & (1 << 10) != 0 || code.iter().any(|i| matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")));
    // A single wave that reads lane masks as values (ballots it stores or
    // counts) needs wave-mask mode, which runs in lockstep, with or without
    // LDS (the title's batch culling stores one compare ballot per 32 items);
    // the ballots of appends done per subgroup do not count.
    // (`DS_MASK_VALUES=0`: not for such programs, diagnosis.)
    let mask_values = spec.stage == Stage::Compute
        && one_wave
        && !uses_lds
        && std::env::var("DS_MASK_VALUES").ok().as_deref() != Some("0")
        && (crate::wavemask::reads_mask_values_except(code, spec.wave64, sg_ballots)
            || crate::wavemask::lane_arith_exec(code)
            || crate::wavemask::lane_patterns(code, spec.wave64)
            || crate::wavemask::starts_exec_value(code, spec.wave64));
    // A single wave whose cross-lane operations sit in code its invocations
    // may not all run (since 2026-11-02, when the mask analysis stopped
    // reading unused source fields: such programs left lockstep then).
    // (Several waves of 64 whose lane reads would wrap in subgroups of 32, `translate`'s second
    // translation: as real waves, where each wave's scalars are its subgroup's.)
    let forced = FORCE_WAVE_SG.with(|c| c.get()) == 1 && spec.wave_sg64;
    let divergent_lanes = spec.stage == Stage::Compute && (one_wave || forced) && !uses_lds && !mask_values && !divergent_lane_ops(code).is_empty();
    let lockstep = spec.stage == Stage::Compute
        && (uses_lds || mask_values || divergent_lanes)
        && (one_wave || !wave_scalars || forced)
        && std::env::var("DS_LOCKSTEP").ok().as_deref() != Some("0")
        && !spec.per_lane
        && !spec.lockstep_off
        && !lockstep_off(spec.code_base);
    (lockstep, one_wave)
}

/// What is made of LDS a compute program uses only for its lanes' own register spills
/// ([`crate::lanespill`]). 0: nothing; 1: the slots are private variables, without the barriers
/// that ordered them; 2: also, LDS is then no reason to run in lockstep. `DS_LANE_SPILLS`, else
/// what the backend asked for ([`set_lane_spills`]), else 0 (Vulkan: not measured there).
fn lane_spills_part() -> u32 {
    #[cfg(test)]
    if let Some(v) = LANE_SPILLS_HERE.with(|c| c.get()) {
        return v;
    }
    static SAID: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    SAID.get_or_init(|| std::env::var("DS_LANE_SPILLS").ok().and_then(|v| v.trim().parse().ok()))
        .unwrap_or_else(|| if cfg!(test) { 2 } else { LANE_SPILLS.load(std::sync::atomic::Ordering::Relaxed) })
}

static LANE_SPILLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// A test's own choice of `DS_LANE_SPILLS` (tests run with 2 otherwise).
    static LANE_SPILLS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The backend's choice of `DS_LANE_SPILLS`, made before its first translation. Metal: 2 (nine of
/// Galactic Racer's programs in 24 to 42% less time on an M4 Max, 2026-12-29).
pub fn set_lane_spills(part: u32) {
    LANE_SPILLS.store(part, std::sync::atomic::Ordering::Relaxed);
}

/// [`crate::lanespill::slots`] of a compute program of one wave a workgroup.
fn lane_spills(spec: &Spec, code: &[Inst]) -> crate::HashMap<u32, u32> {
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    let one_wave = threads <= if spec.wave64 { 64 } else { 32 };
    // (A mesh or hull stage run as compute has LDS of its own making.)
    if spec.stage != Stage::Compute || !one_wave || spec.ngg_mesh || spec.tess != 0 || lane_spills_part() == 0 {
        return Default::default();
    }
    crate::lanespill::slots(code, spec.wave64, ((spec.cs_rsrc2 >> 15) & 0x1FF) * 512)
}

/// Whether every lane of the workgroup is on when the program starts: compute, but for a
/// dispatch that may end inside a workgroup ([`Spec::partial`]).
fn starts_full(spec: &Spec, code: &[Inst]) -> bool {
    spec.stage == Stage::Compute && !spec.partial && !whole_wave_workgroup(spec, code)
}

/// SGPRs a program starts with that differ between the waves of its workgroup: an NGG
/// subgroup's merged wave info (s3, its wave in [27:24]) when it runs as a mesh stage
/// (`Spec::ngg_mesh`, `mem::ngg_inputs`). Each wave branches on it as one, the workgroup does not:
/// a block behind such a branch takes no workgroup barrier.
fn wave_dependent_sgprs(spec: &Spec) -> &'static [u16] {
    if spec.ngg_mesh { &[3] } else { &[] }
}

/// Pcs of the cross-lane operations ([`crate::cross_lane`]) in blocks a
/// program's invocations may not all run, lane reads of values every lane
/// holds alike left out: outside lockstep a wave64 reads only its 32-lane
/// subgroup there, and other lanes' values from invocations that may be
/// elsewhere (such single waves run in lockstep).
pub fn divergent_lane_ops(code: &[Inst]) -> Vec<u32> {
    if code.is_empty() {
        return Vec::new();
    }
    let u = crate::uniform::analyze(code);
    let starts = block_starts(code);
    // (`DS_SPILL_LANES=0`: spill-slot reads count, as before 2026-12-12.)
    let slots = if std::env::var("DS_SPILL_LANES").ok().as_deref() == Some("0") { Default::default() } else { crate::wavered::slot_reads(code) };
    code.iter()
        .enumerate()
        .filter(|(k, i)| crate::cross_lane(i) && !u.is_uniform(i.pc) && !uniform_lane_read(code, &starts, *k) && !waterfall_read(code, &starts, *k) && !slots.contains(&i.pc))
        .map(|(_, i)| i.pc)
        .collect()
}

/// Whether the v_readfirstlane_b32 at `code[k]` heads a waterfall loop: it reads VGPR `y` into
/// SGPR `d`; later in its block, with neither written in between, `v_cmp_eq` of `d` and `y`
/// (no modifiers, whole dwords) gives a mask that `s_and_saveexec` makes EXEC; and a later
/// `s_cbranch_execnz` jumps back to `code[k]` or before it. Each round takes one active lane's
/// value and runs the body for the lanes holding it, until no lane is left: correct whichever
/// active lane's value a round takes, so for any wave width and in a block the invocations may
/// not all run (the lane read then reads another invocation that is there, or its own).
fn waterfall_read(code: &[Inst], starts: &BTreeSet<u32>, k: usize) -> bool {
    // (`DS_WATERFALL_LANES=0`: not recognized, as before 2026-12-12, for A/B runs.)
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_WATERFALL_LANES").ok().as_deref() != Some("0")) {
        return false;
    }
    let r = &code[k];
    if r.base_name() != Some("v_readfirstlane_b32") || !matches!(r.ext, crate::Ext::None) || !matches!(r.enc, Enc::Vop1 | Enc::Vop3) {
        return false;
    }
    let (d, y) = (r.vdst(), r.src(0));
    if d > 105 && d != crate::OP_VCC_LO || y < crate::OP_VGPR0 {
        return false;
    }
    let mut mask = None;
    let mut j = k + 1;
    while j < code.len() && !starts.contains(&code[j].pc) {
        let i = &code[j];
        if let Some((m, a, b)) = eq_compare(i) {
            if (a, b) == (d, y) || (a, b) == (y, d) {
                mask = Some(m);
                j += 1;
                break;
            }
        }
        if may_write_sgpr(i, d) || may_write_vgpr(i, y - crate::OP_VGPR0) {
            return false;
        }
        j += 1;
    }
    let Some(m) = mask else { return false };
    let mut saved = false;
    while j < code.len() && !starts.contains(&code[j].pc) {
        let i = &code[j];
        if matches!(i.base_name(), Some("s_and_saveexec_b64" | "s_and_saveexec_b32")) && i.ssrc0() == m {
            saved = true;
            break;
        }
        if may_write_sgpr(i, m) {
            return false;
        }
        j += 1;
    }
    saved && code[j..].iter().any(|i| i.name() == Some("s_cbranch_execnz") && i.branch_target().is_some_and(|t| t <= r.pc))
}

/// Lane reads whose lane is the first set bit of a lane mask: `v_readlane_b32 d, v, L` where,
/// earlier in its block, `s_ff1_i32_b64 L, M` (or `_b32`) wrote L, and neither L nor the mask M
/// changed in between. Returns readlane pc -> M. Waterfall loops walk a mask of the lanes left
/// this way (take the first lane's value, run the lanes holding it, clear them from the mask).
/// M must be proved a lane mask ([`ff1_of_masks`]; review C24): of a number, `s_mov_b32 s8, 32;
/// s_ff1_i32_b32 s9, s8`, the lane is that number's first bit in every lane, and the read stays
/// a read of that lane. In a wave of 64 the scan must be of the whole mask (a wave of 32 scans
/// a pair too, its upper word a constant: `s_mov_b32 s16, exec_lo; s_mov_b32 s17, 0`).
pub fn first_lane_reads(code: &[Inst], wave64: bool) -> HashMap<u32, u16> {
    first_lane_reads_as(code, wave64, ff1_proved())
}

fn first_lane_reads_as(code: &[Inst], wave64: bool, prove: bool) -> HashMap<u32, u16> {
    let starts = block_starts(code);
    let mut out = HashMap::default();
    let proved = if prove { Some(ff1_of_masks(code, wave64)) } else { None };
    for (k, r) in code.iter().enumerate() {
        if r.base_name() != Some("v_readlane_b32") || r.const_lane_op().is_some() {
            continue;
        }
        let l = r.src(1);
        if l > 105 && l != crate::OP_VCC_LO && l != crate::OP_VCC_LO + 1 {
            continue;
        }
        let mut j = k;
        while j > 0 && !starts.contains(&code[j].pc) {
            j -= 1;
            let i = &code[j];
            if i.enc == Enc::Sop1 && matches!(i.base_name(), Some("s_ff1_i32_b64" | "s_ff1_i32_b32")) && i.sdst() == l {
                let m = i.ssrc0();
                let wide = i.base_name() == Some("s_ff1_i32_b64");
                let changed = code[j + 1..k].iter().any(|x| may_write_sgpr(x, m) || wide && may_write_sgpr(x, m + 1));
                if m <= 105 || m == crate::OP_VCC_LO || m == crate::OP_EXEC_LO {
                    if !changed && proved.as_ref().is_none_or(|p| p.contains(&i.pc) && (wide || !wave64)) {
                        out.insert(r.pc, m);
                    }
                }
                break;
            }
            if may_write_sgpr(i, l) {
                break;
            }
        }
    }
    out
}

/// [`first_lane_reads`] with the scanned register proved a lane mask ([`ff1_of_masks`]);
/// `DS_FF1_PROVED=0`: by shape alone, as before 2026-12-20. The proof's first form cost GTA
/// VI's first cutscene ~1.6x the GPU time per frame (diner, GPU busy p50 160 / 146 ms against
/// 93 / 88 one commit before; bisect of 2026-12-20 04:2xZ): it called EXEC a number once a
/// register it had lost was moved into it, so the masks of 23 programs' loops over a wave's
/// lanes (`s_mov_b64 s20, exec_lo` ; `s_ff1_i32_b64 vcc_lo, s20`) were refused and their reads
/// translated as reads of any lane. With EXEC a mask whatever it gets, and a mask narrowed by
/// anything a mask, the proof keeps every first-lane read of the 3,046 programs of that
/// title's store (each at its own wave width; 441 have such reads).
fn ff1_proved() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FF1_PROVED").ok().as_deref() != Some("0"))
}

/// Pcs of the `s_ff1_i32_b64` / `_b32` whose source is a lane mask on every path: a compare's
/// result, EXEC, what a saveexec saved, and moves, bitwise operations and selects of those
/// (with constants), also through a spill slot ([`crate::wavered::slot_reads`]). Anything else
/// an SGPR gets (user data, loads, arithmetic, counts, a constant alone) is a number.
pub(crate) fn ff1_of_masks(code: &[Inst], wave64: bool) -> crate::HashSet<u32> {
    #[derive(Clone, Copy, PartialEq)]
    enum Held {
        Unseen,
        Const,
        Mask,
        Data,
    }
    use Held::*;
    let join = |a: Held, b: Held| match (a, b) {
        (Unseen, x) | (x, Unseen) => x,
        (Data, _) | (_, Data) => Data,
        (Const, Const) => Const,
        _ => Mask,
    };
    let mut out = crate::HashSet::default();
    if !code.iter().any(|i| matches!(i.base_name(), Some("s_ff1_i32_b64" | "s_ff1_i32_b32"))) {
        return out;
    }
    let cfg = crate::uniform::Cfg::new(code);
    let slot_reads = crate::wavered::slot_reads(code);
    let mut slots: HashMap<(u16, u32), usize> = HashMap::default();
    for i in code {
        if let Some((_, g, l)) = i.const_lane_op() {
            let n = slots.len();
            slots.entry((g, l)).or_insert(128 + n);
        }
    }
    let n = 128 + slots.len();
    let nb = cfg.starts.len();
    let mut entry: Vec<Vec<Held>> = vec![vec![Unseen; n]; nb];
    entry[0] = vec![Data; n];
    entry[0][crate::OP_EXEC_LO as usize] = Mask;
    entry[0][crate::OP_EXEC_HI as usize] = Mask;
    // (A source operand: an SGPR, VCC or EXEC by its state, an inline constant or literal.)
    let of = |st: &[Held], op: u16| match op {
        0..=127 => st[op as usize],
        128..=208 | crate::OP_LITERAL => Const,
        _ => Data,
    };
    let step = |st: &mut Vec<Held>, i: &Inst, out: Option<&mut crate::HashSet<u32>>| {
        let name = i.base_name().unwrap_or("");
        let wide = name.ends_with("_b64");
        let put = |st: &mut Vec<Held>, d: u16, lo: Held, hi: Held| {
            if d <= 127 {
                st[d as usize] = lo;
            }
            if wide && d < 127 {
                st[d as usize + 1] = hi;
            }
        };
        if let Some((write, g, l)) = i.const_lane_op() {
            let slot = slots[&(g, l)];
            if write {
                st[slot] = of(st, i.src(0));
            } else {
                let d = i.vdst();
                if d <= 127 {
                    st[d as usize] = if slot_reads.contains(&i.pc) { st[slot] } else { Data };
                }
            }
            return;
        }
        match i.enc {
            Enc::Sop1 if name.contains("saveexec") || name.contains("wrexec") => {
                put(st, i.sdst(), Mask, Mask);
                st[crate::OP_EXEC_LO as usize] = Mask;
                st[crate::OP_EXEC_HI as usize] = Mask;
            }
            Enc::Sop1 if matches!(name, "s_mov_b64" | "s_mov_b32" | "s_not_b64" | "s_not_b32") => {
                let s = i.ssrc0();
                let (lo, hi) = (of(st, s), if s < 127 { of(st, s + 1) } else { of(st, s) });
                put(st, i.sdst(), lo, hi);
            }
            Enc::Sop1 => {
                if let (Some(out), "s_ff1_i32_b64" | "s_ff1_i32_b32") = (out, name) {
                    let s = i.ssrc0();
                    // (The upper word of a pair a wave of 32 scans: a constant, `s_mov_b32 s17, 0`.)
                    if of(st, s) == Mask && (!wide || s < 127 && matches!(of(st, s + 1), Mask | Const)) {
                        out.insert(i.pc);
                    }
                }
                st[i.sdst().min(127) as usize] = Data;
                if matches!(name, "s_mov_fed_b32") || name.ends_with("64") {
                    st[(i.sdst() + 1).min(127) as usize] = Data;
                }
            }
            Enc::Sop2
                if matches!(
                    name.strip_suffix("_b64").or_else(|| name.strip_suffix("_b32")),
                    Some("s_and" | "s_or" | "s_xor" | "s_andn2" | "s_orn2" | "s_nand" | "s_nor" | "s_xnor" | "s_cselect")
                ) =>
            {
                let (a, b) = (i.ssrc0(), i.ssrc1());
                let hi_of = |st: &[Held], s: u16| if s < 127 { of(st, s + 1) } else { of(st, s) };
                // (A mask narrowed by anything is a part of that mask, lanes only: `m & (m - 1)`
                // in a loop over a mask's lanes, a mask and a number of bits. `a & !b` by its
                // first operand alone.)
                let op = name.strip_suffix("_b64").or_else(|| name.strip_suffix("_b32"));
                let meet = |x: Held, y: Held| match op {
                    Some("s_and") if x == Mask || y == Mask => Mask,
                    Some("s_andn2") if x == Mask => Mask,
                    _ => join(x, y),
                };
                let (lo, hi) = (meet(of(st, a), of(st, b)), meet(hi_of(st, a), hi_of(st, b)));
                put(st, i.sdst(), lo, hi);
            }
            // (A compare into EXEC writes no other mask, `wavemask::scalar_writes`.)
            Enc::Vopc | Enc::Vop3 if name.starts_with("v_cmpx_") => {
                st[crate::OP_EXEC_LO as usize] = Mask;
                st[crate::OP_EXEC_HI as usize] = Mask;
            }
            Enc::Vopc | Enc::Vop3 | Enc::Vop2 if crate::wavemask::written_lane_mask(i).is_some() => {
                let d = crate::wavemask::written_lane_mask(i).unwrap();
                if d <= 127 {
                    st[d as usize] = Mask;
                }
                if wave64 && d < 127 {
                    st[d as usize + 1] = Mask;
                }
            }
            Enc::Sopc | Enc::Sopp | Enc::Vop3p | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Exp | Enc::Vintrp => {}
            // (The registers written, each word for itself: `may_write_sgpr` also names the
            // word below, a pair's other half.)
            // (A constant of 16 bits: a pair's upper word in a wave of 32 as `s_mov_b32 s, 0` is.)
            Enc::Sopk if name == "s_movk_i32" => {
                st[i.sdst().min(127) as usize] = Const;
            }
            Enc::Sop2 | Enc::Sopk => {
                let d = i.sdst();
                let two = name.ends_with("64") && !name.starts_with("s_cmp");
                for r in d..=(d + two as u16).min(127) {
                    st[r as usize] = Data;
                }
            }
            _ => {
                for r in crate::wavemask::scalar_writes_of(i, wave64) {
                    if r <= 127 {
                        st[r as usize] = Data;
                    }
                }
            }
        }
    };
    // (EXEC holds lanes whatever was moved into it: a mask restored from a register the proof
    // lost, a spill it does not follow or an operation with a number, is a lane mask again once
    // it is EXEC. GTA VI: `s_mov_b64 s20, exec_lo` before a loop over s20's lanes, after an
    // `s_mov_b64 exec_lo, s24` of such a register: 23 programs lost first-lane reads.)
    let step = |st: &mut Vec<Held>, i: &Inst, out: Option<&mut crate::HashSet<u32>>| {
        step(st, i, out);
        st[crate::OP_EXEC_LO as usize] = Mask;
        st[crate::OP_EXEC_HI as usize] = Mask;
    };
    loop {
        let mut changed = false;
        for b in 0..nb {
            if entry[b].iter().all(|&h| h == Unseen) {
                continue;
            }
            let mut st = entry[b].clone();
            for i in &code[cfg.starts[b]..cfg.end(b)] {
                step(&mut st, i, None);
            }
            for &t in &cfg.succ[b] {
                if t >= nb {
                    continue;
                }
                for r in 0..n {
                    let j = join(entry[t][r], st[r]);
                    if j != entry[t][r] {
                        entry[t][r] = j;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    for b in 0..nb {
        if entry[b].iter().all(|&h| h == Unseen) {
            continue;
        }
        let mut st = entry[b].clone();
        for i in &code[cfg.starts[b]..cfg.end(b)] {
            step(&mut st, i, Some(&mut out));
        }
    }
    out
}

/// A `v_cmp_eq_u32` / `v_cmp_eq_i32` without modifiers on whole dwords: (mask SGPR, src0, src1),
/// in VOPC, SDWA VOPC or VOP3 form.
fn eq_compare(i: &Inst) -> Option<(u16, u16, u16)> {
    if !matches!(i.base_name(), Some("v_cmp_eq_u32" | "v_cmp_eq_i32")) {
        return None;
    }
    match (i.enc, i.ext) {
        (Enc::Vopc, crate::Ext::None) => Some((crate::OP_VCC_LO, i.src(0), i.src(1))),
        (Enc::Vopc, crate::Ext::Sdwa(x)) => {
            let whole = crate::bits(x, 16, 3) == 6 && crate::bits(x, 24, 3) == 6;
            let plain = crate::bits(x, 19, 3) == 0 && crate::bits(x, 27, 3) == 0;
            let a = crate::bits(x, 0, 8) as u16 + if crate::bits(x, 23, 1) != 0 { 0 } else { crate::OP_VGPR0 };
            let b = crate::bits(i.w0, 9, 8) as u16 + if crate::bits(x, 31, 1) != 0 { 0 } else { crate::OP_VGPR0 };
            (whole && plain).then(|| (i.sdwa_sdst().unwrap_or(crate::OP_VCC_LO), a, b))
        }
        (Enc::Vop3, crate::Ext::None) if i.vop3_abs() == 0 && i.vop3_neg() == 0 => Some((i.vdst(), i.src(0), i.src(1))),
        _ => None,
    }
}

/// Whether `i` may write SGPR `r` (or the pair it begins or ends): scalar destinations,
/// compare masks, carry-outs, lane reads; unknown writers count.
pub(crate) fn may_write_sgpr(i: &Inst, r: u16) -> bool {
    scalar_write(i, r, true)
}

/// A write to this word, without the neighbouring word that pointer-pair checks
/// also invalidate. Relative destinations remain conservative.
pub(crate) fn may_write_sgpr_word(i: &Inst, r: u16) -> bool {
    // RDNA CMPX writes EXEC, preserving VCC (often the waterfall's saved lanes).
    if matches!(i.enc, Enc::Vopc | Enc::Vop3) && i.base_name().is_some_and(|n| n.starts_with("v_cmpx")) {
        return (crate::OP_EXEC_LO..crate::OP_EXEC_LO + 2).contains(&r);
    }
    scalar_write(i, r, false)
}

fn scalar_write(i: &Inst, r: u16, neighbour: bool) -> bool {
    let hits = |d: u16, n: u16| d <= r && r < d + n || neighbour && d == r + 1;
    let name = i.base_name().unwrap_or("");
    let wide = |n: &str| if n.ends_with("_b64") || n.ends_with("_u64") || n.ends_with("_i64") || n == "s_bitreplicate_b64_b32" { 2 } else { 1 };
    match i.enc {
        Enc::Sop1 if matches!(name, "s_setpc_b64" | "s_rfe_b64") => false,
        Enc::Sop1 if name.starts_with("s_movreld") => true,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => hits(i.sdst(), wide(name)) || (name.contains("saveexec") || name.contains("wrexec")) && r >= crate::OP_EXEC_LO,
        Enc::Smem => {
            let n = if matches!(name, "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup") { 2 } else { [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map_or(1, |x| x.1) };
            (name.starts_with("s_load") || name.starts_with("s_buffer_load") || name.starts_with("s_mem") || name == "s_get_waveid_in_workgroup") && hits(i.sdst(), n)
        }
        Enc::Sopc | Enc::Sopp => false,
        Enc::Vopc => hits(i.sdwa_sdst().unwrap_or(crate::OP_VCC_LO), 2),
        Enc::Vop2 => name.contains("_co_") && hits(crate::OP_VCC_LO, 2),
        Enc::Vop1 => name.starts_with("v_readfirstlane") && hits(i.vdst(), 1),
        Enc::Vop3 => {
            let kind = crate::vop3_kind(i.op);
            (kind == crate::Vop3Kind::FromVopc && hits(i.vdst(), 2))
                || (i.is_vop3b() && hits(i.vop3_sdst(), 2))
                || (matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") && hits(i.vdst(), 1))
        }
        Enc::Vop3p | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Exp | Enc::Vintrp => false,
    }
}

/// Whether `i` may write VGPR `v`: any vector instruction whose destination range (up to four
/// registers, eight for 64-bit forms) covers it; scalar instructions do not.
pub(crate) fn may_write_vgpr(i: &Inst, v: u16) -> bool {
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem | Enc::Vopc | Enc::Exp => false,
        Enc::Vop1 if i.base_name() == Some("v_readfirstlane_b32") => false,
        Enc::Vop3 if crate::vop3_kind(i.op) == crate::Vop3Kind::FromVopc || matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) => false,
        Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch if !may_return(i) => false,
        // (A swap writes its source as well; M0 may choose any register.)
        _ => i.vdst() <= v && v < i.vdst() + 8 || crate::wavered::swaps(i) && i.src(0) == crate::OP_VGPR0 + v || crate::wavered::writes_by_index(i),
    }
}

/// Memory instructions that write VGPRs: loads, samples and returning atomics.
fn may_return(i: &Inst) -> bool {
    let n = i.base_name().unwrap_or("");
    !(n.contains("store") || n.contains("write") && i.enc == Enc::Ds) || n.contains("_rtn") || i.glc() && n.contains("atomic")
}

/// Whether the lane read at `code[k]` (v_readlane_b32, v_readfirstlane_b32)
/// reads a VGPR whose value every lane holds alike, so that any lane's copy
/// is the one the hardware reads ([`uniform_vgpr`]).
fn uniform_lane_read(code: &[Inst], starts: &BTreeSet<u32>, k: usize) -> bool {
    let i = &code[k];
    if !matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) || !matches!(i.ext, crate::Ext::None) {
        return false;
    }
    let src = i.src(0);
    src >= crate::OP_VGPR0 && uniform_vgpr(code, starts, k, src - crate::OP_VGPR0, 12)
}

/// Whether VGPR `v` holds the same value in every lane where `code[k]`
/// reads it: its last write before `k` within the block computes it from
/// SGPRs, constants and such VGPRs only (a lane-local VALU instruction), or
/// loads it with a buffer load whose address VGPRs are such. Conservative:
/// a write outside the block, any other writer, a 64-bit write whose
/// extent is unclear, or `depth` used up count as lane-dependent.
fn uniform_vgpr(code: &[Inst], starts: &BTreeSet<u32>, k: usize, v: u16, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    // Scalar operands are one value for the wave, but lane masks (VCC,
    // EXEC, SCC and their tests) are each invocation's own outside wave-mask
    // mode: SGPRs s0-s105, M0, inline constants and literals count.
    let src_ok = |op: u16, at: usize| match op {
        0..=105 | crate::OP_M0 | 128..=248 | 255 => true,
        _ if op >= crate::OP_VGPR0 => uniform_vgpr(code, starts, at, op - crate::OP_VGPR0, depth - 1),
        _ => false,
    };
    let mut j = k;
    while j > 0 && !starts.contains(&code[j].pc) {
        j -= 1;
        let w = &code[j];
        let Some(name) = w.base_name() else { return false };
        let valu = matches!(w.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3);
        let load = matches!(w.enc, Enc::Mubuf) && name.starts_with("buffer_load_") && !name.contains("lds");
        if !valu && !load {
            // Scalar instructions, compares, exports and waits write no
            // VGPR; other vector writes (and returning atomics) are not
            // followed: lane-dependent where they may write `v`.
            let writes = matches!(w.enc, Enc::Mtbuf | Enc::Mimg | Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Vintrp | Enc::Vop3p) || w.enc == Enc::Mubuf && name.contains("atomic");
            if writes && w.vdst() <= v && v < w.vdst().saturating_add(4) {
                return false;
            }
            continue;
        }
        if valu && w.enc == Enc::Vop3 && crate::vop3_kind(w.op) == crate::Vop3Kind::FromVopc {
            continue;
        }
        // (Lane reads write an SGPR.)
        if name.starts_with("v_readlane") || name.starts_with("v_readfirstlane") {
            continue;
        }
        let d = w.vdst();
        let n: u16 = if load {
            match ["x4", "xyzw", "x3", "xyz", "x2", "xy"].iter().position(|x| name.ends_with(x)) {
                Some(0 | 1) => 4,
                Some(2 | 3) => 3,
                Some(_) => 2,
                None => 1,
            }
        } else {
            1
        };
        let wide = valu && name.contains("64");
        if wide && (v == d + 1 || v == d) {
            return false;
        }
        if !(d <= v && v < d + n) {
            continue;
        }
        if load {
            let a = crate::OP_VGPR0 + w.buf_vaddr();
            return !(w.buf_idxen() || bits_offen(w)) || src_ok(a, j) && (!(w.buf_idxen() && bits_offen(w)) || src_ok(a + 1, j));
        }
        // A lane-local VALU instruction: its result depends on its sources.
        if !matches!(w.ext, crate::Ext::None) || (w.enc == Enc::Vop3 && w.is_vop3b()) {
            return false;
        }
        if name.starts_with("v_cmp") || name.starts_with("v_writelane") || name.starts_with("v_permlane") || name.starts_with("v_movrel") || name.starts_with("v_swap") || name.starts_with("v_mbcnt") || name.starts_with("v_cndmask") || name.starts_with("v_interp") || name.contains("_co_") || name.contains("_ci_") {
            return false;
        }
        let n_src = match w.enc {
            Enc::Vop1 => 1,
            Enc::Vop2 => 2,
            _ => match crate::vop3_kind(w.op) {
                crate::Vop3Kind::FromVop1 => 1,
                crate::Vop3Kind::FromVop2 => 2,
                _ => 3,
            },
        };
        // VOP2's mac/fma forms also read their destination.
        let acc = name.starts_with("v_mac_") || name.starts_with("v_fmac_");
        return (0..n_src).all(|s| src_ok(w.src(s), j)) && (!acc || uniform_vgpr(code, starts, j, d, depth - 1));
    }
    false
}

/// MUBUF OFFEN (word 0 bit 12).
fn bits_offen(i: &Inst) -> bool {
    (i.w0 >> 12) & 1 != 0
}

/// Diagnosis: `DS_LOCKSTEP_OFF=<hex address>[,...]` translates those
/// shaders without lockstep (and wave-mask) mode, each invocation a wave
/// of one (translations are then keyed by address, as with DS_WAVEMASK;
/// `;` separates too, for run drivers that split their variables at commas).
fn lockstep_off(addr: u64) -> bool {
    match std::env::var("DS_LOCKSTEP_OFF") {
        Err(_) => false,
        Ok(v) => v.split([',', ';']).any(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).is_ok_and(|x| x == addr && x != 0)),
    }
}

const PC_EXIT: u32 = 0xFFFF_FFFF;

/// Branch condition of a conditional SOPP branch (None = always taken).
/// `before` holds the block's instructions before the branch.
fn branch_cond(tr: &mut T, ins: &Inst, before: &[Inst]) -> R<Option<Word>> {
    let name = ins.name().unwrap_or("");
    let bt = tr.t.bool_;
    if tr.lockstep && !tr.wave_masks && tr.uniformity.divergent_branches.contains(&ins.pc) {
        // The wave's decision: EXEC/VCC zero when no lane has its bit; SCC
        // from lane masks is the OR of the lanes' SCC (results != 0), or the
        // AND for equality compares.
        let (lane, all) = match name {
            "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz" => {
                let src = if name.contains("vcc") { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
                let lo = tr.sreg(src)?;
                // (A wave of 32 has VCC_HI for a scalar register of its own.)
                let hi = if tr.spec.wave64 { tr.sreg(src + 1)? } else { tr.u(0) };
                let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
                let z = tr.u(0);
                (e(tr.b.i_not_equal(bt, None, o, z))?, false)
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let all = match before.iter().rev().find(|i| crate::uniform::writes_scc(i)) {
                    Some(w) => {
                        let n = w.name().unwrap_or("");
                        n.starts_with("s_cmp_eq_") || n.starts_with("s_cmpk_eq_")
                    }
                    None => {
                        tr.warn(format!("{:#x}: lane-dependent SCC from another block decided as any-lane", ins.pc));
                        false
                    }
                };
                (tr.get_scc()?, all)
            }
            _ => return Ok(Some(tr.bool_c(false))),
        };
        let wave = if all {
            let not = e(tr.b.logical_not(bt, None, lane))?;
            let any_not = tr.wave_any(not)?;
            e(tr.b.logical_not(bt, None, any_not))?
        } else {
            tr.wave_any(lane)?
        };
        return Ok(Some(match name {
            "s_cbranch_scc1" | "s_cbranch_vccnz" | "s_cbranch_execnz" => wave,
            _ => e(tr.b.logical_not(bt, None, wave))?,
        }));
    }
    Ok(match name {
        "s_branch" => None,
        "s_cbranch_scc0" => {
            let s = tr.get_scc()?;
            Some(e(tr.b.logical_not(bt, None, s))?)
        }
        "s_cbranch_scc1" => Some(tr.get_scc()?),
        "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz" => {
            let src = if name.contains("vcc") { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
            let lo = tr.sreg(src)?;
            let hi = if tr.spec.wave64 { tr.sreg(src + 1)? } else { tr.u(0) };
            let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
            let z = tr.u(0);
            let zero = e(tr.b.i_equal(bt, None, o, z))?;
            // `Spec::lane_votes` (per lane): decided for the 32-lane subgroup
            // as the hardware decides for the wave, so a lane whose EXEC (or
            // VCC: compares leave inactive lanes' bits clear) is empty stays
            // with its subgroup through the region, writing nothing, where
            // cross-lane operations (DPP, permlanes, lane reads after an
            // EXEC-all-lanes save) read it as hardware reads a lane EXEC
            // masked off. Decided per invocation, it left the region and the
            // reads found no value (the froxel fog's light-mask unions took
            // garbage at the volume's right edge, whose lanes skip the work).
            let zero = if tr.spec.lane_votes { tr.subgroup_all(zero)? } else { zero };
            Some(if name.ends_with('z') && !name.ends_with("nz") { zero } else { e(tr.b.logical_not(bt, None, zero))? })
        }
        _ => {
            tr.warn(format!("{:#x}: {name} never taken", ins.pc));
            Some(tr.bool_c(false))
        }
    })
}

/// Starts of the sync blocks of a compute program outside lockstep mode:
/// uniform blocks with an instruction that may place a workgroup barrier
/// (s_barrier, an LDS access, a wave64 v_readlane / v_readfirstlane).
fn sync_starts(tr: &T, code: &[Inst]) -> Vec<u32> {
    if tr.spec.stage != Stage::Compute || tr.lockstep {
        return Vec::new();
    }
    let starts: Vec<u32> = block_starts(code).into_iter().collect();
    if starts.len() <= 1 {
        return Vec::new();
    }
    let barrier = |i: &Inst| match i.base_name() {
        Some("s_barrier") => true,
        Some("v_readlane_b32" | "v_readfirstlane_b32") => tr.spec.wave64,
        _ => i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")),
    };
    let mut out = Vec::new();
    for (bi, &s) in starts.iter().enumerate() {
        let end = starts.get(bi + 1).copied().unwrap_or(u32::MAX);
        if code.iter().any(|i| i.pc >= s && i.pc < end && tr.uniformity.is_uniform(i.pc) && barrier(i)) {
            out.push(s);
        }
    }
    out
}

/// Translates block [start, end) and stores the address of the block to
/// run next (PC_EXIT after s_endpgm) in `pc_var`.
/// A vector instruction that reads and writes only its own lane's registers
/// (and reads SGPRs): no SGPR, VCC or EXEC write (compares, carries, VOP3b,
/// lane reads), no other lane's register (DPP, permlane, writelane). Runs of
/// them share one lane guard (`Spec::lane_guards`).
fn lane_local(ins: &Inst) -> bool {
    if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p) || !matches!(ins.ext, crate::Ext::None | crate::Ext::Sdwa(_)) {
        return false;
    }
    if ins.enc == Enc::Vop3 && ins.is_vop3b() {
        return false;
    }
    let Some(name) = ins.base_name() else { return false };
    !(name.starts_with("v_cmp")
        || name.starts_with("v_readlane")
        || name.starts_with("v_readfirstlane")
        || name.starts_with("v_writelane")
        || name.starts_with("v_permlane")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.contains("_co_")
        || name.contains("_ci_"))
}

/// Whether `ins` can run inside a long lane guard ([`long_run`]): a lane-local instruction, or a
/// buffer or image access at the lane's own address.
fn guard_local(ins: &Inst) -> bool {
    lane_local(ins) || matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg)
}

/// Subgroup waves with whole masks ([`native_masks`]): the run from `code[k]` one lane guard can
/// hold, as indices, and the scalar instructions within it that may run before it (`early`: every
/// lane runs them, so they cannot be in the guard); the index after both. Scalar code is spread
/// between the vector code it has nothing to do with, and cut the guards into pieces of a few
/// instructions, each vector write outside one a select. A scalar instruction moves up past
/// vector instructions, which write no SGPR here, when none of them reads what it writes (an
/// SGPR, the condition code, or VCC's zero flag); a load not past a store.
fn long_run(code: &[Inst], k: usize, end: u32, run: &mut Vec<usize>, early: &mut Vec<usize>) -> usize {
    let mut j = k;
    let mut after = k;
    let mut held: Vec<usize> = Vec::new();
    let mut stores = false;
    while j < code.len() && code[j].pc < end && !code[j].is_endpgm() && code[j].branch_target().is_none() {
        let i = &code[j];
        let n = i.base_name().unwrap_or("");
        if guard_local(i) {
            stores |= n.contains("store") || n.contains("atomic");
            early.append(&mut held);
            run.push(j);
            after = j + 1;
        } else if i.enc == Enc::Sopp && matches!(n, "s_waitcnt" | "s_nop" | "s_inst_prefetch" | "s_clause") {
            // (No order of their own here.)
        } else if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Smem) {
            let pure = match i.enc {
                Enc::Smem => (n.starts_with("s_load") || n.starts_with("s_buffer_load")) && !stores,
                _ => !["setreg", "getreg", "call", "pc_b64", "waitcnt", "movrel", "saveexec", "wrexec", "quadmask", "wqm", "rfe"].iter().any(|p| n.contains(p)) && !n.is_empty(),
            };
            let d = (0..128).filter(|&r| may_write_sgpr(i, r));
            // (What is not an SGPR: the condition code, which a vector instruction reads as an
            // operand, and VCC's zero flag, which a write of VCC changes.)
            let reads = |op: u16| run.iter().any(|&m| crate::wavered::reads_special(&code[m], op));
            let scc = crate::uniform::writes_scc(i) && reads(crate::OP_SCC);
            let vccz = (may_write_sgpr(i, crate::OP_VCC_LO) || may_write_sgpr(i, crate::OP_VCC_LO + 1)) && reads(crate::OP_VCCZ);
            if !pure || scc || vccz || d.into_iter().any(|r| r >= crate::OP_EXEC_LO || run.iter().any(|&m| crate::wavered::reads_sgpr(&code[m], r))) {
                break;
            }
            held.push(j);
        } else {
            break;
        }
        j += 1;
    }
    after
}

/// Shortest run of lane-local instructions given a lane guard of its own
/// (the guard's branch and labels cost about one select's words).
const LANE_GUARD_MIN: usize = 3;

/// Whether `ins` has no effect in a lane EXEC masks off: a lane-local VALU
/// op, a vector memory or LDS access (not GDS) or a wait (`masked_skip`).
/// Whether a program writes memory (buffer, image, flat and global stores
/// and atomics; LDS and scratch stay private): side effects that depth and
/// stencil tests before the shader would leave out for hidden fragments
/// (`Spec::early_ok`).
pub fn writes_memory(code: &[Inst]) -> bool {
    code.iter().any(|ins| {
        let Some(n) = ins.name() else { return false };
        match ins.enc {
            Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global => n.contains("_store") || n.contains("_atomic"),
            Enc::Mimg => n.starts_with("image_store") || n.starts_with("image_atomic"),
            Enc::Ds => ins.ds_gds(),
            _ => false,
        }
    })
}

fn exec_masked(ins: &Inst) -> bool {
    match ins.enc {
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => true,
        Enc::Ds => !ins.ds_gds(),
        Enc::Sopp => matches!(ins.name(), Some("s_waitcnt" | "s_nop" | "s_inst_prefetch")),
        _ => lane_local(ins),
    }
}

/// Why a workgroup barrier is there (`T::barrier`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    /// Ballot slots cleared at the start.
    Init = 0,
    /// LDS ordering (`lds_order`).
    Lds = 1,
    /// Lockstep vote of a lane-dependent branch (`wave_any`).
    Vote = 2,
    /// Complete lane mask (`wave_ballot`).
    Ballot = 3,
    /// wave64 v_readlane exchange (`wave_read`).
    Read = 4,
    /// wave64 v_readfirstlane (`wave_read_first`).
    ReadFirst = 5,
    /// The program's s_barrier.
    SBarrier = 6,
}
pub const WHY_N: usize = 7;
pub const WHY_NAMES: [&str; WHY_N] = ["init", "lds", "vote", "ballot", "read", "readfirst", "s_barrier"];

/// `DS_SUBGROUP_VOTES=1`: lane-dependent branches over regions a subgroup with no active lane
/// cannot tell from skipped are decided by each subgroup for itself, without a workgroup
/// barrier ([`crate::subvote`]; exact). Unset: every one by a workgroup vote, as before.
pub(crate) fn subgroup_votes_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_SUBGROUP_VOTES").is_ok_and(|v| v == "1"))
}

/// `DS_BARRIER_CENSUS=1` (diagnosis): each translation with workgroup barriers reports them by
/// why, and how many follow a barrier with no memory access they order in between.
fn barrier_census_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_BARRIER_CENSUS").is_ok_and(|v| v == "1"))
}

/// Control barriers that order nothing: since the barrier before (whose memory semantics cover
/// theirs) no instruction accessed memory they order (workgroup memory; with uniform-memory
/// semantics, also buffers and images). Such a barrier separates the same accesses as the one
/// before. Counted (a) after one in the same block and (b) first in a block whose every
/// predecessor ends that way. Function calls count as accesses.
pub fn redundant_barriers(m: &rspirv::dr::Module) -> (u32, u32) {
    use rspirv::spirv::Op;
    let mut ptr_sc: HashMap<Word, StorageClass> = HashMap::default();
    let mut ty: HashMap<Word, Word> = HashMap::default();
    let mut consts: HashMap<Word, u32> = HashMap::default();
    for i in m.types_global_values.iter() {
        if i.class.opcode == Op::TypePointer {
            if let (Some(r), Some(Operand::StorageClass(c))) = (i.result_id, i.operands.first()) {
                ptr_sc.insert(r, *c);
            }
        }
        if i.class.opcode == Op::Constant {
            if let (Some(r), Some(Operand::LiteralBit32(v))) = (i.result_id, i.operands.first()) {
                consts.insert(r, *v);
            }
        }
        if let (Some(r), Some(t)) = (i.result_id, i.result_type) {
            ty.insert(r, t);
        }
    }
    let uniform_sem = spirv::MemorySemantics::UNIFORM_MEMORY.bits() | spirv::MemorySemantics::IMAGE_MEMORY.bits();
    // Memory an instruction accesses: 1 workgroup, 2 other (buffers, images), 3 both / unknown.
    let class = |i: &rspirv::dr::Instruction, ty: &HashMap<Word, Word>| -> u8 {
        let sc_of = |id: Word| ty.get(&id).and_then(|t| ptr_sc.get(t)).copied();
        let of_ptr = |id: Word| match sc_of(id) {
            Some(StorageClass::Workgroup) => 1,
            Some(StorageClass::Function | StorageClass::Private | StorageClass::Input | StorageClass::Output | StorageClass::PushConstant) => 0,
            _ => 2,
        };
        let first_id = || i.operands.iter().find_map(|o| if let Operand::IdRef(x) = o { Some(*x) } else { None });
        match i.class.opcode {
            Op::Load | Op::Store | Op::AtomicLoad | Op::AtomicStore | Op::AtomicExchange | Op::AtomicCompareExchange | Op::AtomicIIncrement | Op::AtomicIDecrement | Op::AtomicIAdd | Op::AtomicISub | Op::AtomicSMin | Op::AtomicUMin | Op::AtomicSMax | Op::AtomicUMax | Op::AtomicAnd | Op::AtomicOr | Op::AtomicXor => first_id().map_or(3, of_ptr),
            Op::CopyMemory => 3,
            Op::FunctionCall => 3,
            Op::ImageWrite | Op::ImageRead | Op::ImageFetch | Op::ImageTexelPointer => 2,
            o if format!("{o:?}").starts_with("ImageSample") || format!("{o:?}").starts_with("ImageGather") => 0,
            _ => 0,
        }
    };
    let (mut inb, mut head) = (0u32, 0u32);
    for f in &m.functions {
        let mut fty = ty.clone();
        for b in &f.blocks {
            for i in &b.instructions {
                if let (Some(r), Some(t)) = (i.result_id, i.result_type) {
                    fty.insert(r, t);
                }
            }
        }
        // Per block: (its first barrier's semantics and whether an access came before it,
        // its tail: the last barrier's semantics and the accesses after it).
        struct B { label: Word, first: Option<(u32, u8)>, tail: Option<(u32, u8)>, succ: Vec<Word> }
        let mut bs: Vec<B> = Vec::new();
        for b in &f.blocks {
            let label = b.label.as_ref().and_then(|l| l.result_id).unwrap_or(0);
            let (mut first, mut last): (Option<(u32, u8)>, Option<u32>) = (None, None);
            let mut acc = 0u8;
            let mut succ = Vec::new();
            for i in &b.instructions {
                if i.class.opcode == Op::ControlBarrier {
                    let sem = match i.operands.get(2) { Some(Operand::IdRef(x)) => consts.get(x).copied().unwrap_or(u32::MAX), _ => u32::MAX };
                    match last {
                        None => first = Some((sem, acc)),
                        Some(prev) => {
                            let covered = prev & sem == sem;
                            let touched = acc & 1 != 0 || (sem & uniform_sem != 0 && acc & 2 != 0);
                            if covered && !touched {
                                inb += 1;
                            }
                        }
                    }
                    last = Some(sem);
                    acc = 0;
                    continue;
                }
                acc |= class(i, &fty);
                for o in &i.operands {
                    if matches!(i.class.opcode, Op::Branch | Op::BranchConditional | Op::Switch) {
                        if let Operand::IdRef(x) = o {
                            succ.push(*x);
                        }
                    }
                }
            }
            let tail = last.map(|s| (s, acc));
            bs.push(B { label, first, tail, succ });
        }
        for b in &bs {
            let Some((sem, before)) = b.first else { continue };
            let touched_here = before & 1 != 0 || (sem & uniform_sem != 0 && before & 2 != 0);
            if touched_here {
                continue;
            }
            let preds: Vec<&B> = bs.iter().filter(|p| p.succ.contains(&b.label)).collect();
            if preds.is_empty() {
                continue;
            }
            let all = preds.iter().all(|p| match p.tail {
                Some((ps, pa)) => ps & sem == sem && !(pa & 1 != 0 || (sem & uniform_sem != 0 && pa & 2 != 0)),
                None => false,
            });
            if all {
                head += 1;
            }
        }
    }
    (inb, head)
}

/// `DS_BARRIER_DIAG=<why>[,...]` (diagnosis, inexact; names as `WHY_NAMES`): see `T::barrier`.
fn barrier_diag(why: Why) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let m = *V.get_or_init(|| {
        let v = std::env::var("DS_BARRIER_DIAG").unwrap_or_default();
        v.split([',', ';']).filter_map(|x| WHY_NAMES.iter().position(|n| *n == x.trim())).fold(0, |m, i| m | 1 << i)
    });
    m & (1 << why as u32) != 0
}

/// A forward s_cbranch_execz over (or s_cbranch_execnz past) instructions
/// that all have no effect in lanes EXEC masks off: whether a wave takes it
/// changes nothing when it has no active lane, so lockstep mode need not
/// decide it for the workgroup (a vote: a workgroup barrier each time).
/// Some(false): execz never taken (the region runs, each lane by its EXEC
/// bit, as it does already for a wave with no active lane beside an active
/// one); Some(true): execnz always taken (the region it skips runs only
/// with no lane active). The bitonic sort steps of the title's particle
/// sorting cast two such votes per step (FINDINGS.md 2026-10-30).
/// `DS_MASKED_SKIP=0` (diagnosis): every lane-dependent branch of lockstep
/// mode decided by a vote, as before 2026-10-30.
/// `DS_LANE_FAST`: exact cheaper forms of lockstep mode's lane emulation (each gives what the
/// form it replaces gives, bit for bit). `1` or `all`: every one; else a list (`,` or `;`) of
/// `ballot` (wave ballots from one subgroup ballot where the subgroup's invocations are
/// consecutive, checked as it runs; the OR reductions otherwise), `xchg` (a v_readlane right
/// after one of the same VGPR reads the exchange slot already filled: no store, no barrier),
/// `actmask` (one subgroup ballot of the invocations present a block, and DPP/lane fetches of
/// the source lane's EXEC bit test its presence once), `ring` (the vote slots' counter steps
/// without a modulo). Unset: as before.
pub(crate) fn lane_fast(what: &str) -> bool {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match V.get_or_init(|| std::env::var("DS_LANE_FAST").ok()).as_deref() {
        None | Some("0") | Some("") => false,
        Some("1") | Some("all") => true,
        Some(l) => l.split([',', ';']).any(|x| x.trim() == what),
    }
}

/// `DS_FUNNEL_LOADS=1`: unaligned byte loads (`mem::load_bytes`) shift two dwords with 32-bit
/// shifts instead of a 64-bit one, and load the second only when the bytes reach into it (the
/// same value, bit for bit). Unset: as before.
pub(crate) fn funnel_loads() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_FUNNEL_LOADS").ok().as_deref() == Some("1"))
}

pub(crate) fn masked_skip_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_MASKED_SKIP").ok().as_deref() != Some("0"))
}

pub(crate) fn masked_skip(code: &[Inst], k: usize) -> Option<bool> {
    let ins = &code[k];
    let taken = match ins.name()? {
        "s_cbranch_execz" => false,
        "s_cbranch_execnz" => true,
        _ => return None,
    };
    let target = ins.branch_target()?;
    if target <= ins.pc {
        return None;
    }
    code[k + 1..].iter().take_while(|i| i.pc < target).all(exec_masked).then_some(taken)
}

fn emit_block_body(tr: &mut T, code: &[Inst], start: u32, end: u32) -> R<()> {
    // LDS accesses of other blocks are unknown here.
    tr.lds_state = 3;
    tr.page_runs = mem::page_runs(code.iter().filter(|i| (start..end).contains(&i.pc)), &|i| mem::run_load(tr, i));
    tr.page_spans.clear();
    tr.rt_format_runs = mem::format_runs(code.iter().filter(|i| (start..end).contains(&i.pc)));
    tr.rt_formats.clear();
    let mut next_pc = PC_EXIT;
    let mut terminated = false;
    let mut first = None;
    // The end (exclusive index) of the lane-guarded run being translated.
    let mut guarded_until = 0usize;
    for (k, ins) in code.iter().enumerate() {
        if ins.pc < start || ins.pc >= end {
            continue;
        }
        if k < guarded_until {
            continue;
        }
        let first = *first.get_or_insert(k);
        tr.cur_pc = ins.pc;
        let long = tr.sg_waves && native_masks_part(4);
        if tr.spec.lane_guards && (lane_local(ins) || long && guard_local(ins)) {
            let mut j = k;
            let (mut run, mut early) = (Vec::new(), Vec::new());
            if long {
                j = long_run(code, k, end, &mut run, &mut early);
            } else {
                while j < code.len() && code[j].pc < end && lane_local(&code[j]) && !code[j].is_endpgm() && code[j].branch_target().is_none() {
                    run.push(j);
                    j += 1;
                }
            }
            if run.len() >= LANE_GUARD_MIN {
                for &i in &early {
                    tr.cur_pc = code[i].pc;
                    translate_inst(tr, &code[i])?;
                }
                tr.cur_pc = ins.pc;
                let act = tr.active()?;
                let mut body = |tr: &mut T| {
                    tr.reset_vcache();
                    tr.lane_guard = true;
                    // (A run's pages looked up inside the guard are no values after it.)
                    let before: Option<crate::HashSet<u32>> = (mem::buf_runs() != 0).then(|| tr.page_spans.keys().copied().collect());
                    let formats: crate::HashSet<u32> = tr.rt_formats.keys().copied().collect();
                    let r = run.iter().try_for_each(|&i| translate_inst(tr, &code[i]));
                    tr.rt_formats.retain(|k, _| formats.contains(k));
                    if let Some(before) = before {
                        tr.page_spans.retain(|k, _| before.contains(k));
                    }
                    tr.lane_guard = false;
                    tr.reset_vcache();
                    r
                };
                if act == tr.bool_c(true) {
                    body(tr)?;
                } else {
                    tr.guarded(act, &mut body)?;
                }
                guarded_until = j;
                next_pc = code.get(j).map(|n| n.pc).unwrap_or(PC_EXIT);
                continue;
            }
        }
        next_pc = code.get(k + 1).map(|n| n.pc).unwrap_or(PC_EXIT);
        if ins.is_endpgm() {
            let x = tr.u(PC_EXIT);
            ok(tr.b.store(tr.pc_var, x, None, []))?;
            terminated = true;
            break;
        }
        if crate::pcflow::is_pc_op(ins) {
            emit_pc_jump(tr, ins)?;
            terminated = true;
            break;
        }
        if let Some(target) = ins.branch_target() {
            // (Lockstep mode, `masked_skip`: no vote. `DS_MASKED_SKIP=0`:
            // every lane-dependent branch voted on, as before 2026-10-30.)
            // (Wave-mask mode with `DS_EXEC_PARTIAL=1` too: EXEC may then be
            // partial there.)
            let decide = masked_skip_on() && tr.lockstep && if tr.wave_masks { crate::wavemask::exec_partial() } else { tr.uniformity.divergent_branches.contains(&ins.pc) };
            let skip = decide.then(|| masked_skip(code, k)).flatten();
            // (`DS_SUBGROUP_VOTES=1`, lockstep mode outside wave-mask mode: `crate::subvote`.)
            let sub = if skip.is_none() && decide && !tr.wave_masks { tr.subvotes.get(&ins.pc).copied() } else { None };
            let cond = match (skip, sub) {
                (Some(taken), _) | (None, Some(crate::subvote::Form::Always(taken))) => {
                    tr.masked_skips += 1;
                    Some(tr.bool_c(taken))
                }
                (None, Some(crate::subvote::Form::Subgroup)) => {
                    tr.vote_subgroup = true;
                    let c = branch_cond(tr, ins, &code[first..k]);
                    tr.vote_subgroup = false;
                    c?
                }
                (None, None) => branch_cond(tr, ins, &code[first..k])?,
            };
            let tv = tr.u(target);
            let val = match cond {
                None => tv,
                Some(c) => {
                    let fv = tr.u(next_pc);
                    e(tr.b.select(tr.t.u32, None, c, tv, fv))?
                }
            };
            ok(tr.b.store(tr.pc_var, val, None, []))?;
            terminated = true;
            break;
        }
        translate_inst(tr, ins)?;
    }
    if !terminated {
        let x = tr.u(if end == u32::MAX { PC_EXIT } else { next_pc });
        ok(tr.b.store(tr.pc_var, x, None, []))?;
    }
    Ok(())
}

/// Next-address value after the loop watchdog stopped an invocation (no
/// block starts there).
const PC_STOPPED: u32 = 0xFFFF_FFFE;

/// The loops of a program as address ranges [header, end) (end: the end of
/// the block of its last back edge), outermost first for equal headers; None
/// when two ranges overlap without nesting or a branch enters a range
/// elsewhere than at its header (the dispatcher handles those).
fn loop_ranges(code: &[Inst], starts: &BTreeSet<u32>) -> Option<Vec<(u32, u32)>> {
    let block_end = |pc: u32| starts.range(pc + 1..).next().copied().unwrap_or(u32::MAX);
    let mut loops: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for ins in code {
        if let Some(t) = ins.branch_target() {
            if t <= ins.pc {
                let e = block_end(ins.pc);
                let x = loops.entry(t).or_insert(e);
                *x = (*x).max(e);
            }
        }
    }
    let list: Vec<(u32, u32)> = loops.into_iter().collect();
    for (i, &(_, e1)) in list.iter().enumerate() {
        for &(h2, e2) in &list[i + 1..] {
            // h1 < h2: nested (e2 <= e1) or disjoint (h2 >= e1).
            if h2 < e1 && e2 > e1 {
                return None;
            }
        }
    }
    for ins in code {
        if let Some(t) = ins.branch_target() {
            for &(h, e) in &list {
                let inside = |a: u32| a >= h && a < e;
                if inside(t) && t != h && !inside(ins.pc) {
                    return None;
                }
            }
        }
    }
    Some(list)
}

/// Whether loop `l` is an outermost one with an atomic whose result the program reads: how waves
/// that share a queue wait for each other's work.
fn waits_on_others(code: &[Inst], loops: &[(u32, u32)], l: (u32, u32)) -> bool {
    !loops.iter().any(|&(h, e)| h < l.0 && l.0 < e) && code.iter().any(|i| i.pc >= l.0 && i.pc < l.1 && i.glc() && i.name().is_some_and(|n| n.contains("_atomic_")))
}

/// Whether loop `l`, however deep, only waits for what another wave or workgroup writes: it holds
/// no other loop, reads memory past the caches (glc) and writes none. A chained prefix sum polls
/// the partition before its own so (GTA VI's ray tracing library: its radix sorts with a plain
/// load, two loops deep). Counted with the program's other rounds, a wait of more than ~35 ms was
/// taken for an endless loop, the sort stopped half done, and the tree built from it had cycles:
/// every program that walked it then ran to its own limit (Metal, 2026-12-27).
fn polls(code: &[Inst], loops: &[(u32, u32)], l: (u32, u32)) -> bool {
    let mut reads = false;
    for i in code.iter().filter(|i| i.pc >= l.0 && i.pc < l.1) {
        let Some(n) = i.name() else { continue };
        if n.contains("_store_") || n.starts_with("ds_") && !n.starts_with("ds_read") {
            return false;
        }
        reads |= i.glc() && ["buffer_load_", "tbuffer_load_", "global_load_", "flat_load_", "buffer_atomic_", "global_atomic_", "flat_atomic_"].iter().any(|p| n.starts_with(p));
    }
    reads && !loops.iter().any(|&(h, _)| h > l.0 && h < l.1)
}

/// Structured control flow (see the module documentation): the blocks of
/// [lo, hi) in address order, loops as structured loops.
fn emit_structured(tr: &mut T, code: &[Inst], starts: &BTreeSet<u32>, loops: &[(u32, u32)]) -> R<()> {
    let first = code[0].pc;
    let s0 = tr.u(first);
    ok(tr.b.store(tr.pc_var, s0, None, []))?;
    let starts_vec: Vec<u32> = starts.iter().copied().collect();
    emit_range(tr, code, &starts_vec, loops, 0, starts_vec.len(), None)?;
    emit_watchdog_record(tr)?;
    emit_return(tr)?;
    Ok(())
}

/// Blocks `lo..hi` of `starts`; `inside`: the header of the loop being
/// emitted (its own range is not a nested loop).
fn emit_range(tr: &mut T, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, inside: Option<u32>) -> R<()> {
    if tr.spec.dom_nest {
        return emit_nested(tr, code, starts, loops, lo, hi, inside);
    }
    let mut i = lo;
    while i < hi {
        let s = starts[i];
        if let Some(&(h, end)) = loops.iter().find(|&&(h, _)| h == s && Some(h) != inside) {
            let j = starts.iter().position(|&x| x >= end).unwrap_or(starts.len()).min(hi);
            emit_loop(tr, code, starts, loops, i, j, h)?;
            i = j;
            continue;
        }
        let end = starts.get(i + 1).copied().unwrap_or(u32::MAX);
        let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let k = tr.u(s);
        let here = e(tr.b.i_equal(tr.t.bool_, None, pc, k))?;
        let (body, merge) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(here, body, merge, []))?;
        e(tr.b.begin_block(Some(body)))?;
        emit_block_body(tr, code, s, end)?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        i += 1;
    }
    Ok(())
}

/// The addresses block [s, e) may store as the next one, as
/// `emit_block_body` stores them: its branch's target and, for a
/// conditional branch, the next instruction's (PC_EXIT past the program);
/// PC_EXIT after s_endpgm; else the next block (PC_EXIT for the last).
fn block_succs(code: &[Inst], s: u32, e: u32) -> Vec<u32> {
    let first = code.partition_point(|i| i.pc < s);
    for (k, ins) in code.iter().enumerate().skip(first) {
        if ins.pc >= e {
            break;
        }
        if ins.is_endpgm() {
            return vec![PC_EXIT];
        }
        if let Some(t) = ins.branch_target() {
            let mut out = vec![t];
            if ins.name() != Some("s_branch") {
                out.push(code.get(k + 1).map_or(PC_EXIT, |n| n.pc));
            }
            return out;
        }
    }
    vec![if e == u32::MAX { PC_EXIT } else { e }]
}

/// A node of a range's forward graph (`emit_nested`): one block (`lo`), or
/// a nested loop over blocks `lo..hi` entered only at its header.
struct Node {
    lo: usize,
    hi: usize,
    start: u32,
    header: Option<u32>,
}

/// A range's forward graph and dominator tree (`emit_nested`).
struct Graph {
    nodes: Vec<Node>,
    /// Dominated nodes of each node in address order; `kids[n]`: the
    /// virtual root's.
    kids: Vec<Vec<usize>>,
    /// Forward edges to the range's nodes.
    succ: Vec<Vec<usize>>,
    /// The node may leave the pass otherwise: a back edge, a target outside
    /// the range, the end of the program, or (a loop) the loop watchdog.
    exits: Vec<bool>,
    /// Pre-order position in the dominator tree and the subtree's size.
    pre: Vec<usize>,
    size: Vec<usize>,
    /// Nodes in pre-order (a subtree is `order[pre[k]..pre[k] + size[k]]`).
    order: Vec<usize>,
}

/// Nesting depth of guarded regions beyond which a block's dominated
/// blocks follow its region instead of nesting in it (a long chain of
/// joins would nest as deep as it is long).
const MAX_NEST: u32 = 24;

/// Blocks `lo..hi` of `starts` (`Spec::dom_nest`), each emitted inside the
/// guarded region of its immediate dominator over the range's forward edges
/// (back edges end a pass; exits leave it): a block can run in a pass only
/// after its dominator ran in it, so its guard is tested only then. Address
/// order is a topological order of forward edges, and emitting siblings in
/// it, each with its dominated blocks, keeps every block after all its
/// predecessors (they are all dominated by its dominator). A block every
/// path from its dominator's region reaches (an if's join) needs no guard
/// (`emit_tree`). Blocks no forward edge reaches hang off a virtual root and
/// stay at the range's level.
fn emit_nested(tr: &mut T, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, inside: Option<u32>) -> R<()> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut i = lo;
    while i < hi {
        let s = starts[i];
        if let Some(&(h, end)) = loops.iter().find(|&&(h, _)| h == s && Some(h) != inside) {
            let j = starts.iter().position(|&x| x >= end).unwrap_or(starts.len()).min(hi);
            nodes.push(Node { lo: i, hi: j, start: s, header: Some(h) });
            i = j;
        } else {
            nodes.push(Node { lo: i, hi: i + 1, start: s, header: None });
            i += 1;
        }
    }
    let n = nodes.len();
    let at: HashMap<u32, usize> = nodes.iter().enumerate().map(|(k, x)| (x.start, k)).collect();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut exits = vec![false; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, node) in nodes.iter().enumerate() {
        let span_end = starts.get(node.hi).copied().unwrap_or(u32::MAX);
        exits[k] = node.header.is_some();
        for b in node.lo..node.hi {
            let (s, e) = (starts[b], starts.get(b + 1).copied().unwrap_or(u32::MAX));
            for t in block_succs(code, s, e) {
                // A nested loop's own edges stay inside it.
                if node.header.is_some() && t >= node.start && t < span_end {
                    continue;
                }
                match at.get(&t) {
                    Some(&m) if m > k => {
                        if !succ[k].contains(&m) {
                            succ[k].push(m);
                            preds[m].push(k);
                        }
                    }
                    _ => exits[k] = true,
                }
            }
        }
    }
    // Immediate dominators (Cooper, Harvey and Kennedy over the topological
    // order; `n` is the virtual root).
    let root = n;
    let mut idom = vec![root; n];
    for k in 1..n {
        let mut d: Option<usize> = None;
        for &p in &preds[k] {
            d = Some(match d {
                None => p,
                Some(mut a) => {
                    let mut b = p;
                    while a != b {
                        if a == root || b == root {
                            a = root;
                            break;
                        }
                        if a > b {
                            a = idom[a];
                        } else {
                            b = idom[b];
                        }
                    }
                    a
                }
            });
        }
        idom[k] = d.unwrap_or(root);
    }
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for k in 0..n {
        kids[idom[k]].push(k);
    }
    // Pre-order numbering (iterative).
    let (mut pre, mut size, mut order) = (vec![0; n], vec![1; n], Vec::with_capacity(n));
    let mut stack: Vec<(usize, bool)> = kids[root].iter().rev().map(|&k| (k, false)).collect();
    while let Some((k, done)) = stack.pop() {
        if done {
            size[k] = 1 + kids[k].iter().map(|&c| size[c]).sum::<usize>();
            continue;
        }
        pre[k] = order.len();
        order.push(k);
        stack.push((k, true));
        for &c in kids[k].iter().rev() {
            stack.push((c, false));
        }
    }
    let g = Graph { nodes, kids, succ, exits, pre, size, order };
    let top = g.kids[root].clone();
    emit_tree(tr, code, starts, loops, &g, top, None, 0)
}

/// Nodes `list` (siblings in address order) of `emit_nested`, each with
/// the nodes it dominates: inside its guarded region, or after it (a loop,
/// or at `MAX_NEST`). With `parent` (the list is its dominated nodes),
/// a node whose every way in from the parent's region so far leads to it
/// (no exits, no loops, every edge of the parent and of the earlier
/// siblings' subtrees into those or to it) runs without a guard: the next
/// address is certainly its own there.
fn emit_tree(tr: &mut T, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], g: &Graph, list: Vec<usize>, parent: Option<usize>, depth: u32) -> R<()> {
    // The parent's region so far: its members, their edges leaving it, and
    // whether one may exit.
    let mut members: crate::HashSet<usize> = crate::HashSet::default();
    let mut out: crate::HashSet<usize> = crate::HashSet::default();
    let mut bad = true;
    if let Some(p) = parent {
        members.insert(p);
        out.extend(g.succ[p].iter().copied());
        bad = g.exits[p];
    }
    let direct: crate::HashSet<usize> = list.iter().copied().collect();
    let mut queue: VecDeque<usize> = list.into();
    while let Some(k) = queue.pop_front() {
        let node = &g.nodes[k];
        let certain = parent.is_some() && direct.contains(&k) && !bad && out.iter().all(|&t| t == k);
        if parent.is_some() && direct.contains(&k) {
            // The parent's region grows by this node's subtree (emitted
            // before the next sibling, from the queue or nested).
            for &m in &g.order[g.pre[k]..g.pre[k] + g.size[k]] {
                members.insert(m);
                bad |= g.exits[m];
                out.extend(g.succ[m].iter().copied());
            }
            out.retain(|t| !members.contains(t));
        }
        if let Some(h) = node.header {
            emit_loop(tr, code, starts, loops, node.lo, node.hi, h)?;
            for &c in g.kids[k].iter().rev() {
                queue.push_front(c);
            }
            continue;
        }
        let s = node.start;
        let end = starts.get(node.lo + 1).copied().unwrap_or(u32::MAX);
        let nested = depth < MAX_NEST;
        if certain {
            emit_block_body(tr, code, s, end)?;
            if nested && !g.kids[k].is_empty() {
                emit_tree(tr, code, starts, loops, g, g.kids[k].clone(), Some(k), depth + 1)?;
            } else {
                for &c in g.kids[k].iter().rev() {
                    queue.push_front(c);
                }
            }
            continue;
        }
        let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let ks = tr.u(s);
        let here = e(tr.b.i_equal(tr.t.bool_, None, pc, ks))?;
        let (body, merge) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(here, body, merge, []))?;
        e(tr.b.begin_block(Some(body)))?;
        emit_block_body(tr, code, s, end)?;
        if nested && !g.kids[k].is_empty() {
            emit_tree(tr, code, starts, loops, g, g.kids[k].clone(), Some(k), depth + 1)?;
        }
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        if !nested {
            for &c in g.kids[k].iter().rev() {
                queue.push_front(c);
            }
        }
    }
    Ok(())
}

/// The loop watchdog's join (see [`WATCHDOG_JOIN`]): `n` is this invocation's
/// block count just stored; returns the count to compare with the limit (the
/// limit itself once another invocation was stopped).
fn watchdog_join(tr: &mut T, n: Word) -> R<Word> {
    let (Some(wd), Some(ctr)) = (tr.watchdog, tr.loop_ctr) else { return Ok(n) };
    if loop_limit() <= WATCHDOG_JOIN || tr.idle_ctr.is_some() {
        return Ok(n);
    }
    let bt = tr.t.bool_;
    let u = tr.t.u32;
    let kj = tr.u(WATCHDOG_JOIN);
    let past = e(tr.b.u_greater_than_equal(bt, None, n, kj))?;
    let mask = tr.u(WATCHDOG_JOIN_EVERY - 1);
    let low = e(tr.b.bitwise_and(u, None, n, mask))?;
    let z = tr.u(0);
    let tick = e(tr.b.i_equal(bt, None, low, z))?;
    let check = e(tr.b.logical_and(bt, None, past, tick))?;
    tr.guarded(check, &mut |tr| {
        let z = tr.u(0);
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, z]))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let v = e(tr.b.atomic_load(tr.t.u32, None, p, scope, z))?;
        let stopped = e(tr.b.i_not_equal(tr.t.bool_, None, v, z))?;
        let lim = tr.u(loop_limit());
        let m = e(tr.b.select(tr.t.u32, None, stopped, lim, n))?;
        ok(tr.b.store(ctr, m, None, []))
    })?;
    e(tr.b.load(u, None, ctr, None, []))
}

/// `watchdog_join` for a loop that polls (`polls`), whose passes `count` holds: from `loop_limit`
/// passes on it goes on (to `WAIT_LIMIT` times as many) only while no invocation of the batch was
/// stopped. What it waits for may never come then, and waits one after another would hold the
/// queue past the driver's timeout.
fn poll_join(tr: &mut T, count: Word, n: Word) -> R<Word> {
    let Some(wd) = tr.watchdog else { return Ok(n) };
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (first, mask, z) = (tr.u(loop_limit()), tr.u(WATCHDOG_JOIN_EVERY - 1), tr.u(0));
    let past = e(tr.b.u_greater_than_equal(bt, None, n, first))?;
    let low = e(tr.b.bitwise_and(u, None, n, mask))?;
    let tick = e(tr.b.i_equal(bt, None, low, z))?;
    let check = e(tr.b.logical_and(bt, None, past, tick))?;
    tr.guarded(check, &mut |tr| {
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, z]))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let v = e(tr.b.atomic_load(u, None, p, scope, z))?;
        let stopped = e(tr.b.i_not_equal(bt, None, v, z))?;
        let lim = tr.u(loop_limit().saturating_mul(WAIT_LIMIT));
        let m = e(tr.b.select(u, None, stopped, lim, n))?;
        ok(tr.b.store(count, m, None, []))
    })?;
    e(tr.b.load(u, None, count, None, []))
}

/// The loop with header `h` over blocks `lo..hi`: repeats while the next
/// address is `h` (counted by the loop watchdog; timed, where the loop reads the clock:
/// [`CLOCK_LOOP_TICKS`]).
fn emit_loop(tr: &mut T, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, h: u32) -> R<()> {
    let (head, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    // (A loop that waits for a time: the clock and the count of rounds before it. A limit set
    // for diagnosis counts rounds in every loop.)
    let end = starts.get(hi).copied().unwrap_or(u32::MAX);
    let waits = loop_limit() == LOOP_LIMIT && code.iter().any(|i| (starts[lo]..end).contains(&i.pc) && i.name() == Some("s_memrealtime"));
    let timed = match tr.loop_ctr {
        Some(ctr) if waits => match mem::real_time(tr)? {
            Some([t0, _]) => {
                let rounds = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
                let z = tr.u(0);
                ok(tr.b.store(ctr, z, None, []))?;
                Some((ctr, t0, rounds))
            }
            None => None,
        },
        _ => None,
    };
    ok(tr.b.branch(head))?;
    e(tr.b.begin_block(Some(head)))?;
    ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    emit_range(tr, code, starts, loops, lo, hi, Some(h))?;
    ok(tr.b.branch(cont))?;
    e(tr.b.begin_block(Some(cont)))?;
    let bt = tr.t.bool_;
    let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let kh = tr.u(h);
    let mut again = e(tr.b.i_equal(bt, None, pc, kh))?;
    if let Some(ctr) = tr.loop_ctr {
        // (A loop with a time limit keeps it, whatever else it waits for.)
        let waits = tr.wait_ctr.filter(|_| timed.is_none() && loops.iter().find(|l| l.0 == h).is_some_and(|&l| tr.idle_ctr.is_some() && waits_on_others(code, loops, l) || polls(code, loops, l)));
        // (Leaving for want of work is for the loops that share it out: a poll needs its answer.)
        let shares = loops.iter().find(|l| l.0 == h).is_some_and(|&l| waits_on_others(code, loops, l));
        let count = waits.unwrap_or(ctr);
        let n = e(tr.b.load(tr.t.u32, None, count, None, []))?;
        let (z0, one) = (tr.u(0), tr.u(1));
        let n = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(count, n, None, []))?;
        let now = if timed.is_some() { mem::real_time(tr)? } else { None };
        let over = match (timed, now) {
            (Some((_, t0, _)), Some([t, _])) => {
                let ticks = e(tr.b.i_sub(tr.t.u32, None, t, t0))?;
                let (most, rounds) = (tr.u(CLOCK_LOOP_TICKS), tr.u(CLOCK_LOOP_ROUNDS));
                let late = e(tr.b.u_greater_than_equal(bt, None, ticks, most))?;
                let many = e(tr.b.u_greater_than_equal(bt, None, n, rounds))?;
                e(tr.b.logical_or(bt, None, late, many))?
            }
            _ => {
                let n = if waits.is_some() {
                    let z = tr.u(0);
                    ok(tr.b.store(ctr, z, None, []))?;
                    if shares { n } else { poll_join(tr, count, n)? }
                } else {
                    watchdog_join(tr, n)?
                };
                let lim = tr.u(if waits.is_some() { loop_limit().saturating_mul(WAIT_LIMIT) } else { loop_limit() });
                e(tr.b.u_greater_than_equal(bt, None, n, lim))?
            }
        };
        // Stopped: no block runs any more (the record follows at the end).
        let stop = e(tr.b.logical_and(bt, None, again, over))?;
        let ks = tr.u(PC_STOPPED);
        let npc = e(tr.b.select(tr.t.u32, None, stop, ks, pc))?;
        ok(tr.b.store(tr.pc_var, npc, None, []))?;
        if let Some(sa) = tr.stop_at {
            let old = e(tr.b.load(tr.t.u32, None, sa, None, []))?;
            let at = e(tr.b.select(tr.t.u32, None, stop, kh, old))?;
            ok(tr.b.store(sa, at, None, []))?;
        }
        let go = e(tr.b.logical_not(bt, None, over))?;
        again = e(tr.b.logical_and(bt, None, again, go))?;
        if let Some(idle) = tr.idle_ctr {
            let i = e(tr.b.load(tr.t.u32, None, idle, None, []))?;
            if waits.is_some() && shares {
                let i = e(tr.b.i_add(tr.t.u32, None, i, one))?;
                ok(tr.b.store(idle, i, None, []))?;
                // The program ends there, not stopped (no record).
                let max = tr.u(wait_idle());
                let idles = e(tr.b.u_greater_than_equal(bt, None, i, max))?;
                let leaves = e(tr.b.logical_and(bt, None, again, idles))?;
                let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
                let end = tr.u(PC_EXIT);
                let npc = e(tr.b.select(tr.t.u32, None, leaves, end, pc))?;
                ok(tr.b.store(tr.pc_var, npc, None, []))?;
                let stays = e(tr.b.logical_not(bt, None, leaves))?;
                again = e(tr.b.logical_and(bt, None, again, stays))?;
            } else {
                let i = e(tr.b.select(tr.t.u32, None, again, z0, i))?;
                ok(tr.b.store(idle, i, None, []))?;
            }
        }
    }
    ok(tr.b.branch_conditional(again, head, merge, []))?;
    e(tr.b.begin_block(Some(merge)))?;
    if let Some((ctr, _, rounds)) = timed {
        ok(tr.b.store(ctr, rounds, None, []))?;
    }
    Ok(())
}

/// After the program: an invocation left with a block still to run was
/// stopped by the loop watchdog; it records that and the program address.
fn emit_watchdog_record(tr: &mut T) -> R<()> {
    let Some(wd) = tr.watchdog else { return Ok(()) };
    let ex = tr.u(PC_EXIT);
    let pc3 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let stopped = e(tr.b.i_not_equal(tr.t.bool_, None, pc3, ex))?;
    let rec = tr.b.id();
    let end = tr.b.id();
    ok(tr.b.selection_merge(end, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(stopped, rec, end, []))?;
    e(tr.b.begin_block(Some(rec)))?;
    let z = tr.u(0);
    let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, z]))?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let one = tr.u(1);
    e(tr.b.atomic_i_add(tr.t.u32, None, p, scope, z, one))?;
    let (bl, bh) = tr.code_base()?;
    for (k, c) in [(1, bl), (2, bh)] {
        let i = tr.u(k);
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, i]))?;
        ok(tr.b.store(p, c, None, []))?;
    }
    // Where it stopped: the stopped loop's header (structured), else the
    // next block's address (dispatcher).
    let ks = tr.u(PC_STOPPED);
    let structured = e(tr.b.i_equal(tr.t.bool_, None, pc3, ks))?;
    let at = match tr.stop_at {
        Some(sa) => e(tr.b.load(tr.t.u32, None, sa, None, []))?,
        None => pc3,
    };
    let at = e(tr.b.select(tr.t.u32, None, structured, at, pc3))?;
    let i3 = tr.u(WATCHDOG_PC_AT);
    let p3 = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, i3]))?;
    ok(tr.b.store(p3, at, None, []))?;
    // Its SGPRs as they were when it stopped (a loop's bound read from
    // memory, the user data's pointers). With the VGPRs, only a lane that EXEC has on writes
    // them: lanes that are done stop too, with their wave.
    let regs = |tr: &mut T| -> R<()> {
        let (z, n) = (tr.u(0), if watchdog_vgprs() { WATCHDOG_VGPRS } else { 0 });
        for k in if watchdog_sgprs() { 0 } else { WATCHDOG_SGPRS }..WATCHDOG_SGPRS + n {
            let (v, at) = match k.checked_sub(WATCHDOG_SGPRS) {
                None => (tr.sreg(k)?, WATCHDOG_SGPRS_AT + k),
                Some(j) => (tr.vreg(j)?, WATCHDOG_VGPRS_AT + j),
            };
            let i = tr.u(at);
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, i]))?;
            ok(tr.b.store(p, v, None, []))?;
        }
        Ok(())
    };
    if watchdog_vgprs() {
        let on = tr.active()?;
        tr.guarded(on, &mut |tr| regs(tr))?;
    } else {
        regs(tr)?;
    }
    ok(tr.b.branch(end))?;
    e(tr.b.begin_block(Some(end)))?;
    Ok(())
}

/// The dispatcher: a loop over a switch on the next block's address. With
/// sync blocks it runs in rounds (an outer loop): an invocation reaching a
/// sync block after other blocks of the round leaves the inner loop, whose
/// merge reconverges each subgroup, and the next round starts at that block
/// for every invocation, so its barriers are the same dynamic instances.
fn emit_dispatch_loop(tr: &mut T, code: &[Inst], starts: &BTreeSet<u32>) -> R<()> {
    let first = code[0].pc;
    let s0 = tr.u(first);
    ok(tr.b.store(tr.pc_var, s0, None, []))?;
    let rounds = match tr.sync_steps {
        Some(steps) if !tr.sync_starts.is_empty() => {
            let (oh, ob, oc, ox) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.branch(oh))?;
            e(tr.b.begin_block(Some(oh)))?;
            ok(tr.b.loop_merge(ox, oc, spirv::LoopControl::NONE, []))?;
            ok(tr.b.branch(ob))?;
            e(tr.b.begin_block(Some(ob)))?;
            let z = tr.u(0);
            ok(tr.b.store(steps, z, None, []))?;
            Some((steps, oh, oc, ox))
        }
        _ => None,
    };
    let header = tr.b.id();
    let dispatch = tr.b.id();
    let sw_merge = tr.b.id();
    let cont = tr.b.id();
    let exit = tr.b.id();
    ok(tr.b.branch(header))?;
    e(tr.b.begin_block(Some(header)))?;
    ok(tr.b.loop_merge(exit, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(dispatch))?;
    e(tr.b.begin_block(Some(dispatch)))?;
    let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    if let Some((steps, ..)) = rounds {
        let bt = tr.t.bool_;
        let n = e(tr.b.load(tr.t.u32, None, steps, None, []))?;
        let mut at_sync = tr.bool_c(false);
        for s in tr.sync_starts.clone() {
            let k = tr.u(s);
            let eq = e(tr.b.i_equal(bt, None, pc, k))?;
            at_sync = e(tr.b.logical_or(bt, None, at_sync, eq))?;
        }
        let z = tr.u(0);
        let started = e(tr.b.i_not_equal(bt, None, n, z))?;
        let leave = e(tr.b.logical_and(bt, None, at_sync, started))?;
        let (brk, go) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(go, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(leave, brk, go, []))?;
        e(tr.b.begin_block(Some(brk)))?;
        ok(tr.b.branch(exit))?;
        e(tr.b.begin_block(Some(go)))?;
        let one = tr.u(1);
        let n1 = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(steps, n1, None, []))?;
    }
    let block_ids: Vec<(u32, Word)> = starts.iter().map(|&s| (s, tr.b.id())).collect();
    ok(tr.b.selection_merge(sw_merge, spirv::SelectionControl::NONE))?;
    let targets: Vec<(Operand, Word)> = block_ids.iter().map(|&(s, id)| (Operand::LiteralBit32(s), id)).collect();
    // An address no block starts at (a computed jump outside the program's known code): the
    // program ends.
    let other = tr.b.id();
    ok(tr.b.switch(pc, other, targets))?;
    e(tr.b.begin_block(Some(other)))?;
    let x = tr.u(PC_EXIT);
    ok(tr.b.store(tr.pc_var, x, None, []))?;
    ok(tr.b.branch(sw_merge))?;
    let starts_vec: Vec<u32> = starts.iter().copied().collect();
    for (bi, &(start, id)) in block_ids.iter().enumerate() {
        e(tr.b.begin_block(Some(id)))?;
        let end = starts_vec.get(bi + 1).copied().unwrap_or(u32::MAX);
        emit_block_body(tr, code, start, end)?;
        ok(tr.b.branch(sw_merge))?;
    }
    e(tr.b.begin_block(Some(sw_merge)))?;
    ok(tr.b.branch(cont))?;
    e(tr.b.begin_block(Some(cont)))?;
    let pc2 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let ex = tr.u(PC_EXIT);
    let mut done = e(tr.b.i_equal(tr.t.bool_, None, pc2, ex))?;
    if let Some(ctr) = tr.loop_ctr {
        let n = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
        let one = tr.u(1);
        let n = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(ctr, n, None, []))?;
        let n = watchdog_join(tr, n)?;
        let lim = tr.u(loop_limit());
        let over = e(tr.b.u_greater_than_equal(tr.t.bool_, None, n, lim))?;
        done = e(tr.b.logical_or(tr.t.bool_, None, done, over))?;
    }
    ok(tr.b.branch_conditional(done, exit, header, []))?;
    e(tr.b.begin_block(Some(exit)))?;
    if let Some((_, oh, oc, ox)) = rounds {
        // Next round unless finished (or stopped by the watchdog).
        ok(tr.b.branch(oc))?;
        e(tr.b.begin_block(Some(oc)))?;
        let pc3 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let mut fin = e(tr.b.i_equal(tr.t.bool_, None, pc3, ex))?;
        if let Some(ctr) = tr.loop_ctr {
            let n = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
            let lim = tr.u(loop_limit());
            let over = e(tr.b.u_greater_than_equal(tr.t.bool_, None, n, lim))?;
            fin = e(tr.b.logical_or(tr.t.bool_, None, fin, over))?;
        }
        ok(tr.b.branch_conditional(fin, ox, oh, []))?;
        e(tr.b.begin_block(Some(ox)))?;
    }
    emit_watchdog_record(tr)?;
    emit_return(tr)?;
    Ok(())
}

/// The program's return: with device-memory LDS (`Spec::lds_device`) every invocation first
/// waits for the others (a workgroup barrier; the body's control flow has reconverged here), then
/// the first frees the workgroup's slot.
fn emit_return(tr: &mut T) -> R<()> {
    if tr.pair {
        tr.pair_gather(true)?;
    }
    if let (Some(d), Some(lds), Some(idx)) = (tr.lds_dev, tr.lds, tr.local_index) {
        tr.workgroup_barrier(Why::Init)?;
        let (u, bt) = (tr.t.u32, tr.t.bool_);
        let z = tr.u(0);
        let first = e(tr.b.i_equal(bt, None, idx, z))?;
        let taken = e(tr.b.load(u, None, d.taken, None, []))?;
        let taken = e(tr.b.i_not_equal(bt, None, taken, z))?;
        let go = e(tr.b.logical_and(bt, None, first, taken))?;
        tr.guarded(go, &mut |tr| {
            let slot = e(tr.b.load(u, None, d.slot, None, []))?;
            let (word, bit) = lds_slot_bit(tr, slot)?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, lds, [z, word]))?;
            let nb = e(tr.b.not(u, None, bit))?;
            let scope = tr.u(spirv::Scope::Device as u32);
            e(tr.b.atomic_and(u, None, p, scope, z, nb))?;
            Ok(())
        })?;
    }
    if pops_ordered(tr) {
        ok(tr.b.end_invocation_interlock_ext())?;
    }
    ok(tr.b.ret())
}

/// The bitmap dword and bit of LDS slot `slot` (`LDS_SLOTS`).
fn lds_slot_bit(tr: &mut T, slot: Word) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let k5 = tr.u(5);
    let word = e(tr.b.shift_right_logical(u, None, slot, k5))?;
    let k31 = tr.u(31);
    let b = e(tr.b.bitwise_and(u, None, slot, k31))?;
    let one = tr.u(1);
    let bit = e(tr.b.shift_left_logical(u, None, one, b))?;
    Ok((word, bit))
}

/// Device-memory LDS (`Spec::lds_device`): the slices buffer bound as `lds`, and this workgroup's
/// slot. The first invocation takes the first free slot from one its workgroup id picks (an
/// atomic OR on the bitmap: the bit was clear), or, none free, shares that one; a workgroup
/// barrier, then every invocation reads it.
pub(crate) fn lds_device_setup(tr: &mut T, idx: Word, wg: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let v = tr.sb_var();
    let bnd = tr.alloc_binding(BindingKind::LdsSlices);
    tr.decorate_binding(v, bnd);
    tr.lds = Some(v);
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let slot_var = tr.global_var(p_wg, StorageClass::Workgroup);
    let taken_var = tr.global_var(p_wg, StorageClass::Workgroup);
    // The start: a hash of the workgroup id.
    let mut h = tr.u(0);
    for (k, m) in [(0u32, 1u32), (1, 7919), (2, 104_729)] {
        let c = e(tr.b.composite_extract(u, None, wg, [k]))?;
        let mk = tr.u(m);
        let c = e(tr.b.i_mul(u, None, c, mk))?;
        h = e(tr.b.i_add(u, None, h, c))?;
    }
    let mask = tr.u(LDS_SLOTS - 1);
    let start = e(tr.b.bitwise_and(u, None, h, mask))?;
    let z = tr.u(0);
    let one = tr.u(1);
    let first = e(tr.b.i_equal(bt, None, idx, z))?;
    let (pre, then_b, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.branch(pre))?;
    e(tr.b.begin_block(Some(pre)))?;
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(first, then_b, merge, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let (hdr, body, cont, lmerge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.branch(hdr))?;
    e(tr.b.begin_block(Some(hdr)))?;
    let k_next = tr.b.id();
    let k = e(tr.b.phi(u, None, [(z, then_b), (k_next, cont)]))?;
    ok(tr.b.loop_merge(lmerge, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    let sk = e(tr.b.i_add(u, None, start, k))?;
    let slot = e(tr.b.bitwise_and(u, None, sk, mask))?;
    let (word, bit) = lds_slot_bit(tr, slot)?;
    let p = e(tr.b.access_chain(tr.t.sb_u32, None, v, [z, word]))?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let old = e(tr.b.atomic_or(u, None, p, scope, z, bit))?;
    let held = e(tr.b.bitwise_and(u, None, old, bit))?;
    let got = e(tr.b.i_equal(bt, None, held, z))?;
    ok(tr.b.branch_conditional(got, lmerge, cont, []))?;
    e(tr.b.begin_block(Some(cont)))?;
    let kn = e(tr.b.i_add(u, Some(k_next), k, one))?;
    let n = tr.u(LDS_SLOTS);
    let more = e(tr.b.u_less_than(bt, None, kn, n))?;
    ok(tr.b.branch_conditional(more, hdr, lmerge, []))?;
    e(tr.b.begin_block(Some(lmerge)))?;
    let s = e(tr.b.phi(u, None, [(slot, body), (start, cont)]))?;
    let t = e(tr.b.phi(u, None, [(one, body), (z, cont)]))?;
    ok(tr.b.store(slot_var, s, None, []))?;
    ok(tr.b.store(taken_var, t, None, []))?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    tr.lds_dev = Some(LdsDevice { slot: slot_var, taken: taken_var, base: z });
    tr.workgroup_barrier(Why::Init)?;
    let s = e(tr.b.load(u, None, slot_var, None, []))?;
    let n = tr.u(LDS_SLICE_DWORDS);
    let off = e(tr.b.i_mul(u, None, s, n))?;
    let hd = tr.u(LDS_SLOT_HEADER);
    let base = e(tr.b.i_add(u, None, off, hd))?;
    tr.lds_dev = Some(LdsDevice { slot: slot_var, taken: taken_var, base });
    Ok(())
}

/// `s_swappc_b64`, `s_setpc_b64` and `s_call_b64` in the dispatcher: the next block is the
/// target's offset from the program's address (`crate::pcflow::link` places callees at their
/// offsets), read before a call writes its return address (the pair may be the same).
fn emit_pc_jump(tr: &mut T, ins: &Inst) -> R<()> {
    tr.cur_pc = ins.pc;
    let u = tr.t.u32;
    let name = ins.name().unwrap_or("");
    let next = match crate::pcflow::call_target(ins).or_else(|| crate::pcflow::bound_call(ins)) {
        Some(t) => tr.u(t),
        None => {
            let s = ins.ssrc0() as u32;
            let lo = tr.sreg(s)?;
            let (bl, _) = tr.code_base()?;
            // The low 32 bits of target - program address: callees lie within 2 GiB of it.
            e(tr.b.i_sub(u, None, lo, bl))?
        }
    };
    if name != "s_setpc_b64" {
        let (lo, hi) = pc_address(tr, ins.pc.wrapping_add(4))?;
        let d = ins.sdst() as u32;
        tr.set_sreg(d, lo)?;
        tr.set_sreg(d + 1, hi)?;
    }
    ok(tr.b.store(tr.pc_var, next, None, []))
}

/// The guest address of the instruction at `pc` (the program's address plus `pc`, sign-extended:
/// callees linked below the program have wrapped pcs).
pub(crate) fn pc_address(tr: &mut T, pc: u32) -> R<(Word, Word)> {
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let (bl, bh) = tr.code_base()?;
    let base = {
        let l = e(tr.b.u_convert(u64t, None, bl))?;
        let h = e(tr.b.u_convert(u64t, None, bh))?;
        let k32 = tr.u(32);
        let h = e(tr.b.shift_left_logical(u64t, None, h, k32))?;
        e(tr.b.bitwise_or(u64t, None, l, h))?
    };
    let off = tr.u64c(pc as i32 as i64 as u64);
    let a = e(tr.b.i_add(u64t, None, base, off))?;
    let lo = e(tr.b.u_convert(u, None, a))?;
    let k32 = tr.u64c(32);
    let h = e(tr.b.shift_right_logical(u64t, None, a, k32))?;
    let hi = e(tr.b.u_convert(u, None, h))?;
    Ok((lo, hi))
}

/// `DS_TR_COUNTS=1`: every translation prints, per mnemonic, how many SPIR-V instructions its
/// guest instructions made (to stderr; for finding what makes a translation long).
fn spirv_counts() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TR_COUNTS").ok().as_deref() == Some("1"))
}

/// The SPIR-V instructions in the functions' blocks so far.
fn spirv_len(tr: &T) -> u32 {
    tr.b.module_ref().functions.iter().flat_map(|f| f.blocks.iter()).map(|b| b.instructions.len() as u32).sum()
}

/// What [`spirv_counts`] prints: the mnemonics by the SPIR-V instructions they made, and what
/// lies outside every guest instruction (block heads, the dispatch, guards) as `other`.
fn print_spirv_counts(tr: &T, guest: usize) {
    let total = spirv_len(tr);
    let mut rows: Vec<(&String, &(u32, u32))> = tr.counts.iter().collect();
    rows.sort_by_key(|r| (std::cmp::Reverse(r.1 .1), r.0.clone()));
    let inside: u32 = rows.iter().map(|r| r.1 .1).sum();
    let mut line = format!("spirv counts: {guest} guest instructions, {total} SPIR-V, other {}", total - inside.min(total));
    for (name, (n, made)) in rows {
        line.push_str(&format!("; {name} {n}x {made}"));
    }
    eprintln!("{line}");
}

fn translate_inst(tr: &mut T, ins: &Inst) -> R<()> {
    tr.cur_pc = ins.pc;
    if spirv_counts() {
        let before = spirv_len(tr);
        let r = translate_one(tr, ins);
        // (Loads by how they reach memory: `:rt` through the guest page table, `:run` so and in
        // a run.)
        let mut name = ins.name().unwrap_or("?").to_string();
        if tr.page_runs.contains_key(&ins.pc) {
            name.push_str(":run");
        } else if matches!(ins.enc, crate::Enc::Mubuf | crate::Enc::Mtbuf) && tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| mem::gpu_resolved(tr, r)) {
            name.push_str(":rt");
        }
        let made = spirv_len(tr).saturating_sub(before);
        let c = tr.counts.entry(name).or_default();
        c.0 += 1;
        c.1 += made;
        r?;
    } else {
        translate_one(tr, ins)?;
    }
    match tr.wave_red.get(&ins.pc).copied() {
        Some(WaveRed::Input { op, vgpr, var }) => {
            let x = tr.vreg(vgpr as u32)?;
            let r = tr.subgroup_reduce(op, x)?;
            ok(tr.b.store(var, r, None, []))?;
        }
        Some(WaveRed::Result { dst, var, scc }) => {
            let r = e(tr.b.load(tr.t.u32, None, var, None, []))?;
            tr.set_sreg(dst as u32, r)?;
            if scc {
                let z = tr.u(0);
                let c = e(tr.b.i_not_equal(tr.t.bool_, None, r, z))?;
                tr.set_scc(c)?;
            }
        }
        None => {}
    }
    if let (Some((pc, reg)), Some(var)) = (tr.spec.probe, tr.probe_var) {
        if ins.pc == pc {
            let n = reg & 0xFFF;
            let v = if reg & PROBE_SGPR != 0 { tr.sreg(n)? } else { tr.vreg(n)? };
            let v = if reg & (PROBE_UINT | PROBE_SINT) != 0 {
                let (u, f) = (tr.t.u32, tr.t.f32);
                let x = if reg & PROBE_SINT != 0 {
                    let i = e(tr.b.bitcast(tr.t.i32, None, v))?;
                    e(tr.b.convert_s_to_f(f, None, i))?
                } else {
                    e(tr.b.convert_u_to_f(f, None, v))?
                };
                e(tr.b.bitcast(u, None, x))?
            } else {
                v
            };
            // (By the lanes the instruction runs for: in a waterfall loop each keeps its own pass's.)
            let act = tr.active()?;
            tr.guarded(act, &mut |tr| ok(tr.b.store(var, v, None, [])))?;
        }
    }
    if let Some((pc, g)) = tr.spec.dump {
        if ins.pc == pc {
            if g[2] & DUMP_POS != 0 && ins.enc == Enc::Exp {
                emit_pos_dump(tr, ins, g)?;
            } else {
                emit_dump(tr, g)?;
            }
        }
    }
    Ok(())
}

/// Positions-only vertex dump at a position export (see `Spec::dump`): the
/// four exported registers of each vertex of the selected instances.
fn emit_pos_dump(tr: &mut T, ins: &Inst, g: [u32; 3]) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let (Some(buf), Some((vi, ii))) = (tr.dump_buf, tr.vertex_ids) else { return Ok(()) };
    let count = (g[2] & !DUMP_POS).clamp(1, DUMP_DWORDS / 4 / DUMP_POS_VERTICES);
    let first = tr.u(g[0]);
    let v = e(tr.b.i_sub(u, None, vi, first))?;
    let pn = tr.u(DUMP_POS_VERTICES);
    let inside = e(tr.b.u_less_than(bt, None, v, pn))?;
    let inst = tr.u(g[1]);
    let k = e(tr.b.i_sub(u, None, ii, inst))?;
    let cn = tr.u(count);
    let ours = e(tr.b.u_less_than(bt, None, k, cn))?;
    let cond = e(tr.b.logical_and(bt, None, inside, ours))?;
    tr.guarded(cond, &mut |tr| {
        let kp = e(tr.b.i_mul(u, None, k, pn))?;
        let slot = e(tr.b.i_add(u, None, kp, v))?;
        let four = tr.u(4);
        let base = e(tr.b.i_mul(u, None, slot, four))?;
        let z = tr.u(0);
        for c in 0..4u32 {
            let val = tr.vreg(ins.exp_src(c as usize) as u32)?;
            let kk = tr.u(c);
            let i = e(tr.b.i_add(u, None, base, kk))?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
            ok(tr.b.store(p, val, None, []))?;
        }
        Ok(())
    })
}

/// Register dump of the invocations of workgroup `g`, or of a range of
/// vertices (see `Spec::dump`).
fn emit_dump(tr: &mut T, g: [u32; 3]) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let (buf, li, cond) = match (tr.dump_buf, tr.wg_id, tr.local_index, tr.vertex_ids) {
        (Some(buf), Some(wg), Some(li), _) => {
            let mut cond = tr.bool_c(true);
            for (k, gk) in g.iter().enumerate() {
                let c = e(tr.b.composite_extract(u, None, wg, [k as u32]))?;
                let kk = tr.u(*gk);
                let eq = e(tr.b.i_equal(bt, None, c, kk))?;
                cond = e(tr.b.logical_and(bt, None, cond, eq))?;
            }
            (buf, li, cond)
        }
        (Some(buf), _, _, Some((vi, ii))) => {
            let count = g[2].clamp(1, DUMP_DWORDS / DUMP_STRIDE);
            let per = DUMP_DWORDS / DUMP_STRIDE / count;
            let first = tr.u(g[0]);
            let v = e(tr.b.i_sub(u, None, vi, first))?;
            let pn = tr.u(per);
            let inside = e(tr.b.u_less_than(bt, None, v, pn))?;
            let inst = tr.u(g[1]);
            let k = e(tr.b.i_sub(u, None, ii, inst))?;
            let cn = tr.u(count);
            let ours = e(tr.b.u_less_than(bt, None, k, cn))?;
            let cond = e(tr.b.logical_and(bt, None, inside, ours))?;
            let kp = e(tr.b.i_mul(u, None, k, pn))?;
            let slot = e(tr.b.i_add(u, None, kp, v))?;
            (buf, slot, cond)
        }
        _ => return Ok(()),
    };
    tr.guarded(cond, &mut |tr| {
        let stride = tr.u(DUMP_STRIDE);
        let base = e(tr.b.i_mul(u, None, li, stride))?;
        let z = tr.u(0);
        let put = |tr: &mut T, k: u32, v: Word| -> R<()> {
            let kk = tr.u(k);
            let i = e(tr.b.i_add(u, None, base, kk))?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
            ok(tr.b.store(p, v, None, []))
        };
        for k in 0..256 {
            let v = tr.vreg(k)?;
            put(tr, k, v)?;
        }
        for k in 0..128 {
            let v = tr.sreg(k)?;
            put(tr, 256 + k, v)?;
        }
        let s = tr.get_scc()?;
        let s = tr.bool_to_u(s)?;
        put(tr, 384, s)?;
        let k385 = tr.u(385);
        let i = e(tr.b.i_add(u, None, base, k385))?;
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
        let n = e(tr.b.load(u, None, p, None, []))?;
        let one = tr.u(1);
        let n1 = e(tr.b.i_add(u, None, n, one))?;
        ok(tr.b.store(p, n1, None, []))
    })
}

fn translate_one(tr: &mut T, ins: &Inst) -> R<()> {
    match ins.enc {
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk | Enc::Sopp => {
            alu::scalar(tr, ins)?;
            own_lane_exec(tr, ins)
        }
        Enc::Vop3 if ins.interp16().is_some() => mem::interp16(tr, ins),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => alu::vector(tr, ins),
        Enc::Smem => mem::smem(tr, ins),
        Enc::Vintrp => mem::interp(tr, ins),
        Enc::Mubuf | Enc::Mtbuf => mem::buffer(tr, ins),
        Enc::Mimg => mem::image(tr, ins),
        Enc::Exp => mem::export(tr, ins),
        Enc::Ds => mem::ds(tr, ins),
        Enc::Global => mem::global(tr, ins),
        Enc::Flat => mem::guest_global(tr, ins),
        Enc::Scratch => mem::scratch(tr, ins),
    }
}

/// A spec as one line of words and back (`to_words`, `from_words`): every field in order, the
/// flags as one mask. The runtime's learned store keeps the exact key spec of each compute
/// pipeline a session made this way, so that its compute step can make all of them again after a
/// driver update or a refused store (2026-11-21: the learned specs, five fields, could not name
/// batched programs' address variants, LOD-statistics variants or every buffer-format mix, and a
/// store the compute step made again left ~330 compute pipelines to first sessions). Both take
/// every field by name: a field added to `Spec` fails to compile here until it is written too.
impl Spec {
    pub fn to_words(&self) -> String {
        let Spec {
            stage,
            user_sgprs,
            user_base,
            code_base,
            wave64,
            ps_input_addr,
            ps_inputs,
            barycentric,
            bary_gs,
            mrt,
            cs_local_size,
            cs_rsrc2,
            resources,
            binding_base,
            probe,
            dump,
            force_dispatcher,
            dispatcher_for_loops,
            dom_nest,
            reg_vars,
            lane_guards,
            mip_views,
            lod_stats,
            lod_lean,
            learn,
            early_tests,
            early_ok,
            depth_side,
            per_lane,
            lane_votes,
            lockstep_off,
            tr_set,
            sg_waves,
            sg_appends,
            known_active,
            hw_bounds,
            bvh_miss,
            bvh_hw,
            base_instance_sgpr,
            sgpr_pc,
            addresses,
            batched,
            write_marks,
            marks_untouched,
            touch_test,
            mark_twice,
            touch_twice,
            part_twice,
            dep_loads,
            marks_part,
            marks_held,
            marks_lean,
            sgpr_ubo,
            gpu_loads,
            gpu_res,
            pt_linear,
            lds_device,
            pops_interlock,
            ms_real,
            wave_sg64,
            pair_waves,
            partial,
            outlier,
            pos_xform,
            ngg_mesh,
            fused_back,
            tess,
        } = self;
        let flags = [
            *wave64,
            *barycentric,
            *bary_gs,
            *force_dispatcher,
            *dispatcher_for_loops,
            *dom_nest,
            *reg_vars,
            *lane_guards,
            *mip_views,
            *lod_stats,
            *lod_lean,
            *early_tests,
            *early_ok,
            *per_lane,
            *lane_votes,
            *lockstep_off,
            *sg_waves,
            *sg_appends,
            *known_active,
            *hw_bounds,
            *addresses,
            *batched,
            *write_marks,
            *marks_untouched,
            *touch_test,
            *mark_twice,
            *touch_twice,
            *part_twice,
            *dep_loads,
            *marks_part,
            *marks_held,
            *pt_linear,
            *lds_device,
            *wave_sg64,
            *partial,
            *marks_lean,
            *depth_side == DepthSide::Less,
            *depth_side == DepthSide::Greater,
            *bvh_miss,
            matches!(learn, Learn::Tables(_)),
            // Bit 40: `bvh_hw` on the gta-rt branch, whose spec files are in use.
            false,
            matches!(learn, Learn::Pools(_)),
            *bvh_hw,
            *pair_waves,
            *pops_interlock,
            *ms_real,
        ];
        let mask: u64 = flags.iter().enumerate().fold(0, |m, (i, &f)| m | (f as u64) << i);
        let opt = |o: Option<String>| o.unwrap_or_else(|| "-".into());
        let mut w: Vec<String> = vec![
            "s1".into(),
            match stage {
                Stage::Vertex => "v",
                Stage::Fragment => "f",
                Stage::Compute => "c",
            }
            .into(),
            user_sgprs.to_string(),
            user_base.to_string(),
            format!("{code_base:x}"),
            ps_input_addr.to_string(),
            format!("{mask:x}"),
            format!("{},{},{}", cs_local_size[0], cs_local_size[1], cs_local_size[2]),
            cs_rsrc2.to_string(),
            binding_base.to_string(),
            opt(probe.map(|(a, b)| format!("{a},{b}"))),
            opt(dump.map(|(a, b)| format!("{a},{},{},{}", b[0], b[1], b[2]))),
            opt(base_instance_sgpr.map(|v| v.to_string())),
            opt(sgpr_pc.map(|v| v.to_string())),
            sgpr_ubo.to_string(),
            format!("{gpu_loads:x}"),
            format!("{gpu_res:x}"),
            opt(outlier.map(|(a, b)| format!("{a},{b:x}"))),
        ];
        w.push(mrt.iter().map(|m| if m.swizzle == 0 { format!("{}.{}", m.export_format, m.class) } else { format!("{}.{}.{}", m.export_format, m.class, m.swizzle) }).collect::<Vec<_>>().join(","));
        w.push(if ps_inputs.is_empty() {
            "-".into()
        } else {
            ps_inputs.iter().map(|i| format!("{}.{}.{}{}", i.param, i.flat as u8, i.default.map_or("-".into(), |d| d.to_string()), if i.custom { ".c" } else { "" })).collect::<Vec<_>>().join(",")
        });
        let dim = |d: ImageDim| match d {
            ImageDim::D1 => 0,
            ImageDim::D2 => 1,
            ImageDim::D3 => 2,
            ImageDim::Cube => 3,
            ImageDim::D1Array => 4,
            ImageDim::D2Array => 5,
            ImageDim::D2Msaa => 6,
            ImageDim::D2MsaaArray => 7,
            ImageDim::CubeArray => 8,
            ImageDim::D3OrD2 => 9,
        };
        let class = |c: NumClass| match c {
            NumClass::Float => 0,
            NumClass::Sint => 1,
            NumClass::Uint => 2,
        };
        w.push(if resources.is_empty() {
            "-".into()
        } else {
            resources
                .iter()
                .map(|r| match r {
                    ResSpec::Buffer { format, dst_sel } => format!("b{format}.{dst_sel}"),
                    // (The order only when set: words written before it existed read the same.)
                    ResSpec::Image { dim: d, class: c, depth, order: 0 } => format!("i{}.{}.{}", dim(*d), class(*c), *depth as u8),
                    ResSpec::Image { dim: d, class: c, depth, order } => format!("i{}.{}.{}.{order}", dim(*d), class(*c), *depth as u8),
                    ResSpec::Sampler => "s".into(),
                    ResSpec::TexelSampler => "t".into(),
                    ResSpec::Global => "g".into(),
                    ResSpec::ResidentImage { dim: d, class: c } => format!("h{}.{}", dim(*d), class(*c)),
                })
                .collect::<Vec<_>>()
                .join(",")
        });
        // (Only when set, after the rest: words written before it existed read the same.)
        if *pos_xform != 0 {
            w.push(format!("x{pos_xform}"));
        }
        if *ngg_mesh {
            w.push("n".into());
        }
        if *tess != 0 {
            w.push(format!("T{tess:x}"));
        }
        if *tr_set != 0 {
            w.push(format!("t{tr_set}"));
        }
        if *fused_back != 0 {
            w.push(format!("h{fused_back:x}"));
        }
        if learn.growth() != 0 {
            w.push(format!("g{}", learn.growth()));
        }
        w.join(" ")
    }

    pub fn from_words(line: &str) -> Option<Spec> {
        let mut t = line.split_whitespace();
        if t.next()? != "s1" {
            return None;
        }
        let stage = match t.next()? {
            "v" => Stage::Vertex,
            "f" => Stage::Fragment,
            "c" => Stage::Compute,
            _ => return None,
        };
        let user_sgprs: u16 = t.next()?.parse().ok()?;
        let user_base: u16 = t.next()?.parse().ok()?;
        let code_base = u64::from_str_radix(t.next()?, 16).ok()?;
        let ps_input_addr: u32 = t.next()?.parse().ok()?;
        let mask = u64::from_str_radix(t.next()?, 16).ok()?;
        let f = |i: u32| mask >> i & 1 == 1;
        let ls: Vec<u32> = t.next()?.split(',').map(|v| v.parse().ok()).collect::<Option<Vec<u32>>>()?;
        if ls.len() != 3 {
            return None;
        }
        let cs_rsrc2: u32 = t.next()?.parse().ok()?;
        let binding_base: u32 = t.next()?.parse().ok()?;
        let opt = |w: &str| if w == "-" { None } else { Some(w.to_string()) };
        let nums = |w: &str| w.split(',').map(|v| v.parse::<u32>().ok()).collect::<Option<Vec<u32>>>();
        let probe = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let n = nums(&v)?;
                if n.len() != 2 {
                    return None;
                }
                Some((n[0], n[1]))
            }
        };
        let dump = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let n = nums(&v)?;
                if n.len() != 4 {
                    return None;
                }
                Some((n[0], [n[1], n[2], n[3]]))
            }
        };
        let base_instance_sgpr = match opt(t.next()?) {
            None => None,
            Some(v) => Some(v.parse::<u16>().ok()?),
        };
        let sgpr_pc = match opt(t.next()?) {
            None => None,
            Some(v) => Some(v.parse::<u32>().ok()?),
        };
        let sgpr_ubo: u8 = t.next()?.parse().ok()?;
        let gpu_loads = u64::from_str_radix(t.next()?, 16).ok()?;
        let gpu_res = u64::from_str_radix(t.next()?, 16).ok()?;
        let outlier = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let (a, b) = v.split_once(',')?;
                Some((a.parse::<u32>().ok()?, u64::from_str_radix(b, 16).ok()?))
            }
        };
        let mrt_w: Vec<&str> = t.next()?.split(',').collect();
        if mrt_w.len() != 8 {
            return None;
        }
        let mut mrt = [MrtSpec::default(); 8];
        for (m, w) in mrt.iter_mut().zip(mrt_w) {
            let mut f = w.split('.');
            let (a, b, c) = (f.next()?, f.next()?, f.next());
            if f.next().is_some() {
                return None;
            }
            *m = MrtSpec { export_format: a.parse().ok()?, class: b.parse().ok()?, swizzle: c.map_or(Some(0), |c| c.parse().ok())? };
        }
        let ps_w = t.next()?;
        let ps_inputs = if ps_w == "-" {
            Vec::new()
        } else {
            ps_w.split(',')
                .map(|w| {
                    let mut p = w.split('.');
                    let param: u8 = p.next()?.parse().ok()?;
                    let flat = p.next()? == "1";
                    let d = p.next()?;
                    let default = if d == "-" { None } else { Some(d.parse::<u8>().ok()?) };
                    let custom = p.next() == Some("c");
                    Some(PsInput { param, flat, default, custom })
                })
                .collect::<Option<Vec<_>>>()?
        };
        let res_w = t.next()?;
        let dim = |v: u32| {
            Some(match v {
                0 => ImageDim::D1,
                1 => ImageDim::D2,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                4 => ImageDim::D1Array,
                5 => ImageDim::D2Array,
                6 => ImageDim::D2Msaa,
                7 => ImageDim::D2MsaaArray,
                8 => ImageDim::CubeArray,
                9 => ImageDim::D3OrD2,
                _ => return None,
            })
        };
        let class = |v: u32| {
            Some(match v {
                0 => NumClass::Float,
                1 => NumClass::Sint,
                2 => NumClass::Uint,
                _ => return None,
            })
        };
        let resources = if res_w == "-" {
            Vec::new()
        } else {
            res_w
                .split(',')
                .map(|w| {
                    if w == "s" {
                        return Some(ResSpec::Sampler);
                    }
                    if w == "t" {
                        return Some(ResSpec::TexelSampler);
                    }
                    if w == "g" {
                        return Some(ResSpec::Global);
                    }
                    if let Some(b) = w.strip_prefix('b') {
                        let (a, d) = b.split_once('.')?;
                        return Some(ResSpec::Buffer { format: a.parse().ok()?, dst_sel: d.parse().ok()? });
                    }
                    if let Some(h) = w.strip_prefix('h') {
                        let (d, c) = h.split_once('.')?;
                        return Some(ResSpec::ResidentImage { dim: dim(d.parse().ok()?)?, class: class(c.parse().ok()?)? });
                    }
                    let i = w.strip_prefix('i')?;
                    let n = i.split('.').map(|v| v.parse::<u32>().ok()).collect::<Option<Vec<u32>>>()?;
                    if !matches!(n.len(), 3 | 4) {
                        return None;
                    }
                    Some(ResSpec::Image { dim: dim(n[0])?, class: class(n[1])?, depth: n[2] == 1, order: n.get(3).map_or(Some(0), |&o| o.try_into().ok())? })
                })
                .collect::<Option<Vec<_>>>()?
        };
        // (Optional tokens: x<pos_xform>, n (ngg_mesh), t<tr_set>, h<fused_back, hex>, T<tess, hex>,
        // g<Learn::growth>.)
        let (mut pos_xform, mut ngg_mesh, mut tr_set, mut fused_back, mut tess, mut growth) = (0, false, 0, 0, 0, 0u8);
        for x in t {
            if let Some(v) = x.strip_prefix('T') {
                tess = u64::from_str_radix(v, 16).ok()?;
            } else if let Some(v) = x.strip_prefix('x') {
                pos_xform = v.parse().ok()?;
            } else if let Some(v) = x.strip_prefix('h') {
                fused_back = u32::from_str_radix(v, 16).ok()?;
            } else if let Some(v) = x.strip_prefix('t') {
                tr_set = v.parse().ok()?;
            } else if let Some(v) = x.strip_prefix('g') {
                growth = v.parse().ok().filter(|&g| g <= Learn::MOST)?;
            } else if x == "n" {
                ngg_mesh = true;
            } else {
                return None;
            }
        }
        Some(Spec {
            stage,
            user_sgprs,
            user_base,
            code_base,
            wave64: f(0),
            ps_input_addr,
            ps_inputs,
            barycentric: f(1),
            bary_gs: f(2),
            mrt,
            cs_local_size: [ls[0], ls[1], ls[2]],
            cs_rsrc2,
            resources,
            binding_base,
            probe,
            dump,
            force_dispatcher: f(3),
            dispatcher_for_loops: f(4),
            dom_nest: f(5),
            reg_vars: f(6),
            lane_guards: f(7),
            mip_views: f(8),
            lod_stats: f(9),
            lod_lean: f(10),
            learn: if f(41) { Learn::Pools(growth) } else if f(39) { Learn::Tables(growth) } else { Learn::No },
            early_tests: f(11),
            early_ok: f(12),
            depth_side: DepthSide::of(f(36) as u32 | (f(37) as u32) << 1),
            per_lane: f(13),
            lane_votes: f(14),
            lockstep_off: f(15),
            tr_set,
            sg_waves: f(16),
            sg_appends: f(17),
            known_active: f(18),
            hw_bounds: f(19),
            bvh_miss: f(38),
            bvh_hw: f(42),
            pair_waves: f(43),
            pops_interlock: f(44),
            ms_real: f(45),
            base_instance_sgpr,
            sgpr_pc,
            addresses: f(20),
            batched: f(21),
            write_marks: f(22),
            marks_untouched: f(23),
            touch_test: f(24),
            mark_twice: f(25),
            touch_twice: f(26),
            part_twice: f(27),
            dep_loads: f(28),
            marks_part: f(29),
            marks_held: f(30),
            sgpr_ubo,
            gpu_loads,
            gpu_res,
            pt_linear: f(31),
            lds_device: f(32),
            wave_sg64: f(33),
            partial: f(34),
            marks_lean: f(35),
            outlier,
            pos_xform,
            ngg_mesh,
            fused_back,
            tess,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `Spec::to_words` and `from_words`: every field away from its default comes back.
    #[test]
    fn spec_words_round_trip() {
        let mut s = cs_spec([16, 4, 2]);
        let mut flip = 0u32;
        let mut b = || {
            flip += 1;
            flip % 3 != 0
        };
        s.stage = Stage::Compute;
        s.user_sgprs = 12;
        s.user_base = 3;
        s.code_base = 0x10_0889_a200;
        s.wave64 = b();
        s.ps_input_addr = 0x7f;
        s.ps_inputs = vec![PsInput { param: 3, flat: true, default: None, custom: false }, PsInput { param: 7, flat: false, default: Some(2), custom: true }];
        s.barycentric = b();
        s.bary_gs = b();
        s.mrt[0] = MrtSpec { export_format: 4, class: 2, swizzle: 0 };
        s.mrt[7] = MrtSpec { export_format: 9, class: 1, swizzle: MrtSpec::pack_perm([2, 1, 0, 3]) };
        s.cs_rsrc2 = 0x8984;
        s.resources = vec![
            ResSpec::Buffer { format: 20, dst_sel: 4 },
            ResSpec::Image { dim: ImageDim::D2Array, class: NumClass::Uint, depth: true, order: 0 },
            ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Sint, depth: false, order: 0 },
            ResSpec::ResidentImage { dim: ImageDim::Cube, class: NumClass::Float },
            ResSpec::Sampler,
            ResSpec::Global,
        ];
        s.binding_base = 5;
        s.probe = Some((3, 9));
        s.dump = Some((1, [2, 3, 4]));
        s.force_dispatcher = b();
        s.dispatcher_for_loops = b();
        s.dom_nest = b();
        s.reg_vars = b();
        s.lane_guards = b();
        s.mip_views = b();
        s.lod_stats = b();
        s.lod_lean = b();
        s.learn = Learn::Pools(1);
        s.early_tests = b();
        s.early_ok = b();
        s.per_lane = b();
        s.lane_votes = b();
        s.lockstep_off = b();
        s.sg_waves = b();
        s.sg_appends = b();
        s.known_active = b();
        s.hw_bounds = b();
        s.bvh_miss = b();
        s.bvh_hw = true;
        s.base_instance_sgpr = Some(6);
        s.sgpr_pc = Some(0x140);
        s.addresses = b();
        s.batched = b();
        s.write_marks = b();
        s.marks_untouched = b();
        s.touch_test = b();
        s.mark_twice = b();
        s.touch_twice = b();
        s.part_twice = b();
        s.dep_loads = b();
        s.marks_part = b();
        s.marks_held = b();
        s.sgpr_ubo = 7;
        s.gpu_loads = 0xdead_beef_0000_1234;
        s.gpu_res = 0x55;
        s.pt_linear = b();
        s.lds_device = b();
        s.pops_interlock = b();
        s.ms_real = b();
        s.wave_sg64 = b();
        s.pair_waves = b();
        s.partial = b();
        s.marks_lean = b();
        s.depth_side = DepthSide::Greater;
        s.outlier = Some((11, 0xabc));
        s.pos_xform = POS_GL_Z | POS_NEG_X | clip_bits(0x60_0301);
        let w = s.to_words();
        assert_eq!(Spec::from_words(&w).as_ref(), Some(&s), "{w}");
        // (A spec of a given set of translation switches comes back with it, and with its hash.)
        for set in [tr_set::GIVEN, tr_set::GIVEN | tr_set::SEVEN, tr_set::GIVEN | tr_set::MARK_RUNS | tr_set::INFO_ONCE] {
            use std::hash::{Hash, Hasher};
            let one = Spec { tr_set: set, ..s.clone() };
            let back = Spec::from_words(&one.to_words()).unwrap();
            let h = |x: &Spec| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                x.hash(&mut h);
                h.finish()
            };
            assert_eq!((&back, h(&back)), (&one, h(&one)), "set {set}");
            assert!(set == tr_set::GIVEN || h(&one) != h(&s));
        }
        // The defaults too, and every flag on in turn (the mask's bits stay apart).
        let d = cs_spec([8, 8, 1]);
        assert_eq!(Spec::from_words(&d.to_words()).as_ref(), Some(&d));
        for learn in [Learn::No, Learn::Tables(0), Learn::Pools(0), Learn::Tables(2)] {
            let one = Spec { learn, ..cs_spec([64, 1, 1]) };
            assert_eq!(Spec::from_words(&one.to_words()).as_ref(), Some(&one));
        }
        for one in [Spec { bvh_hw: true, ..cs_spec([64, 1, 1]) }, Spec { bvh_miss: true, ..cs_spec([64, 1, 1]) }] {
            assert_eq!(Spec::from_words(&one.to_words()).as_ref(), Some(&one));
        }
        assert!(Spec::from_words("s1 c 2").is_none());
        assert!(Spec::from_words(&format!("{w} extra")).is_none());
    }

    /// V_MED3_F32 with the fog's operands, med3(71.0, v0, 0) (assembled here: VOP3 0x157, a
    /// literal, v0, the inline 0): translated with the hardware's NaN rule, bit tests and a
    /// select, no `OpIsNan`. `RDNA_GS_DUMP=<dir>` writes the module there for spirv-val.
    /// GDS addressing (Astro Bot's tile counters): M0 = 0x0c600020 is base 0xc60, size 32; a
    /// ds_add_rtn_u32 at offset 8 counts at 0xc68. The same program translated (the GDS address
    /// from M0's high half, bounded by its low half: a shift right by 16 and an unsigned compare,
    /// no warning) and run on the emulator (the counts land at 0xc68, nothing at 0x28; an access
    /// past the size is dropped and returns 0).
    #[test]
    fn gds_address_from_m0_high_half() {
        let program = |offset: u32| {
            vec![
                0xbefc_03ff, 0x0c60_0020, // s_mov_b32 m0, 0x0c600020
                0x7e00_0280,              // v_mov_b32 v0, 0
                0x7e02_0281,              // v_mov_b32 v1, 1
                0xd882_0000 | offset,     // ds_add_rtn_u32 v2, v0, v1 offset:<offset> gds
                0x0200_0100,
                0xbf81_0000,              // s_endpgm
            ]
        };
        let code = crate::decode_program(&program(8)).unwrap();
        assert_eq!(code[3].name(), Some("ds_add_rtn_u32"));
        assert!(code[3].ds_gds());
        let spec = cs_spec([4, 1, 1]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let mut ops = Vec::new();
        let mut i = 5;
        while i < out.spirv.len() {
            ops.push(out.spirv[i] & 0xFFFF);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        assert!(ops.contains(&194), "OpShiftRightLogical: the base from M0[31:16]");
        assert!(ops.contains(&176), "OpULessThan: the size bound from M0[15:0]");
        for (offset, at, count) in [(8u32, 0xc68usize, 4u32), (0x20, 0xc80, 0)] {
            let code = crate::decode_program(&program(offset)).unwrap();
            struct NoMem;
            impl crate::emu::Env for NoMem {
                fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
                    false
                }
                fn write(&mut self, _: u64, _: &[u8]) {}
                fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
                    None
                }
                fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
            }
            let mut env = NoMem;
            let launch = crate::emu::Launch { wave64: false, local_size: [4, 1, 1], rsrc2: 0, user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 0, code_base: 0, float_mode: 0xC0, probe: None };
            let mut g = crate::emu::Group::new(&code, &mut env, launch);
            g.run(1000).unwrap();
            let dw = |a: usize| u32::from_le_bytes(g.gds[a..a + 4].try_into().unwrap());
            assert_eq!(dw(at), count, "offset {offset:#x}");
            assert_eq!(dw(0x28), 0);
        }
    }

    /// ds_ordered_count in lockstep, with one wave a workgroup and with two, waits for the wave's turn
    /// (`mem::ds`'s ordered count): the loop is there and the module is well formed.
    #[test]
    fn ordered_count_waits_for_its_turn() {
        let words = [
            0xbefc_0380,              // s_mov_b32 m0, 0
            0x7e02_0281,              // v_mov_b32 v1, 1
            0xd8fe_0300, 0x0200_0001, // ds_ordered_count v2, v1 offset1:3 gds (release, done)
            0xd834_0000, 0x0000_0201, // ds_write_b32 v1, v2 (shared memory: lockstep)
            0xbf81_0000,              // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[2].name(), Some("ds_ordered_count"));
        let plan = crate::analysis::analyze(&code, 0, 0);
        for size in [[64, 1, 1], [128, 1, 1]] {
            let mut spec = cs_spec(size);
            spec.wave64 = true;
            spec.cs_rsrc2 |= 1 << 15; // 128 dwords of LDS
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(!out.warnings.iter().any(|w| w.contains("approximated")), "{:?}", out.warnings);
            assert!(wellformed::ops(&out.spirv).any(|(op, _)| op == 246), "OpLoopMerge");
        }
    }

    /// A vertex stage's v_readfirstlane reads the lane's own value (no subgroup ballot), counted and
    /// named; with `DS_VS_FIRST_LANE=subgroup` the subgroup's first active lane as before.
    #[test]
    fn a_vertex_stages_first_lane_read_can_take_the_lanes_own_value() {
        // v_readfirstlane_b32 s1, v0; v_mov_b32 v1, s1; exp pos0 v0-v3 done; s_endpgm
        let words = [0x7E02_0500, 0x7E02_0201, 0xF800_08CF, 0x0302_0100, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].name(), Some("v_readfirstlane_b32"));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.user_base = 8;
        spec.wave64 = true;
        // OpGroupNonUniformBallot (339).
        let ballots = |w: &[u32]| {
            let (mut i, mut n) = (5, 0);
            while i < w.len() {
                n += (w[i] & 0xFFFF == 339) as usize;
                i += (w[i] >> 16).max(1) as usize;
            }
            n
        };
        let with = |own: bool, spec: &Spec| {
            VS_FIRST_LANE_TEST.with(|c| c.set(Some(own)));
            let o = translate(&code, &plan, spec);
            VS_FIRST_LANE_TEST.with(|c| c.set(None));
            o.unwrap()
        };
        let sites = VS_OWN_LANE_SITES.load(std::sync::atomic::Ordering::Relaxed);
        let own = with(true, &spec);
        spirv_val(&own.spirv).unwrap();
        assert_eq!(ballots(&own.spirv), 0, "the lane's own value");
        assert!(VS_OWN_LANE_SITES.load(std::sync::atomic::Ordering::Relaxed) > sites, "counted");
        assert!(own.warnings.iter().any(|w| w.contains("own value")), "named");
        let off = with(false, &spec);
        assert!(ballots(&off.spirv) > 0, "off: the subgroup's first lane");
    }

    /// LDS written and read back in divergent code (a lane-dependent s_cbranch_execz, several
    /// waves told apart by a v_readfirstlane, so no lockstep): hardware lanes see each other's
    /// completed writes, so the read is ordered after the write by a memory barrier (no
    /// execution barrier, which divergent code cannot hold), not left unordered.
    #[test]
    fn divergent_lds_write_then_read_is_fenced() {
        let words = [
            0x7e02_0500,              // v_readfirstlane_b32 s1, v0
            0x3402_0082,              // v_lshlrev_b32 v1, 2, v0
            0x7d88_0082,              // v_cmp_gt_u32 vcc, 2, v0
            0xbe80_3c6a,              // s_and_saveexec_b32 s0, vcc_lo
            0xbf88_0004,              // s_cbranch_execz +4
            0xd834_0000, 0x0000_0001, // ds_write_b32 v1, v0
            0xd8d8_0000, 0x0200_0001, // ds_read_b32 v2, v1
            0x887e_007e,              // s_or_b32 exec_lo, exec_lo, s0
            0xbf81_0000,              // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[4..8], ["s_cbranch_execz", "ds_write_b32", "ds_read_b32", "s_or_b32"], "{names:?}");
        let mut spec = cs_spec([128, 1, 1]);
        spec.wave64 = false;
        spec.cs_rsrc2 |= 1 << 15; // 128 dwords of LDS
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("not ordered")), "{:?}", out.warnings);
        let mut ops = Vec::new();
        let mut i = 5;
        while i < out.spirv.len() {
            ops.push(out.spirv[i] & 0xFFFF);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        // One before the write (what came before the block is unknown) and one before the read.
        assert_eq!(ops.iter().filter(|&&o| o == 225).count(), 2, "OpMemoryBarrier");
        if let Ok(dir) = std::env::var("RDNA_GS_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/divergent_lds.spv"), bytes).unwrap();
        }
    }

    /// Workgroup memory is declared as large as the program asks (15488 and 16128 dwords
    /// were cut to 12288 once, so dwords past 48 KiB read 0); past the hardware's 16384 dwords
    /// without `lds_device` the translation fails instead.
    #[test]
    fn workgroup_memory_has_the_size_the_program_asks_for() {
        let words = [
            0xd834_0000, 0x0000_0001, // ds_write_b32 v1, v0
            0xbf81_0000,              // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let declared = |dwords: u32| -> Result<Vec<u32>, String> {
            let mut spec = cs_spec([64, 1, 1]);
            spec.cs_rsrc2 = (dwords / 128) << 15;
            let out = translate(&code, &plan, &spec)?;
            spirv_val(&out.spirv).unwrap();
            assert!(!out.warnings.iter().any(|w| w.contains("clamped")), "{:?}", out.warnings);
            // Lengths of the arrays, from OpTypeArray (28) and the OpConstant (43) it names.
            let (mut consts, mut arrays, mut i) = (std::collections::HashMap::new(), Vec::new(), 5);
            while i < out.spirv.len() {
                let n = ((out.spirv[i] >> 16) as usize).max(1);
                match out.spirv[i] & 0xFFFF {
                    43 if n == 4 => {
                        consts.insert(out.spirv[i + 2], out.spirv[i + 3]);
                    }
                    28 => arrays.push(out.spirv[i + 3]),
                    _ => {}
                }
                i += n;
            }
            Ok(arrays.iter().filter_map(|id| consts.get(id).copied()).collect())
        };
        for dwords in [15488, 16128] {
            let lens = declared(dwords).unwrap();
            assert!(lens.contains(&dwords), "{dwords}: {lens:?}");
            assert!(!lens.contains(&12288), "{dwords}: {lens:?}");
        }
        let err = declared(16512).unwrap_err();
        assert!(err.contains("16512"), "{err}");
    }

    /// A returning LDS atomic of a wave64 runs for lanes 0-31, then past a workgroup barrier for
    /// lanes 32-63: its results rank the lanes in their order. One that returns nothing, or a
    /// wave32's, is a single atomic.
    #[test]
    fn returning_lds_atomics_run_in_lane_order() {
        use crate::tables::*;
        let op = |n: &str| DS.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let count = |name: &str, wave64: bool| {
            let words = [(0x36 << 26) | (op(name) << 18), 0x0200_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[0].name(), Some(name));
            let plan = crate::analysis::analyze(&code, 0, 0);
            let mut spec = cs_spec([256, 1, 1]);
            spec.wave64 = wave64;
            spec.cs_rsrc2 = 1 << 15;
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let (mut atomics, mut between, mut barriers, mut i) = (0, 0, 0, 5);
            while i < out.spirv.len() {
                match out.spirv[i] & 0xFFFF {
                    234 => {
                        atomics += 1;
                        between = if atomics == 2 { barriers } else { 0 };
                        barriers = 0;
                    }
                    224 => barriers += 1,
                    _ => {}
                }
                i += ((out.spirv[i] >> 16) as usize).max(1);
            }
            (atomics, between)
        };
        assert_eq!(count("ds_add_rtn_u32", true), (2, 1));
        assert_eq!(count("ds_add_u32", true), (1, 0));
        assert_eq!(count("ds_add_rtn_u32", false), (1, 0));
    }

    #[test]
    fn med3_takes_the_hardware_nan_rule() {
        let words = [0xd557_0000, 0x0202_00ff, 0x428e_0000, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let spec = cs_spec([64, 1, 1]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let mut ops = Vec::new();
        let mut i = 5;
        while i < out.spirv.len() {
            ops.push(out.spirv[i] & 0xFFFF);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        let count = |op: u32| ops.iter().filter(|&&o| o == op).count();
        assert_eq!(count(156), 0, "OpIsNan");
        assert!(count(172) >= 3, "OpUGreaterThan: the three NaN tests");
        assert!(count(169) >= 1, "OpSelect");
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join("med3.spv"), out.spirv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
        }
    }

    /// `spirv-val` of a module (Vulkan 1.2 rules); Ok when the tool is not installed.
    pub(crate) fn spirv_val(words: &[u32]) -> Result<(), String> {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let Ok(mut c) = Command::new("spirv-val").args(["--target-env", "vulkan1.2", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() else { return Ok(()) };
        c.stdin.take().unwrap().write_all(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())?;
        let out = c.wait_with_output().map_err(|e| e.to_string())?;
        if out.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&out.stderr).into_owned()) }
    }

    pub(crate) fn cs_spec(local: [u32; 3]) -> Spec {
        Spec::compute(local)
    }

    /// The tile classification's append kernel (cs 0x10088ab000 of PPSA01341
    /// 01.007.000; one invocation per tile, 8x8 per wave): lane 0 of each
    /// wave reserves the slots counted with v_bcnt of the class masks.
    #[test]
    fn lane0_election_of_mask_counted_append() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let e = lane0_elections(&code, &cs_spec([8, 8, 1]));
        // v_cmp_lg_u32 vcc, 0, v0 (v0 = ly * 8 + lx): operand 1 is the lane.
        assert_eq!(e.into_iter().collect::<Vec<_>>(), vec![(0x9c, 1)]);
        // Not for groups of several waves.
        assert!(lane0_elections(&code, &cs_spec([16, 8, 1])).is_empty());
    }

    /// A dispatch sized in threads (`Spec::partial`): the size is read from the SGPR data and
    /// EXEC starts as a compare against it, with and without wave masks; no instruction counts
    /// as known active. `RDNA_GAPS_DUMP=<dir>` writes the modules there for spirv-val.
    #[test]
    fn partial_workgroups() {
        let plain = vec![
            0x7e02_0281,              // v_mov_b32 v1, 1
            0xe070_2000, 0x8000_0100, // buffer_store_dword v1, v0, s[0:3], 0 idxen
            0xbf81_0000,              // s_endpgm
        ];
        let masks = vec![
            0x7d84_0080,              // v_cmp_eq_u32 vcc, 0, v0
            0xbe84_0f6a,              // s_bcnt1_i32_b32 s4, vcc_lo
            0x7e02_0204,              // v_mov_b32 v1, s4
            0xe070_2000, 0x8000_0100, // buffer_store_dword v1, v0, s[0:3], 0 idxen
            0xbf81_0000,              // s_endpgm
        ];
        for (name, words) in [("plain", plain), ("masks", masks)] {
            let code = crate::decode_program(&words).unwrap();
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 4;
            spec.wave64 = true;
            spec.known_active = true;
            spec.resources = vec![ResSpec::Buffer { format: 20, dst_sel: 0o7654 }];
            let plan = crate::analysis::analyze(&code, 4, 0);
            let whole = translate(&code, &plan, &spec).unwrap();
            spec.partial = true;
            let part = translate(&code, &plan, &spec).unwrap();
            assert!(part.spirv.len() > whole.spirv.len(), "{name}");
            assert_eq!(part.known_active, 0, "{name}");
            gaps_dump(&format!("partial_{name}.spv"), &part);
        }
    }

    /// The append kernel above done per subgroup (`Spec::sg_appends`): its
    /// two class ballots (ORed) only counted and ranked, lane 0 elected by
    /// the lane-index compare (left exact), one EXEC write before the
    /// atomic, one read of its result; translated without wave-mask mode.
    #[test]
    fn append_per_subgroup() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let mut spec = cs_spec([8, 8, 1]);
        assert!(has_append(&code));
        let a = subgroup_appends(&code, &spec).unwrap();
        let sorted = |s: &crate::HashSet<u32>| {
            let mut v: Vec<u32> = s.iter().copied().collect();
            v.sort();
            v
        };
        assert_eq!(sorted(&a.ballots), vec![0xa0, 0xa8]);
        assert_eq!(sorted(&a.ranks), vec![0x118, 0x120]);
        assert_eq!(sorted(&a.lane0_compares), vec![0x9c]);
        assert!(a.lane0.is_empty());
        assert_eq!(sorted(&a.leaders), vec![0xc4]);
        assert_eq!(sorted(&a.results), vec![0xf8]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        let before = translate(&code, &plan, &spec).unwrap();
        assert!(before.wave_masks && before.sg_appends == 0);
        spec.sg_appends = true;
        let after = translate(&code, &plan, &spec).unwrap();
        assert!(!after.wave_masks && !after.lockstep && after.sg_appends == 1);
        // Not for groups of several waves: then the compare elects no lane.
        assert!(subgroup_appends(&code, &cs_spec([16, 8, 1])).is_err());
    }

    /// Several waves of 32 lanes ranking their lanes by a ballot: the mask is the subgroup's
    /// (`wave_ranks`); a single wave, a wave of 64 and a mask also read otherwise are left alone.
    #[test]
    fn ranks_in_several_waves_of_32() {
        // v_cmp_lg_u32 vcc_hi, 0, v4 (SDWA); v_mbcnt_lo_u32_b32 v0, vcc_hi, 0
        let (cmp, rank) = ([0x7d8a08f9, 0x0686eb80], [0xd7650000, 0x0001006b]);
        let end = 0xBF81_0000;
        let program = |tail: &[u32]| crate::decode_program(&[&cmp[..], &rank[..], tail].concat()).unwrap();
        let code = program(&[end]);
        let mut spec = cs_spec([16, 16, 1]);
        spec.wave64 = false;
        let a = wave_ranks(&code, &spec).unwrap();
        assert_eq!((a.ballots.iter().copied().collect::<Vec<_>>(), a.ranks.iter().copied().collect::<Vec<_>>()), (vec![0], vec![8]));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        let (mut i, mut ors) = (5, 0);
        while i < out.spirv.len() {
            ors += (out.spirv[i] & 0xFFFF == rspirv::spirv::Op::GroupNonUniformBitwiseOr as u32) as u32;
            i += (out.spirv[i] >> 16).max(1) as usize;
        }
        assert_eq!(ors, 1);
        // The mask also copied to a VGPR (v_mov_b32 v1, vcc_hi).
        assert!(wave_ranks(&program(&[0x7E02_026B, end]), &spec).is_none());
        spec.cs_local_size = [8, 4, 1];
        assert!(wave_ranks(&code, &spec).is_none());
        spec.cs_local_size = [16, 16, 1];
        spec.wave64 = true;
        assert!(wave_ranks(&code, &spec).is_none());
    }

    /// A given set's float parts are its own: in a session started with other parts its hash
    /// is not the hash of the session's own switches, and each set has its own.
    #[test]
    fn sets_with_other_float_parts_hash_apart() {
        use std::hash::{Hash, Hasher};
        let hash_of = |session: u32, set: u32| {
            alu::NATIVE_SESSION_HERE.with(|c| c.set(Some(session)));
            let mut spec = cs_spec([64, 1, 1]);
            spec.tr_set = set;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            alu::NATIVE_SESSION_HERE.with(|c| c.set(None));
            h.finish()
        };
        for session in [1023, 7] {
            let (none, given, convert) = (hash_of(session, 0), hash_of(session, 1), hash_of(session, 1 | tr_set::NATIVE_FLOAT));
            assert!(none != given && given != convert && none != convert, "session parts {session}");
        }
        // (The default parts: a set says nothing its marker does not, the keys in use stay.)
        assert_ne!(hash_of(511, 1), hash_of(511, 1 | tr_set::NATIVE_FLOAT));
        // (No native parts in the session: no set has any.)
        assert_eq!(hash_of(0, 1), hash_of(0, 1));
    }

    /// `v_mbcnt` of an inline constant counts the constant's bits below the lane: the test that
    /// takes a value of 0 or 1 for this lane's own bit is for registers only.
    #[test]
    fn a_constant_counted_below_a_lane_is_a_number() {
        let tests = |src0: u32| {
            // v_mbcnt_lo_u32_b32 v0, <src0>, 0
            let code = crate::decode_program(&[0xd7650000, 0x0001_0000 | src0, 0xBF81_0000]).unwrap();
            assert_eq!(code[0].name(), Some("v_mbcnt_lo_u32_b32"));
            let plan = crate::analysis::analyze(&code, 0, 0);
            let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
            spirv_val(&out.spirv).unwrap();
            assert!(!out.wave_masks);
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ULessThanEqual).count()
        };
        // (129: the constant 1; 4: s4.)
        assert_eq!(tests(129) + 1, tests(4));
    }

    /// Subgroup waves (`Spec::sg_waves`): the append kernel above in
    /// wave-mask mode per subgroup, its masks completed by subgroup ballots:
    /// no workgroup memory, no barrier.
    #[test]
    fn subgroup_waves() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let mut spec = cs_spec([8, 8, 1]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        let ops = |w: &[u32]| {
            let mut v = Vec::new();
            let mut i = 5;
            while i < w.len() {
                v.push(w[i] & 0xFFFF);
                i += (w[i] >> 16).max(1) as usize;
            }
            v
        };
        let barrier = rspirv::spirv::Op::ControlBarrier as u32;
        let before = translate(&code, &plan, &spec).unwrap();
        assert!(before.wave_masks && !before.sg_waves);
        assert!(ops(&before.spirv).contains(&barrier));
        spec.sg_waves = true;
        let after = translate(&code, &plan, &spec).unwrap();
        assert!(after.wave_masks && after.sg_waves, "{:?}", after.warnings);
        assert!(!after.warnings.iter().any(|w| w.contains("subgroup") || w.contains("wave64")), "{:?}", after.warnings);
        assert!(!ops(&after.spirv).contains(&barrier));
        // Not for groups of several waves (no wave-mask mode there).
        let mut spec = cs_spec([16, 8, 1]);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.sg_waves = true;
        let several = translate(&code, &plan, &spec).unwrap();
        assert!(!several.sg_waves && several.warnings.iter().any(|w| w.contains("subgroup waves left out")));
    }

    /// A group of four waves that appends each wave's lanes with one atomic, its lane elected by
    /// `s & -s` of a saved mask (an engine's page list, filled once): with subgroups of 64 each
    /// subgroup is a wave and the masks are whole; without them the program is reported.
    #[test]
    fn several_waves_with_whole_masks() {
        let words = include!("../several_waves_append_words.in");
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 12, 0);
        let mut spec = cs_spec([256, 1, 1]);
        spec.user_sgprs = 12;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        let alone = translate(&code, &plan, &spec).unwrap();
        assert!(!alone.sg_waves && alone.warnings.iter().any(|w| w.contains("several waves read lane masks")), "{:?}", alone.warnings);
        spec.wave_sg64 = true;
        let waves = translate(&code, &plan, &spec).unwrap();
        assert!(waves.sg_waves && waves.wave_masks && asks_wave_subgroups(&waves.spirv), "{:?}", waves.warnings);
        assert!(!waves.warnings.iter().any(|w| w.contains("several waves")), "{:?}", waves.warnings);
        assert_eq!(barrier_scopes(&waves.spirv), []);
        // Subgroups of exactly 32 without 64: each wave a pair of them, the masks whole through the
        // pair, no subgroups of 64 asked for, and every wait a barrier of the workgroup (`T::pair_xchg`).
        spec.wave_sg64 = false;
        spec.pair_waves = true;
        let pairs = translate(&code, &plan, &spec).unwrap();
        assert!(pairs.pair_waves && pairs.sg_waves && pairs.wave_masks && !asks_wave_subgroups(&pairs.spirv), "{:?}", pairs.warnings);
        assert!(!pairs.warnings.iter().any(|w| w.contains("several waves") || w.contains("within the 32-lane")), "{:?}", pairs.warnings);
        let scopes = barrier_scopes(&pairs.spirv);
        assert!(scopes.len() > 2 && scopes.iter().all(|&s| s == spirv::Scope::Workgroup as u32), "{scopes:?}");
        spirv_val(&pairs.spirv).unwrap();
        // A compare whose mask only its lanes read (v_cndmask) takes no round of the pair; one whose
        // mask a scalar counts takes one.
        let rounds = |more: &[u32]| {
            let mut c = words.to_vec();
            let end = c.pop().unwrap();
            c.extend(more);
            c.push(end);
            let c = crate::decode_program(&c).unwrap();
            let t = translate(&c, &crate::analysis::analyze(&c, 12, 0), &spec).unwrap();
            assert!(t.pair_waves, "{:?}", t.warnings);
            spirv_val(&t.spirv).unwrap();
            barrier_scopes(&t.spirv).len()
        };
        // v_cmp_lt_f32 vcc, v0, v1 ; v_cndmask_b32 v2, v0, v1, vcc ; s_bcnt1_i32_b64 s5, vcc
        assert_eq!(rounds(&[0x7C02_0300, 0x0204_0300]), rounds(&[]));
        assert_eq!(rounds(&[0x7C02_0300, 0x0204_0300, 0xBE85_106A]), rounds(&[]) + 1);
        // Not where a wave would be cut: a workgroup of 96 keeps the masks of one bit, reported.
        let mut odd = spec.clone();
        odd.cs_local_size = [96, 1, 1];
        let cut = translate(&code, &plan, &odd).unwrap();
        assert!(!cut.pair_waves && cut.warnings.iter().any(|w| w.contains("not as pairs of subgroups: a wave that is not whole")), "{:?}", cut.warnings);
    }

    /// A single wave that uses LDS only for its lanes' own spills has no workgroup memory and no
    /// barrier, and does not run in lockstep for it; two waves, which share the slots, keep both.
    #[test]
    fn a_waves_spills_are_private() {
        use crate::asm::{Asm, Src::*};
        let mut a = Asm::new();
        a.sop1("s_mov_b32", crate::OP_M0, I(0));
        a.vop1("v_mov_b32", 2, I(1));
        a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 0);
        a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 128);
        a.ds("ds_read_addtid_b32", 3, 0, 0, 0, 0);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([32, 1, 1]);
        spec.wave64 = false;
        spec.pair_waves = true;
        spec.cs_rsrc2 = 1 << 15;
        let shared = |o: &Output| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Workgroup)).count()
        };
        let one = translate(&code, &plan, &spec).unwrap();
        assert!(!one.lockstep, "{:?}", one.warnings);
        assert_eq!((barrier_scopes(&one.spirv), shared(&one)), (vec![], 0));
        spirv_val(&one.spirv).unwrap();
        spec.cs_local_size = [64, 1, 1];
        let two = translate(&code, &plan, &spec).unwrap();
        assert!(shared(&two) > 0 && !barrier_scopes(&two.spirv).is_empty());
    }

    /// Where no backend asks for private spills (`lane_spills_part` 0: Vulkan), a single wave's
    /// spills stay in workgroup memory, ordered as any LDS access, and LDS keeps it in lockstep.
    #[test]
    fn a_waves_spills_stay_memory_where_not_asked_for() {
        use crate::asm::{Asm, Src::*};
        let mut a = Asm::new();
        a.sop1("s_mov_b32", crate::OP_M0, I(0));
        a.vop1("v_mov_b32", 2, I(1));
        a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 0);
        a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 128);
        a.ds("ds_read_addtid_b32", 3, 0, 0, 0, 0);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([32, 1, 1]);
        spec.wave64 = false;
        spec.cs_rsrc2 = 1 << 15;
        let shared = |o: &Output| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Workgroup)).count()
        };
        let with = |part: u32| {
            LANE_SPILLS_HERE.with(|c| c.set(Some(part)));
            let o = translate(&code, &plan, &spec);
            LANE_SPILLS_HERE.with(|c| c.set(None));
            let o = o.unwrap();
            spirv_val(&o.spirv).unwrap();
            (o.lockstep, shared(&o) > 0, !barrier_scopes(&o.spirv).is_empty())
        };
        // What a backend that asks for nothing gets.
        assert_eq!(LANE_SPILLS.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(with(0), (true, true, true));
        assert_eq!(with(2), (false, false, false));
    }

    /// A single wave whose mask is read whole needs no workgroup barrier or memory where the
    /// device's subgroups are its waves: a mask is one subgroup ballot.
    #[test]
    fn a_single_wave_is_its_subgroup() {
        // s_sub_u32 s4, 0, exec_lo ; s_and_b32 exec_lo, exec_lo, s4 ; v_mov_b32 v1, 1 ; s_endpgm
        let code = crate::decode_program(&[0x8084_7E80, 0x877E_047E, 0x7E02_0281, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([32, 1, 1]);
        spec.wave64 = false;
        let portable = translate(&code, &plan, &spec).unwrap();
        assert!(portable.lockstep && !portable.sg_waves);
        spec.wave_sg64 = true;
        let real = translate(&code, &plan, &spec).unwrap();
        assert!(real.sg_waves, "{:?}", real.warnings);
        assert_eq!(barrier_scopes(&real.spirv), []);
        // Where subgroups are exactly 32 lanes and none has 64 (Metal), the same.
        spec.wave_sg64 = false;
        spec.pair_waves = true;
        let exact = translate(&code, &plan, &spec).unwrap();
        assert!(exact.sg_waves && !exact.pair_waves && !asks_wave_subgroups(&exact.spirv), "{:?}", exact.warnings);
        assert_eq!(barrier_scopes(&exact.spirv), []);
        // (Not a wave of 64: its masks span two subgroups.)
        spec.wave64 = true;
        spec.cs_local_size = [64, 1, 1];
        assert!(!translate(&code, &plan, &spec).unwrap().sg_waves);
    }

    /// A translation made for a device with subgroups of 64 is not another device's: the key of
    /// the stored translations tells them apart.
    #[test]
    fn subgroups_of_64_key_apart() {
        use std::hash::{Hash, Hasher};
        let key = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let (a, mut b) = (cs_spec([64, 1, 1]), cs_spec([64, 1, 1]));
        assert_eq!(key(&a), key(&b));
        b.wave_sg64 = true;
        assert_ne!(key(&a), key(&b));
        // (Nor one made for subgroups of exactly 32: pair waves.)
        let mut c = cs_spec([64, 1, 1]);
        c.pair_waves = true;
        assert_ne!(key(&a), key(&c));
    }

    /// The same for waves of 32 lanes, whose subgroups every compute program has: an election by
    /// `s & -s` of EXEC in a group of two waves.
    #[test]
    fn several_waves_of_32_with_whole_masks() {
        // s_sub_u32 s4, 0, exec_lo ; s_and_b32 exec_lo, exec_lo, s4 ; v_mov_b32 v1, 1 ; s_endpgm
        let code = crate::decode_program(&[0x8084_7E80, 0x877E_047E, 0x7E02_0281, 0xBF81_0000]).unwrap();
        assert!(crate::wavemask::lane_arith_exec(&code));
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([8, 8, 1]);
        spec.wave64 = false;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.sg_waves && !asks_wave_subgroups(&out.spirv), "{:?}", out.warnings);
        assert_eq!(barrier_scopes(&out.spirv), []);
    }

    /// The same mode with LDS (a library's running sum over 256 values, its waves' sums passed
    /// through LDS): the program's two s_barriers stay the workgroup's, and what orders a wave's
    /// own accesses is the subgroup's, as only some waves run the block between them.
    #[test]
    fn several_waves_order_their_own_lds() {
        let words = include!("../several_waves_scan_words.in");
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([256, 1, 1]);
        spec.cs_rsrc2 = 0x8084;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.wave_sg64 = true;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.sg_waves, "{:?}", out.warnings);
        let scopes = barrier_scopes(&out.spirv);
        assert_eq!(scopes.iter().filter(|&&s| s == spirv::Scope::Workgroup as u32).count(), 2, "{scopes:?}");
        assert!(scopes.contains(&(spirv::Scope::Subgroup as u32)), "{scopes:?}");
    }

    /// The execution scopes of a module's control barriers, in order.
    fn barrier_scopes(w: &[u32]) -> Vec<u32> {
        let (mut consts, mut out, mut i) = (crate::HashMap::default(), Vec::new(), 5);
        while i < w.len() {
            match w[i] & 0xFFFF {
                43 => drop(consts.insert(w[i + 2], w[i + 3])),
                224 => out.push(consts[&w[i + 1]]),
                _ => {}
            }
            i += (w[i] >> 16).max(1) as usize;
        }
        out
    }

    /// `Spec::addresses`: the append kernel above without buffer
    /// descriptors - its buffers listed as address entries, the module with
    /// the PhysicalStorageBufferAddresses capability (validated with spvval
    /// over a frame capture: `rdnadis --translate` with RDNA_ADDRESSES).
    #[test]
    fn buffers_by_device_address() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([8, 8, 1]);
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Global => ResSpec::Global,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0xFAC },
            })
            .collect();
        let a = translate(&code, &plan, &spec).unwrap();
        spec.addresses = true;
        let b = translate(&code, &plan, &spec).unwrap();
        let count = |o: &Output, addr: bool| o.bindings.iter().filter(|x| if addr { matches!(x.kind, BindingKind::Address(_)) } else { matches!(x.kind, BindingKind::Buffer(_)) }).count();
        assert!(count(&a, false) > 0);
        assert_eq!(count(&a, true), 0);
        assert_eq!(count(&b, false), 0);
        assert_eq!(count(&b, true), count(&a, false));
        // OpCapability PhysicalStorageBufferAddresses (5347).
        let cap = |w: &[u32]| w.windows(2).any(|x| x[0] == (2 << 16 | 17) && x[1] == 5347);
        assert!(cap(&b.spirv) && !cap(&a.spirv));
        // (The test's buffer specs have no format: its formatted store warns in both.)
        assert_eq!(a.warnings, b.warnings);
    }

    /// The front-face input reads +1.0 / -1.0, or all bits / none with SPI_BARYC_CNTL's
    /// FRONT_FACE_ALL_BITS (`PS_FRONT_FACE_ALL_BITS`): a program testing it against 0 for a back
    /// face (a light-volume pass marking tiles) sees one then.
    #[test]
    fn the_front_face_input_takes_its_form_from_the_register() {
        // exp mrt0 v2, v2, v2, v2 done; s_endpgm (PERSP_CENTER v0-v1, FRONT_FACE v2)
        let code = crate::decode_program(&[0xF800_080F, 0x0202_0202, 0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let minus_one = |addr: u32| {
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Fragment;
            spec.ps_input_addr = addr;
            spec.mrt[0] = MrtSpec { export_format: 4, ..Default::default() };
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            // OpConstant %float -1.0
            out.spirv.windows(4).any(|w| w[0] & 0xFFFF == 43 && w[0] >> 16 == 4 && w[3] == 0xBF80_0000)
        };
        assert!(minus_one(0x1002));
        assert!(!minus_one(0x1002 | PS_FRONT_FACE_ALL_BITS));
    }

    /// A program of one store each of 1, 2, 3 and 4 dwords, a byte and a short, through s[0:3].
    const STORES: [u32; 13] = [
        0xE0702000, 0x80000100, 0xE0742000, 0x80000100, 0xE07C2000, 0x80000100, 0xE0782000, 0x80000100, // dword, x2, x3, x4
        0xE0602000, 0x80000100, 0xE0682000, 0x80000100, // byte, short
        0xbf810000,
    ];

    /// `Spec::marks_lean`: every store marks with no subgroup reduction, a look before each atomic,
    /// in a shorter module with the same bindings; held pages stay left out.
    #[test]
    fn lean_marks_need_no_reductions() {
        let code = crate::decode_program(&STORES).unwrap();
        let names: Vec<_> = code.iter().filter_map(|i| i.name()).collect();
        assert_eq!(names[..6], ["buffer_store_dword", "buffer_store_dwordx2", "buffer_store_dwordx3", "buffer_store_dwordx4", "buffer_store_byte", "buffer_store_short"]);
        let plan = crate::analysis::analyze(&code, 4, 0);
        assert!(plan.resources.iter().any(|r| r.written));
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.write_marks = true;
        spec.touch_test = true;
        // (Each store marked by itself: `mark_runs` has the test below.)
        spec.tr_set = tr_set::GIVEN;
        let count = |o: &Output, op: rspirv::spirv::Op| {
            let (mut i, mut n) = (5, 0);
            while i < o.spirv.len() {
                n += (o.spirv[i] & 0xFFFF == op as u32) as usize;
                i += (o.spirv[i] >> 16) as usize;
            }
            n
        };
        for held in [false, true] {
            spec.marks_held = held;
            spec.marks_lean = false;
            let full = translate(&code, &plan, &spec).unwrap();
            spec.marks_lean = true;
            let lean = translate(&code, &plan, &spec).unwrap();
            use rspirv::spirv::Op;
            assert!(count(&full, Op::GroupNonUniformBitwiseOr) >= 6 * 4);
            assert_eq!(count(&lean, Op::GroupNonUniformBitwiseOr), 0);
            assert_eq!(count(&lean, Op::GroupNonUniformBroadcastFirst), 0);
            assert!(count(&lean, Op::AtomicOr) >= 6 * 2, "a mark and a page for each store");
            assert_eq!(full.bindings.len(), lean.bindings.len());
            assert_eq!(full.warnings, lean.warnings);
            assert!(lean.spirv.len() * 3 < full.spirv.len() * 2, "{} words, {} before", lean.spirv.len(), full.spirv.len());
            if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
                for (o, n) in [(&full, "full"), (&lean, "lean")] {
                    let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                    std::fs::write(std::path::Path::new(&dir).join(format!("marks_{n}_{held}.spv")), bytes).unwrap();
                }
            }
        }
    }

    /// [`mark_runs`]: the marking that remembers the map word and page of the store before has the
    /// lean marking's bindings and its atomics on the page words, a second OR into the map word
    /// for the word it knows (no load before it), and the three variables.
    #[test]
    fn marks_of_a_run_of_stores_remember_the_word_before() {
        let code = crate::decode_program(&STORES).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        (spec.write_marks, spec.touch_test, spec.marks_lean) = (true, true, true);
        let count = |o: &Output, op: rspirv::spirv::Op| {
            let (mut i, mut n) = (5, 0);
            while i < o.spirv.len() {
                n += (o.spirv[i] & 0xFFFF == op as u32) as usize;
                i += (o.spirv[i] >> 16) as usize;
            }
            n
        };
        use rspirv::spirv::Op;
        for held in [false, true] {
            spec.marks_held = held;
            spec.tr_set = tr_set::GIVEN;
            let lean = translate(&code, &plan, &spec).unwrap();
            spec.tr_set = tr_set::GIVEN | tr_set::MARK_RUNS;
            let runs = translate(&code, &plan, &spec).unwrap();
            assert_ne!(runs.spirv, lean.spirv);
            assert_eq!(runs.bindings.len(), lean.bindings.len());
            assert_eq!(runs.warnings, lean.warnings);
            // (Lean: for each map word a store marks, an OR into the map and one into its page's
            // word. Runs: two ORs into the map, the known word's and the loaded one's, and the
            // page's.)
            let (l, r) = (count(&lean, Op::AtomicOr), count(&runs, Op::AtomicOr));
            assert!(l >= 6 * 2 && r > l && r * 2 <= l * 3, "held {held}: {l} atomic ORs lean, {r} with runs");
            assert_eq!(count(&runs, Op::Variable), count(&lean, Op::Variable) + 3);
            assert_eq!(count(&runs, Op::GroupNonUniformBitwiseOr), 0);
            if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
                let bytes: Vec<u8> = runs.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("marks_runs_{held}.spv")), bytes).unwrap();
            }
        }
    }

    /// [`info_once`]: the words about a resource are loaded once, in the first block, however
    /// many stores use them, whether the command's data is a uniform buffer, a storage buffer or
    /// a batch's part of one.
    #[test]
    fn words_about_a_resource_are_loaded_once() {
        let code = crate::decode_program(&STORES).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        (spec.write_marks, spec.touch_test, spec.marks_lean) = (true, true, true);
        let loads = |o: &Output| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            let f = m.functions.last().unwrap();
            let n = |b: &rspirv::dr::Block| b.instructions.iter().filter(|i| i.class.opcode == rspirv::spirv::Op::Load).count();
            (n(&f.blocks[0]), f.blocks.iter().map(n).sum::<usize>())
        };
        for (ubo, batched) in [(0, false), (1, false), (1, true), (3, true)] {
            (spec.sgpr_ubo, spec.batched) = (ubo, batched);
            spec.tr_set = tr_set::GIVEN;
            let each = translate(&code, &plan, &spec).unwrap();
            spec.tr_set = tr_set::GIVEN | tr_set::INFO_ONCE;
            let once = translate(&code, &plan, &spec).unwrap();
            assert_eq!(once.bindings.len(), each.bindings.len());
            assert_eq!(once.warnings, each.warnings);
            let ((first_each, all_each), (first_once, all_once)) = (loads(&each), loads(&once));
            assert!((batched || first_once > first_each) && all_once + 6 < all_each, "data form {ubo}, batched {batched}: {first_each} of {all_each} loads in the first block, then {first_once} of {all_once}");
            if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
                let bytes: Vec<u8> = once.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join("info_once.spv"), bytes).unwrap();
            }
        }
    }

    /// `DS_TR_PICK`: a given set keeps the picked bits only for programs at the addresses named.
    #[test]
    fn a_pick_keeps_switches_for_the_programs_named() {
        let pick = (vec![(0x1000, 0x1fff), (0x4000, 0x4000)], tr_set::NATIVE_WAVES | tr_set::NATIVE_MASKS);
        let set = tr_set::GIVEN | tr_set::SEVEN;
        for (addr, kept) in [(0x1000, true), (0x1fff, true), (0x2000, false), (0x4000, true), (0x4001, false), (0, false)] {
            let want = if kept { set } else { set & !(tr_set::NATIVE_WAVES | tr_set::NATIVE_MASKS) };
            assert_eq!(tr_picked(set, addr, Some(&pick)), want, "{addr:#x}");
        }
        assert_eq!(tr_picked(0, 0x2000, Some(&pick)), 0, "the environment's switches are not a given set");
        assert_eq!(tr_picked(set, 0x2000, None), set);
    }

    /// `Spec::write_marks`: a program with buffer stores gets the marks
    /// binding (and nothing else changes: the same bindings otherwise).
    /// RDNA_MARKS_DUMP=<dir> writes the module for spvval.
    #[test]
    fn write_marks_binding() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        assert!(plan.resources.iter().any(|r| r.written));
        let mut spec = cs_spec([8, 8, 1]);
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Global => ResSpec::Global,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0xFAC },
            })
            .collect();
        let a = translate(&code, &plan, &spec).unwrap();
        spec.write_marks = true;
        let b = translate(&code, &plan, &spec).unwrap();
        let marks = |o: &Output| o.bindings.iter().filter(|x| x.kind == BindingKind::Marks).count();
        assert_eq!(marks(&a), 0);
        assert_eq!(marks(&b), 1);
        assert_eq!(a.bindings.len() + 1, b.bindings.len());
        assert_eq!(a.warnings, b.warnings);
        if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
            let bytes: Vec<u8> = b.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("write_marks.spv"), bytes).unwrap();
        }
        // C5 (`Spec::marks_held`), with the ballot and the partitioned forms:
        // the same bindings and warnings, a longer module.
        for (part, name) in [(false, "write_marks_held.spv"), (true, "write_marks_held_part.spv")] {
            spec.marks_part = part;
            spec.marks_held = false;
            let plain = translate(&code, &plan, &spec).unwrap();
            spec.marks_held = true;
            let held = translate(&code, &plan, &spec).unwrap();
            assert_eq!(plain.bindings.len(), held.bindings.len());
            assert_eq!(marks(&held), 1);
            assert_eq!(plain.warnings, held.warnings);
            assert!(held.spirv.len() > plain.spirv.len());
            if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
                let bytes: Vec<u8> = held.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// `rt_format_entry`: component widths from the least significant
    /// (2_10_10_10: X, Y and Z 10 bits, W 2) and classes; 0 for what the
    /// run-time decoder does not read.
    #[test]
    fn run_time_format_table() {
        let w = |e: u32| (0..4).map(|c| (e >> (6 * c)) & 63).collect::<Vec<_>>();
        let e = rt_format_entry(56);
        assert_eq!((w(e), (e >> 24) & 7, e >> 31), (vec![8, 8, 8, 8], 0, 1));
        let e = rt_format_entry(74);
        assert_eq!((w(e), (e >> 24) & 7), (vec![32, 32, 32, 0], 6));
        let e = rt_format_entry(50);
        assert_eq!((w(e), (e >> 24) & 7), (vec![10, 10, 10, 2], 0));
        // 10_11_11 floats, BC1, an id without a format.
        assert_eq!((rt_format_entry(36), rt_format_entry(169), rt_format_entry(0)), (0, 0, 0));
    }

    /// `FORMAT_RT`: a formatted load reads its format from the V# when the
    /// program runs (the table a private array, no warning, the same
    /// bindings as with the format in the spec). RDNA_RT_FORMAT_DUMP=<dir>
    /// writes both modules for spvval.
    #[test]
    fn run_time_buffer_formats() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // MUBUF, IDXEN, SOFFSET 0 (inline constant).
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_format_xyzw v[4:7], v0, s[0:3] ; buffer_store_dwordx4 v[4:7], v0, s[4:7] ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xyzw"), 0, 4, 0));
        words.extend(mubuf(op(MUBUF, "buffer_store_dwordx4"), 0, 4, 4));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert_eq!(plan.resources.iter().filter(|r| r.formatted).count(), 1);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        let specs = |rt: bool| -> Vec<ResSpec> {
            plan.resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Global => ResSpec::Global,
                    _ if r.formatted && rt => ResSpec::Buffer { format: FORMAT_RT, dst_sel: 0 },
                    _ if r.formatted => ResSpec::Buffer { format: 56, dst_sel: 0xFAC },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect()
        };
        spec.resources = specs(false);
        let a = translate(&code, &plan, &spec).unwrap();
        spec.resources = specs(true);
        let b = translate(&code, &plan, &spec).unwrap();
        assert!(a.warnings.is_empty() && b.warnings.is_empty(), "{:?} {:?}", a.warnings, b.warnings);
        assert_eq!(a.bindings.len(), b.bindings.len());
        // Static UNORM loads must not use approximate floating-point division.
        let module = rspirv::dr::load_words(&a.spirv).unwrap();
        assert!(!module.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == spirv::Op::FDiv));
        // OpVariable (59) in Private (6): the table, only with FORMAT_RT.
        let private = |w: &[u32]| {
            let mut i = 5;
            let mut n = 0;
            while i < w.len() && w[i] >> 16 != 0 {
                n += (w[i] & 0xFFFF == 59 && w.get(i + 3) == Some(&6)) as usize;
                i += (w[i] >> 16) as usize;
            }
            n
        };
        assert_eq!((private(&a.spirv), private(&b.spirv)), (0, 1));
        if let Ok(dir) = std::env::var("RDNA_RT_FORMAT_DUMP") {
            for (name, o) in [("rt_formats_static.spv", &a), ("rt_formats.spv", &b)] {
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// `FORMAT_RT` stores (2026-11-18): a formatted store packs per the
    /// format the V# names when the program runs, translated without a
    /// warning beside the same program with the format in the spec, the
    /// table only in the run-time one. RDNA_RT_FORMAT_DUMP=<dir> writes both
    /// modules for spvval.
    #[test]
    fn run_time_buffer_store_formats() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_dwordx4 v[4:7], v0, s[0:3] ; buffer_store_format_xyzw v[4:7], v0, s[4:7] ;
        // buffer_store_format_x v4, v0, s[4:7] ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_dwordx4"), 0, 4, 0));
        words.extend(mubuf(op(MUBUF, "buffer_store_format_xyzw"), 0, 4, 4));
        words.extend(mubuf(op(MUBUF, "buffer_store_format_x"), 0, 4, 4));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert_eq!(plan.resources.iter().filter(|r| r.formatted).count(), 1);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        let specs = |rt: bool| -> Vec<ResSpec> {
            plan.resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Global => ResSpec::Global,
                    _ if r.formatted && rt => ResSpec::Buffer { format: FORMAT_RT, dst_sel: 0 },
                    _ if r.formatted => ResSpec::Buffer { format: 56, dst_sel: 0xFAC },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect()
        };
        spec.resources = specs(false);
        let a = translate(&code, &plan, &spec).unwrap();
        spec.resources = specs(true);
        let b = translate(&code, &plan, &spec).unwrap();
        assert!(a.warnings.is_empty() && b.warnings.is_empty(), "{:?} {:?}", a.warnings, b.warnings);
        assert_eq!(a.bindings.len(), b.bindings.len());
        let private = |w: &[u32]| {
            let mut i = 5;
            let mut n = 0;
            while i < w.len() && w[i] >> 16 != 0 {
                n += (w[i] & 0xFFFF == 59 && w.get(i + 3) == Some(&6)) as usize;
                i += (w[i] >> 16) as usize;
            }
            n
        };
        assert_eq!((private(&a.spirv), private(&b.spirv)), (0, 1));
        if let Ok(dir) = std::env::var("RDNA_RT_FORMAT_DUMP") {
            for (name, o) in [("rt_store_static.spv", &a), ("rt_store.spv", &b)] {
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// `ImageDim::D3OrD2`: an image_load addressed as 3D on a resource that
    /// may be bound with a 2D texture gets a 3D and a 2D variable (`Image`,
    /// `ImageAlt`) and no warning. RDNA_D3OR2D_DUMP=<dir> writes the module
    /// for spvval.
    #[test]
    fn three_d_or_two_d_images() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_load v[4:7], v[0:2], s[0:7] dmask 0xf dim 3D ;
        // buffer_store_dwordx4 v[4:7], v0, s[8:11] idxen ; s_endpgm
        let words = [
            (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (2 << 3),
            4 << 8,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 2 << 16 | 0x80 << 24,
            0xBF81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 12, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 12;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Float, depth: false, order: 0 },
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let kinds: Vec<BindingKind> = o.bindings.iter().map(|b| b.kind).collect();
        assert!(kinds.iter().any(|k| matches!(k, BindingKind::Image(_))) && kinds.iter().any(|k| matches!(k, BindingKind::ImageAlt(_))), "{kinds:?}");
        if let Ok(dir) = std::env::var("RDNA_D3OR2D_DUMP") {
            let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("d3or2d.spv"), bytes).unwrap();
        }
    }

    /// Integer loads use the cube's faces, not its sampling direction. Cover both
    /// instruction/learned-spec mismatches found in the compiler crashes and real cube loads.
    #[test]
    fn cube_texel_loads_keep_class_lod_and_face_coordinates() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        for dim in [1, 3, 5] {
            for res in [ImageDim::Cube, ImageDim::CubeArray] {
                for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
                    for name in ["image_load", "image_load_mip"] {
                        let words = [
                            (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (dim << 3), 4 << 8,
                            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                            4 << 8 | 2 << 16 | 0x80 << 24, 0xBF81_0000,
                        ];
                        let code = crate::decode_program(&words).unwrap();
                        let plan = crate::analysis::analyze(&code, 12, 0);
                        let mut spec = cs_spec([64, 1, 1]);
                        spec.user_sgprs = 12;
                        spec.resources = plan.resources.iter().map(|r| match r.kind {
                            ResKind::Image => ResSpec::Image { dim: res, class, depth: false, order: 0 },
                            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                        }).collect();
                        let out = translate(&code, &plan, &spec).unwrap();
                        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
                        assert_eq!(out.bindings.iter().filter(|b| matches!(b.kind, BindingKind::CubeFaces(_))).count(), 1);
                        let m = rspirv::dr::load_words(&out.spirv).unwrap();
                        let insts: Vec<_> = m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect();
                        let def = |id| *insts.iter().find(|i| i.result_id == Some(id)).unwrap();
                        let fetch = insts.iter().find(|i| i.class.opcode == Op::ImageFetch).unwrap();
                        let image = def(fetch.operands[0].unwrap_id_ref());
                        let ty = def(image.result_type.unwrap());
                        assert_eq!(ty.operands[1], rspirv::dr::Operand::Dim(spirv::Dim::Dim2D));
                        assert_eq!(ty.operands[3].unwrap_literal_bit32(), 1); // arrayed
                        let sampled = def(ty.operands[0].unwrap_id_ref());
                        match class {
                            NumClass::Float => assert_eq!(sampled.class.opcode, Op::TypeFloat),
                            _ => {
                                assert_eq!(sampled.class.opcode, Op::TypeInt);
                                assert_eq!(sampled.operands[1].unwrap_literal_bit32(), u32::from(class == NumClass::Sint));
                            }
                        }
                        let coord = def(fetch.operands[1].unwrap_id_ref());
                        assert_eq!(coord.operands.len(), 3);
                        let layer = def(coord.operands[2].unwrap_id_ref());
                        if dim == 1 {
                            assert_eq!(layer.class.opcode, Op::Constant);
                            assert_eq!(layer.operands[0].unwrap_literal_bit32(), 0);
                        } else {
                            assert_ne!(layer.class.opcode, Op::Constant); // Preserve v2's face/layer.
                        }
                        assert_eq!(fetch.operands[2], rspirv::dr::Operand::ImageOperands(spirv::ImageOperands::LOD));
                        let lod = def(fetch.operands[3].unwrap_id_ref());
                        assert_eq!(lod.class.opcode == Op::Constant, name == "image_load");
                        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
                            let p = std::path::Path::new(&dir).join(format!("cube-{dim}-{res:?}-{class:?}-{name}.spv"));
                            std::fs::write(p, out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                        }
                    }
                }
            }
        }
    }

    /// Every instruction dimension on every bound image kind translates (or is refused) and gives a
    /// valid module: a scan ahead translates for descriptor tables the title has not written yet,
    /// and a driver handed an invalid module may crash. (Checked where `spirv-val` is installed.)
    #[test]
    fn every_image_kind_under_every_instruction_is_valid() {
        use crate::tables::*;
        let names = [
            "image_sample", "image_sample_l", "image_sample_lz", "image_sample_b", "image_sample_d", "image_sample_c_lz", "image_sample_lz_o", "image_gather4_lz", "image_gather4_l",
            "image_gather4_c_lz", "image_gather4_lz_o", "image_load", "image_load_mip", "image_store", "image_store_mip", "image_get_resinfo", "image_get_lod", "image_atomic_add",
        ];
        use ImageDim::*;
        let mut bad = Vec::new();
        let mut made = 0;
        for name in names {
            let Some(op) = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)) else { continue };
            for inst in 0..8u32 {
                for dim in [D1, D2, D3, Cube, D1Array, D2Array, D2Msaa, D2MsaaArray, CubeArray] {
                    for class in [NumClass::Float, NumClass::Uint] {
                        for (pixel, ms_real) in [(false, false), (true, false), (false, true), (true, true)] {
                            // (`ms_real` changes only multisampled resources.)
                            if ms_real && !matches!(dim, D2Msaa | D2MsaaArray) {
                                continue;
                            }
                            let words = [(0x3C << 26) | ((op.0 as u32) << 18) | (1 << 8) | (inst << 3), 4 << 8 | 2 << 21, 0xBF81_0000];
                            let Ok(code) = crate::decode_program(&words) else { continue };
                            let plan = crate::analysis::analyze(&code, 12, 0);
                            let mut spec = cs_spec([64, 1, 1]);
                            if pixel {
                                spec.stage = Stage::Fragment;
                            }
                            spec.ms_real = ms_real;
                            spec.user_sgprs = 12;
                            spec.resources = plan.resources.iter().map(|r| match r.kind {
                                ResKind::Image => ResSpec::Image { dim, class, depth: false, order: 0 },
                                _ => ResSpec::Sampler,
                            }).collect();
                            let Ok(out) = translate(&code, &plan, &spec) else { continue };
                            made += 1;
                            if let Err(e) = spirv_val(&out.spirv) {
                                bad.push(format!("{name} DIM {inst} on {dim:?} {class:?} pixel {pixel} ms_real {ms_real}: {}", e.lines().next().unwrap_or("")));
                            }
                        }
                    }
                }
            }
        }
        assert!(made > 1000, "{made} modules");
        assert!(bad.is_empty(), "{} of {made} invalid:\n{}", bad.len(), bad.join("\n"));
    }

    /// With `ms_real` a multisampled resource is a multisampled image (MS 1) and a dim-6 load or
    /// store names the sample its third coordinate holds; without it the image is single-sampled
    /// and no sample is named (as before 2026-12-27).
    #[test]
    fn ms_real_keeps_the_sample_of_a_multisampled_access() {
        use crate::tables::*;
        for name in ["image_load", "image_store"] {
            let op = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap().0 as u32;
            for ms_real in [false, true] {
                let words = [(0x3C << 26) | (op << 18) | (1 << 8) | (6 << 3), 4 << 8 | 2 << 21, 0xBF81_0000];
                let code = crate::decode_program(&words).unwrap();
                let plan = crate::analysis::analyze(&code, 12, 0);
                let mut spec = cs_spec([64, 1, 1]);
                spec.user_sgprs = 12;
                spec.ms_real = ms_real;
                spec.resources = plan.resources.iter().map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim: ImageDim::D2Msaa, class: NumClass::Float, depth: false, order: 0 },
                    _ => ResSpec::Sampler,
                }).collect();
                let out = translate(&code, &plan, &spec).unwrap();
                spirv_val(&out.spirv).unwrap();
                let m = rspirv::dr::load_words(&out.spirv).unwrap();
                let ms = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::TypeImage).any(|i| matches!(i.operands.get(4), Some(rspirv::dr::Operand::LiteralBit32(1))));
                // (A load of an image the program does not write is a fetch.)
                let want: &[spirv::Op] = if name == "image_store" { &[spirv::Op::ImageWrite] } else { &[spirv::Op::ImageRead, spirv::Op::ImageFetch] };
                let acc = m.all_inst_iter().find(|i| want.contains(&i.class.opcode)).unwrap_or_else(|| panic!("{name}: no {want:?}"));
                let sample = acc.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::ImageOperands(y) if y.contains(spirv::ImageOperands::SAMPLE)));
                assert_eq!((ms, sample), (ms_real, ms_real), "{name} ms_real {ms_real}");
            }
        }
    }

    /// Samples with gradients take the level a cube's name, and keep to a finest level given.
    #[test]
    fn gradients_of_cubes_and_their_clamp() {
        use crate::tables::*;
        for (name, dim, rdim, grad, exp2) in [
            ("image_sample_d", 3, ImageDim::Cube, false, 0),
            ("image_sample_d_cl", 3, ImageDim::Cube, false, 0),
            ("image_sample_d", 5, ImageDim::Cube, false, 0),
            ("image_sample_d", 5, ImageDim::CubeArray, false, 0),
            ("image_sample_d", 1, ImageDim::D2, true, 0),
            ("image_sample_d_cl", 1, ImageDim::D2, true, 1),
            ("image_sample_d_cl", 2, ImageDim::D2, true, 1),
        ] {
            let g = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap().0 as u32;
            let words = [(0x3C << 26) | (g << 18) | (0xF << 8) | (dim << 3), 4 << 8 | 2 << 21, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 12, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 12;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: rdim, class: NumClass::Float, depth: false, order: 0 },
                _ => ResSpec::Sampler,
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{name} {rdim:?}: {:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let s = m.all_inst_iter().find(|i| i.class.opcode == spirv::Op::ImageSampleExplicitLod).unwrap();
            let has = |x: spirv::ImageOperands| s.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::ImageOperands(y) if y.contains(x)));
            assert_eq!((has(spirv::ImageOperands::GRAD), has(spirv::ImageOperands::LOD)), (grad, !grad), "{name} {rdim:?}");
            // (GLSL.std.450 29: Exp2.)
            let n = m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ExtInst && matches!(i.operands[1], rspirv::dr::Operand::LiteralExtInstInteger(29))).count();
            assert_eq!(n, exp2, "{name} {rdim:?}");
        }
    }

    /// The exports after the position that PA_CL_VS_OUT_CNTL calls distances clip or cull, in a
    /// vertex stage and in a mesh stage; others are left out.
    #[test]
    fn exported_distances_clip_and_cull() {
        assert_eq!(clip_bits(0x20_0000), 0);
        assert_eq!(clip_bits(0x00_0001), 0, "enabled but not exported");
        assert_eq!((clip_export(clip_bits(0x40_0001), 1), clip_export(clip_bits(0x60_0001), 1), clip_export(clip_bits(0x60_0001), 2)), (Some(0), None, Some(0)));
        assert_eq!((clip_export(clip_bits(0x80_0010), 1), clip_export(clip_bits(0xC0_0011), 2)), (Some(4), Some(4)));
        // s_mov_b32 m0, 0x1003; s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3;
        // exp pos1 v4, v5, off, off done; s_endpgm
        let words = [0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0x0000_0000, 0xF80000CF, 0x0302_0100, 0xF80008D3, 0x0000_0504, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let module = |cntl: u32, mesh: bool| {
            let mut spec = cs_spec(if mesh { [mesh::NGG_THREADS, 1, 1] } else { [1, 1, 1] });
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.ngg_mesh = mesh;
            spec.pos_xform = clip_bits(cntl);
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let builtin = |b| m.annotations.iter().any(|a| a.operands.contains(&rspirv::dr::Operand::BuiltIn(b)));
            (builtin(BuiltIn::ClipDistance), builtin(BuiltIn::CullDistance), out.warnings.len())
        };
        for mesh in [false, true] {
            assert_eq!(module(0, mesh), (false, false, 1));
            assert_eq!(module(0x40_0001, mesh), (true, false, 0));
            assert_eq!(module(0x40_0100, mesh), (false, true, 0));
            assert_eq!(module(0x40_0102, mesh), (true, true, 0));
        }
        // Clip distances alone (Metal): the ones that cull clip, in the same places.
        assert_eq!(cull_as_clip(clip_bits(0x40_0102)), clip_bits(0x40_0003));
        assert_eq!(cull_as_clip(clip_bits(0xC0_0011)), clip_bits(0xC0_0011));
        assert_eq!(cull_as_clip(clip_bits(0xE0_1000)), clip_bits(0xE0_0010));
        let module_x = |x: u32| {
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.pos_xform = x;
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let builtin = |b| m.annotations.iter().any(|a| a.operands.contains(&rspirv::dr::Operand::BuiltIn(b)));
            (builtin(BuiltIn::ClipDistance), builtin(BuiltIn::CullDistance), out.warnings.len())
        };
        assert_eq!(module_x(cull_as_clip(clip_bits(0x40_0100))), (true, false, 0));
        assert_eq!(module_x(cull_as_clip(clip_bits(0x40_0102))), (true, false, 0));
    }

    /// Gathers on a 3D image, which SPIR-V has not, give 0 and a valid module.
    #[test]
    fn gather_on_a_3d_image_is_valid() {
        use crate::tables::*;
        for name in ["image_gather4_lz", "image_gather4_c_lz", "image_gather4_l"] {
            let g = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap().0 as u32;
            let words = [(0x3C << 26) | (g << 18) | (1 << 8) | (1 << 3), 4 << 8 | 2 << 21, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 12, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 12;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D3, class: NumClass::Float, depth: false, order: 0 },
                _ => ResSpec::Sampler,
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.iter().any(|w| w.contains("on a 3D or integer image")), "{name}: {:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
        }
    }

    /// Stores to cubes and cube arrays take three coordinates (x, y, face) by 2D, cube and
    /// 2D-array instructions alike; 2D ones write the first face.
    #[test]
    fn cube_stores_take_a_face() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let store = MIMG.iter().find(|(_, x)| x.split('/').next() == Some("image_store")).unwrap().0 as u32;
        for dim in [1, 3, 5] {
            for res in [ImageDim::Cube, ImageDim::CubeArray] {
                let words = [(0x3C << 26) | (store << 18) | (0xF << 8) | (dim << 3), 4 << 8, 0xBF81_0000];
                let code = crate::decode_program(&words).unwrap();
                let plan = crate::analysis::analyze(&code, 8, 0);
                let mut spec = cs_spec([64, 1, 1]);
                spec.user_sgprs = 8;
                spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: res, class: NumClass::Float, depth: false, order: 0 }).collect();
                let out = translate(&code, &plan, &spec).unwrap();
                assert!(out.warnings.is_empty(), "{:?}", out.warnings);
                let m = rspirv::dr::load_words(&out.spirv).unwrap();
                let insts: Vec<_> = m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect();
                let def = |id| *insts.iter().find(|i| i.result_id == Some(id)).unwrap();
                let write = insts.iter().find(|i| i.class.opcode == Op::ImageWrite).unwrap();
                let coord = def(write.operands[1].unwrap_id_ref());
                assert_eq!(coord.operands.len(), 3, "DIM {dim} on {res:?}");
                let face = def(coord.operands[2].unwrap_id_ref());
                if dim == 1 {
                    assert_eq!((face.class.opcode, face.operands[0].unwrap_literal_bit32()), (Op::Constant, 0));
                } else {
                    assert_ne!(face.class.opcode, Op::Constant);
                }
                spirv_val(&out.spirv).unwrap();
            }
        }
    }

    #[test]
    fn cube_fetch_alias_does_not_change_following_cube_sample() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mut words = Vec::new();
        for name in ["image_load_mip", "image_sample_lz"] {
            words.extend([
                (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (3 << 3), 4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                4 << 8 | 3 << 16 | 0x80 << 24,
            ]);
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 16, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 16;
        spec.resources = plan.resources.iter().map(|r| match r.kind {
            ResKind::Image => ResSpec::Image { dim: ImageDim::CubeArray, class: NumClass::Float, depth: false, order: 0 },
            ResKind::Sampler => ResSpec::Sampler,
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(out.bindings.iter().filter(|b| matches!(b.kind, BindingKind::CubeFaces(_))).count(), 1);
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let insts: Vec<_> = m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect();
        let def = |id| *insts.iter().find(|i| i.result_id == Some(id)).unwrap();
        let sample = insts.iter().find(|i| i.class.opcode == Op::ImageSampleExplicitLod).unwrap();
        let combined = def(sample.operands[0].unwrap_id_ref());
        let image = def(combined.operands[0].unwrap_id_ref());
        let ty = def(image.result_type.unwrap());
        assert_eq!(ty.operands[1], rspirv::dr::Operand::Dim(spirv::Dim::DimCube));
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            std::fs::write(std::path::Path::new(&dir).join("cube-mixed.spv"), out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        }
    }

    /// A16 / D16 samples (16-bit packed coordinates and results): translated, not left out
    /// (Star Wars Galactic Racer's compute passes, 202 programs): one explicit-lod sample
    /// each, the address halves unpacked from f16, the result packed back to halves.
    #[test]
    fn odd_d16_image_load_and_sample_translate() {
        // Actual gfx1030 calibration: dmask 7 sample, dmask 1 image load,
        // with initialized upper destination halves made live by a raw store.
        let words = [0x34000084, 0x7e0202f0, 0x7e0402f0, 0x7e0802ff, 0xaaaa1111,
            0x7e0a02ff, 0xbbbb2222, 0xf09c070a, 0x80400401, 0x00000002,
            0x7e020280, 0x7e040280, 0x7e0c02ff, 0xcccc3333, 0x7e0e02ff,
            0xdddd4444, 0xf000010a, 0x80000601, 0x00000002, 0xbf8c3f70,
            0xdc788000, 0x000c0400, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 14, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 14;
        spec.resources = plan.resources.iter().map(|r| match r.kind {
            ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 },
            ResKind::Sampler => ResSpec::Sampler,
            ResKind::Global => ResSpec::Global,
            _ => panic!("unexpected resource {:?}", r.kind),
        }).collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
    }

    #[test]
    fn a16_d16_samples_translate() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        for name in ["image_sample_lz", "image_sample_l", "image_sample_d"] {
            // <name> v[4:5], v[0:2], s[0:7], s[8:11] dmask 0xf dim 2D a16 d16;
            // buffer_store_dwordx2 v[4:5], off, s[12:15].
            let words = vec![
                (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (1 << 3),
                4 << 8 | 2 << 21 | 1 << 30 | 1 << 31,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx2") << 18),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 },
                ResKind::Sampler => ResSpec::Sampler,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let insts: Vec<_> = m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).collect();
            assert_eq!(insts.iter().filter(|i| i.class.opcode == Op::ImageSampleExplicitLod).count(), 1, "{name}");
            let ext = |n: u32| insts.iter().filter(|i| i.class.opcode == Op::ExtInst && i.operands.get(1) == Some(&rspirv::dr::Operand::LiteralExtInstInteger(n))).count();
            assert!(ext(rspirv::spirv::GlslStd450Op::UnpackHalf2x16 as u32) > 0, "{name}: coordinates not unpacked from f16");
            // f_to_half rounds in integer ops, one UMin (the clamp to infinity) per channel.
            assert!(ext(rspirv::spirv::GlslStd450Op::UMin as u32) >= 4, "{name}: result not packed to f16");
            if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}-a16d16.spv")), out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            }
        }
    }

    /// Coordinates in texels, asked for by the S# (`ResSpec::TexelSampler`) or the instruction,
    /// are divided by the image's size; others are not.
    #[test]
    fn texel_coordinates_are_divided_by_the_images_size() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let count = |unorm: u32, sampler: ResSpec, dim: ImageDim| {
            // image_sample_lz v[4:7], v[0:2], s[0:7], s[8:11]; buffer_store_dwordx4 v[4:7], off, s[12:15].
            let d = if matches!(dim, ImageDim::D2Array | ImageDim::D2MsaaArray) { 5 } else { 1 };
            let words = vec![
                (0x3C << 26) | (op(MIMG, "image_sample_lz") << 18) | unorm << 12 | (0xF << 8) | (d << 3),
                4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim, class: NumClass::Float, depth: false, order: 0 },
                ResKind::Sampler => sampler,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let n = |o: Op| m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| i.class.opcode == o).count();
            (n(Op::ImageQuerySizeLod), n(Op::FDiv))
        };
        // (A multisampled one is a single-sampled image to the host.)
        for dim in [ImageDim::D2, ImageDim::D2Array, ImageDim::D2Msaa, ImageDim::D2MsaaArray] {
            let plain = count(0, ResSpec::Sampler, dim);
            for (unorm, sampler) in [(0, ResSpec::TexelSampler), (1, ResSpec::Sampler)] {
                // (x and y; never the layer.)
                assert_eq!(count(unorm, sampler, dim), (plain.0 + 1, plain.1 + 2), "{dim:?}");
            }
        }
    }

    /// The level a sample with gradients is counted at (`Spec::lod_stats`) is asked of the image as
    /// it is declared, one with layers and samples too.
    #[test]
    fn counted_gradients_know_every_kind_of_image() {
        use crate::tables::*;
        let g = MIMG.iter().find(|(_, x)| x.split('/').next() == Some("image_sample_d")).unwrap().0 as u32;
        for (d, dim) in [(1, ImageDim::D2), (5, ImageDim::D2Array), (1, ImageDim::D2Msaa), (5, ImageDim::D2MsaaArray), (2, ImageDim::D3)] {
            let words = [(0x3C << 26) | (g << 18) | (0xF << 8) | (d << 3), 4 << 8 | 2 << 21, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 12, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 12;
            spec.lod_stats = true;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim, class: NumClass::Float, depth: false, order: 0 },
                _ => ResSpec::Sampler,
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap_or_else(|e| panic!("{dim:?}: {e}"));
            assert!(wellformed::ops(&out.spirv).any(|(op, _)| op == 103), "{dim:?}: OpImageQuerySizeLod");
            spirv_val(&out.spirv).unwrap();
        }
    }

    /// A buffer read in pairs after a 64-bit atomic on it: each through a view of its own type.
    #[test]
    fn a_pair_is_read_beside_a_64_bit_atomic() {
        // buffer_atomic_or_x2 v[9:10], v19, s[0:3], 0 idxen glc; buffer_load_dwordx2 v[4:5], v19, s[0:3], 0 idxen
        let words = [0xe1686000, 0x80000913, 0xe0342000, 0x80000413, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code.iter().filter_map(|i| i.name()).collect::<Vec<_>>(), ["buffer_atomic_or_x2", "buffer_load_dwordx2", "s_endpgm"]);
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
        set_buffer_int64_atomics(true);
        let out = translate(&code, &plan, &spec);
        set_buffer_int64_atomics(false);
        spirv_val(&out.unwrap().spirv).unwrap();
    }

    /// A gather that names its level (`image_gather4_l`, the occlusion tests against a depth
    /// pyramid) reads that level: four samples at explicit levels, since Vulkan's gather reads
    /// level 0 only; `_lz` stays the one gather.
    #[test]
    fn gathers_read_the_level_they_name() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        for (name, compared, depth, gathers, samples) in [
            ("image_gather4_lz", false, false, 1, 0),
            ("image_gather4_l", false, false, 0, 4),
            ("image_gather4_l_o", false, false, 0, 4),
            ("image_gather4_c_l", true, true, 0, 4),
            ("image_gather4_c_l", true, false, 0, 4),
        ] {
            // <name> v[4:7], v[0:4], s[0:7], s[8:11] dmask 1 dim 2D;
            // buffer_store_dwordx4 v[4:7], off, s[12:15].
            let o = op(MIMG, name);
            let words = vec![
                (0x3C << 26) | ((o & 0x7F) << 18) | (1 << 8) | (1 << 3) | (o >> 7),
                4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth, order: 0 },
                ResKind::Sampler => ResSpec::Sampler,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let count = |ops: &[Op]| m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| ops.contains(&i.class.opcode)).count();
            assert_eq!(count(&[Op::ImageGather, Op::ImageDrefGather]), gathers, "{name} (depth {depth})");
            assert_eq!(count(&[if compared && depth { Op::ImageSampleDrefExplicitLod } else { Op::ImageSampleExplicitLod }]), samples, "{name} (depth {depth})");
            if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
                std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{depth}.spv")), out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            }
        }
    }

    /// Resources of another kind than the instruction names (learned specs):
    /// a 2D-array fetch from a 3D resource keeps its slice as the depth, and a
    /// sample of a multisampled resource becomes a fetch of sample 0 (SPIR-V
    /// samples no multisampled image).
    #[test]
    fn instruction_and_resource_dims_differ() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // (MIMG word 0: dmask [11:8], dim [5:3]; word 1: vaddr [7:0], vdata
        // [15:8], srsrc/4 [20:16], ssamp/4 [25:21].)
        let translate_one = |name: &str, dim: u32, res: ImageDim| {
            // <name> v[4:7], v[0:2], s[0:7] (, s[8:11]) dmask 0xf ;
            // buffer_store_dwordx4 v[4:7], v0, s[12:15] idxen ; s_endpgm
            let words = [
                (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (dim << 3),
                4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim: res, class: NumClass::Float, depth: false, order: 0 },
                    ResKind::Sampler => ResSpec::Sampler,
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            let o = translate(&code, &plan, &spec).unwrap();
            rspirv::dr::load_words(&o.spirv).unwrap()
        };
        // The component count of the coordinate operand of each instruction `of`.
        let coords = |m: &rspirv::dr::Module, of: Op| -> Vec<u32> {
            let insts: Vec<&rspirv::dr::Instruction> = m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect();
            let def = |id: u32| insts.iter().find(|i| i.result_id == Some(id)).copied();
            insts
                .iter()
                .filter(|i| i.class.opcode == of)
                .map(|i| {
                    let c = def(i.operands[1].unwrap_id_ref()).unwrap();
                    let t = def(c.result_type.unwrap()).unwrap();
                    if t.class.opcode == Op::TypeVector { t.operands[1].unwrap_literal_bit32() } else { 1 }
                })
                .collect()
        };
        // image_load, dim 2D_ARRAY (5), on a 3D resource: (x, y, slice).
        let m = translate_one("image_load", 5, ImageDim::D3);
        assert_eq!(coords(&m, Op::ImageFetch), vec![3]);
        // image_sample_lz, dim 2D (1), on a multisampled resource.
        let m = translate_one("image_sample_lz", 1, ImageDim::D2Msaa);
        assert!(coords(&m, Op::ImageSampleExplicitLod).is_empty() && coords(&m, Op::ImageSampleImplicitLod).is_empty());
        assert_eq!(coords(&m, Op::ImageFetch), vec![2]);
    }

    /// Run-time images (`ResKind::RuntimeImage`): a T# loaded through a pointer a lane picks
    /// (v_readfirstlane, material records), whole and as a 128-bit T# (R128), sampled
    /// through the heap: the program translates, declares the directory and its class's array,
    /// and validates; with the switch off it is refused as before.
    #[test]
    fn a_run_time_image_is_looked_up_in_the_heap() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // (The S# too, from the same memory: s_load_dwordx4 s[24:27], s[2:3], 0x20, sampling
        // with s[24:27]: looked up in the heap's samplers.)
        for (r128, rs) in [(false, false), (true, false), (false, true)] {
            // v_readfirstlane_b32 s2, v0 ; s_load_dwordx8 s[16:23], s[2:3], 0 ; s_waitcnt ;
            // image_sample_lz v[4:7], v[0:1], s[16:23], s[8:11] dmask 0xf dim 2D (R128: s[16:19]) ;
            // buffer_store_dwordx4 v[4:7], v0, s[12:15] idxen ; s_endpgm
            let mut words = vec![
                0x7E04_0500,
                0xF40C_0401,
                0xFA00_0000,
                0xBF8C_C07F,
                (0x3C << 26) | (op(MIMG, "image_sample_lz") << 18) | (0xF << 8) | (1 << 3) | ((r128 as u32) << 15),
                4 << 8 | 4 << 16 | if rs { 6 } else { 2 } << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            if rs {
                words.splice(3..3, [0xF408_0601, 0xFA00_0020]);
            }
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[0].name(), Some("v_readfirstlane_b32"));
            assert!(crate::analysis::analyze(&code, 16, 0).errors.iter().any(|e| e.contains("(Image) has unresolvable")));
            crate::analysis::runtime_images_here(true);
            let plan = crate::analysis::analyze(&code, 16, 0);
            crate::analysis::runtime_images_here(false);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let r = plan.resources.iter().position(|r| r.kind == ResKind::RuntimeImage).expect("a run-time image");
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::RuntimeImage => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 },
                    ResKind::Sampler => ResSpec::Sampler,
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            assert_eq!(plan.runtime_samplers.len(), rs as usize, "{:?}", plan.notes);
            let o = translate(&code, &plan, &spec).unwrap();
            // The directory and the 2D float class's array (and the samplers').
            let samplers = if rs { 1 << RUNTIME_SAMPLER_BINDING } else { 0 };
            assert_eq!(o.runtime_heaps, 1 | 1 << (1 + runtime_heap_class(ImageDim::D2, NumClass::Float)) | samplers, "resource {r}");
            assert!(uses_runtime_set(&o.spirv));
            spirv_val(&o.spirv).unwrap();
        }
    }

    /// A program's translation does not depend on its address (s_getpc_b64,
    /// the loop watchdog's record): copies at other addresses share it.
    #[test]
    fn translation_is_position_independent() {
        // s_mov_b32 s0, 0; s_getpc_b64 s[4:5]; loop: s_add_u32 s0, s0, 1;
        // s_cmp_lt_u32 s0, 10; s_cbranch_scc1 loop; s_endpgm
        let words = [0xbe800380, 0xbe841f00, 0x80008100, 0xbf0a8a00, 0xbf85fffd, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_getpc_b64"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let a = cs_spec([64, 1, 1]);
        let mut b = cs_spec([64, 1, 1]);
        b.code_base = 0x7_1234_5000;
        let (ta, tb) = (translate(&code, &plan, &a).unwrap(), translate(&code, &plan, &b).unwrap());
        assert_eq!(ta.spirv, tb.spirv);
    }

    fn ps_spec(inputs: &[(u8, bool)]) -> Spec {
        let mut s = cs_spec([1, 1, 1]);
        s.stage = Stage::Fragment;
        s.barycentric = true;
        s.ps_input_addr = 0x2;
        s.ps_inputs = inputs.iter().map(|&(param, flat)| PsInput { param, flat, default: None, custom: false }).collect();
        s
    }

    /// Input variables (Location, PerVertexKHR, Flat) of a SPIR-V module.
    fn input_locations(spirv: &[u32]) -> Vec<(u32, bool, bool)> {
        let mut decs: HashMap<u32, (Option<u32>, bool, bool)> = HashMap::default();
        let mut inputs = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            let a = &spirv[i + 1..i + n];
            match op {
                71 => {
                    let d = decs.entry(a[0]).or_default();
                    match a[1] {
                        30 => d.0 = Some(a[2]),
                        14 => d.2 = true,
                        5285 => d.1 = true,
                        _ => {}
                    }
                }
                59 if a[2] == 1 => inputs.push(a[1]),
                _ => {}
            }
            i += n.max(1);
        }
        let mut out: Vec<_> = inputs.iter().filter_map(|v| decs.get(v).and_then(|d| d.0.map(|l| (l, d.1, d.2)))).collect();
        out.sort();
        out
    }

    /// The components stored to output location `loc`: the constituents of the composite each
    /// store to it writes.
    fn output_constituents(spirv: &[u32], loc: u32) -> Vec<Vec<u32>> {
        let (mut var_loc, mut outputs, mut composites, mut stores) = (HashMap::default(), Vec::new(), HashMap::default(), Vec::new());
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            let a = &spirv[i + 1..i + n];
            match op {
                71 if a[1] == 30 => {
                    var_loc.insert(a[0], a[2]);
                }
                59 if a[2] == 3 => outputs.push(a[1]),
                80 => {
                    composites.insert(a[1], a[2..].to_vec());
                }
                62 => stores.push((a[0], a[1])),
                _ => {}
            }
            i += n.max(1);
        }
        let var = outputs.into_iter().find(|v| var_loc.get(v) == Some(&loc)).expect("output at the location");
        stores.iter().filter(|s| s.0 == var).filter_map(|s| composites.get(&s.1).cloned()).collect()
    }

    /// Float min/max and 64-bit buffer atomics translate (compare-exchange loop, two-dword
    /// read-modify-write) without warnings and validate.
    #[test]
    fn float_and_64_bit_atomics() {
        // global_atomic_fmin v1, v[0:1], v2, off glc; global_atomic_add_x2 v[4:5], v[0:1], v[2:3], off glc
        let words = [0xdcfd8000, 0x017d0200, 0xdd498000, 0x047d0200, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(&names[..2], ["global_atomic_fmin", "global_atomic_add_x2"], "{names:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("fmin")), "{:?}", out.warnings);
        if let Ok(dir) = std::env::var("RDNA_GS_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/atomics.spv"), bytes).unwrap();
        }
    }

    /// 64-bit buffer atomics act on a u64 as one, on a bound buffer and through the guest page
    /// table: a chained prefix sum (Ratchet & Clank) publishes each partition with swap_x2 and
    /// polls the ones before it with or_x2 of 0, which must not write back what it read.
    #[test]
    fn buffer_atomics_64bit_are_atomic() {
        // buffer_atomic_swap_x2 v[9:10], v19, s[0:3], 0 idxen; buffer_atomic_or_x2 ... glc;
        // global_atomic_add_x2 v[4:5], v[0:1], v[2:3], off glc
        let words = [0xe1402000, 0x80000913, 0xe1686000, 0x80000913, 0xdd498000, 0x047d0200, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(&names[..3], ["buffer_atomic_swap_x2", "buffer_atomic_or_x2", "global_atomic_add_x2"], "{names:?}");
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
        set_buffer_int64_atomics(true);
        let out = translate(&code, &plan, &spec);
        set_buffer_int64_atomics(false);
        let out = out.unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let m = loader.module();
        let wide = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).and_then(|i| i.result_id).unwrap();
        let atomics: Vec<_> = m.all_inst_iter().filter(|i| i.result_type == Some(wide)).map(|i| i.class.opcode).collect();
        for op in [spirv::Op::AtomicExchange, spirv::Op::AtomicOr, spirv::Op::AtomicIAdd] {
            assert_eq!(atomics.iter().filter(|&&o| o == op).count(), 1, "{op:?}");
        }
    }

    /// A loop that waits for a time is ended by the clock after 1 s, not by the count of its
    /// rounds; a loop that reads no clock, and any loop on a device without one, by the count.
    #[test]
    fn a_loop_that_reads_the_clock_is_timed() {
        // s_memrealtime s[14:15] ; s_cmp_lt_u32 s14, s0 ; s_cbranch_scc1 (back to the start) ; s_endpgm
        let waits = [0xf494_0380, 0xfa00_0000, 0xbf0a_000e, 0xbf85_fffc, 0xbf81_0000];
        // s_add_u32 s14, s14, s0 ; s_cmp_lt_u32 s14, s0 ; s_cbranch_scc1 (back) ; s_endpgm
        let counts = [0x800e_000e, 0xbf0a_000e, 0xbf85_fffd, 0xbf81_0000];
        let clock = CLOCK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        // (Clock reads, whether the time and whether the count is among the constants.)
        let look = |words: &[u32], div: u32| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 1, 0);
            let mut spec = cs_spec([1, 1, 1]);
            spec.user_sgprs = 1;
            set_shader_clock_div(div);
            let out = translate(&code, &plan, &spec);
            set_shader_clock_div(0);
            let out = out.unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let constant = |v: u32| m.types_global_values.iter().any(|i| i.class.opcode == spirv::Op::Constant && i.operands == [rspirv::dr::Operand::LiteralBit32(v)]);
            (m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ReadClockKHR).count(), constant(CLOCK_LOOP_TICKS), constant(LOOP_LIMIT))
        };
        // (Before the loop, in it, and at the end of each round.)
        assert_eq!(look(&waits, 1), (3, true, false));
        assert_eq!(look(&waits, 0), (0, false, true));
        assert_eq!(look(&counts, 1), (0, false, true));
        drop(clock);
    }

    /// The device clock's divisor is one for the process: tests that set it take turns.
    static CLOCK_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// s_memrealtime reads the device's clock, again at each execution: a program that waits for a
    /// time (Ratchet & Clank's `s_memrealtime; v_cmp_lt_u64; s_cbranch`) ends.
    #[test]
    fn memrealtime_reads_the_device_clock() {
        // s_memrealtime s[12:13]; v_mov_b32 v4, s12; buffer_store_dword v4, v0, s[0:3], 0 idxen
        let words = [0xf4940300, 0xfa000000, 0x7e08020c, 0xe0702000, 0x80000400, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].name(), Some("s_memrealtime"));
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
        let clock = CLOCK_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        set_shader_clock_div(10);
        let out = translate(&code, &plan, &spec);
        set_shader_clock_div(0);
        drop(clock);
        let out = out.unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        assert_eq!(loader.module().all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ReadClockKHR).count(), 1);
    }

    /// A relative read at an unknown offset selects among the registers the program fills: no
    /// register file as an array, which the driver would keep in memory whole.
    #[test]
    fn relative_reads_keep_registers() {
        // s_mov_b32 m0, s0 ; v_mov_b32 v40, s1 ; v_mov_b32 v41, s0 ; v_movrels_b32 v0, v40 ;
        // v_mov_b32 v1, v0 ; s_endpgm
        let words = [0xBEFC_0300, 0x7E50_0201, 0x7E52_0200, 0x7E00_8728, 0x7E02_0300, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_mov_b32", "v_mov_b32", "v_mov_b32", "v_movrels_b32", "v_mov_b32", "s_endpgm"]);
        let regs = relative::read_candidates(&code).unwrap().regs;
        assert!(regs.contains(&40) && regs.contains(&41) && !regs.contains(&60), "{regs:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        spirv_val(&out.spirv).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let arrays = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::TypeArray).count();
        let vars = m.functions[0].blocks[0].instructions.iter().filter(|i| i.class.opcode == spirv::Op::Variable).count();
        assert!(vars > 256, "{vars} variables, {arrays} arrays");
    }

    /// The arrays and register variables of a translation's function.
    fn register_files(out: &Output) -> (Vec<u32>, usize) {
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let types = &m.types_global_values;
        let len = |ty: spirv::Word| {
            let pointee = types.iter().find(|i| i.result_id == Some(ty)).unwrap().operands[1].unwrap_id_ref();
            let array = types.iter().find(|i| i.result_id == Some(pointee) && i.class.opcode == spirv::Op::TypeArray)?;
            let n = types.iter().find(|i| i.result_id == Some(array.operands[1].unwrap_id_ref())).unwrap();
            Some(n.operands[0].unwrap_literal_bit32())
        };
        let vars: Vec<_> = m.functions[0].blocks[0].instructions.iter().filter(|i| i.class.opcode == spirv::Op::Variable).collect();
        (vars.iter().filter_map(|v| len(v.result_type.unwrap())).collect(), vars.len())
    }

    /// A big program's relative reads by a loop's counter (47 of them, 150 registers written: its
    /// kind compiled for a minute with the register files as arrays) keep the registers, each read
    /// selecting among those its M0, a multiple of 4, can name.
    #[test]
    fn many_relative_reads_keep_registers() {
        use crate::asm::{Asm, Mods, Src::*};
        let mut a = Asm::new();
        for v in 0..150 {
            a.vop2("v_add_u32", v, S(1), 0);
        }
        a.sop2("s_lshl_b32", 10, S(0), I(2));
        a.sop1("s_mov_b32", 124, S(10));
        for k in 0..47 {
            a.vop1("v_movrels_b32", 40, V(6 + k));
            a.vop3("v_mul_lo_u32", 41, &[V(40), V(41)], Mods::default());
        }
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let reads = relative::read_candidates(&code).expect("within the selects allowed");
        let pc = code.iter().find(|i| i.name() == Some("v_movrels_b32")).unwrap().pc;
        assert_eq!(reads.zeros.get(&pc), Some(&2));
        // (v0..v149 are written; an instruction counts for up to eight registers from its first.)
        assert_eq!(reads.at(pc, 6), (0..157).filter(|r| r % 4 == 2).collect::<Vec<_>>());
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 2;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        let (arrays, vars) = register_files(&out);
        assert!(!arrays.contains(&256) && !arrays.contains(&128) && vars > 384, "{arrays:?}, {vars} variables");
    }

    /// Only the file a program addresses relatively becomes an array: a relative VGPR write at an
    /// unknown offset leaves the scalar registers variables, a relative scalar read the VGPRs.
    #[test]
    fn only_the_file_addressed_becomes_an_array() {
        use crate::asm::{Asm, Src::*};
        for (vector, want) in [(true, 256), (false, 128)] {
            let mut a = Asm::new();
            a.sop1("s_mov_b32", 124, S(0));
            if vector {
                a.vop1("v_movreld_b32", 8, V(0));
            } else {
                a.sop1("s_movrels_b32", 8, S(1));
            }
            a.end();
            let code = crate::decode_program(&a.words()).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 2;
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let (arrays, vars) = register_files(&out);
            assert_eq!(arrays, [want]);
            assert!(vars > 384 - want as usize, "{vars} variables");
        }
    }

    /// A traversal stack that runs from LDS over into scratch: FLAT stores through the apertures'
    /// addresses, DS and SCRATCH loads. No warnings, valid SPIR-V; the emulator reads back what
    /// was stored through either aperture, and src_shared_base names the one of LDS.
    #[test]
    fn flat_apertures() {
        let words = [
            0xBE80_04EB, //                         s_mov_b64 s[0:1], src_shared_base
            0x7E02_0201, //                         v_mov_b32 v1, s1
            0x7E00_0290, //                         v_mov_b32 v0, 16
            0x7E04_02FF, 0x1234, //                 v_mov_b32 v2, 0x1234
            0xDC70_0000, 0x007D_0200, //            flat_store_dword v[0:1], v2
            0xD8D8_0000, 0x0300_0000, //            ds_read_b32 v3, v0
            0xBE80_04ED, //                         s_mov_b64 s[0:1], src_private_base
            0x7E02_0201, //                         v_mov_b32 v1, s1
            0xDC70_0000, 0x007D_0200, //            flat_store_dword v[0:1], v2
            0xDC30_4000, 0x047D_0000, //            scratch_load_dword v4, v0
            0xDC30_0000, 0x057D_0000, //            flat_load_dword v5, v[0:1]
            0xBF81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[4..], ["flat_store_dword", "ds_read_b32", "s_mov_b64", "v_mov_b32", "flat_store_dword", "scratch_load_dword", "flat_load_dword", "s_endpgm"], "{names:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([32, 1, 1]);
        spec.cs_rsrc2 = 8 << 15;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
        gaps_dump("flat_apertures.spv", &out);
        spirv_val(&out.spirv).unwrap();
        struct NoMem;
        impl crate::emu::Env for NoMem {
            fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
                false
            }
            fn write(&mut self, a: u64, _: &[u8]) {
                panic!("store to {a:#x}")
            }
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
                None
            }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
        }
        let mut env = NoMem;
        let launch = crate::emu::Launch { wave64: false, local_size: [32, 1, 1], rsrc2: 0, user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 4096, code_base: 0, float_mode: 0xC0, probe: None };
        let last = std::cell::Cell::new([0u32; 3]);
        let mut g = crate::emu::Group::new(&code, &mut env, launch);
        g.trace = Some(Box::new(|_, _, _, v| last.set([v[3][7], v[4][7], v[5][7]])));
        g.run(1000).unwrap();
        drop(g);
        assert_eq!(last.get(), [0x1234; 3]);
    }

    /// Ray intersection, both forms and the one with 16-bit directions: no binding, nodes read
    /// through the page table, one function for all calls; valid SPIR-V.
    #[test]
    fn ray_intersection() {
        // image_bvh_intersect_ray v[0:3], [v16, v26, v32, ...], s[28:31] and the 64-bit form, as
        // the assembler gives them: opcodes 0xE6 and 0xE7, dmask 0xF, unorm.
        let mimg = |op: u32, nsa: u32, a16: bool| [0x3C << 26 | (op & 0x7F) << 18 | 1 << 12 | 0xF << 8 | nsa << 1 | op >> 7, (a16 as u32) << 30 | 7 << 16 | 16];
        let mut words = Vec::new();
        for (op, nsa, a16) in [(0xE6, 0, false), (0xE7, 0, false), (0xE6, 0, true), (0xE7, 3, false)] {
            words.extend(mimg(op, nsa, a16));
            words.extend((0..nsa).map(|k| 0x14131211 + 0x04040404 * k));
        }
        words.push(0xBF810000);
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[..4], ["image_bvh_intersect_ray", "image_bvh64_intersect_ray", "image_bvh_intersect_ray", "image_bvh64_intersect_ray"]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(plan.resources.is_empty() && guest_access(&code, &plan));
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
        gaps_dump("ray_intersection.spv", &out);
        spirv_val(&out.spirv).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let module = loader.module();
        assert_eq!(module.functions.len(), 2);
        assert_eq!(module.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::FunctionCall).count(), 4);

        // With the device's own instruction (`Spec::bvh_hw`) each is that one; the function stays
        // for nodes that lie across two pages. (The set is unknown to spirv-val.)
        let out = translate(&code, &plan, &Spec { bvh_hw: true, ..cs_spec([64, 1, 1]) }).unwrap();
        assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
        gaps_dump("ray_intersection_hw.spv", &out);
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let module = loader.module();
        let sets: Vec<_> = module.ext_inst_imports.iter().filter(|i| i.operands[0] == rspirv::dr::Operand::LiteralString(BVH_SET.into())).collect();
        assert_eq!(sets.len(), 1);
        let set = rspirv::dr::Operand::IdRef(sets[0].result_id.unwrap());
        let tests = module.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ExtInst && i.operands[0] == set);
        assert_eq!(tests.map(|i| i.operands.len()).collect::<Vec<_>>(), [2 + 6; 4]);
        assert_eq!(module.functions.len(), 2);
    }

    /// `tr_set::WALK_PATHS` and `WHOLE_NODES` in a program that tests rays in arithmetic: a FLAT access
    /// skips the page table where every lane's address is in an aperture (as many branches as with
    /// the card's test), each bit has its key, the modules are valid, and a program without rays is
    /// translated as before.
    #[test]
    fn walk_paths_of_an_arithmetic_walk() {
        // flat_load_dword v2, v[0:1]; scratch_load_dword v3, v0, off (scratch then has an
        // aperture); image_bvh64_intersect_ray v[0:3], v[16:27], s[28:31]; s_endpgm.
        let flat = [0x37 << 26 | (crate::asm::opcode(crate::tables::FLAT, "flat_load_dword") as u32) << 18, 2 << 24 | 0x7D << 16];
        let scratch = [0x37 << 26 | (crate::asm::opcode(crate::tables::SCRATCH, "scratch_load_dword") as u32) << 18 | 1 << 14, 3 << 24 | 0x7D << 16];
        let ray = [0x3C << 26 | (0xE7 & 0x7F) << 18 | 1 << 12 | 0xF << 8 | 1, 7 << 16 | 16];
        let made = |parts: &[&[u32]], spec: &Spec| {
            let mut words: Vec<u32> = parts.concat();
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            translate(&code, &plan, spec).unwrap().spirv
        };
        let branches = |parts: &[&[u32]], spec: &Spec| {
            let m = rspirv::dr::load_words(&made(parts, spec)).unwrap();
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::BranchConditional).count()
        };
        let with = |bits: u32| Spec { tr_set: bits, ..cs_spec([32, 1, 1]) };
        let hw = Spec { bvh_hw: true, ..with(0) };
        let adds = |spec: &Spec| branches(&[&flat, &scratch, &ray], spec) - branches(&[&scratch, &ray], spec);
        let plain = branches(&[&flat, &scratch], &with(0)) - branches(&[&scratch], &with(0));
        assert_eq!(adds(&with(0)), plain);
        assert_eq!(adds(&with(tr_set::WALK_PATHS)), adds(&hw));
        assert!(adds(&hw) > plain);
        let key = |spec: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            h.finish()
        };
        let both = tr_set::WALK_PATHS | tr_set::WHOLE_NODES;
        let keys: std::collections::HashSet<u64> = [0, tr_set::WALK_PATHS, tr_set::WHOLE_NODES, both].map(|b| key(&with(b))).into();
        assert_eq!(keys.len(), 4);
        for bits in [tr_set::WALK_PATHS, tr_set::WHOLE_NODES, both] {
            spirv_val(&made(&[&flat, &scratch, &ray], &with(bits))).unwrap();
            assert_eq!(made(&[&flat, &scratch], &with(bits)), made(&[&flat, &scratch], &with(0)), "no rays: as before");
        }
    }

    /// Reads of leaf lists are the 64-bit loads without an offset between a loop's start and end
    /// that also tests rays; those before or after it, at an offset or of another width are not.
    #[test]
    fn leaf_lists_of_a_walk() {
        let global = |op: u32, offset: u32| [0x37 << 26 | op << 18 | 2 << 14 | offset, 8 << 24 | 0x7D << 16 | 2];
        let two = crate::asm::opcode(crate::tables::FLAT, "flat_load_dwordx2") as u32;
        let one = crate::asm::opcode(crate::tables::FLAT, "flat_load_dword") as u32;
        let mut words = Vec::new();
        words.extend(global(two, 0)); // 0: before the loop
        words.extend([0x3C << 26 | (0xE7 & 0x7F) << 18 | 1 << 12 | 0xF << 8 | 1, 7 << 16 | 16]); // 8
        words.extend(global(one, 0)); // 16
        words.extend(global(two, 40)); // 24
        words.extend(global(two, 0)); // 32
        words.push(0xBF89_0000 | (-9i16 as u16) as u32); // 40: s_cbranch_execnz to 8
        words.extend(global(two, 0)); // 44
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[5].branch_target(), Some(8), "{:?}", code[5].name());
        assert_eq!(bvh::list_reads(&code).into_iter().collect::<Vec<_>>(), [32]);
    }

    /// A spec's own set of translation switches decides its hash and stays with the thread only
    /// while it is hashed or translated: no set and a given empty set hash alike where the
    /// environment sets no switch, each switch of a given set changes the hash, and a set without
    /// its `GIVEN` bit says nothing.
    #[test]
    fn a_specs_switch_set_is_its_own() {
        use std::hash::{Hash, Hasher};
        let h = |set: u32| {
            let mut s = Spec::compute([8, 8, 1]);
            s.tr_set = set;
            let mut x = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut x);
            x.finish()
        };
        let mut seen = vec![h(tr_set::GIVEN)];
        // (Scalar reads only where the bases are handed in, which this thread's test setting
        // doesn't say: the given bit alone changes nothing.)
        assert!(base_push().is_some() || h(tr_set::GIVEN | tr_set::SCALAR_READS) == seen[0]);
        for bit in [tr_set::NATIVE_WAVES, tr_set::NATIVE_MASKS, tr_set::UNDEF_REGS, tr_set::NO_WATCHDOG_SGPRS, tr_set::NATIVE_FLOAT, tr_set::BUF_RUNS, tr_set::BUF_RUNS * 2, tr_set::BUF_RUNS * 3, tr_set::MARK_RUNS, tr_set::INFO_ONCE, tr_set::NO_PAGE_REPORTS << Stage::Compute as u32] {
            let x = h(tr_set::GIVEN | bit);
            assert!(!seen.contains(&x), "bit {bit}");
            seen.push(x);
            assert_eq!(h(bit), h(0), "bit {bit} without GIVEN");
        }
        assert_eq!(tr_set_now(), 0);
        with_tr_set(tr_set::GIVEN | tr_set::NATIVE_WAVES | tr_set::BUF_RUNS * 3, || {
            assert!(native_waves() && !native_masks() && watchdog_sgprs() && mem::buf_runs() == 3);
            assert_eq!(h(tr_set::GIVEN), seen[0], "a spec's set, not the thread's");
            assert!(native_waves(), "the set comes back after a spec's hash");
        });
        assert_eq!(tr_set_now(), 0);
        // (No set given: the switches' own defaults, which are not "every switch off" since
        // 2026-12-20.)
        if std::env::vars().all(|(k, _)| !k.starts_with("DS_")) && base_push().is_none() {
            assert!(native_waves() && undef_regs() && !watchdog_sgprs() && !scalar_reads());
            assert_ne!(h(0), seen[0]);
        }
    }

    /// A look for a hook at a fixed address, as the title's libraries make it, is told from
    /// accesses at addresses a program computes.
    #[test]
    fn hooks_at_fixed_addresses() {
        // s_mov_b32 vcc_lo, 0xe0040000; s_mov_b32 vcc_hi, 15; s_load_dwordx4 s[4:7], vcc, 0;
        // s_waitcnt; s_buffer_load_dwordx2 s[14:15], s[4:7], 0x20; s_cbranch_scc0 +2;
        // s_buffer_load_dwordx2 s[16:17], s[4:7], 0x28; s_endpgm
        let words = [0xbeea_03ff, 0xe004_0000, 0xbeeb_038f, 0xf408_0135, 0xfa00_0000, 0xbf8c_0000, 0xf424_0382, 0xfa00_0020, 0xbf84_0002, 0xf424_0402, 0xfa00_0028, 0xbf81_0000];
        let hooks = |words: &[u32]| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            (guest_access(&code, &plan), hook_loads(&code, &plan))
        };
        assert_eq!(hooks(&words), (true, vec![0xf_e004_0000]));
        // The address from user data in part (s_mov_b32 vcc_lo, s2; s_nop), or changed on the way
        // (s_add_u32 vcc_lo, vcc_lo, s2 for the wait).
        let mut user = words;
        (user[0], user[1]) = (0xbeea_0302, 0xbf80_0000);
        assert_eq!(hooks(&user).1, Vec::<u64>::new());
        let moved = [&words[..3], &[0x806a_026a], &words[3..]].concat();
        assert_eq!(hooks(&moved).1, Vec::<u64>::new());
        // Another access at an address only known when the program runs (through s[8:11], which
        // v_readfirstlane_b32 made).
        let more = [&words[..11], &[0x7e10_0500, 0xf424_0384, 0xfa00_0000], &words[11..]].concat();
        assert_eq!(hooks(&more).1, Vec::<u64>::new());
        // No such access at all.
        assert_eq!(hooks(&[0xbf81_0000]), (false, Vec::new()));
    }

    /// A GPU-resolved buffer (`Spec::gpu_res`) of a stage without device addresses: a user-data
    /// V# read through the page table from its draw-time snapshot, with no descriptor (a table
    /// whose range goes on past a hole in the guest's mappings).
    #[test]
    fn a_gpu_resolved_buffer_needs_no_addresses() {
        // s_buffer_load_dwordx2 s[8:9], s[4:7], 0x10; s_endpgm (the V# in user SGPRs 4-7).
        let code = crate::decode_program(&[0xf4240202, 0xfa000010, 0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert_eq!(plan.resources.len(), 1, "{:?}", plan.resources);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        let bound = translate(&code, &plan, &spec).unwrap();
        assert!(bound.bindings.iter().any(|b| matches!(b.kind, BindingKind::Buffer(0))));
        spec.gpu_res = 1;
        let paged = translate(&code, &plan, &spec).unwrap();
        assert!(paged.bindings.iter().all(|b| !matches!(b.kind, BindingKind::Buffer(0))), "{:?}", paged.bindings.iter().map(|b| b.kind).collect::<Vec<_>>());
        spec.pt_linear = true;
        assert!(translate(&code, &plan, &spec).is_err(), "front end 2's mirror needs addresses");
    }

    /// A buffer stored to goes through the page table the same way, a dropped store where the table
    /// maps nothing (a pool with holes in the guest's mappings); one used with atomics does not.
    #[test]
    fn a_gpu_resolved_buffer_is_stored_to() {
        // buffer_store_dword v1, v0, s[4:7], 0 idxen; s_endpgm
        let code = crate::decode_program(&[0xe0702000, 0x80010100, 0xbf810000]).unwrap();
        let mut plan = crate::analysis::analyze(&code, 8, 0);
        assert!(plan.errors.is_empty() && plan.resources.len() == 1 && plan.resources[0].written && !plan.resources[0].atomic, "{:?}", plan.resources);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.gpu_res = 1;
        let paged = translate(&code, &plan, &spec).unwrap();
        assert!(paged.warnings.is_empty(), "{:?}", paged.warnings);
        assert!(paged.bindings.iter().all(|b| !matches!(b.kind, BindingKind::Buffer(0))));
        spirv_val(&paged.spirv).unwrap();
        // The store is made through a device pointer, inside a branch on the page being there.
        let m = rspirv::dr::load_words(&paged.spirv).unwrap();
        assert!(m.all_inst_iter().any(|i| i.class.opcode == spirv::Op::Store && i.operands.len() > 2), "no store through the table");
        spec.pt_linear = true;
        spec.addresses = true;
        assert!(translate(&code, &plan, &spec).is_err(), "the mirror as page table");
        (spec.pt_linear, spec.addresses) = (false, false);
        plan.resources[0].atomic = true;
        assert!(translate(&code, &plan, &spec).is_err(), "atomics");
    }

    /// An s_buffer_load through a V# built when the program runs (from a lane's value) gets no
    /// binding: it reads through the guest page table (`Output::guest_reads`), no warnings.
    #[test]
    fn runtime_vsharp_scalar_loads_go_through_the_page_table() {
        // v_readfirstlane_b32 s4, v0; v_readfirstlane_b32 s5, v1; s_mov_b32 s6, 0x100;
        // s_mov_b32 s7, 0x16204; s_buffer_load_dwordx2 s[8:9], s[4:7], 0x10; s_endpgm
        let words = [0x7e080500, 0x7e0a0501, 0xbe8603ff, 0x00000100, 0xbe8703ff, 0x00016204, 0xf4240202, 0xfa000010, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[4], "s_buffer_load_dwordx2", "{names:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(plan.resources.is_empty(), "{:?}", plan.resources);
        assert!(guest_access(&code, &plan));
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(out.guest_reads);
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        if let Ok(dir) = std::env::var("RDNA_GS_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/rt_vsharp.spv"), bytes).unwrap();
        }
    }

    /// In a long program the addresses in the data's header are read anew (Volatile) at each use,
    /// and the loads check theirs where device addresses have their upper bits set.
    #[test]
    fn long_programs_check_the_addresses_they_load_from() {
        // As above, with v_nops between the V# and the load.
        let nops = |n: usize| {
            let mut words = vec![0x7e080500, 0x7e0a0501, 0xbe8603ff, 0x00000100, 0xbe8703ff, 0x00016204];
            words.extend(std::iter::repeat_n(0x7e000000, n));
            words.extend([0xf4240202, 0xfa000010, 0xbf810000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let m = rspirv::dr::load_words(&translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap().spirv).unwrap();
            let anew = m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.operands.contains(&Operand::MemoryAccess(spirv::MemoryAccess::VOLATILE))).count();
            let checks = m.types_global_values.iter().any(|i| i.class.opcode == spirv::Op::Constant && i.operands == [Operand::LiteralBit64(0x1FFFF)]);
            (anew, checks)
        };
        let _alone = HIGH_ADDRESSES_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        set_high_addresses(true);
        let (short, long) = (nops(1), nops(FRESH_HEADER_INSTS));
        set_high_addresses(false);
        assert_eq!(short, (0, false));
        assert!(long.0 > 0 && long.1, "{long:?}");
    }

    /// Held by the tests that set `set_high_addresses` for the whole process: one at a time.
    static HIGH_ADDRESSES_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Four dwords through a V# from a table, in a long program: the one access as ever, and behind
    /// it one loop for the dwords one by one, which the driver is told to leave a loop. In a short
    /// program, or where addresses are not checked, no loop.
    #[test]
    fn long_programs_load_dwords_one_by_one_in_a_loop() {
        let looped = |n: usize| {
            // s_mul_i32 vcc_lo, s43, 0xc4; s_buffer_load_dwordx4 s[32:35], s[28:31], 0x0 + vcc_lo;
            // buffer_load_dwordx4 v[4:7], v0, s[32:35], 0 offen
            let mut words = vec![0x936a_ff2b, 0xc4, 0xf428_080e, 0xd400_0000, 0xe038_1000, 0x8008_0400];
            words.extend(std::iter::repeat_n(0x7e000000, n));
            words.push(0xbf810000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 4, 28);
            assert!(plan.resources.iter().any(|r| r.runtime), "{:?}", plan.resources);
            let mut spec = cs_spec([64, 1, 1]);
            // (Not as a run, which looks up the pages of its first and last dword: `mem::runs`.)
            spec.tr_set = tr_set::GIVEN;
            spec.user_sgprs = 4;
            spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
            let spirv = translate(&code, &plan, &spec).unwrap().spirv;
            spirv_val(&spirv).unwrap();
            let m = rspirv::dr::load_words(&spirv).unwrap();
            let kept = m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::LoopMerge && i.operands.contains(&Operand::LoopControl(spirv::LoopControl::DONT_UNROLL))).count();
            let whole = m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.operands.contains(&Operand::LiteralBit32(16))).count();
            (kept, whole)
        };
        let _alone = HIGH_ADDRESSES_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        set_high_addresses(true);
        let (short, long) = (looped(1), looped(FRESH_HEADER_INSTS));
        set_high_addresses(false);
        let unchecked = looped(FRESH_HEADER_INSTS);
        assert_eq!([short.0, long.0, unchecked.0], [0, 1, 0]);
        assert!(short.1 > 0 && long.1 == short.1 && unchecked.1 == short.1, "{short:?} {long:?} {unchecked:?}");
    }

    /// NBA 2K27's vertex programs read their geometry through a V# they make of a plain address
    /// with NUM_RECORDS -1: read through the guest page table, no range bound; and what they read
    /// is reported where the table has no page. Read at a constant offset it stays a range, as
    /// does a V# with a count of its own.
    #[test]
    fn a_window_over_a_heap_is_read_through_the_page_table() {
        // s_mov_b32 s4, s0; s_and_b32 s5, s1, 0xffff; s_or_b32 s5, s5, 0x10000; s_mov_b32 s6, count;
        // s_mov_b32 s7, 0x30005004; buffer_load_dword v1, v0, s[4:7], 0 offen
        let program = |count: u32, load: u32| {
            let words = [0xbe840300, 0x8705ff01, 0xffff, 0x8805ff05, 0x10000, 0xbe8603ff, count, 0xbe8703ff, 0x30005004, load, 0x80010100, 0xbf810000];
            crate::decode_program(&words).unwrap()
        };
        let (offen, fixed) = (0xe0301000, 0xe0300010);
        for (count, load, window) in [(u32::MAX, offen, true), (u32::MAX, fixed, false), (0x4000, offen, false)] {
            let code = program(count, load);
            let plan = crate::analysis::analyze(&code, 2, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert_eq!(plan.resources.iter().any(|r| r.runtime), window, "{count:#x} {load:#x}: {:?}", plan.resources);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 2;
            spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert_eq!(out.guest_reads, window);
            assert_eq!(plan.heap_windows, window as u32, "counted");
            assert_eq!(out.warnings.iter().any(|w| w.contains("over a whole heap")), window, "named");
            assert_eq!(out.bindings.iter().any(|b| matches!(b.kind, BindingKind::Buffer(_) | BindingKind::Address(_))), !window, "{:?}", out.bindings);
        }
    }

    /// A buffer whose V# comes from an array of structures (a light probe picked by a
    /// loop) is read through the V# in the program's registers and the guest page table, and
    /// written the same way.
    #[test]
    fn buffers_from_descriptor_arrays_are_read_at_run_time() {
        // s_mul_i32 vcc_lo, s43, 0xc4; s_buffer_load_dwordx4 s[32:35], s[28:31], 0x0 + vcc_lo;
        // buffer_load_format_xy v1, v0, s[32:35], 0 idxen; buffer_load_dword v3, v0, s[32:35], 0 idxen
        let words = [0x936aff2b, 0xc4, 0xf428080e, 0xd4000000, 0xe0042000, 0x80080100, 0xe0302000, 0x80080300, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[2].name(), Some("buffer_load_format_xy"));
        let plan = crate::analysis::analyze(&code, 4, 28);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let r = plan.resources.iter().position(|r| r.runtime).unwrap();
        assert!(plan.resources[r].formatted && guest_access(&code, &plan));
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = plan.resources.iter().map(|x| ResSpec::Buffer { format: if x.runtime { FORMAT_RT } else { 0 }, dst_sel: 0 }).collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
        assert!(!out.bindings.iter().any(|b| matches!(b.kind, BindingKind::Buffer(i) | BindingKind::Address(i) if i == r)), "{:?}", out.bindings);
        if let Ok(dir) = std::env::var("RDNA_GS_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/rt_buffers.spv"), bytes).unwrap();
        }
        // buffer_store_dword v3, v0, s[32:35], 0 idxen
        let mut store = words;
        store[6] = 0xe0702000;
        let code = crate::decode_program(&store).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 28);
        assert!(plan.errors.is_empty() && plan.resources.iter().any(|r| r.runtime && r.written), "{:?}", plan.resources);
        spec.resources.resize(plan.resources.len(), ResSpec::Buffer { format: 0, dst_sel: 0 });
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
        // The value goes to guest memory and to the mirror's copy: two stores of it through
        // device pointers (those with an alignment; one before, wherever reads look).
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let constants: BTreeSet<Word> = m.types_global_values.iter().filter_map(|i| i.result_id).collect();
        let mut stored: BTreeMap<Word, usize> = BTreeMap::new();
        for i in m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Store && i.operands.len() > 2) {
            if let Operand::IdRef(v) = i.operands[1] && !constants.contains(&v) {
                *stored.entry(v).or_default() += 1;
            }
        }
        assert_eq!(stored.values().copied().max(), Some(2), "{stored:?}");
    }

    /// The 64-bit loads (four to a page lookup) of a program whose buffers are read through V#s
    /// in its registers, with `DS_BUF_RUNS` = `on`.
    fn table_loads(words: &[u32], on: u32) -> usize {
        let words: Vec<u32> = words.iter().copied().chain([0xbf810000]).collect();
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 28);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.resources = plan.resources.iter().map(|x| ResSpec::Buffer { format: if x.runtime { FORMAT_RT } else { 0 }, dst_sel: 0 }).collect();
        mem::BUF_RUNS_TEST.with(|c| c.set(Some(on)));
        let out = translate(&code, &plan, &spec);
        mem::BUF_RUNS_TEST.with(|c| c.set(None));
        let out = out.unwrap();
        assert!(out.guest_reads, "no guest reads with {on}");
        assert!(out.warnings.is_empty(), "with {on}: {:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let u64t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).and_then(|i| i.result_id);
        m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.result_type == u64t).count()
    }

    /// How often a program reads the table of formats ([`rt_format_entry`]).
    fn format_reads(spirv: &[u32]) -> usize {
        let m = rspirv::dr::load_words(spirv).unwrap();
        // The table: the variable that starts as 128 constants.
        let lists: Vec<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::ConstantComposite && i.operands.len() == 128).filter_map(|i| i.result_id).collect();
        let table = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::Variable && matches!(i.operands.get(1), Some(Operand::IdRef(x)) if lists.contains(x))).and_then(|i| i.result_id).unwrap();
        m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::AccessChain && i.operands[0] == Operand::IdRef(table)).count()
    }

    /// Formatted loads through a V# of the program's registers: an element's components share one
    /// lookup of its pages, and loads through one V# read its format once, a V# loaded again anew.
    #[test]
    fn formatted_loads_through_one_runtime_vsharp_share_its_format() {
        // (The start of `buffers_from_descriptor_arrays_are_read_at_run_time`: s[32:35] loaded from
        // an array of V#s; then buffer_load_format_x or _xyzw v1, v0, s[32:35] idxen, and _xyzw v5.)
        let start = [0x936aff2bu32, 0xc4, 0xf428080e, 0xd4000000];
        let (x, xyzw, again) = ([0xe0002000u32, 0x80080100], [0xe00c2000u32, 0x80080100], [0xe00c2000u32, 0x80080500]);
        let of = |parts: &[&[u32]]| parts.concat();
        let name = |w: &[u32]| crate::decode_program(w).unwrap()[0].name();
        assert_eq!((name(&x), name(&xyzw)), (Some("buffer_load_format_x"), Some("buffer_load_format_xyzw")));
        let made = |words: &[u32]| {
            let words = of(&[words, &[0xbf810000]]);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 4, 28);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 4;
            spec.resources = plan.resources.iter().map(|x| ResSpec::Buffer { format: if x.runtime { FORMAT_RT } else { 0 }, dst_sel: 0 }).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            (format_reads(&out.spirv), out.spirv.len())
        };
        let (one, four) = (table_loads(&of(&[&start, &x]), 0), table_loads(&of(&[&start, &xyzw]), 0));
        assert_eq!(one, four, "lookups of a load of one component and of four");
        let (x1, single, shared, apart) = (made(&of(&[&start, &x])), made(&of(&[&start, &xyzw])), made(&of(&[&start, &xyzw, &again])), made(&of(&[&start, &xyzw, &start, &again])));
        println!("SPIR-V words: x {}, xyzw {}, xyzw twice by one V# {}, by a V# loaded again {}", x1.1, single.1, shared.1, apart.1);
        assert_eq!((single.0, shared.0, apart.0), (1, 1, 2), "formats read");
        assert!(shared.1 < apart.1);
    }

    /// A format read inside a lane guard is no value after it: the next access through the same V#
    /// reads it again, where the same program without guards reads it once.
    #[test]
    fn a_format_read_in_a_lane_guard_is_read_again_after_it() {
        use crate::asm::{Asm, Mods, Src::*};
        let mut a = Asm::new();
        a.raw(&[0x936aff2b, 0xc4, 0xf428080e, 0xd4000000]); // s[32:35] from an array of V#s
        a.vopc("v_cmp_gt_u32", I(7), 0);
        // (A lane mask read as a value: the waves keep whole masks, and guards hold loads too.)
        a.vop3("v_bcnt_u32_b32", 6, &[Code(crate::OP_VCC_LO), I(0)], Mods::default());
        a.sop1("s_and_saveexec_b64", 40, Code(crate::OP_VCC_LO));
        let skip = a.words().len();
        a.sopp("s_cbranch_execz", 0);
        a.mubuf("buffer_load_format_xyzw", 1, 0, 32, I(0), 0, false, true);
        a.vop2("v_add_u32", 1, V(1), 2);
        a.vop2("v_add_u32", 3, V(3), 4);
        a.vop2("v_add_u32", 1, V(1), 3);
        a.vop1("v_readfirstlane_b32", 42, V(1)); // ends the guard's run
        a.mubuf("buffer_load_format_x", 5, 0, 32, I(0), 0, false, true);
        a.vop1("v_readfirstlane_b32", 43, V(5));
        let end = a.words().len();
        a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(40));
        a.end();
        let mut words = a.words();
        words[skip] |= (end - skip - 1) as u32;
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 28);
        let reads = |guards: bool| {
            let mut spec = cs_spec([128, 1, 1]);
            spec.user_sgprs = 4;
            spec.wave_sg64 = true;
            spec.lane_guards = guards;
            spec.resources = plan.resources.iter().map(|x| ResSpec::Buffer { format: if x.runtime { FORMAT_RT } else { 0 }, dst_sel: 0 }).collect();
            NATIVE_WAVES_HERE.with(|c| c.set(Some(true)));
            let out = translate(&code, &plan, &spec);
            NATIVE_WAVES_HERE.with(|c| c.set(None));
            let out = out.unwrap();
            assert!(out.sg_waves, "{:?}", out.warnings);
            // (A value used where its block does not dominate is an error here.)
            spirv_val(&out.spirv).unwrap();
            format_reads(&out.spirv)
        };
        assert_eq!((reads(false), reads(true)), (1, 2), "formats read without guards, with them");
    }

    /// Whatever writes a V#'s word 3 between two formatted accesses ends what they share
    /// (`mem::format_runs`); a write beside it does not.
    #[test]
    fn a_write_of_word_3_ends_a_shared_format() {
        use crate::asm::{Asm, Mods, Src::*};
        let vcc = crate::OP_VCC_LO;
        // (The V# in s[32:35]; `at` 104: its word 3 is VCC's high half.)
        let shared = |at: u16, between: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            a.mubuf("buffer_load_format_xyzw", 1, 0, at, I(0), 0, false, true);
            let first = a.words().len() as u32 * 4;
            between(&mut a);
            let second = a.words().len() as u32 * 4;
            a.mubuf("buffer_load_format_x", 5, 0, at, I(0), 0, false, true);
            a.end();
            let code = crate::decode_program(&a.words()).unwrap();
            assert!(second > first, "nothing between the loads");
            let made: Vec<_> = code.iter().filter(|i| i.pc >= first && i.pc < second).map(|i| i.name().unwrap_or("?").to_string()).collect();
            let runs = mem::format_runs(code.iter());
            (runs[&0].0 == runs[&second].0, made)
        };
        // s_load_dword (op 0) to _x16 (4) and s_buffer_load_dword (8) to _x16 (12), base s[0:3], offset 0.
        let smem = |op: u32, sdst: u32| [0xF400_0000 | op << 18 | sdst << 6, 0xFA00_0000];
        type Between = Box<dyn Fn(&mut Asm)>;
        let mut ends: Vec<(&str, u16, Between)> = Vec::new();
        for (name, op, sdst) in [
            ("s_load_dword", 0, 35), ("s_load_dwordx2", 1, 34), ("s_load_dwordx4", 2, 32), ("s_load_dwordx8", 3, 28), ("s_load_dwordx16", 4, 20),
            ("s_buffer_load_dword", 8, 35), ("s_buffer_load_dwordx2", 9, 34), ("s_buffer_load_dwordx4", 10, 32), ("s_buffer_load_dwordx8", 11, 28), ("s_buffer_load_dwordx16", 12, 20),
        ] {
            ends.push((name, 32, Box::new(move |a| a.raw(&smem(op, sdst)))));
        }
        for name in ["s_mov_b64", "s_and_saveexec_b64", "s_or_saveexec_b64", "s_bitreplicate_b64_b32"] {
            ends.push((name, 32, Box::new(move |a| a.sop1(name, 34, S(0)))));
        }
        ends.push(("s_mov_b32", 32, Box::new(|a| a.sop1("s_mov_b32", 35, S(0)))));
        ends.push(("s_and_b64", 32, Box::new(|a| a.sop2("s_and_b64", 34, S(0), S(2)))));
        ends.push(("s_bfm_b64", 32, Box::new(|a| a.sop2("s_bfm_b64", 34, S(0), S(2)))));
        ends.push(("s_movk_i32", 32, Box::new(|a| a.sopk("s_movk_i32", 35, 1))));
        ends.push(("v_readfirstlane_b32", 32, Box::new(|a| a.vop1("v_readfirstlane_b32", 35, V(0)))));
        ends.push(("v_readlane_b32", 32, Box::new(|a| a.vop3("v_readlane_b32", 35, &[V(0), I(0)], Mods::default()))));
        ends.push(("v_cmp_eq_u32", 32, Box::new(|a| a.vop3("v_cmp_eq_u32", 34, &[V(0), V(1)], Mods::default()))));
        ends.push(("v_cmp_eq_u32", 104, Box::new(|a| a.vopc("v_cmp_eq_u32", V(0), 1))));
        ends.push(("s_and_saveexec_b64", 104, Box::new(move |a| a.sop1("s_and_saveexec_b64", vcc, S(0)))));
        ends.push(("s_load_dwordx2", 104, Box::new(move |a| a.raw(&smem(1, vcc as u32)))));
        for (name, at, f) in &ends {
            let (same, made) = shared(*at, f);
            assert_eq!(made.iter().map(|m| m.trim_end_matches("_e64")).collect::<Vec<_>>(), [*name]);
            assert!(!same, "{name} writes word 3 of s[{at}:{}], and the format is kept", at + 3);
        }
        let keep: [(&str, Between); 3] = [
            ("s_mov_b32", Box::new(|a| a.sop1("s_mov_b32", 34, S(0)))),
            ("s_load_dwordx4", Box::new(move |a| a.raw(&smem(2, 36)))),
            ("v_add_u32", Box::new(|a| a.vop2("v_add_u32", 35, V(0), 1))),
        ];
        for (name, f) in &keep {
            let (same, _) = shared(32, f);
            assert!(same, "{name} writes no word 3, and the format is made again");
        }
    }

    /// `DS_BUF_RUNS=1`: the loads through one V# of the program's registers, by one index, look
    /// their pages up once, and none looks up the V#'s base.
    #[test]
    fn buffer_loads_through_one_runtime_vsharp_share_a_lookup() {
        // (The program of `buffers_from_descriptor_arrays_are_read_at_run_time`, and with
        // buffer_load_dwordx4 v4, v0, s[32:35], 0 offset:16 idxen as a third load.)
        let two = vec![0x936aff2b, 0xc4, 0xf428080e, 0xd4000000, 0xe0042000, 0x80080100, 0xe0302000, 0x80080300];
        let three: Vec<u32> = two.iter().copied().chain([0xe0382010, 0x80080400]).collect();
        assert_eq!(crate::decode_program(&three).unwrap().last().unwrap().name(), Some("buffer_load_dwordx4"));
        let (two0, two1, three0, three1) = (table_loads(&two, 0), table_loads(&two, 1), table_loads(&three, 0), table_loads(&three, 1));
        let all = format!("two loads {two0} without, {two1} with; three {three0} without, {three1} with");
        assert!(two1 < two0, "{all}");
        assert_eq!(three1, two1, "a third load adds no lookup: {all}");
        assert!(three0 > two0, "{all}");
    }

    /// `DS_BUF_RUNS=2`: two scalar loads through a V# of the program's registers share their
    /// lookup too.
    #[test]
    fn scalar_loads_through_one_runtime_vsharp_share_a_lookup() {
        // (The program of `runtime_vsharp_scalar_loads_go_through_the_page_table`, and
        // s_buffer_load_dword s10, s[4:7], 0x18 after its load.)
        let words = [0x7e080500, 0x7e0a0501, 0xbe8603ff, 0x00000100, 0xbe8703ff, 0x00016204, 0xf4240202, 0xfa000010, 0xf4200282, 0xfa000018, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[4..6], ["s_buffer_load_dwordx2", "s_buffer_load_dword"], "{names:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let loads = |on: u32| {
            mem::BUF_RUNS_TEST.with(|c| c.set(Some(on)));
            let out = translate(&code, &plan, &cs_spec([64, 1, 1]));
            mem::BUF_RUNS_TEST.with(|c| c.set(None));
            let out = out.unwrap();
            assert!(out.guest_reads && out.warnings.is_empty(), "with {on}: {:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let u64t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).and_then(|i| i.result_id);
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.result_type == u64t).count()
        };
        let (off, on) = (loads(0), loads(2));
        assert!(on < off, "{on} with, {off} without");
    }

    /// An image table that is written: storage images, those a list of records names, each store
    /// made only where its offset is one of the list's.
    #[test]
    fn written_tables_store_to_listed_entries_only() {
        // buffer_load_dword v8, v14, s[0:3], 0 offset:8 idxen; v_readfirstlane_b32 s12, v8; s_lshl_b32 s12, s12, 5;
        // s_buffer_load_dwordx8 s[20:27], s[4:7], s12; image_load (or image_store) v30, [v38], s[20:27]; s_endpgm
        let module = |image: u32| {
            let words = [0xe030_2008, 0x8000_080e, 0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, image, 0x0005_1e26, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::ImageTable => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false, order: 0 },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let stored = out.bindings.iter().any(|b| matches!(b.kind, BindingKind::StorageImageArray(_)));
            let sampled = out.bindings.iter().any(|b| matches!(b.kind, BindingKind::ImageArray(_)));
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let count = |op| m.all_inst_iter().filter(|i| i.class.opcode == op).count();
            (stored, sampled, count(spirv::Op::ImageWrite), count(spirv::Op::IEqual))
        };
        let (load, store) = (module(0xf000_0708), module(0xf020_0708));
        assert_eq!((load.0, load.1, load.2), (false, true, 0));
        assert_eq!((store.0, store.1, store.2), (true, false, 1));
        assert!(store.3 > load.3, "the store's offset is compared with the list: {load:?} {store:?}");
    }

    /// A texel load from a table of cubes reads the same entries as 2D arrays (`CubeFacesArray`,
    /// indexed as the table is): it failed before (GTA 6's ray program 0x1073bd6800 while driving).
    #[test]
    fn cube_texel_loads_from_a_table() {
        // v_readfirstlane_b32 s12, v8; s_lshl_b32 s12, s12, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s12;
        // image_load v30, [v38], s[20:27] dim:CUBE; s_endpgm
        let words = [0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0718, 0x0005_1e26, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::ImageTable => ResSpec::Image { dim: ImageDim::Cube, class: NumClass::Float, depth: false, order: 0 },
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(out.bindings.iter().filter(|b| matches!(b.kind, BindingKind::CubeFacesArray(_))).count(), 1);
        assert_eq!(out.bindings.iter().filter(|b| matches!(b.kind, BindingKind::ImageArray(_))).count(), 1);
        spirv_val(&out.spirv).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        assert_eq!(m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ImageFetch).count(), 1);
    }

    #[test]
    fn resident_tables_use_the_shared_heap_before_any_miss() {
        let words = [0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|r| match r.kind {
            ResKind::ImageTable => ResSpec::ResidentImage { dim: ImageDim::D2, class: NumClass::Float },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect();
        let shared = translate(&code, &plan, &spec).unwrap();
        assert_eq!(shared.runtime_heaps, 1 | (0b111 << (1 + runtime_heap_class(ImageDim::D2, NumClass::Float))));
        assert!(!shared.bindings.iter().any(|b| matches!(b.kind, BindingKind::ImageArray(_) | BindingKind::Missed)));
        assert!(uses_runtime_set(&shared.spirv));
        spirv_val(&shared.spirv).unwrap();
        let mut old = spec.clone();
        old.resources[r] = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 };
        let hash = |s: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        assert_ne!(hash(&spec), hash(&old));
        let mut cube = spec.clone();
        cube.resources[r] = ResSpec::ResidentImage { dim: ImageDim::Cube, class: NumClass::Float };
        assert!(translate(&code, &plan, &cube).is_err());
        spec.learn = Learn::Tables(0);
        assert!(translate(&code, &plan, &spec).is_err());
        let mut written = plan.clone();
        written.resources[r].written = true;
        spec.learn = Learn::No;
        assert!(translate(&code, &written, &spec).is_err());
    }

    /// Under `Spec::learn` a table without a list compares the offset with the learned ones and
    /// notes one it does not find; without it, nothing changes.
    #[test]
    fn tables_learn_the_entries_they_miss() {
        // v_readfirstlane_b32 s12, v8; s_lshl_b32 s12, s12, 5; s_buffer_load_dwordx8 s[20:27], s[4:7], s12;
        // image_load v30, [v38], s[20:27]; s_endpgm
        let words = [0x7e18_0508, 0x8f0c_850c, 0xf42c_0502, 0x1800_0000, 0xf000_0708, 0x0005_1e26, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let end = sgpr_data_dwords(&plan);
        assert_eq!(learn_info_offset(&plan, r, Learn::Tables(0)), Some(end));
        assert_eq!((learn_dwords(&plan, Learn::Tables(0)), learn_dwords(&plan, Learn::No)), (IMAGE_TABLE_LEN + 1, 0));
        // Grown: a longer list, then the number, then the entries' LOD information.
        let long = Learn::Tables(1);
        assert_eq!((long.len(), learn_info_offset(&plan, r, long), table_lod_offset(&plan, r, long)), (256, Some(end), end + 257));
        assert_eq!((learn_dwords(&plan, long), table_len(&plan, r, long), table_len(&plan, r, Learn::No)), (513, 256, 64));
        assert_eq!(table_lod_offset(&plan, r, Learn::Tables(0)), lod_info_offset(&plan));
        // buffer_load_dword v8, v14, s[0:3], 8 idxen before: records name the entry.
        let picked = [&[0xe030_2008, 0x8000_080e][..], &words].concat();
        let module = |words: &[u32], learn: Learn| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.learn = learn;
            let of = |k: &ResKind| if *k == ResKind::ImageTable { ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 } } else { ResSpec::Buffer { format: 0, dst_sel: 0 } };
            spec.resources = plan.resources.iter().map(|r| of(&r.kind)).collect();
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let count = |op| m.all_inst_iter().filter(|i| i.class.opcode == op).count();
            assert_eq!(out.bindings.iter().find(|b| matches!(b.kind, BindingKind::ImageArray(_))).unwrap().count, table_len(&plan, plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap(), learn));
            (out.bindings.iter().any(|b| b.kind == BindingKind::Missed), count(spirv::Op::AtomicIAdd))
        };
        assert_eq!(module(&words, Learn::No), (false, 0));
        assert_eq!(module(&words, Learn::Tables(0)), (true, 1));
        assert_eq!(module(&words, Learn::Tables(2)), (true, 1));
        assert_eq!(module(&picked, Learn::Tables(0)), (false, 0));
        assert_eq!(module(&picked, Learn::Pools(0)), (true, 1));
    }

    /// `RDNA_TRY_DIR=<dir>` (development): every compute program `*.bin` there analysed with
    /// `RDNA_TRY_USER` user SGPRs (default 16) and translated with default resource specs; the
    /// modules written beside them as `.spv` (for spirv-val), the failures listed.
    #[test]
    fn try_saved_compute_programs() {
        let Ok(dir) = std::env::var("RDNA_TRY_DIR") else { return };
        let users: u16 = std::env::var("RDNA_TRY_USER").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let mut bad = Vec::new();
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = f.path();
            if path.extension().and_then(|x| x.to_str()) != Some("bin") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(code) = crate::decode_program(&words) else { bad.push(format!("{}: decode", path.display())); continue };
            let plan = crate::analysis::analyze(&code, users, 0);
            if !plan.errors.is_empty() {
                bad.push(format!("{}: plan {:?}", path.display(), plan.errors));
                continue;
            }
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = users;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image | ResKind::ImageTable => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 },
                    ResKind::Sampler => ResSpec::Sampler,
                    ResKind::Global => ResSpec::Global,
                    _ if r.runtime => ResSpec::Buffer { format: FORMAT_RT, dst_sel: 0 },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0xFAC },
                })
                .collect();
            match translate(&code, &plan, &spec) {
                Ok(out) => {
                    let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(path.with_extension("spv"), bytes).unwrap();
                    eprintln!("{}: ok, guest reads {}, {} warnings {:?}", path.display(), out.guest_reads, out.warnings.len(), out.warnings.iter().take(3).collect::<Vec<_>>());
                }
                Err(e) => bad.push(format!("{}: translate {e}", path.display())),
            }
        }
        for b in &bad {
            eprintln!("FAILED {b}");
        }
    }

    /// (Diagnosis: `MESH_BIN=<program .bin>` `MESH_USERS=<user SGPRs>` [`MESH_RSRC2=<hex>`]
    /// [`MESH_SPV=<out>`]: the program translated as a wave64 mesh stage, as the runtime does where
    /// the device gives subgroups of 64; its mode and warnings printed.)
    #[test]
    #[ignore]
    fn translate_a_dumped_mesh_stage() {
        let Ok(bin) = std::env::var("MESH_BIN") else { return };
        let bytes = std::fs::read(bin).unwrap();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut code = crate::decode_program(&words).unwrap();
        // (`MESH_BACK=<back half's .bin>`: joined 0x400 past the front half's start, as the runtime does.)
        let back = std::env::var("MESH_BACK").ok().map(|b| std::fs::read(b).unwrap());
        if let Some(b) = &back {
            let words: Vec<u32> = b.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let b = crate::decode_program(&words).unwrap();
            code = crate::pcflow::link_decoded(crate::pcflow::front_half(&code), &[(0x400, &b[..])]).unwrap();
            crate::pcflow::branch_to_back_half(&mut code, 0x400);
        }
        let users: u16 = std::env::var("MESH_USERS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let rsrc2 = std::env::var("MESH_RSRC2").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        let plan = crate::analysis::analyze(&code, users, 8);
        let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = users;
        spec.user_base = 8;
        spec.ngg_mesh = true;
        spec.wave64 = true;
        spec.cs_rsrc2 = mesh::ngg_rsrc2(rsrc2);
        if back.is_some() {
            spec.fused_back = 0x400;
            spec.cs_rsrc2 = mesh::ngg_lds_rsrc2(rsrc2, &code);
        }
        // (`MESH_RES`: the stored group's resource tokens, `b<format>/<dst_sel>`, `i<dim>/<class>/<depth>`, `s`.)
        if let Ok(r) = std::env::var("MESH_RES") {
            let dims = [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::Cube, ImageDim::D1Array, ImageDim::D2Array, ImageDim::D2Msaa, ImageDim::D2MsaaArray, ImageDim::CubeArray, ImageDim::D3OrD2];
            let classes = [NumClass::Float, NumClass::Sint, NumClass::Uint];
            spec.resources = r
                .split_whitespace()
                .filter_map(|w| {
                    let n = |x: &str| x.split('/').map(|v| v.parse::<u32>().unwrap()).collect::<Vec<u32>>();
                    match w.chars().next()? {
                        's' => Some(ResSpec::Sampler),
                        'g' => Some(ResSpec::Global),
                        'b' => {
                            let v = n(&w[1..]);
                            Some(ResSpec::Buffer { format: v[0] as u8, dst_sel: v[1] as u16 })
                        }
                        'i' => {
                            let v = n(&w[1..]);
                            Some(ResSpec::Image { dim: dims[v[0] as usize], class: classes[v[1] as usize], depth: v[2] == 1, order: 0 })
                        }
                        _ => None,
                    }
                })
                .collect();
        }
        for (sg64, pair) in [(false, false), (true, false), (false, true)] {
            spec.wave_sg64 = sg64;
            spec.pair_waves = pair;
            eprintln!("subgroups of 64 {sg64}, pairs {pair}:");
            let out = translate(&code, &plan, &spec).unwrap();
            println!("wave_sg64 {sg64}: lockstep {} wave masks {} sg_waves {} asks 64 {} warnings {:?}", out.lockstep, out.wave_masks, out.sg_waves, asks_wave_subgroups(&out.spirv), out.warnings);
            if sg64 {
                if let Ok(f) = std::env::var("MESH_SPV") {
                    std::fs::write(f, out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                }
            }
        }
    }

    /// Programs translated on this thread with the bases pushed as `b` (`set_base_push`).
    fn with_base_push<R>(b: Option<BasePush>, f: impl FnOnce() -> R) -> R {
        TEST_BASE_PUSH.with(|c| c.set(Some(b)));
        let r = f();
        TEST_BASE_PUSH.with(|c| c.set(None));
        r
    }

    /// The (u32 member offsets) of each push-constant block's struct, by OpMemberDecorate Offset.
    fn push_offsets(words: &[u32]) -> Vec<Vec<u32>> {
        let m = rspirv::dr::load_words(words).unwrap();
        let structs: Vec<u32> = m
            .types_global_values
            .iter()
            .filter(|v| v.class.opcode == spirv::Op::Variable && v.operands[0] == Operand::StorageClass(StorageClass::PushConstant))
            .map(|v| {
                let ptr = v.result_type.unwrap();
                m.types_global_values.iter().find(|p| p.result_id == Some(ptr)).unwrap().operands[1].unwrap_id_ref()
            })
            .collect();
        structs
            .iter()
            .map(|&st| {
                let mut o: Vec<(u32, u32)> = m
                    .annotations
                    .iter()
                    .filter(|a| a.class.opcode == spirv::Op::MemberDecorate && a.operands[0] == Operand::IdRef(st) && a.operands[2] == Operand::Decoration(Decoration::Offset))
                    .map(|a| (a.operands[1].unwrap_literal_bit32(), a.operands[3].unwrap_literal_bit32()))
                    .collect();
                o.sort();
                o.into_iter().map(|x| x.1).collect()
            })
            .collect()
    }

    /// Pushed bases (`set_base_push`): a program that goes through the page table takes the
    /// one address from one push block at byte 32 and is valid; translated twice it gives
    /// the same words and key, which differ from the header-reading program's; a long program on
    /// RADV keeps its header reads and has no such block, a key of its own.
    #[test]
    fn pushed_bases_make_one_block_and_their_own_key() {
        let words = [
            0xdc308010, 0x027d0000, 0xdc708000, 0x007d0200, 0xdc208000, 0x037d0000, 0xdcc98000, 0x047d0200, 0x7e080500, 0x7e0a0501, 0xf4000182, 0xfa000008, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = cs_spec([64, 1, 1]);
        let key = |s: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let (plain, plain_key) = with_base_push(None, || (translate(&code, &plan, &spec).unwrap(), key(&spec)));
        let push = Some(BasePush { long_from_header: false });
        let (a, ka) = with_base_push(push, || (translate(&code, &plan, &spec).unwrap(), key(&spec)));
        let (b, kb) = with_base_push(push, || (translate(&code, &plan, &spec).unwrap(), key(&spec)));
        spirv_val(&a.spirv).unwrap();
        assert_eq!(a.spirv, b.spirv);
        assert_eq!(ka, kb);
        assert_ne!(ka, plain_key);
        assert_ne!(a.spirv, plain.spirv);
        assert!(push_offsets(&plain.spirv).is_empty());
        assert_eq!(push_offsets(&a.spirv), [vec![BASE_PUSH_OFFSET]]);
        assert_eq!(BASE_PUSH_OFFSET + BASE_PUSH_BYTES, PUSH_BYTES_WITH_BASES);
        // (A program with an SGPR data offset: the offset's word first, in the same block.)
        let mut sp = spec.clone();
        sp.sgpr_pc = Some(4);
        let c = with_base_push(push, || translate(&code, &plan, &sp)).unwrap();
        spirv_val(&c.spirv).unwrap();
        assert_eq!(push_offsets(&c.spirv), [vec![4, BASE_PUSH_OFFSET]]);
        // The long programs' way is in the key.
        let radv = Some(BasePush { long_from_header: true });
        assert_ne!(with_base_push(radv, || key(&spec)), ka);
    }

    /// With the one base handed in, all a program reaches lies at fixed distances from it: the
    /// distances of the zero page and the table stand in it as constants, and it reads neither the
    /// mirror's address behind the table's entries nor an address from its data's header.
    #[test]
    fn a_program_reaches_the_whole_block_from_its_one_base() {
        // global_load_dword v2, v[0:1], off offset:16; s_endpgm
        let code = crate::decode_program(&[0xdc308010, 0x027d0000, 0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = cs_spec([64, 1, 1]);
        assert!(mirror_pages());
        let consts = |out: &Output| -> std::collections::HashSet<u64> {
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Constant).filter_map(|i| if let Operand::LiteralBit64(x) = i.operands[0] { Some(x) } else { None }).collect()
        };
        let handed = consts(&with_base_push(Some(BasePush { long_from_header: false }), || translate(&code, &plan, &spec)).unwrap());
        assert!(handed.contains(&block_zero()) && handed.contains(&block_table()) && !handed.contains(&PT_MIRROR));
        let header = consts(&with_base_push(None, || translate(&code, &plan, &spec)).unwrap());
        assert!(header.contains(&PT_MIRROR) && !header.contains(&block_table()));
    }

    /// The small block holds the two areas one behind the other, every byte at a place of its own and
    /// back again; what lies between them, before the first or past the second is in no place. The
    /// size is in the key, and a program of the small block works places out as `mirror_offset` does.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn the_small_block_holds_both_areas_and_nothing_between() {
        let packed = |on: bool, f: &mut dyn FnMut()| {
            TEST_BLOCK_PACKED.with(|c| c.set(Some(on)));
            f();
            TEST_BLOCK_PACKED.with(|c| c.set(None));
        };
        let gib = |g: u64| (g << 30).wrapping_sub(PT_BASE);
        packed(false, &mut || {
            assert_eq!(block_zero(), 84 << 30);
            assert_eq!((mirror_offset(gib(40)), mirror_offset(gib(96)), mirror_offset(gib(11))), (Some(28 << 30), None, None));
        });
        packed(true, &mut || {
            assert_eq!((block_zero(), block_table()), (42 << 30, (42 << 30) + (2 << 20)));
            assert_eq!((mirror_offset(gib(12)), mirror_offset(gib(34) - 1)), (Some(0), Some((22 << 30) - 1)));
            assert_eq!((mirror_offset(gib(64)), mirror_offset(gib(84) - 1)), (Some(22 << 30), Some((42 << 30) - 1)));
            for out in [gib(34), gib(63), gib(64) - 1, gib(84), gib(96), gib(11), gib(0), u64::MAX] {
                assert_eq!(mirror_offset(out), None, "{out:#x}");
            }
            for off in (0..42u64 << 30).step_by((1 << 30) - 4096) {
                assert_eq!(mirror_offset(mirror_rel(off)), Some(off));
            }
        });
        // global_load_dword v2, v[0:1], off offset:16; s_endpgm
        let code = crate::decode_program(&[0xdc308010, 0x027d0000, 0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = cs_spec([64, 1, 1]);
        let mut seen = Vec::new();
        for on in [false, true] {
            packed(on, &mut || {
                with_base_push(Some(BasePush { long_from_header: false }), || {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    spec.hash(&mut h);
                    let out = translate(&code, &plan, &spec).unwrap();
                    spirv_val(&out.spirv).unwrap();
                    seen.push((h.finish(), out.spirv));
                })
            });
        }
        assert!(seen[0].0 != seen[1].0 && seen[0].1 != seen[1].1);
    }

    /// The ray function is a function of its own: with pushed bases it uses no value the program's
    /// function loaded, only its parameters and what it loads itself.
    #[test]
    fn the_ray_function_uses_no_pushed_base_of_the_programs_function() {
        // image_bvh_intersect_ray v[0:3], v[16:26], s[28:31]; s_endpgm
        let words = [0x3C << 26 | (0xE6 & 0x7F) << 18 | 1 << 12 | 0xF << 8 | 1, 7 << 16 | 16, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].name(), Some("image_bvh_intersect_ray"));
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(mirror_pages());
        for bvh_hw in [false, true] {
            let spec = Spec { bvh_hw, ..cs_spec([64, 1, 1]) };
            let out = with_base_push(Some(BasePush { long_from_header: false }), || translate(&code, &plan, &spec)).unwrap();
            assert_eq!(push_offsets(&out.spirv).len(), 1);
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            assert_eq!(m.functions.len(), 2);
            let ids = |f: &rspirv::dr::Function| f.all_inst_iter().filter_map(|i| i.result_id).collect::<std::collections::HashSet<_>>();
            for (one, other) in [(0, 1), (1, 0)] {
                let theirs = ids(&m.functions[other]);
                for i in m.functions[one].blocks.iter().flat_map(|b| &b.instructions).filter(|i| i.class.opcode != spirv::Op::FunctionCall) {
                    let foreign = i.operands.iter().filter_map(|o| o.id_ref_any()).find(|id| theirs.contains(id));
                    assert_eq!(foreign, None, "hw {bvh_hw}: function {one}: {i:?}");
                }
            }
            // (The device's ray instructions are unknown to spirv-val.)
            if !bvh_hw {
                spirv_val(&out.spirv).unwrap();
            }
        }
    }

    /// A mesh stage with pushed bases keeps one push block, its words at 8-31 and the
    /// block's address at 32-39, and stays valid.
    #[test]
    fn a_mesh_stage_takes_its_draw_words_and_the_bases_from_one_block() {
        // s_mov_b32 m0, 0x1003; s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done;
        // global_load_dword v2, v[0:1], off offset:16; s_endpgm
        let words = [0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0x0000_0000, 0xF80008CF, 0x0302_0100, 0xdc308010, 0x027d0000, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.ngg_mesh = true;
        let out = with_base_push(Some(BasePush { long_from_header: false }), || translate(&code, &plan, &spec)).unwrap();
        spirv_val(&out.spirv).unwrap();
        let n = mesh::NGG_PUSH_OFFSET;
        assert_eq!(push_offsets(&out.spirv), [vec![n, n + 4, n + 8, n + 12, n + 16, n + 20, BASE_PUSH_OFFSET]]);
    }

    /// A primitive shader that makes its own primitive becomes a valid mesh stage, which takes the
    /// draw's words from its push constants or from where the GPU wrote them
    /// (`mesh::NGG_WORDS_AT`).
    #[test]
    fn primitive_shader_becomes_a_mesh_stage() {
        // s_mov_b32 m0, 0x1003; s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done;
        // s_endpgm
        let words = [0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0x0000_0000, 0xF80008CF, 0x0302_0100, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        assert!(mesh::makes_primitives(&code));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.ngg_mesh = true;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
    }

    /// A fused pair (sceAgcFuseShaderHalves): the front half jumps to the back half's address in
    /// s[6:7] (a text program). With the back half linked at its offset
    /// (`pcflow::link_decoded`) and `Spec::fused_back`, the dispatcher has a case for it and the
    /// program makes its own primitives: a valid mesh stage.
    #[test]
    fn fused_halves_jump_into_the_back_half() {
        // Front: s_setpc_b64 s[6:7]; s_endpgm. Back (at +0x100): s_mov_b32 m0, 0x1003;
        // s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done; s_endpgm.
        let front = crate::decode_program(&[0xBE80_2006, 0xBF81_0000]).unwrap();
        assert_eq!(front[0].name(), Some("s_setpc_b64"));
        assert_eq!(front[0].ssrc0(), 6);
        assert!(!mesh::makes_primitives(&front));
        let back = crate::decode_program(&[0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0x0000_0000, 0xF80008CF, 0x0302_0100, 0xBF810000]).unwrap();
        let code = crate::pcflow::link_decoded(&front, &[(0x100, &back[..])]).unwrap();
        assert_eq!(code[2].pc, 0x100);
        assert!(mesh::makes_primitives(&code));
        let plan = crate::analysis::analyze(&code, 8, 8);
        let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.user_base = 8;
        spec.ngg_mesh = true;
        spec.fused_back = 0x100;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        assert!(out.warnings.iter().all(|w| !w.contains("outside the dispatcher")), "{:?}", out.warnings);
        // OpSwitch (251) with a case for the back half.
        let mut k = 5;
        let mut case = false;
        while k < out.spirv.len() {
            let (n, op) = ((out.spirv[k] >> 16) as usize, out.spirv[k] & 0xFFFF);
            if op == 251 {
                case |= out.spirv[k + 3..k + n].chunks(2).any(|c| c[0] == 0x100);
            }
            k += n.max(1);
        }
        assert!(case, "no dispatcher case for the back half");
        // The spec keeps the offset through its words.
        let w = spec.to_words();
        assert_eq!(Spec::from_words(&w).unwrap().fused_back, 0x100, "{w}");
    }

    /// A fused pair whose geometry stage chooses the layer (a colour table drawn slice by slice): the mesh stage
    /// writes it, one per primitive, and only where PA_CL_VS_OUT_CNTL says that it is one.
    #[test]
    fn a_geometry_stage_chooses_the_layer() {
        let front = crate::decode_program(&[0xBE80_2006, 0xBF81_0000]).unwrap();
        // s_mov_b32 m0, 0x1003; s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3;
        // exp pos1 off, off, v8, off done; s_endpgm
        let back = crate::decode_program(&[0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0, 0xF80000CF, 0x0302_0100, 0xF80008D4, 0x0008_0000, 0xBF810000]).unwrap();
        let code = crate::pcflow::link_decoded(&front, &[(0x100, &back[..])]).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 8);
        // Members decorated as the built-in Layer (9), with PerPrimitiveEXT (5271) beside it.
        let layers = |cntl: u32| {
            let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.user_base = 8;
            spec.ngg_mesh = true;
            spec.fused_back = 0x100;
            spec.pos_xform = layer_bits(cntl);
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let (mut k, mut layer, mut per_prim) = (5, 0, 0);
            while k < out.spirv.len() {
                let (n, op) = ((out.spirv[k] >> 16) as usize, out.spirv[k] & 0xFFFF);
                let w = &out.spirv[k..k + n];
                layer += (op == 72 && w[3] == 11 && w[4] == 9) as u32;
                per_prim += (op == 72 && w[2] == 1 && w[3] == 5271) as u32;
                k += n;
            }
            (layer, per_prim)
        };
        assert_eq!(layers(1 << 18 | 1 << 21), (1, 1));
        assert_eq!(layers(1 << 18), (0, 0), "chosen but not exported");
        assert_eq!(layers(1 << 21 | 1 << 16), (0, 0), "a point size");
    }

    /// The ancillary input carries the layer where it is marked, and only there.
    #[test]
    fn a_pixel_stage_reads_its_layer() {
        // v_lshrrev_b32 v0, 16, v2; exp mrt0 v0, v0, v0, v0 done vm; s_endpgm (v0, v1: i, j)
        let code = crate::decode_program(&[0x2C00_0490, 0xF800_180F, 0, 0xBF81_0000]).unwrap();
        assert_eq!(code[0].name(), Some("v_lshrrev_b32"));
        let plan = crate::analysis::analyze(&code, 0, 0);
        let has_layer = |addr: u32| {
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Fragment;
            spec.ps_input_addr = addr;
            spec.mrt[0] = MrtSpec { export_format: 4, ..Default::default() };
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let (mut k, mut n) = (5, 0);
            while k < out.spirv.len() {
                let (len, op) = ((out.spirv[k] >> 16) as usize, out.spirv[k] & 0xFFFF);
                n += (op == 71 && out.spirv[k + 2] == 11 && out.spirv[k + 3] == 9) as u32;
                k += len;
            }
            n
        };
        assert_eq!((has_layer(0x2020 | PS_LAYER), has_layer(0x2020), has_layer(0x20 | PS_LAYER)), (1, 0, 0));
    }

    /// The passes of a tessellated draw: the hull pass reads the draw's indices, the domain pass
    /// its patches' outer factors where it leaves out the discarded ones, four comparisons with
    /// zero for a quad and three for a triangle. A stage whose user SGPRs fill the window (30 for a
    /// hull stage, 32 for a domain stage) takes its parameters appended to its data, the same.
    #[test]
    fn tessellation_passes_translate() {
        use tess::{Tess, DOMAIN_QUAD, DOMAIN_TRI, MODE_DS, MODE_HS};
        let base = Tess { ppt: 4, in_cp: 4, out_cp: 1, domain: DOMAIN_QUAD, slot_log2: 15, tf_bytes: 24, param_sgpr: 12, ..Default::default() };
        let run = |words: &[u32], stage: Stage, t: Tess| {
            let code = crate::decode_program(words).unwrap();
            // (Appended parameters: the stage's own user SGPRs only, here all of them.)
            let users = if t.appended { if stage == Stage::Vertex { 32 } else { 30 } } else { (t.param_sgpr - 8 + t.params()) as u16 };
            let plan = crate::analysis::analyze(&code, users, 8);
            let mut spec = cs_spec([if stage == Stage::Vertex { 1 } else { t.threads(64) }, 1, 1]);
            spec.stage = stage;
            spec.wave64 = true;
            spec.user_sgprs = users;
            spec.user_base = 8;
            spec.tess = t.pack();
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let (mut k, mut above_zero) = (5, 0);
            while k < out.spirv.len() {
                // OpFOrdGreaterThan
                above_zero += (out.spirv[k] & 0xFFFF == 186) as u32;
                k += (out.spirv[k] >> 16) as usize;
            }
            above_zero
        };
        // exp pos0 v5, v6, v5, v6 done; s_endpgm
        let domain = [0xF800_08CF, 0x0605_0605, 0xBF81_0000];
        let ds = Tess { mode: MODE_DS, ..base };
        assert_eq!(run(&domain, Stage::Vertex, ds), 0);
        assert_eq!(run(&domain, Stage::Vertex, Tess { cull: true, ..ds }), 4);
        assert_eq!(run(&domain, Stage::Vertex, Tess { cull: true, domain: DOMAIN_TRI, tf_bytes: 16, ..ds }), 3);
        for index_size in [0, 2, 4] {
            run(&[0xBF81_0000], Stage::Compute, Tess { mode: MODE_HS, index_size, ..base });
            run(&[0xBF81_0000], Stage::Compute, Tess { mode: MODE_HS, index_size, instanced: true, ..base });
        }
        // Several instances: the factors read stay the same.
        assert_eq!(run(&domain, Stage::Vertex, Tess { instanced: true, ..ds }), 0);
        assert_eq!(run(&domain, Stage::Vertex, Tess { cull: true, instanced: true, ..ds }), 4);
        // A grid of cells at the hull stage's factors.
        assert_eq!(run(&domain, Stage::Vertex, Tess { cull: true, instanced: true, level: 9, ..ds }), 4);
        // User SGPRs filling the window: the parameters appended to the data.
        let full = Tess { appended: true, param_sgpr: 0, ..base };
        let ds_full = Tess { mode: MODE_DS, ..full };
        assert_eq!(run(&domain, Stage::Vertex, ds_full), 0);
        assert_eq!(run(&domain, Stage::Vertex, Tess { cull: true, instanced: true, ..ds_full }), 4);
        for index_size in [0, 2, 4] {
            run(&[0xBF81_0000], Stage::Compute, Tess { mode: MODE_HS, index_size, instanced: true, ..full });
        }
        let t = Tess { mode: MODE_HS, instanced: true, ..full };
        assert_eq!(Tess::unpack(t.pack()), Some(t));
        assert_eq!(t.per_instance_param(), Some(tess::HS_PARAMS));
    }

    #[test]
    fn mesh_input_primitives() {
        use mesh::ngg_prims;
        assert_eq!([0, 1, 2, 3, 4, 5].map(|n| ngg_prims(n, 3, true)), [0, 0, 0, 1, 2, 3]);
        assert_eq!([0, 2, 3, 5, 6].map(|n| ngg_prims(n, 3, false)), [0, 0, 1, 1, 2]);
        assert_eq!((ngg_prims(7, 1, false), ngg_prims(7, 2, false)), (7, 3));
    }

    /// A fused pair's mesh stage whose program counts lanes with a ballot (a geometry half sizing its output,
    /// a text program) runs in real waves where its subgroups are waves of 64 (`Spec::wave_sg64`): the
    /// translation asks for them, so the count is the wave's and not 1 per thread.
    #[test]
    fn a_mesh_stage_counting_lanes_runs_in_real_waves() {
        // v_cmp_lg_u32 vcc, 0, v0; s_bcnt1_i32_b64 s4, vcc; s_mov_b32 m0, 0x1003;
        // s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done; s_endpgm
        let words = [0x7D8A_0080, 0xBE84_106A, 0xBEFC03FF, 0x0000_1003, 0xBF900009, 0xF8000941, 0x0000_0000, 0xF80008CF, 0x0302_0100, 0xBF810000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(&names[..2], ["v_cmp_lg_u32", "s_bcnt1_i32_b64"], "{names:?}");
        let plan = crate::analysis::analyze(&code, 8, 8);
        let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.user_base = 8;
        spec.ngg_mesh = true;
        spec.wave64 = true;
        spec.fused_back = 0x100;
        spec.wave_sg64 = true;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        assert!(asks_wave_subgroups(&out.spirv), "real waves: subgroups of 64 asked for");
        // Without subgroups of 64: as before.
        spec.wave_sg64 = false;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(!out.pair_waves && !asks_wave_subgroups(&out.spirv));
        // As pairs of subgroups of 32 where the device has those (Metal).
        spec.pair_waves = true;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        assert!(out.pair_waves && !asks_wave_subgroups(&out.spirv));
        spec.pair_waves = false;
        // A mesh stage that is no joined pair and counts its lanes: the same.
        spec.fused_back = 0;
        assert!(mesh::counts_lanes(&code, true));
        spec.pair_waves = true;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        assert!(out.pair_waves && !asks_wave_subgroups(&out.spirv));
        spec.pair_waves = false;
        spec.wave_sg64 = true;
        let out = translate(&code, &plan, &spec).unwrap();
        spirv_val(&out.spirv).unwrap();
        assert!(asks_wave_subgroups(&out.spirv));
        // One that counts none keeps its mode where subgroups of 64 are given.
        let code = crate::decode_program(&words[2..]).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 8);
        assert!(!mesh::counts_lanes(&code, true));
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(!asks_wave_subgroups(&out.spirv));
    }

    /// A domain program with its geometry stage as a mesh stage (`tess`, `Spec::ngg_mesh`): it has
    /// LDS, its patch's numbers reach it, and without the mesh stage the LDS is missing.
    #[test]
    fn a_domain_pass_with_a_geometry_stage_is_a_mesh_stage() {
        use tess::{Tess, DOMAIN_QUAD, DOMAIN_TRI, MODE_DS};
        // v_mov_b32 v0, 0; ds_write_b32 v0, v5; ds_read_b32 v1, v0; s_mov_b32 m0, 0x1003;
        // s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done; s_endpgm
        let words = [0x7E00_0280, 0xD834_0000, 0x0000_0500, 0xD8D8_0000, 0x0100_0000, 0xBEFC_03FF, 0x0000_1003, 0xBF90_0009, 0xF800_0941, 0, 0xF800_08CF, 0x0302_0100, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 8);
        for (domain, level, cull) in [(DOMAIN_QUAD, 9, true), (DOMAIN_QUAD, 1, true), (DOMAIN_QUAD, 1, false), (DOMAIN_TRI, 1, true)] {
            for instanced in [false, true] {
                let t = Tess { mode: MODE_DS, ppt: 63, in_cp: 4, out_cp: 4, domain, index_size: 0, param_sgpr: 16, slot_log2: 15, tf_bytes: if domain == DOMAIN_TRI { 16 } else { 24 }, ccw: false, cull, instanced, level, appended: false };
                let mut spec = cs_spec([mesh::NGG_THREADS, 1, 1]);
                spec.stage = Stage::Vertex;
                spec.user_base = 8;
                spec.user_sgprs = 8 + t.params() as u16;
                spec.wave64 = true;
                spec.fused_back = 0x100;
                spec.tess = t.pack();
                spec.cs_rsrc2 = 16 << 15;
                spec.ngg_mesh = true;
                let out = translate(&code, &plan, &spec).unwrap();
                spirv_val(&out.spirv).unwrap();
                assert!(!out.warnings.iter().any(|w| w.contains("without LDS")), "{:?}", out.warnings);
                spec.ngg_mesh = false;
                let out = translate(&code, &plan, &spec).unwrap();
                assert!(out.warnings.iter().any(|w| w.contains("without LDS")), "a vertex stage has none");
            }
        }
    }

    /// GLOBAL with a 64-bit VGPR address (SADDR off) and an s_load from an address only known when
    /// the program runs: read and written through the guest page table (`Output::guest_reads`,
    /// device addresses declared), no warnings. `RDNA_GS_DUMP=<dir>` writes the module for
    /// spirv-val.
    #[test]
    fn guest_addresses_go_through_the_page_table() {
        // global_load_dword v2, v[0:1], off offset:16; global_store_dword v[0:1], v2, off;
        // global_load_ubyte v3, v[0:1], off; global_atomic_add v4, v[0:1], v2, off glc;
        // v_readfirstlane_b32 s4, v0; v_readfirstlane_b32 s5, v1; s_load_dword s6, s[4:5], 0x8;
        // s_endpgm
        let words = [
            0xdc308010, 0x027d0000, 0xdc708000, 0x007d0200, 0xdc208000, 0x037d0000, 0xdcc98000, 0x047d0200, 0x7e080500, 0x7e0a0501, 0xf4000182, 0xfa000008, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(&names[..4], ["global_load_dword", "global_store_dword", "global_load_ubyte", "global_atomic_add"], "{names:?}");
        assert_eq!(names[6], "s_load_dword", "{names:?}");
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(guest_access(&code, &plan));
        let spec = cs_spec([64, 1, 1]);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.guest_reads);
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        // OpCapability PhysicalStorageBufferAddresses (5347), OpConvertUToPtr (120).
        assert!(out.spirv.windows(2).any(|w| w[0] == (2 << 16 | 17) && w[1] == 5347));
        assert!(out.spirv.iter().any(|&w| w & 0xFFFF == 120));
        if let Ok(dir) = std::env::var("RDNA_GS_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/guest_global.spv"), bytes).unwrap();
        }
        // A program without such accesses keeps the logical addressing model.
        let plain = crate::decode_program(&[0x7e0002f2, 0xbf810000]).unwrap();
        assert!(!guest_access(&plain, &crate::analysis::analyze(&plain, 0, 0)));
    }

    /// The split index changes the shader/key, validates, and removes the known path's cross-word
    /// shift. It is on without a given set; a given one without its bit keeps the old path.
    #[test]
    fn pt_index32_is_on_unless_a_set_says_and_changes_the_translation_key() {
        use std::hash::{Hash, Hasher};
        let code = crate::decode_program(&[0xdc308010, 0x027d0000, 0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let make = |set| {
            let spec = Spec { tr_set: set, ..cs_spec([64, 1, 1]) };
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            (h.finish(), out.spirv)
        };
        assert!(pt_index32());
        with_tr_set(tr_set::PT_INDEX32, || assert!(pt_index32()));
        with_tr_set(tr_set::GIVEN, || assert!(!pt_index32()));
        with_tr_set(tr_set::GIVEN | tr_set::PT_INDEX32, || assert!(pt_index32()));
        assert!(pt_index32());
        let old = make(tr_set::GIVEN);
        let fast = make(tr_set::GIVEN | tr_set::PT_INDEX32);
        assert_ne!(old.0, fast.0);
        assert_ne!(old.1, fast.1);
        assert_eq!(fast, make(tr_set::GIVEN | tr_set::PT_INDEX32));
        let wide_page_shifts = |words: &[u32]| {
            let m = rspirv::dr::load_words(words).unwrap();
            let u64t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).unwrap().result_id;
            let twelve: Vec<_> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Constant && i.operands.first() == Some(&Operand::LiteralBit64(12))).filter_map(|i| i.result_id).collect();
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ShiftRightLogical && i.result_type == u64t && i.operands.get(1).is_some_and(|o| twelve.contains(&o.unwrap_id_ref()))).count()
        };
        assert!(wide_page_shifts(&fast.1) < wide_page_shifts(&old.1));
    }

    /// Subtracting high words has no borrow for either supported 4-GiB-aligned span. Check
    /// wrapped addresses, every page transition in selected words, and pseudorandom addresses.
    #[test]
    fn pt_index32_matches_both_platform_spans() {
        for (base, end) in [(0x70_0000_0000u64, 0x78_0000_0000u64), (0x3_0000_0000, 0x18_0000_0000)] {
            let check = |a: u64| {
                let rel = a.wrapping_sub(base);
                let hi = ((a >> 32) as u32).wrapping_sub((base >> 32) as u32);
                let inside = hi < ((end - base) >> 32) as u32;
                assert_eq!(inside, rel < end - base, "span {base:x}..{end:x}, {a:x}");
                if inside {
                    let at = (hi << 23) | ((a as u32 >> 12) << 3);
                    assert_eq!(at, ((rel >> 12) as u32) << 3, "{a:x}");
                }
            };
            for a in [0, 1, u64::MAX, base - 1, base, base + 4095, base + 4096, end - 4097, end - 4096, end - 1, end] { check(a); }
            for hi in [(base >> 32) - 1, base >> 32, (end >> 32) - 1, end >> 32] {
                for lo in (0..=u32::MAX as u64).step_by(4096) {
                    check((hi << 32) | lo);
                    check((hi << 32) | lo | 4095);
                }
            }
            let mut a = 0x9e37_79b9_7f4a_7c15u64;
            for _ in 0..10000 {
                a = a.wrapping_mul(6364136223846793005).wrapping_add(1);
                check(a);
            }
        }
    }

    /// A load of several dwords looks its address up once, and again only (in a branch of its own)
    /// where it runs onto the next page: the entries read do not grow with the dwords.
    #[test]
    fn wide_loads_look_their_address_up_once() {
        // v_readfirstlane_b32 s4, v0; v_readfirstlane_b32 s5, v1; then the load; s_endpgm
        let lookups = |load: [u32; 2], name: &str| {
            let words = [0x7e080500, 0x7e0a0501, load[0], load[1], 0xbf810000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[2].name(), Some(name));
            let plan = crate::analysis::analyze(&code, 0, 0);
            let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
            assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let u64t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).and_then(|i| i.result_id);
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.result_type == u64t).count()
        };
        // s_load_dword / x2 / x8 / x16 s8, s[4:5], 0
        let one = lookups([0xf4000202, 0xfa000000], "s_load_dword");
        let two = lookups([0xf4040202, 0xfa000000], "s_load_dwordx2");
        assert!(two > one, "the page after");
        assert_eq!(lookups([0xf40c0202, 0xfa000000], "s_load_dwordx8"), two);
        assert_eq!(lookups([0xf4100202, 0xfa000000], "s_load_dwordx16"), two);
        // global_load_dwordx4 v4, v[0:1], off
        assert_eq!(lookups([0xdc388000, 0x047d0000], "global_load_dwordx4"), two);
    }

    /// Every float instruction a driver might rewrite by rules for ordinary numbers says it may
    /// not: the arithmetic, and GLSL's Fma, NMin and NMax (a UE5 title's races went black).
    #[test]
    fn float_instructions_are_not_contracted() {
        // v_add_f32, v_mul_f32, v_max_f32 v4, v0, v1; v_fma_f32 v5, v0, v1, v2; v_med3_f32 v6, v0, v1, v2
        let words = [0x06080300, 0x10080300, 0x20080300, 0xd54b0005, 0x040a0300, 0xd5570006, 0x040a0300, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        spirv_val(&out.spirv).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let exact: std::collections::HashSet<_> = m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::NoContraction))).map(|i| i.operands[0].clone()).collect();
        let float = |i: &&rspirv::dr::Instruction| matches!(i.class.opcode, spirv::Op::FAdd | spirv::Op::FMul | spirv::Op::FmaKHR | spirv::Op::ExtInst);
        let ids: Vec<_> = m.all_inst_iter().filter(float).map(|i| i.result_id.unwrap()).collect();
        assert!(m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::ExtInst).count() >= 3, "fma, max and med3");
        for id in ids {
            assert!(exact.contains(&Operand::IdRef(id)), "%{id} may be contracted");
        }
    }

    /// [`whole_wave_pcs`] follows a widened EXEC past its block, to where the lanes that left at
    /// a branch come back; a mask taken after that branch and given back is no widening.
    #[test]
    fn a_widened_exec_lasts_until_the_lanes_come_back() {
        WIDE_EXEC_HERE.with(|c| c.set(true));
        // (Each after v_cmp_lg_u32 0, v0: the branches depend on the lane.)
        let wide = |words: &[u32]| whole_wave_pcs(&crate::decode_program(&[&[0x7d8a0080], words].concat()).unwrap());
        // s_and_saveexec_b64 s0, vcc; s_cbranch_execz done; s_mov_b64 exec, -1; s_branch x;
        // x: v_mov_b32 v1, v2; done: s_endpgm
        let words = [0xbe80246a, 0xbf880003, 0xbefe04c1, 0xbf820000, 0x7e020302, 0xbf810000];
        let names: Vec<_> = crate::decode_program(&words).unwrap().iter().filter_map(|i| i.name().map(str::to_string)).collect();
        assert_eq!(names, ["s_and_saveexec_b64", "s_cbranch_execz", "s_mov_b64", "s_branch", "v_mov_b32", "s_endpgm"]);
        let w = wide(&words);
        assert!(w.contains(&16) && w.contains(&20) && !w.contains(&24), "the block after the widening is whole-wave code too: {w:?}");
        // A move from a mask saved before the branch widens as well: s_mov_b64 exec, s0.
        let w = wide(&[0xbe80246a, 0xbf880003, 0xbefe0400, 0xbf820000, 0x7e020302, 0xbf810000]);
        assert!(w.contains(&20), "{w:?}");
        // An inner if gives back the mask it took inside the outer one: s_and_saveexec_b64 s0, vcc;
        // s_cbranch_execz end0; s_and_saveexec_b64 s2, vcc; s_cbranch_execz end1; v_mov_b32;
        // end1: s_or_b64 exec, exec, s2; s_branch next; next: v_mov_b32; end0: s_or_b64 exec, exec, s0
        let w = wide(&[0xbe80246a, 0xbf880006, 0xbe82246a, 0xbf880001, 0x7e020302, 0x88fe027e, 0xbf820000, 0x7e020302, 0x88fe007e, 0xbf810000]);
        assert!(w.contains(&28) && !w.contains(&32), "{w:?}");
    }

    /// A waterfall loop keeps its lanes in a mask taken before it: the mask given back to EXEC
    /// in the loop is no widening; one written anew in the loop is.
    #[test]
    fn a_waterfall_gives_back_only_its_own_lanes() {
        use crate::asm::{Asm, Src::*};
        let exec = crate::OP_EXEC_LO;
        let program = |anew: bool| {
            let mut a = Asm::new();
            a.sop1("s_mov_b64", 20, Code(exec));
            let top = a.words().len() as i32;
            a.vop1("v_readfirstlane_b32", 8, V(4));
            a.vopc("v_cmpx_eq_u32", S(8), 4);
            a.vop1("v_mov_b32", 5, V(4));
            if anew {
                a.sop1("s_mov_b64", 20, I(-1));
            }
            a.sop2("s_andn2_b64", 20, S(20), Code(exec));
            a.sop1("s_mov_b64", exec, S(20));
            a.sopp("s_cbranch_execnz", (top - (a.words().len() as i32 + 1)) as i16 as u16);
            a.vop1("v_mov_b32", 6, V(5));
            a.end();
            crate::decode_program(&a.words()).unwrap()
        };
        let pcs = |code: &[Inst], name: &str| code.iter().filter(|i| i.name() == Some(name)).map(|i| i.pc).collect::<Vec<_>>();
        WIDE_EXEC_HERE.with(|c| c.set(true));
        let code = program(false);
        let w = whole_wave_pcs(&code);
        assert!(pcs(&code, "v_readfirstlane_b32").iter().chain(&pcs(&code, "v_mov_b32")).all(|pc| !w.contains(pc)), "{w:?}");
        let code = program(true);
        let w = whole_wave_pcs(&code);
        assert!(w.contains(&pcs(&code, "v_readfirstlane_b32")[0]), "{w:?}");
    }

    /// A long lane guard ([`long_run`]) lets no scalar instruction pass a vector instruction that
    /// reads what it writes: not the condition code, nor VCC's zero flag.
    #[test]
    fn a_long_guard_keeps_the_condition_code_in_order() {
        let run_of = |words: &[u32]| {
            let code = crate::decode_program(words).unwrap();
            let (mut run, mut early) = (Vec::new(), Vec::new());
            let after = long_run(&code, 1, u32::MAX, &mut run, &mut early);
            (code.iter().filter_map(|i| i.name().map(str::to_string)).collect::<Vec<_>>(), run, early, after)
        };
        // s_cmp_eq_u32 s0, s0; v_mov_b32 v0, scc; s_cmp_lg_u32 s0, s0; v_mov_b32 v1, scc; v_add_u32 v2, v0, v1
        let (names, run, early, after) = run_of(&[0xbf060000, 0x7e0002fd, 0xbf070000, 0x7e0202fd, 0x4a040300, 0xbf810000]);
        assert_eq!(names, ["s_cmp_eq_u32", "v_mov_b32", "s_cmp_lg_u32", "v_mov_b32", "v_add_u32", "s_endpgm"]);
        assert_eq!((run, early, after), (vec![1], vec![], 2), "the second compare stays behind the move that reads the first's");
        // (A compare nothing read before moves up as it did.)
        // s_cmp_eq_u32; v_mov_b32 v0, v3; s_cmp_lg_u32 s0, s0; v_mov_b32 v1, scc; v_add_u32
        let (_, run, early, after) = run_of(&[0xbf060000, 0x7e000303, 0xbf070000, 0x7e0202fd, 0x4a040300, 0xbf810000]);
        assert_eq!((run, early, after), (vec![1, 3, 4], vec![2], 5));
        // s_cmp_eq_u32; v_mov_b32 v0, vccz; s_mov_b32 vcc_lo, s0; v_mov_b32 v1, vccz; v_add_u32
        let (names, run, early, after) = run_of(&[0xbf060000, 0x7e0002fb, 0xbeea0300, 0x7e0202fb, 0x4a040300, 0xbf810000]);
        assert_eq!(names[2], "s_mov_b32");
        assert_eq!((run, early, after), (vec![1], vec![], 2), "the write of VCC stays behind the move that reads its zero flag");
        // (An SDWA form's second source as a scalar: its field reads as a VGPR's number.)
        // s_cmp_eq_u32; v_mul_f32 v0, s33, s35 sdwa; s_mov_b32 s35, s0; v_mov_b32 v1, v3; v_add_u32
        let (names, run, early, after) = run_of(&[0xbf060000, 0x100046f9, 0x86860621, 0xbea30300, 0x7e020303, 0x4a040300, 0xbf810000]);
        assert_eq!(names[1..3], ["v_mul_f32", "s_mov_b32"]);
        assert_eq!((run, early, after), (vec![1], vec![], 2), "the write of s35 stays behind the product that reads it");
        // (s40 is not read: the move goes up.)
        let (_, run, early, after) = run_of(&[0xbf060000, 0x100046f9, 0x86860621, 0xbea80300, 0x7e020303, 0x4a040300, 0xbf810000]);
        assert_eq!((run, early, after), (vec![1, 3, 4], vec![2], 5));
    }

    /// The result of an integer maximum read as a float, in a lane guard, is cast: the float
    /// minimum takes no integer (`wellformed::check` compares the types).
    #[test]
    fn an_integer_result_read_as_a_float_is_cast() {
        // v_max_i32 v1, v0, v2; v_min_f32 v3, v1, v0; v_max_f32 v5, v1, v3; v_add_u32 v4, v3, v1
        let words = [0x24020500, 0x1e060101, 0x200a0701, 0x4a080303, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code.iter().filter_map(|i| i.name()).collect::<Vec<_>>(), ["v_max_i32", "v_min_f32", "v_max_f32", "v_add_u32", "s_endpgm"]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        wellformed::check(&out.spirv).unwrap();
        spirv_val(&out.spirv).unwrap();
    }

    /// A program of another stage is refused: a vertex program (its primitive, position or
    /// parameter export) as a pixel stage, a pixel program (colour, depth) as a vertex stage.
    #[test]
    fn a_program_of_another_stage_is_refused() {
        // exp <target>, v0, v1, v2, v3 (done, vm); s_endpgm
        for (target, vertex) in [(20, true), (12, true), (13, true), (32, true), (0, false), (7, false), (8, false)] {
            let code = crate::decode_program(&[0xF800_180F | target << 4, 0x0302_0100, 0xBF81_0000]).unwrap();
            assert_eq!((code[0].name(), code[0].exp_target()), (Some("exp"), target));
            let plan = crate::analysis::analyze(&code, 0, 0);
            for stage in [Stage::Vertex, Stage::Fragment] {
                let own = vertex == (stage == Stage::Vertex);
                let mut spec = cs_spec([64, 1, 1]);
                spec.stage = stage;
                let r = translate(&code, &plan, &spec);
                assert_eq!(r.is_ok(), own, "target {target} in {stage:?}: {:?}", r.err());
                assert_eq!(exports_fit(&code, stage), own, "target {target} in {stage:?}");
            }
        }
    }

    /// The conversions to integers left to the device say they are exact: a driver may otherwise
    /// take `float(int(x))` for a truncation, which keeps a NaN where the instructions give 0.
    #[test]
    fn native_conversions_are_exact() {
        // v_cvt_i32_f32 v1, v0; v_cvt_f32_i32 v2, v1; v_cvt_u32_f32 v3, v0
        let words = [0x7e021100, 0x7e040b01, 0x7e060f00, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code.iter().filter_map(|i| i.name()).collect::<Vec<_>>(), ["v_cvt_i32_f32", "v_cvt_f32_i32", "v_cvt_u32_f32", "s_endpgm"]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let inexact = |parts: u32| {
            alu::NATIVE_FLOAT_HERE.with(|c| c.set(Some(parts)));
            let out = translate(&code, &plan, &cs_spec([64, 1, 1]));
            alu::NATIVE_FLOAT_HERE.with(|c| c.set(None));
            let out = out.unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let exact: std::collections::HashSet<_> = m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::NoContraction))).map(|i| i.operands[0].clone()).collect();
            let to_int: Vec<_> = m.all_inst_iter().filter(|i| matches!(i.class.opcode, spirv::Op::ConvertFToS | spirv::Op::ConvertFToU)).map(|i| i.result_id.unwrap()).collect();
            assert!(to_int.len() >= 2, "{to_int:?}");
            to_int.iter().filter(|&&id| !exact.contains(&Operand::IdRef(id))).count()
        };
        assert_eq!(inexact(1023), 0, "left to the device, each says it is exact");
        // (Made in steps, a conversion is behind its own clamp: nothing to say.)
        assert!(inexact(511) >= 2);
    }

    /// Loads at constant offsets from registers that do not change look their pages up once for
    /// all of them; a write of the base, or of EXEC, begins anew.
    #[test]
    fn loads_from_one_base_share_a_lookup() {
        let lookups = |loads: &[u32]| {
            let words: Vec<u32> = loads.iter().copied().chain([0xbf810000]).collect();
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
            assert!(out.guest_reads && out.warnings.is_empty(), "{:?}", out.warnings);
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let u64t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(64)).and_then(|i| i.result_id);
            m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.result_type == u64t).count()
        };
        // global_load_dwordx4 v4, v[0:1], off; global_load_dword v8, v[0:1], off offset:0x7c;
        // global_load_dwordx2 v10, v[0:1], off offset:0x28
        let (wide, one, two) = ([0xdc388000, 0x047d0000], [0xdc30807c, 0x087d0000], [0xdc348028, 0x0a7d0000]);
        let run = lookups(&[wide, one].concat());
        assert_eq!(lookups(&[wide, one, two].concat()), run, "a third load adds no lookup");
        // v_mov_b32 v0, v8 and s_mov_b64 exec, -1 before the third.
        for end in [0x7e000308, 0xbefe04c1] {
            assert!(lookups(&[&wide[..], &one, &[end], &two].concat()) > run, "{end:#x} ends the run");
        }
        // s_load_dword s8, s[4:5], 0 and 0x1000: more than a page. (global_load's whole offset range
        // is one: offset:0x7fc and offset:-0x800.)
        let m = |words: &[u32]| mem::page_runs(crate::decode_program(words).unwrap().iter(), &|_| false);
        assert_eq!(m(&[wide, one, two].concat()).len(), 3);
        assert!(m(&[0xf4000202, 0xfa000000, 0xf4000202, 0xfa001000]).is_empty());
        assert_eq!(m(&[0xdc3087fc, 0x087d0000, 0xdc308800, 0x097d0000]).len(), 2);
        // A load over its own base is its run's last.
        assert!(m(&[&[0xdc308000, 0x007d0000][..], &one].concat()).is_empty());
    }

    /// Every register of a load in such a run is written, whatever its width. (Those of three
    /// dwords wrote their first only, 2026-12-17.)
    #[test]
    fn loads_in_a_run_write_all_their_registers() {
        // global_load_dwordx4 v4, v[0:1], off; then dword / x2 / x3 / x4 v8, v[0:1], off offset:0x10;
        // global_store_dword v[2:3], v8..v11, off; s_endpgm
        let mut counts = Vec::new();
        for (n, op) in [(1u32, 0xdc30_8010), (2, 0xdc34_8010), (3, 0xdc3c_8010), (4, 0xdc38_8010)] {
            let mut words = vec![0xdc388000, 0x047d0000, op, 0x087d0000];
            for k in 0..n {
                words.extend([0xdc70_8000 + 4 * k, 0x007d_0802 + (k << 8)]);
            }
            words.push(0xbf810000);
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[1].name().map(|x| x.trim_start_matches("global_load_dword").to_string()), Some(if n == 1 { String::new() } else { format!("x{n}") }));
            let plan = crate::analysis::analyze(&code, 0, 0);
            let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
            spirv_val(&out.spirv).unwrap();
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let u32t = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::TypeInt && i.operands[0] == Operand::LiteralBit32(32)).and_then(|i| i.result_id);
            // (Loads from guest memory say their alignment; a register's do not.)
            let loads = m.all_inst_iter().filter(|i| i.class.opcode == spirv::Op::Load && i.result_type == u32t && i.operands.len() > 1).count();
            counts.push((n, loads));
        }
        // Each dword more: one load more where the run lies on one page, and where it does not.
        assert_eq!((counts[2].1 - counts[1].1, counts[3].1 - counts[2].1), (2, 2), "{counts:?}");
    }

    /// The values a vertex program stores to its position: each stored component's expression
    /// evaluated with `leaf` giving the values of the ids it bottoms out in (the exported
    /// registers), the NaN guard's select taken as finite.
    fn stored_position(spirv: &[u32], leaf: &dyn Fn(u32) -> Option<f32>) -> Vec<[f32; 4]> {
        let (mut defs, mut builtin, mut stores, mut outputs) = (HashMap::default(), HashMap::default(), Vec::new(), Vec::new());
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            let a = spirv[i + 1..i + n].to_vec();
            match op {
                71 if a[1] == 11 => {
                    builtin.insert(a[0], a[2]);
                }
                59 if a[2] == 3 => outputs.push(a[1]),
                62 => stores.push((a[0], a[1])),
                43 | 80 | 127 | 129 | 131 | 133 | 169 => {
                    defs.insert(a[1], (op, a[2..].to_vec()));
                }
                _ => {}
            }
            i += n.max(1);
        }
        fn eval(id: u32, defs: &HashMap<u32, (u32, Vec<u32>)>, leaf: &dyn Fn(u32) -> Option<f32>) -> f32 {
            if let Some(v) = leaf(id) {
                return v;
            }
            let (op, a) = defs.get(&id).unwrap_or_else(|| panic!("id {id} is no leaf and not evaluated"));
            let v = |k: usize| eval(a[k], defs, leaf);
            match op {
                43 => f32::from_bits(a[0]),
                127 => -v(0),
                129 => v(0) + v(1),
                131 => v(0) - v(1),
                133 => v(0) * v(1),
                169 => v(2),
                _ => panic!("op {op}"),
            }
        }
        let pos = outputs.into_iter().find(|v| builtin.get(v) == Some(&0)).expect("a position output");
        stores
            .iter()
            .filter(|s| s.0 == pos)
            .map(|s| {
                let (op, a) = &defs[&s.1];
                assert_eq!(*op, 80);
                std::array::from_fn(|k| eval(a[k], &defs, leaf))
            })
            .collect()
    }

    /// `Spec::pos_xform`: the console's clip space and window transform where the host's
    /// differ. A vertex exporting (x, y, z, w) = (1, 2, 0.5, 4) stores the host position that
    /// lands where the console's would: -1..1 z moved to 0..w, a mirrored X negated, screen
    /// coordinates scaled to the SCREEN_EXTENT viewport (divided by w or not).
    #[test]
    fn position_follows_the_window_transform() {
        // v_mov_b32 v0, 1.0; v_mov_b32 v1, 2.0; v_mov_b32 v2, 0.5; v_mov_b32 v3, 4.0;
        // exp pos0 v0, v1, v2, v3 done; s_endpgm
        let words = [0x7e0002f2, 0x7e0202f4, 0x7e0402f0, 0x7e0602f6, 0xf80008cf, 0x03020100, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        // The plain program's stored components: whatever they bottom out in is the export.
        let plain = translate(&code, &plan, &spec).unwrap().spirv;
        let mut leaves: HashMap<u32, f32> = HashMap::default();
        {
            let exported = [1.0f32, 2.0, 0.5, 4.0];
            // (The NaN guard selects between the export and a fixed point: its operand.)
            let mut i = 5;
            let mut stores = Vec::new();
            let mut defs: HashMap<u32, (u32, Vec<u32>)> = HashMap::default();
            while i < plain.len() {
                let (op, n) = (plain[i] & 0xFFFF, (plain[i] >> 16) as usize);
                let a = plain[i + 1..i + n].to_vec();
                if op == 62 {
                    stores.push(a[1]);
                }
                if matches!(op, 80 | 169) {
                    defs.insert(a[1], (op, a[2..].to_vec()));
                }
                i += n.max(1);
            }
            let composite = stores.iter().find_map(|v| defs.get(v).filter(|d| d.0 == 80 && d.1.len() == 4)).expect("the position composite").1.clone();
            for (k, id) in composite.iter().enumerate() {
                let (op, a) = &defs[id];
                assert_eq!(*op, 169, "the NaN guard's select");
                leaves.insert(a[2], exported[k]);
            }
        }
        let leaf = |id: u32| leaves.get(&id).copied();
        let at = |x: u32| {
            let mut s = spec.clone();
            s.pos_xform = x;
            let out = stored_position(&translate(&code, &plan, &s).unwrap().spirv, &leaf);
            assert_eq!(out.len(), 1, "pos_xform {x}");
            out[0]
        };
        assert_eq!(at(0), [1.0, 2.0, 0.5, 4.0]);
        // z' = (z + w) / 2: z/w from -1..1 to 0..1.
        assert_eq!(at(POS_GL_Z), [1.0, 2.0, 2.25, 4.0]);
        assert_eq!(at(POS_NEG_X), [-1.0, 2.0, 0.5, 4.0]);
        assert_eq!(at(POS_Z_RAW | POS_GL_Z), [1.0, 2.0, 3.0, 4.0]);
        // Screen coordinates x/w = 0.25: host x'/w' = 2 * 0.25 / E - 1 (E = SCREEN_EXTENT), so
        // the E-wide viewport maps it back to 0.25.
        let e = SCREEN_EXTENT;
        let s = at(POS_SCREEN);
        assert_eq!(s[..2], [2.0 / e - 4.0, 4.0 / e - 4.0]);
        assert!(((s[0] / s[3] + 1.0) * e / 2.0 - 0.25).abs() < 1e-3);
        // Not divided by w: x itself (1.0) is the screen coordinate.
        let r = at(POS_SCREEN | POS_XY_RAW);
        assert_eq!(r[..2], [(2.0 / e - 1.0) * 4.0, (4.0 / e - 1.0) * 4.0]);
        assert!(((r[0] / r[3] + 1.0) * e / 2.0 - 1.0).abs() < 1e-3);
        // Screen coordinates take no mirroring (their scale is disabled).
        assert_eq!(at(POS_SCREEN | POS_NEG_X), s);
    }

    /// A target's channel order (`MrtSpec::swizzle`) reorders the exported components: output
    /// channel c takes export component perm[c], and nothing else in the program changes.
    #[test]
    fn export_follows_target_channel_order() {
        // v_mov_b32 v0, 1.0; v_mov_b32 v1, 2.0; v_mov_b32 v2, 0.5; v_mov_b32 v3, 4.0;
        // exp mrt0 v0, v1, v2, v3 done vm; s_endpgm
        let words = [0x7e0002f2, 0x7e0202f4, 0x7e0402f0, 0x7e0602f6, 0xf800180f, 0x03020100, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[]);
        spec.mrt[0] = MrtSpec { export_format: 9, class: 0, swizzle: 0 };
        let plain = output_constituents(&translate(&code, &plan, &spec).unwrap().spirv, 0);
        assert_eq!(plain.len(), 1);
        for perm in [[2, 1, 0, 3], [3, 2, 1, 0], [3, 0, 1, 2], [1, 1, 2, 3]] {
            spec.mrt[0].swizzle = MrtSpec::pack_perm(perm);
            assert_ne!(spec.mrt[0].swizzle, 0);
            assert_eq!(spec.mrt[0].perm(), perm);
            let out = output_constituents(&translate(&code, &plan, &spec).unwrap().spirv, 0);
            let want: Vec<u32> = perm.iter().map(|&k| plain[0][k as usize]).collect();
            assert_eq!(out, vec![want], "perm {perm:?}");
        }
        assert_eq!(MrtSpec::pack_perm([0, 1, 2, 3]), 0);
    }

    /// A loop round an atomic whose result comes back waits for other waves; without the result,
    /// or inside another loop, it does not.
    #[test]
    fn loops_that_wait_for_other_waves() {
        // buffer_atomic_add v0, s[0:3] (glc); s_cmp_lg_u32 s4, 0; s_cbranch_scc1 back; s_endpgm
        let words = |glc: u32| [0xe0c8_0000 | glc << 14, 0x8000_0000, 0xbf07_8004, 0xbf85_fffc, 0xbf81_0000];
        let of = |glc: u32| {
            let code = crate::decode_program(&words(glc)).unwrap();
            let loops = loop_ranges(&code, &block_starts(&code)).unwrap();
            assert_eq!(loops, [(0, 16)]);
            (waits_on_others(&code, &loops, loops[0]), waits_on_others(&code, &[(0, 32), (4, 16)], (4, 16)))
        };
        assert_eq!(of(1), (true, false));
        assert_eq!(of(0), (false, false));
        // A plain load past the caches polls, as deep as it may be; one through them, or beside a
        // store, does not. (buffer_load_dword v0, s[0:3]; buffer_store_dword v0, s[0:3])
        let polled = |glc: u32, store: bool| {
            let second = if store { [0xe070_0000, 0x8000_0000] } else { [0xbf80_0000; 2] };
            let w = [0xe030_0000 | glc << 14, 0x8000_0000, second[0], second[1], 0xbf07_8004, 0xbf85_fffa, 0xbf81_0000];
            let code = crate::decode_program(&w).unwrap();
            let loops = loop_ranges(&code, &block_starts(&code)).unwrap();
            assert_eq!(loops, [(0, 24)]);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 5;
            let plan = crate::analysis::analyze(&code, 5, 0);
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
            let out = translate(&code, &plan, &spec).unwrap();
            spirv_val(&out.spirv).unwrap();
            // (The longer limit is among its constants.)
            let long = wellformed::ops(&out.spirv).any(|(op, i)| op == 43 && i.last() == Some(&(LOOP_LIMIT * WAIT_LIMIT)));
            (polls(&code, &loops, loops[0]), polls(&code, &[(0, 32), (0, 24)], loops[0]), long)
        };
        assert_eq!(polled(1, false), (true, true, true));
        assert_eq!(polled(0, false), (false, false, false));
        assert_eq!(polled(1, true), (false, false, false));
    }

    /// Dual-source blending (`MrtSpec::SOURCE1`): the MRT1 export is the output at location 0,
    /// index 1, and no target of its own (`mrt_mask`); without the flag it is location 1.
    #[test]
    fn source1_export_is_location0_index1() {
        // v_mov_b32 v0, 1.0; v_mov_b32 v1, 2.0; v_mov_b32 v2, 0.5; v_mov_b32 v3, 4.0;
        // exp mrt0 v0, v1, v2, v3; exp mrt1 v0, v1, v2, v3 done vm; s_endpgm
        let words = [0x7e0002f2, 0x7e0202f4, 0x7e0402f0, 0x7e0602f6, 0xf800000f, 0x03020100, 0xf800181f, 0x03020100, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[]);
        spec.mrt[0] = MrtSpec { export_format: 4, class: 0, swizzle: 0 };
        spec.mrt[1] = MrtSpec { export_format: 4, class: 0, swizzle: 0 };
        // (location, index) of each output variable.
        let outputs = |spirv: &[u32]| {
            let mut decs: HashMap<u32, (Option<u32>, u32)> = HashMap::default();
            let mut vars = Vec::new();
            let mut i = 5;
            while i < spirv.len() {
                let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
                let a = &spirv[i + 1..i + n];
                match op {
                    71 if a[1] == 30 => decs.entry(a[0]).or_default().0 = Some(a[2]),
                    71 if a[1] == 32 => decs.entry(a[0]).or_default().1 = a[2],
                    59 if a[2] == 3 => vars.push(a[1]),
                    _ => {}
                }
                i += n.max(1);
            }
            let mut out: Vec<(u32, u32)> = vars.iter().filter_map(|v| decs.get(v).and_then(|d| d.0.map(|l| (l, d.1)))).collect();
            out.sort();
            out
        };
        let two = translate(&code, &plan, &spec).unwrap();
        assert_eq!(outputs(&two.spirv), vec![(0, 0), (1, 0)]);
        assert_eq!(two.mrt_mask, 0b11);
        // (Madden 27's fog: ONE + dst * SRC1_ALPHA.)
        assert!(!MrtSpec::apply_dual_source(&mut spec.mrt, 0x6001_0501));
        assert!(!MrtSpec::apply_dual_source(&mut spec.mrt, 0x2001_1101));
        assert!(MrtSpec::apply_dual_source(&mut spec.mrt, 0x6001_1101));
        assert!(spec.mrt[1].source1() && spec.mrt[1].num_class() == 0 && !spec.mrt[0].source1());
        let dual = translate(&code, &plan, &spec).unwrap();
        assert_eq!(outputs(&dual.spirv), vec![(0, 0), (0, 1)]);
        assert_eq!(dual.mrt_mask, 0b1);
        // A program exporting only MRT0: the index-1 output still exists (zeros).
        let words0 = [0x7e0002f2, 0x7e0202f4, 0x7e0402f0, 0x7e0602f6, 0xf800180f, 0x03020100, 0xbf810000];
        let code0 = crate::decode_program(&words0).unwrap();
        let plan0 = crate::analysis::analyze(&code0, 0, 0);
        spec.mrt[1].export_format = 0;
        let only0 = translate(&code0, &plan0, &spec).unwrap();
        assert_eq!(outputs(&only0.spirv), vec![(0, 0), (0, 1)]);
        assert_eq!(only0.mrt_mask, 0b1);
    }

    /// Packed outputs (`MrtSpec::targets`): moved over the gaps of CB_SHADER_MASK, and nothing
    /// changed where there is none to move.
    #[test]
    fn packed_exports_go_to_the_targets_named() {
        let own: [Option<u8>; 8] = std::array::from_fn(|n| Some(n as u8));
        // (Registers of one title's frame: its emission is target 7.)
        assert_eq!(MrtSpec::targets(0x411774, 0x7001_13ff), [Some(0), Some(1), Some(2), Some(3), Some(4), Some(7), None, None]);
        assert_eq!(MrtSpec::targets(0x441774, 0x7300_13ff), [Some(0), Some(1), Some(2), Some(3), Some(6), Some(7), None, None]);
        assert_eq!(MrtSpec::targets(0x477, 0x0300_03f0), [Some(1), Some(2), Some(6), None, None, None, None, None]);
        assert_eq!(MrtSpec::targets(0x4, 0x7000_0000)[0], Some(7));
        assert_eq!(MrtSpec::targets(0x44, 0xff0)[..2], [Some(1), Some(2)]);
        // No gap, no target at all, fewer targets than outputs; a format missing in between.
        for (col, mask) in [(0x1774, 0x13ff), (0x4, 0), (0, 0xf), (0x44, 0xf), (0x404, 0xf0f), (0x404, 0xfff), (0x440, 0xf0f0)] {
            assert_eq!(MrtSpec::targets(col, mask), own, "{col:#x} {mask:#x}");
        }
        assert!(MrtSpec::formats_gap(0x404) && MrtSpec::formats_gap(0x40));
        assert!(!MrtSpec::formats_gap(0) && !MrtSpec::formats_gap(0x4444_4444));
        // More outputs than targets, one of them moved: the last has none.
        assert_eq!(MrtSpec::targets(0x444, 0xff0)[..3], [Some(1), Some(2), None]);
        let s = MrtSpec { export_format: 4, class: 2, swizzle: 0 };
        for n in 0..8 {
            assert_eq!(s.with_target(n, Some(n)), s);
            assert_eq!(s.with_target(n, None).target(n), None);
            for t in 0..8 {
                let m = s.with_target(n, Some(t));
                assert_eq!((m.target(n), m.num_class(), m.source1()), (Some(t), 2, false));
            }
        }
        // exp mrt0, exp mrt1, exp mrt2 done vm: to targets 1 and 6, the third to none.
        let words = [0x7e0002f2, 0xf800000f, 0, 0xf800001f, 0, 0xf800182f, 0, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[]);
        for n in 0..3u8 {
            spec.mrt[n as usize] = MrtSpec { export_format: 4, class: 0, swizzle: 0 };
        }
        let plain = translate(&code, &plan, &spec).unwrap();
        assert_eq!(plain.mrt_mask, 0b111);
        for (n, t) in MrtSpec::targets(0x444, 0x0f00_00f0).into_iter().enumerate() {
            spec.mrt[n] = spec.mrt[n].with_target(n as u8, t);
        }
        let moved = translate(&code, &plan, &spec).unwrap();
        assert_eq!(moved.mrt_mask, 1 << 1 | 1 << 6);
        // (SPIR-V: OpDecorate (71) of an output variable (OpVariable 59, class 3), Location 30.)
        let mut at = 5;
        let (mut locs, mut outs) = (HashMap::<u32, u32>::default(), Vec::new());
        while at < moved.spirv.len() {
            let (op, n) = (moved.spirv[at] & 0xFFFF, (moved.spirv[at] >> 16) as usize);
            let a = &moved.spirv[at + 1..at + n];
            match op {
                71 if a[1] == 30 => {
                    locs.insert(a[0], a[2]);
                }
                59 if a[2] == 3 => outs.push(a[1]),
                _ => {}
            }
            at += n.max(1);
        }
        let mut got: Vec<u32> = outs.iter().filter_map(|v| locs.get(v).copied()).collect();
        got.sort();
        assert_eq!(got, [1, 6]);
    }

    /// Two attributes on one parameter, one read per vertex and one flat (ps
    /// 0x139d9a6500, World 4-1's cliffs: input_cntl [0x0 0x401 0x401
    /// 0x402]): one per-vertex input at that location, none flat.
    #[test]
    fn shared_parameter_has_one_input() {
        // v_interp_mov_f32 v5, p0, attr1.w; v_interp_mov_f32 v8, p10, attr1.w;
        // v_interp_mov_f32 v11, p20, attr1.w; v_interp_mov_f32 v22, p0, attr2.x;
        // v_interp_p1_f32 v10, v0, attr0.z; v_interp_p2_f32 v10, v1, attr0.z;
        // v_interp_mov_f32 v9, p0, attr3.x; v_interp_mov_f32 v12, p10, attr3.x;
        // exp mrt0 v5, v8, v11, v22 done vm; s_endpgm
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        assert_eq!(per_vertex_locations(&code, &spec).into_iter().collect::<Vec<_>>(), vec![1, 2]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false), (1, true, false), (2, true, false)]);
    }

    /// Custom-interpolated inputs (`PsInput::custom`): v_interp_p1/p2 interpolate them (no Flat
    /// input; per-triangle constant normals otherwise), and v_interp_mov reads raw vertex values
    /// (no subtraction of vertex 0's).
    #[test]
    fn custom_inputs_interpolate_and_move_raw() {
        // v_interp_p1/p2_f32 v4, v0/v1, attr0.x ; exp mrt0 v4, v4, v4, v4 done vm ; s_endpgm
        let words = [0xc8100000, 0xc8110001, 0xf800180f, 0x04040404, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(0, false)]);
        spec.ps_inputs[0].custom = true;
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false)]);
        // v_interp_mov_f32 v4, p10, attr0.x ; v_interp_mov_f32 v5, p0, attr0.x ; exp ; s_endpgm
        let words = [0xc8120000, 0xc8160002, 0xf800180f, 0x05050404, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let sub_count = |spirv: &[u32]| {
            let (mut i, mut n) = (5, 0);
            while i < spirv.len() {
                n += (spirv[i] & 0xFFFF == 131) as u32; // OpFSub
                i += (spirv[i] >> 16) as usize;
            }
            n
        };
        let plain = translate(&code, &plan, &ps_spec(&[(0, false)])).unwrap();
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&out.spirv), vec![(0, true, false)]);
        assert!(sub_count(&plain.spirv) > sub_count(&out.spirv), "custom P10 is the raw vertex 1 value");
    }

    /// Interpolation with LINEAR_CENTER (i, j) (SPI_PS_INPUT_ADDR 0x22: PERSP_CENTER in v0-v1,
    /// LINEAR_CENTER in v2-v3): attributes read only linearly are declared NoPerspective (also
    /// through v_mov_b32 copies of the pair), one read both ways is read per vertex.
    #[test]
    fn linear_center_reads_are_noperspective() {
        // v_interp_p1/p2_f32 v4, v2/v3, attr0.x; v_interp_p1/p2_f32 v5, v0/v1, attr1.x;
        // v_mov_b32 v6, v2; v_mov_b32 v7, v3; v_interp_p1/p2_f32 v8, v6/v7, attr2.x;
        // v_interp_p1/p2_f32 v9, v6/v7, attr1.x; exp mrt0 v4, v5, v8, v9 done vm; s_endpgm
        let words = [
            0xc8100002, 0xc8110003, 0xc8140400, 0xc8150401, 0x7e0c0302, 0x7e0e0303, 0xc8200806, 0xc8210807, 0xc8240406, 0xc8250407, 0xf800180f,
            0x09080504, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let mut spec = ps_spec(&[(0, false), (1, false), (2, false)]);
        spec.ps_input_addr = 0x22;
        let (pcs, only, mixed) = linear_interps(&code, &spec);
        assert_eq!(pcs.into_iter().collect::<Vec<_>>(), vec![0, 4, 24, 28, 32, 36]);
        assert_eq!(only.into_iter().collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(mixed.into_iter().collect::<Vec<_>>(), vec![1]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false), (1, true, false), (2, false, false)]);
        // OpDecorate _ NoPerspective (13): attr0's and attr2's inputs, and BaryCoordNoPerspKHR
        // is a builtin (not decorated).
        let (mut i, mut noper) = (5, 0);
        while i < out.spirv.len() {
            let (op, n) = (out.spirv[i] & 0xFFFF, (out.spirv[i] >> 16) as usize);
            noper += (op == 71 && out.spirv[i + 2] == 13) as u32;
            i += n;
        }
        assert_eq!(noper, 2);
        // A write ends a VGPR's origin: after v_add_f32 v2, v2, v2 the p1 reads (of v2, or its
        // copy v6) are perspective, the p2 ones (v3, v7) still linear: every location mixed.
        let mut w2 = words.to_vec();
        w2.insert(0, 0x06040502);
        let code2 = crate::decode_program(&w2).unwrap();
        let (_, only2, mixed2) = linear_interps(&code2, &spec);
        assert!(only2.is_empty());
        assert_eq!(mixed2.into_iter().collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    /// The 16-bit interpolations: with LINEAR_CENTER (i, j) they are weighted in screen space, a
    /// CLAMP holds, and a flat attribute is an ordinary flat input.
    #[test]
    fn packed_interpolation_knows_linear_clamp_and_flat() {
        // v_interp_p1ll_f16 vD, attrA.x, vI; v_interp_p2_f16 vD, attrA.x, vJ, vD (clamp)
        let pair = |d: u32, a: u32, i: u32, clamp: u32| [0xd742_0000 | d, a | (256 + i) << 9, 0xd75a_0000 | clamp << 15 | d, a | (256 + i + 1) << 9 | (256 + d) << 18];
        // attr0 with v2-v3 (linear), clamped; attr1 with v0-v1; exp mrt0 v4, v5, v4, v5 done vm; s_endpgm
        let words = [&pair(4, 0, 2, 1)[..], &pair(5, 1, 0, 0), &[0xf800_180f, 0x0504_0504, 0xbf81_0000]].concat();
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code.iter().filter_map(|i| i.interp16()).collect::<Vec<_>>(), [(0, 0, false), (0, 0, false), (1, 0, false), (1, 0, false)]);
        let mut spec = ps_spec(&[(0, false), (1, false)]);
        spec.ps_input_addr = 0x22;
        assert_eq!(linear_interps(&code, &spec).0.into_iter().collect::<Vec<_>>(), [0, 8]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&out.spirv), vec![(0, true, false), (1, true, false)]);
        let clamps = |s: &[u32]| {
            let (mut i, mut n) = (5, 0);
            while i < s.len() {
                // (OpExtInst NClamp.)
                n += (s[i] & 0xFFFF == 12 && s[i + 4] == 81) as u32;
                i += (s[i] >> 16) as usize;
            }
            n
        };
        let plain = [&pair(4, 0, 2, 0)[..], &words[4..]].concat();
        let plain = translate(&crate::decode_program(&plain).unwrap(), &plan, &spec).unwrap();
        assert_eq!(clamps(&out.spirv), clamps(&plain.spirv) + 1);
        let mut spec = ps_spec(&[(0, true), (1, false)]);
        spec.ps_input_addr = 0x22;
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&out.spirv), vec![(0, false, true), (1, true, false)]);
    }

    /// The same program without fragment barycentrics (`Spec::bary_gs`): each
    /// per-vertex location's three values as flat inputs (vertex 0's at the
    /// location, 1's and 2's at free ones), then the barycentrics.
    #[test]
    fn per_vertex_from_geometry_shader() {
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        spec.barycentric = false;
        spec.bary_gs = true;
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let io = out.bary_gs.clone().expect("geometry shader inputs");
        assert_eq!(io, gs::BaryIo { per_vertex: vec![(1, [3, 4]), (2, [5, 6])], bary: [7, 8] });
        let flat = |l| (l, false, true);
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false), flat(1), flat(2), flat(3), flat(4), flat(5), flat(6), (7, false, false), (8, false, false)]);
        assert!(!out.spirv.windows(2).any(|w| w[0] & 0xFFFF == 17 && w[1] == 5284), "no FragmentBarycentricKHR capability");
        // The geometry shader for it, with a vertex stage writing 0..=2.
        let g = gs::bary_gs(0b111, out.in_mask, &io, false);
        assert_eq!(rspirv::dr::load_words(&g).expect("parses").entry_points[0].operands.len() - 3, 2 + 3 + 1 + 6 + 2);
        // `RDNA_GS_DUMP=<dir>`: both stages written there for spirv-val.
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            for (name, w) in [("bary_ps.spv", &out.spirv), ("bary_ps_gs.spv", &g)] {
                std::fs::write(dir.join(name), w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
            }
        }
    }

    /// The same program for a mesh stage (`BARY_MESH`, Metal on Apple7-9): the six flat inputs
    /// are per-primitive, the module is SPIR-V 1.4 with every global in its interface, and the
    /// mesh stage made from a vertex stage writes what it reads.
    #[test]
    fn per_vertex_from_mesh_shader() {
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        spec.barycentric = false;
        spec.bary_gs = true;
        let plan = crate::analysis::analyze(&code, 0, 0);
        BARY_MESH_HERE.with(|c| c.set(Some(true)));
        let out = translate(&code, &plan, &spec);
        BARY_MESH_HERE.with(|c| c.set(None));
        let out = out.unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let io = out.bary_gs.clone().expect("mesh stage inputs");
        assert_eq!(io, gs::BaryIo { per_vertex: vec![(1, [3, 4]), (2, [5, 6])], bary: [7, 8] });
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        assert_eq!(m.header.as_ref().unwrap().version(), (1, 4));
        let per_prim: Vec<u32> = m.annotations.iter().filter(|a| a.operands.get(1) == Some(&Operand::Decoration(Decoration::PerPrimitiveEXT))).map(|a| a.operands[0].unwrap_id_ref()).collect();
        assert_eq!(per_prim.len(), 6);
        let globals = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.operands[0] != Operand::StorageClass(StorageClass::Function)).count();
        assert_eq!(m.entry_points[0].operands.len() - 3, globals);
        // The mesh stage for it, from a vertex stage writing locations 0..=2.
        let vs = include_bytes!("../../tests/data/mesh_test_vs.spv");
        let vs: Vec<u32> = vs.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mesh = mesh::vertex_to_mesh(&vs, &mesh::MeshSpec { io: &io, ps_in_mask: out.in_mask, batch: false, draw_binding: 30 }).unwrap();
        // `RDNA_GS_DUMP=<dir>`: both stages written there (spirv-val, spirv-cross, Metal linking).
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            for (name, w) in [("bary_ps_mesh.spv", &out.spirv), ("bary_mesh.spv", &mesh)] {
                std::fs::write(dir.join(name), w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
            }
        }
    }

    /// Execution modes (OpExecutionMode operands after the entry point) of a
    /// SPIR-V module.
    fn execution_modes(spirv: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let (n, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
            if op == 16 && n >= 3 {
                out.push(spirv[i + 2]);
            }
            i += n.max(1);
        }
        out
    }

    /// DEPTH_BEFORE_SHADER (`Spec::early_tests`) makes the fragment shader
    /// declare EarlyFragmentTests (mode 9), only when asked.
    #[test]
    fn early_fragment_tests() {
        // The pixel shader of shared_parameter_has_one_input (mrt0 export).
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        let late = translate(&code, &plan, &spec).unwrap();
        assert!(!execution_modes(&late.spirv).contains(&9));
        spec.early_tests = true;
        let early = translate(&code, &plan, &spec).unwrap();
        assert!(execution_modes(&early.spirv).contains(&9));
        // Allowed by the draw's state (`early_ok`): a program that writes no
        // memory tests early; one with a store does not.
        spec.early_tests = false;
        spec.early_ok = true;
        let allowed = translate(&code, &plan, &spec).unwrap();
        assert!(execution_modes(&allowed.spirv).contains(&9));
        assert!(!writes_memory(&code));
        // buffer_store_dword v1, v0, s[0:3], 0 idxen; s_endpgm
        let store = crate::decode_program(&[0xE0702000, 0x80000100, 0xbf810000]).unwrap();
        assert!(writes_memory(&store));
    }

    /// The title's promise about an exported depth (`Spec::depth_side`) becomes the module's
    /// (DepthGreater 14, DepthLess 15, beside DepthReplacing 12); it says nothing of a program
    /// that exports none.
    #[test]
    fn exported_depth_keeps_its_side() {
        // exp mrtz v0, off, off, off done vm; s_endpgm
        let depth = crate::decode_program(&[0xf800_1881, 0, 0xbf81_0000]).unwrap();
        // exp mrt0 v0, v0, v0, v0 done vm; s_endpgm
        let color = crate::decode_program(&[0xf800_180f, 0, 0xbf81_0000]).unwrap();
        let modes = |code: &[Inst], side: DepthSide| {
            let mut spec = ps_spec(&[]);
            spec.depth_side = side;
            let mut m = execution_modes(&translate(code, &crate::analysis::analyze(code, 0, 0), &spec).unwrap().spirv);
            m.retain(|m| [12, 14, 15].contains(m));
            m
        };
        assert_eq!(modes(&depth, DepthSide::Any), [12]);
        assert_eq!(modes(&depth, DepthSide::Greater), [12, 14]);
        assert_eq!(modes(&depth, DepthSide::Less), [12, 15]);
        assert_eq!(modes(&color, DepthSide::Less), []);
    }

    /// 16-bit instructions of the title's compute shaders (cs 0x100898d500's
    /// `v_add_u16_e64 v5, 0xffff, v7`, cs 0x10089e3a00's v_cmpx_gt_f16)
    /// translate without warnings.
    #[test]
    fn sixteen_bit_ops_translate() {
        // v_add_u16_e64 v5, 0xffff, v7; v_cmpx_gt_f16 1.0, v1;
        // v_max_i16 v2, v3, v4 op_sel:[0,0,0,1]; s_endpgm
        let words = [0xd7030005, 0x00020eff, 0x0000ffff, 0x7db802f2, 0xd70a4002, 0x00020903, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("v_add_u16"));
        assert_eq!(code[1].name(), Some("v_cmpx_gt_f16"));
        assert_eq!(code[2].base_name(), Some("v_max_i16"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    }

    /// Writes a module for spirv-val when `RDNA_GAPS_DUMP=<dir>` is set.
    fn gaps_dump(name: &str, o: &Output) {
        if let Ok(dir) = std::env::var("RDNA_GAPS_DUMP") {
            let bytes: Vec<u8> = o.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
        }
    }

    /// A call through user data to a linked callee, its return, and a computed jump inside it:
    /// translated by the dispatcher (the call's next block the target minus the program's
    /// address), without "not followed" warnings.
    #[test]
    fn calls_and_returns_translate() {
        // 0: s_swappc_b64 s[14:15], s[0:1] ; 4: v_mov_b32 v0, s2 ; 8: s_endpgm
        let main = crate::decode_program(&[0xBE8E_2100, 0x7E00_0202, 0xBF81_0000]).unwrap();
        // +0x100: s_mov_b32 s2, 5 ; s_getpc_b64 s[4:5] ; s_add_u32 s4, s4, 12 ;
        // s_addc_u32 s5, s5, 0 ; s_setpc_b64 s[4:5] (to 0x114) ; 0x114: s_setpc_b64 s[14:15]
        let callee = [0xBE82_0385, 0xBE84_1F00, 0x8004_8C04, 0x8205_8005, 0xBE80_2004, 0xBE80_200E];
        let code = crate::pcflow::link(&main, &[(0x100, &callee)]).unwrap();
        assert_eq!(crate::pcflow::PcFlow::of(&code).unwrap().static_jumps, [(0x110, 0x114)]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        assert_eq!(plan.calls.len(), 1);
        assert_eq!(plan.calls[0].1, crate::analysis::Prov::User(0));
        let starts = block_starts(&code);
        for pc in [4u32, 0x100, 0x114] {
            assert!(starts.contains(&pc), "{pc:#x} in {starts:?}");
        }
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("not followed") || w.contains("unsupported")), "{:?}", out.warnings);
        gaps_dump("calls.spv", &out);
    }

    /// A callee too far away for an offset (`pcflow::bind_call`): the call goes to where it was
    /// linked, not to the address in its register, and the two calls each to their own.
    #[test]
    fn calls_to_far_callees_translate() {
        // 0: s_swappc_b64 s[14:15], s[0:1] ; 4: s_swappc_b64 s[14:15], s[2:3] ; 8: s_endpgm
        let main = crate::decode_program(&[0xBE8E_2100, 0xBE8E_2102, 0xBF81_0000]).unwrap();
        // v_mov_b32 v1, 5 ; s_setpc_b64 s[14:15], and v_mov_b32 v2, 7 with the return
        // `s_swappc_b64 null, s[14:15]`, the same jump.
        let (a, b) = ([0x7E02_0285, 0xBE80_200E], [0x7E04_0287, 0xBEFD_210E]);
        assert_eq!(crate::decode_program(&b).unwrap()[1].name(), Some("s_setpc_b64"));
        let (at, bt) = (crate::pcflow::FAR_BASE, crate::pcflow::FAR_BASE + crate::pcflow::FAR_STEP);
        let mut code = crate::pcflow::link(&main, &[(at as i64, &a), (bt as i64, &b)]).unwrap();
        crate::pcflow::bind_call(&mut code, 0, at);
        crate::pcflow::bind_call(&mut code, 4, bt);
        let flow = crate::pcflow::PcFlow::of(&code).unwrap();
        assert_eq!(flow.successors(&code[0], Some(4)), Some(vec![at]));
        assert_eq!(flow.successors(&code[1], Some(8)), Some(vec![bt]));
        let back = code.iter().find(|i| i.pc == bt + 4).unwrap();
        assert_eq!(flow.successors(back, None), Some(vec![8]), "back behind the call tied to this function");
        let plan = crate::analysis::analyze(&code, 4, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("not followed") || w.contains("unsupported")), "{:?}", out.warnings);
    }

    /// The f16 unary math, f16 <-> 16-bit integer and norm conversions, the f16 literal
    /// multiply-adds and v_cvt_f32_f64 translate without "unsupported" warnings (VOP3 forms;
    /// v_fmamk/fmaak_f16 as VOP2 with their literal). `RDNA_GAPS_DUMP=<dir>` writes each module
    /// there for spirv-val.
    #[test]
    fn f16_unary_conversions_and_f64_to_f32_translate() {
        let names = [
            "v_fract_f16", "v_trunc_f16", "v_ceil_f16", "v_rndne_f16", "v_floor_f16", "v_exp_f16", "v_log_f16",
            "v_rcp_f16", "v_rsq_f16", "v_sqrt_f16", "v_sin_f16", "v_cos_f16", "v_cvt_f16_i16", "v_cvt_f16_u16",
            "v_cvt_i16_f16", "v_cvt_u16_f16", "v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16", "v_cvt_f32_f64",
        ];
        let find = |t: crate::tables::Table, n: &str| t.iter().find(|e| e.1 == n).map(|e| e.0 as u32);
        let mut cases: Vec<(&str, Vec<u32>)> = Vec::new();
        for n in names {
            // VOP3 v4 = op(v2, v5[, ...]): VOP3-only, VOP2 (0x100 +) or VOP1 (0x180 +) opcodes.
            let op = find(crate::tables::VOP3, n)
                .or(find(crate::tables::VOP2, n).map(|o| 0x100 + o))
                .or(find(crate::tables::VOP1, n).map(|o| 0x180 + o))
                .unwrap_or_else(|| panic!("{n} not in the tables"));
            cases.push((n, vec![0xD400_0000 | (op << 16) | 4, 0x0412_0502, 0xBF81_0000]));
        }
        for n in ["v_fmamk_f16", "v_fmaak_f16"] {
            // VOP2 v1 = op(v2, v3, K = 1.5 as f16), then s_endpgm.
            let op = find(crate::tables::VOP2, n).unwrap();
            cases.push((n, vec![(op << 25) | (1 << 17) | (3 << 9) | 0x102, 0x3E00, 0xBF81_0000]));
        }
        for (n, words) in cases {
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[0].base_name(), Some(n));
            let plan = crate::analysis::analyze(&code, 2, 0);
            let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
            assert!(!out.warnings.iter().any(|w| w.contains("unsupported")), "{n}: {:?}", out.warnings);
            gaps_dump(&format!("{n}.spv"), &out);
        }
    }

    /// `alu::f64_bits_to_f32`'s steps, run on the CPU: they agree with Rust's own f64 -> f32
    /// conversion (round to nearest even) for every class of input, NaNs by class.
    #[test]
    fn f64_to_f32_rounding_model_matches_rust() {
        fn model(b: u64) -> u32 {
            let hi = (b >> 32) as u32;
            let sign = hi & 0x8000_0000;
            let e64 = (hi >> 20) & 0x7FF;
            let frac = b & ((1 << 52) - 1);
            let mant = frac | if e64 != 0 { 1 << 52 } else { 0 };
            let e32 = e64 as i32 - 896;
            let normal = e32 >= 1;
            let shift = (if normal { 29 } else { 30 - e32 }).min(63) as u32;
            let q = mant >> shift;
            let rem = mant & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            let up = (rem > half || (rem == half && q & 1 == 1)) as u32;
            let ef = if normal { ((e32 - 1) as u32) << 23 } else { 0 };
            let mut field = ef.wrapping_add(q as u32).wrapping_add(up);
            if e32 >= 255 {
                field = 0x7F80_0000;
            }
            if e64 == 0x7FF {
                field = if frac != 0 { 0x7FC0_0000 } else { 0x7F80_0000 };
            }
            field | sign
        }
        let mut vals: Vec<u64> = vec![0, 1, 0x000F_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000, 0x7FF8_0000_0000_0001, 0x7FEF_FFFF_FFFF_FFFF];
        for x in [1.0f64, -2.5, 3.4028234663852886e38, 3.4028235677973366e38, 1.1754943508222875e-38, 1.401298464324817e-45, 7.006492321624085e-46, 7.006492321624087e-46, 2.1019476964872256e-45, 1e-300, 1e300, 0.1, 1.0 / 3.0, 16777217.0, 16777219.0] {
            vals.push(x.to_bits());
            vals.push((-x).to_bits());
        }
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            vals.push(s);
            // Mostly in and near f32's range: exponents 1023 +- 160.
            let e = 863 + (s >> 52) % 320;
            vals.push((s & 0x800F_FFFF_FFFF_FFFF) | (e << 52));
        }
        for b in vals {
            let want = (f64::from_bits(b) as f32).to_bits();
            let got = model(b);
            if f32::from_bits(want).is_nan() {
                assert!(f32::from_bits(got).is_nan() && got >> 31 == want >> 31, "{b:#018x}: {got:#x} vs {want:#x}");
            } else {
                assert_eq!(got, want, "{b:#018x} ({})", f64::from_bits(b));
            }
        }
    }

    /// A v_readlane whose lane is s_ff1 of a mask (a waterfall loop's walk, Ghost of Yotei's
    /// `s_ff1_i32_b64 vcc_lo, s[2:3]` ; `v_readlane_b32 vcc_hi, v7, vcc_lo`) is a first-lane
    /// read of that mask; with the lane SGPR written in between, or a constant lane, it is not.
    #[test]
    fn readlane_of_ff1_reads_the_masks_first_lane() {
        // (s_mov_b64 s2, exec first: the mask is a lane mask.)
        let words = [0xBE82_047E, 0xBEEA_1402, 0xD760_006B, 0x0000_D507, 0x7D84_0EF9, 0x0686_8A6B, 0xBEAA_240A, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_mov_b64", "s_ff1_i32_b64", "v_readlane_b32", "v_cmp_eq_u32", "s_and_saveexec_b64", "s_endpgm"]);
        let r = first_lane_reads_as(&code, true, true);
        assert_eq!(r.get(&0x08), Some(&2), "{r:?}");
        assert_eq!(first_lane_reads_as(&code, false, true).len(), 1);
        // s_mov_b32 vcc_lo, 5 between the s_ff1 and the read: no longer the mask's first lane.
        let w2 = [0xBE82_047E, 0xBEEA_1402, 0xBEEA_0385, 0xD760_006B, 0x0000_D507, 0xBF81_0000];
        let code2 = crate::decode_program(&w2).unwrap();
        assert_eq!(code2[2].base_name(), Some("s_mov_b32"));
        assert!(first_lane_reads_as(&code2, true, true).is_empty());
        // A constant lane (a spill slot): not one.
        let w3 = [0xD760_006B, 0x0001_0707, 0xBF81_0000];
        assert!(first_lane_reads_as(&crate::decode_program(&w3).unwrap(), true, true).is_empty());
        // The scanned register a number (user data as the program got it, a constant, a sum):
        // the read is of that number's lane (review C24).
        assert!(first_lane_reads_as(&code[1..], true, true).is_empty());
        use crate::asm::{Asm, Mods, Src::*};
        let scan = |f: &dyn Fn(&mut Asm), name: &str, wave64: bool| {
            let mut a = Asm::new();
            f(&mut a);
            a.sop1(name, 9, S(8));
            a.vop3("v_readlane_b32", 10, &[V(2), S(9)], Mods::default());
            a.end();
            first_lane_reads_as(&crate::decode_program(&a.words()).unwrap(), wave64, true)
        };
        let number = |f: &dyn Fn(&mut Asm)| scan(f, "s_ff1_i32_b32", false);
        // A wave of 32 scanning a pair, its upper word a constant: one. Half of a wave of 64's
        // mask scanned: not one.
        let pair = |a: &mut Asm| {
            a.sop1("s_mov_b32", 8, S(crate::OP_EXEC_LO));
            a.sop1("s_mov_b32", 9, I(0));
        };
        assert_eq!(scan(&pair, "s_ff1_i32_b64", false).len(), 1);
        assert!(scan(&pair, "s_ff1_i32_b32", true).is_empty());
        assert!(number(&|a| a.sop1("s_mov_b32", 8, I(32))).is_empty());
        assert!(number(&|a| a.sop2("s_add_u32", 8, S(4), I(1))).is_empty());
        // A compare's mask narrowed by EXEC and by a constant, moved and kept through a branch: one.
        let r = number(&|a| {
            a.vopc("v_cmp_lt_u32", I(3), 2);
            a.sop2("s_and_b32", 7, S(crate::OP_VCC_LO), S(crate::OP_EXEC_LO));
            a.sopp("s_cbranch_vccz", 1);
            a.sop2("s_andn2_b32", 7, S(7), I(1));
            a.sop1("s_mov_b32", 8, S(7));
        });
        assert_eq!(r.len(), 1, "{r:?}");
        // A mask's lanes taken one at a time, `m &= m - 1`: still that mask's lanes. Its upper
        // word a constant of 16 bits: one in a wave of 32.
        let r = number(&|a| {
            a.sop1("s_mov_b32", 8, S(crate::OP_EXEC_LO));
            a.sop2("s_add_u32", 7, S(8), I(-1));
            a.sop2("s_and_b32", 8, S(8), S(7));
        });
        assert_eq!(r.len(), 1, "{r:?}");
        let r = scan(
            &|a| {
                a.sop1("s_mov_b32", 8, S(crate::OP_EXEC_LO));
                a.sopk("s_movk_i32", 9, 0);
            },
            "s_ff1_i32_b64",
            false,
        );
        assert_eq!(r.len(), 1, "{r:?}");
        // A number narrowed by a number, and a mask widened by one: not one.
        assert!(number(&|a| a.sop2("s_and_b32", 8, S(4), S(5))).is_empty());
        let r = number(&|a| {
            a.sop2("s_or_b32", 8, S(crate::OP_EXEC_LO), S(4));
        });
        assert!(r.is_empty(), "{r:?}");
        // EXEC restored from a register the proof knows nothing of, then copied and scanned:
        // EXEC holds lanes whatever it got.
        let r = number(&|a| {
            a.sop1("s_mov_b32", crate::OP_EXEC_LO, S(4));
            a.sop1("s_mov_b32", 8, S(crate::OP_EXEC_LO));
        });
        assert_eq!(r.len(), 1, "{r:?}");
        // Mixed on two paths (a number on one): not one.
        let r = number(&|a| {
            a.vopc("v_cmp_lt_u32", I(3), 2);
            a.sop1("s_mov_b32", 8, S(crate::OP_VCC_LO));
            a.sopp("s_cbranch_vccz", 1);
            a.sop2("s_lshl_b32", 8, S(4), I(2));
        });
        assert!(r.is_empty(), "{r:?}");
    }

    /// A waterfall loop's v_readfirstlane in a block not every invocation runs is no divergent
    /// cross-lane operation (`waterfall_read`); one whose value no compare tests still is.
    #[test]
    fn waterfall_readfirstlane_is_not_divergent() {
        // 0x00 v_cmpx_le_i32 0, v0 ; 0x04 s_cbranch_execz 0x20 ; 0x08 v_readfirstlane_b32 s4, v1 ;
        // 0x0c v_cmp_eq_u32 vcc, s4, v1 ; 0x10 s_and_saveexec_b64 s[6:7], vcc ; 0x14 v_mov_b32 v2, s4 ;
        // 0x18 s_xor_b64 exec, exec, s[6:7] ; 0x1c s_cbranch_execnz 0x08 ; 0x20 s_endpgm
        let words = [0x7D26_0080, 0xBF88_0006, 0x7E08_0501, 0x7D84_0204, 0xBE86_246A, 0x7E04_0204, 0x89FE_067E, 0xBF89_FFFA, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names, ["v_cmpx_le_i32", "s_cbranch_execz", "v_readfirstlane_b32", "v_cmp_eq_u32", "s_and_saveexec_b64", "v_mov_b32", "s_xor_b64", "s_cbranch_execnz", "s_endpgm"]);
        assert!(divergent_lane_ops(&code).is_empty(), "{:x?}", divergent_lane_ops(&code));
        // The compare tests v3 instead of v1: no waterfall.
        let mut w2 = words;
        w2[3] = 0x7D84_0604;
        let code = crate::decode_program(&w2).unwrap();
        assert_eq!(divergent_lane_ops(&code), [0x08]);
    }

    /// A whole-wave OR (the title's light walk, [`crate::wavered`]) in a block not every lane
    /// runs keeps a single wave64 in lockstep, unless the device gives subgroups of 64
    /// (`Spec::wave_sg64`): then no lockstep, one subgroup OR-reduce, and the module asks for
    /// them ([`asks_wave_subgroups`]).
    #[test]
    fn wave_or_in_subgroups_of_64_leaves_lockstep() {
        let or = include!("../wavered_or_words.in");
        // v_cmpx_le_i32 0, v0 ; s_cbranch_execz (to the end) ; the reduction ; s_endpgm
        let mut words = vec![0x7D26_0080, 0xBF88_0000 | (or.len() as u32 - 1)];
        words.extend_from_slice(&or);
        let code = crate::decode_program(&words).unwrap();
        assert!(!divergent_lane_ops(&code).is_empty());
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([64, 1, 1]);
        // (Without native waves: with them the single wave is a real one either way.)
        NATIVE_WAVES_HERE.with(|c| c.set(Some(false)));
        let before = translate(&code, &plan, &spec).unwrap();
        assert!(before.lockstep && !asks_wave_subgroups(&before.spirv));
        spec.wave_sg64 = true;
        let after = translate(&code, &plan, &spec).unwrap();
        assert!(!after.lockstep && asks_wave_subgroups(&after.spirv), "{:?}", after.warnings);
        assert!(after.warnings.iter().any(|w| w.contains("1 whole-wave reduction")), "{:?}", after.warnings);
        // (OpGroupNonUniformBitwiseOr, Reduce.)
        let ors = after.spirv.windows(5).filter(|w| w[0] == (6 << 16 | 360) && w[4] == 0).count();
        assert!(ors >= 1, "no subgroup OR-reduce");
        // Several waves (no lockstep without LDS either way): no plan; the reads of lanes 31
        // and 63 are of the wave's lanes in subgroups of 64, asked for (review C34), where they
        // were of the reader's half in subgroups of 32.
        let mut spec2 = cs_spec([128, 1, 1]);
        let halves = |o: &Output| o.warnings.iter().any(|w| w.contains("within the 32-lane subgroup"));
        let narrow = translate(&code, &plan, &spec2).unwrap();
        assert!(halves(&narrow) && !asks_wave_subgroups(&narrow.spirv));
        spec2.wave_sg64 = true;
        let wide = translate(&code, &plan, &spec2).unwrap();
        // (As real waves: each wave a subgroup, every lane of it there.)
        assert!(!halves(&wide) && asks_wave_subgroups(&wide.spirv) && wide.sg_waves, "{:?}", wide.warnings);
    }

    /// (Diagnosis: `WAVE_SG64_DIR=<dir of program .bin>`, `WAVE_SG64_OUT=<dir>`: each program
    /// as a single compute wave64 in subgroups of 64, the modules the plan applies to written
    /// out for `spirv-val`.)
    #[test]
    #[ignore]
    fn probe_wave_sg64_modules() {
        let (Ok(dir), Ok(out)) = (std::env::var("WAVE_SG64_DIR"), std::env::var("WAVE_SG64_OUT")) else { return };
        let (mut n, mut planned) = (0, 0);
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let b = std::fs::read(e.path()).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(code) = crate::decode_program(&w) else { continue };
            let plan = crate::analysis::analyze(&code, 0, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.wave_sg64 = true;
            let Ok(o) = translate(&code, &plan, &spec) else { continue };
            n += 1;
            if !divergent_lane_ops(&code).is_empty() && !asks_wave_subgroups(&o.spirv) {
                let starts = block_starts(&code);
                let structured = !has_pc_ops(&code) && (starts.len() == 1 || matches!(loop_ranges(&code, &starts), Some(loops) if loops.is_empty() || !spec.dispatcher_for_loops));
                let why = wave_subgroup_plan(&spec, &code, structured, &Default::default()).err().unwrap_or("planned, yet not asked");
                println!("refused {}: {why} (lockstep {})", e.path().file_stem().unwrap().to_string_lossy(), o.lockstep);
            }
            if asks_wave_subgroups(&o.spirv) {
                planned += 1;
                let name = e.path().file_stem().unwrap().to_string_lossy().to_string();
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(format!("{out}/{name}.spv"), bytes).unwrap();
            }
        }
        println!("translated {n}, in subgroups of 64: {planned}");
    }

    /// 64-bit s_flbit, packed 16-bit integer math, 16-bit integer min3/max3/med3 and LDS d16
    /// loads translate without "unsupported" warnings (STAR WARS Galactic Racer's compute
    /// programs: a bit walk with s_flbit_i32_b64 left untranslated never ended).
    #[test]
    fn flbit64_pk_int16_med3_16_ds_d16_translate() {
        let mut words = vec![0xBE80_1602, 0xBE80_1802];
        let pk = 0x1906_0702; // v1, v2, v3, v4 with op_sel_hi [1,1,1]
        for op in 0x0..=0xd_u32 {
            words.extend([0xCC00_4001 | op << 16, pk]);
        }
        for op in [0x352_u32, 0x353, 0x355, 0x356, 0x358, 0x359] {
            words.extend([0xD400_0001 | op << 16, 0x0412_0702]);
        }
        for op in 0xa2..=0xa7_u32 {
            words.extend([0xD800_0000 | op << 18, 0x0100_0002]);
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(&names[..2], ["s_flbit_i32_b64", "s_flbit_i32_i64"]);
        assert_eq!(names[2], "v_pk_mad_i16");
        assert_eq!(names[16], "v_min3_i16");
        assert_eq!(names[22], "ds_read_u8_d16");
        assert_eq!(names[27], "ds_read_u16_d16_hi");
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("unsupported")), "{:?}", out.warnings);
        spirv_val(&out.spirv).unwrap();
    }

    /// f16 min/max/min3/max3/med3 and s_trap translate without "unsupported" warnings.
    #[test]
    fn f16_min_max_and_trap_translate() {
        // v_min_f16 v1, v2, v3 ; v_max_f16 v1, v2, v3 ; v_min3_f16 v1, v2, v3, v4 ;
        // v_max3_f16 ... ; v_med3_f16 ... ; s_trap 2 ; s_endpgm
        let w1 = 0x0412_0702;
        let words = [0x7402_0702, 0x7202_0702, 0xD751_0001, w1, 0xD754_0001, w1, 0xD757_0001, w1, 0xBF92_0002, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(&names[..6], ["v_min_f16", "v_max_f16", "v_min3_f16", "v_max3_f16", "v_med3_f16", "s_trap"]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("unsupported")), "{:?}", out.warnings);
        gaps_dump("f16.spv", &out);
    }

    /// v_fma_mix_f32 v21, 1.0, v14, -v10 op_sel:[0,1,1] op_sel_hi:[1,1,1] (Astro Bot's terrain
    /// splat weights, P10 - P0 of f16 halves): the f16 source 1.0 is the constant 1.0, not the
    /// low half (0) of its f32 encoding.
    #[test]
    fn fma_mix_inline_constant_is_f16_value() {
        let words = [0xcc20_7015, 0x9c2a_1cf2, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        let sp = &out.spirv;
        let (mut i, mut one, mut fma_a) = (5, None, Vec::new());
        while i < sp.len() {
            let (op, n) = (sp[i] & 0xFFFF, (sp[i] >> 16) as usize);
            // OpConstant %float 1.0 / OpExtInst %float GLSL.std.450 Fma a b c
            if op == 43 && n == 4 && sp[i + 3] == 1.0f32.to_bits() {
                one.get_or_insert(sp[i + 2]);
            }
            if op == 12 && sp[i + 4] == 50 {
                fma_a.push(sp[i + 5]);
            }
            i += n;
        }
        assert!(one.is_some_and(|c| fma_a.contains(&c)), "Fma operands {fma_a:?}, 1.0 = {one:?}");
    }

    /// f16 and packed f16 arithmetic translate without "unsupported" warnings.
    #[test]
    fn f16_and_packed_f16_arithmetic_translate() {
        // v_add_f16 v1, v2, v3 ; v_mul_f16 ; v_fmac_f16 ; v_fma_f16 v1, v2, v3, v4 ;
        // v_pk_add_f16 v1, v2, v3 ; v_pk_mul_f16 ; v_pk_fma_f16 v1, v2, v3, v4 ; v_pk_fmac_f16 v1, v2, v3 ;
        // v_pk_add_f16 v1, 1.0, v3 op_sel:[1,0] neg_hi:[0,1] ; s_endpgm
        let w1 = 0x0412_0702;
        let words = [
            0x6402_0702, 0x6A02_0702, 0x6C02_0702, 0xD74B_0001, w1, 0xCC0F_4001, 0x1802_0702, 0xCC10_4001, 0x1802_0702, 0xCC0E_4001, 0x1C12_0702,
            0x7802_0702, 0xCC0F_4A01, 0x1802_06F2, 0xBF81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(&names[..9], ["v_add_f16", "v_mul_f16", "v_fmac_f16", "v_fma_f16", "v_pk_add_f16", "v_pk_mul_f16", "v_pk_fma_f16", "v_pk_fmac_f16", "v_pk_add_f16"]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("unsupported")), "{:?}", out.warnings);
    }

    /// image_atomic_add / swap / cmpswap on a 2D storage image: a texel pointer on an R32ui
    /// image, no warnings.
    #[test]
    fn image_atomics_translate() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_atomic_<op> v4, v[0:1], s[0:7] dmask 0x1 dim 2D glc
        let mimg = |o: u32, dmask: u32| [(0x3C << 26) | (o << 18) | (1 << 13) | (dmask << 8) | (1 << 3), 4 << 8];
        let mut words = Vec::new();
        words.extend(mimg(op(MIMG, "image_atomic_add"), 1));
        words.extend(mimg(op(MIMG, "image_atomic_swap"), 1));
        words.extend(mimg(op(MIMG, "image_atomic_cmpswap"), 3));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(&names[..3], ["image_atomic_add", "image_atomic_swap", "image_atomic_cmpswap"]);
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false, order: 0 }).collect();
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        assert!(o.bindings.iter().any(|b| matches!(b.kind, BindingKind::StorageImage(_))));
        let mut ops = Vec::new();
        let mut i = 5;
        while i < o.spirv.len() {
            ops.push(o.spirv[i] & 0xFFFF);
            i += ((o.spirv[i] >> 16) as usize).max(1);
        }
        assert_eq!(ops.iter().filter(|&&x| x == rspirv::spirv::Op::ImageTexelPointer as u32).count(), 3);
        gaps_dump("image_atomics.spv", &o);
    }

    /// 32-bit atomics on a float image (fmax, add on its bits, fmin, cmpswap) with a load and a
    /// store of it: the image declared R32 unsigned (`image_atomic_float_res`, bound through an
    /// R32_UINT view), no warnings, valid SPIR-V; the same program on an unsigned image keeps
    /// its declaration and an image without atomics is not named.
    #[test]
    fn float_image_atomics_on_raw_bits() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mimg = |o: u32, dmask: u32| [(0x3C << 26) | (o << 18) | (1 << 13) | (dmask << 8) | (1 << 3), 4 << 8];
        let mut words = Vec::new();
        words.extend(mimg(op(MIMG, "image_atomic_fmax"), 1));
        words.extend(mimg(op(MIMG, "image_atomic_add"), 1));
        words.extend(mimg(op(MIMG, "image_atomic_fmin"), 1));
        words.extend(mimg(op(MIMG, "image_atomic_cmpswap"), 3));
        words.extend(mimg(op(MIMG, "image_load"), 1));
        words.extend(mimg(op(MIMG, "image_store"), 1));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].name(), Some("image_atomic_fmax"));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 }).collect();
        assert_eq!(image_atomic_float_res(&code, &plan, &spec), 1);
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        spirv_val(&o.spirv).unwrap();
        let m = rspirv::dr::load_words(&o.spirv).unwrap();
        let formats: Vec<_> = m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::TypeImage).map(|i| i.operands[6].clone()).collect();
        assert_eq!(formats, [rspirv::dr::Operand::ImageFormat(spirv::ImageFormat::R32ui)]);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false, order: 0 }).collect();
        assert_eq!(image_atomic_float_res(&code, &plan, &spec), 0);
        let k = words.len() - 5;
        let code2 = crate::decode_program(&words[k..]).unwrap();
        let plan2 = crate::analysis::analyze(&code2, 8, 0);
        spec.resources = plan2.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 }).collect();
        assert_eq!(image_atomic_float_res(&code2, &plan2, &spec), 0);
    }

    /// A work item stored, s_waitcnt_vscnt, the atomic that publishes it: a device memory barrier
    /// between the two.
    #[test]
    fn a_store_wait_orders_the_publishing_atomic() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mimg = |o: u32| [(0x3C << 26) | (o << 18) | (1 << 13) | (1 << 8) | (1 << 3), 4 << 8];
        let mut words = Vec::new();
        words.extend(mimg(op(MIMG, "image_store")));
        // s_waitcnt_vscnt null, 0
        words.push(0xBBFD_0000);
        words.extend(mimg(op(MIMG, "image_atomic_add")));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_waitcnt_vscnt"));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false, order: 0 }).collect();
        let o = translate(&code, &plan, &spec).unwrap();
        let mut ops = Vec::new();
        let mut i = 5;
        while i < o.spirv.len() {
            ops.push(o.spirv[i] & 0xFFFF);
            i += ((o.spirv[i] >> 16) as usize).max(1);
        }
        use rspirv::spirv::Op;
        let at = |x: Op| ops.iter().position(|&o| o == x as u32);
        let (w, b, a) = (at(Op::ImageWrite), at(Op::MemoryBarrier), at(Op::AtomicIAdd));
        assert!(w.is_some() && w < b && b < a, "{w:?} {b:?} {a:?}");
    }

    /// v_cvt_f16_f32 writes one half of its destination and keeps the other, in the translation
    /// (the mask of the kept half is in the module) and in the interpreter.
    #[test]
    fn cvt_f16_f32_keeps_the_other_half() {
        let words = [
            0x7e02_02ff, 0x1234_5678, // v_mov_b32 v1, 0x12345678
            0x7e02_14f2,              // v_cvt_f16_f32 v1, 1.0
            0x7e00_0280,              // v_mov_b32 v0, 0
            0xd834_0000, 0x0000_0100, // ds_write_b32 v0, v1
            0xbf81_0000,              // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].base_name(), Some("v_cvt_f16_f32"));
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([4, 1, 1]);
        spec.cs_rsrc2 = 1 << 15;
        let o = translate(&code, &plan, &spec).unwrap();
        let mut i = 5;
        let mut kept = false;
        while i < o.spirv.len() {
            let n = ((o.spirv[i] >> 16) as usize).max(1);
            kept |= o.spirv[i] & 0xFFFF == rspirv::spirv::Op::Constant as u32 && n == 4 && o.spirv[i + 3] == 0xFFFF_0000;
            i += n;
        }
        assert!(kept, "the high half is not kept");
        struct NoMem;
        impl crate::emu::Env for NoMem {
            fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
                false
            }
            fn write(&mut self, _: u64, _: &[u8]) {}
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
                None
            }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
        }
        let mut env = NoMem;
        let launch = crate::emu::Launch { wave64: false, local_size: [4, 1, 1], rsrc2: 0, user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 16, code_base: 0, float_mode: 0xC0, probe: None };
        let v1 = std::cell::Cell::new(0u32);
        let mut g = crate::emu::Group::new(&code, &mut env, launch);
        g.trace = Some(Box::new(|_, _, _, v| v1.set(v[1][0])));
        g.run(1000).unwrap();
        drop(g);
        assert_eq!(v1.get(), 0x1234_3C00);
    }

    /// Held by the tests that set the process-wide `set_image_int64_atomics`.
    static INT64_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// 64-bit image atomics (umax dmask 0x3, swap, cmpswap dmask 0xF; a visibility buffer's
    /// depth-and-id max) with `image_int64_atomics`: an R64ui image, 64-bit texel pointers and
    /// atomics, loads and stores of 64-bit texels, valid SPIR-V; without it, the 32-bit form as
    /// before.
    #[test]
    fn image_atomics_64bit_translate() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mimg = |o: u32, dmask: u32| [(0x3C << 26) | (o << 18) | (1 << 13) | (dmask << 8) | (1 << 3), 4 << 8];
        let mut words = Vec::new();
        words.extend(mimg(op(MIMG, "image_atomic_umax"), 3));
        words.extend(mimg(op(MIMG, "image_atomic_swap"), 3));
        words.extend(mimg(op(MIMG, "image_atomic_cmpswap"), 0xF));
        // (A load and a store of the same image: its R64 texel as two dwords.)
        words.extend(mimg(op(MIMG, "image_load"), 3));
        words.extend(mimg(op(MIMG, "image_store"), 3));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert!(code[..3].iter().all(is_image_atomic64));
        assert_eq!(code[3].name(), Some("image_load"));
        assert_eq!(code[4].name(), Some("image_store"));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Uint, depth: false, order: 0 }).collect();
        let _switch = INT64_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
        set_image_int64_atomics(true);
        let o = translate(&code, &plan, &spec);
        let mask = image_atomic64_res(&code, &plan, &spec);
        let native = atomic64_fallbacks(&code, &plan, &spec);
        set_image_int64_atomics(false);
        // (Counted where the device lacks them: the three atomics, not the load and store.)
        assert_eq!((native, atomic64_fallbacks(&code, &plan, &spec)), ([0; 3], [0, 0, 3]));
        let o = o.unwrap();
        assert_ne!(mask, 0);
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let mut caps = Vec::new();
        let mut i = 5;
        while i < o.spirv.len() {
            if o.spirv[i] & 0xFFFF == rspirv::spirv::Op::Capability as u32 {
                caps.push(o.spirv[i + 1]);
            }
            i += ((o.spirv[i] >> 16) as usize).max(1);
        }
        assert!(caps.contains(&(rspirv::spirv::Capability::Int64ImageEXT as u32)));
        spirv_val(&o.spirv).unwrap();
        gaps_dump("image_atomics64.spv", &o);
    }

    /// Metal's 64-bit image atomics (`image_int64_minmax`): a maximum that returns nothing is one
    /// marked 64-bit write; one that returns the old value, or shares its image with an exchange,
    /// stays on the low 32 bits and is counted.
    #[test]
    fn image_atomic64_minmax_only() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |n: &str| MIMG.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mimg = |n: &str, glc: u32| [(0x3C << 26) | (op(n) << 18) | (glc << 13) | (3 << 8) | (1 << 3), 4 << 8];
        let run = |insts: &[[u32; 2]], class: NumClass| {
            let mut words: Vec<u32> = insts.iter().flatten().copied().collect();
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class, depth: false, order: 0 }).collect();
            let o = translate(&code, &plan, &spec).unwrap();
            spirv_val(&o.spirv).unwrap();
            let (mut writes, mut atomics, mut i) = (0, 0, 5);
            while i < o.spirv.len() {
                let op = o.spirv[i] & 0xFFFF;
                writes += (op == Op::ImageWrite as u32) as u32;
                atomics += (op == Op::AtomicUMax as u32 || op == Op::AtomicExchange as u32) as u32;
                i += ((o.spirv[i] >> 16) as usize).max(1);
            }
            (image_atomic64_res(&code, &plan, &spec), atomic64_fallbacks(&code, &plan, &spec)[2], writes, atomics)
        };
        let _switch = INT64_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
        set_image_int64_minmax(true);
        set_image_int64_atomics(true);
        let max = run(&[mimg("image_atomic_umax", 0)], NumClass::Uint);
        let float = run(&[mimg("image_atomic_umax", 0)], NumClass::Float);
        let returned = run(&[mimg("image_atomic_umax", 1)], NumClass::Uint);
        let shared = run(&[mimg("image_atomic_umax", 0), mimg("image_atomic_swap", 0)], NumClass::Uint);
        set_image_int64_atomics(false);
        set_image_int64_minmax(false);
        assert_eq!(max, (1, 0, 1, 0));
        assert_eq!(float, (1, 0, 1, 0));
        assert_eq!(returned, (0, 1, 0, 1));
        assert_eq!(shared, (0, 2, 0, 2));
    }

    /// A 64-bit umax on a float image (32_32_FLOAT: motion vectors kept by a depth in the high
    /// dword): the same R64ui image and atomic as on an integer one, none left out.
    #[test]
    fn image_atomic64_on_a_float_image() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let umax = MIMG.iter().find(|(_, x)| x.split('/').next() == Some("image_atomic_umax")).unwrap().0 as u32;
        let words = [(0x3C << 26) | (umax << 18) | (3 << 8) | (1 << 3), 4 << 8, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        assert!(is_image_atomic64(&code[0]));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 }).collect();
        let _switch = INT64_SWITCH.lock().unwrap_or_else(|e| e.into_inner());
        set_image_int64_atomics(true);
        let o = translate(&code, &plan, &spec);
        set_image_int64_atomics(false);
        let o = o.unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let (mut r64, mut umaxes) = (false, 0);
        let mut i = 5;
        while i < o.spirv.len() {
            let op = o.spirv[i] & 0xFFFF;
            r64 |= op == Op::TypeImage as u32 && o.spirv[i + 8] == rspirv::spirv::ImageFormat::R64ui as u32;
            umaxes += (op == Op::AtomicUMax as u32) as u32;
            i += ((o.spirv[i] >> 16) as usize).max(1);
        }
        assert!(r64, "the image is not declared R64ui");
        assert_eq!(umaxes, 1);
        spirv_val(&o.spirv).unwrap();
    }

    /// D16 formatted buffer loads and stores (two 16-bit halves per VGPR; `_hi` the high half of
    /// one) translate without warnings and validate, with the format in the spec (a float and an
    /// integer one) and read from the V# when the program runs.
    #[test]
    fn d16_buffer_formats() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        let mut words = Vec::new();
        for (n, vd, s) in [
            ("buffer_load_format_d16_xyzw", 4, 0),
            ("buffer_load_format_d16_hi_x", 6, 0),
            ("buffer_load_format_d16_x", 7, 0),
            ("buffer_load_format_d16_xy", 8, 0),
            ("buffer_load_format_d16_xyz", 9, 0),
            ("buffer_store_format_d16_xyzw", 4, 4),
            ("buffer_store_format_d16_x", 6, 4),
            ("buffer_store_format_d16_hi_x", 6, 4),
            ("buffer_store_dword", 7, 4),
            ("buffer_store_dword", 8, 4),
            ("buffer_store_dwordx2", 9, 4),
        ] {
            words.extend(mubuf(op(MUBUF, n), 0, vd, s));
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names[1], "buffer_load_format_d16_hi_x");
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        // 71 RGBA16 FLOAT, 69 RGBA16 UINT, 61 RGBA8 SINT (gfx10 ids), and the run-time format.
        for format in [71, 69, 61, FORMAT_RT] {
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Global => ResSpec::Global,
                    _ if r.formatted => ResSpec::Buffer { format, dst_sel: 0xFAC },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            let o = translate(&code, &plan, &spec).unwrap();
            assert!(o.warnings.is_empty(), "format {format}: {:?}", o.warnings);
            spirv_val(&o.spirv).unwrap();
        }
    }

    /// The V#'s swizzle applies to buffer_load_format, not to tbuffer_load_format (its format is
    /// the instruction's): through a V# of swizzle (x, 0, 0, 0) a typed load still gives y.
    #[test]
    fn typed_buffer_loads_ignore_the_swizzle() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // Format 24 (16_16 SNORM), v1 = index, v[2:3] = data, s[0:3] = V#.
        let data = 1 | 2 << 8 | 0x80 << 24;
        let mtbuf = [(0x3A << 26) | (24 << 19) | (op(MTBUF, "tbuffer_load_format_xy") << 16) | (1 << 13), data];
        let mubuf = [(0x38 << 26) | (op(MUBUF, "buffer_load_format_xy") << 18) | (1 << 13), data];
        let spirv = |words: [u32; 2], name: &str, dst_sel: u16| {
            // The data kept live: stored raw through the same V#.
            let store = [(0x38 << 26) | (op(MUBUF, "buffer_store_dwordx2") << 18) | (1 << 13), data];
            let code = crate::decode_program(&[words[0], words[1], store[0], store[1], 0xBF81_0000]).unwrap();
            assert_eq!(code[0].base_name(), Some(name));
            let plan = crate::analysis::analyze(&code, 4, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 4;
            spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 24, dst_sel }).collect();
            let o = translate(&code, &plan, &spec).unwrap();
            assert!(o.warnings.is_empty(), "{:?}", o.warnings);
            o.spirv
        };
        let t = |sel| spirv(mtbuf, "tbuffer_load_format_xy", sel);
        let m = |sel| spirv(mubuf, "buffer_load_format_xy", sel);
        assert_eq!(t(0x4), t(0xFAC), "a typed load is swizzled");
        assert_ne!(m(0x4), m(0xFAC), "a formatted load is not swizzled");
        assert_eq!(t(0xFAC), m(0xFAC), "the same format reads the same");
    }

    /// Buffer loads with LDS (the dword goes to LDS at M0 + offset + lane * 4) and with TFE (a
    /// zero status VGPR after the data) translate without warnings.
    #[test]
    fn buffer_loads_with_lds_and_tfe() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, lds: bool, tfe: bool| [(0x38 << 26) | (opc << 18) | (1 << 13) | ((lds as u32) << 16) | 8, 4 << 8 | 0x80 << 24 | (tfe as u32) << 23];
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_dword"), true, false));
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xy"), false, true));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 4;
        spec.cs_rsrc2 = 4 << 15; // 512 dwords of LDS
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        gaps_dump("buffer_lds_tfe.spv", &o);
        assert_eq!(super::mem::load_dwords_for_test("buffer_load_format_d16_xyzw"), Some(2));
        assert_eq!(super::mem::load_dwords_for_test("tbuffer_load_format_xyz"), Some(3));
        assert_eq!(super::mem::load_dwords_for_test("buffer_load_dwordx4"), Some(4));
        assert_eq!(super::mem::load_dwords_for_test("buffer_load_sbyte"), Some(1));
    }

    /// f64 arithmetic (Ghost of Yotei's (a * b) / c - b in doubles: v_cvt_f64_i32, v_rcp_f64,
    /// v_mul_f64, v_fma_f64 with a negated source, then v_cvt_f32_f64; a compare with 0) with `float64`: Float64
    /// operations, no warnings, valid SPIR-V; without it the same in integers, and no Float64.
    #[test]
    fn f64_arithmetic() {
        let words = [0x7E06_0907, 0x7E0A_0901, 0x7E02_090A, 0x7E06_5F03, 0xD565_0005, 0x0002_0305, 0xD54C_0001, 0x8406_0705, 0x7E02_1F01, 0xD422_006B, 0x0000_C880, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names, ["v_cvt_f64_i32", "v_cvt_f64_i32", "v_cvt_f64_i32", "v_rcp_f64", "v_mul_f64", "v_fma_f64", "v_cvt_f32_f64", "v_cmp_eq_f64", "s_endpgm"]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = cs_spec([64, 1, 1]);
        set_float64(true);
        let o = translate(&code, &plan, &spec);
        set_float64(false);
        let o = o.unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        spirv_val(&o.spirv).unwrap();
        let m = rspirv::dr::load_words(&o.spirv).unwrap();
        assert!(m.capabilities.iter().any(|i| i.operands[0] == rspirv::dr::Operand::Capability(spirv::Capability::Float64)));
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        spirv_val(&o.spirv).unwrap();
        let m = rspirv::dr::load_words(&o.spirv).unwrap();
        assert!(!m.capabilities.iter().any(|i| i.operands[0] == rspirv::dr::Operand::Capability(spirv::Capability::Float64)));
    }

    /// 64-bit LDS atomics (add and subtract with the low dword's carry into the high one, the
    /// bitwise ones dword by dword) translate without warnings and validate, in the workgroup
    /// array and over device memory.
    #[test]
    fn lds_atomics_64() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let ds = |opc: u32, addr: u32, data: u32, vdst: u32| [(0x36 << 26) | (opc << 18) | 16, addr | data << 8 | vdst << 24];
        let mut words = Vec::new();
        let locked = ["ds_min_u64", "ds_max_rtn_u64", "ds_min_rtn_i64", "ds_max_i64", "ds_wrxchg_rtn_b64", "ds_cmpst_b64", "ds_cmpst_rtn_b64"];
        for n in ["ds_add_u64", "ds_sub_u64", "ds_or_b64", "ds_and_b64", "ds_xor_b64", "ds_add_rtn_u64", "ds_or_rtn_b64"].into_iter().chain(locked) {
            words.extend(ds(op(DS, n), 0, 2, 4));
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[5].base_name(), Some("ds_add_rtn_u64"));
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.cs_rsrc2 = 16 << 15;
        // (The last: no room for the locks.)
        for (dev, size) in [(false, 16), (true, 16), (false, 64)] {
            spec.cs_rsrc2 = size << 15;
            spec.lds_device = dev;
            let o = translate(&code, &plan, &spec).unwrap();
            assert!(o.warnings.is_empty(), "{:?}", o.warnings);
            spirv_val(&o.spirv).unwrap();
        }
    }

    /// LDS over the device's workgroup memory (`Spec::lds_device`): no workgroup array, the
    /// slices buffer bound instead, DS ops and the program's return through it; without the flag
    /// the same program declares its (clamped) workgroup array.
    #[test]
    fn device_memory_lds() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let ds = |opc: u32, addr: u32, data: u32, vdst: u32| [(0x36 << 26) | (opc << 18) | 16, addr | data << 8 | vdst << 24];
        let mut words = Vec::new();
        words.extend(ds(op(DS, "ds_write_b32"), 0, 1, 0)); // LDS[v0 + 16] = v1
        words.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
        words.push(0xBF8A_0000); // s_barrier
        words.extend(ds(op(DS, "ds_read_b32"), 0, 0, 2)); // v2 = LDS[v0 + 16]
        words.extend(ds(op(DS, "ds_add_u32"), 0, 2, 0));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.cs_rsrc2 = 96 << 15; // 48 KiB of LDS
        spec.lds_device = true;
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        assert!(o.bindings.iter().any(|b| b.kind == BindingKind::LdsSlices));
        gaps_dump("lds_device.spv", &o);
        let m = rspirv::dr::load_words(&o.spirv).unwrap();
        let wg_arrays = |m: &rspirv::dr::Module| {
            m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.operands.first() == Some(&rspirv::dr::Operand::StorageClass(StorageClass::Workgroup))).count()
        };
        // (The translation's own small array, the slot and whether it was taken.)
        assert_eq!(wg_arrays(&m), 3);
        spec.lds_device = false;
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(!o.bindings.iter().any(|b| b.kind == BindingKind::LdsSlices));
        assert_eq!(wg_arrays(&rspirv::dr::load_words(&o.spirv).unwrap()), 2);
    }

    /// v_interp_mov_f32 of P10 / P20 (cs 0x100cc3d100's foliage alpha test:
    /// P10, P0, P20 of attribute 0): that attribute is read per vertex; a
    /// lone P0 read (a flat value) is not.
    #[test]
    fn per_vertex_attributes() {
        let code = crate::decode_program(&[0xc80e0000, 0xc80a0002, 0xc8120001, 0xbf810000]).unwrap();
        assert_eq!(per_vertex_attrs(&code).into_iter().collect::<Vec<_>>(), vec![0]);
        let code = crate::decode_program(&[0xc80a0002, 0xbf810000]).unwrap();
        assert!(per_vertex_attrs(&code).is_empty());
    }

    /// Wave-mask mode (one wave, LDS): the compare whose mask is counted
    /// gets a ballot (two subgroup ORs), the one only selected from does
    /// not; the module parses.
    #[test]
    fn wave_mask_ballots_only_whole_reads() {
        use crate::tables::*;
        let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let vopc = |o: u32, s0: u32, v1: u32| (0x3E << 25) | (o << 17) | (v1 << 9) | s0;
        let words = [
            vopc(op(VOPC, "v_cmp_gt_u32"), 0xA0, 0),                              // vcc = 32 > v0
            (0x17D << 23) | (4 << 16) | (op(SOP1, "s_bcnt1_i32_b64") << 8) | 106, // s4 = popcount(vcc)
            vopc(op(VOPC, "v_cmp_lt_f32"), 256, 1),                               // vcc = v0 < v1
            (op(VOP2, "v_cndmask_b32") << 25) | (2 << 17) | (1 << 9) | 256,       // v2 = vcc ? v1 : v0
            (0x3F << 25) | (3 << 17) | (op(VOP1, "v_mov_b32") << 9) | 4,          // v3 = s4
            (0x36 << 26) | (op(DS, "ds_write_b32") << 18),                        // ds_write_b32 v0, v3
            3 << 8,
            0xBF81_0000, // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(crate::wavemask::complete_masks(&code, true).into_iter().collect::<Vec<_>>(), vec![code[0].pc]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.cs_rsrc2 = 1 << 15;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let ors = loader.module().functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::GroupNonUniformBitwiseOr).count();
        assert_eq!(ors, 2);
    }

    /// The counting kernel (cs 0x10088aa500) sums the class masks with DPP
    /// and v_readlane; its lane 0 adds the wave's total: no election.
    #[test]
    fn lane0_election_not_for_wave_sums() {
        let Some(words) = crate::title_words("count_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        assert!(lane0_elections(&code, &cs_spec([8, 8, 1])).is_empty());
    }

    /// A wave32 pixel program's whole-wave minimum is one subgroup reduction (OpGroupNonUniformUMin):
    /// its lanes without a fragment are absent from the subgroup, and read step by step they gave 0,
    /// a minimum no lane of the walk has.
    #[test]
    fn wave32_pixel_reductions_are_subgroup_reductions() {
        let code = crate::decode_program(&crate::wavered::tests::MIN32).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let spec = Spec { wave64: false, ..ps_spec(&[]) };
        let out = translate(&code, &plan, &spec).unwrap();
        let (mut i, mut mins) = (5, 0);
        while i < out.spirv.len() {
            mins += (out.spirv[i] & 0xFFFF == 354) as u32;
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        assert_eq!(mins, 1, "{:?}", out.warnings);
    }

    /// The reduction can be observable, rather than only choosing list traversal order.
    #[test]
    fn a_vertex_minimum_over_other_vertices_reaches_the_position() {
        use crate::asm::{Asm, Src::*};
        let mut prefix = Asm::new();
        prefix.sop1("s_mov_b32", 73, I(-1));
        prefix.sop1("s_mov_b32", 80, I(-1));
        // stage_inputs supplies VertexIndex in v5. All lanes contribute their own index.
        prefix.vop1("v_mov_b32", 76, V(5));
        let mut base = prefix.words();
        base.extend_from_slice(&crate::wavered::tests::MIN32[..22]);

        // Independently run the console reduction with vertex indices 0..31 as input.
        // The compute interpreter initializes v0 with the lane index; seed vertex input v5.
        let mut seed = Asm::new();
        seed.vop1("v_mov_b32", 5, V(0));
        let reference: Vec<_> = seed.words().into_iter().chain(base.iter().copied())
            .chain([0xbf810000]).collect();
        let reference = crate::decode_program(&reference).unwrap();
        struct NoMem;
        impl crate::emu::Env for NoMem {
            fn read(&mut self, _: u64, _: &mut [u8]) -> bool { false }
            fn write(&mut self, _: u64, _: &[u8]) { panic!("no memory operation expected") }
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> { None }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
        }
        let mut env = NoMem;
        let launch = crate::emu::Launch { wave64: false, local_size: [32, 1, 1], rsrc2: 0,
            user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 0, code_base: 0,
            float_mode: 0xC0, probe: None };
        let last = std::cell::Cell::new((u32::MAX, u32::MAX));
        let mut group = crate::emu::Group::new(&reference, &mut env, launch);
        group.trace = Some(Box::new(|_, _, regs, values| last.set((regs[74], values[76][31]))));
        group.run(1000).unwrap();
        drop(group);
        assert_eq!(last.get(), (0, 31), "whole-wave minimum 0 differs from lane31's own31");

        // The minimum is the exported position's X, so another lane's minimum matters.
        let mut result = Asm::new();
        result.vop1("v_mov_b32", 0, S(74));
        result.vop1("v_cvt_f32_u32", 0, V(0));
        result.vop1("v_mov_b32", 1, I(0));
        result.vop1("v_mov_b32", 2, I(0));
        result.vop1("v_mov_b32", 3, L(0x3f800000));
        base.extend(result.words());
        base.extend([0xf80008cf, 0x03020100, 0xbf810000]);
        let code = crate::decode_program(&base).unwrap();
        let sections = crate::wavered::find(&code, false);
        assert_eq!(sections.len(), 1);
        assert!(crate::wavered::partials_dead(&code, &sections[0]));
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([32, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.user_base = 8;
        spec.wave64 = false;
        VS_FIRST_LANE_TEST.with(|c| c.set(Some(true)));
        VS_REDUCTIONS_TEST.with(|c| c.set(Some(true)));
        let out = translate(&code, &plan, &spec);
        VS_FIRST_LANE_TEST.with(|c| c.set(None));
        VS_REDUCTIONS_TEST.with(|c| c.set(None));
        let out = out.unwrap();
        spirv_val(&out.spirv).unwrap();
        eprintln!("observable vertex minimum: console=0, lane31 input=31; warnings={:?}", out.warnings);
        assert!(!out.warnings.iter().any(|w| w.contains("whole-wave reduction(s) as the lane's own value")),
            "a minimum over other vertex indices escapes into position, no uniformity/use proof");
    }

    /// `DS_VS_REDUCTIONS`, whom it would touch: the vertex programs of the games' stores
    /// (`DS_COUNT_CODES`: a folder with a `<game>.code` each, as `shader-specs.code`) in which a
    /// whole-wave reduction is recognised, by wave size.
    #[test]
    #[ignore = "a count; needs the games' shader stores"]
    fn count_vertex_reductions() {
        let dir = std::env::var("DS_COUNT_CODES").unwrap_or("/target/vertex-codes".into());
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).collect();
        files.sort();
        assert!(!files.is_empty());
        for f in files {
            let raw = std::fs::read(&f).unwrap();
            let game = f.file_stem().unwrap().to_string_lossy().into_owned();
            let (mut at, mut n, mut bad, mut mesh, mut lanes, mut hits) = (0, 0, 0, 0, 0, 0);
            while at + 12 <= raw.len() {
                let hash = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
                let len = 4 * u32::from_le_bytes(raw[at + 8..at + 12].try_into().unwrap()) as usize;
                let words: Vec<u32> = raw[at + 12..at + 12 + len].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
                at += 12 + len;
                n += 1;
                let Ok(code) = crate::decode_program(&words) else {
                    bad += 1;
                    continue;
                };
                let prims = mesh::makes_primitives(&code);
                mesh += prims as u32;
                lanes += code.iter().any(|i| matches!(i.base_name(), Some("v_readlane_b32" | "v_permlanex16_b32" | "v_permlane16_b32")) || matches!(i.ext, crate::Ext::Dpp16(_))) as u32;
                for wave64 in [false, true] {
                    let all = crate::wavered::find(&code, wave64);
                    let taken: Vec<_> = all.iter().filter(|s| crate::wavered::partials_dead(&code, s) && result_scc_ok(&code, s)).collect();
                    if !all.is_empty() {
                        hits += 1;
                        println!("COUNT HIT {game} {hash:016x} wave {} instructions {} own primitives {prims}: found {}, taken {:?}", if wave64 { 64 } else { 32 }, code.len(), all.len(), taken.iter().map(|s| (s.op, format!("{:#x}", code[s.result].pc))).collect::<Vec<_>>());
                    }
                }
            }
            println!("COUNT {game}: {n} vertex programs, {bad} not decoded, {mesh} making primitives, {lanes} with cross-lane steps, {hits} hits");
        }
    }

    /// A vertex program with nothing to shorten is translated word for word as with the switch off
    /// (a type declared for nothing made 189 of GTA VI's vertex programs new to the driver).
    #[test]
    fn a_vertex_program_without_a_proved_list_stays_word_for_word() {
        use crate::asm::{Asm, Mods, Src::*};
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 1, I(0));
        a.vop3("v_add_f32", 2, &[V(1), V(1)], Mods::default());
        a.sopp("s_endpgm", 0);
        for words in [a.words(), crate::wavered::tests::MIN32.to_vec()].into_iter().chain((1..=15).map(|change| crate::wavered::tests::sentinel_walk_words(false, change))) {
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([32, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.user_base = 8;
            spec.wave64 = false;
            spec.resources = vec![ResSpec::Buffer { format: 20, dst_sel: 0xFAC }; plan.resources.len()];
            let [off, on] = [false, true].map(|enabled| {
                VS_FIRST_LANE_TEST.with(|c| c.set(Some(true)));
                VS_REDUCTIONS_TEST.with(|c| c.set(Some(enabled)));
                let out = translate(&code, &plan, &spec);
                VS_FIRST_LANE_TEST.with(|c| c.set(None));
                VS_REDUCTIONS_TEST.with(|c| c.set(None));
                out.unwrap().spirv
            });
            assert!(off == on, "{} and {} words", off.len(), on.len());
        }
    }

    /// The own-lane shortcut needs a proved bounded list walk, not just dead reduction partials.
    #[test]
    fn a_vertex_stages_proved_list_minimum_is_the_lanes_own_value() {
        for (words, expected, wide) in [(crate::wavered::tests::list_walk_words(0), true, false), (crate::wavered::tests::MIN32.to_vec(), false, false), (crate::wavered::tests::sentinel_walk_words(false, 0), true, false), (crate::wavered::tests::sentinel_walk_words(true, 0), true, true)] {
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([32, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.user_base = 8;
            spec.wave64 = wide;
            spec.resources = vec![ResSpec::Buffer { format: 20, dst_sel: 0xFAC }; plan.resources.len()];
            for enabled in [false, true] {
                VS_FIRST_LANE_TEST.with(|c| c.set(Some(true)));
                VS_REDUCTIONS_TEST.with(|c| c.set(Some(enabled)));
                let out = translate(&code, &plan, &spec);
                VS_FIRST_LANE_TEST.with(|c| c.set(None));
                VS_REDUCTIONS_TEST.with(|c| c.set(None));
                let out = out.unwrap();
                spirv_val(&out.spirv).unwrap();
                assert_eq!(out.warnings.iter().any(|w| w.contains("whole-wave reduction(s) as the lane's own value")), enabled && expected, "{:?}", out.warnings);
            }
        }
    }

    #[test]
    fn wave32_pixel_reduction_waits_preserve_dead_scc_proof() {
        use crate::asm::Asm;
        let source = crate::wavered::tests::MIN32;
        // The last two instructions overwrite SCC, then finish. Put waits before that write.
        let split = source.len() - 2;
        let count = |words: &[u32]| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let spec = Spec {
                wave64: false,
                ..ps_spec(&[])
            };
            let out = translate(&code, &plan, &spec).unwrap();
            let mut at = 5;
            let mut reductions = 0;
            while at < out.spirv.len() {
                reductions +=
                    ((out.spirv[at] & 0xffff) == spirv::Op::GroupNonUniformUMin as u32) as u32;
                at += (out.spirv[at] >> 16) as usize;
            }
            reductions
        };
        let mut gap = Asm::new();
        gap.sopp("s_waitcnt", 0);
        gap.sopp("s_nop", 0);
        let mut words = source[..split].to_vec();
        words.extend(gap.words());
        words.extend_from_slice(&source[split..]);
        assert_eq!(
            count(&words),
            1,
            "a wait before SCC is overwritten must not lose the reduction"
        );
        let mut branch = Asm::new();
        branch.sopp("s_waitcnt", 0);
        branch.sopp("s_cbranch_scc0", 1);
        let mut words = source[..split].to_vec();
        words.extend(branch.words());
        words.extend_from_slice(&source[split..]);
        assert_eq!(
            count(&words),
            0,
            "a real read of the minimum's SCC must still refuse replacement"
        );
    }

    fn reduction_scc_gap(name: &str, immediate: u16) -> bool {
        use crate::asm::{Asm, Src::*};
        let source = crate::wavered::tests::MIN32;
        let split = source.len() - 2;
        let mut gap = Asm::new();
        gap.sopp(name, immediate);
        if name == "s_clause" {
            // A valid two-instruction VMEM clause, with destinations outside the reduction.
            gap.mubuf("buffer_load_dword", 120, 0, 16, I(0), 0, false, false);
            gap.mubuf("buffer_load_dword", 121, 0, 16, I(0), 4, false, false);
        }
        let mut words = source[..split].to_vec();
        words.extend(gap.words());
        words.extend_from_slice(&source[split..]);
        let code = crate::decode_program(&words).unwrap();
        let section = crate::wavered::find(&code, false)
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(section.op, crate::wavered::RedOp::MinU);
        let hint = &code[section.result + 1];
        assert_eq!(hint.base_name(), Some(name));
        assert!(!crate::uniform::writes_scc(hint));
        result_scc_ok(&code, &section)
    }
    #[test]
    fn reduction_scc_scan_crosses_instruction_prefetch() {
        assert!(reduction_scc_gap("s_inst_prefetch", 0));
    }
    #[test]
    fn reduction_scc_scan_crosses_memory_clause() {
        assert!(reduction_scc_gap("s_clause", 1));
    }
    #[test]
    fn reduction_scc_scan_crosses_dependency_wait() {
        assert!(reduction_scc_gap("s_waitcnt_depctr", 0xffff));
    }
    #[test]
    fn integer_reduction_scc_scan_crosses_round_mode() {
        assert!(reduction_scc_gap("s_round_mode", 0));
    }
    #[test]
    fn integer_reduction_scc_scan_crosses_denorm_mode() {
        assert!(reduction_scc_gap("s_denorm_mode", 0));
    }

    /// What a minimum leaves in SCC is followed through branches (Black Flag's terrain: a loop over
    /// material ids that branches on EXEC right after its minimum): dead where each way writes it
    /// first, or ends; read on one way, it still refuses.
    #[test]
    fn reduction_scc_scan_follows_branches() {
        use crate::asm::{Asm, Src::*};
        let source = crate::wavered::tests::MIN32;
        let split = source.len() - 2;
        let ok = |tail: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            tail(&mut a);
            let mut words = source[..split].to_vec();
            words.extend(a.words());
            let code = crate::decode_program(&words).unwrap();
            let section = crate::wavered::find(&code, false).into_iter().next().unwrap();
            result_scc_ok(&code, &section)
        };
        let program = |branch: &'static str, taken: &'static str| {
            move |a: &mut Asm| {
                a.sopp(branch, 2); // to `taken`
                a.sop2("s_lshl_b32", 90, S(91), I(7)); // writes SCC
                a.sopp("s_endpgm", 0);
                a.sop2(taken, 92, S(91), S(91));
                a.sopp("s_endpgm", 0);
            }
        };
        assert!(ok(&program("s_cbranch_execz", "s_add_u32")));
        assert!(ok(&program("s_cbranch_execz", "s_mul_i32")), "the program ends without a read");
        assert!(!ok(&program("s_cbranch_execz", "s_addc_u32")));
        assert!(!ok(&program("s_cbranch_scc0", "s_add_u32")));
        assert!(!ok(&|a: &mut Asm| {
            a.sop2("s_mul_i32", 92, Code(crate::OP_SCC), S(91));
            a.sopp("s_endpgm", 0);
        }));
    }

    /// A wave64 pixel program reading lane 63 of a lane-dependent VGPR (v_readlane_b32 s4, v0, 63;
    /// v_mov_b32 v1, s4; exp mrt0 v1 x4 done vm): its module asks for subgroups of 64
    /// (`WAVE_SUBGROUPS_MARK`), reads the lane through the subgroup's size (exact in one of 64,
    /// the 32-lane subgroup's lane 31 in one of 32), without the 32-lane warning. The same read
    /// of a value every lane holds (v0 from s0 first), a wave32 program and a compute program ask
    /// for nothing. `RDNA_WAVE_SG_DUMP=<dir>`: the module written there for spirv-val.
    #[test]
    fn wave64_pixel_lane_reads_ask_for_wave_subgroups() {
        let read = [0xd760_0004u32, 0x0001_7f00];
        let tail = [0x7e02_0204u32, 0xf800_180f, 0x0101_0101, 0xbf81_0000];
        let words: Vec<u32> = read.iter().chain(tail.iter()).copied().collect();
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("v_readlane_b32"));
        let mut spec = ps_spec(&[]);
        spec.wave64 = true;
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(!out.warnings.iter().any(|w| w.contains("32-lane")), "{:?}", out.warnings);
        assert!(asks_wave_subgroups(&out.spirv));
        // BuiltIn SubgroupSize (36) decorated on an input.
        let mut i = 5;
        let mut size_builtin = false;
        while i < out.spirv.len() {
            let (op, n) = (out.spirv[i] & 0xFFFF, (out.spirv[i] >> 16) as usize);
            size_builtin |= op == 71 && n >= 4 && out.spirv[i + 2] == 11 && out.spirv[i + 3] == 36;
            i += n.max(1);
        }
        assert!(size_builtin, "SubgroupSize read");
        if let Ok(dir) = std::env::var("RDNA_WAVE_SG_DUMP") {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("wave64_ps.spv"), bytes).unwrap();
        }
        // A value every lane holds: v_mov_b32 v0, s0 first.
        let uniform: Vec<u32> = [0x7e00_0200u32].iter().chain(words.iter()).copied().collect();
        let ucode = crate::decode_program(&uniform).unwrap();
        let plan = crate::analysis::analyze(&ucode, 0, 0);
        assert!(!asks_wave_subgroups(&translate(&ucode, &plan, &spec).unwrap().spirv));
        // Wave32, and compute.
        let plan = crate::analysis::analyze(&code, 0, 0);
        spec.wave64 = false;
        assert!(!asks_wave_subgroups(&translate(&code, &plan, &spec).unwrap().spirv));
        let mut cs = cs_spec([64, 1, 1]);
        cs.wave64 = true;
        assert!(!wants_wave_subgroups(&code, &cs));
        assert!(!asks_wave_subgroups(&[]));
    }
}

#[cfg(test)]
mod pops {
    /// A POPS wait (assembled here, not a title's): s_setreg POPS_PACKER; vcc_lo = s0 + exiting;
    /// wait while vcc_hi >= vcc_lo (both orders of the add); then vcc_lo overwritten and compared again.
    const WAIT: [u32; 11] = [
        0xb9ea_1019, 0x816a_ef00, 0xbf09_6a6b, 0xbf84_0004, 0xbf8e_0000, 0x816a_00ef, 0xbf09_6a6b, 0xbf85_fffc, 0xbeea_0380, 0xbf09_6a6b, 0xbf81_0000,
    ];

    #[test]
    fn a_pops_wait_reads_as_passed() {
        let code = crate::decode_program(&WAIT).expect("decodes");
        let w = super::pops_waits(&code).0;
        // Both compares of the sum are 'own >= sum': false, the loop's exit (scc0 out, scc1 back).
        assert_eq!(w.get(&8), Some(&false));
        assert_eq!(w.get(&24), Some(&false));
        // Once vcc_lo is overwritten its compare is an ordinary one.
        assert_eq!(w.get(&36), None);
        assert_eq!(w.len(), 2);
    }

    /// The wait then a valid-mask export (the translation's kill: a fragment the guest dropped),
    /// assembled here.
    const WAIT_EXPORT: [u32; 12] = [
        0xb9ea_1019, 0x816a_ef00, 0xbf09_6a6b, 0xbf84_0004, 0xbf8e_0000, 0x816a_00ef, 0xbf09_6a6b, 0xbf85_fffc, 0xf800_180f, 0x0000_0000, 0xbf81_0000, 0,
    ];

    /// SPIR-V opcode counts of a translated pixel program.
    fn ops(words: &[u32], interlock: bool) -> std::collections::HashMap<u32, usize> {
        use super::*;
        let code = crate::decode_program(words).expect("decodes");
        let mut spec = super::tests::cs_spec([64, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.pops_interlock = interlock;
        let plan = crate::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
        let out = translate(&code, &plan, &spec).expect("translates");
        super::tests::spirv_val(&out.spirv).expect("valid SPIR-V");
        let (mut i, w, mut n) = (5, &out.spirv, std::collections::HashMap::new());
        while i < w.len() {
            *n.entry(w[i] & 0xffff).or_insert(0) += 1;
            i += ((w[i] >> 16) as usize).max(1);
        }
        n
    }

    #[test]
    fn a_dropped_fragment_in_an_ordered_section_is_demoted_and_reaches_its_end() {
        const KILL: u32 = 252;
        const DEMOTE: u32 = 5380;
        let n = ops(&WAIT_EXPORT[..11], true);
        let c = |op: u32| n.get(&op).copied().unwrap_or(0);
        assert_eq!((c(5364), c(5365), c(DEMOTE), c(KILL)), (1, 1, 1, 0));
        // Unordered: the kill as before, no interlock.
        let n = ops(&WAIT_EXPORT[..11], false);
        let c = |op: u32| n.get(&op).copied().unwrap_or(0);
        assert_eq!((c(5364), c(5365), c(DEMOTE), c(KILL)), (0, 0, 0, 1));
    }

    /// The wait translated as a pixel program: (begin interlock, end interlock, ordered mode) counts.
    fn interlock_ops(interlock: bool) -> (usize, usize, usize) {
        use super::*;
        let code = crate::decode_program(&WAIT).expect("decodes");
        let mut spec = super::tests::cs_spec([64, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.pops_interlock = interlock;
        let plan = crate::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
        let out = translate(&code, &plan, &spec).expect("translates");
        super::tests::spirv_val(&out.spirv).expect("valid SPIR-V");
        let (mut i, w) = (5, &out.spirv);
        let (mut b, mut e, mut m) = (0, 0, 0);
        while i < w.len() {
            let (n, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
            match op {
                5364 => b += 1,
                5365 => e += 1,
                16 if w[i + 2] == 5366 => m += 1,
                _ => {}
            }
            i += n.max(1);
        }
        (b, e, m)
    }

    #[test]
    fn a_pops_program_is_one_ordered_critical_section_with_pixel_interlock() {
        assert_eq!(interlock_ops(true), (1, 1, 1));
        // Without the device's interlock: the waits only pass.
        assert_eq!(interlock_ops(false), (0, 0, 0));
    }

    #[test]
    fn the_loop_s_exit_branch_decides_the_passed_result() {
        // Other compares (lt, gt), same branches: still the results that leave the wait.
        let mut other = WAIT;
        other[2] = 0xbf0a_6b6a;
        other[6] = 0xbf08_6b6a;
        let w = super::pops_waits(&crate::decode_program(&other).expect("decodes")).0;
        assert_eq!((w.get(&8), w.get(&24)), (Some(&false), Some(&false)));
        // The branches the other way (entry scc1 past the loop, back edge scc0): true leaves.
        let mut flipped = WAIT;
        flipped[3] = 0xbf85_0004;
        flipped[7] = 0xbf84_fffc;
        let w = super::pops_waits(&crate::decode_program(&flipped).expect("decodes")).0;
        assert_eq!((w.get(&8), w.get(&24)), (Some(&true), Some(&true)));
    }

    /// Nothing is forced outside the exact shape (four cases).
    #[test]
    fn near_misses_are_ordinary_compares() {
        let none = |code: &[u32]| super::pops_waits(&crate::decode_program(code).expect("decodes")).0.is_empty();
        // A v_cmp writing VCC between the add and the compare; an s_mov_b64 over the pair there.
        for between in [0x7d84_0300, 0xbeea_0480] {
            let code = [0xb9ea_1019, 0x816a_ef00, 0xbf09_6a6b, 0xbf84_0005, 0xbf8e_0000, 0x816a_00ef, between, 0xbf09_6a6b, 0xbf85_fffb, 0xbf81_0000];
            assert!(none(&code), "{between:#x} between");
        }
        // A branch around the add: the loop's compare reads a stale sum.
        let around = [0xb9ea_1019, 0x816a_ef00, 0xbf09_6a6b, 0xbf84_0004, 0xbf82_0001, 0x816a_00ef, 0xbf09_6a6b, 0xbf85_fffc, 0xbf81_0000];
        assert!(none(&around), "branch around the add");
        // No packer set before it.
        let mut no_packer = WAIT;
        no_packer[0] = 0xbf80_0000;
        assert!(none(&no_packer), "no packer set");
        // The loop's compare also reached by a jump from elsewhere: the sum may be another value.
        let mut jumped_to = WAIT;
        jumped_to[3] = 0xbf84_0002;
        assert!(none(&jumped_to), "compare is a jump target");
    }
}

/// Unsupported instructions across a directory of raw programs (`CENSUS_DIR`, e.g. a shader
/// store's `<codehash>.bin` files): `CENSUS_DIR=... cargo test --release -p rdna
/// unsupported_census -- --ignored --nocapture`. The stage is guessed from the program
/// (v_interp: pixel, exp: vertex, else compute) and every resource is a 2D float image.
/// Run-time images over a folder of programs (`RUNTIME_CENSUS_DIR`; offline, the games' own code
/// stays out of the repository): how many the analysis refused for an image, how many of those
/// translate with run-time images on, and their SPIR-V in `RUNTIME_CENSUS_OUT` for spirv-val.
#[cfg(test)]
mod runtime_census {
    use super::*;
    #[test]
    #[ignore]
    fn runtime_image_census() {
        let dir = std::env::var("RUNTIME_CENSUS_DIR").unwrap();
        let out = std::env::var("RUNTIME_CENSUS_OUT").ok();
        let (mut refused, mut now, mut failed) = (0, 0, 0);
        for ent in std::fs::read_dir(dir).unwrap() {
            let p = ent.unwrap().path();
            let bytes = std::fs::read(&p).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Ok(code) = crate::decode_program(&words) else { continue };
            crate::analysis::set_runtime_images(false);
            // (16 user SGPRs: their words are what the draw sets, known to a run's analysis.)
            let before = crate::analysis::analyze(&code, 16, 0);
            if !before.errors.iter().any(|e| e.contains("(Image) has unresolvable") || e.contains("(ImageTable) has unresolvable")) {
                continue;
            }
            refused += 1;
            crate::analysis::set_runtime_images(true);
            let plan = crate::analysis::analyze(&code, 16, 0);
            if !plan.errors.is_empty() {
                println!("STILL {}: {:?}", p.display(), plan.errors.iter().map(|e| e.chars().take(120).collect::<String>()).collect::<Vec<_>>());
                failed += 1;
                continue;
            }
            let has_exp = code.iter().any(|i| i.enc == Enc::Exp);
            let has_interp = code.iter().any(|i| i.enc == Enc::Vintrp);
            let mut spec = super::tests::cs_spec([64, 1, 1]);
            spec.stage = if has_interp { Stage::Fragment } else if has_exp { Stage::Vertex } else { Stage::Compute };
            if spec.stage == Stage::Fragment {
                spec.ps_input_addr = 0x7f;
                spec.ps_inputs = (0..32).map(|k| PsInput { param: k, flat: false, default: None, custom: false }).collect();
            }
            spec.user_sgprs = 16;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Buffer | ResKind::Global => ResSpec::Buffer { format: if r.runtime { FORMAT_RT } else { 0 }, dst_sel: 0 },
                    _ => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 },
                })
                .collect();
            match std::panic::catch_unwind(|| translate(&code, &plan, &spec)) {
                Ok(Ok(o)) => {
                    now += 1;
                    if let Some(d) = &out {
                        let name = p.file_name().unwrap().to_string_lossy().replace(".bin", ".spv");
                        let b: Vec<u8> = o.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        std::fs::write(std::path::Path::new(d).join(name), b).unwrap();
                    }
                }
                Ok(Err(e)) => {
                    println!("ERR {}: {e}", p.display());
                    failed += 1;
                }
                Err(_) => {
                    println!("PANIC {}", p.display());
                    failed += 1;
                }
            }
        }
        crate::analysis::set_runtime_images(false);
        println!("RUNTIME CENSUS refused for an image {refused}, translate now {now}, still not {failed}");
    }
}

#[cfg(test)]
mod census {
    use super::*;
    #[test]
    #[ignore]
    fn unsupported_census() {
        let dir = std::env::var("CENSUS_DIR").unwrap();
        let mut counts: std::collections::BTreeMap<String, (u32, u32)> = Default::default();
        for ent in std::fs::read_dir(dir).unwrap() {
            let p = ent.unwrap().path();
            let bytes = std::fs::read(&p).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Ok(code) = crate::decode_program(&words) else { continue };
            let has_exp = code.iter().any(|i| i.enc == Enc::Exp);
            let has_interp = code.iter().any(|i| i.enc == Enc::Vintrp);
            let mut spec = tests_spec();
            spec.stage = if has_interp { Stage::Fragment } else if has_exp { Stage::Vertex } else { Stage::Compute };
            if spec.stage == Stage::Fragment {
                spec.ps_input_addr = 0x7f;
                spec.ps_inputs = (0..32).map(|k| PsInput { param: k, flat: false, default: None, custom: false }).collect();
            }
            let plan = crate::analysis::analyze(&code, 0, 0);
            let mut seen = BTreeSet::new();
            let r = std::panic::catch_unwind(|| translate(&code, &plan, &spec));
            match r {
                Ok(Ok(out)) => {
                    for w in &out.warnings {
                        if let Some(i) = w.find("unsupported ") {
                            let n = w[i + 12..].split_whitespace().next().unwrap_or("").to_string();
                            if seen.insert(n.clone()) {
                                counts.entry(n).or_default().0 += 1;
                            }
                        }
                    }
                }
                Ok(Err(e)) => counts.entry(format!("ERR {}", e.to_string().chars().take(60).collect::<String>())).or_default().1 += 1,
                Err(_) => counts.entry("PANIC".into()).or_default().1 += 1,
            }
        }
        for (k, v) in counts {
            println!("CENSUS {k} programs={} failed={}", v.0, v.1);
        }
    }
    fn tests_spec() -> Spec {
        let mut s = super::tests::cs_spec([64, 1, 1]);
        s.resources = vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: 0 }; 64];
        s
    }
}

#[cfg(test)]
mod partial_wave_tests;
