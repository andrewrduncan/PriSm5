//! The re-encoder's first stage (native AMD engine, `native-session/REENCODER.md`): a guest
//! program rewritten into the instructions every host generation has, still in the guest's own
//! encoding.
//!
//! gfx11 and gfx12 have no unfused multiply-add (`v_mad_f32`, `v_mac_f32`, `v_madak_f32`,
//! `v_madmk_f32`) and no SDWA operands. Those are one instruction in six and one in fourteen of
//! GTA VI's code. Here each becomes instructions all hosts have (`v_mul_f32` + `v_add_f32`; the
//! VOP3 form with a `v_bfe` in front where a part of a source was selected), and nothing else
//! changes: registers, order, masks stay the guest compiler's. The result is a gfx10 program
//! again, so the reference interpreter (`emu`) runs both forms and must find the same registers
//! and memory, and the encoder for a host only has to re-encode, not to rewrite.
//!
//! Temporaries are VGPRs above the highest the program names. Indexed VGPR addressing needs
//! allocation metadata and a proved small M0 value set. A program the rewrites cannot keep exact is refused with its reason: it stays on
//! the Vulkan engine.

use crate::{bits, Enc, Ext, Inst, OP_LITERAL, OP_VCC_LO, OP_VGPR0};

mod sampler;
pub use sampler::{plain_sampler_uses, NativeGfx, SamplerUse};
mod image;
pub use image::{mark_shadowed, unmark_shadowed, shadowed, shadowed_overlap, shadowed_ranges, tsharp_base, unmark_host_tiled, gfx11_host_tsharp, in_place_view, host_implements_swizzle_mode, host_swizzle_mode, host_tiled, mark_host_tiled, linear_image_uses, native_owned, set_native_owned, TsharpUse};
#[cfg(target_os = "linux")]
mod llvm_listing;
#[cfg(target_os = "linux")]
pub use llvm_listing::{listing, listing_decoder_id};
#[cfg(target_os = "linux")]
mod prepare;
#[cfg(target_os = "linux")]
pub use prepare::{descriptor_class, GraphicsClassPlan, prepare, prepare_graphics, prepare_gfx12_preallocated_passthrough, prepare_gfx12_preallocated_single_instance, prepare_gfx12_preallocated_instanced, Gfx12InstanceProof, prepare_graphics_vulkan_compatible, prepare_graphics_host_images, prepare_gfx12_single_instance_host_images, prepare_graphics_host_images_vulkan_compatible, prepare_gfx12_packed_xy_host_images, Gfx12PackedXyInputs, HostImageTableProof, PreparedHostImages, ComputeHostImageTableProof, PreparedComputeHostImages, prepare_compute_host_images, ComputeDescriptors, ComputeLaunch, ComputePlan, DescriptorSnapshots, Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, Prepared};

/// Why a program is not rewritten.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal(pub String);

/// What the rewriting did to a program.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
    /// Guest instructions.
    pub insts: u32,
    /// Instructions of the result.
    pub out_insts: u32,
    /// Multiply-adds made a multiply and an add, and those of them that took the temporary.
    pub mul_adds: u32,
    pub mul_add_temps: u32,
    /// SDWA instructions that select no part (their VOP3 form) and the part selects of sources
    /// (a `v_bfe` each).
    pub sdwa_plain: u32,
    pub sdwa_parts: u32,
    /// SDWA instructions writing a part of their destination (two to four instructions after).
    pub sdwa_dst_parts: u32,
    /// SDWA instructions with a result of 16 bits (the register's other half zeroed after).
    pub sdwa_halves: u32,
    /// `s_swappc_b64` calls (kept: their targets come from the user data).
    pub calls: u32,
    /// Relative VGPR moves rewritten to direct, proved register selections.
    pub relative_moves: u32,
    /// Jumps through a register to a known place in the code, made branches.
    pub static_jumps: u32,
    /// The first VGPR above the rewritten code's (its own and the temporaries).
    pub vgprs: u32,
    /// Relays put in for branches that no longer reached.
    pub relays: u32,
    /// A debugger's branches (`s_cbranch_cdbg*`) made no-ops.
    pub debug_branches: u32,
    /// Debugger assertion traps (`s_trap 1`) made no-ops.
    pub debug_traps: u32,
    /// `s_getpc_b64` made the guest's address.
    pub getpcs: u32,
    /// Typed sub-dword structured stores whose out-of-bounds lanes are masked off (D4).
    pub oob_masked: u32,
    /// Buffer accesses with a copied native-layout V#.
    pub vsharp_shims: u32,
    /// Sampled image accesses with a copied native-layout S#.
    pub sampler_shims: u32,
    /// Image accesses with a copied native-layout T#.
    pub tsharp_shims: u32,
    /// BVH resource uses with guest-reserved host flags cleared.
    pub bvh_shims: u32,
    /// Adjacent descriptor accesses using a copy that was already prepared.
    pub descriptor_reuses: u32,
    /// Immediate scalar compares expanded to SOPC (gfx12 removed SOPK compares).
    pub cmpk_lowered: u32,
    /// VGPRs taken above the program's highest.
    pub temps: u32,
    /// PS5 `_a` samples/gathers deliberately normalized to the Vulkan translator's
    /// base opcode, for capture diagnostics. Zero in strict preparation.
    pub sample_a_base_ops: u32,
}

/// One vector instruction as its VOP3 form holds it.
struct Valu {
    name: &'static str,
    /// The VOP3 opcode.
    op3: u16,
    /// A VGPR's number, or the SGPR a compare writes.
    dst: u16,
    /// 9-bit operand codes.
    srcs: [u16; 3],
    n: usize,
    abs: u32,
    neg: u32,
    clamp: bool,
    omod: u32,
    lit: Option<u32>,
    /// The SGPR a carry goes to (VOP3B: in the place of the absolute-value bits).
    carry: Option<u16>,
}

fn vop3_words(v: &Valu) -> Vec<u32> {
    let c = |i: usize| if i < v.n { v.srcs[i] as u32 } else { 0 };
    let mut w = vec![
        0xD400_0000 | (v.op3 as u32) << 16 | (v.clamp as u32) << 15 | v.carry.map_or(v.abs & 7, |c| c as u32 & 0x7F) << 8 | v.dst as u32 & 0xFF,
        (v.neg & 7) << 29 | (v.omod & 3) << 27 | c(2) << 18 | c(1) << 9 | c(0),
    ];
    if v.srcs[..v.n].contains(&OP_LITERAL) {
        w.push(v.lit.unwrap_or(0));
    }
    w
}

fn promoted(enc: Enc, op: u16) -> u16 {
    match enc {
        Enc::Vop2 => 0x100 + op,
        Enc::Vop1 => 0x180 + op,
        _ => op,
    }
}

/// Instructions whose result is 16 bits wide (halves and 16-bit integers).
fn result_of_16_bits(name: &str) -> bool {
    match name.strip_prefix("v_cvt_") {
        Some(rest) => ["f16", "u16", "i16"].iter().any(|t| rest.starts_with(t)),
        None => name.ends_with("16"),
    }
}

fn is_mul_add(name: &str) -> bool {
    matches!(name, "v_mad_f32" | "v_mac_f32" | "v_madak_f32" | "v_madmk_f32")
}

/// Instructions whose VOP2 form reads or writes VCC by itself: their VOP3 form names the
/// register, which this stage does not write yet.
fn implicit_carry(name: &str) -> bool {
    name.contains("_co_") || name.contains("_ci_") || name.starts_with("v_addc") || name.starts_with("v_subb")
}

/// The highest VGPR `code` names, None if none.
fn highest_vgpr(code: &[Inst]) -> Option<u16> {
    (0..256u16).rev().find(|&v| code.iter().any(|i| touches_vgpr(i, v)))
}

/// Whether `i` may read or write VGPR `v`, including SDWA scalar-source operands.
fn touches_vgpr(i: &Inst, v: u16) -> bool {
    if i.interp16().is_some() {
        // The VOP3 SRC0 field encodes attribute, channel and high-half
        // selection, not a VGPR. The other fields are ordinary operands.
        return i.vdst() == v || (1..3).any(|k| i.src(k) == OP_VGPR0 + v);
    }
    let (read, written) = crate::wavered::vgpr_rw(i, v);
    read || written
}

/// Debugger assertion trap with no installed guest debugger. As in the
/// interpreter and translated execution, continue at the following instruction.
fn is_debug_assert_trap(i: &Inst) -> bool {
    i.base_name() == Some("s_trap") && i.simm16() == 1
}

/// `count` general-purpose SGPRs from `start`, as a mask.
fn sgpr_range(start: u16, count: u16) -> u128 {
    if start >= OP_VCC_LO { 0 } else { (((1u128 << count) - 1) << start) & ((1u128 << OP_VCC_LO) - 1) }
}

fn named_scalar_reads(i: &Inst) -> u128 {
    (0..OP_VCC_LO).fold(0u128, |mask, r| mask | ((crate::wavered::reads_sgpr(i, r) as u128) << r))
}

/// The SGPRs source `k` of a vector instruction spans: a pair for a 64-bit operation and for a
/// lane mask (the select or carry-in of the VOP3 form), four for the sums of absolute
/// differences, two for an instruction without a known name, else one.
fn valu_source_sgprs(i: &Inst, k: usize) -> u16 {
    let name = i.base_name().unwrap_or("");
    let mask = k == 2 && i.enc == Enc::Vop3
        && (name.starts_with("v_cndmask") || ["_co_ci", "addc", "subb"].iter().any(|n| name.contains(n)));
    if name.contains("qsad") { 4 } else if name.is_empty() || name.contains("64") || mask { 2 } else { 1 }
}

/// What `reads_sgpr` leaves out: scalar buffer descriptors (four words), pair-valued VALU
/// operands and conditional scalar destinations.
fn wide_scalar_reads(i: &Inst) -> u128 {
    let (range, name) = (sgpr_range, i.base_name().unwrap_or(""));
    let mut read = 0;
    match i.enc {
        Enc::Smem => read |= range(i.smem_sbase(), 4),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            // (A form with two sources leaves the third field 0, which is not a read of s0.)
            for k in 0..crate::wavered::valu_sources(i) {
                read |= range(i.src(k), valu_source_sgprs(i, k));
            }
            // (An SDWA scalar source is one register: `reads_sgpr` has it. An unknown
            // instruction's could be more.)
            if let (Ext::Sdwa(d), true) = (i.ext, name.is_empty()) {
                read |= range(bits(d, 0, 8) as u16, 2) | range(bits(i.w0, 9, 8) as u16, 2);
            }
        }
        Enc::Sop1 if !matches!(name, "s_mov_b32" | "s_mov_b64") => read |= range(i.sdst(), 2),
        _ => {}
    }
    read
}

/// Every general-purpose SGPR `i` may read.
fn scalar_reads(i: &Inst) -> u128 {
    named_scalar_reads(i) | wide_scalar_reads(i)
}

/// General-purpose scalar registers available to a rewrite immediately before the indicated PCs.
/// The mask excludes special registers and SCC. An inserted sequence must preserve SCC separately.
/// Only standalone compute programs with complete direct control flow are supported.
pub fn scratch_sgprs_before(code: &[Inst], pcs: &[u32]) -> Result<crate::HashMap<u32, u128>, Refusal> {
    scratch_sgprs_before_with_relative(code, pcs, &crate::HashSet::default(), false, false)
}

/// General-purpose SGPRs whose value at entry no path of the program reads: on every path the
/// first access is a write of the whole register. Refused when control flow is not all known.
fn unread_at_entry(code: &[Inst]) -> Result<u128, Refusal> {
    let entry = code.first().ok_or_else(|| Refusal("empty program".into()))?.pc;
    let free = scratch_sgprs_before_with_relative(code, &[entry], &crate::HashSet::default(), false, true)?;
    free.get(&entry).copied().ok_or_else(|| Refusal("the program's entry is in no block".into()))
}

fn scratch_sgprs_before_with_relative(code: &[Inst], pcs: &[u32], proven_relative: &crate::HashSet<u32>, replace_image_resources: bool, scalar_results: bool) -> Result<crate::HashMap<u32, u128>, Refusal> {
    const GENERAL: u128 = (1u128 << OP_VCC_LO) - 1;
    let known_pcs: crate::HashSet<u32> = code.iter().map(|i| i.pc).collect();
    let end = code.last().map_or(0, |i| i.pc + 4 * i.len as u32);
    for i in code {
        if crate::pcflow::is_pc_op(i) || i.base_name().is_none_or(|n| matches!(n, "s_rfe_b64" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done") || n == "s_trap" && !is_debug_assert_trap(i))
            || i.branch_target().is_some_and(|target| target != end && !known_pcs.contains(&target))
        {
            return Err(Refusal(format!("{:#x}: incomplete scalar scratch control flow", i.pc)));
        }
    }
    let mut uses = Vec::with_capacity(code.len());
    let mut defs = Vec::with_capacity(code.len());
    let range = |start: u16, count: u16| -> u128 {
        if start >= OP_VCC_LO {
            0
        } else {
            (((1u128 << count) - 1) << start) & GENERAL
        }
    };
    for i in code {
        let name = i.base_name().unwrap_or("");
        // Reuse the existing conservative operand analysis. Additional ranges cover scalar
        // buffer descriptors, pair-valued VALU operands and conditional scalar destinations.
        let mut read = if proven_relative.contains(&i.pc) {
            // The proved VOP1 move addresses VGPRs through M0, never SGPR
            // arrays. Its only possible ordinary scalar read is fixed SRC0.
            range(i.src(0), 1)
        } else if replace_image_resources && i.enc == Enc::Mimg {
            // The host-table lowering replaces every MIMG T# operand, and
            // only that operand. Preserve any overlapping sampler and any
            // ordinary scalar reads of the original register group.
            range(i.mimg_ssamp(), 4)
        } else {
            named_scalar_reads(i)
        };
        read |= wide_scalar_reads(i);
        // Only unconditional, whole-register scalar writes kill a previous value. In
        // particular lane reads and conditional moves never count as definite writes here.
        let written = match name {
            "s_mov_b32" | "s_movk_i32" => range(i.sdst(), 1),
            "s_mov_b64" => range(i.sdst(), 2),
            // Scalar loads execute uniformly, including EXEC=0, and define
            // the entire destination tuple. This more precise kill rule is
            // used only by the host-table scratch fallback; ACO inserts the
            // corresponding physical-register memory wait dependencies.
            // V_READLANE ignores EXEC: it always writes its SGPR (the borrowed-octet restore
            // that follows a host-table MIMG relies on this kill).
            "v_readlane_b32" if replace_image_resources => range(bits(i.w0, 0, 8) as u16, 1),
            // (Scalar arithmetic ignores EXEC and always writes its whole destination.)
            _ if scalar_results && i.enc == Enc::Sop2 => match name.rsplit('_').next() {
                Some("b32" | "u32" | "i32") => range(i.sdst(), 1),
                Some("b64" | "u64" | "i64") => range(i.sdst(), 2),
                _ => 0,
            },
            _ if (replace_image_resources || scalar_results) && i.enc == Enc::Smem => {
                let width = match name {
                    "s_load_dword" | "s_buffer_load_dword" => 1,
                    "s_load_dwordx2" | "s_buffer_load_dwordx2" => 2,
                    "s_load_dwordx4" | "s_buffer_load_dwordx4" => 4,
                    "s_load_dwordx8" | "s_buffer_load_dwordx8" => 8,
                    "s_load_dwordx16" | "s_buffer_load_dwordx16" => 16,
                    _ => 0,
                };
                range(i.sdst(), width)
            }
            _ => 0,
        };
        uses.push(read);
        defs.push(written);
    }
    let cfg = crate::uniform::Cfg::new(code);
    let mut live_in = vec![0u128; cfg.starts.len()];
    let live_out = |block: usize, live: &[u128]| {
        cfg.succ[block].iter().filter_map(|&next| live.get(next)).fold(0, |a, b| a | b)
    };
    loop {
        let mut changed = false;
        for b in (0..cfg.starts.len()).rev() {
            let mut live = live_out(b, &live_in);
            for k in (cfg.starts[b]..cfg.end(b)).rev() {
                live = (live & !defs[k]) | uses[k];
            }
            changed |= live_in[b] != live;
            live_in[b] = live;
        }
        if !changed {
            break;
        }
    }
    let requested: crate::HashSet<u32> = pcs.iter().copied().collect();
    let mut scratch = crate::HashMap::default();
    for b in 0..cfg.starts.len() {
        let mut live = live_out(b, &live_in);
        for k in (cfg.starts[b]..cfg.end(b)).rev() {
            live = (live & !defs[k]) | uses[k];
            if requested.contains(&code[k].pc) {
                scratch.insert(code[k].pc, GENERAL & !live);
            }
        }
    }
    Ok(scratch)
}

/// How a program is rewritten.
#[derive(Debug, Clone, Copy, Default)]
pub struct Opts {
    /// The guest address the code was read at (see [`common_subset`]).
    pub code_base: Option<u64>,
    /// The code is one of a linked set, a program and the subroutines it calls (`s_swappc_b64`,
    /// returns by `s_setpc_b64`): calls and returns stay as they are. A call's target is an
    /// address the title gives in the user data, so whoever starts the program gives the address
    /// of the callee's rewritten code there (`analysis`'s `calls` name the words); the return
    /// address is the host's own. A jump whose target `s_getpc_b64` plus a constant gives becomes
    /// a branch. Each code of the set is rewritten on its own, with the same `temps_from`.
    pub calls: bool,
    /// The first VGPR for temporaries: above the highest of every code of a linked set
    /// ([`first_free_vgpr`]), since a callee's temporaries must not be registers its caller
    /// holds values in. None: above this code's own.
    pub temps_from: Option<u16>,
    /// Guest PGM_RSRC1.FLOAT_MODE. Unfused MAD lowering requires f32 input/output FTZ.
    /// A linked set must use this mode throughout every member.
    pub float_mode: Option<u8>,
    /// Convert V# from its current guest format at the use site.
    /// The caller proves all dynamic descriptors belong to the supported format/layout
    /// class. Unmapped values become unbound descriptors (diagnostic suppression).
    pub dynamic_vsharp_formats: bool,
    /// Host image-table compute: ACO loads each MIMG's T# from the table into a dead SGPR octet
    /// (s32 and above). A MIMG with none gets an 8-SGPR block borrowed around it.
    pub host_image_table: bool,
    /// Convert current T# FORMAT within a proved linear image layout and format class.
    /// Atomic image uses still require the singleton R32_UINT class.
    pub dynamic_image_formats: bool,
    /// Actual entry VGPR allocation in addressable registers (at most 256).
    /// Required for bounded relative VGPR moves. Scratch starts above it.
    pub guest_vgprs: Option<u16>,
    /// Actual guest wave size, needed to prove lane-selection loops.
    pub guest_wave: Option<u8>,
}

/// The VGPR after the highest `words` name.
pub fn first_free_vgpr(words: &[u32]) -> Result<u16, Refusal> {
    let code = crate::decode_words(words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
    require_direct_vgprs(&code)?;
    Ok(highest_vgpr(&code).map_or(0, |v| v + 1))
}

/// Convert the common-stage words into the labeled instruction stream the ACO
/// bridge accepts. The host supplies an ISA disassembler configured for the
/// guest generation and execution mode. Every reported instruction length is
/// checked against the independent RDNA decoder before any text is admitted.
pub fn listing_with(
    words: &[u32],
    mut instruction: impl FnMut(u32, &[u32]) -> Result<(usize, String), Refusal>,
) -> Result<String, Refusal> {
    use std::fmt::Write;
    let code = crate::decode_words(words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
    let end = code.iter().rposition(Inst::is_endpgm).ok_or_else(|| Refusal("listing lacks a program end".into()))?;
    let code = &code[..=end];
    let pcs: crate::HashSet<_> = code.iter().map(|i| i.pc).collect();
    let targets: crate::HashSet<_> = code.iter().filter_map(Inst::branch_target).collect();
    if !targets.is_subset(&pcs) {
        return Err(Refusal("listing branch reaches outside the program".into()));
    }
    let mut listing = String::new();
    for i in code {
        let name = i.base_name().ok_or_else(|| Refusal(format!("{:#x}: unknown instruction", i.pc)))?;
        if matches!(i.ext, Ext::Sdwa(_)) || is_mul_add(name) || name.starts_with("v_movrel") || name == "s_trap" || i.is_debug_branch() || crate::pcflow::is_pc_op(i) {
            return Err(Refusal(format!("{:#x}: instruction requires common-stage lowering", i.pc)));
        }
        if targets.contains(&i.pc) {
            writeln!(listing, "L{:x}:", i.pc).unwrap();
        }
        if matches!(name, "s_inst_prefetch" | "s_code_end") {
            continue;
        }
        let (length, text) = instruction(i.pc, &words[i.pc as usize / 4..])?;
        let text = text.trim();
        if length != usize::from(i.len) * 4 || text.is_empty() || text.contains(['\n', '\r', ';']) || text.starts_with(['.', '<']) {
            return Err(Refusal(format!("{:#x}: inconsistent instruction listing", i.pc)));
        }
        if let Some(target) = i.branch_target() {
            // The encoded branch offset is authoritative. The label replaces
            // the decoder's numeric operand, which varies between disassemblers.
            if text.split_whitespace().next() != Some(name) {
                return Err(Refusal(format!("{:#x}: inconsistent branch listing", i.pc)));
            }
            writeln!(listing, "  {name} L{target:x}").unwrap();
        } else if name == "v_interp_p2_f16" {
            // LLVM gfx1013 omits the destination half bit. The ACO graphics
            // lift uses this raw metadata to preserve the other half of Vdst.
            write!(listing, "  {text} dst_half:{}", (i.w0 >> 14) & 1).unwrap();
            if i.w0 & (1 << 15) != 0 && !text.split_whitespace().any(|part| part == "clamp") {
                write!(listing, " clamp").unwrap();
            }
            writeln!(listing).unwrap();
        } else {
            writeln!(listing, "  {text}").unwrap();
        }
    }
    Ok(listing)
}

/// Why the descriptor conversion refuses this resource instruction's form whatever its
/// descriptor (the native coverage list, `examples/isa_coverage`); `None` when its form is taken.
pub fn resource_form_refusal(i: &Inst) -> Option<String> {
    match i.enc {
        Enc::Mubuf | Enc::Mtbuf => vsharp_user(i).err().map(|e| e.0),
        Enc::Mimg => image::image_form_refusal(i),
        _ => None,
    }
}

/// Named registers alone do not bound the range of M0-indexed VGPR arrays.
fn require_direct_vgprs(code: &[Inst]) -> Result<(), Refusal> {
    if let Some(i) = code.iter().find(|i| i.base_name().is_some_and(|n| n.starts_with("v_movrel"))) {
        return Err(Refusal(format!("{:#x}: indexed VGPR allocation is unknown", i.pc)));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RelativeMove {
    m0: u32,
    dst: u16,
    src: u16,
}

/// Only admit relative access when the existing M0 analysis proves all possible
/// values and every addressed register is inside the guest's actual allocation.
fn relative_moves(code: &[Inst], opts: &Opts) -> Result<crate::HashMap<u32, Vec<RelativeMove>>, Refusal> {
    let relative: Vec<_> = code.iter().filter(|i| i.base_name().is_some_and(|n| n.starts_with("v_movrel"))).collect();
    if relative.is_empty() {
        return Ok(crate::HashMap::default());
    }
    let Some(allocation) = opts.guest_vgprs.filter(|&n| n > 0 && n <= 256) else {
        return Err(Refusal(format!("{:#x}: indexed VGPR allocation is unknown", relative[0].pc)));
    };
    if opts.calls || highest_vgpr(code).is_some_and(|v| v >= allocation) {
        return Err(Refusal("relative VGPR allocation does not cover the program".into()));
    }
    let sets = crate::translate::relative::m0_sets_native(code, opts.guest_wave).unwrap_or_default();
    let mut result = crate::HashMap::default();
    for i in relative {
        let name = i.base_name().unwrap_or("");
        let source_relative = name == "v_movrels_b32";
        if !matches!(name, "v_movrels_b32" | "v_movreld_b32") || i.enc != Enc::Vop1 || !matches!(i.ext, Ext::None) {
            return Err(Refusal(format!("{:#x}: unsupported relative move form", i.pc)));
        }
        let src = i.src(0);
        if source_relative && src < OP_VGPR0 {
            return Err(Refusal(format!("{:#x}: relative source is not a VGPR", i.pc)));
        }
        let proved = sets.get(&i.pc).filter(|v| !v.is_empty());
        let values: Vec<u32> = match proved {
            Some(v) => v.iter().copied().collect(),
            None => unproved_relative_values(i, source_relative, allocation)?,
        };
        let mut moves = Vec::with_capacity(values.len());
        for m0 in values {
            if m0 >= allocation as u32 {
                return Err(Refusal(format!("{:#x}: relative VGPR index exceeds allocation", i.pc)));
            }
            let dst = i.vdst() as u32 + if source_relative { 0 } else { m0 };
            let source = src as u32 + if source_relative { m0 } else { 0 };
            if dst >= allocation as u32 || source_relative && source >= OP_VGPR0 as u32 + allocation as u32 {
                return Err(Refusal(format!("{:#x}: relative VGPR index exceeds allocation", i.pc)));
            }
            moves.push(RelativeMove { m0, dst: dst as u16, src: source as u16 });
        }
        result.insert(i.pc, moves);
    }
    Ok(result)
}

/// Most arms an unproved relative move may dispatch over.
const UNPROVED_RELATIVE_ARMS: u32 = 256;

/// From this many arms on, `relative_move` dispatches by binary search (about log2(n) scalar
/// compares) instead of a linear chain.
const RELATIVE_TREE_ARMS: usize = 8;

/// An unproved M0: every index that keeps the move inside the guest's allocation, in order, so
/// `relative_move`'s last (default) arm, taken for any other M0, is the highest in-range register:
/// an out-of-range index clamps instead of reaching the host's scratch VGPRs above the guest's.
fn unproved_relative_values(i: &Inst, source_relative: bool, allocation: u16) -> Result<Vec<u32>, Refusal> {
    let base = if source_relative { (i.src(0) - OP_VGPR0) as u32 } else { i.vdst() as u32 };
    let room = (allocation as u32).saturating_sub(base);
    if room == 0 {
        return Err(Refusal(format!("{:#x}: relative VGPR index exceeds allocation", i.pc)));
    }
    if room > UNPROVED_RELATIVE_ARMS {
        return Err(Refusal(format!("{:#x}: relative VGPR index set is unproved ({room} registers in range)", i.pc)));
    }
    Ok((0..room).collect())
}

/// M0 is wave-uniform. Dispatch a proved small set of values via scalar branches
/// and ordinary vector moves, so the host's hazard passes see every real VGPR.
fn relative_move(i: &Inst, moves: &[RelativeMove], mut free: u128) -> Result<Vec<u32>, Refusal> {
    use crate::asm::Src::{Code, I, L, S};
    let mut a = crate::asm::Asm::new();
    let emit_move = |a: &mut crate::asm::Asm, mv: RelativeMove, saved_scc: Option<u16>| {
        let src = match (mv.src, saved_scc) {
            (OP_LITERAL, _) => L(i.lit.unwrap()),
            (crate::OP_SCC, Some(reg)) => S(reg),
            (src, _) => Code(src),
        };
        a.vop1("v_mov_b32", mv.dst, src);
    };
    if moves.len() == 1 {
        emit_move(&mut a, moves[0], None);
        return Ok(a.words());
    }
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(|| Refusal(format!("{:#x}: no scalar scratch for relative move", i.pc)))?;
    a.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    if moves.len() >= RELATIVE_TREE_ARMS {
        // Binary search on M0 over the arms in M0 order. An M0 between or beyond the arms
        // takes a neighbour: for a proved set that never happens; for an unproved range
        // (0..room) anything above clamps to the highest in-range register, as the chain's
        // default arm does.
        let mut sorted = moves.to_vec();
        sorted.sort_by_key(|m| m.m0);
        let mut words = a.words();
        let mut exits = Vec::new();
        fn tree(words: &mut Vec<u32>, exits: &mut Vec<usize>, arms: &[RelativeMove], leaf: &dyn Fn(RelativeMove) -> Vec<u32>) {
            if arms.len() == 1 {
                words.extend(leaf(arms[0]));
                exits.push(words.len());
                let mut b = crate::asm::Asm::new();
                b.sopp("s_branch", 0);
                words.extend(b.words());
                return;
            }
            let mid = arms.len() / 2;
            let mut c = crate::asm::Asm::new();
            c.sopc("s_cmp_lt_u32", Code(crate::OP_M0), I(arms[mid].m0 as i32));
            c.sopp("s_cbranch_scc0", 0);
            words.extend(c.words());
            let branch = words.len() - 1;
            tree(words, exits, &arms[..mid], leaf);
            words[branch] |= (words.len() - branch - 1) as u32;
            tree(words, exits, &arms[mid..], leaf);
        }
        let leaf = |mv: RelativeMove| {
            let mut l = crate::asm::Asm::new();
            emit_move(&mut l, mv, Some(saved_scc));
            l.words()
        };
        tree(&mut words, &mut exits, &sorted, &leaf);
        let restore = words.len();
        for at in exits {
            words[at] |= (restore - at - 1) as u32;
        }
        let mut r = crate::asm::Asm::new();
        r.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
        words.extend(r.words());
        return Ok(words);
    }
    let mut exits = Vec::new();
    for &mv in &moves[..moves.len() - 1] {
        a.sopc("s_cmp_eq_u32", Code(crate::OP_M0), I(mv.m0 as i32));
        let mut selected = crate::asm::Asm::new();
        emit_move(&mut selected, mv, Some(saved_scc));
        let selected = selected.words();
        a.sopp("s_cbranch_scc0", selected.len() as u16 + 1);
        a.raw(&selected);
        exits.push(a.words().len());
        a.sopp("s_branch", 0);
    }
    // A proved waterfall may enter with EXEC == 0. READFIRSTLANE then
    // supplies a stale index outside the active-lane set. The default arm
    // must remain an ordinary EXEC-masked move using a proved in-range
    // register, so an empty wave cannot write or jump out of the program.
    emit_move(&mut a, *moves.last().unwrap(), Some(saved_scc));
    let restore = a.words().len();
    a.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    let mut words = a.words();
    for at in exits {
        words[at] |= (restore - at - 1) as u32;
    }
    Ok(words)
}

/// Take an aligned group of dead general-purpose SGPRs from a scratch mask.
fn take_sgprs(mask: &mut u128, count: u16, alignment: usize) -> Option<u16> {
    let registers = (1u128 << count) - 1;
    let start = (0..=OP_VCC_LO - count).step_by(alignment).find(|&start| {
        let needed = registers << start;
        *mask & needed == needed
    })?;
    *mask &= !(registers << start);
    Some(start)
}

/// Buffer FORMAT values by common names in Mesa gfx10/11/12-rsrc.json. Both newer
/// generations have the same six-bit buffer enumeration; unsupported formats have no match.
fn host_vsharp_format(guest: u8) -> Option<u32> {
    Some(match guest {
        1..=29 => guest as u32,
        36 => 30,
        43..=45 => guest as u32 - 12,
        48..=77 => guest as u32 - 14,
        _ => return None,
    })
}

/// Identify a buffer descriptor user (true for formatted operations). Cache-control
/// instructions and other encodings have no V# conversion in this pass.
fn vsharp_user(i: &Inst) -> Result<Option<bool>, Refusal> {
    if !matches!(i.enc, Enc::Mubuf | Enc::Mtbuf) {
        return Ok(None);
    }
    let name = i.base_name().unwrap_or("");
    if matches!(name, "buffer_gl0_inv" | "buffer_gl1_inv") {
        return Ok(None);
    }
    if bits(i.w1, 23, 1) != 0 {
        return Err(Refusal(format!("{:#x}: V# status-return form is not supported", i.pc)));
    }
    if i.enc == Enc::Mtbuf {
        if !(name.starts_with("tbuffer_load_format_") || name.starts_with("tbuffer_store_format_")) ||
            host_vsharp_format(i.mtbuf_format() as u8).is_none()
        {
            return Err(Refusal(format!("{:#x}: unsupported typed-buffer instruction format", i.pc)));
        }
        // Keep a valid, converted descriptor format too. The MTBUF instruction
        // supplies its own data format, which the host encoder maps separately.
        return Ok(Some(true));
    }
    if name.starts_with("buffer_load_format_") || name.starts_with("buffer_store_format_") {
        Ok(Some(true))
    } else if name.starts_with("buffer_load_") || name.starts_with("buffer_store_") || name.starts_with("buffer_atomic_") {
        Ok(Some(false))
    } else {
        Err(Refusal(format!("{:#x}: unsupported MUBUF instruction", i.pc)))
    }
}

/// Hang guard (D4, every native path that converts V#s): a typed, structured (IDXEN) buffer
/// store whose format is narrower than a dword. A 16-bit typed store at offset == stride hung
/// the gfx1151 compute ring (probe 9a11eb75); R2 11:40Z refuses all 8- and 16-bit typed
/// structured stores. Loads behaved in the probe and were refused only "until the census shows
/// they matter": the first evo standalone census (e3f18ccf, 20:57Z) showed them as about 21
/// skipped nodes a flip (ES vertex fetch and compute), so loads are admitted. The format is the
/// instruction's own for MTBUF, the descriptor's for MUBUF `_format_` forms.
/// A typed sub-dword structured store that cannot leave its record: no per-lane offset
/// (OFFEN clear), SOFFSET the inline 0, and the immediate offset plus the whole format's
/// bytes inside the V#'s stride. The probe's hang (9a11eb75) needs an offset at or past the
/// stride; every byte this store addresses is below it.
pub fn store_within_record(i: &Inst, descriptor_format: u8, stride: u32) -> bool {
    let typed = match i.enc {
        Enc::Mtbuf => i.mtbuf_format() as u16,
        _ => descriptor_format as u16,
    };
    let Some(f) = crate::format::gfx10(typed) else { return false };
    let bytes: u32 = f.bits.iter().map(|&b| u32::from(b)).sum::<u32>().div_ceil(8);
    !i.buf_offen() && i.buf_soffset() == 128 && stride != 0 && bytes != 0 && i.buf_offset() + bytes <= stride
}

pub fn typed_sub_dword_hang(i: &Inst, descriptor_format: u8) -> bool {
    if !i.base_name().is_some_and(|n| n.contains("store")) {
        return false;
    }
    let typed = match i.enc {
        Enc::Mtbuf => Some(i.mtbuf_format() as u16),
        Enc::Mubuf if i.base_name().is_some_and(|n| n.contains("_format_")) => Some(descriptor_format as u16),
        _ => None,
    };
    i.buf_idxen() && typed.and_then(crate::format::gfx10).is_some_and(|f| !f.block && f.bits[0] != 0 && f.bits[0] < 32)
}

/// Select plain buffer conversions from proven descriptor snapshots, indexed by
/// `Plan::resources`. The caller establishes that the flags and format in each
/// snapshot hold at every dynamic use, including after any GPU writes. Base and
/// count are never baked into the shader. Other resource encoding classes need
/// their own admission checks. A missing or run-time-picked descriptor is refused.
pub fn plain_vsharp_uses(
    code: &[Inst], plan: &crate::analysis::Plan, descriptors: &[Option<[u32; 4]>],
) -> Result<Vec<VsharpUse>, Refusal> {
    let mut uses = Vec::new();
    for i in code {
        let Some(formatted) = vsharp_user(i)? else { continue };
        let Some(&(resource, _)) = plan.inst_res.get(&i.pc) else {
            return Err(Refusal(format!("{:#x}: buffer use has no descriptor provenance", i.pc)));
        };
        let Some(r) = plan.resources.get(resource) else {
            return Err(Refusal(format!("{:#x}: buffer descriptor index is outside the plan", i.pc)));
        };
        if r.kind != crate::analysis::ResKind::Buffer || r.runtime || r.picked {
            return Err(Refusal(format!("{:#x}: V# is not a single provable buffer resource", i.pc)));
        }
        let Some(words) = descriptors.get(resource).and_then(|words| *words) else {
            return Err(Refusal(format!("{:#x}: V# has no valid descriptor snapshot", i.pc)));
        };
        if words[1] & 0xc000_0000 != 0 || words[3] & ((1 << 23) | (3 << 30)) != 0 {
            return Err(Refusal(format!("{:#x}: V# is not a plain unswizzled buffer", i.pc)));
        }
        let guest_format = bits(words[3], 12, 7) as u8;
        if formatted && host_vsharp_format(guest_format).is_none() {
            return Err(Refusal(format!("{:#x}: V# format {guest_format} has no corresponding host format", i.pc)));
        }
        // (A typed sub-dword structured store: the shim masks its out-of-bounds lanes,
        // `oob_mask`, or refuses it.)
        uses.push(VsharpUse { pc: i.pc, guest_format: Some(guest_format), scalar_byte_stride: false });
    }
    Ok(uses)
}

/// Map a dynamic guest V# FORMAT to the identical host6-bit format, leaving an
/// unsupported value invalid. The supported-class proof is required for native
/// admission; an invalid resource suppresses the access rather than using a wrong format.
fn dynamic_vsharp_format(a: &mut crate::asm::Asm, word: u16, free: &mut u128) -> Option<u16> {
    let host = dynamic_resource_format(a, word, free, false)?;
    a.sop2("s_lshl_b32", host, crate::asm::Src::S(host), crate::asm::Src::I(12));
    Some(host)
}

fn dynamic_resource_format(a: &mut crate::asm::Asm, word: u16, free: &mut u128, image: bool) -> Option<u16> {
    use crate::asm::Src::{I, L, S};
    let guest = take_sgprs(free, 1, 1)?;
    let host = take_sgprs(free, 1, 1)?;
    let index = take_sgprs(free, 1, 1)?;
    let value = take_sgprs(free, 1, 1)?;
    a.sop2("s_bfe_u32", guest, S(word), L(if image { 0x0009_0014 } else { 0x0007_000c }));
    // Formats 0..29 share their numerical encoding (0 means unbound).
    a.sopc("s_cmp_le_u32", S(guest), I(29));
    a.sop2("s_cselect_b32", host, S(guest), I(0));
    a.sopc("s_cmp_eq_u32", S(guest), I(36));
    a.sop2("s_cselect_b32", host, I(30), S(host));
    // Unsigned subtraction lets one compare test each inclusive range.
    for (first, last, delta) in [(43, 45, 12), (48, 77, 14)] {
        a.sop2("s_sub_u32", index, S(guest), I(first));
        a.sop2("s_sub_u32", value, S(guest), I(delta));
        a.sopc("s_cmp_le_u32", S(index), I(last - first));
        a.sop2("s_cselect_b32", host, S(value), S(host));
    }
    if image {
        for (first, last, delta) in [(128, 130, 64), (169, 182, 60)] {
            a.sop2("s_sub_u32", index, S(guest), I(first));
            a.sop2("s_sub_u32", value, S(guest), I(delta));
            a.sopc("s_cmp_le_u32", S(index), I(last - first));
            a.sop2("s_cselect_b32", host, S(value), S(host));
        }
    }
    Some(host)
}

/// Copy a plain descriptor into dead scalar registers and convert its layout. The
/// native gfx1011 and gfx1036 bounds probes agree with gfx11's end checks, so the
/// guest OOB_SELECT bits and the hardware memory instruction remain intact.
/// Scalar buffer loads use the base, stride and record count; the guest's
/// format and vector addressing fields do not select the load width. On GFX12
/// clear stride scaling and compression bits and give the copy a valid format.
/// Prove a register offset from a directly preceding multiply or shift. A branch
/// into the load's tail would bypass the alignment proof.
fn scalar_buffer_offset_aligned(code: &[Inst], load: &Inst) -> bool {
    if load.smem_offset() < 0 || load.smem_offset() % 4 != 0 {
        return false;
    }
    let offset = load.smem_soffset();
    if offset == crate::OP_NULL {
        return true;
    }
    if offset > OP_VCC_LO + 1 {
        return false;
    }
    let Ok(index) = code.binary_search_by_key(&load.pc, |inst| inst.pc) else { return false };
    let Some(previous) = code[..index].iter().rev().find(|inst| {
        let Some(name) = inst.base_name() else { return true };
        crate::translate::may_write_sgpr(inst, offset)
            || (inst.enc == Enc::Smem && !name.starts_with("s_load") && !name.starts_with("s_buffer_load"))
    }) else { return false };
    if previous.enc != Enc::Sop2 || previous.sdst() != offset {
        return false;
    }
    let constant = |operand| match operand {
        128..=192 => Some(u32::from(operand - 128)),
        OP_LITERAL => previous.lit,
        _ => None,
    };
    let aligned = match previous.base_name() {
        Some("s_mul_i32") => [previous.ssrc0(), previous.ssrc1()].into_iter()
            .filter_map(constant).any(|factor| factor % 4 == 0),
        Some("s_lshl_b32") => constant(previous.ssrc1()).is_some_and(|shift| (2..=31).contains(&shift)),
        _ => false,
    };
    aligned && !code.iter().any(|inst| {
        crate::pcflow::is_pc_op(inst) || inst.is_debug_branch()
            || matches!(inst.base_name(), Some("s_rfe_b64" | "s_cbranch_i_fork" | "s_cbranch_g_fork" | "s_cbranch_join"))
            || inst.branch_target().is_some_and(|target| previous.pc < target && target <= load.pc)
    })
}

fn scalar_vsharp_shim(code: &[Inst], i: &Inst, mut free: u128, byte_stride: bool) -> Result<Vec<u32>, Refusal> {
    use crate::asm::{Asm, Src::{I, L, S}};
    let source = i.smem_sbase();
    // A register offset not proved dword-aligned: the guest's scalar loads ignore an address's
    // two low bits, RDNA4's do not, so the load goes through a copy with them cleared.
    let align_offset = !scalar_buffer_offset_aligned(code, i);
    if !i.base_name().is_some_and(|name| name.starts_with("s_buffer_load_dword"))
        || !gfx12_scalar_offset_supported(code, i)
        || source % 4 != 0 || source + 4 > OP_VCC_LO
    {
        return Err(Refusal(format!("{:#x}: unsupported scalar buffer descriptor", i.pc)));
    }
    if i.smem_soffset() < 128 {
        free &= !(1u128 << i.smem_soffset());
    }
    let unavailable = || Refusal(format!("{:#x}: no scalar scratch registers for scalar V# shim", i.pc));
    let descriptor = take_sgprs(&mut free, 4, 4).ok_or_else(unavailable)?;
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let mut a = Asm::new();
    a.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    a.sop1("s_mov_b64", descriptor, S(source));
    a.sop1("s_mov_b64", descriptor + 2, S(source + 2));
    if byte_stride {
        // GFX12 scalar addressing uses base + offset and the bounds rule
        // (stride == 0 ? 1 : stride) * num_records. A byte-stride-one
        // descriptor has the same byte extent with STRIDE zero, while zero
        // is dword aligned. Only the copy changes; vector V# uses keep their
        // original guest addressing mode and descriptor values.
        a.sop2("s_and_b32", descriptor + 1, S(descriptor + 1), L(0xffff));
    }
    a.sop2("s_and_b32", descriptor + 3, S(descriptor + 3), L(!((0xff << 12) | (0xf << 24))));
    a.sop2("s_or_b32", descriptor + 3, S(descriptor + 3), L(20 << 12));
    let mut w1 = i.w1;
    if align_offset {
        let offset = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
        a.sop2("s_and_b32", offset, S(i.smem_soffset()), L(!3));
        w1 = (w1 & !(0x7f << 25)) | u32::from(offset) << 25;
    }
    a.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    let mut words = a.words();
    words.extend([(i.w0 & !0x3f) | u32::from(descriptor / 2), w1]);
    Ok(words)
}

/// The one GFX12 scalar-offset rule: the offset is proved aligned, or the shim aligns it. The
/// descriptor proof (`scalar_buffer_use`), the shim and the engine's early veto
/// (`ComputePlan::gfx12_scalar_offset_veto`) all ask this, so none can refuse what another admits.
pub(crate) fn gfx12_scalar_offset_supported(code: &[Inst], load: &Inst) -> bool {
    scalar_buffer_offset_aligned(code, load) || scalar_offset_alignable(load)
}

/// A scalar buffer load whose offset `scalar_buffer_offset_aligned` cannot prove aligned, but
/// which the GFX12 shim can align as the guest's hardware does: a nonnegative dword-aligned
/// immediate and an SGPR (or VCC) register offset.
pub(crate) fn scalar_offset_alignable(load: &Inst) -> bool {
    load.smem_offset() >= 0 && load.smem_offset() % 4 == 0 && load.smem_soffset() <= OP_VCC_LO + 1
}

/// Runs `shim` with an aligned block of 8 borrowed SGPRs as its scratch (none being dead at
/// `i`): saved to lanes 0..8 of `vgpr` before and restored right after the rewritten
/// instruction. The block avoids `reserved` and every SGPR in `avoid` (what `i` reads).
fn with_borrowed_block(i: &Inst, reserved: u128, avoid: &[(u16, u16)], vgpr: u16, shim: impl FnOnce(u128) -> Result<Vec<u32>, Refusal>) -> Result<Vec<u32>, Refusal> {
    with_borrowed(i, reserved, avoid, vgpr, 8, shim)
}

/// `with_borrowed_block` for `count` (8 or 16) SGPRs, aligned to 8, saved in lanes 0..count.
fn with_borrowed(i: &Inst, reserved: u128, avoid: &[(u16, u16)], vgpr: u16, count: u16, shim: impl FnOnce(u128) -> Result<Vec<u32>, Refusal>) -> Result<Vec<u32>, Refusal> {
    use crate::asm::{Asm, Mods, Src::{I, S, V}};
    if vgpr >= 256 {
        return Err(Refusal(format!("{:#x}: no VGPR to save scalar registers for a descriptor shim", i.pc)));
    }
    let mask = (1u128 << count) - 1;
    let block = (0..=OP_VCC_LO - count).step_by(8).find(|&b| {
        (mask << b) & reserved == 0 && avoid.iter().all(|&(start, n)| !(start < b + count && b < start + n))
    }).ok_or_else(|| Refusal(format!("{:#x}: no scalar block to borrow for a descriptor shim", i.pc)))?;
    let body = shim(mask << block)?;
    let mut save = Asm::new();
    for k in 0..count {
        save.vop3("v_writelane_b32", vgpr, &[S(block + k), I(k as i32)], Mods::default());
    }
    let mut restore = Asm::new();
    for k in 0..count {
        restore.vop3("v_readlane_b32", block + k, &[V(vgpr), I(k as i32)], Mods::default());
    }
    let mut out = save.words();
    out.extend(body);
    out.extend(restore.words());
    Ok(out)
}

/// The SGPRs a scalar buffer load reads or writes: its V#, a register offset and its
/// destination dwords.
fn scalar_load_sgprs(i: &Inst) -> Vec<(u16, u16)> {
    let dwords = match i.base_name().unwrap_or("") {
        n if n.ends_with("x16") => 16,
        n if n.ends_with("x8") => 8,
        n if n.ends_with("x4") => 4,
        n if n.ends_with("x3") => 3,
        n if n.ends_with("x2") => 2,
        _ => 1,
    };
    let mut sgprs = vec![(i.smem_sbase(), 4), (i.sdst(), dwords)];
    if i.smem_soffset() < 128 {
        sgprs.push((i.smem_soffset(), 1));
    }
    sgprs
}

/// The SGPRs a MIMG instruction reads: its T# and, for sampling, its S#.
fn mimg_sgprs(i: &Inst) -> Vec<(u16, u16)> {
    vec![(i.mimg_srsrc(), 8), (i.mimg_ssamp(), 4)]
}

/// `vsharp_shim` where no SGPRs are dead: an aligned block of 8 that the instruction does not
/// read is saved to lanes 0..8 of `vgpr` (above every VGPR the program and the other rewrites'
/// temporaries use), used as the shim's scratch, and restored right after the instruction
/// (lane moves leave SCC alone; the instruction read its operands at issue).
#[cfg(test)]
fn spilled_vsharp_shim(i: &Inst, use_info: VsharpUse, reserved: u128, dynamic_formats: bool, vgpr: u16) -> Result<Vec<u32>, Refusal> {
    with_borrowed_block(i, reserved, &[(i.buf_srsrc(), 4), (i.buf_soffset(), 1)], vgpr, |free| vsharp_shim(i, use_info, free, dynamic_formats))
}

/// The bytes a typed store writes: the components its opcode names that its format has.
fn typed_store_bytes(i: &Inst, format: u8) -> Option<u32> {
    let name = i.base_name()?;
    let n = ["_xyzw", "_xyz", "_xy", "_x"].iter().position(|s| name.ends_with(s)).map(|k| 4 - k)?;
    let f = crate::format::gfx10(format as u16)?;
    let bits: u32 = f.bits.iter().take(n).map(|&b| u32::from(b)).sum();
    (bits > 0 && bits % 8 == 0).then_some(bits / 8)
}

/// D4 lowering of the gfx1151 hang class (probe 9a11eb75, typed sub-dword structured stores
/// out of bounds): before the store, exec keeps only the lanes the guest's own bounds check
/// passes, so the host never sees an out-of-bounds one; the guest drops those stores, and so
/// do we. Bounds from the guest V# in its own registers (the shim leaves them as they are):
/// OOB_SELECT 0 (structured) checks index < NUM_RECORDS and offset + bytes <= STRIDE (offset:
/// the VGPR when OFFEN, plus the instruction's; SOFFSET is outside the bound); 1 the index
/// only; other modes no lane (no structured bound to fail). Emitted where SCC may be
/// clobbered (the shim restores it after); returns the pair holding the saved exec, restored
/// by `s_mov_b64 exec` after the store. Wave64 only.
fn oob_mask(a: &mut crate::asm::Asm, i: &Inst, bytes: u32, free: &mut u128) -> Option<u16> {
    use crate::asm::Src::{I, L, S, V};
    let src = i.buf_srsrc();
    let lim = take_sgprs(free, 1, 1)?;
    let idx = take_sgprs(free, 1, 1)?;
    let p = take_sgprs(free, 2, 2)?;
    let q = take_sgprs(free, 2, 2)?;
    // lim: STRIDE - (bytes - 1 + instruction offset), 0 when that is negative (no lane passes);
    // an offset passes when it is below lim.
    a.sop2("s_bfe_u32", lim, S(src + 1), L(0x000e_0010));
    a.sop2("s_bfe_u32", idx, S(src + 3), L(0x0002_001c));
    a.sopc("s_cmp_eq_u32", S(idx), I(0));
    a.sop2("s_cselect_b32", lim, S(lim), I(-1));
    a.sopc("s_cmp_lt_u32", S(idx), I(2));
    a.sop2("s_cselect_b32", idx, S(src + 2), I(-1));
    let sub = bytes - 1 + i.buf_offset();
    if sub > 0 {
        a.sop2("s_sub_u32", lim, S(lim), L(sub));
        a.sop2("s_cselect_b32", lim, I(0), S(lim));
    }
    let offset = if i.buf_offen() { V(i.buf_vaddr() + 1) } else { I(0) };
    a.vop3("v_cmp_lt_u32", p, &[offset, S(lim)], crate::asm::Mods::default());
    a.vop3("v_cmp_gt_u32", q, &[S(idx), V(i.buf_vaddr())], crate::asm::Mods::default());
    a.sop2("s_and_b64", p, S(p), S(q));
    a.sop1("s_and_saveexec_b64", q, S(p));
    Some(q)
}

fn vsharp_shim(i: &Inst, use_info: VsharpUse, free: u128, dynamic_formats: bool) -> Result<Vec<u32>, Refusal> {
    vsharp_shim_wave(i, use_info, free, dynamic_formats, false)
}

/// `vsharp_shim`; `wave64`: a typed sub-dword structured store is lowered with `oob_mask`.
fn vsharp_shim_wave(i: &Inst, use_info: VsharpUse, mut free: u128, dynamic_formats: bool, wave64: bool) -> Result<Vec<u32>, Refusal> {
    use crate::asm::Asm;
    use crate::asm::Src::{I, L, S};
    let Some(formatted) = vsharp_user(i)? else {
        return Err(Refusal(format!("{:#x}: instruction has no buffer descriptor to convert", i.pc)));
    };
    let host_format = if dynamic_formats {
        None
    } else if !formatted {
        if use_info.guest_format.is_some_and(|format| format >= 128) {
            return Err(Refusal(format!("{:#x}: guest V# format exceeds its field", i.pc)));
        }
        use_info.guest_format.map(|guest| (guest, if guest == 0 { 0 } else { 20 }))
    } else {
        let Some(guest) = use_info.guest_format else {
            return Err(Refusal(format!("{:#x}: formatted V# needs a proved guest format", i.pc)));
        };
        let Some(host) = host_vsharp_format(guest) else {
            return Err(Refusal(format!("{:#x}: formatted V# has no corresponding host format", i.pc)));
        };
        Some((guest, host))
    };
    let source = i.buf_srsrc();
    if source + 4 > OP_VCC_LO {
        return Err(Refusal(format!("{:#x}: V# exceeds general-purpose SGPRs", i.pc)));
    }
    let unavailable = || Refusal(format!("{:#x}: no scalar scratch registers for V# shim", i.pc));
    let descriptor = take_sgprs(&mut free, 4, 4).ok_or_else(unavailable)?;
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let mut prefix = Asm::new();
    prefix.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    prefix.sop1("s_mov_b64", descriptor, S(source));
    prefix.sop1("s_mov_b64", descriptor + 2, S(source + 2));
    // Clear guest RESOURCE_LEVEL and gfx12 compression/stride-scale fields. The
    // hardware OOB_SELECT and addressing fields are unchanged (Mesa gfx11/12-rsrc.json).
    let clear_host_fields: u32 = (3 << 18) | (0xf << 24);
    let word3 = descriptor + 3;
    if formatted && dynamic_formats {
        let format = dynamic_vsharp_format(&mut prefix, word3, &mut free).ok_or_else(unavailable)?;
        prefix.sop2("s_and_b32", word3, S(word3), L(!(clear_host_fields | (0x3f << 12))));
        prefix.sop2("s_or_b32", word3, S(word3), S(format));
    } else if host_format.is_some_and(|(guest, host)| guest as u32 == host) {
        // The common formats have identical values; keep their six low bits.
        prefix.sop2("s_and_b32", word3, S(word3), L(!clear_host_fields));
    } else {
        let format = if let Some((_, host)) = host_format {
            L(host << 12)
        } else {
            // Untyped MUBUF selects format by opcode, except INVALID means unbound.
            let temp = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
            prefix.sop2("s_bfe_u32", temp, S(word3), L(0x0007_000c));
            prefix.sop2("s_cselect_b32", temp, L(20 << 12), I(0));
            S(temp)
        };
        prefix.sop2("s_and_b32", word3, S(word3), L(!(clear_host_fields | (0x3f << 12))));
        prefix.sop2("s_or_b32", word3, S(word3), format);
    }
    let mut restore_exec = None;
    let descriptor_format = use_info.guest_format.unwrap_or(0);
    if typed_sub_dword_hang(i, descriptor_format) {
        let format = if i.enc == Enc::Mtbuf { i.mtbuf_format() as u8 } else { descriptor_format };
        if !wave64 || i.enc == Enc::Mubuf && dynamic_formats {
            return Err(Refusal(format!("{:#x}: typed sub-dword structured store (gfx1151 OOB hang class, 9a11eb75)", i.pc)));
        }
        let bytes = typed_store_bytes(i, format).ok_or_else(|| Refusal(format!("{:#x}: typed store size unknown", i.pc)))?;
        restore_exec = Some(oob_mask(&mut prefix, i, bytes, &mut free).ok_or_else(unavailable)?);
    }
    prefix.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    // Gfx12 SOFFSET can name a scalar register or zero. Keep nonzero guest
    // inline offsets in the scalar operand rather than folding into OFFSET:
    // structured mode 0 excludes SOFFSET from its payload bound.
    let scalar_offset = i.buf_soffset();
    let scalar_offset = match scalar_offset {
        0..=128 => scalar_offset,
        129..=208 | 240..=248 => {
            let reg = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
            prefix.sop1("s_mov_b32", reg, crate::asm::Src::Code(scalar_offset));
            reg
        }
        _ => return Err(Refusal(format!("{:#x}: unsupported V# scalar offset operand", i.pc))),
    };
    let mut out = prefix.words();
    out.extend([i.w0, (i.w1 & !((0x1f << 16) | (0xff << 24))) | (descriptor as u32 / 4) << 16 | (scalar_offset as u32) << 24]);
    if let Some(saved) = restore_exec {
        let mut a = Asm::new();
        a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(saved));
        out.extend(a.words());
    }
    Ok(out)
}

fn is_bvh_use(i: &Inst) -> bool {
    i.enc == Enc::Mimg && matches!(i.base_name(), Some("image_bvh_intersect_ray" | "image_bvh64_intersect_ray"))
}

/// PS5 QBVH nodes are read in place on newer RDNA. Only the resource bits
/// reserved on the guest and repurposed on the host need clearing; the base,
/// bounds, sort and return mode remain the guest's. Keep its descriptor intact.
fn bvh_shim(i: &Inst, raw: &[u32], mut free: u128) -> Result<Vec<u32>, Refusal> {
    use crate::asm::{Asm, Src::{I, L, S}};
    let source = i.mimg_srsrc();
    if raw.len() < 2 || source + 4 > OP_VCC_LO {
        return Err(Refusal(format!("{:#x}: BVH descriptor exceeds general-purpose SGPRs", i.pc)));
    }
    let unavailable = || Refusal(format!("{:#x}: no scalar scratch registers for BVH descriptor", i.pc));
    let descriptor = take_sgprs(&mut free, 4, 4).ok_or_else(unavailable)?;
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let mut a = Asm::new();
    a.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    a.sop1("s_mov_b64", descriptor, S(source));
    a.sop1("s_mov_b64", descriptor + 2, S(source + 2));
    a.sop2("s_and_b32", descriptor + 1, S(descriptor + 1), L(!(7 << 20)));
    a.sop2("s_and_b32", descriptor + 3, S(descriptor + 3), L(!(0x1f << 19)));
    a.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    let mut out = a.words();
    let mut inst = raw.to_vec();
    inst[1] = (inst[1] & !(0x1f << 16)) | (descriptor as u32 / 4) << 16;
    out.extend(inst);
    Ok(out)
}

/// MUBUF/MTBUF/MIMG instructions only read their scalar descriptors. If their
/// complete conversion prefixes are identical, the second can use the first's
/// copy. A control flow entry must execute its own prefix.
fn reuse_descriptor_copy(
    rewritten: &mut Vec<u32>, i: &Inst, previous: Option<(Enc, Vec<u32>)>, branch_entry: bool,
) -> ((Enc, Vec<u32>), bool) {
    let prefix = rewritten[..rewritten.len() - i.len as usize].to_vec();
    let reused = !branch_entry && previous.as_ref().is_some_and(|(enc, words)| *enc == i.enc && *words == prefix);
    if reused {
        rewritten.drain(..prefix.len());
    }
    ((i.enc, prefix), reused)
}

/// An untouched vector instruction or wait can leave the previous conversion
/// live. Scalar destinations, including compare masks and lane reads, may change
/// either the guest descriptor or its copy, so use the existing operand analysis.
fn descriptor_copy_transparent(i: &Inst) -> bool {
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            crate::wavemask::scalar_writes_of(i, true).into_iter().all(|r| r >= OP_VCC_LO)
        }
        Enc::Sopp => matches!(i.base_name(), Some("s_waitcnt" | "s_nop")),
        _ => false,
    }
}

/// [`common_subset_with`] for a program without calls.
pub fn common_subset(words: &[u32], code_base: Option<u64>) -> Result<(Vec<u32>, Stats), Refusal> {
    common_subset_with(words, &Opts { code_base, ..Opts::default() })
}

/// The guest program `words` as instructions every host has ([`Stats`] says what changed);
/// the words themselves when nothing needed changing.
///
/// `code_base`: the guest address the program was read at. With it `s_getpc_b64` becomes the
/// address the guest's instruction gave (two moves of constants): what the program computes from
/// it, the addresses of tables after its code, stays right wherever the result is put, because
/// guest memory is at its own addresses on the device. Without it such a program is refused.
/// Jumps and calls through registers are refused unless [`Opts::calls`] says how they are met.
pub fn common_subset_with(words: &[u32], opts: &Opts) -> Result<(Vec<u32>, Stats), Refusal> {
    common_subset_with_vsharp_uses(words, opts, &[], 0)
}

/// One descriptor use selected by a caller that has proved its guest layout.
#[derive(Clone, Copy, Debug)]
pub struct VsharpUse {
    pub pc: u32,
    /// Required for formatted MUBUF operations; optional for untyped uses if proved by the caller.
    pub guest_format: Option<u8>,
    /// A proved stride-one scalar descriptor whose byte count is dword aligned.
    /// The GFX12 scalar shim clears STRIDE in its separate descriptor copy.
    pub scalar_byte_stride: bool,
}

/// Re-encode a standalone compute program for gfx11/12 and convert V#s at selected buffer
/// use PCs. The caller proves each descriptor is a plain buffer, without cache/address
/// swizzle or ADD_TID. Formatted uses require a proved guest format with a host equivalent.
/// The shader copies the guest descriptor before converting it to host layout, preserving
/// all four bounds modes. `reserved_sgprs` excludes host ABI inputs.
pub fn common_subset_with_vsharp_uses(
    words: &[u32], opts: &Opts, shims: &[VsharpUse], reserved_sgprs: u128,
) -> Result<(Vec<u32>, Stats), Refusal> {
    common_subset_with_descriptor_uses(words, opts, shims, &[], reserved_sgprs)
}

/// Re-encode selected buffer and sampler descriptor uses, with scratch registers shared
/// by the two conversions. Every selected use must have its descriptor layout proved.
pub fn common_subset_with_descriptor_uses(
    words: &[u32], opts: &Opts, shims: &[VsharpUse], samplers: &[SamplerUse], reserved_sgprs: u128,
) -> Result<(Vec<u32>, Stats), Refusal> {
    common_subset_with_image_uses(words, opts, shims, samplers, &[], reserved_sgprs)
}

/// Re-encode selected V#, S# and linear 2D T# uses. A sampled image can
/// have both its descriptors converted, with separate scratch register groups.
pub fn common_subset_with_image_uses(
    words: &[u32], opts: &Opts, shims: &[VsharpUse], samplers: &[SamplerUse], images: &[TsharpUse], reserved_sgprs: u128,
) -> Result<(Vec<u32>, Stats), Refusal> {
    let code_base = opts.code_base;
    // Every instruction's PC and length below indexes the input words. The
    // translation decoder can fold lane loops and change those instructions.
    let code = crate::decode_words(words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
    if let Some(i) = code.iter().find(|i| i.base_name() == Some("s_trap") && !is_debug_assert_trap(i)) {
        return Err(Refusal(format!("{:#x}: unsupported trap {}", i.pc, i.simm16())));
    }
    let relative = relative_moves(&code, opts)?;
    let has_mad = code.iter().any(|i| is_mul_add(i.base_name().unwrap_or("")));
    if has_mad && !opts.float_mode.is_some_and(|mode| mode & 0x30 == 0) {
        return Err(Refusal("unfused MAD lowering requires proved f32 input/output FTZ".into()));
    }
    if has_mad || opts.calls {
        if code.iter().any(|i| match i.base_name() {
            Some("s_denorm_mode") => true,
            Some("s_setreg_b32" | "s_setreg_imm32_b32") => i.simm16() & 0x3f == 1,
            _ => false,
        }) {
            return Err(Refusal("unfused MAD with dynamic MODE writes".into()));
        }
    }
    let mut st = Stats { insts: code.len() as u32, ..Stats::default() };
    let shim_uses: crate::HashMap<_, _> = shims.iter().map(|&use_info| (use_info.pc, use_info)).collect();
    if shim_uses.len() != shims.len() {
        return Err(Refusal("duplicate buffer V# shim PC".into()));
    }
    let sampler_uses: crate::HashMap<_, _> = samplers.iter().map(|&use_info| (use_info.pc, use_info)).collect();
    if sampler_uses.len() != samplers.len() || sampler_uses.keys().any(|pc| shim_uses.contains_key(pc)) {
        return Err(Refusal("duplicate descriptor shim PC".into()));
    }
    let image_uses: crate::HashMap<_, _> = images.iter().map(|&use_info| (use_info.pc, use_info)).collect();
    if image_uses.len() != images.len() || image_uses.keys().any(|pc| shim_uses.contains_key(pc)) {
        return Err(Refusal("duplicate image descriptor shim PC".into()));
    }
    let bvh_pcs: Vec<_> = code.iter().filter(|i| is_bvh_use(i)).map(|i| i.pc).collect();
    if bvh_pcs.iter().any(|pc| shim_uses.contains_key(pc) || sampler_uses.contains_key(pc) || image_uses.contains_key(pc)) {
        return Err(Refusal("BVH resource cannot use an ordinary descriptor shim".into()));
    }
    let table_mimgs: Vec<u32> = if opts.host_image_table {
        code.iter().filter(|i| i.enc == Enc::Mimg && !is_bvh_use(i) && !sampler_uses.contains_key(&i.pc) && !image_uses.contains_key(&i.pc)).map(|i| i.pc).collect()
    } else {
        Vec::new()
    };
    let table_mimg_set: crate::HashSet<u32> = table_mimgs.iter().copied().collect();
    let scratch = if shims.is_empty() && samplers.is_empty() && images.is_empty() && bvh_pcs.is_empty() && relative.is_empty() && table_mimgs.is_empty() {
        crate::HashMap::default()
    } else {
        let mut pcs: Vec<_> = shim_uses.keys().chain(sampler_uses.keys()).chain(image_uses.keys()).chain(relative.keys()).copied().chain(bvh_pcs.iter().copied()).chain(table_mimgs.iter().copied()).collect();
        pcs.sort_unstable();
        pcs.dedup();
        let masks = scratch_sgprs_before_with_relative(&code, &pcs, &relative.keys().copied().collect(), false, false)?;
        if masks.len() != pcs.len() {
            return Err(Refusal("descriptor shim PC outside the program".into()));
        }
        masks
    };
    st.calls = code.iter().filter(|i| i.base_name() == Some("s_swappc_b64")).count() as u32;
    // Jumps through a register to a place in this code that is known now.
    let static_jumps: crate::HashMap<u32, u32> = crate::pcflow::PcFlow::of(&code).map(|f| f.static_jumps.into_iter().collect()).unwrap_or_default();
    let wanted = |i: &Inst| {
        let name = i.base_name().unwrap_or("");
        matches!(i.ext, Ext::Sdwa(_)) || is_bvh_use(i) || is_mul_add(name) || name.starts_with("s_cmpk_") || name == "s_getpc_b64" || i.is_debug_branch() || is_debug_assert_trap(i) || static_jumps.contains_key(&i.pc) || shim_uses.contains_key(&i.pc) || sampler_uses.contains_key(&i.pc) || image_uses.contains_key(&i.pc) || relative.contains_key(&i.pc) || table_mimg_set.contains(&i.pc)
    };
    if !code.iter().any(wanted) && !code.iter().any(crate::pcflow::is_pc_op) {
        st.out_insts = st.insts;
        return Ok((words.to_vec(), st));
    }
    if let Some(i) = code.iter().find(|i| matches!(i.base_name(), Some("s_setpc_b64" | "s_swappc_b64" | "s_call_b64"))) {
        if !opts.calls || i.base_name() == Some("s_call_b64") {
            return Err(Refusal(format!("{:#x}: {} (a jump through a register or a call)", i.pc, i.base_name().unwrap_or("?"))));
        }
    }
    // A jump through a register that is not known now must be a return (the address a call
    // left, the host's own). One through an address made from `s_getpc_b64` (a table of jumps)
    // would go to the guest's code: refused, by the registers the address may have reached.
    if opts.calls {
        let mut from_pc = [false; 128];
        for _ in 0..2 {
            for i in &code {
                let name = i.base_name().unwrap_or("");
                let d = i.sdst() as usize;
                if name == "s_getpc_b64" && d < 127 {
                    (from_pc[d], from_pc[d + 1]) = (true, true);
                } else if matches!(i.enc, Enc::Sop1 | Enc::Sop2) && d < 127 && !crate::pcflow::is_pc_op(i) {
                    let reads = |r: u16| (r as usize) < 128 && from_pc[r as usize];
                    let any = reads(i.ssrc0()) || i.enc == Enc::Sop2 && reads(i.ssrc1()) || name.ends_with("64") && (reads(i.ssrc0() + 1) || i.enc == Enc::Sop2 && reads(i.ssrc1() + 1));
                    if any {
                        from_pc[d] = true;
                        if name.ends_with("64") {
                            from_pc[d + 1] = true;
                        }
                    }
                }
            }
        }
        for i in &code {
            let r = i.ssrc0() as usize;
            if i.base_name() == Some("s_setpc_b64") && !static_jumps.contains_key(&i.pc) && (r >= 127 || from_pc[r] || from_pc[r + 1]) {
                return Err(Refusal(format!("{:#x}: s_setpc_b64 through an address computed from the code's own", i.pc)));
            }
        }
    }
    if code_base.is_none() && code.iter().any(|i| i.base_name() == Some("s_getpc_b64")) {
        return Err(Refusal("s_getpc_b64 without the program's address".into()));
    }
    let own_top = if relative.is_empty() { highest_vgpr(&code).map_or(0, |v| v + 1) } else { opts.guest_vgprs.unwrap() };
    let top = opts.temps_from.map_or(own_top, |t| t.max(own_top));
    if top + 4 > 256 {
        let at = code.iter().find(|i| own_top > 0 && touches_vgpr(i, own_top - 1)).map_or(String::new(), |i| format!(" (v{} at {:#x}, {})", own_top - 1, i.pc, i.base_name().unwrap_or("?")));
        return Err(Refusal(format!("no VGPR free above the program's{at}")));
    }
    let (t_mul, t_part, t_res) = (top, [top + 1, top + 2], top + 3);
    let vop2 = |name: &str| promoted(Enc::Vop2, crate::asm::opcode(crate::tables::VOP2, name));
    let (shl, shr, sar, and, or) = (vop2("v_lshlrev_b32"), vop2("v_lshrrev_b32"), vop2("v_ashrrev_i32"), vop2("v_and_b32"), vop2("v_or_b32"));
    let mut used = 0u32;
    let mul = promoted(Enc::Vop2, crate::asm::opcode(crate::tables::VOP2, "v_mul_f32"));
    let add = promoted(Enc::Vop2, crate::asm::opcode(crate::tables::VOP2, "v_add_f32"));
    let (bfe_u, bfe_i) = (crate::asm::vop3_opcode("v_bfe_u32"), crate::asm::vop3_opcode("v_bfe_i32"));
    // Each instruction's words in the result; its index in `chunks` is its index in `code`.
    let mut chunks: Vec<Vec<u32>> = Vec::with_capacity(code.len());
    let entries: crate::HashSet<_> = if scratch.is_empty() {
        crate::HashSet::default()
    } else {
        code.iter().filter_map(Inst::branch_target).chain(static_jumps.values().copied()).collect()
    };
    let mut last_copy = None;
    for i in &code {
        let previous = last_copy.take();
        let at = (i.pc / 4) as usize;
        let raw = words[at..at + i.len as usize].to_vec();
        let name = i.base_name().unwrap_or("");
        if !wanted(i) {
            if previous.is_some() && !entries.contains(&i.pc) && descriptor_copy_transparent(i) {
                last_copy = previous;
            }
            chunks.push(raw);
            st.out_insts += 1;
            continue;
        }
        let mut out: Vec<u32> = Vec::new();
        let mut n_out = 0u32;
        if table_mimg_set.contains(&i.pc) {
            let free = scratch[&i.pc] & !reserved_sgprs;
            let octet = (32..=98).step_by(4).any(|s| (free >> s) & 255 == 255);
            let rewritten = if octet {
                raw
            } else {
                // (The block's next access after the MIMG is the restore's write: dead there, so
                // ACO's octet search over liveness finds it.)
                with_borrowed_block(i, reserved_sgprs | ((1u128 << 32) - 1), &mimg_sgprs(i), top + 4, |_| Ok(raw.clone()))?
            };
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("table octet decode: {}", e.0)))?.len() as u32;
            chunks.push(rewritten);
            continue;
        }
        if let Some(moves) = relative.get(&i.pc) {
            let rewritten = relative_move(i, moves, scratch[&i.pc] & !reserved_sgprs)?;
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("relative move decode: {}", e.0)))?.len() as u32;
            st.relative_moves += 1;
            chunks.push(rewritten);
            continue;
        }
        if is_bvh_use(i) {
            let mut rewritten = bvh_shim(i, &raw, scratch[&i.pc] & !reserved_sgprs)?;
            let (copy, reused) = reuse_descriptor_copy(&mut rewritten, i, previous, entries.contains(&i.pc));
            last_copy = Some(copy);
            st.descriptor_reuses += reused as u32;
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("BVH shim decode: {}", e.0)))?.len() as u32;
            st.bvh_shims += 1;
            chunks.push(rewritten);
            continue;
        }
        if let Some(&use_info) = shim_uses.get(&i.pc) {
            let free = scratch[&i.pc] & !reserved_sgprs;
            let rewritten = if i.enc == Enc::Smem {
                // A scalar load can write its own source descriptor; every
                // subsequent scalar use must read the new guest value.
                match scalar_vsharp_shim(&code, i, free, use_info.scalar_byte_stride) {
                    // No dead SGPRs here (WRIG 06:10: CS 3088ad900, 3088e0900): borrow live ones
                    // around the load, as the vector shims do. The block avoids the load's V#,
                    // offset and destination (the result lands after the restore).
                    Err(e) if e.0.contains("no scalar scratch registers") => {
                        with_borrowed_block(i, reserved_sgprs, &scalar_load_sgprs(i), top + 4,
                            |free| scalar_vsharp_shim(&code, i, free, use_info.scalar_byte_stride))?
                    }
                    r => r?,
                }
            } else {
                if use_info.scalar_byte_stride {
                    return Err(Refusal(format!("{:#x}: scalar byte-stride proof on vector buffer use", i.pc)));
                }
                let wave64 = opts.guest_wave == Some(64);
                let masked = typed_sub_dword_hang(i, use_info.guest_format.unwrap_or(0));
                match vsharp_shim_wave(i, use_info, free, opts.dynamic_vsharp_formats, wave64) {
                    // (A masked store ends with the exec restore: its copy is not reused.)
                    Ok(words) if masked => {
                        last_copy = None;
                        st.oob_masked += 1;
                        words
                    }
                    Ok(mut words) => {
                        let (copy, reused) = reuse_descriptor_copy(&mut words, i, previous, entries.contains(&i.pc));
                        last_copy = Some(copy);
                        st.descriptor_reuses += reused as u32;
                        words
                    }
                    // No dead SGPRs here: borrow live ones around the instruction (no copy to
                    // reuse after it: they hold the program's values again).
                    Err(e) if e.0.contains("no scalar scratch registers") => {
                        with_borrowed_block(i, reserved_sgprs, &[(i.buf_srsrc(), 4), (i.buf_soffset(), 1)], top + 4,
                            |free| vsharp_shim_wave(i, use_info, free, opts.dynamic_vsharp_formats, wave64))?
                    }
                    Err(e) => return Err(e),
                }
            };
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("V# shim decode: {}", e.0)))?.len() as u32;
            st.vsharp_shims += 1;
            chunks.push(rewritten);
            continue;
        }
        if let Some(&use_info) = image_uses.get(&i.pc) {
            let sampler = sampler_uses.get(&i.pc).copied();
            match image::image_shim(i, &raw, use_info, sampler, scratch[&i.pc] & !reserved_sgprs, opts.dynamic_image_formats) {
                Ok(mut rewritten) => {
                    if use_info.table.is_none() {
                        let (copy, reused) = reuse_descriptor_copy(&mut rewritten, i, previous, entries.contains(&i.pc));
                        last_copy = Some(copy);
                        st.descriptor_reuses += reused as u32;
                    }
                    st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("T# shim decode: {}", e.0)))?.len() as u32;
                    st.tsharp_shims += 1;
                    st.sampler_shims += sampler.is_some() as u32;
                    chunks.push(rewritten);
                    continue;
                }
                Err(e) if !e.0.contains("no scalar scratch registers") => return Err(e),
                Err(_) => {}
            }
            let rewritten = with_borrowed_block(i, reserved_sgprs, &mimg_sgprs(i), top + 4,
                |free| image::image_shim(i, &raw, use_info, sampler, free, opts.dynamic_image_formats))?;
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("T# shim decode: {}", e.0)))?.len() as u32;
            st.tsharp_shims += 1;
            st.sampler_shims += sampler.is_some() as u32;
            chunks.push(rewritten);
            continue;
        }
        if let Some(&use_info) = sampler_uses.get(&i.pc) {
            // A host-table MIMG also needs a dead T# octet at s32 or above for ACO's table
            // load: keep one away from the S# shim, or borrow 16 (the shim takes the low 8).
            let mut free = scratch[&i.pc] & !reserved_sgprs;
            let table_octet = opts.host_image_table && i.enc == Enc::Mimg;
            if table_octet {
                match (32..=98u16).step_by(4).find(|&s| (free >> s) & 255 == 255) {
                    Some(s) => free &= !(0xffu128 << s),
                    None => free = 0,
                }
            }
            let borrow = |i: &Inst| if table_octet {
                with_borrowed(i, reserved_sgprs | ((1u128 << 32) - 1), &mimg_sgprs(i), top + 4, 16, |block| sampler::sampler_shim(i, &raw, use_info, 0xffu128 << block.trailing_zeros()))
            } else {
                with_borrowed_block(i, reserved_sgprs, &mimg_sgprs(i), top + 4, |free| sampler::sampler_shim(i, &raw, use_info, free))
            };
            let rewritten = match sampler::sampler_shim(i, &raw, use_info, free) {
                Ok(mut rewritten) => {
                    let (copy, reused) = reuse_descriptor_copy(&mut rewritten, i, previous, entries.contains(&i.pc));
                    last_copy = Some(copy);
                    st.descriptor_reuses += reused as u32;
                    rewritten
                }
                Err(e) if e.0.contains("no scalar scratch registers") => borrow(i)?,
                Err(e) => return Err(e),
            };
            st.out_insts += crate::decode_program(&rewritten).map_err(|e| Refusal(format!("S# shim decode: {}", e.0)))?.len() as u32;
            st.sampler_shims += 1;
            chunks.push(rewritten);
            continue;
        }
        if let Some(compare) = name.strip_prefix("s_cmpk_") {
            use crate::asm::Src::{I, S};
            let imm = if compare.ends_with("_i32") { i.simm16() as i16 as i32 } else { i.simm16() as i32 };
            let mut a = crate::asm::Asm::new();
            a.sopc(&format!("s_cmp_{compare}"), S(i.sdst()), I(imm));
            chunks.push(a.words());
            st.out_insts += 1;
            st.cmpk_lowered += 1;
            continue;
        }
        if is_debug_assert_trap(i) {
            // The translated and interpreter paths continue after debugger assertions.
            // Never submit a guest trap to the host's trap handler.
            let mut a = crate::asm::Asm::new();
            a.sopp("s_nop", 0);
            chunks.push(a.words());
            st.out_insts += 1;
            st.debug_traps += 1;
            continue;
        }
        if i.is_debug_branch() {
            // (Taken only under a debugger, to its block after the program's end: never in a
            // title's run. No branch, so nothing of it to keep in step with the code.)
            let mut a = crate::asm::Asm::new();
            a.sopp("s_nop", 0);
            chunks.push(a.words());
            st.out_insts += 1;
            st.debug_branches += 1;
            continue;
        }
        if static_jumps.contains_key(&i.pc) {
            // (Its target is put in with the branches' below.)
            let mut a = crate::asm::Asm::new();
            a.sopp("s_branch", 0);
            chunks.push(a.words());
            st.out_insts += 1;
            st.static_jumps += 1;
            continue;
        }
        if name == "s_getpc_b64" {
            // (The address after the guest's instruction, as the guest's gave it.)
            let at = code_base.unwrap_or(0) + i.pc as u64 + 4;
            let mut a = crate::asm::Asm::new();
            a.sop1("s_mov_b32", i.sdst(), crate::asm::Src::L(at as u32));
            a.sop1("s_mov_b32", i.sdst() + 1, crate::asm::Src::L((at >> 32) as u32));
            chunks.push(a.words());
            st.out_insts += 2;
            st.getpcs += 1;
            continue;
        }
        // (A part of the destination written, SDWA: the result goes to a temporary first.)
        let mut dst_part: Option<(u32, u32, u32)> = None;
        // The instruction as its VOP3 form holds it.
        let mut v = match (i.enc, i.ext) {
            (Enc::Vop3, Ext::None) => Valu { name, op3: i.op, dst: i.vdst(), srcs: [i.src(0), i.src(1), i.src(2)], n: 3, abs: i.vop3_abs(), neg: i.vop3_neg(), clamp: i.vop3_clamp(), omod: i.vop3_omod(), lit: i.lit, carry: None },
            (Enc::Vop2, Ext::None) => Valu { name, op3: promoted(i.enc, i.op), dst: i.vdst(), srcs: [i.src(0), i.src(1), 0], n: 2, abs: 0, neg: 0, clamp: false, omod: 0, lit: i.lit, carry: None },
            (Enc::Vop1 | Enc::Vop2 | Enc::Vopc, Ext::Sdwa(d)) => {
                let compare = i.enc == Enc::Vopc;
                let float = ["_f16", "_f32", "_f64"].iter().any(|t| name.contains(t));
                let (dst_sel, clamp, omod) = if compare { (6, false, 0) } else { (bits(d, 8, 3), bits(d, 13, 1) != 0, bits(d, 14, 2)) };
                // (A result of 16 bits: the SDWA form writes the whole register, zeros above the
                // result, where the VOP3 form keeps the other half: as a low word with the rest
                // zero.)
                let half = !compare && result_of_16_bits(name);
                // (With a part of the destination selected as well, the part's rule takes the
                // result's low bits out of the temporary: the same steps.)
                if half && dst_sel == 6 {
                    dst_part = Some((0, 16, 0));
                    st.sdwa_halves += 1;
                }
                if dst_sel != 6 {
                    if dst_sel > 5 || is_mul_add(name) {
                        return Err(Refusal(format!("{:#x}: {name} writes a part of its destination (SDWA) in a form not rewritten", i.pc)));
                    }
                    let (off, width) = if dst_sel < 4 { (8 * dst_sel, 8) } else { (16 * (dst_sel - 4), 16) };
                    dst_part = Some((off, width, bits(d, 11, 2)));
                }
                let n = if i.enc == Enc::Vop1 { 1 } else { 2 };
                let s0 = bits(d, 0, 8) as u16 + if bits(d, 23, 1) != 0 { 0 } else { OP_VGPR0 };
                let s1 = bits(i.w0, 9, 8) as u16 + if bits(d, 31, 1) != 0 { 0 } else { OP_VGPR0 };
                let mut srcs = [s0, s1, 0];
                let (abs, neg) = (bits(d, 21, 1) | bits(d, 29, 1) << 1, bits(d, 20, 1) | bits(d, 28, 1) << 1);
                let (abs, neg) = if n == 1 { (abs & 1, neg & 1) } else { (abs, neg) };
                // (Moves and selects take the modifiers on the sign bit, in both forms.)
                if (abs | neg) != 0 && !float && !matches!(name, "v_mov_b32" | "v_cndmask_b32") {
                    return Err(Refusal(format!("{:#x}: {name} with a sign modifier on an integer (SDWA)", i.pc)));
                }
                // A selected part of a source: taken out first.
                let mut parts = 0;
                for k in 0..n {
                    let (sel, sext) = (bits(d, 16 + 8 * k as u32, 3), bits(d, 19 + 8 * k as u32, 1) != 0);
                    let (off, width) = match sel {
                        0..=3 => (8 * sel, 8),
                        4 | 5 => (16 * (sel - 4), 16),
                        6 => continue,
                        _ => return Err(Refusal(format!("{:#x}: {name} with SDWA select {sel}", i.pc))),
                    };
                    if srcs[k] == OP_LITERAL {
                        return Err(Refusal(format!("{:#x}: {name} selects a part of a literal (SDWA)", i.pc)));
                    }
                    let t = t_part[k];
                    let b = Valu { name: "v_bfe", op3: if sext { bfe_i } else { bfe_u }, dst: t, srcs: [srcs[k], 128 + off as u16, 128 + width as u16], n: 3, abs: 0, neg: 0, clamp: false, omod: 0, lit: None, carry: None };
                    out.extend(vop3_words(&b));
                    n_out += 1;
                    srcs[k] = OP_VGPR0 + t;
                    used = used.max(2 + k as u32);
                    parts += 1;
                }
                st.sdwa_parts += parts;
                st.sdwa_plain += (parts == 0) as u32;
                let dst = if name.starts_with("v_cmpx_") {
                    // CMPX has no explicit destination operand, but its guest VOP3 encoding names EXEC.
                    crate::OP_EXEC_LO
                } else if compare {
                    if bits(d, 15, 1) != 0 { bits(d, 8, 7) as u16 } else { OP_VCC_LO }
                } else {
                    i.vdst()
                };
                let mut v = Valu { name, op3: promoted(i.enc, i.op), dst, srcs, n, abs, neg, clamp, omod, lit: i.lit, carry: None };
                if name == "v_cndmask_b32" {
                    v.srcs[2] = OP_VCC_LO;
                    v.n = 3;
                }
                // (The carry: out to VCC, and in from VCC where the instruction takes one.)
                if implicit_carry(name) {
                    v.carry = Some(OP_VCC_LO);
                    if name.starts_with("v_addc") || name.starts_with("v_subb") {
                        v.srcs[2] = OP_VCC_LO;
                        v.n = 3;
                    }
                    if (abs | neg) != 0 {
                        return Err(Refusal(format!("{:#x}: {name} with a sign modifier (SDWA)", i.pc)));
                    }
                }
                if dst_part.is_some() {
                    v.dst = t_res;
                }
                v
            }
            _ => return Err(Refusal(format!("{:#x}: {name} in a form not rewritten (DPP)", i.pc))),
        };
        if is_mul_add(name) {
            // dst = a * b + c, the product rounded before the add. (`mul d, a, b` reads a and b
            // before it writes d, so only an addend in d needs the temporary.)
            let d = OP_VGPR0 + v.dst;
            let (a, b, c, c_mods): (u16, u16, u16, u32) = match name {
                "v_mad_f32" => (v.srcs[0], v.srcs[1], v.srcs[2], 4),
                "v_mac_f32" => (v.srcs[0], v.srcs[1], d, 0),
                "v_madak_f32" => (v.srcs[0], v.srcs[1], OP_LITERAL, 0),
                _ => (v.srcs[0], OP_LITERAL, v.srcs[1], 2),
            };
            // (One literal serves all of an instruction's operands: the same in both halves.)
            let to = if c == d { t_mul } else { v.dst };
            if c == d {
                used = used.max(1);
                st.mul_add_temps += 1;
            }
            // (The multiplier's modifiers: sources 0 and 1 of the guest's; `v_madmk`'s second
            // factor is its literal, which has none.)
            let (ab_abs, ab_neg) = if name == "v_madmk_f32" { (v.abs & 1, v.neg & 1) } else { (v.abs & 3, v.neg & 3) };
            let m = Valu { name: "v_mul_f32", op3: mul, dst: to, srcs: [a, b, 0], n: 2, abs: ab_abs, neg: ab_neg, clamp: false, omod: 0, lit: v.lit, carry: None };
            let c_bit = |x: u32| if c_mods != 0 && x & c_mods != 0 { 2 } else { 0 };
            let s = Valu { name: "v_add_f32", op3: add, dst: v.dst, srcs: [OP_VGPR0 + to, c, 0], n: 2, abs: c_bit(v.abs), neg: c_bit(v.neg), clamp: v.clamp, omod: v.omod, lit: v.lit, carry: None };
            out.extend(vop3_words(&m));
            out.extend(vop3_words(&s));
            n_out += 2;
            st.mul_adds += 1;
        } else {
            if name == "v_mov_b32" && (v.abs | v.neg) != 0 {
                // Integer VOP3 moves do not support floating-point source modifiers on the host.
                let (op, mask) = match (v.abs != 0, v.neg != 0) {
                    (true, true) => ("v_or_b32", 0x8000_0000),
                    (true, false) => ("v_and_b32", 0x7fff_ffff),
                    (false, true) => ("v_xor_b32", 0x8000_0000),
                    _ => unreachable!(),
                };
                v.op3 = vop2(op);
                v.srcs[1] = OP_LITERAL;
                v.n = 2;
                v.lit = Some(mask);
                v.abs = 0;
                v.neg = 0;
            }
            v.name = name;
            out.extend(vop3_words(&v));
            n_out += 1;
        }
        if let Some((off, width, unused)) = dst_part {
            // The low `width` bits of the result at `off`; the rest zero (0), the sign above
            // and zero below (1), or kept (2).
            let (t, d) = (OP_VGPR0 + t_res, i.vdst());
            let k = |x: u32| 128 + x as u16;
            let sh = |op3: u16, dst: u16, by: u32, src: u16| Valu { name: "shift", op3, dst, srcs: [k(by), src, 0], n: 2, abs: 0, neg: 0, clamp: false, omod: 0, lit: None, carry: None };
            out.extend(vop3_words(&sh(shl, t_res, 32 - width, t)));
            n_out += 1;
            match unused {
                2 => {
                    out.extend(vop3_words(&sh(shr, t_res, 32 - width - off, t)));
                    let keep = !((((1u64 << width) - 1) as u32) << off);
                    out.extend(vop3_words(&Valu { name: "v_and_b32", op3: and, dst: d, srcs: [OP_LITERAL, OP_VGPR0 + d, 0], n: 2, abs: 0, neg: 0, clamp: false, omod: 0, lit: Some(keep), carry: None }));
                    out.extend(vop3_words(&Valu { name: "v_or_b32", op3: or, dst: d, srcs: [t, OP_VGPR0 + d, 0], n: 2, abs: 0, neg: 0, clamp: false, omod: 0, lit: None, carry: None }));
                    n_out += 3;
                }
                1 => {
                    out.extend(vop3_words(&sh(sar, d, 32 - width - off, t)));
                    n_out += 1;
                }
                _ => {
                    out.extend(vop3_words(&sh(shr, d, 32 - width - off, t)));
                    n_out += 1;
                }
            }
            used = 4;
            st.sdwa_dst_parts += (bits(match i.ext { Ext::Sdwa(d) => d, _ => 0 }, 8, 3) != 6) as u32;
        }
        st.out_insts += n_out;
        chunks.push(out);
    }
    st.temps = used;
    st.vgprs = top as u32 + used;
    // Branches: to where their targets are now. One that no longer reaches (16 bits of words)
    // goes by a relay: an `s_branch` put after an instruction nothing falls out of (another
    // `s_branch`, the program's end), which is on no path of its own.
    let index: crate::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let end_pc = code.last().map_or(0, |i| i.pc + 4 * i.len as u32);
    // (A place: instruction `k`'s first word, or relay `r`.)
    #[derive(Clone, Copy, PartialEq)]
    enum At {
        Inst(usize),
        Relay(usize),
    }
    let mut branches: Vec<(At, At)> = Vec::new();
    for (k, i) in code.iter().enumerate() {
        let Some(t) = i.branch_target().or_else(|| static_jumps.get(&i.pc).copied()) else { continue };
        let to = if t == end_pc { code.len() } else { *index.get(&t).ok_or_else(|| Refusal(format!("{:#x}: a branch into an instruction", i.pc)))? };
        branches.push((At::Inst(k), At::Inst(to)));
    }
    let dead_end = |k: usize| code[k].is_endpgm() || matches!(code[k].base_name(), Some("s_branch" | "s_setpc_b64"));
    // Relays: the instruction each stands after.
    let mut relays: Vec<usize> = Vec::new();
    let reach = i16::MAX as i64 - 8;
    let offsets = loop {
        // Where everything is, in words.
        let mut after = vec![0u32; code.len() + 1];
        for &k in &relays {
            after[k] += 1;
        }
        let mut pos = Vec::with_capacity(code.len() + 1);
        let mut at = 0i64;
        for (k, c) in chunks.iter().enumerate() {
            pos.push(at);
            at += c.len() as i64 + after[k] as i64;
        }
        pos.push(at);
        // (Relays after one instruction stand in the order they were made.)
        let relay_pos = |r: usize| pos[relays[r]] + chunks[relays[r]].len() as i64 + relays[..r].iter().filter(|&&k| k == relays[r]).count() as i64;
        let place = |a: At| match a {
            At::Inst(k) => pos[k],
            At::Relay(r) => relay_pos(r),
        };
        let far = branches.iter().position(|&(from, to)| (place(to) - place(from) - 1).abs() > reach);
        let Some(b) = far else {
            break branches.iter().map(|&(from, to)| (from, place(to) - place(from) - 1)).collect::<Vec<_>>();
        };
        let (from, to) = branches[b];
        let (p0, p1) = (place(from), place(to));
        // The dead end farthest along the way that the branch still reaches.
        let fits = |k: usize| {
            let p = pos[k] + chunks[k].len() as i64 + after[k] as i64;
            (p - p0 - 1).abs() <= reach - 64 && (p > p0.min(p1) && p < p0.max(p1))
        };
        let site = if p1 > p0 { (0..code.len()).rev().find(|&k| dead_end(k) && fits(k)) } else { (0..code.len()).find(|&k| dead_end(k) && fits(k)) };
        let Some(k) = site else {
            return Err(Refusal("a branch longer than the instruction holds, and no place for a relay".into()));
        };
        relays.push(k);
        let r = relays.len() - 1;
        branches[b].1 = At::Relay(r);
        branches.push((At::Relay(r), to));
        st.relays += 1;
        if relays.len() > 4096 {
            return Err(Refusal("a branch longer than the instruction holds (relays without end)".into()));
        }
    };
    let jump = {
        let mut a = crate::asm::Asm::new();
        a.sopp("s_branch", 0);
        a.words()[0]
    };
    let mut relay_words = vec![jump; relays.len()];
    for (from, off) in offsets {
        let w = match from {
            At::Inst(k) => &mut chunks[k][0],
            At::Relay(r) => &mut relay_words[r],
        };
        *w = *w & 0xFFFF_0000 | (off as i16 as u16) as u32;
    }
    let mut out = Vec::new();
    for (k, c) in chunks.iter().enumerate() {
        out.extend_from_slice(c);
        out.extend(relays.iter().enumerate().filter(|&(_, &at)| at == k).map(|(r, _)| relay_words[r]));
    }
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    fn common_ftz(words: &[u32], code_base: Option<u64>) -> Result<(Vec<u32>, Stats), Refusal> {
        common_subset_with(words, &Opts { code_base, float_mode: Some(0xc0), ..Opts::default() })
    }

    #[test]
    fn scalar_vsharp_shim_preserves_an_aligned_offset_aliased_by_its_destination() {
        // s_mul_i32 vcc_lo, s14, 16; s_add_i32 s14, s14, 1;
        // s_buffer_load_dwordx2 vcc_lo, s[8:11], 16 + vcc_lo.
        let mul = 0x936a_900e;
        let add = 0x810e_810e;
        let load = [0xf424_1a84, 0xd400_0010];
        let end = 0xbf81_0000;
        let code = crate::decode_words(&[mul, add, load[0], load[1], end]).unwrap();
        assert_eq!(code[2].sdst(), code[2].smem_soffset());
        let rewritten = scalar_vsharp_shim(&code, &code[2], u128::MAX, false).unwrap();
        let code = crate::decode_words(&rewritten).unwrap();
        let rewritten_load = code.last().unwrap();
        assert_eq!(rewritten_load.sdst(), OP_VCC_LO);
        assert_eq!(rewritten_load.w1, load[1]);
        assert_ne!(rewritten_load.smem_sbase(), 8);

        let bypass = crate::decode_words(&[0xbf82_0002, mul, add, load[0], load[1], end]).unwrap();
        assert!(!scalar_buffer_offset_aligned(&bypass, &bypass[3]));
        let unaligned = crate::decode_words(&[0x936a_830e, add, load[0], load[1], end]).unwrap();
        assert!(!scalar_buffer_offset_aligned(&unaligned, &unaligned[2]));

        // The remaining DeS shader uses a literal factor 160, then reuses
        // the same aligned s8 after a load, a wait and independent arithmetic.
        let literal = crate::decode_words(&[
            0x9308_ff05, 160, 0x8105_8105, 0xf428_000c, 0x1000_0020,
            0xbf8c_c07f, add, 0xf42c_020c, 0x1000_0000, end,
        ]).unwrap();
        assert_eq!(literal[2].smem_soffset(), 8);
        assert!(scalar_buffer_offset_aligned(&literal, &literal[2]));
        assert!(scalar_buffer_offset_aligned(&literal, &literal[5]));

        // An unknown opcode must not act as proof that s8 stayed intact.
        let unknown = crate::decode_words(&[
            0x9308_ff05, 160, 0x8686_0600, 0xf42c_020c, 0x1000_0000, end,
        ]).unwrap();
        assert!(!scalar_buffer_offset_aligned(&unknown, &unknown[2]));
    }

    /// Rig census bf5ff7f8 (30 skipped nodes a flip, CODEXDEV/ARCH): a GFX12 scalar buffer
    /// load whose register offset is not proved dword-aligned goes through a copy of the offset
    /// with its two low bits cleared, as the guest's scalar loads ignore them; the guest's
    /// register keeps its value. A negative or unaligned immediate, or M0, still refuses.
    /// WRIG 06:10 (CS 3088ad900 pc 0x91c, 3088e0900 pc 0x4b0): with no dead SGPRs, a scalar
    /// buffer load's shim borrows a block that holds none of the load's V#, offset or
    /// destination, saved before and restored after.
    #[test]
    fn a_scalar_load_shim_borrows_a_block_clear_of_its_operands() {
        // s_mul_i32 vcc_lo, s14, 3; s_add_i32 s14, s14, 1; s_buffer_load_dwordx2 vcc_lo, s[8:11], 16 + vcc_lo.
        let code = crate::decode_words(&[0x936a_830e, 0x810e_810e, 0xf424_1a84, 0xd400_0010, 0xbf81_0000]).unwrap();
        let load = &code[2];
        assert!(scalar_vsharp_shim(&code, load, 0, false).unwrap_err().0.contains("no scalar scratch registers"));
        let operands = scalar_load_sgprs(load);
        let out = with_borrowed_block(load, 0, &operands, 40, |free| scalar_vsharp_shim(&code, load, free, false)).unwrap();
        let out = crate::decode_words(&out).unwrap();
        let saved: Vec<u16> = out.iter().filter(|x| x.base_name() == Some("v_writelane_b32")).map(|x| x.ssrc0()).collect();
        assert_eq!(saved.len(), 8);
        for &(start, n) in &operands {
            assert!(saved.iter().all(|&s| s < start || s >= start + n), "{start}+{n} borrowed");
        }
        let restored = out.iter().filter(|x| x.base_name() == Some("v_readlane_b32")).count();
        assert_eq!(restored, 8);
        let at = out.iter().position(|x| x.enc == Enc::Smem).unwrap();
        assert!(out[..at].iter().filter(|x| x.base_name() == Some("v_writelane_b32")).count() == 8, "saved before the load");
        assert!(out[at..].iter().filter(|x| x.base_name() == Some("v_readlane_b32")).count() == 8, "restored after it");
    }

    #[test]
    fn a_gfx12_scalar_load_aligns_an_unproved_register_offset() {
        // s_mul_i32 vcc_lo, s14, 3; s_add_i32 s14, s14, 1; s_buffer_load_dwordx2 vcc_lo, s[8:11], 16 + vcc_lo.
        let add = 0x810e_810e;
        let load = [0xf424_1a84, 0xd400_0010];
        let code = crate::decode_words(&[0x936a_830e, add, load[0], load[1], 0xbf81_0000]).unwrap();
        assert!(!scalar_buffer_offset_aligned(&code, &code[2]));
        assert!(scalar_offset_alignable(&code[2]));
        let rewritten = scalar_vsharp_shim(&code, &code[2], u128::MAX, false).unwrap();
        let out = crate::decode_words(&rewritten).unwrap();
        let new_load = out.last().unwrap();
        let copy = new_load.smem_soffset();
        assert_ne!(copy, OP_VCC_LO, "the load reads a copy, not the guest's register");
        let and = out.iter().find(|x| x.base_name() == Some("s_and_b32") && x.sdst() == copy).expect("the copy is made");
        assert_eq!((and.ssrc0(), and.lit), (OP_VCC_LO, Some(!3)));
        assert!(!out.iter().any(|x| x.enc != Enc::Smem && x.sdst() == OP_VCC_LO), "vcc_lo itself is not written");
        assert_eq!(new_load.smem_offset(), 16);
        // An unaligned immediate stays refused.
        let odd = crate::decode_words(&[0x936a_830e, add, load[0], (load[1] & !0x1f_ffff) | 18, 0xbf81_0000]).unwrap();
        assert!(!scalar_offset_alignable(&odd[2]));
        assert!(scalar_vsharp_shim(&odd, &odd[2], u128::MAX, false).is_err());
    }

    #[test]
    fn dynamic_vsharp_format_maps_all_guest_values() {
        let mut a = Asm::new();
        let mut free = 0xfffe;
        let host = dynamic_vsharp_format(&mut a, 0, &mut free).unwrap() as usize;
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        for guest in 0..128u8 {
            let (s, _) = run_code(&code, 1, 0, vec![(guest as u32) << 12 | 0x30000204]);
            assert_eq!(s[host], host_vsharp_format(guest).unwrap_or(0) << 12, "format {guest}");
        }
    }

    #[test]
    fn proved_relative_vgpr_moves_preserve_registers_and_scc() {
        use crate::asm::Src::{Code, I, S, V};
        let mut a = Asm::new();
        for v in 4..8 {
            a.vop1("v_mov_b32", v, I(v as i32 + 10));
        }
        a.sop2("s_and_b32", crate::OP_M0, S(0), I(3));
        a.sopc("s_cmp_eq_u32", S(1), I(1));
        a.vop1("v_movrels_b32", 8, V(4));
        a.vop1("v_movreld_b32", 12, V(8));
        a.vop1("v_movreld_b32", 16, Code(crate::OP_SCC));
        a.sop2("s_cselect_b32", 2, I(1), I(0));
        a.end();
        let words = a.words();
        let guest = crate::decode_program(&words).unwrap();
        let opts = Opts { guest_vgprs: Some(20), ..Opts::default() };
        let (out, stats) = common_subset_with(&words, &opts).unwrap();
        assert_eq!(stats.relative_moves, 3);
        let host = crate::decode_program(&out).unwrap();
        assert!(host.iter().all(|i| !i.base_name().is_some_and(|n| n.starts_with("v_movrel"))));
        for index in 0..4 {
            for scc in 0..2 {
                let user = vec![index, scc];
                let (gs, gv) = run_code(&guest, 20, 0, user.clone());
                let (hs, hv) = run_code(&host, 20, 0, user);
                assert_eq!(gv, hv, "index {index}");
                assert_eq!(gs[2], hs[2], "index {index}, SCC {scc}");
            }
        }
        assert!(common_subset_with(&words, &Opts { guest_vgprs: Some(15), ..opts }).is_err());

        // An unproved index: every in-allocation value gets an arm (no v_movrel left), and the
        // guest and host agree for each of them.
        let mut unknown = Asm::new();
        for v in 0..20 {
            unknown.vop1("v_mov_b32", v, I(v as i32 + 100));
        }
        unknown.sop1("s_mov_b32", crate::OP_M0, S(0));
        unknown.vop1("v_movrels_b32", 1, V(0));
        unknown.end();
        let (host_words, stats) = common_subset_with(&unknown.words(), &opts).unwrap();
        assert_eq!(stats.relative_moves, 1);
        let host = crate::decode_program(&host_words).unwrap();
        assert!(host.iter().all(|i| !i.base_name().is_some_and(|n| n.starts_with("v_movrel"))));
        let guest_unknown = crate::decode_program(&unknown.words()).unwrap();
        for index in 0..20 {
            let (_, gv) = run_code(&guest_unknown, 20, 0, vec![index]);
            let (_, hv) = run_code(&host, 20, 0, vec![index]);
            assert_eq!(gv[1], hv[1], "index {index}");
        }
        // Out of range: clamped to the highest in-range register, never past the allocation.
        let (_, hv) = run_code(&host, 20, 0, vec![40]);
        assert_eq!(hv[1][0], 119);
        // A 200-register range: binary-search dispatch (no more than ~9 compares run), and the
        // guest and host still agree at the edges and between them.
        let (wide, _) = common_subset_with(&unknown.words(), &Opts { guest_vgprs: Some(200), ..opts }).unwrap();
        let wide = crate::decode_program(&wide).unwrap();
        assert!(wide.iter().all(|i| !i.base_name().is_some_and(|n| n.starts_with("v_movrel"))));
        for index in [0u32, 1, 7, 19] {
            let (_, gv) = run_code(&guest_unknown, 200, 0, vec![index]);
            let (_, hv) = run_code(&wide, 200, 0, vec![index]);
            assert_eq!(gv[1], hv[1], "index {index}");
        }

        let mut entry_loop = Asm::new();
        entry_loop.vop1("v_movrels_b32", 1, V(0));
        entry_loop.sop1("s_mov_b32", crate::OP_M0, I(2));
        entry_loop.sopp("s_branch", (-3i16) as u16);
        entry_loop.end();
        // M0 is undefined on entry, so {2} is not a proof: the unproved fallback dispatches over
        // the whole allocation (one arm per register: 20 compares before the default arm).
        let (host, stats) = common_subset_with(&entry_loop.words(), &opts).unwrap();
        assert_eq!(stats.relative_moves, 1);
        let host = crate::decode_program(&host).unwrap();
        assert_eq!(host.iter().filter(|i| i.base_name() == Some("s_cmp_lt_u32")).count(), 19);

        let mut out_of_range = Asm::new();
        out_of_range.sop1("s_mov_b32", crate::OP_M0, I(20));
        out_of_range.vop1("v_movrels_b32", 1, V(0));
        out_of_range.end();
        assert!(common_subset_with(&out_of_range.words(), &opts).is_err());

        let mut constant = Asm::new();
        constant.sop1("s_mov_b32", crate::OP_M0, I(2));
        constant.vop1("v_mov_b32", 2, I(42));
        constant.vop1("v_movrels_b32", 1, V(0));
        constant.sopc("s_cmp_eq_u32", Code(crate::OP_M0), I(2));
        constant.end();
        let (out, s) = common_subset_with(&constant.words(), &opts).unwrap();
        assert_eq!(s.relative_moves, 1);
        assert_eq!(run(&constant.words(), 16), run(&out, 16));
    }

    #[test]
    fn native_register_admission_uses_the_original_lane_loop() {
        let words = crate::laneloop::example();
        assert!(first_free_vgpr(&words).is_err());
        assert!(common_subset_with(&words, &Opts::default()).is_err());
    }

    #[test]
    fn listing_preserves_packed_interpolation_destination_half() {
        let words = [0xd75ac00e, 0x041602c4, 0xbf810000];
        let listing = listing_with(&words, |pc, _| Ok(if pc == 0 {
            (8, "v_interp_p2_f16 v14, v1, attr4.w, v5".into())
        } else {
            (4, "s_endpgm".into())
        })).unwrap();
        assert_eq!(listing, "  v_interp_p2_f16 v14, v1, attr4.w, v5 dst_half:1 clamp\n  s_endpgm\n");
    }

    #[test]
    fn packed_interpolation_attribute_bits_are_not_vgprs() {
        // v_interp_p1ll_f16 with attribute 3, channel 3, high half.
        let words = [0xd7420004, (3 | 3 << 6 | 1 << 8) | (256 + 1) << 9, 0xbf810000];
        assert_eq!(first_free_vgpr(&words).unwrap(), 5);
    }

    #[test]
    fn native_wave32_waterfall_proves_multiple_relative_reads() {
        use crate::asm::{Mods, Src::{Code, I, L, S, V}};
        let mut a = Asm::new();
        for v in 6..18 {
            a.vop1("v_mov_b32", v, I(v as i32 + 10));
        }
        a.sop1("s_mov_b32", crate::OP_VCC_LO, L(0xaaaaaaaa));
        a.sop1("s_mov_b32", 19, Code(crate::OP_EXEC_LO));
        a.sop1("s_mov_b32", 17, Code(crate::OP_EXEC_LO));
        a.vop3("v_cndmask_b32", 25, &[I(8), I(15), Code(crate::OP_VCC_LO)], Mods::default());
        a.vop1("v_ffbl_b32", 23, V(25));
        a.vop3("v_lshl_add_u32", 26, &[V(23), I(1), V(23)], Mods::default());
        let head = a.words().len();
        a.vop1("v_readfirstlane_b32", 18, V(26));
        a.vopc("v_cmpx_eq_u32", S(18), 26);
        a.sop1("s_mov_b32", crate::OP_M0, S(18));
        a.vop1("v_movrels_b32", 24, V(6));
        a.vop1("v_movrels_b32", 30, V(7));
        a.sop2("s_andn2_b32", 17, S(17), Code(crate::OP_EXEC_LO));
        a.sop1("s_mov_b32", crate::OP_EXEC_LO, S(17));
        let back = head as i32 - a.words().len() as i32 - 1;
        a.sopp("s_cbranch_scc1", back as i16 as u16);
        a.sop1("s_mov_b32", crate::OP_EXEC_LO, S(19));
        a.sop2("s_cselect_b32", 2, I(1), I(0));
        a.end();
        let words = a.words();
        let code = crate::decode_words(&words).unwrap();
        let proof = crate::translate::relative::m0_sets_native(&code, Some(32)).unwrap();
        assert_eq!(proof.len(), 2);
        assert!(proof.values().all(|values| values == &[0, 3, 6, 9]));
        let opts = Opts { guest_vgprs: Some(32), guest_wave: Some(32), ..Opts::default() };
        let (host, stats) = common_subset_with(&words, &opts).unwrap();
        assert_eq!(stats.relative_moves, 2);
        let (gs, gv) = run(&words, 32);
        let (hs, hv) = run(&host, 32);
        assert_eq!(gv, hv);
        assert_eq!(gs[2], hs[2]);
        // Under the wrong wave size the waterfall proof fails: the unproved fallback (every
        // in-allocation index) still matches the guest.
        let (host, stats) = common_subset_with(&words, &Opts { guest_wave: Some(64), ..opts }).unwrap();
        assert_eq!(stats.relative_moves, 2);
        assert_eq!(run(&words, 32).1, run(&host, 32).1);
    }

    #[test]
    fn relative_default_arm_is_an_exec_masked_move() {
        use crate::asm::Src::{Code, I, V};
        let mut guest = Asm::new();
        guest.vop1("v_movrels_b32", 24, V(6));
        let code = crate::decode_words(&guest.words()).unwrap();
        let moves = [RelativeMove { m0: 0, dst: 24, src: OP_VGPR0 + 6 },
                     RelativeMove { m0: 9, dst: 24, src: OP_VGPR0 + 15 }];
        let words = relative_move(&code[0], &moves, 1 << 10).unwrap();
        let mut sequence = words.clone();
        sequence.push(0xbf810000);
        let lowered = crate::decode_words(&sequence).unwrap();
        let default = &lowered[lowered.len() - 3];
        assert_eq!(default.base_name(), Some("v_mov_b32"));
        assert_eq!((default.vdst(), default.src(0)), (24, OP_VGPR0 + 15));
        assert!(lowered.iter().any(|i| i.base_name() == Some("s_cbranch_scc0") && i.branch_target() == Some(default.pc)));

        let mut a = Asm::new();
        a.vop1("v_mov_b32", 24, I(55));
        a.vop1("v_mov_b32", 15, I(99));
        a.sop1("s_mov_b32", 19, Code(crate::OP_EXEC_LO));
        a.sop1("s_mov_b32", crate::OP_EXEC_LO, I(0));
        a.sop1("s_mov_b32", crate::OP_M0, I(63));
        a.sopc("s_cmp_eq_u32", I(1), I(1));
        a.raw(&words);
        a.sop1("s_mov_b32", crate::OP_EXEC_LO, crate::asm::Src::S(19));
        a.sop2("s_cselect_b32", 2, I(1), I(0));
        a.end();
        let (sgprs, vgprs) = run(&a.words(), 32);
        assert!(vgprs[24][..32].iter().all(|&value| value == 55));
        assert_eq!(sgprs[2], 1);
    }

    #[test]
    fn native_wave64_waterfall_proves_wait_prefixed_relative_reads() {
        use crate::asm::{Mods, Src::{Code, I, L, S, V}};
        let mut a = Asm::new();
        for v in 6..18 {
            a.vop1("v_mov_b32", v, I(v as i32 + 10));
        }
        a.sop1("s_mov_b32", crate::OP_VCC_LO, L(0xaaaaaaaa));
        a.sop1("s_mov_b32", crate::OP_VCC_HI, L(0x55555555));
        a.sop1("s_mov_b64", 20, Code(crate::OP_EXEC_LO));
        a.sop1("s_mov_b64", 16, Code(crate::OP_EXEC_LO));
        a.vop3("v_cndmask_b32", 25, &[I(8), I(15), Code(crate::OP_VCC_LO)], Mods::default());
        a.vop1("v_ffbl_b32", 23, V(25));
        a.vop3("v_lshl_add_u32", 26, &[V(23), I(1), V(23)], Mods::default());
        let head = a.words().len();
        a.sopp("s_nop", 0);
        a.vop1("v_readfirstlane_b32", 18, V(26));
        a.vopc("v_cmpx_eq_u32", S(18), 26);
        a.sop1("s_mov_b32", crate::OP_M0, S(18));
        a.vop1("v_movrels_b32", 24, V(6));
        a.vop1("v_movrels_b32", 30, V(7));
        a.sop2("s_andn2_b64", 16, S(16), Code(crate::OP_EXEC_LO));
        a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(16));
        let back = head as i32 - a.words().len() as i32 - 1;
        a.sopp("s_cbranch_scc1", back as i16 as u16);
        a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(20));
        a.sop2("s_cselect_b32", 2, I(1), I(0));
        a.end();
        let words = a.words();
        let code = crate::decode_words(&words).unwrap();
        let proof = crate::translate::relative::m0_sets_native(&code, Some(64)).unwrap();
        assert_eq!(proof.len(), 2);
        assert!(proof.values().all(|values| values == &[0, 3, 6, 9]));
        let opts = Opts { guest_vgprs: Some(32), guest_wave: Some(64), ..Opts::default() };
        let (host, stats) = common_subset_with(&words, &opts).unwrap();
        assert_eq!(stats.relative_moves, 2);
        let (gs, gv) = run_code_wave(&code, 32, 0x10_7000_0000, vec![], true);
        let (hs, hv) = run_code_wave(&crate::decode_words(&host).unwrap(), 32, 0x10_7000_0000, vec![], true);
        assert_eq!(gv, hv);
        assert_eq!(gs[2], hs[2]);
        // Wrong wave size: the proof fails and the unproved fallback is used.
        assert_eq!(common_subset_with(&words, &Opts { guest_wave: Some(32), ..opts }).unwrap().1.relative_moves, 2);
    }

    #[test]
    fn listing_checks_lengths_and_labels_from_encoded_branches() {
        let mut a = Asm::new();
        a.sopp("s_cbranch_scc0", 1);
        a.vop1("v_mov_b32", 0, V(1));
        a.end();
        let words = a.words();
        let decode = |pc, _: &[u32]| Ok((4, match pc {
            0 => "s_cbranch_scc0 1",
            4 => "v_mov_b32_e32 v0, v1",
            8 => "s_endpgm",
            _ => unreachable!(),
        }.to_owned()));
        assert_eq!(listing_with(&words, decode).unwrap(), "  s_cbranch_scc0 L8\n  v_mov_b32_e32 v0, v1\nL8:\n  s_endpgm\n");
        assert!(listing_with(&words, |_, _| Ok((8, "s_cbranch_scc0 1".to_owned()))).is_err());
        assert!(listing_with(&words, |_, _| Ok((4, "s_branch 1".to_owned()))).is_err());
        let mut bad = words;
        bad[0] |= 0x10;
        assert!(listing_with(&bad, decode).is_err());
    }

    #[test]
    fn bvh_copy_clears_only_guest_reserved_host_flags() {
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 0, crate::asm::Src::I(5));
        let mut words = a.words();
        // image_bvh64_intersect_ray v[12:15], v[0:11], s[0:3]
        words.extend([0xf19c_9f01, 0x0000_0c00]);
        let mut a = Asm::new();
        a.end();
        words.extend(a.words());
        let guest = vec![0x10000000, 0x80700000, 0xffff, 0x80f80000];
        let (out, stats) = common_subset_with_vsharp_uses(&words, &Opts::default(), &[], 0xf).unwrap();
        assert_eq!(stats.bvh_shims, 1);
        let code = crate::decode_program(&out).unwrap();
        let bvh = code.iter().find(|i| is_bvh_use(i)).unwrap();
        let descriptor = bvh.mimg_srsrc() as usize;
        assert_ne!(descriptor, 0);
        let (original_s, original_v) = run_code(&crate::decode_program(&words).unwrap(), 16, 0, guest.clone());
        let (s, v) = run_code(&code, 16, 0, guest.clone());
        assert_eq!(&s[..4], &original_s[..4]);
        assert_eq!(&s[descriptor..descriptor + 4], &[guest[0], guest[1] & !(7 << 20), guest[2], guest[3] & !(0x1f << 19)]);
        assert_eq!(&v[12..16], &original_v[12..16]);
    }

    #[test]
    fn debugger_assertion_trap_is_a_fallthrough_noop() {
        let mut a = Asm::new();
        a.sopp("s_trap", 1);
        a.end();
        let words = a.words();
        assert!(scratch_sgprs_before(&crate::decode_words(&words).unwrap(), &[0]).is_ok());
        let (out, stats) = common_subset(&words, None).unwrap();
        let code = crate::decode_words(&out).unwrap();
        assert_eq!(code[0].base_name(), Some("s_nop"));
        assert_eq!(stats.debug_traps, 1);
        for trap in [0, 2, 255] {
            let mut a = Asm::new();
            a.sopp("s_trap", trap);
            a.end();
            let words = a.words();
            assert!(common_subset(&words, None).is_err());
            assert!(scratch_sgprs_before(&crate::decode_words(&words).unwrap(), &[0]).is_err());
        }
    }

    #[test]
    fn native_requires_known_vgpr_bounds_and_ftz_for_mad() {
        let mut a = Asm::new();
        a.vop1("v_movrels_b32", 1, V(0));
        a.end();
        assert!(first_free_vgpr(&a.words()).is_err());
        assert!(common_ftz(&a.words(), None).is_err());

        let mut a = Asm::new();
        a.vop3("v_mad_f32", 3, &[V(1), V(2), V(3)], Default::default());
        a.end();
        let words = a.words();
        assert!(common_subset(&words, None).is_err());
        for mode in [0x10, 0x20, 0x30] {
            assert!(common_subset_with(&words, &Opts { float_mode: Some(mode), ..Opts::default() }).is_err());
        }
        assert!(common_ftz(&words, None).is_ok());
        let mut a = Asm::new();
        a.vop3("v_mad_f32", 3, &[V(1), V(2), V(3)], Default::default());
        let mut words = a.words();
        words.push(0xbf80_0000 | (crate::asm::opcode(crate::tables::SOPP, "s_denorm_mode") as u32) << 16);
        let mut a = Asm::new();
        a.end();
        words.extend(a.words());
        assert!(common_ftz(&words, None).is_err());
    }

    use super::*;
    use crate::asm::{Asm, Src::{L, V}};
    use crate::emu::{Env, Group, Launch};

    struct NoMem;
    impl Env for NoMem {
        fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        fn write(&mut self, _: u64, _: &[u8]) {}
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }

    /// The registers a program leaves (SGPRs, and VGPRs `0..vgprs` of 32 lanes), by the reference
    /// interpreter.
    fn run(words: &[u32], vgprs: usize) -> (Vec<u32>, Vec<[u32; 64]>) {
        run_code(&crate::decode_program(words).unwrap(), vgprs, 0x10_7000_0000, vec![])
    }

    /// The same for decoded (linked) code at `code_base` with `user` in the first SGPRs.
    fn run_code(code: &[Inst], vgprs: usize, code_base: u64, user: Vec<u32>) -> (Vec<u32>, Vec<[u32; 64]>) {
        run_code_wave(code, vgprs, code_base, user, false)
    }

    fn run_code_wave(code: &[Inst], vgprs: usize, code_base: u64, user: Vec<u32>, wave64: bool) -> (Vec<u32>, Vec<[u32; 64]>) {
        let last = std::rc::Rc::new(std::cell::RefCell::new((Vec::new(), Vec::new())));
        let mut env = NoMem;
        let launch = Launch { wave64, local_size: [if wave64 { 64 } else { 32 }, 1, 1], rsrc2: (user.len() as u32) << 1, user, group: [0; 3], threads: [0; 3], lds_bytes: 0, code_base, float_mode: 0xC0, probe: None };
        {
            let mut g = Group::new(code, &mut env, launch);
            let l = last.clone();
            g.trace = Some(Box::new(move |_, _, s, v| *l.borrow_mut() = (s.to_vec(), v[..vgprs].to_vec())));
            g.run(10_000_000).unwrap();
        }
        let r = last.borrow().clone();
        r
    }

    fn vop2_raw(name: &str, dst: u32, src0: u32, vsrc1: u32) -> u32 {
        (crate::asm::opcode(crate::tables::VOP2, name) as u32) << 25 | dst << 17 | vsrc1 << 9 | src0
    }

    #[test]
    fn plain_vsharp_shim_preserves_aliasing_load_exec_vcc_and_scc() {
        use crate::asm::Src::{I, S};
        use crate::conformance::{Case, run_emu};
        for mode in 0..4u32 {
            let mut a = Asm::new();
            if mode <= 1 {
                a.sop2("s_or_b32", 1, S(1), L(6 << 16));
            }
            a.sop1("s_mov_b32", 2, I(if mode == 3 { 6 } else { 1 }));
            a.sop2("s_and_b32", 3, S(3), L(0xcfff_ffff));
            a.sop2("s_or_b32", 3, S(3), L(mode << 28));
            a.vop2("v_and_b32", 1, I(3), 0);
            a.vop2("v_lshlrev_b32", 1, I(2), 1);
            a.vop2("v_lshlrev_b32", 2, I(2), 0);
            a.sop1("s_mov_b64", OP_VCC_LO, I(-1));
            a.sopc("s_cmp_eq_u32", I(0), I(0));
            let pc = a.words().len() as u32 * 4;
            a.mubuf("buffer_load_dword", 1, 1, 0, I(0), 0, true, false);
            a.sop2("s_cselect_b32", 8, I(1), I(0));
            a.vop2("v_add_u32", 1, S(8), 1);
            a.vop3("v_cndmask_b32", 1, &[I(0), V(1), S(OP_VCC_LO)], Default::default());
            a.mubuf("buffer_store_dword", 1, 2, 4, I(0), 0, true, false);
            a.end();
            let mut case = Case {
                name: "plain V# shim".into(), wave64: true, waves: 1, lds: 0,
                code: a.words(), input: vec![0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444],
                expect: if matches!(mode, 0 | 3) {
                    [0x1111_1112, 1, 1, 1].repeat(16)
                } else {
                    [0x1111_1112, 0x2222_2223, 0x3333_3334, 0x4444_4445].repeat(16)
                }, slots: vec![],
            };
            assert_eq!(run_emu(&case).unwrap(), case.expect);
            let use_info = VsharpUse { pc, guest_format: None, scalar_byte_stride: false };
            let (out, stats) = common_subset_with_vsharp_uses(&case.code, &Opts::default(), &[use_info], 0xff).unwrap();
            assert_eq!(stats.vsharp_shims, 1);
            case.code = out;
            assert_eq!(run_emu(&case).unwrap(), case.expect);
        }
    }

    #[test]
    fn host_table_scratch_sees_a_borrowed_octet_dead_at_its_mimg() {
        use crate::asm::{Asm, Src::S};
        // s[32:105] all live across the MIMG (read after it): no dead octet.
        let busy = |a: &mut Asm| for r in (32..104).step_by(2) { a.sop2("s_add_u32", 0, S(r), S(r + 1)); };
        let mimg = [0xF000_0108u32, 1 << 16 | 2 << 8]; // image_load v2, v0, s[4:11] dmask 1, 2D
        let mut plain = Asm::new();
        plain.raw(&mimg);
        busy(&mut plain);
        plain.end();
        let code = crate::decode_words(&plain.words()).unwrap();
        assert_eq!(code[0].base_name(), Some("image_load"));
        let free = scratch_sgprs_before_with_relative(&code, &[0], &crate::HashSet::default(), true, false).unwrap()[&0];
        assert_eq!((free >> 32) & 0xff, 0);
        let borrowed = with_borrowed_block(&code[0], (1u128 << 32) - 1, &mimg_sgprs(&code[0]), 40, |_| Ok(mimg.to_vec())).unwrap();
        let mut a = Asm::new();
        a.raw(&borrowed);
        busy(&mut a);
        a.end();
        let code = crate::decode_words(&a.words()).unwrap();
        let at = code.iter().find(|i| i.enc == Enc::Mimg).unwrap().pc;
        let free = scratch_sgprs_before_with_relative(&code, &[at], &crate::HashSet::default(), true, false).unwrap()[&at];
        assert_eq!((free >> 32) & 0xff, 0xff, "the borrowed block s[32:39] is dead at the MIMG");
    }

    #[test]
    fn spilled_vsharp_shim_borrows_and_restores_a_scalar_block() {
        use crate::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_store_dword", 1, 2, 4, I(0), 0, true, false);
        a.end();
        let code = crate::decode_words(&a.words()).unwrap();
        let use_info = VsharpUse { pc: 0, guest_format: None, scalar_byte_stride: false };
        // s[4:7] is the V#: the block skips 0..8 and takes s[8:15]; s[0:7]... reserved 0x3.
        let out = spilled_vsharp_shim(&code[0], use_info, 0x3, false, 40).unwrap();
        let insts = crate::decode_words(&out).unwrap();
        let names: Vec<_> = insts.iter().map(|i| i.base_name().unwrap_or("?").to_string()).collect();
        assert!(names[..8].iter().all(|n| n.starts_with("v_writelane_b32")), "{names:?}");
        assert!(names[names.len() - 8..].iter().all(|n| n.starts_with("v_readlane_b32")), "{names:?}");
        assert_eq!(names.iter().filter(|n| n.as_str() == "buffer_store_dword").count(), 1);
        let store = insts.iter().find(|i| i.base_name() == Some("buffer_store_dword")).unwrap();
        assert!((8..16).contains(&store.buf_srsrc()), "the shim's copy is in the borrowed block");
        assert!(spilled_vsharp_shim(&code[0], use_info, u128::MAX, false, 40).is_err());
        assert!(spilled_vsharp_shim(&code[0], use_info, 0, false, 256).is_err());
    }

    #[test]
    fn formatted_vsharp_shim_handles_index_only_addresses() {
        use crate::asm::Src::{I, S};
        use crate::conformance::{Case, run_emu};
        assert_eq!(host_vsharp_format(20), Some(20));
        assert_eq!(host_vsharp_format(36), Some(30));
        assert_eq!(host_vsharp_format(45), Some(33));
        assert_eq!(host_vsharp_format(69), Some(55));
        assert_eq!(host_vsharp_format(77), Some(63));
        assert_eq!(host_vsharp_format(30), None);
        assert_eq!(host_vsharp_format(47), None);
        let mut a = Asm::new();
        a.sop2("s_or_b32", 1, S(1), L(4 << 16));
        a.sop1("s_mov_b32", 2, I(4));
        a.sop2("s_and_b32", 3, S(3), L(0xcfff_ffff));
        let pc = 4 * a.words().len() as u32;
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, false, true);
        a.vop2("v_lshlrev_b32", 2, I(2), 0);
        a.mubuf("buffer_store_dword", 1, 2, 4, I(0), 0, true, false);
        a.end();
        let input = vec![1.0f32.to_bits(), 2.0f32.to_bits(), 3.0f32.to_bits(), 4.0f32.to_bits()];
        let mut expect = vec![0; 64];
        expect[..4].copy_from_slice(&input);
        let mut case = Case { name: "formatted V# shim".into(), wave64: true, waves: 1, lds: 0,
            code: a.words(), input, expect, slots: vec![] };
        assert_eq!(run_emu(&case).unwrap(), case.expect);
        assert!(common_subset_with_vsharp_uses(&case.code, &Opts::default(), &[VsharpUse { pc, guest_format: None, scalar_byte_stride: false }], 0xff).is_err());
        let use_info = VsharpUse { pc, guest_format: Some(22), scalar_byte_stride: false };
        let (out, _) = common_subset_with_vsharp_uses(&case.code, &Opts::default(), &[use_info], 0xff).unwrap();
        case.code = out;
        assert_eq!(run_emu(&case).unwrap(), case.expect);
    }

    #[test]
    fn host_table_scratch_keeps_sampler_and_other_live_inputs() {
        // MIMG T# s[32:39] overlaps S# s[36:39]. A later scalar load
        // unconditionally defines s[48:55] before the scalar consumer.
        let mut words = vec![0xf09c0108, 0x0128070c, 0xf40c0c04, 0xfa000000];
        let mut tail = Asm::new();
        tail.sop1("s_mov_b32", 10, crate::asm::Src::S(48));
        tail.end();
        words.extend(tail.words());
        let code = crate::decode_words(&words).unwrap();
        assert_eq!((code[0].mimg_srsrc(), code[0].mimg_ssamp(), code[1].sdst()), (32, 36, 48));
        let ordinary = scratch_sgprs_before(&code, &[0]).unwrap()[&0];
        let replaced = scratch_sgprs_before_with_relative(&code, &[0], &crate::HashSet::default(), true, false).unwrap()[&0];
        assert_eq!(ordinary & (15u128 << 32), 0);
        assert_eq!(replaced & (15u128 << 32), 15u128 << 32);
        assert_eq!(replaced & (15u128 << 36), 0);
        assert_eq!(ordinary & (1u128 << 48), 0);
        assert_eq!(replaced & (255u128 << 48), 255u128 << 48);
    }

    #[test]
    fn packed_d16_vsharp_shim_preserves_hardware_result_and_exec() {
        use crate::asm::Src::I;
        let mut a = Asm::new();
        a.mubuf("buffer_load_format_d16_x", 1, 0, 0, I(0), 0, false, true);
        a.end();
        let use_info = VsharpUse { pc: 0, guest_format: Some(11), scalar_byte_stride: false };
        let (out, _) = common_subset_with_vsharp_uses(&a.words(), &Opts::default(), &[use_info], 0xf).unwrap();
        let code = crate::decode_program(&out).unwrap();
        assert_eq!(code.iter().filter(|i| i.base_name() == Some("buffer_load_format_d16_x")).count(), 1);
        assert!(!code.iter().any(|i| matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc)));
    }

    #[test]
    fn vsharp_shim_keeps_per_dword_store_bounds() {
        use crate::asm::Src::{I, S};
        use crate::conformance::{Case, run_emu, UNWRITTEN};
        for mode in [0u32, 3] {
            let mut a = Asm::new();
            if mode == 0 {
                a.sop2("s_or_b32", 5, S(5), L(12 << 16));
                a.sop1("s_mov_b32", 6, I(1));
                a.sop2("s_and_b32", 7, S(7), L(0xcfff_ffff));
            } else {
                a.sop1("s_mov_b32", 6, I(12));
            }
            a.vop1("v_mov_b32", 1, L(0x1111_1111));
            a.vop1("v_mov_b32", 2, L(0x2222_2222));
            a.vop2("v_and_b32", 3, I(3), 0);
            a.vop2("v_lshlrev_b32", 3, I(3), 3);
            let pc = 4 * a.words().len() as u32;
            a.mubuf("buffer_store_dwordx2", 1, 3, 4, I(0), 0, true, false);
            a.end();
            let mut case = Case {
                name: "plain V# store shim".into(), wave64: true, waves: 1, lds: 0,
                code: a.words(), input: vec![0],
                expect: vec![0x1111_1111, 0x2222_2222, 0x1111_1111, UNWRITTEN, UNWRITTEN, UNWRITTEN, UNWRITTEN, UNWRITTEN],
                slots: vec![],
            };
            assert_eq!(run_emu(&case).unwrap(), case.expect);
            let use_info = VsharpUse { pc, guest_format: None, scalar_byte_stride: false };
            let (out, _) = common_subset_with_vsharp_uses(&case.code, &Opts::default(), &[use_info], 0xff).unwrap();
            case.code = out;
            assert_eq!(run_emu(&case).unwrap(), case.expect);
        }
    }

    /// D4 (SWAP 01:41: draw everything): a typed sub-dword structured store, the gfx1151 hang
    /// class (probe 9a11eb75: a 16-bit typed store at offset == stride), is no longer refused:
    /// the shim masks off the lanes the guest's bounds check fails, so the host never stores
    /// out of bounds, and the program writes what the guest's does. Lanes past NUM_RECORDS,
    /// lanes at or past STRIDE, with OOB_SELECT 0 (both checked) and 1 (the index only).
    #[test]
    fn a_typed_sub_dword_structured_store_masks_its_out_of_bounds_lanes() {
        use crate::asm::Src::{I, S};
        use crate::conformance::{Case, run_emu};
        for mode in [0u32, 1] {
            let mut a = Asm::new();
            // s[4:7]: stride 8, 3 records, format 16_UINT (11), OOB_SELECT `mode`.
            a.sop2("s_and_b32", 5, S(5), L(0xc000_ffff));
            a.sop2("s_or_b32", 5, S(5), L(8 << 16));
            a.sop1("s_mov_b32", 6, I(3));
            a.sop2("s_and_b32", 7, S(7), L(!((3 << 28) | (0x7f << 12))));
            a.sop2("s_or_b32", 7, S(7), L(mode << 28 | 11 << 12));
            // Lane l: index l / 8 (0..7), offset (l % 8) * 2 (0..14), data 0x100 + l.
            a.vop2("v_lshrrev_b32", 2, I(3), 0);
            a.vop2("v_and_b32", 3, I(7), 0);
            a.vop2("v_lshlrev_b32", 3, I(1), 3);
            a.vop2("v_add_u32", 1, L(0x100), 0);
            let pc = 4 * a.words().len() as u32;
            a.mubuf("buffer_store_format_x", 1, 2, 4, I(0), 0, true, true);
            a.end();
            let mut case = Case {
                name: "typed sub-dword structured store".into(), wave64: true, waves: 1, lds: 0,
                code: a.words(), input: vec![0], expect: vec![crate::conformance::UNWRITTEN; 16], slots: vec![],
            };
            let guest = run_emu(&case).unwrap();
            assert!(guest.iter().any(|&w| w != crate::conformance::UNWRITTEN), "the guest stores some lanes");
            let use_info = VsharpUse { pc, guest_format: Some(11), scalar_byte_stride: false };
            let opts = Opts { guest_wave: Some(64), ..Opts::default() };
            let (out, st) = common_subset_with_vsharp_uses(&case.code, &opts, &[use_info], 0xff).unwrap();
            assert_eq!(st.oob_masked, 1);
            case.code = out;
            assert_eq!(run_emu(&case).unwrap(), guest, "OOB_SELECT {mode}");
            // Wave32 keeps the refusal.
            let opts = Opts { guest_wave: Some(32), ..Opts::default() };
            assert!(common_subset_with_vsharp_uses(&a.words(), &opts, &[use_info], 0xff).is_err());
        }
    }

    #[test]
    fn raw_vsharp_shim_keeps_invalid_resource_unbound() {
        use crate::asm::Src::{I, S};
        use crate::conformance::{Case, run_emu};
        let mut a = Asm::new();
        a.sop2("s_and_b32", 3, S(3), L(!(0x7f << 12)));
        let pc = 4 * a.words().len() as u32;
        a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, false, false);
        a.vop2("v_lshlrev_b32", 2, I(2), 0);
        a.mubuf("buffer_store_dword", 1, 2, 4, I(0), 0, true, false);
        a.end();
        let mut case = Case { name: "unbound V#".into(), wave64: true, waves: 1, lds: 0,
            code: a.words(), input: vec![0x1111_1111], expect: vec![0;64], slots: vec![] };
        assert_eq!(run_emu(&case).unwrap(), case.expect);
        let original = case.code.clone();
        for guest_format in [None, Some(0)] {
            let use_info = VsharpUse { pc, guest_format, scalar_byte_stride: false };
            let (out, _) = common_subset_with_vsharp_uses(&original, &Opts::default(), &[use_info], 0xff).unwrap();
            case.code = out;
            assert_eq!(run_emu(&case).unwrap(), case.expect);
        }
    }

    #[test]
    fn vsharp_admission_checks_snapshots_and_formatted_values() {
        use crate::asm::Src::I;
        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, false, true);
        a.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, true, false);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 8, 0, false, false);
        assert!(plan.errors.is_empty());
        let mut words = vec![Some(crate::conformance::raw_buffer(0x1000, 64)); plan.resources.len()];
        let uses = plain_vsharp_uses(&code, &plan, &words).unwrap();
        assert_eq!(uses.len(), 2);
        assert!(uses.iter().all(|u| u.guest_format == Some(22)));
        let input = plan.inst_res[&code[0].pc].0;
        let good = words[input].unwrap();
        let mut bad = good;
        bad[1] |= 1 << 31;
        words[input] = Some(bad);
        assert!(plain_vsharp_uses(&code, &plan, &words).is_err());
        bad = good;
        bad[3] = (good[3] & !(0x7f << 12)) | (30 << 12);
        words[input] = Some(bad);
        assert!(plain_vsharp_uses(&code, &plan, &words).is_err());
        words[input] = None;
        assert!(plain_vsharp_uses(&code, &plan, &words).is_err());
        words[input] = Some(good);
        let (out, st) = common_subset_with_vsharp_uses(&a.words(), &Opts::default(), &plain_vsharp_uses(&code, &plan, &words).unwrap(), 0xff).unwrap();
        assert!(crate::decode_program(&out).is_ok());
        assert_eq!(st.vsharp_shims, 2);
    }

    #[test]
    fn mtbuf_keeps_explicit_format_and_converts_valid_descriptor() {
        use crate::asm::Src::I;
        let mut a = Asm::new();
        a.mtbuf("tbuffer_load_format_xyzw", 1, 0, 0, I(0), 0, true, false, 56);
        a.end();
        let words = a.words();
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 4, 0, false, false);
        let resource = plan.inst_res[&0].0;
        let mut snapshots = vec![None; plan.resources.len()];
        let guest = crate::conformance::raw_buffer(0x1000, 64);
        snapshots[resource] = Some(guest);
        let uses = plain_vsharp_uses(&code, &plan, &snapshots).unwrap();
        assert_eq!(uses[0].guest_format, Some(22));
        let (out, stats) = common_subset_with_vsharp_uses(&words, &Opts::default(), &uses, 0xf).unwrap();
        assert_eq!(stats.vsharp_shims, 1);
        let code = crate::decode_program(&out).unwrap();
        let ins = code.iter().find(|i| i.enc == Enc::Mtbuf).unwrap();
        assert_eq!(ins.mtbuf_format(), 56);
        assert_ne!(ins.buf_srsrc(), 0);
        assert_eq!(ins.w0, words[0]);
        assert_eq!(ins.w1 & !(0x1f << 16), words[1] & !(0x1f << 16));
        let mut invalid = guest;
        invalid[3] &= !(0x7f << 12);
        snapshots[resource] = Some(invalid);
        let code = crate::decode_program(&words).unwrap();
        assert!(plain_vsharp_uses(&code, &plan, &snapshots).is_err());
    }

    #[test]
    fn vsharp_materializes_nonzero_inline_scalar_offset_without_folding_it() {
        use crate::asm::Src::I;
        let mut a = Asm::new();
        a.mubuf("buffer_load_dword", 1, 0, 0, I(4), 2, false, false);
        a.end();
        let words = a.words();
        let uses = [VsharpUse { pc: 0, guest_format: Some(20), scalar_byte_stride: false }];
        let (out, _) = common_subset_with_vsharp_uses(&words, &Opts::default(), &uses, 0xf).unwrap();
        let code = crate::decode_program(&out).unwrap();
        let mem = code.iter().position(|i| i.enc == Enc::Mubuf).unwrap();
        let offset = code[mem].buf_soffset();
        assert!(offset < OP_VCC_LO && offset >= 4);
        assert_eq!(code[mem].buf_offset(), 2);
        assert_eq!(code[mem - 1].base_name(), Some("s_mov_b32"));
        assert_eq!((code[mem - 1].sdst(), code[mem - 1].ssrc0()), (offset, 132));
    }

    #[test]
    fn scalar_scratch_respects_branch_uses_and_definite_writes() {
        use crate::asm::Src::{I, S, V};
        let mut a = Asm::new();
        a.sopp("s_cbranch_scc0", 1);
        a.vop1("v_mov_b32", 1, S(12));
        a.sop1("s_mov_b32", 20, I(0));
        a.vop3("v_cndmask_b32", 2, &[V(0), V(1), S(30)], Default::default());
        a.vop1("v_mov_b32", 3, S(20));
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let pcs: Vec<_> = code.iter().map(|i| i.pc).collect();
        let masks = scratch_sgprs_before(&code, &pcs).unwrap();
        let free = |index: usize, r: u32| masks[&pcs[index]] & (1u128 << r) != 0;
        assert!(!free(0, 12));
        assert!(free(0, 20));
        assert!(!free(0, 30));
        assert!(!free(0, 31));
        assert!(!free(3, 20));
        assert!(free(5, 12));
    }

    #[test]
    fn a_vector_source_counts_the_scalar_registers_it_spans() {
        use crate::asm::Src::{S, V};
        let reads = |build: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            build(&mut a);
            a.end();
            scalar_reads(&crate::decode_program(&a.words()).unwrap()[0])
        };
        // One register: the pair above it is not read.
        assert_eq!(reads(&|a| a.vop1("v_mov_b32", 1, S(19))), 1 << 19);
        assert_eq!(reads(&|a| a.vop2("v_add_f32", 1, S(19), 2)), 1 << 19);
        assert_eq!(reads(&|a| a.vop3("v_fma_f32", 1, &[V(0), S(19), V(2)], Default::default())), 1 << 19);
        // A lane mask and a 64-bit operation: pairs.
        assert_eq!(reads(&|a| a.vop3("v_cndmask_b32", 1, &[V(0), V(2), S(30)], Default::default())), 3 << 30);
        assert_eq!(reads(&|a| a.vop3("v_cndmask_b32", 1, &[S(19), V(2), S(30)], Default::default())), 3 << 30 | 1 << 19);
        assert_eq!(reads(&|a| a.vop3("v_add_f64", 2, &[S(18), V(4)], Default::default())), 3 << 18);
    }

    #[test]
    fn sampler_copy_converts_fields_and_preserves_scc() {
        use crate::asm::Src::{I, L};
        let guest = [0x1234_5678, 0xa973_4567, 0x2567_89ab, 0xc000_0abc];
        for host in [NativeGfx::Gfx11, NativeGfx::Gfx12] {
            for scc in [0, 1] {
                let mut a = Asm::new();
                for (idx, word) in guest.into_iter().enumerate() {
                    a.sop1("s_mov_b32", 8 + idx as u16, L(word));
                }
                a.sopc("s_cmp_lg_u32", I(scc), I(0));
                let (prefix, desc) = sampler::sampler_prefix(8, 0xffff_0000, host, 0).unwrap();
                let border_mask = crate::decode_program(&prefix).unwrap().into_iter().find(|i| {
                    i.base_name() == Some("s_and_b32") && i.sdst() == desc + 3
                }).unwrap();
                assert_eq!(border_mask.ssrc1(), 245);
                assert_eq!(border_mask.len, 1);
                a.raw(&prefix);
                a.sop2("s_cselect_b32", 31, I(1), I(0));
                a.end();
                let (sgprs, _) = run(&a.words(), 1);
                let mut expected = guest;
                expected[3] = 0xc000_0000 | (0xabc << 18);
                if host == NativeGfx::Gfx12 {
                    expected[1] = 0xa000_0567 | (0x734 << 13);
                    expected[2] = 0x6567_89ab;
                    expected[3] |= 2;
                }
                assert_eq!(&sgprs[8..12], &guest);
                assert_eq!(&sgprs[desc as usize..desc as usize + 4], &expected);
                assert_eq!(sgprs[31], scc as u32);
            }
        }
    }

    #[test]
    fn sampler_admission_and_rewrite_preserve_image_operands() {
        // image_sample v5, v[20:21], s[0:7], s[8:11]; s_endpgm
        let words = [0xf080_0f08, 0x0040_0514, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
        let resource = plan.inst_res[&0].1.unwrap();
        let mut snapshots = vec![None; plan.resources.len()];
        snapshots[resource] = Some([0, 0, 0, 0xc000_0001]);
        assert!(plain_sampler_uses(&code, &plan, &snapshots, NativeGfx::Gfx11, false).is_err());
        let uses = plain_sampler_uses(&code, &plan, &snapshots, NativeGfx::Gfx11, true).unwrap();
        let (out, stats) = common_subset_with_descriptor_uses(&words, &Opts::default(), &[], &uses, 0xfff).unwrap();
        assert_eq!(stats.sampler_shims, 1);
        let instructions = crate::decode_program(&out).unwrap();
        let sample = instructions.iter().find(|i| i.enc == Enc::Mimg).unwrap();
        assert_ne!(sample.mimg_ssamp(), 8);
        assert_eq!(sample.w0, words[0]);
        assert_eq!(sample.w1 & !(0x1f << 21), words[1] & !(0x1f << 21));
        snapshots[resource] = Some([0, 0, 1 << 28, 0]);
        assert!(plain_sampler_uses(&code, &plan, &snapshots, NativeGfx::Gfx11, true).is_err());
        // The Vulkan analysis may substitute zero for an unresolvable border word.
        // Such a snapshot cannot prove the actual guest sampler for the native path.
        let approximate = crate::analysis::analyze_opts(&code, 11, 0, false, false);
        let resource = approximate.inst_res[&0].1.unwrap();
        assert!(approximate.approximate_samplers.contains(&resource));
        let mut snapshots = vec![None; approximate.resources.len()];
        snapshots[resource] = Some([0; 4]);
        assert!(plain_sampler_uses(&code, &approximate, &snapshots, NativeGfx::Gfx11, true).is_err());
    }

    #[test]
    fn adjacent_descriptor_copies_are_reused_only_within_control_flow() {
        use crate::asm::Src::I;
        for branch in [false, true] {
            let mut a = Asm::new();
            if branch {
                a.sopp("s_cbranch_scc0", 2); // direct entry at the second MUBUF
            }
            for data in 1..=3 {
                a.mubuf("buffer_load_dword", data, 0, 0, I(0), 0, true, false);
            }
            a.end();
            let words = a.words();
            let code = crate::decode_program(&words).unwrap();
            let uses: Vec<_> = code.iter().filter(|i| i.enc == Enc::Mubuf).map(|i| VsharpUse { pc: i.pc, guest_format: Some(20), scalar_byte_stride: false }).collect();
            let (out, stats) = common_subset_with_vsharp_uses(&words, &Opts::default(), &uses, 0xf).unwrap();
            assert_eq!(stats.vsharp_shims, 3);
            assert_eq!(stats.descriptor_reuses, if branch { 1 } else { 2 });
            let code = crate::decode_program(&out).unwrap();
            if branch {
                let target = code[0].branch_target().unwrap();
                assert_eq!(code.iter().find(|i| i.pc == target).unwrap().base_name(), Some("s_cselect_b32"));
            }
        }
        // Two adjacent MIMG uses of the same sampler, with different image registers.
        let words = [0xf080_0f08, 0x0080_0514, 0xf080_0f08, 0x0082_0614, 0xbf81_0000];
        let samplers = [SamplerUse { pc: 0, host: NativeGfx::Gfx11 }, SamplerUse { pc: 8, host: NativeGfx::Gfx11 }];
        let (out, stats) = common_subset_with_descriptor_uses(&words, &Opts::default(), &[], &samplers, 0xfffff).unwrap();
        assert_eq!((stats.sampler_shims, stats.descriptor_reuses), (2, 1));
        let code = crate::decode_program(&out).unwrap();
        let samples: Vec<_> = code.iter().filter(|i| i.enc == Enc::Mimg).collect();
        assert_eq!(samples[0].mimg_ssamp(), samples[1].mimg_ssamp());
        assert_ne!(samples[0].mimg_srsrc(), samples[1].mimg_srsrc());
    }

    #[test]
    fn descriptor_copy_reuse_across_unchanged_vector_instructions() {
        use crate::asm::Src::{I, S};
        for branch in [false, true] {
            let mut a = Asm::new();
            if branch {
                a.sopp("s_cbranch_scc0", 2); // enter at the intermediate wait
            }
            a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false);
            a.sopp("s_waitcnt", 0);
            a.vop1("v_mov_b32", 2, I(1));
            a.mubuf("buffer_load_dword", 3, 0, 0, I(0), 0, true, false);
            a.sop1("s_mov_b32", 3, S(8)); // write the source descriptor
            a.mubuf("buffer_load_dword", 4, 0, 0, I(0), 0, true, false);
            a.end();
            let words = a.words();
            let code = crate::decode_program(&words).unwrap();
            let uses: Vec<_> = code.iter().filter(|i| i.enc == Enc::Mubuf).map(|i| VsharpUse { pc: i.pc, guest_format: Some(20), scalar_byte_stride: false }).collect();
            let (_, stats) = common_subset_with_vsharp_uses(&words, &Opts::default(), &uses, 0x1ff).unwrap();
            assert_eq!(stats.descriptor_reuses, if branch { 0 } else { 1 });
        }
    }

    #[test]
    fn linear_image_copy_preserves_fields_and_scc() {
        use crate::asm::Src::{I, L};
        let min_lod = 0xab3;
        let guest = [0x1234_5678, 0x8000_0012 | (56 << 20) | (min_lod << 8), 0x807f_003f,
            0x9003_2fac, 0, 0x0071_2330, 0x0008_0000, 0x1234];
        for host in [NativeGfx::Gfx11, NativeGfx::Gfx12] {
            let use_info = TsharpUse { pc: 0, guest_format: 56, host, guest_pitch_bpe: None, table: None };
            let mut a = Asm::new();
            for (idx, word) in guest.into_iter().enumerate() {
                a.sop1("s_mov_b32", 8 + idx as u16, L(word));
            }
            a.sopc("s_cmp_lg_u32", I(1), I(0));
            let (prefix, desc) = image::image_prefix(8, 0xffff_ffff_0000, use_info, false).unwrap();
            a.raw(&prefix);
            a.sop2("s_cselect_b32", 47, I(1), I(0));
            a.end();
            let (sgprs, _) = run(&a.words(), 1);
            let mut expected = guest;
            if host == NativeGfx::Gfx11 {
                expected[1] = 0x8000_0012 | (42 << 20) | (3 << 16);
                expected[2] &= 0x7fff_ffff;
                expected[5] = (guest[5] & 0x00ff_ff0f) | ((min_lod & 31) << 27);
                expected[6] |= min_lod >> 5;
            } else {
                expected[1] = 0x8000_0012 | (42 << 17) | (3 << 12) | (2 << 25);
                expected[2] &= 0x0fff_cfff;
                expected[3] = (guest[3] & 0xfff0_0fff) | (3 << 15);
                expected[5] = 0x0070_0000 | (0x123 << 5) | ((min_lod & 63) << 26);
                expected[6] = 0x8000 | (min_lod >> 6);
                expected[7] = 0;
            }
            assert_eq!(&sgprs[8..16], &guest);
            assert_eq!(&sgprs[desc as usize..desc as usize + 8], &expected);
            assert_eq!(sgprs[47], 1);
        }
    }

    #[test]
    fn typed_sub_dword_structured_access_is_the_hang_class() {
        use crate::asm::Src::I;
        let first = |build: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            build(&mut a);
            a.end();
            crate::decode_program(&a.words()).unwrap()[0]
        };
        let (r16, r32, rg16) = (sixteen(), 20u8, 29u8);
        // MUBUF typed: the descriptor's format decides; structured (IDXEN) only.
        let store = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, I(0), 0, false, true));
        let load = first(&|a| a.mubuf("buffer_load_format_x", 1, 0, 4, I(0), 0, false, true));
        let raw = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, I(0), 0, true, false));
        let untyped = first(&|a| a.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, false, true));
        assert!(typed_sub_dword_hang(&store, r16));
        assert!(!typed_sub_dword_hang(&load, r16), "loads are admitted (census, R2 11:40Z)");
        let t16_load = first(&|a| a.mtbuf("tbuffer_load_format_x", 1, 0, 4, I(0), 0, false, true, r16 as u32));
        assert!(!typed_sub_dword_hang(&t16_load, r32));
        assert!(typed_sub_dword_hang(&store, rg16), "16-bit components");
        assert!(!typed_sub_dword_hang(&store, r32));
        assert!(!typed_sub_dword_hang(&raw, r16), "not structured");
        assert!(!typed_sub_dword_hang(&untyped, r16), "untyped");
        // MTBUF: the instruction's own format, whatever the descriptor says.
        let t16 = first(&|a| a.mtbuf("tbuffer_store_format_x", 1, 0, 4, I(0), 0, false, true, r16 as u32));
        let t32 = first(&|a| a.mtbuf("tbuffer_store_format_x", 1, 0, 4, I(0), 0, false, true, r32 as u32));
        assert!(typed_sub_dword_hang(&t16, r32));
        assert!(!typed_sub_dword_hang(&t32, r16));
        // Admitted only when no byte can reach the stride (the probe's hang is offset >= stride).
        assert!(store_within_record(&store, r16, 16), "offset 0 + 2 bytes in a 16-byte record");
        let at14 = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, I(0), 14, false, true));
        let at15 = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, I(0), 15, false, true));
        assert!(store_within_record(&at14, r16, 16), "stride-2, as the probe's exact case");
        assert!(!store_within_record(&at15, r16, 16), "stride-1 straddles");
        let offen = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, I(0), 0, true, true));
        assert!(!store_within_record(&offen, r16, 16), "a per-lane offset is unbounded");
        assert!(!store_within_record(&store, r16, 0), "no stride");
        let soff = first(&|a| a.mubuf("buffer_store_format_x", 1, 0, 4, crate::asm::Src::S(10), 0, false, true));
        assert!(!store_within_record(&soff, r16, 16), "a register SOFFSET is unbounded");
        assert!(store_within_record(&t16, r32, 16), "MTBUF: its own 16-bit format");
    }

    /// The gfx10 buffer format id of 16_UNORM.
    fn sixteen() -> u8 {
        (0..128u16).find(|&i| crate::format::gfx10(i).is_some_and(|f| f.bits == [16, 0, 0, 0] && !f.block)).unwrap() as u8
    }

    #[test]
    fn gfx11_image_copy_keeps_array_and_volume_fields() {
        use crate::asm::Src::{I, L};
        // A 2D array (TYPE 13) with DEPTH 5 and BASE_ARRAY 2, and a 3D volume (TYPE 10, DEPTH 63).
        for (ty, word4) in [(13u32, 5 | 2 << 16), (10, 63), (11, 5), (8, 0), (12, 7 | 1 << 16)] {
            let guest = [0x1234_5678, 0x8000_0012 | (56 << 20), 0x807f_003f, (ty << 28) | 0x0003_2fac, word4, 0x0071_2330, 0x0008_0000, 0x1234];
            let use_info = TsharpUse { pc: 0, guest_format: 56, host: NativeGfx::Gfx11, guest_pitch_bpe: None, table: None };
            let mut a = Asm::new();
            for (idx, word) in guest.into_iter().enumerate() {
                a.sop1("s_mov_b32", 8 + idx as u16, L(word));
            }
            a.sopc("s_cmp_lg_u32", I(1), I(0));
            let (prefix, desc) = image::image_prefix(8, 0xffff_ffff_0000, use_info, false).unwrap();
            a.raw(&prefix);
            a.end();
            let (sgprs, _) = run(&a.words(), 1);
            let d = &sgprs[desc as usize..desc as usize + 8];
            assert_eq!((d[3], d[4]), (guest[3], guest[4]), "type {ty}");
        }
    }

    #[test]
    fn image_dimensions_admitted_by_host() {
        // image_sample with dim 2D (0x08), 3D (0x10), cube (0x18), 2D array (0x28), 2D MSAA (0x30).
        for (dim, ty, gfx11, gfx12) in [(1u32, 9u32, true, true), (2, 10, true, false), (3, 11, true, false), (5, 13, true, false), (6, 14, false, false)] {
            let words = [0xf080_0f00 | dim << 3, 0x0040_0514, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[0].mimg_dim(), dim);
            assert_eq!(image::image_form_refusal(&code[0]).is_none(), dim <= 5, "dim {dim}");
            if dim > 5 {
                continue;
            }
            let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
            let resource = plan.inst_res[&0].0;
            let mut snapshots = vec![None; plan.resources.len()];
            let word4 = if ty == 9 { 0 } else { 3 };
            snapshots[resource] = Some([0, 56 << 20, 0, ty << 28, word4, 0, 0, 0]);
            assert_eq!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).is_ok(), gfx11, "dim {dim} gfx11");
            assert_eq!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx12).is_ok(), gfx12, "dim {dim} gfx12");
            // Still linear only: a tiled array is refused.
            snapshots[resource] = Some([0, 56 << 20, 0, ty << 28 | 1 << 20, word4, 0, 0, 0]);
            assert!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).is_err());
        }
    }

    #[test]
    fn integer_image_atomics_on_32_bit_integer_formats_are_admitted() {
        // image_atomic_umax (0x17), umin (0x15), add (0x11), or (0x19), dim 2D; and fmax (0x1f).
        for (op, name, int) in [(0x17u32, "image_atomic_umax", true), (0x15, "image_atomic_umin", true),
                                (0x11, "image_atomic_add", true), (0x19, "image_atomic_or", true), (0x1f, "image_atomic_fmax", false)] {
            let words = [0xf000_0000 | op << 18 | 1 << 8 | 1 << 3, 0x0040_0514, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[0].base_name(), Some(name));
            assert_eq!(image::image_form_refusal(&code[0]).is_none(), int, "{name}");
            if !int {
                continue;
            }
            let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
            let resource = plan.inst_res[&0].0;
            let mut snapshots = vec![None; plan.resources.len()];
            for (format, ok) in [(20u32, true), (21, true), (22, false), (56, false)] {
                snapshots[resource] = Some([0, format << 20, 0, 9 << 28, 0, 0, 0, 0]);
                assert_eq!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).is_ok(), ok, "{name} format {format}");
            }
        }
    }

    #[test]
    fn dynamic_image_copy_matches_static_formats() {
        use crate::asm::Src::{I, L};
        for host in [NativeGfx::Gfx11, NativeGfx::Gfx12] {
            let (dynamic, desc) = image::image_prefix(8, 0xffff_ffff_0000, TsharpUse { pc: 0, guest_format: 0, host, guest_pitch_bpe: None, table: None }, true).unwrap();
            for guest_format in 0..512u16 {
                let guest = [0x1234_5678, 0x8000_0012 | ((guest_format as u32) << 20) | (0xab3 << 8),
                    0x807f_003f, 0x9003_2fac, 0, 0x0071_2330, 0x0008_0000, 0x1234];
                let execute = |prefix: &[u32]| {
                    let mut a = Asm::new();
                    for (idx, word) in guest.into_iter().enumerate() {
                        a.sop1("s_mov_b32", 8 + idx as u16, L(word));
                    }
                    a.sopc("s_cmp_lg_u32", I(1), I(0));
                    a.raw(prefix);
                    a.sop2("s_cselect_b32", 47, I(1), I(0));
                    a.end();
                    run(&a.words(), 1).0
                };
                let actual = execute(&dynamic);
                assert_eq!(&actual[8..16], &guest);
                assert_eq!(actual[47], 1);
                let static_prefix = image::image_prefix(8, 0xffff_ffff_0000, TsharpUse { pc: 0, guest_format, host, guest_pitch_bpe: None, table: None }, false);
                if let Ok((prefix, static_desc)) = static_prefix {
                    let expected = execute(&prefix);
                    assert_eq!(&actual[desc as usize..desc as usize + 8], &expected[static_desc as usize..static_desc as usize + 8], "format {guest_format}");
                } else {
                    let shift = if host == NativeGfx::Gfx11 { 20 } else { 17 };
                    assert_eq!((actual[desc as usize + 1] >> shift) & 0xff, 0, "format {guest_format}");
                }
            }
        }
    }

    #[test]
    fn gfx12_image_copy_preserves_guest_linear_row_pitch() {
        use crate::asm::Src::{I, L};
        for (guest_format, bpe) in [(5, 1), (11, 2), (20, 4), (62, 8), (75, 16)] {
            let use_info = TsharpUse { pc: 0, guest_format, host: NativeGfx::Gfx12, guest_pitch_bpe: Some(bpe), table: None };
            for dynamic in [false, true] {
                let (prefix, desc) = image::image_prefix(8, 0xffff_ffff_0000, use_info, dynamic).unwrap();
                for width in [1u32, 80, 128, 160, 16384] {
                    let guest = [0x1234_5678, ((width - 1) & 3) << 30 | ((guest_format as u32) << 20),
                        0x8000_4000 | ((width - 1) >> 2), 0x9000_0204, 0, 0, 0, 0];
                    let mut a = Asm::new();
                    for (idx, word) in guest.into_iter().enumerate() {
                        a.sop1("s_mov_b32", 8 + idx as u16, L(word));
                    }
                    a.sopc("s_cmp_lg_u32", I(1), I(0));
                    a.raw(&prefix);
                    a.sop2("s_cselect_b32", 47, I(1), I(0));
                    a.end();
                    let (sgprs, _) = run(&a.words(), 1);
                    assert_eq!(&sgprs[8..16], &guest);
                    assert_eq!(sgprs[desc as usize + 4], (width * bpe as u32).next_multiple_of(256) / bpe as u32 - 1);
                    assert_eq!(sgprs[47], 1);
                }
            }
            assert!(image::image_prefix(8, 0xffff_ffff_0000, TsharpUse { host: NativeGfx::Gfx11, ..use_info }, false).is_err());
            assert!(image::image_prefix(8, 0xffff_ffff_0000, TsharpUse { guest_pitch_bpe: Some(3), ..use_info }, false).is_err());
        }
    }

    #[test]
    fn combined_image_and_sampler_use_separate_registers() {
        let words = [0xf080_0f08, 0x0040_0514, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
        let resource = plan.inst_res[&0].0;
        let mut snapshots = vec![None; plan.resources.len()];
        let good = [0, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        snapshots[resource] = Some(good);
        let images = linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).unwrap();
        let samplers = [SamplerUse { pc: 0, host: NativeGfx::Gfx11 }];
        let (out, stats) = common_subset_with_image_uses(&words, &Opts::default(), &[], &samplers, &images, 0xfff).unwrap();
        assert_eq!((stats.tsharp_shims, stats.sampler_shims), (1, 1));
        let instructions = crate::decode_program(&out).unwrap();
        let sample = instructions.iter().find(|i| i.enc == Enc::Mimg).unwrap();
        let (image, sampler) = (sample.mimg_srsrc(), sample.mimg_ssamp());
        assert!(image >= 12 && sampler >= 12);
        assert!(image + 8 <= sampler || sampler + 4 <= image);
        assert_eq!(sample.w0, words[0]);
        assert_eq!(sample.w1 & !(0x3ff << 16), words[1] & !(0x3ff << 16));
        let mut bad = good;
        bad[3] |= 1 << 20; // tiled
        snapshots[resource] = Some(bad);
        assert!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).is_err());
        snapshots[resource] = Some(good);
        let samplers = [SamplerUse { pc: 0, host: NativeGfx::Gfx12 }];
        assert!(common_subset_with_image_uses(&words, &Opts::default(), &[], &samplers, &images, 0xfff).is_err());
        let images = linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx12).unwrap();
        let (out, stats) = common_subset_with_image_uses(&words, &Opts::default(), &[], &samplers, &images, 0xfff).unwrap();
        assert_eq!((stats.tsharp_shims, stats.sampler_shims), (1, 1));
        let instructions = crate::decode_program(&out).unwrap();
        let sample = instructions.iter().find(|i| i.enc == Enc::Mimg).unwrap();
        let (image, sampler) = (sample.mimg_srsrc(), sample.mimg_ssamp());
        assert!(image + 8 <= sampler || sampler + 4 <= image);

        let mut pitch = good;
        pitch[1] |= 3 << 30; // width 160, height 2
        pitch[2] = 39 | (1 << 14);
        snapshots[resource] = Some(pitch);
        assert_eq!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx11).unwrap()[0].guest_pitch_bpe, None);
        assert_eq!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx12).unwrap()[0].guest_pitch_bpe, Some(4));
        pitch[1] = (pitch[1] & !(511 << 20)) | (72 << 20); // 12-byte texels
        snapshots[resource] = Some(pitch);
        assert!(linear_image_uses(&code, &plan, &snapshots, NativeGfx::Gfx12).is_err());
    }

    #[test]
    fn sdwa_scalar_sources_and_host_operand_forms() {
        let mov = 0x7E00_0000 | 1 << 17 | (crate::asm::opcode(crate::tables::VOP1, "v_mov_b32") as u32) << 9 | 249;
        let cmpx = 0x7C00_0000 | (crate::asm::opcode(crate::tables::VOPC, "v_cmpx_lt_u32") as u32) << 17 | 144 << 9 | 249;
        let mut words = vec![
            mov, 6 << 8 | 6 << 16 | 1 << 20,
            cmpx, 6 << 16 | 6 << 24 | 1 << 31,
        ];
        let mut a = Asm::new();
        a.end();
        words.extend(a.words());
        assert_eq!(first_free_vgpr(&words).unwrap(), 2);
        let (out, _) = common_ftz(&words, None).unwrap();
        let code = crate::decode_program(&out).unwrap();
        assert_eq!(code[0].base_name(), Some("v_xor_b32"));
        assert_eq!(code[0].vop3_neg(), 0);
        assert_eq!(code[1].base_name(), Some("v_cmpx_lt_u32"));
        assert_eq!(code[1].vdst(), crate::OP_EXEC_LO);
        assert_eq!(run(&words, 2), run(&out, 2));
    }

    #[test]
    fn multiply_adds_and_sdwa_leave_the_same_registers() {
        // (Built by hand: the assembler has no literal multiply-adds and no SDWA.)
        let mut w: Vec<u32> = Vec::new();
        let mut a = Asm::new();
        a.vop1("v_cvt_f32_u32", 1, V(0));
        a.vop2("v_mul_f32", 1, L(0.37f32.to_bits()), 1);
        a.vop2("v_sub_f32", 2, L(5.25f32.to_bits()), 1);
        a.vop2("v_mul_f32", 3, V(2), 1);
        a.vop2("v_mul_f32", 4, L(1.0e-30f32.to_bits()), 3);
        a.vop2("v_mul_f32", 4, L(1.0e-9f32.to_bits()), 4);
        a.vop3("v_mul_lo_u32", 5, &[L(0x9E37_79B9), V(0)], Default::default());
        a.vop2("v_xor_b32", 5, L(0x8040_C0F1), 5);
        a.vop1("v_mov_b32", 6, L(f32::INFINITY.to_bits()));
        a.vop1("v_mov_b32", 7, L(f32::NAN.to_bits()));
        a.vop1("v_mov_b32", 8, V(1));
        a.vop1("v_mov_b32", 9, V(2));
        a.vop1("v_mov_b32", 10, V(3));
        a.vop1("v_mov_b32", 11, V(4));
        w.extend(a.words());
        // v_mac_f32 v8, v2, v3 (v8 += v2 * v3); then with an SGPR-free literal factor.
        w.push(vop2_raw("v_mac_f32", 8, 256 + 2, 3));
        w.extend([vop2_raw("v_mac_f32", 9, 255, 1), 1.5f32.to_bits()]);
        // v_madak_f32 v12, v1, v2, K ; v_madmk_f32 v13, v1, K, v3 ; v_madmk_f32 v10, v2, K, v10.
        w.extend([vop2_raw("v_madak_f32", 12, 256 + 1, 2), (-0.75f32).to_bits()]);
        w.extend([vop2_raw("v_madmk_f32", 13, 256 + 1, 3), 3.0f32.to_bits()]);
        w.extend([vop2_raw("v_madmk_f32", 10, 256 + 2, 10), 0.125f32.to_bits()]);
        let mut a = Asm::new();
        // v_mad_f32 with modifiers, the addend in the destination, a denormal product, inf and NaN.
        let m = crate::asm::Mods { abs: 0b100, neg: 0b011, clamp: false, omod: 1, opsel: 0 };
        a.vop3("v_mad_f32", 14, &[V(1), V(2), V(3)], m);
        a.vop3("v_mad_f32", 11, &[V(1), V(3), V(11)], crate::asm::Mods { neg: 0b100, clamp: true, ..Default::default() });
        a.vop3("v_mad_f32", 15, &[V(4), V(4), V(1)], Default::default());
        a.vop3("v_mad_f32", 16, &[V(6), V(1), V(2)], Default::default());
        a.vop3("v_mad_f32", 17, &[V(7), V(1), V(2)], Default::default());
        a.vop3("v_mad_f32", 18, &[V(1), L(2.5f32.to_bits()), V(2)], Default::default());
        w.extend(a.words());
        // A forward branch over rewritten instructions, never taken twice: s_branch +N then the
        // skipped part, to see offsets follow.
        let skipped = [vop2_raw("v_mac_f32", 8, 256 + 1, 1), vop2_raw("v_mac_f32", 9, 256 + 1, 1)];
        let mut b = Asm::new();
        b.sopp("s_branch", skipped.len() as u16);
        w.extend(b.words());
        w.extend(skipped);
        // SDWA: v_add_u32 v19 = byte 1 of v5 + word 1 of v5 (zero-extended); v_add_f32 with |v1| and
        // -v2 and no part; v_cmp_lt_u32 of bytes into VCC and a v_cndmask_b32 by it; a sign-extended byte.
        let sdwa = |src0: u32, s0_sel: u32, sext0: u32, neg0: u32, abs0: u32, s1_sel: u32, sext1: u32, neg1: u32, abs1: u32| src0 | 6 << 8 | s0_sel << 16 | sext0 << 19 | neg0 << 20 | abs0 << 21 | s1_sel << 24 | sext1 << 27 | neg1 << 28 | abs1 << 29;
        w.extend([vop2_raw("v_add_u32", 19, 249, 5), sdwa(5, 1, 0, 0, 0, 5, 0, 0, 0)]);
        w.extend([vop2_raw("v_add_f32", 20, 249, 2), sdwa(1, 6, 0, 0, 1, 6, 0, 1, 0)]);
        w.extend([vop2_raw("v_add_u32", 21, 249, 5), sdwa(5, 3, 1, 0, 0, 4, 1, 0, 0)]);
        let vopc = 0x7C00_0000 | (crate::asm::opcode(crate::tables::VOPC, "v_cmp_lt_u32") as u32) << 17 | 5 << 9 | 249;
        w.extend([vopc, 5 | 0 << 16 | 2 << 24]);
        w.extend([vop2_raw("v_cndmask_b32", 22, 249, 2), sdwa(1, 6, 0, 0, 0, 6, 0, 0, 0)]);
        // Parts of the destination: byte 2 of v23 with the rest zero, word 1 sign-extended above
        // and zero below, byte 1 with the rest of v25 kept.
        let dsel = |sel: u32, unused: u32| 5 | sel << 8 | unused << 11 | 6 << 16 | 6 << 24;
        w.extend([vop2_raw("v_add_u32", 23, 249, 0), dsel(2, 0)]);
        w.extend([vop2_raw("v_add_u32", 24, 249, 0), dsel(5, 1)]);
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 25, V(5));
        w.extend(a.words());
        w.extend([vop2_raw("v_add_u32", 25, 249, 0), dsel(1, 2)]);
        // A carry in and out with SDWA (no part): v26 = v5 + v0 + VCC's bit (the compare's above).
        w.extend([vop2_raw("v_addc_co_u32", 26, 249, 0), dsel(6, 0)]);
        // A sum with carry into word 0 of v25, the rest kept.
        w.extend([vop2_raw("v_addc_co_u32", 25, 249, 0), dsel(4, 2)]);
        // A half from a float with SDWA: the whole of v27 written (it held v5's bits).
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 27, V(5));
        w.extend(a.words());
        let vop1 = 0x7E00_0000 | 27 << 17 | (crate::asm::opcode(crate::tables::VOP1, "v_cvt_f16_f32") as u32) << 9 | 249;
        w.extend([vop1, 1 | 6 << 8 | 6 << 16 | 6 << 24]);
        // The same conversion into word 1 of v25, the rest kept.
        let vop1 = 0x7E00_0000 | 25 << 17 | (crate::asm::opcode(crate::tables::VOP1, "v_cvt_f16_f32") as u32) << 9 | 249;
        w.extend([vop1, 2 | 5 << 8 | 2 << 11 | 6 << 16 | 6 << 24]);
        // The program's address: s_getpc_b64 s10 (and what the guest computes from it).
        let mut a = Asm::new();
        a.sop1("s_getpc_b64", 10, crate::asm::Src::I(0));
        a.sop2("s_add_u32", 12, crate::asm::Src::S(10), L(0x96e8));
        a.end();
        w.extend(a.words());

        let (out, st) = common_ftz(&w, Some(0x10_7000_0000)).unwrap();
        assert_eq!(st.mul_adds, 13);
        assert_eq!(st.mul_add_temps, 6, "the v_mac's and the two with the addend in the destination");
        assert_eq!((st.sdwa_plain, st.sdwa_parts, st.sdwa_dst_parts, st.getpcs), (9, 6, 5, 1));
        assert_eq!(st.sdwa_halves, 1);
        assert_eq!(st.temps, 4);
        // Nothing of the guest's two classes is left.
        for i in crate::decode_program(&out).unwrap() {
            assert!(!is_mul_add(i.base_name().unwrap_or("")) && !matches!(i.ext, Ext::Sdwa(_)), "{:#x}: {:?}", i.pc, i.base_name());
        }
        let (s0, v0) = run(&w, 28);
        let (s1, v1) = run(&out, 28);
        assert_eq!(s0, s1, "SGPRs");
        for r in 0..28 {
            assert_eq!(v0[r][..32], v1[r][..32], "v{r}");
        }
        // (And the test's values do exercise the cases: a NaN and an infinity came out.)
        assert!(v0[17][..32].iter().all(|&x| f32::from_bits(x).is_nan()));
        assert!(v0[16][1..32].iter().all(|&x| f32::from_bits(x).is_infinite()));
    }

    /// A program that calls a subroutine at an address from its user data; the subroutine jumps
    /// within itself through `s_getpc_b64` plus a constant and returns. Each rewritten on its
    /// own and put elsewhere, with the rewritten subroutine's address in the user data, they
    /// leave the registers the guest's leave (but the pair that held the return address).
    #[test]
    fn a_call_through_the_user_data_and_a_jump_within_the_callee() {
        use crate::asm::Src::{I, S};
        let (guest, callee_at) = (0x10_7000_0000u64, 0x1000u32);
        let mut main: Vec<u32> = Vec::new();
        let mut a = Asm::new();
        a.vop1("v_cvt_f32_u32", 1, V(0));
        a.vop1("v_mov_b32", 2, L(0.5f32.to_bits()));
        a.vop1("v_mov_b32", 3, L(1.0f32.to_bits()));
        // (A value the caller keeps across the call, in the register after the callee's highest.)
        a.vop1("v_mov_b32", 7, L(77));
        main.extend(a.words());
        main.push(vop2_raw("v_mac_f32", 3, 256 + 1, 2));
        let mut a = Asm::new();
        a.sop1("s_swappc_b64", 0, S(0));
        main.extend(a.words());
        main.push(vop2_raw("v_mac_f32", 3, 256 + 1, 2));
        let mut a = Asm::new();
        a.end();
        main.extend(a.words());

        let mut callee: Vec<u32> = Vec::new();
        callee.push(vop2_raw("v_mac_f32", 3, 256 + 2, 2));
        let mut a = Asm::new();
        a.sop1("s_getpc_b64", 4, I(0));
        a.sop2("s_add_u32", 4, S(4), I(16));
        a.sop2("s_addc_u32", 5, S(5), I(0));
        a.sop1("s_setpc_b64", 0, S(4));
        // (Jumped over.)
        a.vop1("v_mov_b32", 3, V(0));
        a.vop2("v_add_f32", 6, V(3), 1);
        callee.extend(a.words());
        // (v6 again from itself, with the temporary: v_mac v6, v6, v2.)
        callee.push(vop2_raw("v_mac_f32", 6, 256 + 6, 2));
        let mut a = Asm::new();
        a.sop1("s_setpc_b64", 0, S(0));
        callee.extend(a.words());

        let link = |main: &[u32], callee: &[u32], at: u32| crate::pcflow::link(&crate::decode_program(main).unwrap(), &[(at as i64, callee)]).unwrap();
        let target = guest + callee_at as u64;
        let (s0, v0) = run_code(&link(&main, &callee, callee_at), 8, guest, vec![target as u32, (target >> 32) as u32]);

        assert!(common_ftz(&main, Some(guest)).is_err(), "a call is refused unless the set is said to be linked");
        let temps_from = first_free_vgpr(&main).unwrap().max(first_free_vgpr(&callee).unwrap());
        assert_eq!(temps_from, 8);
        let (main2, st) = common_subset_with(&main, &Opts { code_base: Some(guest), calls: true, temps_from: Some(temps_from), float_mode: Some(0xc0), ..Opts::default() }).unwrap();
        assert_eq!((st.calls, st.mul_adds, st.static_jumps), (1, 2, 0));
        let (callee2, st) = common_subset_with(&callee, &Opts { code_base: Some(target), calls: true, temps_from: Some(temps_from), float_mode: Some(0xc0), ..Opts::default() }).unwrap();
        assert_eq!((st.calls, st.mul_adds, st.static_jumps, st.getpcs), (0, 2, 1, 1));
        assert_eq!(st.vgprs, 9, "one temporary, above the caller's v7");
        // Elsewhere: the program at another address, its callee at another distance.
        let (host, callee_host) = (0x20_0000_0000u64, 0x4000u32);
        let to = host + callee_host as u64;
        let (s1, v1) = run_code(&link(&main2, &callee2, callee_host), 8, host, vec![to as u32, (to >> 32) as u32]);
        assert_eq!(s0[2..], s1[2..]);
        assert_eq!(v0, v1);
        assert_eq!(v0[7][5], 77);
        // (The callee ran, and the instruction jumped over did not.)
        assert_eq!(f32::from_bits(v0[3][4]), 1.0 + 2.0 + 0.25 + 2.0);
        assert_ne!(v0[6][4], 0);
    }

    /// A loop whose backward branch and a forward branch over it no longer reach once 12,000
    /// multiply-adds are two instructions each: both go by relays, and the program runs the same.
    #[test]
    fn branches_that_no_longer_reach_go_by_relays() {
        let mut w: Vec<u32> = Vec::new();
        let mut a = Asm::new();
        a.vop1("v_cvt_f32_u32", 1, V(0));
        a.vop1("v_mov_b32", 2, L(0.5f32.to_bits()));
        a.vop1("v_mov_b32", 3, L(1.0f32.to_bits()));
        a.sop1("s_mov_b32", 4, crate::asm::Src::I(2));
        w.extend(a.words());
        let top = w.len();
        // The body: groups of 100 multiply-adds, each group ended by a branch over one no-op
        // (the dead ends relays can stand after).
        for _ in 0..120 {
            w.extend(std::iter::repeat_n(vop2_raw("v_mac_f32", 3, 256 + 1, 2), 100));
            let mut b = Asm::new();
            b.sopp("s_branch", 1);
            b.sopp("s_nop", 0);
            w.extend(b.words());
        }
        // s4 -= 1; again while it is not zero (a branch back over the whole body).
        let mut a = Asm::new();
        a.sop2("s_sub_u32", 4, crate::asm::Src::S(4), crate::asm::Src::I(1));
        a.sopc("s_cmp_lg_u32", crate::asm::Src::S(4), crate::asm::Src::I(0));
        w.extend(a.words());
        let back = top as i64 - (w.len() as i64 + 1);
        let mut a = Asm::new();
        a.sopp("s_cbranch_scc1", back as i16 as u16);
        a.end();
        w.extend(a.words());
        assert!(back.unsigned_abs() < 32000, "the guest's own branch reaches");
        let (out, st) = common_ftz(&w, None).unwrap();
        assert_eq!(st.mul_adds, 12_000);
        assert!(st.relays >= 1, "{st:?}");
        assert!(out.len() > 48_000);
        let (s0, v0) = run(&w, 4);
        let (s1, v1) = run(&out, 4);
        assert_eq!(s0, s1);
        assert_eq!(v0, v1);
        assert!(f32::from_bits(v0[3][3]) > 100.0, "the loop ran twice over its body");
    }

    /// Every conformance case (each instruction with its operand forms, the masks, LDS, loops):
    /// the rewritten program writes the output buffer the guest's own does in the interpreter.
    #[test]
    fn conformance_cases_write_the_same_output_rewritten() {
        let (mut changed, mut refused, mut differ) = (0, Vec::new(), Vec::new());
        let mut sum = Stats::default();
        for mut case in crate::conformance::cases() {
            let want = crate::conformance::run_emu(&case);
            let (out, st) = match common_ftz(&case.code, Some(0)) {
                Ok(x) => x,
                Err(e) => {
                    refused.push(format!("{}: {}", case.name, e.0));
                    continue;
                }
            };
            if out == case.code {
                continue;
            }
            changed += 1;
            sum.mul_adds += st.mul_adds;
            sum.sdwa_plain += st.sdwa_plain;
            sum.sdwa_parts += st.sdwa_parts;
            sum.sdwa_dst_parts += st.sdwa_dst_parts;
            sum.sdwa_halves += st.sdwa_halves;
            case.code = out;
            let got = crate::conformance::run_emu(&case);
            // (The same bits, but for which NaN: with two among a multiply-add's operands the
            // interpreter's choice is its compiler's, and no case says the hardware's.)
            let same = |k: usize, a: u32, b: u32| {
                let slot = crate::conformance::Slot { ulp: 0, ..case.slots.get(k).cloned().unwrap_or_default() };
                crate::conformance::matches(&slot, a, b)
            };
            let equal = match (&want, &got) {
                (Ok(w), Ok(g)) => w.len() == g.len() && w.iter().zip(g).enumerate().all(|(k, (a, b))| same(k, *a, *b)),
                _ => false,
            };
            if !equal {
                let at = match (&want, &got) {
                    (Ok(w), Ok(g)) => w.iter().zip(g).enumerate().filter(|(k, (a, b))| !same(*k, **a, **b)).take(4).map(|(k, (a, b))| format!("{} {a:#x}/{b:#x}", case.slots.get(k).map_or(k.to_string(), |s| s.name.clone()))).collect::<Vec<_>>().join(", "),
                    _ => format!("{:?} / {:?}", want.as_ref().err(), got.as_ref().err()),
                };
                differ.push(format!("{}: {at}", case.name));
            }
        }
        eprintln!("CONF {changed} cases rewritten ({sum:?}); refused {}: {refused:#?}", refused.len());
        assert!(differ.is_empty(), "{} differ: {differ:#?}", differ.len());
        assert!(changed > 0);
    }

    #[test]
    fn a_program_without_either_is_returned_as_it_is() {
        let mut a = Asm::new();
        a.vop2("v_add_f32", 1, V(0), 0);
        a.end();
        let w = a.words();
        let (out, st) = common_ftz(&w, None).unwrap();
        assert_eq!(out, w);
        assert_eq!((st.insts, st.out_insts, st.mul_adds), (2, 2, 0));
    }

    #[test]
    fn immediate_scalar_compares_keep_signed_and_unsigned_semantics() {
        use crate::asm::Src::{I, L};
        let mut a = Asm::new();
        let mut dst = 16;
        for ty in ["i32", "u32"] {
            for cmp in ["eq", "lg", "gt", "ge", "lt", "le"] {
                for (value, imm) in [(0xffff_ffff, 0xffff), (0x8000, 0x8000), (0, 1)] {
                    a.sop1("s_mov_b32", 0, L(value));
                    a.sopk(&format!("s_cmpk_{cmp}_{ty}"), 0, imm);
                    a.sop2("s_cselect_b32", dst, I(1), I(0));
                    dst += 1;
                }
            }
        }
        a.end();
        let words = a.words();
        let (out, stats) = common_ftz(&words, None).unwrap();
        assert_eq!(stats.cmpk_lowered, 36);
        assert_eq!(run(&out, 1), run(&words, 1));
        assert!(!crate::decode_program(&out).unwrap().iter().any(|i| i.base_name().is_some_and(|name| name.starts_with("s_cmpk_"))));
    }

    /// (Measure over a store's programs, `/target/ff1-progs.bin`: what is rewritten, what refused.)
    #[test]
    #[ignore]
    fn census_of_a_store() {
        let Ok(b) = std::fs::read("/target/ff1-progs.bin") else { return };
        let (mut o, mut n, mut ok) = (0usize, 0u32, 0u32);
        let mut sum = Stats::default();
        let mut why: std::collections::BTreeMap<String, u32> = Default::default();
        let mut temps = [0u32; 5];
        let (mut with_calls, mut top) = (0u32, 0u32);
        while o + 12 <= b.len() {
            let k = u32::from_le_bytes(b[o + 8..o + 12].try_into().unwrap()) as usize;
            o += 12;
            let words: Vec<u32> = b[o..o + 4 * k].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            o += 4 * k;
            n += 1;
            // (As one of a linked set: what a program with calls needs. Its callees are not in the
            // store, so the temporaries are above its own registers here.)
            match common_subset_with(&words, &Opts { code_base: Some(0x10_7000_0000), calls: true, temps_from: None, float_mode: Some(0xc0), ..Opts::default() }) {
                Ok((out, st)) => {
                    ok += 1;
                    sum.calls += st.calls;
                    with_calls += (st.calls > 0) as u32;
                    sum.static_jumps += st.static_jumps;
                    top = top.max(st.vgprs);
                    assert!(crate::decode_program(&out).is_ok());
                    sum.insts += st.insts;
                    sum.out_insts += st.out_insts;
                    sum.mul_adds += st.mul_adds;
                    sum.mul_add_temps += st.mul_add_temps;
                    sum.sdwa_plain += st.sdwa_plain;
                    sum.sdwa_parts += st.sdwa_parts;
                    sum.sdwa_dst_parts += st.sdwa_dst_parts;
                    sum.sdwa_halves += st.sdwa_halves;
                    sum.debug_branches += st.debug_branches;
                    sum.debug_traps += st.debug_traps;
                    sum.relays += st.relays;
                    sum.getpcs += st.getpcs;
                    temps[st.temps as usize] += 1;
                }
                Err(Refusal(r)) => {
                    let r = r.split_once(": ").map_or(r.clone(), |x| x.1.to_string());
                    let r = r.split(' ').filter(|w| !w.starts_with("v_") && !w.starts_with("s_")).collect::<Vec<_>>().join(" ");
                    *why.entry(r).or_default() += 1;
                }
            }
        }
        println!("CENSUS {n} programs, {ok} rewritten ({with_calls} with calls; most VGPRs {top}): {sum:?}; programs by temporaries taken {temps:?}");
        println!("CENSUS refused: {why:#?}");
    }
}
