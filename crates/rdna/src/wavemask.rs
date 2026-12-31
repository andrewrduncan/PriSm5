//! Lane masks that must be complete in wave-mask mode.
//!
//! In wave-mask mode (see [`crate::translate`]) SGPR lane masks have the
//! hardware layout: bit i belongs to lane i of the wave. A VALU instruction
//! that writes a mask (a compare, a carry-out) computes only its own lane's
//! bit; the whole mask takes a ballot across the workgroup (a barrier).
//! Masks consumed only lane by lane (v_cndmask selectors, carry-ins) can do
//! without: each invocation keeps a *partial* mask whose own bit is right.
//!
//! This backward analysis finds the mask writes whose value may be read as a
//! whole (scalar arithmetic and compares, branches, SCC, copies to VGPRs or
//! memory) or reach EXEC, through bitwise scalar ops and moves: those writes
//! must produce the complete mask. Reads it does not recognize count as
//! whole reads (more ballots, never wrong masks); writes it does not
//! recognize keep the old value live.

use crate::uniform::Cfg;
use crate::{bits, Enc, Ext, Inst, OP_EXECZ, OP_EXEC_LO, OP_NULL, OP_SCC, OP_VCCZ, OP_VCC_LO, OP_VGPR0};
use crate::HashSet;

/// SGPRs 0..127 and SCC.
const SCC: usize = 128;
const N: usize = SLOT0 + SLOTS;
/// Spill slots followed as registers ([`follow_slots`]), after SCC.
const SLOT0: usize = 129;
const SLOTS: usize = 255;
const EXEC: usize = OP_EXEC_LO as usize;

type Live = [bool; N];

/// Register effects of one instruction.
#[derive(Default)]
struct Fx {
    /// Registers whose whole value is read.
    whole: Vec<usize>,
    /// (source, destination): the destination is a bitwise function of the
    /// source, lane by lane (SALU logic ops, moves, SCC of logic ops).
    prop: Vec<(usize, usize)>,
    /// Registers written.
    defs: Vec<usize>,
    /// VALU write of a lane mask (its pc is a candidate).
    mask: bool,
}

fn sgpr(op: u16) -> bool {
    op < 128 && op != OP_NULL
}

impl Fx {
    /// Whole read of operand `op` (`w` consecutive registers for SGPRs).
    fn read(&mut self, op: u16, w: u16) {
        match op {
            _ if sgpr(op) => self.whole.extend((op..(op + w).min(128)).map(usize::from)),
            OP_VCCZ => self.whole.extend([OP_VCC_LO as usize, OP_VCC_LO as usize + 1]),
            OP_EXECZ => self.whole.extend([EXEC, EXEC + 1]),
            OP_SCC => self.whole.push(SCC),
            _ => {}
        }
    }

    fn def(&mut self, op: u16, w: u16) {
        if sgpr(op) {
            self.defs.extend((op..(op + w).min(128)).map(usize::from));
        }
    }

    /// `dst` (w registers) is a bitwise function of `src`.
    fn prop(&mut self, src: u16, dst: u16, w: u16) {
        if !sgpr(src) {
            self.read(src, w);
            return;
        }
        for k in 0..w {
            if src + k < 128 && sgpr(dst) && dst + k < 128 {
                self.prop.push(((src + k) as usize, (dst + k) as usize));
            }
        }
    }

    /// SCC = (bitwise result != 0): a whole read when SCC is used.
    fn prop_scc(&mut self, src: u16, w: u16) {
        if sgpr(src) {
            for k in 0..w.min(128 - src) {
                self.prop.push(((src + k) as usize, SCC));
            }
        }
    }
}

/// Scalar register sources of a VALU instruction (SDWA scalar operands
/// included; DPP sources are VGPRs).
fn valu_srcs(ins: &Inst) -> Vec<u16> {
    match ins.enc {
        // (Packed instructions with two sources leave the third field as the encoder had it: 0, s0,
        // in GTA VI's `v_pk_sub_i16`, so a mask in s0 counted as read whole.)
        Enc::Vop3p if vop3p_two_sources(ins.base_name().unwrap_or("")) => vec![ins.src(0), ins.src(1)],
        Enc::Vop3 | Enc::Vop3p => vec![ins.src(0), ins.src(1), ins.src(2)],
        _ => match ins.ext {
            Ext::Sdwa(d) => {
                let s0 = if bits(d, 23, 1) != 0 { bits(d, 0, 8) as u16 } else { OP_VGPR0 };
                let s1 = if ins.enc != Enc::Vop1 && bits(d, 31, 1) != 0 { bits(ins.w0, 9, 8) as u16 } else { OP_VGPR0 };
                vec![s0, s1]
            }
            Ext::Dpp16(_) | Ext::Dpp8(..) => Vec::new(),
            Ext::None => vec![ins.src(0)],
        },
    }
}

/// Packed instructions with two sources: all but the multiply-adds and dot products.
fn vop3p_two_sources(name: &str) -> bool {
    name.starts_with("v_pk_") && !name.starts_with("v_pk_mad_") && !name.starts_with("v_pk_fma_")
}

/// Native VOP3 instructions (`tables::VOP3`) with two sources: their third
/// source field is unused.
pub(crate) fn vop3_two_sources(name: &str) -> bool {
    matches!(
        name,
        "v_add_f64"
            | "v_mul_f64"
            | "v_min_f64"
            | "v_max_f64"
            | "v_ldexp_f64"
            | "v_mul_lo_u32"
            | "v_mul_hi_u32"
            | "v_mul_lo_i32"
            | "v_mul_hi_i32"
            | "v_trig_preop_f64"
            | "v_lshlrev_b64"
            | "v_lshrrev_b64"
            | "v_ashrrev_i64"
            | "v_add_u16"
            | "v_sub_u16"
            | "v_mul_lo_u16"
            | "v_lshrrev_b16"
            | "v_ashrrev_i16"
            | "v_max_u16"
            | "v_max_i16"
            | "v_min_u16"
            | "v_min_i16"
            | "v_add_i16"
            | "v_sub_i16"
            | "v_add_co_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_pack_b32_f16"
            | "v_cvt_pknorm_i16_f16"
            | "v_cvt_pknorm_u16_f16"
            | "v_lshlrev_b16"
            | "v_ldexp_f32"
            | "v_bfm_b32"
            | "v_bcnt_u32_b32"
            | "v_mbcnt_lo_u32_b32"
            | "v_mbcnt_hi_u32_b32"
            | "v_cvt_pknorm_i16_f32"
            | "v_cvt_pknorm_u16_f32"
            | "v_cvt_pk_u16_u32"
            | "v_cvt_pk_i16_i32"
            | "v_sub_i32"
            | "v_add_i32"
    )
}

fn width(name: &str) -> u16 {
    if name.contains("64") {
        2
    } else {
        1
    }
}

/// `DS_EXEC_PARTIAL=1`: EXEC complete only where something reads it whole
/// (before 2026-10-30, and without the switch, always: each compare writing
/// EXEC took a ballot, a workgroup barrier; six in a row before one branch
/// in the title's screen-space passes).
pub(crate) fn exec_partial() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_EXEC_PARTIAL").ok().as_deref() == Some("1"))
}

fn effects(ins: &Inst, wave64: bool) -> Fx {
    effects_opts(ins, wave64, exec_partial())
}

fn effects_opts(ins: &Inst, wave64: bool, partial: bool) -> Fx {
    let mut fx = Fx::default();
    let name = ins.base_name().unwrap_or("");
    let mw = if wave64 { 2 } else { 1 };
    match ins.enc {
        Enc::Sop2 => {
            let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
            let w = if wide { 2 } else { 1 };
            let (d, a, b) = (ins.sdst(), ins.ssrc0(), ins.ssrc1());
            let logic = ["s_and_", "s_or_", "s_xor_", "s_andn2_", "s_orn2_", "s_nand_", "s_nor_", "s_xnor_"].iter().any(|p| name.starts_with(p));
            if logic {
                for s in [a, b] {
                    fx.prop(s, d, w);
                    fx.prop_scc(s, w);
                }
                fx.def(d, w);
                fx.defs.push(SCC);
            } else if name.starts_with("s_cselect_") {
                fx.whole.push(SCC);
                fx.prop(a, d, w);
                fx.prop(b, d, w);
                fx.def(d, w);
            } else {
                fx.read(a, w);
                fx.read(b, w);
                if matches!(name, "s_addc_u32" | "s_subb_u32") {
                    fx.whole.push(SCC);
                }
                fx.def(d, w);
                if !crate::uniform::keeps_scc(name) {
                    fx.defs.push(SCC);
                }
            }
        }
        Enc::Sop1 => {
            let (d, s) = (ins.sdst(), ins.ssrc0());
            let w = width(name);
            if (name.contains("saveexec") || name.contains("wrexec")) && partial {
                // Bitwise in EXEC and the source, lane by lane: the saved
                // copy is the old EXEC; SCC tests the new one.
                fx.prop(OP_EXEC_LO, d, w);
                fx.prop(s, OP_EXEC_LO, w);
                fx.prop(OP_EXEC_LO, OP_EXEC_LO, w);
                fx.prop_scc(s, w);
                fx.prop_scc(OP_EXEC_LO, w);
                fx.def(d, w);
                fx.def(OP_EXEC_LO, w);
                fx.defs.push(SCC);
            } else if name.contains("saveexec") || name.contains("wrexec") {
                // EXEC is always complete: its sources are read whole.
                fx.read(s, w);
                fx.read(OP_EXEC_LO, w);
                fx.def(d, w);
                fx.def(OP_EXEC_LO, w);
                fx.defs.push(SCC);
            } else if matches!(name, "s_mov_b32" | "s_mov_b64") {
                fx.prop(s, d, w);
                fx.def(d, w);
            } else if matches!(name, "s_cmov_b32" | "s_cmov_b64") {
                // Conditional: the old value stays live.
                fx.whole.push(SCC);
                fx.prop(s, d, w);
            } else if matches!(name, "s_not_b32" | "s_not_b64") {
                fx.prop(s, d, w);
                fx.prop_scc(s, w);
                fx.def(d, w);
                fx.defs.push(SCC);
            } else if name.starts_with("s_movrel") {
                // Relatively addressed registers: anything may be read.
                fx.whole.extend(0..128);
            } else {
                fx.read(s, w);
                if name.starts_with("s_bitset") {
                    fx.read(d, w);
                }
                let dw = if name.starts_with("s_bcnt") || name.starts_with("s_ff") || name.starts_with("s_flbit") {
                    1
                } else if matches!(name, "s_setpc_b64" | "s_rfe_b64") {
                    0
                } else {
                    w
                };
                fx.def(d, dw);
                if !crate::uniform::keeps_scc(name) {
                    fx.defs.push(SCC);
                }
            }
        }
        Enc::Sopc => {
            let w = width(name);
            fx.read(ins.ssrc0(), w);
            fx.read(ins.ssrc1(), w);
            if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") {
                fx.defs.push(SCC);
            }
        }
        Enc::Sopk => {
            let d = ins.sdst();
            match name {
                "s_movk_i32" | "s_getreg_b32" => fx.def(d, 1),
                "s_cmovk_i32" => fx.whole.push(SCC),
                "s_addk_i32" => {
                    fx.read(d, 1);
                    fx.def(d, 1);
                    fx.defs.push(SCC);
                }
                "s_mulk_i32" => {
                    fx.read(d, 1);
                    fx.def(d, 1);
                }
                "s_call_b64" => fx.def(d, 2),
                n if n.starts_with("s_cmpk_") => {
                    fx.read(d, 1);
                    fx.defs.push(SCC);
                }
                _ => fx.read(d, 1),
            }
        }
        Enc::Sopp => match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => fx.whole.push(SCC),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => fx.read(OP_VCC_LO, mw),
            "s_cbranch_execz" | "s_cbranch_execnz" => fx.read(OP_EXEC_LO, mw),
            _ => fx.read(crate::OP_M0, 1),
        },
        Enc::Smem => {
            fx.read(ins.smem_sbase(), 2);
            fx.read(ins.smem_soffset(), 1);
            let n = [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map(|x| x.1).unwrap_or(1);
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
                fx.def(ins.sdst(), n);
            } else if name.starts_with("s_memtime") || name.starts_with("s_memrealtime") {
                fx.def(ins.sdst(), 2);
            } else {
                fx.read(ins.sdst(), n);
            }
        }
        Enc::Vopc => {
            for s in valu_srcs(ins) {
                fx.read(s, width(name));
            }
            if name.starts_with("v_cmpx") {
                fx.def(OP_EXEC_LO, mw);
            } else {
                fx.def(ins.sdwa_sdst().unwrap_or(OP_VCC_LO), mw);
            }
            fx.mask = true;
        }
        Enc::Vop1 => {
            for s in valu_srcs(ins) {
                fx.read(s, width(name));
            }
            if name == "v_readfirstlane_b32" {
                fx.def(ins.vdst(), 1);
            }
        }
        Enc::Vop2 => {
            for s in valu_srcs(ins) {
                fx.read(s, width(name));
            }
            // v_cndmask_b32 and the carry-ins read VCC lane by lane.
            if matches!(name, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32") {
                fx.def(OP_VCC_LO, mw);
                fx.mask = true;
            }
        }
        Enc::Vop3 => {
            let s = valu_srcs(ins);
            let w = width(name);
            if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                fx.read(s[0], w);
                fx.read(s[1], w);
                fx.def(if name.starts_with("v_cmpx") { OP_EXEC_LO } else { ins.vdst() }, mw);
                fx.mask = true;
            } else if ins.is_vop3b() {
                fx.read(s[0], w);
                fx.read(s[1], w);
                // (Carry-ins are lane reads; v_add_co_u32 and the like have
                // two sources.)
                if !matches!(name, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32") && !vop3_two_sources(name) {
                    fx.read(s[2], w);
                }
                fx.def(ins.vop3_sdst(), mw);
                fx.mask = true;
            } else {
                // Promoted VOP1 and VOP2 instructions read one and two
                // sources: their unused source fields hold whatever the
                // encoder left (0, s0, in the title's VOP3 v_mac_f32: read as
                // a third source until 2026-11-02, it put ~300 programs in
                // wave-mask mode), as do native VOP3 instructions with two
                // (v_bcnt_u32_b32 counting s8's mask read s0 until
                // 2026-11-03), and v_cndmask_b32's third is its mask, read
                // lane by lane.
                let n = match crate::vop3_kind(ins.op) {
                    crate::Vop3Kind::FromVop1 => 1,
                    crate::Vop3Kind::FromVop2 => 2,
                    _ if matches!(name, "v_cndmask_b32" | "v_readlane_b32" | "v_writelane_b32") || vop3_two_sources(name) => 2,
                    _ => 3,
                };
                for &x in &s[..n] {
                    fx.read(x, w);
                }
                if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                    fx.def(ins.vdst(), 1);
                }
            }
        }
        Enc::Vop3p => {
            for s in valu_srcs(ins) {
                fx.read(s, 1);
            }
        }
        Enc::Vintrp | Enc::Ds => fx.read(crate::OP_M0, 1),
        Enc::Mubuf | Enc::Mtbuf => {
            fx.read(ins.buf_srsrc(), 4);
            fx.read(ins.buf_soffset(), 1);
        }
        Enc::Mimg => {
            fx.read(ins.mimg_srsrc(), 8);
            // (A sampler only where the instruction samples: image_load,
            // image_store and the atomics leave the field unused, whatever
            // registers it names; a compare writing its mask there is no
            // mask read as a value.)
            if name.starts_with("image_sample") || name.starts_with("image_gather") || name.starts_with("image_get_lod") {
                fx.read(ins.mimg_ssamp(), 4);
            }
        }
        Enc::Flat | Enc::Global | Enc::Scratch => fx.read(ins.flat_saddr(), 2),
        Enc::Exp => {}
    }
    fx
}

/// The effects as far as reads of mask *values* go: branches and EXEC updates
/// (saveexec) are left out (lane-by-lane emulation keeps them right: each
/// invocation follows its own lane).
fn value_effects(ins: &Inst, wave64: bool) -> Fx {
    let mut fx = effects(ins, wave64);
    let name = ins.base_name().unwrap_or("");
    let exec_update = ins.enc == Enc::Sop1 && (name.contains("saveexec") || name.contains("wrexec"));
    if matches!(ins.enc, Enc::Sopp | Enc::Sopc) || exec_update {
        fx.whole.clear();
    }
    // (The condition code of a mask operation taken as data, by a select, a sum with a carry
    // or a vector instruction's operand, is a value read: each lane alone has its own bit's,
    // the wave's is of all lanes. Branches stay left out. `DS_SCC_VALUES=0`: left out too, as
    // before 2026-12-19; generated cases, `conformance::masks`, found it: 111 of 130 that
    // failed on a card pass.)
    if !scc_values() {
        fx.whole.retain(|&r| r != SCC);
        fx.prop.retain(|&(_, d)| d != SCC);
    }
    fx
}

fn scc_values() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_SCC_VALUES").ok().as_deref() != Some("0"))
}

/// Masks spilled to a lane of a VGPR (`v_writelane_b32 v20, s7, 27`) and read back
/// ([`crate::wavered::slot_reads`]) are followed through their slot, as a move through a register
/// is: the translation keeps the slot as scalar state of each invocation, which then holds its
/// own lane's bit as the SGPR did. A slot any other instruction may read is read whole; a read of
/// a register M0 chooses is one of those it names and of those M0 is proved to choose
/// ([`crate::translate::relative::m0_sets`]). With M0 unknown it is taken as none of a slot: it
/// reads an array's elements, and a compiler does not keep a lane mask in one of them. (Not a
/// proof: a program that patches a mask into one lane of such an element and reads it back so gets
/// the lane's bit. Taken as a read of any register, 275 of GTA VI's 1,173 compute programs made
/// their spilled masks whole.) Slots past the first [`SLOTS`] are read whole where they are written, as all were.
fn follow_slots(code: &[Inst], fx: &mut [Fx]) {
    let mut slots: crate::HashMap<(u16, u32), usize> = Default::default();
    for i in code {
        if let Some((true, v, l)) = i.const_lane_op() {
            let n = slots.len();
            if n < SLOTS {
                slots.entry((v, l)).or_insert(SLOT0 + n);
            }
        }
    }
    if slots.is_empty() {
        return;
    }
    let mut by_vgpr: std::collections::BTreeMap<u16, Vec<usize>> = Default::default();
    for (&(v, _), &k) in &slots {
        by_vgpr.entry(v).or_default().push(k);
    }
    let reads = crate::wavered::slot_reads(code);
    let chosen = if code.iter().any(crate::wavered::reads_by_index) { crate::translate::relative::m0_sets(code).unwrap_or_default() } else { Default::default() };
    for (i, f) in code.iter().zip(fx.iter_mut()) {
        match i.const_lane_op() {
            Some((true, v, l)) => {
                if let Some(&k) = slots.get(&(v, l)) {
                    f.whole.clear();
                    if sgpr(i.src(0)) {
                        f.prop.push((i.src(0) as usize, k));
                    }
                    f.defs.push(k);
                }
                continue;
            }
            Some((false, v, l)) if reads.contains(&i.pc) => {
                if let Some(&k) = slots.get(&(v, l)) {
                    if sgpr(i.vdst()) {
                        f.prop.push((k, i.vdst() as usize));
                    }
                }
                continue;
            }
            _ => {}
        }
        for (&v, ks) in &by_vgpr {
            let (r, w) = crate::wavered::vgpr_rw(i, v);
            let r = r && (!crate::wavered::reads_by_index(i) || crate::wavered::reads_named(i, v)
                || chosen.get(&i.pc).is_some_and(|m0| m0.iter().any(|&m| i.src(0) as u32 + m == (crate::OP_VGPR0 + v) as u32)));
            if r {
                f.whole.extend(ks);
            }
            // (One that M0 chooses is perhaps not this one: what it held may live on.)
            if w && !crate::wavered::writes_by_index(i) {
                f.defs.extend(ks);
            }
        }
    }
}

/// The reads of [`value_effects`] that cannot be reads of a lane mask's value, taken out (`fx`:
/// with the spill slots followed, [`follow_slots`]):
/// - float arithmetic, and the descriptors, addresses and offsets of memory instructions: no
///   program computes those from a mask. The liveness sees such a read of a mask along paths that
///   are never taken together (a register that holds a mask in one part of a loop and a float in
///   another).
/// - vector reads of a register that may also hold a loaded, computed or constant number there:
///   one read does not take a mask on one path and a number on another.
/// - `s_ff1_i32` of a mask whose result only picks the lane of lane reads done as the first lane
///   of that mask ([`crate::translate::first_lane_reads`]: waterfall loops).
/// - `s_getpc_b64`, which has no source.
fn not_values(code: &[Inst], fx: &mut [Fx], wave64: bool) {
    let cfg = Cfg::new(code);
    let (nb, exit) = (cfg.starts.len(), cfg.exit());
    let reads = crate::wavered::slot_reads(code);
    // Forward: the registers that may hold a number.
    let run = |plain: &mut Live, i: &Inst, f: &Fx| {
        let name = i.base_name().unwrap_or("");
        let number = |c: u16| matches!(c, crate::OP_LITERAL | 129..=192 | 194..=208 | 240..=248);
        let scalar = matches!(i.enc, Enc::Sop1 | Enc::Sop2);
        let bitwise = scalar && f.prop.iter().any(|&(_, d)| d != SCC) || name.contains("saveexec") || name.contains("wrexec");
        let v = if f.mask {
            false
        } else if matches!(i.const_lane_op(), Some((true, ..))) || name.starts_with("s_mov_b") || name.starts_with("s_cselect_b") || name.starts_with("s_cmov_b") {
            let srcs = if i.enc == Enc::Sop2 { vec![i.ssrc0(), i.ssrc1()] } else if scalar { vec![i.ssrc0()] } else { vec![i.src(0)] };
            srcs.iter().any(|&r| if sgpr(r) { plain[r as usize] } else if r == crate::OP_LITERAL { i.lit != Some(u32::MAX) && i.lit != Some(0) } else { number(r) })
        } else if matches!(i.const_lane_op(), Some((false, ..))) && reads.contains(&i.pc) {
            f.prop.iter().any(|&(k, _)| plain[k])
        } else {
            !bitwise
        };
        for &d in &f.defs {
            plain[d] = v;
        }
    };
    let mut entry: Vec<Option<Live>> = vec![None; nb];
    if nb == 0 {
        return;
    }
    entry[0] = Some([false; N]);
    loop {
        let mut changed = false;
        for b in 0..nb {
            let Some(mut st) = entry[b] else { continue };
            for k in cfg.starts[b]..cfg.end(b) {
                run(&mut st, &code[k], &fx[k]);
            }
            for &s in cfg.succ[b].iter().filter(|&&s| s != exit) {
                let e = entry[s].get_or_insert_with(|| {
                    changed = true;
                    st
                });
                for r in 0..N {
                    if st[r] && !e[r] {
                        e[r] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let firsts = crate::translate::first_lane_reads(code, wave64);
    for b in 0..nb {
        let Some(mut st) = entry[b] else { continue };
        for k in cfg.starts[b]..cfg.end(b) {
            let i = &code[k];
            let name = i.base_name().unwrap_or("");
            let drop: Option<Vec<usize>> = match i.enc {
                Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Smem | Enc::Flat | Enc::Global | Enc::Scratch => Some((0..SLOT0).collect()),
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
                    let float = ["_f16", "_f32", "_f64"].iter().any(|t| name.contains(t)) && !name.starts_with("v_cvt");
                    Some((0..SLOT0).filter(|&r| float || st[r]).collect())
                }
                Enc::Sop1 if name == "s_getpc_b64" => Some((0..SLOT0).collect()),
                Enc::Sop1 if matches!(name, "s_ff1_i32_b32" | "s_ff1_i32_b64") => {
                    let l = i.sdst();
                    let reads_l = |j: usize| {
                        let x = &code[j];
                        let r = fx[j].whole.contains(&(l as usize)) || fx[j].prop.iter().any(|&(r, _)| r == l as usize) || lane_mask_reads(x).contains(&l);
                        r && !(firsts.contains_key(&x.pc) && x.src(1) == l)
                    };
                    // Its result rewritten in the block before any other read; or, kept to the
                    // block's end (a loop's back edge), read nowhere else in the program.
                    let mut only = None;
                    for j in k + 1..cfg.end(b) {
                        if reads_l(j) {
                            only = Some(false);
                            break;
                        }
                        if fx[j].defs.contains(&(l as usize)) {
                            only = Some(true);
                            break;
                        }
                    }
                    let only = only.unwrap_or_else(|| !(0..code.len()).any(|j| j != k && reads_l(j)));
                    only.then(|| (0..SLOT0).collect())
                }
                _ => None,
            };
            run(&mut st, i, &fx[k]);
            if let Some(d) = drop {
                fx[k].whole.retain(|r| !d.contains(r));
            }
        }
    }
}

/// [`value_effects`] for a program run on the device's EXEC (`translate::native_waves`): masks
/// followed through spill slots and through EXEC (a compare's mask made EXEC by a saveexec and
/// counted there is read as a value as much as from its register), reads that are none taken out.
fn native_effects(code: &[Inst], fx: &mut [Fx], wave64: bool) {
    exec_props(code, fx);
    follow_slots(code, fx);
    not_values(code, fx, wave64);
}

/// Masks followed through EXEC: a saveexec makes EXEC of its source and of EXEC, lane by lane,
/// and saves the EXEC there was.
fn exec_props(code: &[Inst], fx: &mut [Fx]) {
    for (i, f) in code.iter().zip(fx.iter_mut()) {
        let name = i.base_name().unwrap_or("");
        if i.enc == Enc::Sop1 && (name.contains("saveexec") || name.contains("wrexec")) {
            let w = width(name);
            if sgpr(i.ssrc0()) {
                f.prop(i.ssrc0(), OP_EXEC_LO, w);
            }
            f.prop(OP_EXEC_LO, OP_EXEC_LO, w);
            f.prop(OP_EXEC_LO, i.sdst(), w);
        }
    }
}

/// A mask counts as read as a value also where it is read so after a saveexec made it EXEC
/// (`s_and_saveexec_b64 s0, vcc` then `s_bcnt1_i32_b64 s1, exec`), and so does the EXEC a program
/// starts with ([`starts_exec_value`]). `DS_EXEC_VALUES=0` (part of a program's key): not, as
/// before 2026-12-19; such a program then runs with each lane holding its own bit alone and
/// counts 1 (the conformance case "scalars between vector code"). Of GTA VI's 1,021 learned
/// compute programs four change, none of its 45 heaviest.
pub(crate) fn exec_values() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_EXEC_VALUES").ok().as_deref() != Some("0"))
}

/// With [`exec_values`]: whether the EXEC a program starts with may be read as a value (counted,
/// searched, copied to a register that is).
pub(crate) fn starts_exec_value(code: &[Inst], wave64: bool) -> bool {
    if !exec_values() || code.is_empty() {
        return false;
    }
    let mut fx: Vec<Fx> = code.iter().map(|i| value_effects(i, wave64)).collect();
    exec_props(code, &mut fx);
    let (_, start) = live_defs(code, &fx, false, &|_| false);
    start[EXEC] || start[EXEC + 1]
}

/// Whether the EXEC a program starts with may be read as a value (counted, its lowest lane taken)
/// on the device's EXEC, where each lane holds its own bit of it. (An EXEC made by a compare is
/// among [`mask_value_writes`].)
pub(crate) fn reads_first_exec(code: &[Inst], wave64: bool) -> bool {
    let mut fx: Vec<Fx> = code.iter().map(|i| value_effects(i, wave64)).collect();
    native_effects(code, &mut fx, wave64);
    let (_, start) = live_defs(code, &fx, false, &|_| false);
    start[EXEC] || start[EXEC + 1]
}

fn step(l: &mut Live, fx: &Fx, exec_live: bool) {
    let after = *l;
    for &d in &fx.defs {
        l[d] = false;
    }
    for &(s, d) in &fx.prop {
        if after[d] {
            l[s] = true;
        }
    }
    for &r in &fx.whole {
        l[r] = true;
    }
    if exec_live {
        l[EXEC] = true;
        l[EXEC + 1] = true;
    }
}

/// Pcs of the VALU mask writes (compares, v_cmpx, carry-outs) whose result
/// must be the complete wave mask.
pub fn complete_masks(code: &[Inst], wave64: bool) -> HashSet<u32> {
    analyze(code, wave64, false, exec_partial())
}

/// [`complete_masks`] with EXEC complete whatever `DS_EXEC_PARTIAL` says: for pair waves, whose
/// halves must take the same branches (they wait for each other at the same places).
pub fn complete_masks_exec(code: &[Inst], wave64: bool) -> HashSet<u32> {
    analyze(code, wave64, false, false)
}

/// Whether a VALU mask write may be read as a value: copied into a VGPR or
/// memory, counted or searched (s_bcnt, s_ff), used in scalar arithmetic.
/// Outside wave-mask mode such reads come out wrong (a ballot that one lane
/// stores holds that lane's bit alone), unlike branches, EXEC updates and
/// SCC tests of masks.
pub fn reads_mask_values(code: &[Inst], wave64: bool) -> bool {
    !mask_value_writes(code, wave64).is_empty()
}

/// Pcs of the VALU mask writes whose value may be read (see
/// [`reads_mask_values`]).
pub fn mask_value_writes(code: &[Inst], wave64: bool) -> HashSet<u32> {
    analyze(code, wave64, true, exec_partial())
}

/// Whether the program computes EXEC with scalar arithmetic that does not act on each lane's
/// bit alone: EXEC read by an add, subtract or shift (`s_sub_u32 s, 0, exec_lo` then
/// `s_and_b64 exec, exec, s`: the lowest active lane, a wave's election), or EXEC written by a
/// bit-field or shift (`s_bfm_b64 exec, 32, 32`: the upper half of a wave64) or with a constant
/// that selects some lanes. Bitwise operations (and, or, not, saveexec) give each lane its bit
/// from its own bits; these need the wave's complete masks (wave-mask mode).
pub fn lane_arith_exec(code: &[Inst]) -> bool {
    let is_exec = |r: u16| r == crate::OP_EXEC_LO || r == crate::OP_EXEC_HI;
    let some_lanes = |ins: &Inst, r: u16| match r {
        crate::OP_LITERAL => ins.lit.is_some_and(|v| v != 0 && v != u32::MAX),
        // Inline integers 1..=64 and -2..=-16 (128 is 0, 193 is -1).
        129..=192 | 194..=208 => true,
        _ => false,
    };
    code.iter().any(|ins| {
        if !matches!(ins.enc, Enc::Sop1 | Enc::Sop2) {
            return false;
        }
        let name = ins.base_name().unwrap_or("");
        let arith = ["s_add_", "s_addc_", "s_sub_", "s_subb_", "s_lshl", "s_lshr_", "s_ashr_", "s_mul_", "s_bfm_", "s_brev_", "s_bitset"].iter().any(|p| name.starts_with(p));
        let srcs = if ins.enc == Enc::Sop2 { vec![ins.ssrc0(), ins.ssrc1()] } else { vec![ins.ssrc0()] };
        let writes_exec = is_exec(ins.sdst());
        (arith && (srcs.iter().any(|&r| is_exec(r)) || writes_exec)) || (writes_exec && name.starts_with("s_mov_") && srcs.iter().any(|&r| some_lanes(ins, r)))
    })
}

/// Whether the program selects lanes with a constant pattern: a scalar constant that holds some
/// lanes' bits and not others' (`s_bitreplicate_b64_b32 s, 0x33333333`: the left half of each row
/// of an 8x8 group; a literal such as 0xffff; a `s_bfm`), combined bitwise with a lane mask,
/// written to EXEC, or read as a lane mask. Outside wave-mask mode a lane's masks hold its own
/// bit alone, in bit 0 whichever lane it is: every lane would test the pattern's bit 0, and the
/// lanes the pattern leaves out would run (a mip chain's 4x4 and 2x2 steps wrote past their
/// quarter, over the texels of the groups beside them). A literal of a 64-bit operation is
/// zero-extended: 0xffffffff there is the lower half of the wave.
pub fn lane_patterns(code: &[Inst], wave64: bool) -> bool {
    lane_pattern_at(code, wave64).is_some()
}

/// The first use of such a pattern [`lane_patterns`] finds.
pub fn lane_pattern_at(code: &[Inst], wave64: bool) -> Option<u32> {
    use crate::uniform::{dep_of, step, Dep};
    if code.is_empty() {
        return None;
    }
    let is_exec = |r: u16| r == crate::OP_EXEC_LO || r == crate::OP_EXEC_HI;
    // Whether operand `r` may hold a pattern (`pat`: the registers that may).
    let patterned = |pat: &Dep, ins: &Inst, r: u16, wide: bool| match r {
        crate::OP_LITERAL => ins.lit.is_some_and(|v| v != 0 && (v != u32::MAX || (wide && wave64))),
        // (Inline constants: 128 is 0, 193 is -1.)
        129..=192 | 194..=208 | 240..=248 => true,
        0..=127 => dep_of(pat, r, wide),
        _ => false,
    };
    // Runs one instruction; whether it uses a pattern on lanes.
    let run = |dep: &mut Dep, pat: &mut Dep, ins: &Inst| -> bool {
        let name = ins.base_name().unwrap_or("");
        let wide = name.contains("_b64") || name.contains("_u64") || name.contains("_i64");
        let mut hit = lane_mask_reads(ins).iter().any(|&r| r < 128 && pat[r as usize]);
        let put = |pat: &mut Dep, d: u16, v: bool, wide: bool| {
            if (d as usize) < 128 && d != crate::OP_NULL {
                pat[d as usize] = v;
                if wide && d < 127 {
                    pat[d as usize + 1] = v;
                }
            }
        };
        match ins.enc {
            Enc::Sop1 => {
                let (d, p) = (ins.sdst(), patterned(pat, ins, ins.ssrc0(), wide));
                if name.contains("saveexec") || name.contains("wrexec") {
                    hit |= p;
                    put(pat, d, pat[crate::OP_EXEC_LO as usize], wide);
                } else {
                    let keeps = name.starts_with("s_mov_b") || name.starts_with("s_cmov_b") || name.starts_with("s_not_b") || name.starts_with("s_wqm_b") || name.starts_with("s_brev_b") || name.starts_with("s_bitreplicate");
                    // (A conditional move may leave the old value.)
                    let old = name.starts_with("s_cmov_b") && patterned(pat, ins, d, wide);
                    hit |= keeps && p && is_exec(d);
                    put(pat, d, keeps && p || old, wide || name.starts_with("s_bitreplicate"));
                }
            }
            Enc::Sop2 => {
                let (d, a, b) = (ins.sdst(), ins.ssrc0(), ins.ssrc1());
                let bitwise = ["s_and_b", "s_or_b", "s_xor_b", "s_andn2_b", "s_orn2_b", "s_nand_b", "s_nor_b", "s_xnor_b"].iter().any(|n| name.starts_with(n));
                let (pa, pb) = (patterned(pat, ins, a, wide), patterned(pat, ins, b, wide));
                let mask = |r: u16| is_exec(r) || dep_of(dep, r, wide);
                let v = if bitwise {
                    hit |= (pa && mask(b)) || (pb && mask(a));
                    pa || pb
                } else if name.starts_with("s_cselect_b") {
                    pa || pb
                } else {
                    name.starts_with("s_bfm_b")
                };
                hit |= v && is_exec(d);
                put(pat, d, v, wide);
            }
            Enc::Sopk if name == "s_movk_i32" => put(pat, ins.sdst(), !matches!(ins.w0 & 0xFFFF, 0 | 0xFFFF), false),
            _ => {
                // A branch on VCC reads it as a mask.
                hit |= matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz") && pat[OP_VCC_LO as usize];
                // A scalar load's value may hold any lanes' bits (a list of lane masks in memory:
                // a writer that set EXEC from its group's 64-bit mask ran every lane by the mask's
                // bit 0 outside wave-mask mode, and a group without lane 0 stored nothing). It
                // counts only where it reaches a use as a mask, as a constant's does. Any other
                // scalar write ends a pattern there: found by what `step` writes.
                let loaded = ins.enc == Enc::Smem;
                for r in scalar_writes(ins, wave64) {
                    put(pat, r, loaded, false);
                }
            }
        }
        // (A wave of 32's masks are one register each; `step` marks a pair.)
        let second = if wave64 { None } else { written_mask(ins).filter(|&d| d < 127).map(|d| d as usize + 1) };
        let was = second.map(|k| dep[k]);
        step(dep, ins);
        if let (Some(k), Some(v)) = (second, was) {
            dep[k] = v;
        }
        hit
    };
    let cfg = Cfg::new(code);
    let (nb, exit) = (cfg.starts.len(), cfg.exit());
    let mut entry: Vec<Option<(Dep, Dep)>> = vec![None; nb];
    entry[0] = Some(([false; 129], [false; 129]));
    loop {
        let mut changed = false;
        for b in 0..nb {
            let Some((mut dep, mut pat)) = entry[b] else { continue };
            for ins in &code[cfg.starts[b]..cfg.end(b)] {
                if run(&mut dep, &mut pat, ins) {
                    return Some(ins.pc);
                }
            }
            for &s in cfg.succ[b].iter().filter(|&&s| s != exit) {
                let e = entry[s].get_or_insert_with(|| {
                    changed = true;
                    (dep, pat)
                });
                for k in 0..129 {
                    if (dep[k] && !e.0[k]) || (pat[k] && !e.1[k]) {
                        e.0[k] |= dep[k];
                        e.1[k] |= pat[k];
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return None;
        }
    }
}

pub(crate) fn written_lane_mask(ins: &Inst) -> Option<u16> {
    written_mask(ins)
}

/// The register a VALU instruction writes a lane mask to: a compare's, a carry's (not EXEC).
fn written_mask(ins: &Inst) -> Option<u16> {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Vopc if !name.starts_with("v_cmpx") => Some(ins.sdwa_sdst().unwrap_or(OP_VCC_LO)),
        Enc::Vop2 if name.contains("_co_") => Some(OP_VCC_LO),
        Enc::Vop3 if ins.is_vop3b() => Some(ins.vop3_sdst()),
        Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc && !name.starts_with("v_cmpx") => Some(ins.vdst()),
        _ => None,
    }
}

pub(crate) fn scalar_writes_of(ins: &Inst, wave64: bool) -> Vec<u16> {
    scalar_writes(ins, wave64)
}

/// SGPRs an instruction other than SOP1, SOP2 and SOPK writes.
fn scalar_writes(ins: &Inst, wave64: bool) -> Vec<u16> {
    let name = ins.base_name().unwrap_or("");
    // A lane mask: one SGPR in a wave of 32, a pair in a wave of 64.
    let pair = |r: u16| if wave64 { vec![r, r + 1] } else { vec![r] };
    match ins.enc {
        Enc::Smem if name.starts_with("s_load") || name.starts_with("s_buffer_load") => {
            let n = [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map_or(1, |x| x.1);
            (0..n).map(|k| ins.sdst() + k).collect()
        }
        Enc::Vopc if name.starts_with("v_cmpx_") => pair(crate::OP_EXEC_LO),
        Enc::Vopc => pair(ins.sdwa_sdst().unwrap_or(OP_VCC_LO)),
        Enc::Vop2 if name.contains("_co_") => pair(OP_VCC_LO),
        Enc::Vop1 if name == "v_readfirstlane_b32" => vec![ins.vdst()],
        Enc::Vop3 if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc => pair(if name.starts_with("v_cmpx_") { crate::OP_EXEC_LO } else { ins.vdst() }),
        Enc::Vop3 if ins.is_vop3b() => pair(ins.vop3_sdst()),
        Enc::Vop3 if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") => vec![ins.vdst()],
        _ => Vec::new(),
    }
}

/// [`reads_mask_values`] but for the compares in `except` (the ballots of
/// wave-aggregated appends done per subgroup, `translate::Appends`).
pub fn reads_mask_values_except(code: &[Inst], wave64: bool, except: &HashSet<u32>) -> bool {
    mask_value_writes(code, wave64).iter().any(|pc| !except.contains(pc))
}

fn analyze(code: &[Inst], wave64: bool, values_only: bool, partial: bool) -> HashSet<u32> {
    if code.is_empty() {
        return HashSet::default();
    }
    let mut fx: Vec<Fx> = code.iter().map(|i| if values_only { value_effects(i, wave64) } else { effects_opts(i, wave64, partial) }).collect();
    if values_only && crate::translate::native_waves() {
        native_effects(code, &mut fx, wave64);
    } else if values_only && exec_values() {
        exec_props(code, &mut fx);
    }
    // (Partial EXEC: a forward EXEC branch over EXEC-masked instructions is
    // decided without the mask, `translate::masked_skip`.)
    if partial && !values_only && crate::translate::masked_skip_on() {
        for (k, f) in fx.iter_mut().enumerate() {
            if crate::translate::masked_skip(code, k).is_some() {
                f.whole.clear();
            }
        }
    }
    let exec_live = !values_only && !partial;
    live_defs(code, &fx, exec_live, &|f| f.mask).0
}

/// Backward liveness over the program's blocks: the pcs of the
/// instructions `cand` picks (by their effects) with a definition whose
/// value may reach a whole read (`Fx::whole`, through `Fx::prop`; EXEC read
/// by every instruction when `exec_live`), and the registers whose value at
/// the program's start may.
fn live_defs(code: &[Inst], fx: &[Fx], exec_live: bool, cand: &dyn Fn(&Fx) -> bool) -> (HashSet<u32>, Live) {
    let mut out = HashSet::default();
    if code.is_empty() {
        return (out, [false; N]);
    }
    let cfg = Cfg::new(code);
    let nb = cfg.starts.len();
    let exit = cfg.exit();
    let mut live_in: Vec<Live> = vec![[false; N]; nb];
    let live_out = |live_in: &Vec<Live>, b: usize| {
        let mut l = [false; N];
        for &s in &cfg.succ[b] {
            if s != exit {
                for k in 0..N {
                    l[k] |= live_in[s][k];
                }
            }
        }
        l
    };
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            let mut l = live_out(&live_in, b);
            for i in (cfg.starts[b]..cfg.end(b)).rev() {
                step(&mut l, &fx[i], exec_live);
            }
            for k in 0..N {
                if l[k] && !live_in[b][k] {
                    live_in[b][k] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for b in 0..nb {
        let mut l = live_out(&live_in, b);
        for i in (cfg.starts[b]..cfg.end(b)).rev() {
            if cand(&fx[i]) && fx[i].defs.iter().any(|&d| l[d]) {
                out.insert(code[i].pc);
            }
            step(&mut l, &fx[i], exec_live);
        }
    }
    (out, live_in[0])
}

/// A compare writing its mask to SGPRs (VOPC or VOP3; not v_cmpx).
fn plain_compare(ins: &Inst) -> bool {
    ins.base_name().is_some_and(|n| n.starts_with("v_cmp_"))
        && match ins.enc {
            Enc::Vopc => true,
            Enc::Vop3 => crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc,
            _ => false,
        }
}

/// Scalar instructions whose result keeps a mask within its lanes: copies of
/// registers, ANDs (with anything), ORs and XORs of registers.
fn keeps_lanes(ins: &Inst) -> bool {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sop1 => matches!(name, "s_mov_b32" | "s_mov_b64") && sgpr(ins.ssrc0()),
        Enc::Sop2 => match name {
            "s_and_b32" | "s_and_b64" => true,
            "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" => sgpr(ins.ssrc0()) && sgpr(ins.ssrc1()),
            _ => false,
        },
        _ => false,
    }
}

/// SGPRs a vector instruction reads as a lane mask, lane by lane: VCC of
/// VOP2 v_cndmask_b32 and carry-ins, the third source of their VOP3 forms,
/// VCC of v_div_fmas.
fn lane_mask_reads(ins: &Inst) -> Vec<u16> {
    let name = ins.base_name().unwrap_or("");
    let select = name == "v_cndmask_b32" || matches!(name, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32");
    match ins.enc {
        Enc::Vop2 if select => vec![OP_VCC_LO],
        Enc::Vop3 if select => vec![ins.src(2)],
        Enc::Vop3 if name.starts_with("v_div_fmas") => vec![OP_VCC_LO],
        _ => Vec::new(),
    }
}

/// The ballots of wave-aggregated appends done per subgroup
/// (`translate::Appends`): given the appends' reads of their ballots
/// (`reads`: the v_bcnt counts and v_mbcnt ranks), the compares whose masks
/// reach them, when every value those reads may see comes from such
/// compares (VOPC or VOP3, not v_cmpx) through copies, ANDs, ORs and XORs
/// (no complement, and no constant but an AND's: either would set other
/// subgroups' lanes) and no mask of those compares reaches any other read:
/// a whole value (scalar arithmetic and compares, copies, branches, SCC),
/// EXEC, or a mask read lane by lane (v_cndmask selectors, carry-ins).
pub fn ballots_for(code: &[Inst], wave64: bool, reads: &HashSet<u32>) -> Option<HashSet<u32>> {
    let w = if wave64 { 2 } else { 1 };
    let fa: Vec<Fx> = code
        .iter()
        .map(|i| {
            let mut f = value_effects(i, wave64);
            if !reads.contains(&i.pc) {
                f.whole.clear();
            }
            f
        })
        .collect();
    let (defs, at_start) = live_defs(code, &fa, false, &|f| !f.defs.is_empty());
    if at_start.iter().any(|&x| x) {
        return None;
    }
    let mut ballots = HashSet::default();
    for ins in code.iter().filter(|i| defs.contains(&i.pc)) {
        if plain_compare(ins) {
            ballots.insert(ins.pc);
        } else if !keeps_lanes(ins) {
            return None;
        }
    }
    if ballots.is_empty() {
        return None;
    }
    let fo: Vec<Fx> = code
        .iter()
        .map(|i| {
            let mut f = effects_opts(i, wave64, false);
            if reads.contains(&i.pc) {
                f.whole.clear();
            } else {
                for op in lane_mask_reads(i) {
                    f.read(op, w);
                }
            }
            f
        })
        .collect();
    let (other, _) = live_defs(code, &fo, true, &|f| f.mask);
    ballots.is_disjoint(&other).then_some(ballots)
}

/// Whether the SGPRs the instructions at `pcs` write (lane reads of an
/// append's result) are read only as operands of vector instructions
/// (each lane's own use) until written again: by no scalar instruction,
/// branch, memory address, lane read's lane or lane mask read.
pub fn read_by_lanes_only(code: &[Inst], wave64: bool, pcs: &HashSet<u32>) -> bool {
    let w = if wave64 { 2 } else { 1 };
    let fr: Vec<Fx> = code
        .iter()
        .map(|i| {
            let mut f = effects_opts(i, wave64, false);
            let lane_op = matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32"));
            if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc) && !lane_op {
                f.whole.clear();
                for op in lane_mask_reads(i) {
                    f.read(op, w);
                }
            }
            f
        })
        .collect();
    let (live, _) = live_defs(code, &fr, false, &|_| true);
    pcs.is_disjoint(&live)
}

/// Diagnosis (`rdnadis --masks`): for each mask write
/// [`mask_value_writes`] finds, the first instruction met from there that
/// reads its registers (or registers bitwise derived from them) as a whole
/// value before they are written again: (write pc, read pc).
pub fn mask_value_reads(code: &[Inst], wave64: bool) -> Vec<(u32, Option<u32>)> {
    let flagged = mask_value_writes(code, wave64);
    let mut fx: Vec<Fx> = code.iter().map(|i| value_effects(i, wave64)).collect();
    if crate::translate::native_waves() {
        native_effects(code, &mut fx, wave64);
    }
    let cfg = Cfg::new(code);
    let nb = cfg.starts.len();
    let mut out = Vec::new();
    for (k, ins) in code.iter().enumerate() {
        if !flagged.contains(&ins.pc) {
            continue;
        }
        let mut live = [false; N];
        for &d in &fx[k].defs {
            live[d] = true;
        }
        // Forward over the blocks, what a block was entered with growing until nothing is new.
        let mut entered: Vec<Live> = vec![[false; N]; nb];
        let mut work = std::collections::VecDeque::from([(cfg.starts.partition_point(|&s| s <= k) - 1, k + 1, live)]);
        let mut found = None;
        'walk: while let Some((b, from, mut live)) = work.pop_front() {
            for j in from..cfg.end(b) {
                let f = &fx[j];
                if f.whole.iter().any(|&r| live[r]) {
                    found = Some(code[j].pc);
                    break 'walk;
                }
                let props: Vec<usize> = f.prop.iter().filter(|&&(s, _)| live[s]).map(|&(_, d)| d).collect();
                for &d in &f.defs {
                    live[d] = false;
                }
                for d in props {
                    live[d] = true;
                }
            }
            for &s in cfg.succ[b].iter().filter(|&&s| s != cfg.exit()) {
                let mut new = false;
                for r in 0..N {
                    if live[r] && !entered[s][r] {
                        entered[s][r] = true;
                        new = true;
                    }
                }
                if new {
                    work.push_back((s, cfg.starts[s], entered[s]));
                }
            }
        }
        out.push((ins.pc, found));
    }
    out
}

#[cfg(test)]
mod tests {
    /// A read M0 places reads a spill slot where it names the slot's register or M0 is proved to
    /// choose it, not where M0 is unknown or proved to choose others.
    #[test]
    fn an_indexed_read_reaches_a_spill_slot_only_where_m0_is_known_to_choose_it() {
        use crate::asm::{Asm, Mods, Src::*};
        let whole = |m0: crate::asm::Src, source: u16| {
            let mut a = Asm::new();
            a.sop1("s_mov_b32", crate::OP_M0, m0);
            a.vop3("v_writelane_b32", 51, &[S(6), I(11)], Mods::default());
            a.vop1("v_movrels_b32", 8, V(source));
            a.vop3("v_readlane_b32", 6, &[V(51), I(11)], Mods::default());
            a.sopp("s_endpgm", 0);
            let code = crate::decode_program(&a.words()).unwrap();
            let mut fx: Vec<super::Fx> = code.iter().map(|i| super::value_effects(i, false)).collect();
            super::follow_slots(&code, &mut fx);
            let at = code.iter().position(|i| i.base_name() == Some("v_movrels_b32")).unwrap();
            fx[at].whole.contains(&super::SLOT0)
        };
        assert!(!whole(S(1), 4), "unknown");
        assert!(!whole(I(3), 4), "v7");
        assert!(whole(I(47), 4), "v51");
        assert!(whole(S(1), 51), "named");
    }

    use super::*;

    /// A compare's mask narrowed by a constant pattern of lanes needs the wave's whole masks;
    /// the same narrowing by a constant that holds every lane, or none, does not.
    #[test]
    fn constant_lane_patterns_are_found() {
        // s_bitreplicate_b64_b32 s[0:1], 0x33333333 ; v_cmp_gt_u32 vcc, s4, v3 ;
        // s_and_b64 vcc, s[0:1], vcc ; s_mov_b64 exec, vcc ; s_endpgm
        let words = [0xBE80_3BFF, 0x3333_3333, 0x7D88_0604, 0x87EA_6A00, 0xBEFE_046A, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let names: Vec<_> = code.iter().map(|i| i.base_name().unwrap_or("?")).collect();
        assert_eq!(names, ["s_bitreplicate_b64_b32", "v_cmp_gt_u32", "s_and_b64", "s_mov_b64", "s_endpgm"]);
        assert!(lane_patterns(&code, true));
        assert!(!lane_arith_exec(&code));
        // The pattern's register loaded with every lane (s_mov_b64 s[0:1], -1) or none.
        for all in [0xBE80_04C1, 0xBE80_0480] {
            let mut w = words[1..].to_vec();
            w[0] = all;
            let code = crate::decode_program(&w).unwrap();
            assert_eq!(code[0].base_name(), Some("s_mov_b64"));
            assert!(!lane_patterns(&code, true));
        }
    }

    /// A lane mask loaded from memory: written to EXEC straight (a table writer's shape) or
    /// through `s_and_b64` with EXEC, or branched on in VCC, needs the wave's whole masks, in a
    /// wave of 64 and of 32; a loaded value used otherwise (an offset) does not.
    #[test]
    fn loaded_lane_masks_are_found() {
        let names = |code: &[Inst]| code.iter().map(|i| i.base_name().unwrap_or("?")).collect::<Vec<_>>();
        // s_buffer_load_dwordx2 s[8:9], s[0:3], 0 ; s_waitcnt 0 ; s_mov_b64 exec, s[8:9] ;
        // s_buffer_load_dword s10, s[0:3], 8 ; s_endpgm
        let straight = [0xF424_0200, 0xFA00_0000, 0xBF8C_0000, 0xBEFE_0408, 0xF420_0280, 0xFA00_0008, 0xBF81_0000];
        let code = crate::decode_program(&straight).unwrap();
        assert_eq!(names(&code), ["s_buffer_load_dwordx2", "s_waitcnt", "s_mov_b64", "s_buffer_load_dword", "s_endpgm"]);
        assert_eq!(lane_pattern_at(&code, true), Some(code[2].pc));
        // Through s_and_b64 exec, exec, s[8:9].
        let mut through = straight;
        through[3] = 0x87FE_087E;
        let code = crate::decode_program(&through).unwrap();
        assert_eq!(code[2].base_name(), Some("s_and_b64"));
        assert!(lane_patterns(&code, true));
        // A wave of 32: s_buffer_load_dword s8 ; s_mov_b32 exec_lo, s8.
        let w32 = [0xF420_0200, 0xFA00_0000, 0xBF8C_0000, 0xBEFE_0308, 0xBF81_0000];
        let code = crate::decode_program(&w32).unwrap();
        assert_eq!(names(&code), ["s_buffer_load_dword", "s_waitcnt", "s_mov_b32", "s_endpgm"]);
        assert!(lane_patterns(&code, false));
        // In VCC, branched on: s_mov_b64 vcc, s[8:9] ; s_cbranch_vccz +0.
        let vcc = [0xF424_0200, 0xFA00_0000, 0xBF8C_0000, 0xBEEA_0408, 0xBF86_0000, 0xBF81_0000];
        let code = crate::decode_program(&vcc).unwrap();
        assert_eq!(names(&code), ["s_buffer_load_dwordx2", "s_waitcnt", "s_mov_b64", "s_cbranch_vccz", "s_endpgm"]);
        assert_eq!(lane_pattern_at(&code, true), Some(code[3].pc));
        // Not a mask: the loaded dwords an offset (v_add_u32 v1, s8, v1 ; s_add_u32 s10, s9, 4).
        let offset = [0xF424_0200, 0xFA00_0000, 0xBF8C_0000, 0x4A02_0208, 0x800A_8409, 0xBF81_0000];
        let code = crate::decode_program(&offset).unwrap();
        assert_eq!(names(&code), ["s_buffer_load_dwordx2", "s_waitcnt", "v_add_u32", "s_add_u32", "s_endpgm"]);
        assert!(!lane_patterns(&code, true));
        assert!(!lane_patterns(&code, false));
    }

    fn enc_vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        (0x3E << 25) | (op << 17) | (vsrc1 << 9) | src0
    }
    fn enc_vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }
    fn enc_vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        (0x3F << 25) | (vdst << 17) | (op << 9) | src0
    }
    fn enc_sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        (0x17D << 23) | (sdst << 16) | (op << 8) | ssrc0
    }
    fn enc_sop2(op: u32, sdst: u32, s0: u32, s1: u32) -> u32 {
        (0b10 << 30) | (op << 23) | (sdst << 16) | (s1 << 8) | s0
    }
    fn enc_sopp(op: u32, simm: u16) -> u32 {
        (0x17F << 23) | (op << 16) | simm as u32
    }

    fn opcode(table: &[(u16, &str)], name: &str) -> u32 {
        table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }

    fn program(words: &[u32]) -> Vec<Inst> {
        crate::decode_program(words).unwrap()
    }

    /// Partial EXEC (`DS_EXEC_PARTIAL`): compares that only narrow EXEC for a
    /// branch over EXEC-masked instructions need no complete mask; with EXEC
    /// kept complete everywhere each of them does.
    #[test]
    fn exec_chain_before_a_masked_skip() {
        use crate::tables::*;
        let gt = opcode(VOPC, "v_cmpx_gt_u32");
        let lt = opcode(VOPC, "v_cmpx_lt_u32");
        let add = opcode(VOP2, "v_add_u32");
        let execz = opcode(SOPP, "s_cbranch_execz");
        let ds = opcode(DS, "ds_write_b32");
        // v_cmpx_gt_u32 v0, v1 ; v_cmpx_lt_u32 v0, v2 ; s_cbranch_execz end ;
        // v_add_u32 v3, v0, v1 ; ds_write_b32 v0, v3 ; end: s_endpgm
        let code = program(&[
            enc_vopc(gt, 256, 1),
            enc_vopc(lt, 256, 2),
            enc_sopp(execz, 3),
            enc_vop2(add, 3, 256, 1),
            (0x36 << 26) | (ds << 18),
            3 << 8,
            enc_sopp(1, 0),
        ]);
        assert_eq!(crate::translate::masked_skip(&code, 2), Some(false));
        let whole = analyze(&code, true, false, false);
        assert!(whole.contains(&code[0].pc) && whole.contains(&code[1].pc));
        assert!(analyze(&code, true, false, true).is_empty());
    }

    /// A promoted VOP2 instruction (VOP3 v_mac_f32) reads two sources: its
    /// unused third field naming the SGPRs a compare wrote reads no mask
    /// value; a native VOP3 instruction's third source (v_mad_f32) does.
    #[test]
    fn promoted_vop2_reads_two_sources() {
        use crate::tables::*;
        let cmp = opcode(VOPC, "v_cmp_lt_f32");
        let cnd = opcode(VOP2, "v_cndmask_b32");
        let mac = 0x100 + opcode(VOP2, "v_mac_f32");
        let vop3 = |op: u32, vdst: u32| (0x35 << 26) | (op << 16) | vdst;
        // (The plain analysis: native waves take a mask read by an instruction of the wave's.)
        crate::translate::NATIVE_WAVES_HERE.with(|c| c.set(Some(false)));
        // v_cmp_lt_f32 s[0:1], v0, v1 (VOP3) ; v_cndmask_b32 v2, v0, v1, s[0:1] ;
        // v_mac_f32 v3, v0, v1 (VOP3, src2 field 0 = s0) ; s_endpgm
        let code = program(&[
            vop3(cmp, 0),
            256 | 257 << 9,
            vop3(0x100 + cnd, 2),
            256 | 257 << 9,
            vop3(mac, 3),
            256 | 257 << 9,
            enc_sopp(1, 0),
        ]);
        assert!(!reads_mask_values(&code, true));
        let mad = opcode(VOP3, "v_mad_f32");
        let code = program(&[vop3(cmp, 0), 256 | 257 << 9, vop3(mad, 3), 256 | 257 << 9, enc_sopp(1, 0)]);
        assert!(reads_mask_values(&code, true));
    }

    #[test]
    fn select_only_masks_stay_partial() {
        use crate::tables::*;
        let cmp = opcode(VOPC, "v_cmp_lt_f32");
        let cnd = opcode(VOP2, "v_cndmask_b32");
        let and_sx = opcode(SOP1, "s_and_saveexec_b64");
        let endpgm = 1;
        // v_cmp_lt_f32 vcc, v0, v1 ; v_cndmask_b32 v2, v0, v1, vcc   -> partial
        // v_cmp_lt_f32 vcc, v1, v0 ; s_and_saveexec_b64 s[4:5], vcc   -> complete
        let code = program(&[
            enc_vopc(cmp, 256, 1),
            enc_vop2(cnd, 2, 256, 1),
            enc_vopc(cmp, 257, 0),
            enc_sop1(and_sx, 4, 106),
            enc_sopp(endpgm, 0),
        ]);
        let c = complete_masks(&code, true);
        assert!(!c.contains(&code[0].pc));
        assert!(c.contains(&code[2].pc));
    }

    #[test]
    fn masks_read_as_values_are_complete() {
        use crate::tables::*;
        let cmp = opcode(VOPC, "v_cmp_lt_f32");
        let and64 = opcode(SOP2, "s_and_b64");
        let bcnt = opcode(SOP1, "s_bcnt1_i32_b64");
        let cnd = opcode(VOP2, "v_cndmask_b32");
        let cbr = opcode(SOPP, "s_cbranch_scc1");
        let endpgm = 1;
        // v_cmp vcc ; s_and_b64 s[2:3], vcc, exec ; s_bcnt1 s6, s[2:3]  -> complete
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(and64, 2, 106, 126), enc_sop1(bcnt, 6, 2), enc_sopp(endpgm, 0)]);
        assert!(complete_masks(&code, true).contains(&code[0].pc));
        // v_cmp vcc ; s_and_b64 vcc, vcc, exec ; v_cndmask (lane read) ; branch on SCC of the and -> complete
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(and64, 106, 106, 126), enc_vop2(cnd, 2, 256, 1), enc_sopp(cbr, 0), enc_sopp(endpgm, 0)]);
        assert!(complete_masks(&code, true).contains(&code[0].pc));
        // Without the SCC branch the and result is only selected from: partial.
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(and64, 106, 106, 126), enc_vop2(cnd, 2, 256, 1), enc_sopp(endpgm, 0)]);
        assert!(!complete_masks(&code, true).contains(&code[0].pc));
    }

    #[test]
    fn mask_values_need_wave_masks() {
        use crate::tables::*;
        let cmp = opcode(VOPC, "v_cmp_lt_f32");
        let mov = opcode(VOP1, "v_mov_b32");
        let and64 = opcode(SOP2, "s_and_b64");
        let and_sx = opcode(SOP1, "s_and_saveexec_b64");
        let bcnt = opcode(SOP1, "s_bcnt1_i32_b64");
        let cbr_scc = opcode(SOPP, "s_cbranch_scc1");
        let cbr_exec = opcode(SOPP, "s_cbranch_execz");
        let endpgm = 1;
        // A ballot copied into a VGPR (to be stored): v_cmp vcc ; v_mov_b32 v0, vcc_lo
        let code = program(&[enc_vopc(cmp, 256, 1), enc_vop1(mov, 0, 106), enc_sopp(endpgm, 0)]);
        assert!(reads_mask_values(&code, true));
        // Counted: v_cmp vcc ; s_and_b64 s[2:3], vcc, exec ; s_bcnt1 s6, s[2:3]
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(and64, 2, 106, 126), enc_sop1(bcnt, 6, 2), enc_sopp(endpgm, 0)]);
        assert!(reads_mask_values(&code, true));
        // Branches only: v_cmp vcc ; s_and_saveexec_b64 s[4:5], vcc ; s_cbranch_execz
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop1(and_sx, 4, 106), enc_sopp(cbr_exec, 0), enc_sopp(endpgm, 0)]);
        assert!(!reads_mask_values(&code, true));
        assert!(complete_masks(&code, true).contains(&code[0].pc));
        // An SCC test: v_cmp vcc ; s_and_b64 vcc, vcc, exec ; s_cbranch_scc1
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(and64, 106, 106, 126), enc_sopp(cbr_scc, 0), enc_sopp(endpgm, 0)]);
        assert!(!reads_mask_values(&code, true));
    }

    #[test]
    fn loop_carried_mask_is_complete() {
        use crate::tables::*;
        let cmp = opcode(VOPC, "v_cmp_lt_f32");
        let or64 = opcode(SOP2, "s_or_b64");
        let andn2 = opcode(SOP2, "s_andn2_b64");
        let br = opcode(SOPP, "s_cbranch_execnz");
        let endpgm = 1;
        // loop: v_cmp vcc ; s_or_b64 s[2:3], vcc, s[2:3] ; s_andn2_b64 exec, exec, s[2:3] ; s_cbranch_execnz loop
        let code = program(&[enc_vopc(cmp, 256, 1), enc_sop2(or64, 2, 106, 2), enc_sop2(andn2, 126, 126, 2), enc_sopp(br, (-4i16) as u16), enc_sopp(endpgm, 0)]);
        assert!(complete_masks(&code, true).contains(&code[0].pc));
    }
}

/// SGPRs 0..127 and SCC (index 128) whose value may still be read, before each instruction at
/// the given pcs (conservative: reads it does not recognize count, writes it does not recognize
/// kill nothing; every VALU, vector memory and LDS instruction reads EXEC). For
/// [`crate::subvote`].
pub(crate) fn live_before(code: &[Inst], wave64: bool, pcs: &[u32]) -> crate::HashMap<u32, [bool; 129]> {
    let mut out = crate::HashMap::default();
    if code.is_empty() {
        return out;
    }
    let fx: Vec<Fx> = code
        .iter()
        .map(|i| {
            let mut f = effects_opts(i, wave64, false);
            // (Liveness: a bitwise copy reads its source whatever its use.)
            let props: Vec<usize> = f.prop.iter().map(|&(s, _)| s).collect();
            f.whole.extend(props);
            f.prop.clear();
            if matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc | Enc::Vintrp | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Ds) {
                f.whole.extend([EXEC, EXEC + 1]);
            }
            f
        })
        .collect();
    let cfg = Cfg::new(code);
    let nb = cfg.starts.len();
    let exit = cfg.exit();
    let mut live_in: Vec<Live> = vec![[false; N]; nb];
    let live_out = |live_in: &Vec<Live>, b: usize| {
        let mut l = [false; N];
        for &s in &cfg.succ[b] {
            if s != exit {
                for k in 0..N {
                    l[k] |= live_in[s][k];
                }
            }
        }
        l
    };
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            let mut l = live_out(&live_in, b);
            for i in (cfg.starts[b]..cfg.end(b)).rev() {
                step(&mut l, &fx[i], false);
            }
            for k in 0..N {
                if l[k] && !live_in[b][k] {
                    live_in[b][k] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let want: crate::HashSet<u32> = pcs.iter().copied().collect();
    for b in 0..nb {
        let mut l = live_out(&live_in, b);
        for i in (cfg.starts[b]..cfg.end(b)).rev() {
            step(&mut l, &fx[i], false);
            if want.contains(&code[i].pc) {
                out.insert(code[i].pc, std::array::from_fn(|k| l[k]));
            }
        }
    }
    out
}
