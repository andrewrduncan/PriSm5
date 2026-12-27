//! Relative VGPR addressing (`v_movrels_b32` and its kin) with an index of few known values.
//!
//! A program with relative addressing had its whole register files made arrays indexed at run
//! time: the driver keeps such an array in scratch memory, so every register access of the
//! program became a memory access (Astro Bot's title-screen particle pixel programs 0x500011a00
//! and 0x500006e00: 32 KiB of scratch a wave, ~450 memory instructions against 7 samples, ~1.7 ms
//! a draw at 2432x1368). Their M0 is computed just before from a bit field, `m0 = (s >> 12 & 7)
//! * 5`: eight values. Where every relative access's M0 has a small known set of values, the
//! registers stay variables of their own and each access selects among its candidates
//! (`m0_sets`). A loop's counter is such an index too (`counted`).

use crate::{Inst, OP_M0};
use std::collections::HashMap;

/// The most values an M0 set may have (each value is a candidate register of a select).
const MAX_VALUES: usize = 16;
/// How far back a value's definition is followed (instructions, then definitions).
const MAX_SCAN: usize = 256;
const MAX_DEPTH: u32 = 12;

/// Whether `name` is a VGPR relative move.
pub(crate) fn is_vmovrel(name: &str) -> bool {
    matches!(name, "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32")
}

/// The values M0 can hold at each VGPR relative move (by its pc), when the program's relative
/// addressing is all VGPR moves and each one's M0 has at most `MAX_VALUES` values, found by
/// following its definitions back through straight-line code (no merge point crossed). None:
/// the register files stay arrays.
pub(crate) fn m0_sets(code: &[Inst]) -> Option<HashMap<u32, Vec<u32>>> {
    m0_sets_with(code, &HashMap::new())
}

/// The native path can also prove the M0 chosen by a lane-selection
/// loop. The loop is kept; each indexed move still executes with its guest EXEC.
pub(crate) fn m0_sets_native(code: &[Inst], wave: Option<u8>) -> Option<HashMap<u32, Vec<u32>>> {
    let waterfall = match wave { Some(wave @ (32 | 64)) => waterfall_sets(code, wave), _ => HashMap::new() };
    m0_sets_with(code, &waterfall)
}

fn m0_sets_with(code: &[Inst], waterfall: &HashMap<u32, Vec<u32>>) -> Option<HashMap<u32, Vec<u32>>> {
    let names: Vec<&str> = code.iter().map(|i| i.name().unwrap_or("")).collect();
    // (Jumps to computed addresses could enter any block: every block's predecessors must be
    // known.)
    if names.iter().any(|n| n.starts_with("s_movrel") || n.starts_with("s_setpc") || n.starts_with("s_swappc") || n.starts_with("s_call") || n.starts_with("s_cbranch_join") || n.starts_with("s_subvector_loop") || n.is_empty()) {
        return None;
    }
    let targets = jumps(code);
    let mut out = HashMap::new();
    for (k, n) in names.iter().enumerate() {
        if !is_vmovrel(n) {
            continue;
        }
        let set = value_before(code, &names, &targets, k, OP_M0, 0).or_else(|| waterfall.get(&code[k].pc).cloned())?;
        out.insert(code[k].pc, set);
    }
    (!out.is_empty()).then_some(out)
}

/// A lane-selection loop partitions a saved EXEC by an unchanged
/// vector index. Its readfirstlane result is one of the index's values on
/// entry: the backedge only restores the remaining lanes of that same mask.
fn waterfall_sets(code: &[Inst], wave: u8) -> HashMap<u32, Vec<u32>> {
    let mut out = HashMap::new();
    for k in 0..code.len() {
        if let Some((sites, values)) = waterfall_set(code, k, wave) {
            for pc in sites {
                out.insert(pc, values.clone());
            }
        }
    }
    out
}

fn waterfall_set(code: &[Inst], k: usize, wave: u8) -> Option<(Vec<u32>, Vec<u32>)> {
    use crate::{Enc, Ext, OP_EXEC_HI, OP_EXEC_LO, OP_VGPR0};
    let wide = wave == 64;
    let mask_mov = if wide { "s_mov_b64" } else { "s_mov_b32" };
    let mask_andn = if wide { "s_andn2_b64" } else { "s_andn2_b32" };
    let head = &code[k];
    if head.base_name()? != "v_readfirstlane_b32" || head.enc != Enc::Vop1 || head.ext != Ext::None || head.vdst() > 105 || head.src(0) < OP_VGPR0 {
        return None;
    }
    let (dst, index) = (head.vdst(), head.src(0));
    let mut body = (k + 1..code.len()).filter(|&j| !matches!(code[j].base_name(), Some("s_waitcnt" | "s_nop")));
    let cmp = &code[body.next()?];
    if cmp.base_name()? != "v_cmpx_eq_u32" || cmp.enc != Enc::Vopc || cmp.ext != Ext::None || (cmp.src(0), cmp.src(1)) != (dst, index) {
        return None;
    }
    let mov = &code[body.next()?];
    if mov.base_name()? != "s_mov_b32" || (mov.sdst(), mov.ssrc0()) != (OP_M0, dst) {
        return None;
    }
    let mut sites = Vec::new();
    let mut left = body.next()?;
    while code[left].base_name()? == "v_movrels_b32" {
        let read = &code[left];
        if read.enc != Enc::Vop1 || read.ext != Ext::None || read.src(0) < OP_VGPR0 || read.vdst() == index - OP_VGPR0 {
            return None;
        }
        sites.push(read.pc);
        left = body.next()?;
    }
    let left = &code[left];
    let rem = left.sdst();
    if sites.is_empty() || left.base_name()? != mask_andn || rem > 105 || wide && (rem % 2 != 0 || rem == 105 || rem + 1 == dst) || rem == dst || (left.ssrc0(), left.ssrc1()) != (rem, OP_EXEC_LO) {
        return None;
    }
    let exec = &code[body.next()?];
    if exec.base_name()? != mask_mov || (exec.sdst(), exec.ssrc0()) != (OP_EXEC_LO, rem) {
        return None;
    }
    let back = body.next()?;
    if code[back].base_name()? != "s_cbranch_scc1" {
        return None;
    }
    // A backedge may land on the wait/nop prefix of readfirstlane.
    let loop_pc = code[back].branch_target()?;
    let loop_head = (0..=k).rev().find(|&j| code[j].pc == loop_pc)?;
    if code[loop_head..k].iter().any(|i| !matches!(i.base_name(), Some("s_waitcnt" | "s_nop"))) {
        return None;
    }
    // Every vector definition in the proof must run under the exact saved
    // EXEC. No jumps into the preheader or loop except this backedge.
    let start = (k.saturating_sub(MAX_SCAN)..k).rev().find(|&j| {
        let i = &code[j];
        i.base_name() == Some(mask_mov) && (i.sdst(), i.ssrc0()) == (rem, OP_EXEC_LO)
    })?;
    if loop_head <= start {
        return None;
    }
    for i in &code[start + 1..k] {
        let name = i.base_name()?;
        if super::may_write_sgpr(i, OP_EXEC_LO) || super::may_write_sgpr(i, rem) || wide && (super::may_write_sgpr(i, OP_EXEC_HI) || super::may_write_sgpr(i, rem + 1)) || name.starts_with("v_cmpx") || name.contains("wrexec") || name.starts_with("s_setreg") || name.starts_with("v_swap") || name.contains("movrel") || i.branch_target().is_some() {
            return None;
        }
    }
    if code.iter().enumerate().any(|(j, i)| j != back && i.branch_target().is_some_and(|pc| pc > code[start].pc && pc <= code[back].pc)) {
        return None;
    }
    let values = vector_values(code, start + 1, k, index, 0)
        .or_else(|| masked_ffbl_values(code, start, k, back, index, wave))?;
    Some((sites, values))
}

/// An outer mask-draining loop can supply a waterfall index before its
/// saved EXEC. The initial AND restricts the mask, the loop's CMPX excludes
/// zero, FFBL returns a set bit, and the only mask update XORs that bit.
/// Follow the exact saved mask through the nested loop and reject re-entry
/// that bypasses initialization or expands the set of initialized lanes.
fn masked_ffbl_values(code: &[Inst], start: usize, head: usize, inner_back: usize, index: u16, wave: u8) -> Option<Vec<u32>> {
    use crate::{Enc, Ext, OP_EXEC_LO, OP_VCC_LO, OP_VGPR0, bits};
    // The guest decoder uses gfx1013 semantics: CMPX writes EXEC only.
    if wave != 64 || code.iter().any(|i| i.base_name().is_none_or(|n| n.starts_with("s_setreg") || n.starts_with("s_set_gpr_idx") || n.starts_with("s_movrel") || n.starts_with("s_subvector_loop") || n.contains("fork") || n == "s_cbranch_join") || crate::pcflow::is_pc_op(i)) {
        return None;
    }
    let index = index.checked_sub(OP_VGPR0)?;
    let writes = |i: &Inst, r| crate::wavered::vgpr_rw(i, r).1;
    let def = (0..start).rev().find(|&j| writes(&code[j], index))?;
    let ffbl = &code[def];
    if ffbl.base_name()? != "v_ffbl_b32" || ffbl.enc != Enc::Vop1 || ffbl.ext != Ext::None || ffbl.vdst() != index { return None; }
    let mask_reg = ffbl.src(0).checked_sub(OP_VGPR0)?;
    if mask_reg == index { return None; }
    let skip = def.checked_sub(1)?;
    let cmp = skip.checked_sub(1)?;
    let init = cmp.checked_sub(1)?;
    let check = &code[cmp];
    let and = &code[init];
    if check.base_name()? != "v_cmpx_lg_u32" || check.enc != Enc::Vopc || check.ext != Ext::None ||
        constant(check, check.src(0))? != 0 || check.src(1) != OP_VGPR0 + mask_reg ||
        code[skip].base_name()? != "s_cbranch_execz" ||
        and.base_name()? != "v_and_b32" || and.enc != Enc::Vop2 || and.ext != Ext::None ||
        and.vdst() != mask_reg || and.src(1) != OP_VGPR0 + mask_reg { return None; }
    let bit_mask = constant(and, and.src(0))?;
    if bit_mask == 0 || bit_mask.count_ones() as usize > MAX_VALUES { return None; }

    // Only moves saving this iteration's EXEC may stand between FFBL and
    // the waterfall preheader. The saved pairs must remain unmodified.
    let mut saved = Vec::new();
    for i in &code[def + 1..=start] {
        if i.base_name()? != "s_mov_b64" || i.ssrc0() != OP_EXEC_LO ||
            i.sdst() > OP_VCC_LO || i.sdst() % 2 != 0 || saved.contains(&i.sdst()) { return None; }
        saved.push(i.sdst());
    }
    // waterfall_set has already matched the complete inner body and its
    // EXEC := remaining-mask backedge, with no other control flow.
    if code[start + 1..inner_back].iter().any(|i| i.branch_target().is_some()) {
        return None;
    }
    let rem = code[start].sdst();
    saved.retain(|&r| r != rem);
    if !saved.contains(&OP_VCC_LO) { return None; }
    let restore = code.get(inner_back + 1)?;
    let update = code.get(inner_back + 2)?;
    if restore.base_name()? != "s_mov_b64" || restore.sdst() != OP_EXEC_LO || !saved.contains(&restore.ssrc0()) ||
        update.base_name()? != "v_xor_b32" || update.enc != Enc::Vop2 || update.ext != Ext::None ||
        update.vdst() != mask_reg || update.src(0) != OP_VGPR0 + mask_reg { return None; }
    let bit = update.src(1).checked_sub(OP_VGPR0)?;
    if bit == mask_reg || bit == index { return None; }
    let shift = (start + 1..head).rev().find(|&j| writes(&code[j], bit))?;
    let sh = &code[shift];
    if sh.base_name()? != "v_lshlrev_b32" || sh.enc != Enc::Vop2 || sh.vdst() != bit { return None; }
    // Plain VOP2 has a VGPR-only source 1, so the required inline constant
    // one uses the SDWA scalar-source selector for source 1.
    let operands = match sh.ext {
        Ext::Sdwa(d) if bits(d, 8, 8) == 6 && bits(d, 16, 8) == 6 && bits(d, 24, 8) == 0x86 =>
            (OP_VGPR0 + bits(d, 0, 8) as u16, bits(sh.w0, 9, 8) as u16),
        _ => return None,
    };
    // The shift count is the first set bit; shift the constant one.
    if operands.0 != OP_VGPR0 + index || constant(sh, operands.1)? != 1 ||
        code[shift + 1..inner_back + 2].iter().any(|i| writes(i, bit)) ||
        code[def + 1..head].iter().any(|i| writes(i, index)) { return None; }
    let outer_back = (inner_back + 3..code.len()).find(|&j| code[j].branch_target() == Some(check.pc))?;
    if code[outer_back].base_name()? != "s_branch" || code[skip].branch_target()? <= code[outer_back].pc { return None; }
    // No other vector write to the mask may occur, even inside the inner
    // waterfall. Its only update is the XOR using the proved bit.
    if code[cmp..=outer_back].iter().enumerate().any(|(off, i)| {
        let name = i.base_name().unwrap_or("");
        (name.contains("movrel") && name != "v_movrels_b32") || name.contains("swap") ||
            (name == "v_movrels_b32" && !(head..inner_back).contains(&(cmp + off))) ||
            (cmp + off != inner_back + 2 && writes(i, mask_reg))
    }) { return None; }
    for (j, i) in code.iter().enumerate() {
        if let Some(target) = i.branch_target() {
            if target > and.pc && target <= code[outer_back].pc {
                if j <= init || j > outer_back || (target <= i.pc && j != inner_back && j != outer_back) ||
                    (j != inner_back && j != outer_back && target <= update.pc) { return None; }
            }
        }
    }
    // A pending memory response issued before the loop can arrive after
    // the first saved mask or vector definition. For this narrow proof,
    // admit only a retired scalar prefix and a prefix with no memory
    // writer of the three induction/index vector registers.
    let protected_scalar: Vec<_> = saved.iter().copied().chain([rem, code[head].vdst(), OP_M0, OP_EXEC_LO]).flat_map(|r| [r, r + 1]).collect();
    let async_scalar = |i: &Inst| i.enc == Enc::Smem && protected_scalar.iter().any(|&r| {
        if i.base_name().is_some_and(|n| n.starts_with("s_load") || n.starts_with("s_buffer_load")) {
            crate::wavemask::scalar_writes_of(i, true).contains(&r)
        } else {
            super::writes_sgpr(i, r)
        }
    });
    if code[init..=outer_back].iter().any(async_scalar) { return None; }
    if let Some(last) = (0..init).rev().find(|&j| async_scalar(&code[j])) {
        let waited = (last + 1..init).any(|j| {
            code[j].base_name() == Some("s_waitcnt") && bits(code[j].w0, 8, 6) == 0 &&
            !code.iter().enumerate().any(|(k, i)| i.branch_target().is_some_and(|pc|
                pc > code[j].pc && pc <= and.pc && (k < j || k >= init)))
        });
        if !waited { return None; }
    }
    if code[..=outer_back].iter().any(|i| matches!(i.enc, Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg) &&
        [mask_reg, index, bit].into_iter().any(|r| writes(i, r))) { return None; }
    if code.iter().enumerate().any(|(k, i)| k != inner_back && k != outer_back &&
        i.branch_target().is_some_and(|pc| pc <= i.pc)) { return None; }

    let writes_saved = |i: &Inst| {
        let explicit = crate::wavemask::scalar_writes_of(i, true);
        saved.iter().any(|&r| super::writes_sgpr(i, r) || super::writes_sgpr(i, r + 1) ||
            explicit.contains(&r) || explicit.contains(&(r + 1)))
    };
    if code[start + 1..=outer_back].iter().any(writes_saved) { return None; }
    // End of iteration: further narrowing or restoring this iteration's
    // saved mask is safe. No arbitrary EXEC write or branch around update
    // can reactivate a lane whose mask was never initialized.
    for i in &code[inner_back + 3..outer_back] {
        let name = i.base_name()?;
        if name.starts_with("v_cmpx_") { continue; }
        if name == "s_mov_b64" && i.sdst() == OP_EXEC_LO && saved.contains(&i.ssrc0()) { continue; }
        if super::writes_sgpr(i, OP_EXEC_LO) || super::writes_sgpr(i, OP_EXEC_LO + 1) ||
            name.contains("wrexec") || name.contains("saveexec") { return None; }
    }
    fit((0..32).filter(|&k| bit_mask & (1 << k) != 0))
}

/// Finite integer values of an active lane's VGPR in a straight-line region
/// with unchanged EXEC. Only operations whose integer semantics are explicit
/// here can supply a definition; every other writer stops the proof.
fn vector_values(code: &[Inst], start: usize, at: usize, operand: u16, depth: u32) -> Option<Vec<u32>> {
    use crate::{Enc, Ext, OP_VGPR0, bits};
    if operand < OP_VGPR0 || depth > MAX_DEPTH {
        return None;
    }
    let v = operand - OP_VGPR0;
    let k = (start..at).rev().find(|&j| crate::wavered::vgpr_rw(&code[j], v).1)?;
    let i = &code[k];
    let name = i.base_name()?;
    if i.vdst() != v || !matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) {
        return None;
    }
    let value = |op| constant(i, op).map(|c| vec![c]).or_else(|| vector_values(code, start, k, op, depth + 1));
    let source = |n| value(i.src(n));
    // The SDWA form admits only whole-dword integer selects with no
    // modifiers, as in the guest's ordinary index construction.
    if let Ext::Sdwa(x) = i.ext {
        if name != "v_cndmask_b32" || i.enc != Enc::Vop2 || bits(x, 8, 8) != 6 || bits(x, 16, 8) != 0x86 || bits(x, 24, 8) != 0x86 {
            return None;
        }
        return fit(value(bits(x, 0, 8) as u16)?.into_iter().chain(value(bits(i.w0, 9, 8) as u16)?));
    }
    if i.ext != Ext::None || i.enc == Enc::Vop3 && (bits(i.w0, 8, 8) != 0 || bits(i.w1, 27, 5) != 0) {
        return None;
    }
    match name {
        "v_mov_b32" => source(0),
        "v_cndmask_b32" => fit(source(0)?.into_iter().chain(source(1)?)),
        "v_or_b32" => combine(source(0)?, source(1)?, |a, b| a | b),
        "v_and_b32" => combine(source(0)?, source(1)?, |a, b| a & b),
        "v_ffbl_b32" => fit(source(0)?.into_iter().map(|x| if x == 0 { u32::MAX } else { x.trailing_zeros() })),
        "v_lshl_add_u32" => combine(combine(source(0)?, source(1)?, |a, b| a << (b & 31))?, source(2)?, u32::wrapping_add),
        _ => None,
    }
}

/// Diagnosis build: both forms in one program. `DS_NEW_REGS=1` takes the new one; otherwise the
/// register files become arrays where they did in 0.2.3.
pub fn new_regs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(test) || std::env::var("DS_NEW_REGS").ok().as_deref() == Some("1"))
}

/// Selects a program's relative reads may emit in all before its VGPRs become an array.
const MAX_SELECTS: [usize; 2] = [4096, 8192];

/// VGPRs the hardware may fill before a program starts: part of `read_candidates`, written or not.
const INITIAL: u32 = 32;

/// The most low zero bits of an M0 made use of: every read keeps candidates among the `INITIAL`
/// registers.
const MAX_ZEROS: u32 = 4;

/// What a program's relative reads can find (`read_candidates`).
#[derive(Default)]
pub struct Reads {
    /// The registers, ascending.
    pub regs: Vec<u32>,
    /// By the read's pc: the low bits its M0 always has clear (where any).
    pub zeros: HashMap<u32, u32>,
}

impl Reads {
    /// The registers a read at `pc` of `v[base + M0]` can find something in: with M0 a multiple of
    /// 4 (a loop's counter shifted, an array of four registers an entry) every fourth.
    pub fn at(&self, pc: u32, base: u32) -> Vec<u32> {
        let low = mask(self.zeros.get(&pc).copied().unwrap_or(0));
        self.regs.iter().copied().filter(|r| (r ^ base) & low == 0).collect()
    }
}

/// For a program whose relative addressing only reads VGPRs (`v_movrels_b32`), at offsets not
/// known (`m0_sets` gave none): the registers such a read can find something in, those some
/// instruction may write and the first ones. Each read then selects among them, and every register
/// stays a variable of its own; an array of the register file goes to scratch memory, all of it,
/// and with it each access to any register. None: too many selects, or relative writes, whose
/// targets no instruction names.
pub(crate) fn read_candidates(code: &[Inst]) -> Option<Reads> {
    let names: Vec<&str> = code.iter().map(|i| i.name().unwrap_or("")).collect();
    let sites: Vec<usize> = (0..code.len()).filter(|&k| names[k].contains("movrel")).collect();
    if sites.iter().any(|&k| names[k] != "v_movrels_b32") {
        return None;
    }
    let regs: Vec<u32> = (0..256).filter(|&v| v < INITIAL || code.iter().any(|i| super::may_write_vgpr(i, v as u16))).collect();
    // (Jumps to computed addresses could enter any block, as for `m0_sets`.)
    let known = !names.iter().any(|n| n.starts_with("s_setpc") || n.starts_with("s_swappc") || n.starts_with("s_call") || n.starts_with("s_cbranch_join"));
    let targets = jumps(code);
    let zeros: HashMap<u32, u32> = sites
        .iter()
        .filter(|_| known && new_regs())
        .map(|&k| (code[k].pc, low_zeros(code, &names, &targets, k, OP_M0, 0).min(MAX_ZEROS)))
        .filter(|&(_, z)| z != 0)
        .collect();
    let selects: usize = sites.iter().map(|&k| regs.len() >> zeros.get(&code[k].pc).copied().unwrap_or(0)).sum();
    (selects <= MAX_SELECTS[new_regs() as usize]).then_some(Reads { regs, zeros })
}

/// How many low bits of scalar register `reg` are clear just before `code[at]`, whatever its value:
/// by its one definition on the only way there (`pred`: no merge crossed), 0 where that says nothing.
fn low_zeros(code: &[Inst], names: &[&str], targets: &Jumps, at: usize, reg: u16, depth: u32) -> u32 {
    if depth > MAX_DEPTH {
        return 0;
    }
    let mut k = at;
    for _ in 0..MAX_SCAN {
        let Some(p) = pred(code, names, targets, k) else { return 0 };
        k = p;
        if !writes(&code[k], names[k], reg) {
            continue;
        }
        let ins = &code[k];
        // (A pair's second register, SCC-only results and the like: not looked into.)
        if ins.sdst() != reg {
            return 0;
        }
        let of = |op: u16| match constant(ins, op) {
            Some(c) => c.trailing_zeros(),
            None if op < 128 && op != crate::OP_NULL => low_zeros(code, names, targets, k, op, depth + 1),
            None => 0,
        };
        return match (ins.enc, names[k]) {
            (crate::Enc::Sop1, "s_mov_b32") => of(ins.ssrc0()),
            (crate::Enc::Sop2, "s_lshl_b32") => constant(ins, ins.ssrc1()).map_or(0, |n| (of(ins.ssrc0()) + (n & 31)).min(32)),
            (crate::Enc::Sop2, "s_mul_i32") => (of(ins.ssrc0()) + of(ins.ssrc1())).min(32),
            (crate::Enc::Sop2, "s_and_b32") => of(ins.ssrc0()).max(of(ins.ssrc1())),
            (crate::Enc::Sop2, "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_or_b32") => of(ins.ssrc0()).min(of(ins.ssrc1())),
            _ => 0,
        };
    }
    0
}

/// The branches to each target pc (their indices).
type Jumps = HashMap<u32, Vec<usize>>;

fn jumps(code: &[Inst]) -> Jumps {
    let mut m: Jumps = HashMap::new();
    for (k, i) in code.iter().enumerate() {
        if let Some(t) = i.branch_target() {
            m.entry(t).or_default().push(k);
        }
    }
    m
}

/// The instruction run just before `code[k]`: the one before it, or the branch to it, when
/// that is the block's only way in (a merge or a loop's head has two or more).
fn pred(code: &[Inst], names: &[&str], targets: &Jumps, k: usize) -> Option<usize> {
    // Entry may be reached directly from launch even when it has a backedge.
    if k == 0 {
        return None;
    }
    let jumps = targets.get(&code[k].pc).map_or(&[][..], |v| &v[..]);
    let fall = !matches!(names[k - 1], "s_branch" | "s_endpgm");
    match (jumps, fall) {
        ([], true) => Some(k - 1),
        ([j], false) => Some(*j),
        _ => None,
    }
}

/// The values scalar register `reg` can hold just before `code[at]`.
fn value_before(code: &[Inst], names: &[&str], targets: &Jumps, at: usize, reg: u16, depth: u32) -> Option<Vec<u32>> {
    if depth > MAX_DEPTH {
        return None;
    }
    let mut k = at;
    for _ in 0..MAX_SCAN {
        let Some(p) = pred(code, names, targets, k) else { break };
        k = p;
        if writes(&code[k], names[k], reg) {
            return def_values(code, names, targets, k, depth);
        }
    }
    counted(code, names, targets, at, reg)
}

#[cfg(test)]
thread_local! {
    /// Without `counted` (`relative_stores` compares).
    static NO_COUNTERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The values of `reg` just before `code[at]` where it counts a loop around `at`: set to a
/// constant before the loop, raised by a constant at one place in it, and compared with a constant
/// bound right after, the branch back taken below the bound:
///
/// ```text
///     s_mov_b32 r, first          (init)
///  L: ...                         (`at` is here; other jumps stay inside the loop or leave it)
///     s_add_i32 r, r, step        (add)
///     s_cmp_lt_i32 r, bound       (cmp)
///     s_cbranch_scc1 L            (back)
/// ```
///
/// So `reg` is `first` until the first addition, and later passed the comparison: below `bound`.
/// None where one of these does not hold.
fn counted(code: &[Inst], names: &[&str], targets: &Jumps, at: usize, reg: u16) -> Option<Vec<u32>> {
    #[cfg(test)]
    if NO_COUNTERS.with(|c| c.get()) {
        return None;
    }
    let init = (0..at).rev().find(|&k| writes(&code[k], names[k], reg))?;
    let add = (at..code.len()).find(|&k| writes(&code[k], names[k], reg))?;
    if names[init] != "s_mov_b32" || code[init].enc != crate::Enc::Sop1 || code[init].sdst() != reg {
        return None;
    }
    let first = constant(&code[init], code[init].ssrc0())?;
    if !matches!(names[add], "s_add_i32" | "s_add_u32") || code[add].enc != crate::Enc::Sop2 || code[add].sdst() != reg {
        return None;
    }
    let step = match (code[add].ssrc0(), code[add].ssrc1()) {
        (r, c) if r == reg => constant(&code[add], c)?,
        (c, r) if r == reg => constant(&code[add], c)?,
        _ => return None,
    };
    // The comparison and the branch on it, before anything else writes SCC or jumps.
    let cmp = (add + 1..code.len()).find(|&k| names[k].starts_with("s_cmp_") || names[k].starts_with("s_cbranch") || matches!(names[k], "s_branch" | "s_endpgm"))?;
    if !matches!(names[cmp], "s_cmp_lt_i32" | "s_cmp_lt_u32") || code[cmp].ssrc0() != reg {
        return None;
    }
    let bound = constant(&code[cmp], code[cmp].ssrc1())?;
    let back = cmp + 1;
    if names.get(back) != Some(&"s_cbranch_scc1") {
        return None;
    }
    let head = code.iter().position(|i| Some(i.pc) == code[back].branch_target())?;
    // (Small non-negative numbers: signed and unsigned comparisons agree, and no sum wraps.)
    if !(init < head && head <= at) || step == 0 || step > 0xFFFF || first >= bound || bound > 0xFFFF {
        return None;
    }
    // `init` and `add` are the only writes around the loop, and every way to `add` comes from
    // `init` or `back`: no jump from outside lands after `init`, none between `add` and `back`.
    if (add + 1..=back).any(|k| writes(&code[k], names[k], reg)) {
        return None;
    }
    let (from, to) = (code[init].pc, code[back].pc);
    for (&t, by) in targets {
        if t > from && t <= to && by.iter().any(|&j| j <= init || j > back) || t > code[add].pc && t <= to {
            return None;
        }
    }
    if step as usize * MAX_VALUES < (bound - first) as usize {
        return None;
    }
    fit((first..bound).step_by(step as usize))
}

/// Whether every loop of the program counts: on the way to each branch back a scalar goes up by a
/// constant that is compared, as less than, with a constant or a scalar the loop leaves alone, and
/// the comparison's result is read before the branch. A loop over a list is one (a particle
/// emitter's over its emitters); a walk along links in memory is not, and ends only if the links do.
/// (Not a proof that the comparison ends the loop: how its result does is not followed.) No loop
/// at all: true. A computed jump could lead anywhere: false.
pub fn loops_count(code: &[Inst]) -> bool {
    let names: Vec<&str> = code.iter().map(|i| i.base_name().unwrap_or("")).collect();
    if names.iter().any(|n| matches!(*n, "s_setpc_b64" | "s_swappc_b64")) {
        return false;
    }
    let targets: Vec<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    (0..code.len()).all(|back| match code[back].branch_target() {
        Some(t) if t <= code[back].pc => {
            let head = code.partition_point(|i| i.pc < t);
            // (Between the addition and the branch back no way in: each round adds.)
            let straight = targets.iter().filter(|&&t| t <= code[back].pc).max().map_or(0, |&t| code.partition_point(|i| i.pc < t));
            (head..back).any(|add| add >= straight && goes_up(code, &names, head, add, back))
        }
        _ => true,
    })
}

/// Whether `code[add]` counts for the loop `head..=back` (`loops_count`).
fn goes_up(code: &[Inst], names: &[&str], head: usize, add: usize, back: usize) -> bool {
    let i = &code[add];
    if !matches!(names[add], "s_add_i32" | "s_add_u32") || i.enc != crate::Enc::Sop2 {
        return false;
    }
    let reg = i.sdst();
    let step = match (i.ssrc0(), i.ssrc1()) {
        (r, c) | (c, r) if r == reg => constant(i, c),
        _ => None,
    };
    if !step.is_some_and(|s| (1..=0xFFFF).contains(&s)) || reg > 105 || (head..=back).any(|k| k != add && writes(&code[k], names[k], reg)) {
        return false;
    }
    let Some(cmp) = (add + 1..back).find(|&k| code[k].enc == crate::Enc::Sopc) else { return false };
    let c = &code[cmp];
    let bound = c.ssrc1();
    let still = bound <= 105 && !(head..=back).any(|k| writes(&code[k], names[k], bound)) || constant(c, bound).is_some();
    let read = (cmp + 1..=back).find(|&k| names[k].starts_with("s_cselect") || names[k].starts_with("s_cbranch_scc") || crate::uniform::writes_scc(&code[k]));
    matches!(names[cmp], "s_cmp_lt_i32" | "s_cmp_lt_u32") && c.ssrc0() == reg && still && read.is_some_and(|k| names[k].starts_with("s_cselect") || names[k].starts_with("s_cbranch"))
}

/// Whether `ins` writes scalar register `reg`: a scalar memory load its own dwords (the shared
/// `writes_sgpr` takes 16 for any), else as `writes_sgpr` says.
fn writes(ins: &Inst, name: &str, reg: u16) -> bool {
    if ins.enc == crate::Enc::Smem {
        if name.contains("store") || name.contains("dcache") || name.contains("_inv") {
            return false;
        }
        if !name.contains("load") {
            return super::writes_sgpr(ins, reg);
        }
        let n = match name.rsplit_once("dwordx") {
            Some((_, k)) => k.parse::<u16>().unwrap_or(16),
            None if name.ends_with("dword") => 1,
            None => 16,
        };
        let d = ins.sdst();
        return d <= reg && reg < d + n;
    }
    super::writes_sgpr(ins, reg)
}

/// The values the scalar result of `code[k]` (a 32-bit SOP1/SOP2/SOPK) takes.
fn def_values(code: &[Inst], names: &[&str], targets: &Jumps, k: usize, depth: u32) -> Option<Vec<u32>> {
    let ins = &code[k];
    let n = names[k];
    let src = |op: u16| operand(code, names, targets, k, op, depth + 1);
    match ins.enc {
        crate::Enc::Sopk if n == "s_movk_i32" => Some(vec![ins.simm16() as i16 as i32 as u32]),
        crate::Enc::Sop1 if n == "s_mov_b32" => src(ins.ssrc0()),
        crate::Enc::Sop2 => {
            let (a, b) = (ins.ssrc0(), ins.ssrc1());
            match n {
                // A field or mask bounds the result even of an unknown source.
                "s_bfe_u32" => {
                    let c = constant(ins, b)?;
                    let (off, width) = (c & 31, (c >> 16) & 0x7F);
                    match src(a) {
                        Some(v) => fit(v.iter().map(|&x| if width == 0 { 0 } else { (x >> off) & mask(width) })),
                        None if width <= 4 => fit(0..1u32 << width),
                        None => None,
                    }
                }
                "s_and_b32" => {
                    let (x, c) = match (constant(ins, a), constant(ins, b)) {
                        (Some(c), _) => (b, c),
                        (_, Some(c)) => (a, c),
                        _ => return combine(src(a)?, src(b)?, |x, y| x & y),
                    };
                    match src(x) {
                        Some(v) => fit(v.iter().map(|&y| y & c)),
                        None if c.count_ones() <= 4 => fit((0..1u32 << c.count_ones()).map(|i| deposit(i, c))),
                        None => None,
                    }
                }
                "s_mul_i32" => combine(src(a)?, src(b)?, |x, y| x.wrapping_mul(y)),
                "s_add_u32" | "s_add_i32" => combine(src(a)?, src(b)?, |x, y| x.wrapping_add(y)),
                "s_sub_u32" | "s_sub_i32" => combine(src(a)?, src(b)?, |x, y| x.wrapping_sub(y)),
                "s_lshl_b32" => combine(src(a)?, src(b)?, |x, y| x << (y & 31)),
                "s_lshr_b32" => combine(src(a)?, src(b)?, |x, y| x >> (y & 31)),
                "s_or_b32" => combine(src(a)?, src(b)?, |x, y| x | y),
                "s_min_u32" => combine(src(a)?, src(b)?, |x, y| x.min(y)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// An operand's values: an inline constant, the literal or a scalar register's definition.
fn operand(code: &[Inst], names: &[&str], targets: &Jumps, k: usize, op: u16, depth: u32) -> Option<Vec<u32>> {
    match constant(&code[k], op) {
        Some(c) => Some(vec![c]),
        None if op < 128 && op != crate::OP_NULL => value_before(code, names, targets, k, op, depth),
        None => None,
    }
}

/// An integer inline constant or the literal.
fn constant(ins: &Inst, op: u16) -> Option<u32> {
    match op {
        128..=192 => Some((op - 128) as u32),
        193..=208 => Some((-((op - 192) as i32)) as u32),
        255 => ins.lit,
        _ => None,
    }
}

fn mask(width: u32) -> u32 {
    if width >= 32 { u32::MAX } else { (1 << width) - 1 }
}

/// `i`'s bits placed at the set bits of `m`, lowest first.
fn deposit(i: u32, m: u32) -> u32 {
    let (mut out, mut j, mut m) = (0, 0, m);
    while m != 0 {
        let low = m & m.wrapping_neg();
        if i >> j & 1 != 0 {
            out |= low;
        }
        m &= m - 1;
        j += 1;
    }
    out
}

fn combine(a: Vec<u32>, b: Vec<u32>, f: impl Fn(u32, u32) -> u32) -> Option<Vec<u32>> {
    if a.len() * b.len() > MAX_VALUES * MAX_VALUES {
        return None;
    }
    fit(a.iter().flat_map(|&x| b.iter().map(move |&y| (x, y))).map(|(x, y)| f(x, y)).collect::<Vec<_>>())
}

fn fit(v: impl IntoIterator<Item = u32>) -> Option<Vec<u32>> {
    let mut out: Vec<u32> = v.into_iter().collect();
    out.sort_unstable();
    out.dedup();
    (out.len() <= MAX_VALUES).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `loops_count`: a loop over a list of emitters, its counter below a count it does not touch;
    /// then the same with each part of that taken away.
    #[test]
    fn a_loop_counts_only_with_its_step_its_bound_and_no_way_around_them() {
        let emitters = [
            0xBE9F_0380, // s_mov_b32 s31, 0
            0xBF80_0000, // s_nop 0 (the loop's start)
            0x811F_811F, // s_add_i32 s31, s31, 1
            0xBF0A_1E1F, // s_cmp_lt_u32 s31, s30
            0x856A_807E, // s_cselect_b32 vcc_lo, exec_lo, 0
            0xBF82_FFFB, // s_branch (the loop's start)
            0xBF81_0000, // s_endpgm
        ];
        let counts = |words: &[u32]| loops_count(&crate::decode_program(words).unwrap());
        assert!(counts(&emitters));
        for (at, word) in [
            (1, 0xBE9E_0302), // The bound is written in the loop (s_mov_b32 s30, s2).
            (1, 0xBE9F_0302), // The counter is.
            (1, 0xBF84_0001), // A jump past the addition (s_cbranch_scc0).
            (2, 0x811F_C11F), // Down, not up.
            (2, 0x811F_031F), // By what a register holds.
            (3, 0xBF06_1E1F), // Compared as equal: it can step over the bound.
            (4, 0xBF80_0000), // Nothing reads the comparison.
        ] {
            let mut w = emitters;
            w[at] = word;
            assert!(!counts(&w), "word {at} as {word:#x}");
        }
        assert!(counts(&[0xBF84_0001, 0xBF80_0000, 0xBF81_0000]), "forward only");
        assert!(!counts(&[0xBE80_2000, 0xBF81_0000]), "s_setpc_b64 s[0:1]");
    }

    #[test]
    fn waterfall_first_set_bit_of_draining_mask() {
        // Independently assembled wave64: clamp the mask, narrow EXEC to
        // nonzero lanes, choose its first bit, waterfall, and clear that bit.
        let words = [
            0x362020ff, 0x000000ff, 0x7daa2080, 0xbf880015, 0x7e227510,
            0xbeea047e, 0xbe90047e, 0xbe92047e, 0x342502f9, 0x86060611,
            0x7e280511, 0x7da42214, 0xbefc0314, 0xbf8c3f70, 0x7e268700,
            0x8a927e12, 0xbefe0412, 0xbf85fff8, 0xbefe0410, 0x3a202510,
            0x7da22681, 0xbf880001, 0x381a250d, 0xbefe046a, 0xbf82ffe9,
            0xbf810000,
        ];
        let code = crate::decode_words(&words).unwrap();
        let sets = m0_sets_native(&code, Some(64)).unwrap();
        assert_eq!(sets[&(14 * 4)], (0..8).collect::<Vec<_>>());
        for (at, word) in [
            (2, 0x7da82080), // Compare no longer proves nonzero.
            (9, 0x86060610), // Shift uses the mask, not the bounded index.
            (19, 0x38202510), // OR rather than the proved mask toggle.
            (22, 0x7e26cb10), // Dual VGPR writer swaps the mask in SRC0.
            (23, 0xbefe040e), // Restore an unrelated wider EXEC.
            (24, 0xbf82ffeb), // Outer edge skips the nonzero compare.
        ] {
            let mut changed = words;
            changed[at] = word;
            let code = crate::decode_words(&changed).unwrap();
            assert!(m0_sets_native(&code, Some(64)).is_none(), "unsafe loop at {at}");
        }
        let mut changed = words;
        // A scalar time read overwrites a saved EXEC pair before its restore.
        changed[20] = 0xf4900400;
        changed[21] = 0;
        changed[23] = 0xbefe0410;
        let code = crate::decode_words(&changed).unwrap();
        assert!(m0_sets_native(&code, Some(64)).is_none());
        // The same time read into an unrelated scalar pair is safe.
        changed[20] = 0xf4900800;
        let code = crate::decode_words(&changed).unwrap();
        assert!(m0_sets_native(&code, Some(64)).is_some());
        // A vector comparison explicitly writing the saved scalar pair is
        // also a clobber, even though it does not write EXEC itself.
        changed[20] = 0xd4c20010;
        changed[21] = 0x00022680;
        let code = crate::decode_words(&changed).unwrap();
        assert!(m0_sets_native(&code, Some(64)).is_none());

        // A time read issued before the initial clamp can arrive after the
        // saved mask assignment unless a full LGKM wait retires it.
        let mut pending = vec![0xf4900400, 0];
        pending.extend(words);
        let code = crate::decode_words(&pending).unwrap();
        assert!(m0_sets_native(&code, Some(64)).is_none());
        pending.insert(2, 0xbf8cc07f);
        let code = crate::decode_words(&pending).unwrap();
        assert!(m0_sets_native(&code, Some(64)).is_some());
    }

    /// s_mov_b32 s12, 0 ; L: v_mov_b32 v9, 0 ; s_mov_b32 m0, s12 ; v_movrels_b32 v18, v0 ;
    /// v_movreld_b32 v0, v18 ; s_add_i32 s12, s12, 1 ; s_cmp_lt_i32 s12, 2 ; s_cbranch_scc1 L ; s_endpgm
    const COUNTED: [u32; 9] = [0xbe8c0380, 0x7e120280, 0xbefc030c, 0x7e248700, 0x7e008512, 0x810c810c, 0xbf04820c, 0xbf85fff9, 0xbf810000];

    #[test]
    fn a_loop_counter_has_the_values_of_its_loop() {
        let code = crate::decode_words(&COUNTED).unwrap();
        let sets = m0_sets(&code).unwrap();
        assert_eq!(sets, HashMap::from([(12, vec![0, 1]), (16, vec![0, 1])]));
        let with = |at: usize, w: u32| {
            let mut c = COUNTED;
            c[at] = w;
            m0_sets(&crate::decode_words(&c).unwrap())
        };
        // Other starts, steps and bounds: exactly the values the index can take, both ends.
        assert_eq!(with(0, 0xbe8c0381).unwrap()[&12], [1]);
        assert_eq!(with(6, 0xbf04840c).unwrap()[&12], [0, 1, 2, 3]);
        assert_eq!(with(5, 0x810c830c).unwrap()[&12], [0]);
        assert_eq!(with(6, 0xbf0a840c).unwrap()[&12], [0, 1, 2, 3]);
        // The branch back lands on the first setting: it is set again every time.
        assert_eq!(with(7, 0xbf85fff8).unwrap()[&12], [0]);
        for (at, w) in [
            (0, 0xbe8c0301),  // It starts at a register's value.
            (0, 0xbe8c0382),  // It starts at the bound.
            (0, 0xbe8d0380),  // It is not set before the loop.
            (1, 0xbe8c0301),  // The loop sets it too.
            (5, 0x810c010c),  // The step is a register's value.
            (5, 0x818c810c),  // It counts down.
            (6, 0xbf05820c),  // The loop goes on at the bound and past it (s_cmp_le_i32).
            (6, 0xbf04010c),  // The bound is a register's value.
            (6, 0xbf04820d),  // Another register is compared.
            (7, 0xbf84fff9),  // The branch back is taken past the bound (scc0).
        ] {
            assert!(with(at, w).is_none(), "word {at} as {w:#x}");
        }
    }

    #[test]
    fn a_loop_entered_from_elsewhere_has_no_counter() {
        // s_cbranch_scc0 into the loop, past the counter's setting; the same branch to the setting.
        let mut c = vec![0xbf840001];
        c.extend(COUNTED);
        assert!(m0_sets(&crate::decode_words(&c).unwrap()).is_none());
        c[0] = 0xbf840000;
        assert!(m0_sets(&crate::decode_words(&c).unwrap()).is_some());
        // A jump inside the loop past the comparison: the counter is not checked every time.
        let mut c = COUNTED.to_vec();
        c.insert(6, 0xbf840001);
        c[8] = 0xbf85fff8;
        assert!(m0_sets(&crate::decode_words(&c).unwrap()).is_none());
    }

    #[test]
    fn deposits_bits_at_the_mask() {
        assert_eq!(deposit(0b11, 0b1010), 0b1010);
        assert_eq!(deposit(0b01, 0b1010), 0b0010);
        assert_eq!(deposit(0b10, 0b1010), 0b1000);
    }

    #[test]
    fn fits_at_most_the_cap() {
        assert_eq!(fit([3, 1, 3]), Some(vec![1, 3]));
        assert!(fit(0..MAX_VALUES as u32 + 1).is_none());
    }
}

#[cfg(test)]
mod probe {
    /// `RDNA_RELATIVE_STORES=<shader-specs.code>[:...] cargo test -p rdna relative_stores -- --ignored --nocapture`:
    /// every program with relative moves in stores of learned programs, with the values of its indices.
    #[test]
    #[ignore]
    fn relative_stores() {
        let mut seen = std::collections::HashSet::new();
        for path in std::env::var("RDNA_RELATIVE_STORES").expect("RDNA_RELATIVE_STORES").split(':') {
            let b = std::fs::read(path).unwrap();
            let (mut i, mut all, mut relative, mut sets, mut counters, mut reads) = (0, 0, 0, 0, 0, 0);
            while i + 12 <= b.len() {
                let h = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                let n = u32::from_le_bytes(b[i + 8..i + 12].try_into().unwrap()) as usize;
                i += 12;
                let code: Vec<u32> = b[i..i + 4 * n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                i += 4 * n;
                all += 1;
                let insts = crate::decode_program(&code).unwrap();
                if !insts.iter().any(|i| i.name().is_some_and(|n| n.contains("movrel"))) {
                    continue;
                }
                relative += 1;
                super::NO_COUNTERS.with(|c| c.set(true));
                let before = super::m0_sets(&insts);
                super::NO_COUNTERS.with(|c| c.set(false));
                let now = super::m0_sets(&insts);
                if let Some(b) = &before {
                    assert_eq!(Some(b), now.as_ref(), "{h:#x}: a known set changed");
                }
                sets += before.is_some() as usize;
                counters += (now.is_some() && before.is_none()) as usize;
                reads += (now.is_none() && super::read_candidates(&insts).is_some()) as usize;
                if now.is_some() && before.is_none() && seen.insert(h) {
                    println!("  {h:016x} {} instructions: {:?}", insts.len(), now.unwrap());
                }
            }
            println!("{path}: {all} programs, {relative} with relative moves: {sets} known before, {counters} now by a loop's counter, {reads} reads among candidates, {} stay arrays", relative - sets - counters - reads);
        }
    }

    /// `RDNA_RELATIVE_BIN=<program .bin> cargo test -p rdna relative_probe -- --ignored --nocapture`:
    /// the M0 sets found in a captured program (diagnosis).
    #[test]
    #[ignore]
    fn relative_probe() {
        let path = std::env::var("RDNA_RELATIVE_BIN").expect("RDNA_RELATIVE_BIN");
        let bytes = std::fs::read(path).unwrap();
        let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let insts = crate::decode_program(&code).expect("decode");
        println!("sets: {:?}", super::m0_sets(&insts));
        let names: Vec<&str> = insts.iter().map(|i| i.name().unwrap_or("")).collect();
        let targets = super::jumps(&insts);
        for (k, n) in names.iter().enumerate() {
            if super::is_vmovrel(n) {
                println!("{:#x} {n}: {:?}", insts[k].pc, super::value_before(&insts, &names, &targets, k, crate::OP_M0, 0));
            }
        }
    }
}
