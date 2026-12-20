//! Relative VGPR addressing (`v_movrels_b32` and its kin) with an index of few known values.
//!
//! A program with relative addressing had its whole register files made arrays indexed at run
//! time: the driver keeps such an array in scratch memory, so every register access of the
//! program became a memory access (Astro Bot's title-screen particle pixel programs 0x500011a00
//! and 0x500006e00: 32 KiB of scratch a wave, ~450 memory instructions against 7 samples, ~1.7 ms
//! a draw at 2432x1368). Their M0 is computed just before from a bit field, `m0 = (s >> 12 & 7)
//! * 5`: eight values. Where every relative access's M0 has a small known set of values, the
//! registers stay variables of their own and each access selects among its candidates
//! (`m0_sets`).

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
    let values = vector_values(code, start + 1, k, index, 0)?;
    Some((sites, values))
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

/// Selects a program's relative reads may emit in all before its register files become arrays.
const MAX_SELECTS: usize = 4096;

/// VGPRs the hardware may fill before a program starts: part of `read_candidates`, written or not.
const INITIAL: u32 = 32;

/// For a program whose relative addressing only reads VGPRs (`v_movrels_b32`), at offsets not
/// known (`m0_sets` gave none): the registers such a read can find something in, those some
/// instruction may write and the first ones. Each read then selects among them, and every register
/// stays a variable of its own; an array of the register file goes to scratch memory, all of it,
/// and with it each access to any register. None: too many selects, or relative writes, whose
/// targets no instruction names.
pub(crate) fn read_candidates(code: &[Inst]) -> Option<Vec<u32>> {
    let relative = |n: &str| n.contains("movrel");
    let mut sites = 0;
    for n in code.iter().filter_map(|i| i.name()).filter(|n| relative(n)) {
        if n != "v_movrels_b32" {
            return None;
        }
        sites += 1;
    }
    let regs: Vec<u32> = (0..256).filter(|&v| v < INITIAL || code.iter().any(|i| super::may_write_vgpr(i, v as u16))).collect();
    (sites * regs.len() <= MAX_SELECTS).then_some(regs)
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
        k = pred(code, names, targets, k)?;
        if writes(&code[k], names[k], reg) {
            return def_values(code, names, targets, k, depth);
        }
    }
    None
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
