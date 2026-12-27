//! Uniform control flow analysis for the wave-of-one translation model.
//!
//! In the translated code every invocation (lane) takes scalar branches on its
//! own copy of the scalar state. Branches on values that are the same for all
//! lanes of a workgroup (user data, scalar loads, constants, the workgroup id)
//! keep the invocations together; branches on lane masks (EXEC, VCC, compare
//! results) or on SCC derived from them can split them. A block is *uniform*
//! when every invocation of the workgroup executes it the same number of times
//! (it is not control dependent on a divergent branch), so workgroup barriers
//! may be placed there.
//!
//! v_readlane / v_readfirstlane results are treated as uniform (they are on
//! hardware, and the translator makes v_readlane exact in uniform blocks).

use crate::{Enc, Inst};
use crate::{HashMap, HashSet};

/// Basic blocks of a program: per instruction its block, and per block
/// whether it is uniform.
pub struct Uniformity {
    pub block_of: HashMap<u32, usize>,
    pub uniform: Vec<bool>,
    /// Conditional branches whose condition depends on lane state.
    pub divergent_branches: HashSet<u32>,
}

impl Uniformity {
    /// Whether the instruction at `pc` runs in a uniform block.
    pub fn is_uniform(&self, pc: u32) -> bool {
        self.block_of.get(&pc).is_some_and(|&b| self.uniform[b])
    }

    /// Every block uniform: the translation decides lane-dependent branches
    /// for the whole workgroup (lockstep execution of a single-wave group).
    pub fn set_lockstep(&mut self) {
        self.uniform.iter_mut().for_each(|u| *u = true);
    }
}

const SCC: usize = 128;
const VCC: usize = crate::OP_VCC_LO as usize;
const EXEC: usize = crate::OP_EXEC_LO as usize;

/// Lane dependence of SGPRs 0..127 and SCC (index 128).
pub(crate) type Dep = [bool; 129];

pub(crate) fn dep_of(st: &Dep, op: u16, wide: bool) -> bool {
    match op {
        0..=127 => st[op as usize] || (wide && op < 127 && st[op as usize + 1]),
        crate::OP_SCC => st[SCC],
        crate::OP_VCCZ => st[VCC] || st[VCC + 1],
        crate::OP_EXECZ => st[EXEC] || st[EXEC + 1],
        _ => false,
    }
}

fn set(st: &mut Dep, r: u16, v: bool, wide: bool) {
    if (r as usize) < 128 && r != crate::OP_NULL {
        st[r as usize] = v;
        if wide && r < 127 {
            st[r as usize + 1] = v;
        }
    }
}

/// Whether a scalar instruction writes SCC.
pub fn writes_scc(ins: &Inst) -> bool {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sopc => true,
        Enc::Sop1 | Enc::Sop2 => !keeps_scc(name),
        Enc::Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        _ => false,
    }
}

/// Scalar ops that do not write SCC.
pub(crate) fn keeps_scc(name: &str) -> bool {
    name.starts_with("s_mov")
        || name.starts_with("s_cmov")
        || name.starts_with("s_cselect")
        || name.starts_with("s_mul")
        || name.starts_with("s_bfm")
        || name.starts_with("s_pack")
        || name.starts_with("s_brev")
        || name.starts_with("s_getpc")
        || name.starts_with("s_sext")
        || name.starts_with("s_bitset")
        || name.starts_with("s_movrel")
        || name.starts_with("s_ff")
        || name.starts_with("s_flbit")
        || name.starts_with("s_bitreplicate")
}

pub(crate) fn step(st: &mut Dep, ins: &Inst) {
    let name = ins.base_name().unwrap_or("");
    let wide_name = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
    match ins.enc {
        Enc::Sop1 => {
            let d = ins.sdst();
            let s = dep_of(st, ins.ssrc0(), wide_name);
            if name.contains("saveexec") || name.contains("wrexec") {
                let old = st[EXEC] || st[EXEC + 1];
                let new = old || s;
                set(st, d, if name.contains("wrexec") { new } else { old }, wide_name);
                st[EXEC] = new;
                st[EXEC + 1] = new;
                st[SCC] = new;
                return;
            }
            let v = s || (name.starts_with("s_cmov") && st[SCC]);
            let wide_dst = wide_name && !name.starts_with("s_bcnt") && !name.starts_with("s_ff") && !name.starts_with("s_flbit");
            set(st, d, v, wide_dst || name == "s_getpc_b64" || name == "s_bitreplicate_b64_b32");
            if !keeps_scc(name) {
                st[SCC] = s;
            }
        }
        Enc::Sop2 => {
            let d = ins.sdst();
            let shift = name.contains("lsh") || name.contains("ashr") || name.contains("bfe_") || name.starts_with("s_bfm");
            let a = dep_of(st, ins.ssrc0(), wide_name && !name.starts_with("s_bfm"));
            let b = dep_of(st, ins.ssrc1(), wide_name && !shift);
            let carry = name.starts_with("s_cselect") || name == "s_addc_u32" || name == "s_subb_u32";
            let v = a || b || (carry && st[SCC]);
            set(st, d, v, wide_name);
            if !keeps_scc(name) {
                st[SCC] = v;
            }
        }
        Enc::Sopc => {
            let wide = name.ends_with("_u64") || name.ends_with("_b64");
            st[SCC] = dep_of(st, ins.ssrc0(), wide) || dep_of(st, ins.ssrc1(), false);
        }
        Enc::Sopk => {
            let d = ins.sdst();
            match name {
                "s_movk_i32" | "s_getreg_b32" => set(st, d, false, false),
                "s_cmovk_i32" => {
                    let v = st[SCC] || dep_of(st, d, false);
                    set(st, d, v, false);
                }
                n if n.starts_with("s_cmpk_") || n == "s_addk_i32" => st[SCC] = dep_of(st, d, false),
                _ => {}
            }
        }
        Enc::Smem => {
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
                let n = [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map(|x| x.1).unwrap_or(1);
                let v = dep_of(st, ins.smem_sbase(), true) || (ins.smem_soffset() != crate::OP_NULL && dep_of(st, ins.smem_soffset(), false));
                for k in 0..n {
                    set(st, ins.sdst() + k, v, false);
                }
            } else if name.starts_with("s_memtime") || name.starts_with("s_memrealtime") {
                set(st, ins.sdst(), false, true);
            }
        }
        Enc::Vopc => {
            if name.starts_with("v_cmpx_") {
                st[EXEC] = true;
                st[EXEC + 1] = true;
            } else {
                set(st, ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO), true, true);
            }
        }
        Enc::Vop2 => {
            // Carry forms write VCC.
            if name.contains("_co_") {
                set(st, crate::OP_VCC_LO, true, true);
            }
        }
        Enc::Vop1 => {
            if name == "v_readfirstlane_b32" {
                set(st, ins.vdst(), false, false);
            }
        }
        Enc::Vop3 => {
            if crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                if name.starts_with("v_cmpx_") {
                    st[EXEC] = true;
                    st[EXEC + 1] = true;
                } else {
                    set(st, ins.vdst(), true, true);
                }
            } else if ins.is_vop3b() {
                set(st, ins.vop3_sdst(), true, true);
            } else if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                set(st, ins.vdst(), false, false);
            }
        }
        _ => {}
    }
}

/// The VGPRs that hold one value in every lane of the workgroup, while EXEC has every lane on:
/// a buffer load with neither index nor offset VGPR (an element count read into a VGPR), moves
/// and 32-bit arithmetic of such values and uniform scalars. Compares of them give every lane
/// the same bit, so branches on the result keep the workgroup together.
#[derive(Clone, PartialEq)]
struct Lanes {
    /// EXEC is known to have every lane on.
    full: bool,
    same: [bool; 256],
}

impl Lanes {
    /// What holds on both paths into a block.
    fn join(&mut self, o: &Lanes) -> bool {
        let before = self.clone();
        self.full &= o.full;
        self.same.iter_mut().zip(&o.same).for_each(|(a, b)| *a &= b);
        *self != before
    }

    fn same_src(&self, st: &Dep, op: u16) -> bool {
        if op >= crate::OP_VGPR0 { self.same[(op - crate::OP_VGPR0) as usize & 255] } else { !dep_of(st, op, false) }
    }

    /// The instruction's effect, with the scalar state `st` before it; a compare whose mask is
    /// the same bit in every lane returns the SGPR the mask goes to.
    fn step(&mut self, st: &Dep, ins: &Inst) -> Option<u16> {
        let name = ins.base_name().unwrap_or("");
        let plain = matches!(ins.ext, crate::Ext::None | crate::Ext::Sdwa(_));
        // (SDWA: source 0 is in the extension, which says of both whether they are SGPRs.)
        let src = |k: usize| match ins.ext {
            crate::Ext::Sdwa(d) => {
                let r = if k == 0 { crate::bits(d, 0, 8) } else { crate::bits(ins.w0, 9, 8) } as u16;
                if crate::bits(d, 23 + 8 * k as u32, 1) != 0 { r } else { crate::OP_VGPR0 + r }
            }
            _ => ins.src(k),
        };
        let srcs = |n: usize| (0..n).all(|k| self.same_src(st, src(k)));
        let compare = ins.enc == Enc::Vopc || ins.enc == Enc::Vop3 && crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc;
        if compare {
            if name.starts_with("v_cmpx_") {
                self.full = false;
            } else if self.full && plain && !name.contains("64") && srcs(2) {
                return Some(if ins.enc == Enc::Vopc { ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO) } else { ins.vdst() });
            }
            return None;
        }
        match ins.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
                let d = ins.sdst();
                if name.contains("saveexec") || name.contains("wrexec") || d == crate::OP_EXEC_LO || d == crate::OP_EXEC_LO + 1 {
                    // (-1: every lane, whatever was on.)
                    self.full = matches!(name, "s_mov_b64" | "s_mov_b32") && d == crate::OP_EXEC_LO && ins.ssrc0() == MINUS_ONE && (name == "s_mov_b64" || self.full);
                }
                return None;
            }
            Enc::Sopc | Enc::Sopp | Enc::Smem => return None,
            _ => {}
        }
        // (Writes of registers the encoding does not name.)
        if name.contains("movrel") || name.contains("swap") {
            self.same = [false; 256];
            return None;
        }
        let same = self.full
            && match (ins.enc, name) {
                (Enc::Mubuf, n) if n.starts_with("buffer_load_dword") => {
                    let d = ins.buf_srsrc();
                    !ins.buf_idxen() && !ins.buf_offen() && !ins.glc() && (0..4).all(|k| !dep_of(st, d + k, false)) && !dep_of(st, ins.buf_soffset(), false)
                }
                (_, "v_mov_b32") => plain && srcs(1),
                (Enc::Vop2 | Enc::Vop3, "v_add_u32" | "v_sub_u32" | "v_subrev_u32" | "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_min_u32" | "v_max_u32") => plain && srcs(2),
                _ => false,
            };
        // (Memory instructions may write a fifth register: the residency word.)
        let reach = if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp) { 0 } else { 5 };
        let first = ins.vdst();
        let defs = crate::translate::vgpr_defs(ins).map_or(first..first, |(d, _)| d);
        for v in first..defs.end.max(first + reach).min(256) {
            self.same[v as usize] = same && defs.contains(&v);
        }
        None
    }
}

/// The inline constant -1 as a scalar source.
const MINUS_ONE: u16 = 193;

/// An instruction's effect on the scalar state and the lanes' registers.
fn step_both(st: &mut Dep, lanes: &mut Lanes, ins: &Inst) {
    let mask = lanes.step(st, ins);
    step(st, ins);
    if let Some(d) = mask {
        set(st, d, false, true);
    }
}

/// Whether a block-ending conditional branch depends on lane state.
fn branch_divergent(st: &Dep, ins: &Inst) -> bool {
    match ins.name().unwrap_or("") {
        "s_cbranch_execz" | "s_cbranch_execnz" => st[EXEC] || st[EXEC + 1],
        "s_cbranch_vccz" | "s_cbranch_vccnz" => st[VCC] || st[VCC + 1],
        "s_cbranch_scc0" | "s_cbranch_scc1" => st[SCC],
        _ => false,
    }
}

/// Basic blocks of a program and their successors (block `exit()` is the
/// virtual exit).
pub(crate) struct Cfg {
    /// Index of each block's first instruction.
    pub starts: Vec<usize>,
    pub succ: Vec<Vec<usize>>,
    n: usize,
}

impl Cfg {
    pub fn new(code: &[Inst]) -> Cfg {
        let n = code.len();
        if n == 0 {
            return Cfg { starts: Vec::new(), succ: Vec::new(), n };
        }
        let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, ins)| (ins.pc, i)).collect();
        let mut starts = std::collections::BTreeSet::new();
        starts.insert(0usize);
        for (i, ins) in code.iter().enumerate() {
            if let Some(t) = ins.branch_target() {
                if let Some(&j) = index.get(&t) {
                    starts.insert(j);
                }
                if i + 1 < n {
                    starts.insert(i + 1);
                }
            }
            if ins.is_endpgm() && i + 1 < n {
                starts.insert(i + 1);
            }
        }
        // Calls, returns and computed jumps (`crate::pcflow`).
        let flow = crate::pcflow::PcFlow::of(code);
        if let Some(f) = &flow {
            starts.extend(f.starts.iter().filter_map(|pc| index.get(pc).copied()));
        }
        let starts: Vec<usize> = starts.into_iter().collect();
        let nb = starts.len();
        let at: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
        let end = |b: usize| starts.get(b + 1).copied().unwrap_or(n);
        let exit = nb;
        let succ: Vec<Vec<usize>> = (0..nb)
            .map(|b| {
                let e = end(b);
                let last = &code[e - 1];
                if last.is_endpgm() {
                    return vec![exit];
                }
                let mut v = Vec::new();
                if let Some(ts) = flow.as_ref().and_then(|f| f.successors(last, code.get(e).map(|i| i.pc))) {
                    v.extend(ts.iter().map(|t| index.get(t).and_then(|j| at.get(j)).copied().unwrap_or(exit)));
                    if v.is_empty() {
                        v.push(exit);
                    }
                    v.sort_unstable();
                    v.dedup();
                    return v;
                }
                match last.branch_target() {
                    Some(t) => {
                        v.push(index.get(&t).map(|j| at[j]).unwrap_or(exit));
                        if last.name() != Some("s_branch") {
                            v.push(if e < n { at[&e] } else { exit });
                        }
                    }
                    None => v.push(if e < n { b + 1 } else { exit }),
                }
                v.dedup();
                v
            })
            .collect();
        Cfg { starts, succ, n }
    }

    /// One past the last instruction of block `b`.
    pub fn end(&self, b: usize) -> usize {
        self.starts.get(b + 1).copied().unwrap_or(self.n)
    }

    pub fn exit(&self) -> usize {
        self.starts.len()
    }
}

pub fn analyze(code: &[Inst]) -> Uniformity {
    analyze_with(code, &[], false)
}

/// [`analyze`] with SGPRs `lane_sgprs` lane dependent at entry: inputs that differ between
/// the waves of a workgroup (an NGG subgroup's merged wave info, `Spec::ngg_mesh`), so branches
/// on them split the workgroup even though each wave takes them together. `full`: the program
/// starts with every lane of the workgroup on (a compute program's whole workgroups).
pub fn analyze_with(code: &[Inst], lane_sgprs: &[u16], full: bool) -> Uniformity {
    let mut block_of = HashMap::default();
    let mut divergent_branches = HashSet::default();
    if code.is_empty() {
        return Uniformity { block_of, uniform: Vec::new(), divergent_branches };
    }
    let cfg = Cfg::new(code);
    let starts = &cfg.starts;
    let nb = starts.len();
    let end = |b: usize| cfg.end(b);
    for b in 0..nb {
        for ins in &code[starts[b]..end(b)] {
            block_of.insert(ins.pc, b);
        }
    }
    let exit = cfg.exit();
    let succ = &cfg.succ;
    // Lane dependence at block ends (forward, union at joins).
    let mut entry: Vec<Option<Dep>> = vec![None; nb];
    let mut start = [false; 129];
    for &r in lane_sgprs {
        start[r as usize] = true;
    }
    entry[0] = Some(start);
    let mut lanes: Vec<Option<Lanes>> = vec![None; nb];
    lanes[0] = Some(Lanes { full, same: [false; 256] });
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..nb {
            let (Some(mut st), Some(mut ln)) = (entry[b], lanes[b].clone()) else { continue };
            for ins in &code[starts[b]..end(b)] {
                step_both(&mut st, &mut ln, ins);
            }
            for &s in &succ[b] {
                if s == exit {
                    continue;
                }
                match &mut lanes[s] {
                    None => lanes[s] = Some(ln.clone()),
                    Some(old) => changed |= old.join(&ln),
                }
                match &mut entry[s] {
                    None => {
                        entry[s] = Some(st);
                        changed = true;
                    }
                    Some(old) => {
                        for k in 0..129 {
                            if st[k] && !old[k] {
                                old[k] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
    // Code that cannot reach the end (a loop with no way out, the tail of a linked callee that
    // falls off its code) counts as leading there: without a way out every block would
    // post-dominate it, and the walks below along immediate post-dominators went round for ever.
    let mut ends = vec![false; nb + 1];
    ends[exit] = true;
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            if !ends[b] && succ[b].iter().any(|&s| ends[s]) {
                ends[b] = true;
                changed = true;
            }
        }
    }
    // Post-dominators (bit sets over blocks + exit).
    let words = (nb + 1).div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = vec![full.clone(); nb + 1];
    pdom[exit] = vec![0; words];
    pdom[exit][exit / 64] |= 1 << (exit % 64);
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..nb).rev() {
            let mut acc = full.clone();
            for &s in &succ[b] {
                for (a, x) in acc.iter_mut().zip(&pdom[s]) {
                    *a &= x;
                }
            }
            if !ends[b] {
                for (a, x) in acc.iter_mut().zip(&pdom[exit]) {
                    *a &= x;
                }
            }
            acc[b / 64] |= 1 << (b % 64);
            if acc != pdom[b] {
                pdom[b] = acc;
                changed = true;
            }
        }
    }
    let count = |s: &Vec<u64>| s.iter().map(|w| w.count_ones()).sum::<u32>();
    // Immediate post-dominator: the strict post-dominator with the largest set.
    let ipdom: Vec<Option<usize>> = (0..=nb)
        .map(|b| {
            let mut best: Option<(u32, usize)> = None;
            for d in 0..=nb {
                if d != b && pdom[b][d / 64] >> (d % 64) & 1 != 0 {
                    let c = count(&pdom[d]);
                    if best.is_none_or(|(bc, _)| c > bc) {
                        best = Some((c, d));
                    }
                }
            }
            best.map(|x| x.1)
        })
        .collect();
    // Blocks control dependent on divergent branches (transitively).
    let mut divergent = vec![false; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for x in 0..nb {
            if succ[x].len() < 2 || entry[x].is_none() {
                continue;
            }
            let last = &code[end(x) - 1];
            let (mut st, mut ln) = (entry[x].unwrap(), lanes[x].clone().unwrap());
            for ins in &code[starts[x]..end(x) - 1] {
                step_both(&mut st, &mut ln, ins);
            }
            let lane_dependent = branch_divergent(&st, last);
            if lane_dependent {
                divergent_branches.insert(last.pc);
            }
            if !(lane_dependent || divergent[x]) {
                continue;
            }
            let stop = ipdom[x];
            for &y in &succ[x] {
                let mut r = Some(y);
                while let Some(c) = r {
                    if Some(c) == stop || c == exit {
                        break;
                    }
                    if !divergent[c] {
                        divergent[c] = true;
                        changed = true;
                    }
                    r = ipdom[c];
                }
            }
        }
    }
    let uniform = (0..nb).map(|b| entry[b].is_some() && !divergent[b]).collect();
    Uniformity { block_of, uniform, divergent_branches }
}

#[cfg(test)]
mod tests {
    use crate::asm::{Asm, Src::*};

    /// A branch on a compare of a count every lane loads alike (no index, no offset VGPR) keeps
    /// the workgroup together; the same load by index, or with some lanes off at the start, may
    /// split it.
    #[test]
    fn a_count_loaded_alike_keeps_the_workgroup_together() {
        let program = |idxen: u32| {
            [
                0xe030_0000 | idxen << 13, 0x8003_0d00, // buffer_load_dword v13, v0, s[12:15], 0
                0x7d8a_1a80,                             // v_cmp_ne_u32 vcc, 0, v13
                0xbf86_0001,                             // s_cbranch_vccz +1
                0x7e04_0280,                             // v_mov_b32 v2, 0
                0xbf81_0000,                             // s_endpgm
            ]
        };
        for (idxen, full, together) in [(0, true, true), (1, true, false), (0, false, false)] {
            let code = crate::decode_program(&program(idxen)).unwrap();
            assert_eq!(code[0].name(), Some("buffer_load_dword"));
            assert_eq!(code[2].name(), Some("s_cbranch_vccz"));
            assert_eq!(super::analyze_with(&code, &[], full).is_uniform(0x10), together, "idxen {idxen}, full {full}");
        }
    }

    /// The sources of an SDWA compare: an SGPR keeps the workgroup together, a VGPR may split it.
    #[test]
    fn sdwa_sources_are_read_from_the_extension() {
        // v_cmp_lt_u32 vcc, 0, s14 / v14 (SDWA; bit 31: source 1 is an SGPR); s_cbranch_vccz +1
        for (word, together) in [(0x8686_0080, true), (0x0686_0080, false)] {
            let words = [0x7d82_1cf9, word, 0xbf86_0001, 0x7e04_0280, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!((code[0].name(), code[0].len), (Some("v_cmp_lt_u32"), 2));
            assert_eq!(super::analyze_with(&code, &[], true).is_uniform(0xc), together, "{word:#x}");
        }
    }

    /// Code with no way to the end behind a branch the lanes may take differently: the analysis
    /// comes back, and calls every block of it divergent.
    #[test]
    fn code_that_never_ends_is_analysed() {
        let words = [
            0x7d8a_0080, // 0x00: v_cmp_ne_u32 vcc, 0, v0
            0xbf86_0004, // 0x04: s_cbranch_vccz to 0x18
            0x7d8a_0280, // 0x08: v_cmp_ne_u32 vcc, 0, v1
            0xbf86_0001, // 0x0c: s_cbranch_vccz to 0x14
            0xbf82_fffd, // 0x10: s_branch to 0x08
            0xbf82_fffc, // 0x14: s_branch to 0x08
            0xbf81_0000, // 0x18: s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!((code[4].branch_target(), code[5].branch_target()), (Some(0x08), Some(0x08)));
        let u = super::analyze_with(&code, &[], true);
        for pc in [0x08, 0x10, 0x14] {
            assert!(!u.is_uniform(pc), "{pc:#x}");
        }
    }

    /// A block behind a branch on an SGPR the waves of a workgroup hold differently (an NGG
    /// subgroup's wave in s3) is not uniform: no workgroup barrier may be placed there.
    #[test]
    fn wave_dependent_sgprs_split_the_workgroup() {
        let mut a = Asm::new();
        a.sop2("s_and_b32", 8, S(3), L(0x0f00_0000)); // 0x00: the wave
        a.sopc("s_cmp_lg_u32", I(0), S(8)); // 0x08
        a.sopp("s_cbranch_scc1", 1); // 0x0c: waves past the first skip
        a.sop1("s_mov_b32", 9, I(1)); // 0x10
        a.end(); // 0x14
        let code = crate::decode_program(&a.words()).unwrap();
        assert!(super::analyze(&code).is_uniform(0x10));
        let u = super::analyze_with(&code, &[3], true);
        assert!(!u.is_uniform(0x10));
        assert!(u.divergent_branches.contains(&0x0c));
        assert!(u.is_uniform(0x14));
    }
}
