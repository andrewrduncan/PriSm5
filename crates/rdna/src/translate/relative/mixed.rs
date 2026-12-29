//! Bounded relative destinations in programs with conservative relative sources.
//!
//! A forward fixed point follows small scalar ranges over every CFG edge. A head comparison
//! can bound a counter even when its limit came from a clamped load. Unknown edges, writes or
//! asynchronous responses discard information; no instruction or guest loop is removed.
use super::*;
use std::collections::VecDeque;

type Range = Option<(u32, u32)>;
#[derive(Clone, PartialEq, Eq)]
struct State {
    regs: [Range; 128],
    pending: u128,
}
fn range(lo: u32, hi: u32) -> Range {
    (lo <= hi && hi - lo < MAX_VALUES as u32).then_some((lo, hi))
}
fn join(a: Range, b: Range) -> Range {
    match (a, b) {
        (Some((a, b)), Some((c, d))) => range(a.min(c), b.max(d)),
        _ => None,
    }
}
fn operand(s: &State, i: &Inst, r: u16) -> Range {
    if r == crate::OP_NULL {
        return Some((0, 0));
    }
    constant(i, r)
        .map(|v| (v, v))
        .or_else(|| (r < 128).then(|| s.regs[r as usize]).flatten())
}
fn binary(a: Range, b: Range, f: impl Fn(u32, u32) -> u32) -> Range {
    let ((a, b), (c, d)) = (a?, b?);
    let mut lo = u32::MAX;
    let mut hi = 0;
    for x in a..=b {
        for y in c..=d {
            let v = f(x, y);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    range(lo, hi)
}
fn scalar_value(s: &State, i: &Inst, n: &str) -> Range {
    let a = operand(s, i, i.ssrc0());
    let b = operand(s, i, i.ssrc1());
    match (i.enc, n) {
        (crate::Enc::Sop1, "s_mov_b32") => a,
        (crate::Enc::Sopk, "s_movk_i32") => {
            let v = i.simm16() as i16 as i32 as u32;
            Some((v, v))
        }
        (crate::Enc::Sop2, "s_cselect_b32") => join(a, b),
        (crate::Enc::Sop2, "s_min_u32") => match (a, b) {
            (Some((a, b)), Some((c, d))) => range(a.min(c), b.min(d)),
            (Some((_, hi)), None) | (None, Some((_, hi))) => range(0, hi),
            _ => None,
        },
        (crate::Enc::Sop2, "s_and_b32") => binary(a, b, |x, y| x & y).or_else(|| {
            let m = constant(i, i.ssrc0()).or_else(|| constant(i, i.ssrc1()))?;
            range(0, m)
        }),
        (crate::Enc::Sop2, "s_add_i32" | "s_add_u32") => binary(a, b, u32::wrapping_add),
        (crate::Enc::Sop2, "s_sub_i32" | "s_sub_u32") => binary(a, b, u32::wrapping_sub),
        (crate::Enc::Sop2, "s_mul_i32") => binary(a, b, u32::wrapping_mul),
        (crate::Enc::Sop2, "s_lshl_b32") => binary(a, b, |x, y| x.wrapping_shl(y & 31)),
        (crate::Enc::Sop2, "s_lshr_b32") => binary(a, b, |x, y| x >> (y & 31)),
        _ => None,
    }
}
// VCC/EXEC and temporary mask registers are never used as range facts. Their implicit
// writers need not be inferred, and a clamped value derived from them is still provable.
fn retire(s: &mut State) {
    for r in 0..128 {
        if s.pending >> r & 1 != 0 || r >= 106 && r != OP_M0 as usize {
            s.regs[r] = None;
        }
    }
}
fn transfer(s: &mut State, i: &Inst, n: &str) {
    // A response may arrive after another instruction has overwritten its destination. Only a
    // full LGKM wait ends that possibility, and it never proves the response's value.
    retire(s);
    let val = scalar_value(s, i, n);
    for r in 0..128u16 {
        if writes(i, n, r) {
            s.regs[r as usize] = None;
        }
    }
    if matches!(
        i.enc,
        crate::Enc::Sop1 | crate::Enc::Sop2 | crate::Enc::Sopk
    ) && i.sdst() < 128
    {
        s.regs[i.sdst() as usize] = val;
    }
    if i.enc == crate::Enc::Smem {
        for r in 0..128u16 {
            if writes(i, n, r) {
                s.pending |= 1u128 << r;
            }
        }
    }
    if n == "s_waitcnt" && i.simm16() & 0x3f00 == 0 {
        s.pending = 0;
    }
    retire(s);
}
fn filtered(s: &State, cmp: &Inst, take_lt: bool) -> Option<State> {
    let name = cmp.name()?;
    if !matches!(name, "s_cmp_lt_u32" | "s_cmp_lt_i32") {
        return Some(s.clone());
    }
    let a = operand(s, cmp, cmp.ssrc0());
    let b = operand(s, cmp, cmp.ssrc1());
    let mut out = s.clone();
    let (Some((al, ah)), Some((bl, bh))) = (a, b) else {
        return Some(out);
    };
    let mut av = None;
    let mut bv = None;
    for x in al..=ah {
        for y in bl..=bh {
            let lt = if name == "s_cmp_lt_i32" {
                (x as i32) < (y as i32)
            } else {
                x < y
            };
            if lt == take_lt {
                av = Some(match av {
                    None => (x, x),
                    Some((l, h)) => (x.min(l), x.max(h)),
                });
                bv = Some(match bv {
                    None => (y, y),
                    Some((l, h)) => (y.min(l), y.max(h)),
                });
            }
        }
    }
    let (av, bv) = (av?, bv?);
    // Constants are not registers. Correlations are deliberately discarded at merges.
    if cmp.ssrc0() < 128 {
        out.regs[cmp.ssrc0() as usize] = Some(av);
    }
    if cmp.ssrc1() < 128 {
        out.regs[cmp.ssrc1() as usize] = Some(bv);
    }
    Some(out)
}

#[cfg(test)]
fn analyze(code: &[Inst]) -> Option<(HashMap<u32, Vec<u32>>, Reads)> {
    analyze_with(code, |_| true)
}

pub(crate) fn analyze_with(
    code: &[Inst],
    may_refine: impl Fn(u32) -> bool,
) -> Option<(HashMap<u32, Vec<u32>>, Reads)> {
    if code.is_empty() {
        return None;
    }
    let names: Vec<_> = code.iter().map(|i| i.name()).collect::<Option<_>>()?;
    if names.iter().any(|n| {
        n.starts_with("s_movrel")
            || n.contains("fork")
            || n.starts_with("s_subvector_loop")
            || n.starts_with("s_cbranch_join")
            || n.starts_with("s_set_gpr_idx")
            || n.starts_with("v_swap")
    }) || code.iter().any(crate::pcflow::is_pc_op)
    {
        return None;
    }
    let sites: Vec<_> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.contains("movrel"))
        .map(|(k, _)| k)
        .collect();
    if !sites.iter().any(|&k| names[k] == "v_movreld_b32")
        || sites
            .iter()
            .any(|&k| !matches!(names[k], "v_movrels_b32" | "v_movreld_b32"))
    {
        return None;
    }
    if sites
        .iter()
        .any(|&k| code[k].enc != crate::Enc::Vop1 || code[k].ext != crate::Ext::None)
    {
        return None;
    }
    let mut successors = Vec::with_capacity(code.len());
    for (k, i) in code.iter().enumerate() {
        let mut next = Vec::new();
        if let Some(pc) = i.branch_target() {
            if names[k] != "s_branch" && !names[k].starts_with("s_cbranch_") {
                return None;
            }
            next.push(code.binary_search_by_key(&pc, |i| i.pc).ok()?);
        }
        if !matches!(names[k], "s_branch" | "s_endpgm") && k + 1 < code.len() {
            next.push(k + 1);
        }
        successors.push(next);
    }
    let mut predecessors = vec![Vec::new(); code.len()];
    for (from, next) in successors.iter().enumerate() {
        for &to in next {
            predecessors[to].push(from);
        }
    }
    let mut incoming: Vec<Option<State>> = vec![None; code.len()];
    incoming[0] = Some(State {
        regs: [None; 128],
        pending: 0,
    });
    let mut work = VecDeque::from([0]);
    let mut queued = vec![false; code.len()];
    queued[0] = true;
    let mut budget = code.len().saturating_mul(64);
    while let Some(k) = work.pop_front() {
        if budget == 0 {
            return None;
        }
        budget -= 1;
        queued[k] = false;
        let mut s = incoming[k].as_ref()?.clone();
        transfer(&mut s, &code[k], names[k]);
        for &to in &successors[k] {
            let mut edge = s.clone();
            // Only adjacent comparisons: otherwise an intervening write or SCC operation could
            // change what the branch tests. No backward instruction scan assumes dominance.
            if may_refine(code[k].pc)
                && k > 0
                && predecessors[k] == [k - 1]
                && code[k].branch_target() != code.get(k + 1).map(|i| i.pc)
                && matches!(names[k], "s_cbranch_scc0" | "s_cbranch_scc1")
                && matches!(names[k - 1], "s_cmp_lt_i32" | "s_cmp_lt_u32")
            {
                let taken = Some(code[to].pc) == code[k].branch_target();
                let lt = taken == (names[k] == "s_cbranch_scc1");
                let Some(f) = filtered(&edge, &code[k - 1], lt) else {
                    continue;
                };
                edge = f;
            }
            let changed = match &mut incoming[to] {
                None => {
                    incoming[to] = Some(edge);
                    true
                }
                Some(old) => {
                    let mut merged = old.clone();
                    merged.pending |= edge.pending;
                    for r in 0..128 {
                        merged.regs[r] = join(old.regs[r], edge.regs[r]);
                    }
                    retire(&mut merged);
                    if merged == *old {
                        false
                    } else {
                        *old = merged;
                        true
                    }
                }
            };
            if changed && !queued[to] {
                queued[to] = true;
                work.push_back(to);
            }
        }
    }
    let mut sets = HashMap::new();
    for &k in &sites {
        if names[k] != "v_movreld_b32" {
            continue;
        }
        // Unreachable writes are left to the reference path too: its structural translator still
        // visits them, so they must not access a register array we did not declare.
        let mut s = incoming[k].as_ref()?.clone();
        retire(&mut s);
        let (lo, hi) = s.regs[OP_M0 as usize]?;
        let vals: Vec<_> = (lo..=hi).collect();
        sets.insert(code[k].pc, vals);
    }
    // The old sparse read-only tree permits an arbitrary written register for a number
    // outside its candidates. The mixed path replaces a zero-initialized array, so those
    // reads must instead find its zero entries too. Keep the full modulo-256 register
    // domain; the driver can fold unwritten variables to zero without losing that case.
    let reads = Reads {
        regs: (0..256).collect(),
        zeros: HashMap::new(),
    };
    let selects: usize = sites
        .iter()
        .map(|&k| {
            if names[k] == "v_movrels_b32" && code[k].src(0) >= crate::OP_VGPR0 {
                reads
                    .at(code[k].pc, (code[k].src(0) - crate::OP_VGPR0) as u32)
                    .len()
            } else {
                sets[&code[k].pc].len()
            }
        })
        .sum();
    (selects <= MAX_SELECTS).then_some((sets, reads))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    fn bounded() -> Vec<Inst> {
        let mut a = Asm::new();
        a.sop2("s_min_u32", 10, S(0), I(3));
        a.sop1("s_mov_b32", 11, I(0));
        let head = a.words().len();
        a.sopc("s_cmp_lt_i32", S(11), S(10));
        let skip = a.words().len();
        a.sopp("s_cbranch_scc0", 0);
        a.sop1("s_mov_b32", 124, S(11));
        a.vop1("v_movreld_b32", 250, V(0));
        a.sop2("s_add_i32", 11, S(11), I(1));
        a.sopp(
            "s_branch",
            (head as i32 - a.words().len() as i32 - 1) as i16 as u16,
        );
        let done = a.words().len();
        a.sop1("s_mov_b32", 124, S(1));
        a.vop1("v_movrels_b32", 40, V(249));
        a.end();
        let mut words = a.words();
        words[skip] |= (done - skip - 1) as u32;
        crate::decode_program(&words).unwrap()
    }

    #[test]
    fn bounded_relative_writes_with_conservative_reads() {
        let code = bounded();
        assert!(super::super::m0_sets(&code).is_none());
        assert!(super::super::read_candidates(&code).is_none());
        let (sets, reads) =
            analyze(&code).expect("head-tested bounded writes keep their register variables");
        let site = code
            .iter()
            .find(|i| i.name() == Some("v_movreld_b32"))
            .unwrap()
            .pc;
        assert_eq!(sets[&site], [0, 1, 2]);
        assert!(reads.regs.contains(&252));
        assert_eq!(
            reads.regs,
            (0..256).collect::<Vec<_>>(),
            "unknown reads retain unwritten zero entries, including register 248"
        );
    }
    fn replace_first_by_jump(code: &mut [Inst], target: u32) {
        let word = 0xbf82_0000 | ((target as i32 - 4) / 4) as i16 as u16 as u32;
        code[0] = crate::decode_words(&[word]).unwrap()[0];
    }
    #[test]
    fn mixed_relative_cfg_bypasses_and_counter_clobbers_fall_back() {
        let original = bounded();
        let branch = original
            .iter()
            .find(|i| i.name() == Some("s_cbranch_scc0"))
            .unwrap()
            .pc;
        let body = original
            .iter()
            .find(|i| i.name() == Some("v_movreld_b32"))
            .unwrap()
            .pc
            - 4;
        for target in [branch, body] {
            let mut code = original.clone();
            replace_first_by_jump(&mut code, target);
            assert!(analyze(&code).is_none(), "unguarded entry at {target:x}");
        }
        let mut code = original.clone();
        let k = code
            .iter()
            .position(|i| i.name() == Some("s_mov_b32") && i.sdst() == OP_M0)
            .unwrap();
        code[k].w0 = (code[k].w0 & !255) | 1;
        assert!(
            analyze(&code).is_none(),
            "unknown source must not become a bounded destination"
        );
        let mut code = original.clone();
        let k = code
            .iter()
            .position(|i| i.name() == Some("s_add_i32"))
            .unwrap();
        code[k].w0 = (code[k].w0 & !0xff00) | (193 << 8); // step -1, wraps below the signed comparison
        assert!(analyze(&code).is_none());
        let mut code = original;
        let k = code
            .iter()
            .position(|i| i.name() == Some("s_cbranch_scc0"))
            .unwrap();
        code[k].w0 &= !65535;
        assert!(
            analyze(&code).is_none(),
            "a branch to its fallthrough does not establish the true arm"
        );
    }
    #[test]
    fn mixed_relative_pending_scalar_responses_discard_bounds_until_waited() {
        let body: Vec<_> = bounded().iter().map(|i| i.w0).collect();
        for wait in [None, Some(0x100), Some(0)] {
            let mut a = Asm::new();
            a.raw(&[0xf400_0000 | 8 << 18 | 11 << 6, 0xfa00_0000]);
            if let Some(w) = wait {
                a.sopp("s_waitcnt", w);
            }
            a.raw(&body);
            let code = crate::decode_program(&a.words()).unwrap();
            assert_eq!(analyze(&code).is_some(), wait == Some(0), "wait {wait:?}");
        }
    }
    #[test]
    fn mixed_relative_indices_keep_modulo_256_and_null_semantics() {
        for (value, want) in [(u32::MAX, 249), (256, 250)] {
            let mut a = Asm::new();
            a.sop1("s_mov_b32", OP_M0, L(value));
            a.vop1("v_movreld_b32", 250, V(0));
            a.sop1("s_mov_b32", OP_M0, S(1));
            a.vop1("v_movrels_b32", 40, V(249));
            a.end();
            let code = crate::decode_program(&a.words()).unwrap();
            let (sets, reads) = analyze(&code).unwrap();
            assert_eq!(sets.values().next().unwrap(), &[value]);
            assert!(reads.regs.contains(&want));
        }
        let mut a = Asm::new();
        a.sop1("s_mov_b32", crate::OP_NULL, I(7));
        a.sop1("s_mov_b32", OP_M0, S(crate::OP_NULL));
        a.vop1("v_movreld_b32", 250, V(0));
        a.sop1("s_mov_b32", OP_M0, S(1));
        a.vop1("v_movrels_b32", 40, V(249));
        a.end();
        let (sets, _) = analyze(&crate::decode_program(&a.words()).unwrap()).unwrap();
        assert_eq!(sets.values().next().unwrap(), &[0]);
    }

    #[test]
    fn mixed_relative_special_masks_and_unmodelled_vector_writers_fall_back() {
        let mut a = Asm::new();
        a.sop1("s_mov_b32", crate::OP_EXEC_LO, I(3));
        a.sop1("s_mov_b32", OP_M0, S(crate::OP_EXEC_LO));
        a.vop1("v_movreld_b32", 250, V(0));
        a.sop1("s_mov_b32", OP_M0, S(1));
        a.vop1("v_movrels_b32", 40, V(249));
        a.end();
        assert!(analyze(&crate::decode_program(&a.words()).unwrap()).is_none());
        let body: Vec<_> = bounded().iter().map(|i| i.w0).collect();
        let mut a = Asm::new();
        a.raw(&body[..body.len() - 1]);
        a.vop1("v_swap_b32", 40, V(230));
        a.end();
        assert!(
            analyze(&crate::decode_program(&a.words()).unwrap()).is_none(),
            "a second vector destination is not covered by the ordinary writer census"
        );
    }

    #[test]
    fn mixed_relative_voted_comparisons_do_not_bound_individual_lanes() {
        assert!(analyze_with(&bounded(), |_| false).is_none());
    }
}
