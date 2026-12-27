//! Forward proof that EXEC cannot enable a lane outside the dispatch's initial mask.
use super::writes_sgpr;
use crate::{Enc, Ext, Inst, OP_EXEC_HI, OP_EXEC_LO};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Value {
    // Bit k: a subset of the initial EXEC half k. Both bits are needed for cross-half copies.
    subset: u8,
    constant: Option<u32>,
}
type State = [Value; 128];

impl Value {
    fn unknown(initial: [u32; 2]) -> Self {
        Self {
            subset: (initial[0] == u32::MAX) as u8 | ((initial[1] == u32::MAX) as u8) << 1,
            constant: None,
        }
    }
    fn constant(v: u32, initial: [u32; 2]) -> Self {
        let subset = (v & !initial[0] == 0) as u8 | ((v & !initial[1] == 0) as u8) << 1;
        Self {
            subset,
            constant: Some(v),
        }
    }
    fn join(self, b: Self) -> Self {
        Self {
            subset: self.subset & b.subset,
            constant: self.constant.filter(|_| self.constant == b.constant),
        }
    }
}
fn source(st: &State, ins: &Inst, s: u16, initial: [u32; 2]) -> Value {
    match s {
        crate::OP_NULL => Value::constant(0, initial),
        0..=127 => st[s as usize],
        128..=192 => Value::constant((s - 128) as u32, initial),
        193..=208 => Value::constant((-(s as i32 - 192)) as u32, initial),
        255 => ins
            .lit
            .map_or(Value::unknown(initial), |v| Value::constant(v, initial)),
        _ => Value::unknown(initial),
    }
}
fn half_source(st: &State, ins: &Inst, s: u16, half: usize, initial: [u32; 2]) -> Value {
    if half == 0 {
        return source(st, ins, s, initial);
    }
    match s {
        0..=126 if s != crate::OP_NULL => source(st, ins, s + 1, initial),
        193..=208 => Value::constant(u32::MAX, initial),
        _ => Value::constant(0, initial),
    }
}
fn op(name: &str, a: Value, b: Value, initial: [u32; 2]) -> Value {
    if let (Some(a), Some(b)) = (a.constant, b.constant) {
        let v = match name {
            "and" => a & b,
            "andn2" => a & !b,
            "andn1" => !a & b,
            "or" => a | b,
            "xor" => a ^ b,
            "orn2" => a | !b,
            "orn1" => !a | b,
            "nand" => !(a & b),
            "nor" => !(a | b),
            "xnor" => !(a ^ b),
            "lshr" => a >> (b & 31),
            "lshl" => a << (b & 31),
            _ => return Value::unknown(initial),
        };
        return Value::constant(v, initial);
    }
    let subset = match name {
        "and" => a.subset | b.subset,
        "andn2" | "lshr" => a.subset,
        "andn1" => b.subset,
        "or" | "xor" => a.subset & b.subset,
        _ => 0,
    };
    Value {
        subset,
        constant: None,
    }
}
fn cross_lane_needs_spare(ins: &Inst, st: &State, initial: [u32; 2], remaining: u32) -> bool {
    let name = ins.base_name().unwrap_or("");
    match ins.ext {
        // Without fetch-inactive, both a missing invocation and an initially disabled source
        // are rejected by lane_fetch_active, with identical bound-control behavior.
        Ext::Dpp16(d) => return d >> 18 & 1 != 0,
        Ext::Dpp8(_, fi) => return fi,
        _ => {}
    }
    match name {
        "v_readfirstlane_b32" => false,
        "v_readlane_b32" => source(st, ins, ins.src(1), initial)
            .constant
            .is_none_or(|lane| lane >= remaining),
        "v_permlane16_b32" | "v_permlanex16_b32" => ins.vop3_opsel() & 1 != 0,
        // These instructions read active source lanes; initially absent source lanes contribute
        // the same zero with and without a physical invocation while EXEC remains a subset.
        "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" => false,
        _ => false,
    }
}

/// Conservative selection independent of policy switches, also used by the saved-program census.
/// Unknown control flow, writes or raw spare-lane reads keep padding.
pub fn needs_lanes(code: &[Inst], wave64: bool, shape: [u32; 3]) -> bool {
    let width = if wave64 { 64 } else { 32 };
    let threads = shape.iter().map(|&n| n.max(1)).product::<u32>();
    let remaining = threads % width;
    if remaining == 0 || code.is_empty() {
        return false;
    }
    let bits = |n: u32| if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
    let initial = [bits(remaining.min(32)), bits(remaining.saturating_sub(32))];
    let mut entry = [Value::unknown(initial); 128];
    for half in 0..2 {
        entry[OP_EXEC_LO as usize + half] = if threads < width || !wave64 && half == 1 {
            Value::constant(initial[half], initial)
        } else {
            Value {
                subset: (1 << half) | Value::unknown(initial).subset,
                constant: None,
            }
        };
    }
    let indices: crate::HashMap<_, _> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let mut states = vec![None; code.len()];
    states[0] = Some(entry);
    let mut work = VecDeque::from([0]);
    let mut steps = 0;
    while let Some(k) = work.pop_front() {
        steps += 1;
        if steps > code.len() * 512 + 512 {
            return true;
        }
        let ins = &code[k];
        let n = ins.base_name().unwrap_or("");
        if n.starts_with("s_movrel")
            || n.starts_with("s_subvector_loop")
            || crate::pcflow::is_pc_op(ins)
            || matches!(
                n,
                "s_cbranch_join" | "s_cbranch_g_fork" | "s_cbranch_i_fork"
            )
        {
            return true;
        }
        let old = states[k].unwrap();
        if cross_lane_needs_spare(ins, &old, initial, remaining) {
            return true;
        }
        let mut st = old;
        for s in 0..128 {
            if writes_sgpr(ins, s as u16) {
                st[s] = Value::unknown(initial);
            }
        }
        let wide = n.ends_with("_b64");
        let src = |s, h| half_source(&old, ins, s, h, initial);
        let halves = if wide { 2 } else { 1 };
        let scalar = matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk);
        let save = n
            .strip_suffix("_saveexec_b64")
            .or_else(|| n.strip_suffix("_saveexec_b32"))
            .or_else(|| n.strip_suffix("_wrexec_b64"))
            .or_else(|| n.strip_suffix("_wrexec_b32"));
        if let Some(stem) = save {
            for h in 0..halves {
                let exec = old[OP_EXEC_LO as usize + h];
                // Saveexec operands follow the instruction's scalar source, then old EXEC.
                let next = op(
                    stem.trim_start_matches("s_"),
                    src(ins.ssrc0(), h),
                    exec,
                    initial,
                );
                let d = ins.sdst() as usize + h;
                if d < 128 {
                    st[d] = if n.contains("_wrexec_") { next } else { exec };
                }
                st[OP_EXEC_LO as usize + h] = next;
            }
            if !wide {
                st[OP_EXEC_HI as usize] = old[OP_EXEC_HI as usize];
            }
        } else if scalar {
            let stem = n
                .strip_suffix("_b64")
                .or_else(|| n.strip_suffix("_b32"))
                .unwrap_or("")
                .trim_start_matches("s_");
            for h in 0..halves {
                let d = ins.sdst() as usize + h;
                if d >= 128 || d == crate::OP_NULL as usize {
                    continue;
                }
                let a = src(ins.ssrc0(), h);
                let b = src(ins.ssrc1(), h);
                st[d] = match stem {
                    "mov" => a,
                    "cselect" => a.join(b),
                    "and" | "andn2" | "andn1" | "or" | "xor" | "orn2" | "orn1" | "nand" | "nor"
                    | "xnor" => op(stem, a, b, initial),
                    "lshr" | "lshl" if !wide => op(stem, a, b, initial),
                    _ => Value::unknown(initial),
                };
            }
        } else if n.starts_with("v_cmp") {
            let d = if n.starts_with("v_cmpx") {
                OP_EXEC_LO
            } else if ins.enc == Enc::Vopc {
                ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO)
            } else {
                ins.vdst()
            };
            for h in 0..if wave64 { 2 } else { 1 } {
                if (d as usize + h) < 128 {
                    st[d as usize + h] = Value {
                        subset: old[OP_EXEC_LO as usize + h].subset,
                        constant: None,
                    };
                }
            }
        }
        for h in 0..if wave64 { 2 } else { 1 } {
            if st[OP_EXEC_LO as usize + h].subset & (1 << h) == 0 {
                return true;
            }
        }
        if ins.is_endpgm() {
            continue;
        }
        let mut successors = Vec::with_capacity(2);
        if let Some(target) = ins.branch_target() {
            let Some(&t) = indices.get(&target) else {
                return true;
            };
            successors.push(t);
        }
        if n != "s_branch" && k + 1 < code.len() {
            successors.push(k + 1);
        }
        for next in successors {
            let joined = match states[next] {
                None => st,
                Some(mut prior) => {
                    for (a, b) in prior.iter_mut().zip(st) {
                        *a = a.join(b);
                    }
                    prior
                }
            };
            if states[next] != Some(joined) {
                states[next] = Some(joined);
                work.push_back(next);
            }
        }
    }
    false
}
