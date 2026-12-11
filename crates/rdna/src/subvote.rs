//! Lane-dependent branches that a subgroup may decide for itself.
//!
//! Lockstep mode (see [`crate::translate`]) decides a lane-dependent branch for the whole wave
//! with a vote through workgroup memory: one workgroup barrier each time. For a branch over
//! an EXEC-masked region the wave's decision can be replaced by each subgroup's own, exactly,
//! when the region is invisible to a subgroup with no active lane:
//!
//! - `s_cbranch_execz` to a later address T: the hardware runs the region [branch, T) for the
//!   whole wave when any lane of it is active. A subgroup none of whose lanes is active then
//!   runs it with its lanes masked off. Skipping it instead differs only in what the region does
//!   regardless of EXEC: its scalar writes (SALU, scalar loads, and the masks VALU compares and
//!   carry-outs write) and its side effects. So it is exact when the region has no side effect
//!   that ignores EXEC (scalar stores, GDS, messages, mode changes, program end, calls), every
//!   scalar register and SCC it may write is dead at T, and nothing in it needs the other
//!   subgroups (LDS ordering, lane reads, s_barrier, a nested vote: a workgroup barrier only
//!   one subgroup would reach). Its own branches stay inside [branch, T].
//! - `s_cbranch_execnz` to a later address T (the region runs only when no lane of the wave is
//!   active): taken always, with no vote, when the region with no active lane does nothing but
//!   write scalar registers dead at T (`masked_skip` without its "no scalar instruction" rule).
//!   Nested barriers do not matter there: no invocation runs the region.
//!
//! The subgroups only need to partition the wave: each decides for its own invocations, all of
//! them together (the vote is a subgroup operation in a block every invocation runs). The
//! translation must be structured, as for [`crate::translate::Appends`]: there every
//! invocation reaches each later block in the same place of the code, the skipped region's
//! blocks under guards it does not take. A dispatcher would let the subgroups reach a later
//! barrier in different iterations of its loop.

use crate::{Enc, HashMap, HashSet, Inst};

/// How a lane-dependent branch of lockstep mode is decided.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
    /// Each subgroup decides it for its invocations (no workgroup barrier).
    Subgroup,
    /// Taken (true) or not, always (no vote).
    Always(bool),
}

/// Why a branch keeps its workgroup vote (census).
pub fn why_not(code: &[Inst], k: usize, wave64: bool, structured: bool, divergent: &HashSet<u32>, plan: &HashMap<u32, Form>) -> &'static str {
    match classify(code, k, wave64, structured, divergent, plan, &mut HashMap::default()) {
        Ok(_) => "eligible",
        Err(w) => w,
    }
}

/// The branches of `divergent` (lane-dependent, decided by votes) that need no workgroup vote,
/// and how each is decided. Innermost regions first: a region may hold branches decided
/// without a workgroup barrier.
pub fn plan(code: &[Inst], wave64: bool, structured: bool, divergent: &HashSet<u32>) -> HashMap<u32, Form> {
    let mut plan = HashMap::default();
    if !structured {
        return plan;
    }
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(i, x)| (x.pc, i)).collect();
    let mut cands: Vec<(u32, usize)> = divergent
        .iter()
        .filter_map(|pc| {
            let k = *index.get(pc)?;
            let t = code[k].branch_target()?;
            (t > *pc).then_some((t - pc, k))
        })
        .collect();
    cands.sort();
    let mut live_cache = HashMap::default();
    for (_, k) in cands {
        if let Ok(f) = classify(code, k, wave64, structured, divergent, &plan, &mut live_cache) {
            plan.insert(code[k].pc, f);
        }
    }
    plan
}

fn classify(code: &[Inst], k: usize, wave64: bool, structured: bool, divergent: &HashSet<u32>, plan: &HashMap<u32, Form>, live_cache: &mut HashMap<u32, [bool; 129]>) -> Result<Form, &'static str> {
    if !structured {
        return Err("dispatcher");
    }
    let ins = &code[k];
    let taken_always = match ins.name() {
        Some("s_cbranch_execz") => false,
        Some("s_cbranch_execnz") => true,
        Some("s_cbranch_vccz" | "s_cbranch_vccnz") => return Err("vcc branch"),
        Some("s_cbranch_scc0" | "s_cbranch_scc1") => return Err("scc branch"),
        _ => return Err("other branch"),
    };
    let Some(t) = ins.branch_target() else { return Err("no target") };
    if t <= ins.pc {
        return Err("backward");
    }
    let lo = ins.pc;
    let mut defs: Vec<usize> = Vec::new();
    for r in code[k + 1..].iter().take_while(|i| i.pc < t) {
        if let Some(bt) = r.branch_target() {
            if bt <= lo || bt > t {
                return Err("branch out of the region");
            }
            if !matches!(r.name(), Some("s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz")) {
                return Err("indirect or call in the region");
            }
        }
        match region_inst(r, wave64, &mut defs) {
            Ok(Need::Nothing) => {}
            Ok(Need::Sync) if taken_always => {}
            Ok(Need::Sync) => return Err("needs the other subgroups (LDS, lane read, barrier)"),
            // (A branch not lane-dependent is decided alike everywhere, as is one decided without
            // a vote (`masked_skip`); a lane-dependent one without a plan keeps its workgroup
            // vote.)
            Ok(Need::Branch) if !divergent.contains(&r.pc) || plan.contains_key(&r.pc) || taken_always => {}
            Ok(Need::Branch) => {
                let i = code.iter().position(|x| x.pc == r.pc).unwrap_or(0);
                if !(crate::translate::masked_skip_on() && crate::translate::masked_skip(code, i).is_some()) {
                    return Err("nested workgroup vote");
                }
            }
            Err(w) => return Err(w),
        }
    }
    if !defs.is_empty() {
        let live = match live_cache.get(&t) {
            Some(l) => *l,
            None => {
                let m = crate::wavemask::live_before(code, wave64, &[t]);
                let l = m.get(&t).copied().unwrap_or([false; 129]);
                live_cache.insert(t, l);
                l
            }
        };
        if defs.iter().any(|&d| live[d]) {
            return Err("scalar writes live after the region");
        }
    }
    Ok(if taken_always { Form::Always(true) } else { Form::Subgroup })
}

enum Need {
    Nothing,
    /// A workgroup barrier in lockstep mode (LDS ordering, wave64 lane reads, s_barrier).
    Sync,
    /// A conditional branch (lane-dependent ones are looked up in the plan).
    Branch,
}

const SCC: usize = 128;

fn def(defs: &mut Vec<usize>, op: u16, w: u16) {
    if op < 128 && op != crate::OP_NULL {
        defs.extend((op..(op + w).min(128)).map(usize::from));
    }
}

/// What an instruction of the region needs, and the scalar registers it may write (into
/// `defs`, conservatively: SCC by every SALU instruction, the whole width). Err: an effect a
/// lane mask does not stop, or an instruction not recognized.
fn region_inst(ins: &Inst, wave64: bool, defs: &mut Vec<usize>) -> Result<Need, &'static str> {
    let name = ins.base_name().ok_or("unknown instruction")?;
    let mw = if wave64 { 2 } else { 1 };
    let w = |n: &str| if n.ends_with("_b64") || n.ends_with("_u64") || n.ends_with("_i64") { 2 } else { 1 };
    match ins.enc {
        Enc::Sop1 => {
            if name.starts_with("s_movrel") || name.starts_with("s_setpc") || name.starts_with("s_swappc") || name.starts_with("s_rfe") || name.starts_with("s_cbranch_join") {
                return Err("control or relative addressing");
            }
            let dw = if name.starts_with("s_bcnt") || name.starts_with("s_ff") || name.starts_with("s_flbit") { 1 } else { w(name) };
            def(defs, ins.sdst(), dw);
            if name.contains("saveexec") || name.contains("wrexec") {
                def(defs, crate::OP_EXEC_LO, mw);
            }
            defs.push(SCC);
            Ok(Need::Nothing)
        }
        Enc::Sop2 => {
            def(defs, ins.sdst(), w(name));
            defs.push(SCC);
            Ok(Need::Nothing)
        }
        Enc::Sopc => {
            defs.push(SCC);
            Ok(Need::Nothing)
        }
        Enc::Sopk => {
            if name.starts_with("s_setreg") || name.starts_with("s_call") || name.starts_with("s_subvector") {
                return Err("mode change, call or vector loop");
            }
            if name.starts_with("s_waitcnt") || name.starts_with("s_version") {
                return Ok(Need::Nothing);
            }
            if !name.starts_with("s_cmpk") {
                def(defs, ins.sdst(), 1);
            }
            defs.push(SCC);
            Ok(Need::Nothing)
        }
        Enc::Sopp => match name {
            "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_waitcnt_depctr" | "s_setprio" | "s_icache_inv" | "s_round_mode" | "s_denorm_mode" | "s_code_end" | "s_wakeup" | "s_sleep" | "s_branch" => {
                // (s_round_mode / s_denorm_mode change the float mode: see below.)
                if matches!(name, "s_round_mode" | "s_denorm_mode") {
                    return Err("mode change");
                }
                Ok(Need::Nothing)
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz" => Ok(Need::Branch),
            "s_barrier" => Ok(Need::Sync),
            _ => Err("program end, message or other side effect"),
        },
        Enc::Smem => {
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") {
                let n = [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map(|x| x.1).unwrap_or(1);
                def(defs, ins.sdst(), n);
                Ok(Need::Nothing)
            } else if name.starts_with("s_memtime") || name.starts_with("s_memrealtime") {
                def(defs, ins.sdst(), 2);
                Ok(Need::Nothing)
            } else {
                Err("scalar store, atomic or cache control")
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc | Enc::Vintrp => {
            if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                // (A wave64 lane read is an exchange: a workgroup barrier.)
                def(defs, ins.vdst(), 1);
                return Ok(Need::Sync);
            }
            if name == "v_writelane_b32" {
                return Err("v_writelane (ignores EXEC)");
            }
            if name.starts_with("v_movrel") {
                return Err("relative addressing");
            }
            // Mask writes: compares, carry-outs (to VCC or a VOP3 SGPR pair), v_cmpx to EXEC.
            if name.starts_with("v_cmpx") {
                def(defs, crate::OP_EXEC_LO, mw);
            } else if name.starts_with("v_cmp") {
                match ins.enc {
                    Enc::Vopc => def(defs, ins.sdwa_sdst().unwrap_or(crate::OP_VCC_LO), mw),
                    _ => def(defs, ins.vdst(), mw),
                }
            }
            if ins.enc == Enc::Vop3 && ins.is_vop3b() {
                def(defs, ins.vop3_sdst(), mw);
            }
            if ins.enc == Enc::Vop2 && (name.contains("_co") || name.contains("_ci")) {
                def(defs, crate::OP_VCC_LO, mw);
            }
            Ok(Need::Nothing)
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => Ok(Need::Nothing),
        Enc::Ds => {
            if ins.ds_gds() {
                Err("GDS")
            } else {
                Ok(Need::Sync)
            }
        }
        _ => Err("export or unknown encoding"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // gfx10 words (hand-encoded, synthetic programs).
    const SAVE_EXEC: u32 = 0xBE82_047E; // s_mov_b64 s[2:3], exec
    const CMPX: u32 = 0x7DA2_0000; // v_cmpx_lt_u32 s0, v0 (lane-dependent EXEC)
    const SLOAD: [u32; 2] = [0xF420_0502, 0xFA00_0000]; // s_buffer_load_dword s20, s[4:7], 0
    const VMOV_V1_S20: u32 = 0x7E02_0214; // v_mov_b32 v1, s20
    const VMOV_V2_S20: u32 = 0x7E04_0214; // v_mov_b32 v2, s20
    const RESTORE: u32 = 0xBEFE_0402; // s_mov_b64 exec, s[2:3]
    const DS_WRITE: [u32; 2] = [0xD834_0000, 0x0000_0100]; // ds_write_b32 v0, v1
    const END: u32 = 0xBF81_0000; // s_endpgm

    fn sopp(op: u32, from_pc: u32, to: u32) -> u32 {
        0xBF80_0000 | op << 16 | ((to as i32 - from_pc as i32 - 4) / 4) as u16 as u32
    }

    fn plan_of(words: &[u32]) -> (Vec<Inst>, HashMap<u32, Form>, HashSet<u32>) {
        let code = crate::decode_program(words).unwrap();
        let div = crate::uniform::analyze(&code).divergent_branches;
        let p = plan(&code, true, true, &div);
        (code, p, div)
    }

    /// An EXEC-masked region whose scalar load is dead after it: each subgroup decides.
    #[test]
    fn dead_scalar_region_is_decided_per_subgroup() {
        let w = [SAVE_EXEC, CMPX, sopp(8, 0x08, 0x18), SLOAD[0], SLOAD[1], VMOV_V1_S20, RESTORE, END];
        let (_, p, div) = plan_of(&w);
        assert!(div.contains(&0x08), "the execz branch is lane-dependent");
        assert_eq!(p.get(&0x08), Some(&Form::Subgroup));
        // A dispatcher translation keeps the vote.
        let code = crate::decode_program(&w).unwrap();
        assert!(plan(&code, true, false, &div).is_empty());
    }

    /// The scalar the region loads is read after it: a subgroup that skipped would lack it.
    #[test]
    fn live_scalar_write_keeps_the_vote() {
        let w = [SAVE_EXEC, CMPX, sopp(8, 0x08, 0x18), SLOAD[0], SLOAD[1], VMOV_V1_S20, RESTORE, VMOV_V2_S20, END];
        let (code, p, div) = plan_of(&w);
        assert_eq!(p.get(&0x08), None);
        let k = code.iter().position(|i| i.pc == 0x08).unwrap();
        assert_eq!(why_not(&code, k, true, true, &div, &p), "scalar writes live after the region");
    }

    /// LDS in the region is ordered with workgroup barriers: the vote stays.
    #[test]
    fn lds_in_the_region_keeps_the_vote() {
        let w = [SAVE_EXEC, CMPX, sopp(8, 0x08, 0x18), DS_WRITE[0], DS_WRITE[1], VMOV_V1_S20, RESTORE, END];
        let (_, p, _) = plan_of(&w);
        assert_eq!(p.get(&0x08), None);
    }

    /// execnz past a region that only writes dead scalars: taken always, no vote.
    #[test]
    fn execnz_past_dead_scalars_is_always_taken() {
        let w = [SAVE_EXEC, CMPX, sopp(9, 0x08, 0x18), SLOAD[0], SLOAD[1], VMOV_V1_S20, RESTORE, END];
        let (_, p, _) = plan_of(&w);
        assert_eq!(p.get(&0x08), Some(&Form::Always(true)));
    }

    /// A branch from inside the region to past its end: not a region of its own.
    #[test]
    fn branch_out_of_the_region_keeps_the_vote() {
        let w = [SAVE_EXEC, CMPX, sopp(8, 0x08, 0x14), sopp(2, 0x0c, 0x18), VMOV_V1_S20, RESTORE, END];
        let (_, p, _) = plan_of(&w);
        assert_eq!(p.get(&0x08), None);
    }
}
