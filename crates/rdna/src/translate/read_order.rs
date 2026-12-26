//! Reads after a wait (`tr_set::READ_ORDER`): which `s_waitcnt vmcnt(0)` waits must be acquires.
//!
//! On the console `s_waitcnt vmcnt(0)` returns once every earlier vector memory access of the wave
//! has completed, so a load issued after it reads memory no earlier than an ordered read before it
//! (a GLC load, or an atomic that returns the value it replaced). One group polls another's status
//! word, then reads the sums published with it. SPIR-V has no counter. We drop `s_waitcnt`, so
//! nothing stops the driver or the card from reading the sums before the status. The release side
//! (`s_waitcnt_vscnt`, alu.rs) is translated already.
//!
//! Only a hand-over needs the acquire. The value of an ordered read must decide a branch with
//! another ordered read behind it, either:
//! - where the branch leaves a loop that holds an ordered read (a poll that spins until a status
//!   is set, a walk up a tree that stops at the first arrival), or
//! - where the value is a returning atomic's (a ticket: the last group reads what the others
//!   published).
//!
//! The acquires are then the vmcnt(0) waits before that branch at which such a read may still be
//! outstanding. A GLC value that only feeds arithmetic hands nothing over, and its waits stay free.

use crate::{Enc, Inst};
use std::collections::{BTreeSet, HashMap};

/// Register keys: SGPR codes 0..128 (VCC 106/107, M0 124, EXEC 126/127), SCC 128, VGPRs 256..512.
const KEYS: usize = 512;
const WORDS: usize = KEYS / 64;
const SCC: u16 = 128;
type Set = [u64; WORDS];

fn add(s: &mut Set, k: u16) {
    if (k as usize) < KEYS {
        s[k as usize / 64] |= 1 << (k % 64);
    }
}

fn hits(a: &Set, b: &Set) -> bool {
    a.iter().zip(b).any(|(x, y)| x & y != 0)
}

/// An operand code as a key: SGPRs, VCC, M0, EXEC and VGPRs (constants and literals: none).
fn key(code: u16) -> Option<u16> {
    match code {
        0..=127 => Some(code),
        crate::OP_SCC => Some(SCC),
        256..=511 => Some(code),
        _ => None,
    }
}

/// Adds `code` (and the next register for a 64-bit operand) to `s`.
fn operand(s: &mut Set, code: u16, wide: bool) {
    if let Some(k) = key(code) {
        add(s, k);
        if wide && k != SCC {
            add(s, k + 1);
        }
    }
}

/// A GLC load, or an atomic returning the value it replaced, of a buffer or a global address.
pub(crate) fn is_ordered_read(ins: &Inst) -> bool {
    let name = ins.base_name().unwrap_or("");
    matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat) && ins.glc() && (name.contains("load") || name.contains("atomic"))
}

/// `s_waitcnt` with vmcnt 0 (SIMM16 bits 3:0 and 15:14), or `s_waitcnt_vmcnt null, 0`.
pub(crate) fn is_vm_wait(ins: &Inst) -> bool {
    match ins.name() {
        Some("s_waitcnt") => ins.simm16() & 0xC00F == 0,
        Some("s_waitcnt_vmcnt") => ins.sdst() == crate::OP_NULL && ins.simm16() == 0,
        _ => false,
    }
}

fn is_memory(ins: &Inst) -> bool {
    matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Global | Enc::Flat | Enc::Scratch | Enc::Ds | Enc::Smem)
}

/// The registers an instruction reads (as far as values flow: memory addresses are left out by
/// the caller, a memory read's result being the memory's value).
fn reads(ins: &Inst) -> Set {
    let mut s = [0; WORDS];
    let name = ins.base_name().unwrap_or("");
    let wide = name.contains("64");
    match ins.enc {
        Enc::Vop1 => operand(&mut s, ins.src(0), wide),
        Enc::Vop2 | Enc::Vopc => {
            operand(&mut s, ins.src(0), wide);
            operand(&mut s, ins.src(1), wide);
            if name.starts_with("v_cndmask") || name.starts_with("v_addc") || name.starts_with("v_subb") {
                operand(&mut s, crate::OP_VCC_LO, true);
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            for i in 0..3 {
                operand(&mut s, ins.src(i), wide);
            }
        }
        Enc::Sop1 => {
            operand(&mut s, ins.ssrc0(), wide);
            if name.starts_with("s_cmov") {
                add(&mut s, SCC);
            }
        }
        Enc::Sop2 => {
            operand(&mut s, ins.ssrc0(), wide);
            operand(&mut s, ins.ssrc1(), wide);
            if name.starts_with("s_cselect") || name.starts_with("s_addc") || name.starts_with("s_subb") {
                add(&mut s, SCC);
            }
        }
        Enc::Sopc => {
            operand(&mut s, ins.ssrc0(), wide);
            operand(&mut s, ins.ssrc1(), wide);
        }
        Enc::Sopk => operand(&mut s, ins.sdst(), false),
        Enc::Sopp => match name {
            "s_cbranch_scc0" | "s_cbranch_scc1" => add(&mut s, SCC),
            "s_cbranch_vccz" | "s_cbranch_vccnz" => operand(&mut s, crate::OP_VCC_LO, true),
            "s_cbranch_execz" | "s_cbranch_execnz" => operand(&mut s, crate::OP_EXEC_LO, true),
            _ => {}
        },
        _ => {}
    }
    s
}

/// The registers an instruction writes.
fn writes(ins: &Inst) -> Set {
    let mut s = [0; WORDS];
    let name = ins.base_name().unwrap_or("");
    let wide = name.contains("64");
    match ins.enc {
        Enc::Vopc => {
            operand(&mut s, crate::OP_VCC_LO, true);
            if name.starts_with("v_cmpx") {
                operand(&mut s, crate::OP_EXEC_LO, true);
            }
        }
        Enc::Vop1 | Enc::Vop3 if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") => operand(&mut s, ins.vdst(), false),
        Enc::Vop3 if name.starts_with("v_cmp") => {
            operand(&mut s, ins.vdst(), true);
            if name.starts_with("v_cmpx") {
                operand(&mut s, crate::OP_EXEC_LO, true);
            }
        }
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            if !name.starts_with("s_cmpk") {
                operand(&mut s, ins.sdst(), wide);
            }
            if name.contains("saveexec") {
                operand(&mut s, crate::OP_EXEC_LO, true);
            }
            if ins.enc != Enc::Sop1 || name.starts_with("s_not") || name.contains("saveexec") || name.starts_with("s_bcnt") || name.starts_with("s_wqm") || name.starts_with("s_abs") || name.starts_with("s_quadmask") {
                if !(name.starts_with("s_cselect") || name.starts_with("s_movk") || name.starts_with("s_pack") || name.starts_with("s_mul_i32")) {
                    add(&mut s, SCC);
                }
            }
        }
        Enc::Sopc => add(&mut s, SCC),
        Enc::Smem => {
            let n = if name.ends_with("x16") { 16 } else if name.ends_with("x8") { 8 } else if name.ends_with("x4") { 4 } else if name.ends_with("x2") { 2 } else { 1 };
            for r in 0..n {
                operand(&mut s, ins.sdst() + r, false);
            }
        }
        _ => {
            if let Some((defs, _)) = super::vgpr_defs(ins) {
                for v in defs {
                    add(&mut s, crate::OP_VGPR0 + v);
                }
            }
            if ins.is_vop3b() {
                operand(&mut s, ins.vop3_sdst(), true);
            } else if ins.enc == Enc::Vop2 && (name.starts_with("v_addc") || name.starts_with("v_subb") || name.starts_with("v_add_co") || name.starts_with("v_sub_co") || name.starts_with("v_subrev_co")) {
                operand(&mut s, crate::OP_VCC_LO, true);
            }
        }
    }
    s
}

/// Each instruction's successors (indices), or None where the program moves the program counter
/// through registers (no graph: then every vmcnt(0) wait may follow an ordered read).
fn successors(code: &[Inst]) -> Option<Vec<Vec<usize>>> {
    if code.iter().any(crate::pcflow::is_pc_op) {
        return None;
    }
    let at: HashMap<u32, usize> = code.iter().enumerate().map(|(i, x)| (x.pc, i)).collect();
    Some(
        code.iter()
            .enumerate()
            .map(|(i, ins)| {
                let next = (i + 1 < code.len()).then_some(i + 1);
                if ins.is_endpgm() {
                    return vec![];
                }
                match (ins.name(), ins.branch_target().and_then(|t| at.get(&t).copied())) {
                    (Some("s_branch"), Some(t)) => vec![t],
                    (_, Some(t)) => next.into_iter().chain([t]).collect(),
                    _ => next.into_iter().collect(),
                }
            })
            .collect(),
    )
}

/// Strongly connected components (iterative Tarjan): instructions of one loop share a number.
fn components(succ: &[Vec<usize>]) -> Vec<usize> {
    let n = succ.len();
    let (mut index, mut low, mut comp) = (vec![usize::MAX; n], vec![0; n], vec![usize::MAX; n]);
    let (mut on, mut stack, mut next, mut count) = (vec![false; n], Vec::new(), 0, 0);
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut frames = vec![(root, 0usize)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        while let Some(&mut (v, ref mut e)) = frames.last_mut() {
            if let Some(&w) = succ[v].get(*e) {
                *e += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on[w] = true;
                    frames.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                frames.pop();
                if let Some(&(p, _)) = frames.last() {
                    low[p] = low[p].min(low[v]);
                }
                if low[v] == index[v] {
                    while let Some(w) = stack.pop() {
                        on[w] = false;
                        comp[w] = count;
                        if w == v {
                            break;
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    comp
}

/// The pcs of the vmcnt(0) waits that must be acquires (see the module's doc).
pub fn acquire_waits(code: &[Inst]) -> BTreeSet<u32> {
    let mut waits = BTreeSet::new();
    if !code.iter().any(is_ordered_read) {
        return waits;
    }
    let Some(succ) = successors(code) else {
        waits.extend(code.iter().filter(|i| is_vm_wait(i)).map(|i| i.pc));
        return waits;
    };
    let n = code.len();
    let ordered: Vec<bool> = code.iter().map(is_ordered_read).collect();
    let mut pred = vec![Vec::new(); n];
    for (i, s) in succ.iter().enumerate() {
        for &j in s {
            pred[j].push(i);
        }
    }
    // Forward: an ordered read may be outstanding on entry (no vmcnt(0) wait since).
    let mut pending = vec![false; n];
    let mut work: Vec<usize> = (0..n).filter(|&i| ordered[i]).flat_map(|i| succ[i].clone()).collect();
    while let Some(i) = work.pop() {
        if std::mem::replace(&mut pending[i], true) {
            continue;
        }
        if !is_vm_wait(&code[i]) {
            work.extend(&succ[i]);
        }
    }
    // Backward: an ordered read can follow the instruction.
    let mut ahead = vec![false; n];
    let mut work: Vec<usize> = (0..n).filter(|&i| ordered[i]).flat_map(|i| pred[i].clone()).collect();
    while let Some(i) = work.pop() {
        if !std::mem::replace(&mut ahead[i], true) {
            work.extend(&pred[i]);
        }
    }
    // Forward: the registers that may hold a value derived from an ordered read's result.
    let (r, w): (Vec<Set>, Vec<Set>) = code.iter().map(|i| (reads(i), writes(i))).unzip();
    let memory: Vec<bool> = code.iter().map(is_memory).collect();
    let flow = |seed: &dyn Fn(usize) -> bool| {
        let mut taint = vec![[0u64; WORDS]; n];
        let mut queued = vec![false; n];
        let mut work: Vec<usize> = (0..n).filter(|&i| seed(i)).collect();
        work.iter().for_each(|&i| queued[i] = true);
        while let Some(i) = work.pop() {
            queued[i] = false;
            let passes = seed(i) || !memory[i] && hits(&taint[i], &r[i]);
            let mut out = taint[i];
            for k in 0..WORDS {
                out[k] = if passes { out[k] | w[i][k] } else { out[k] & !w[i][k] };
            }
            for &j in &succ[i] {
                let mut grew = false;
                for k in 0..WORDS {
                    if out[k] & !taint[j][k] != 0 {
                        taint[j][k] |= out[k];
                        grew = true;
                    }
                }
                if grew && !queued[j] {
                    queued[j] = true;
                    work.push(j);
                }
            }
        }
        taint
    };
    let taint = flow(&|i| ordered[i]);
    let atomic = flow(&|i| ordered[i] && code[i].base_name().is_some_and(|x| x.contains("atomic")));
    let comp = components(&succ);
    // Loops that hold an ordered read (one with a successor in its own component).
    let polls: std::collections::HashSet<usize> = (0..n).filter(|&i| ordered[i] && succ[i].iter().any(|&j| comp[j] == comp[i])).map(|i| comp[i]).collect();
    let mut seen = vec![false; n];
    for i in 0..n {
        if succ[i].len() < 2 || !ahead[i] {
            continue;
        }
        let exits = polls.contains(&comp[i]) && succ[i].iter().any(|&j| comp[j] != comp[i]) && hits(&taint[i], &r[i]);
        if !(exits || hits(&atomic[i], &r[i])) {
            continue;
        }
        // Back to the nearest vmcnt(0) wait on each path: those an ordered read may be outstanding at.
        let mut work = vec![i];
        while let Some(at) = work.pop() {
            for &p in &pred[at] {
                if std::mem::replace(&mut seen[p], true) {
                    continue;
                }
                if is_vm_wait(&code[p]) {
                    if pending[p] {
                        waits.insert(code[p].pc);
                    }
                } else {
                    work.push(p);
                }
            }
        }
    }
    waits
}

#[cfg(test)]
mod tests {
    use super::acquire_waits;
    use crate::asm::{Asm, Src::*};

    fn program(f: impl FnOnce(&mut Asm)) -> Vec<crate::Inst> {
        let mut a = Asm::new();
        f(&mut a);
        a.end();
        crate::decode_program(&a.words()).unwrap()
    }

    fn glc_load(a: &mut Asm, v: u16) {
        a.mubuf("buffer_load_dword", v, 0, 4, I(0), 0, true, false);
        a.glc();
    }

    /// A poll: the status word is read GLC until it is set, then the sums (GLC) behind it: the
    /// wait in the loop is the acquire (pc 8), the last one (nothing ordered behind it) is not.
    #[test]
    fn a_poll_loops_wait_before_its_exit_is_an_acquire() {
        let code = program(|a| {
            glc_load(a, 1); // 0
            a.sopp("s_waitcnt", 0); // 8
            a.vop1("v_readfirstlane_b32", 8, V(1)); // 12
            a.sopc("s_cmp_eq_u32", S(8), I(0)); // 16
            a.sopp("s_cbranch_scc1", (-6i16) as u16); // 20 -> 0
            glc_load(a, 2); // 24
            a.sopp("s_waitcnt", 0); // 32
        });
        assert_eq!(code[4].branch_target(), Some(0));
        assert_eq!(acquire_waits(&code).into_iter().collect::<Vec<_>>(), [8]);
    }

    /// A ticket: the group whose returning atomic gives the last count reads what the others
    /// published: the wait after the atomic is the acquire.
    #[test]
    fn a_returning_atomics_decision_makes_its_wait_an_acquire() {
        let code = program(|a| {
            a.mubuf("buffer_atomic_add", 1, 0, 4, I(0), 0, true, false); // 0
            a.glc();
            a.sopp("s_waitcnt", 0); // 8
            a.vop1("v_readfirstlane_b32", 8, V(1)); // 12
            a.sopc("s_cmp_eq_u32", S(8), I(3)); // 16
            a.sopp("s_cbranch_scc0", 3); // 20 -> 36
            glc_load(a, 2); // 24
            a.sopp("s_waitcnt", 0); // 32
        });
        assert_eq!(code[4].branch_target(), Some(36));
        assert_eq!(acquire_waits(&code).into_iter().collect::<Vec<_>>(), [8]);
    }

    /// A GLC value that only feeds arithmetic, or a loop whose exit doesn't depend on an
    /// ordered read, hands nothing over: no acquire.
    #[test]
    fn a_glc_value_deciding_nothing_needs_no_acquire() {
        let arithmetic = program(|a| {
            glc_load(a, 1);
            a.sopp("s_waitcnt", 0);
            a.vop2("v_add_u32", 3, V(1), 1);
            glc_load(a, 2);
            a.sopp("s_waitcnt", 0);
        });
        assert!(acquire_waits(&arithmetic).is_empty());
        let counted = program(|a| {
            glc_load(a, 1); // 0
            a.sopp("s_waitcnt", 0); // 8
            a.sop2("s_add_u32", 9, S(9), I(1)); // 12
            a.sopc("s_cmp_lt_u32", S(9), I(4)); // 16
            a.sopp("s_cbranch_scc1", (-6i16) as u16); // 20 -> 0
            glc_load(a, 2); // 24
        });
        assert!(acquire_waits(&counted).is_empty(), "the exit depends on a counter, not on the read");
    }

    /// With `read_order` the poll's wait is a device-scope acquire in the SPIR-V (one memory
    /// barrier more, with Acquire semantics), without it nothing changes; a program without an
    /// ordered read translates the same either way.
    #[test]
    fn the_acquire_wait_is_a_device_memory_barrier_only_with_read_order() {
        use super::super::{translate, tr_set, ResSpec};
        let poll = program(|a| {
            glc_load(a, 1);
            a.sopp("s_waitcnt", 0);
            a.vop1("v_readfirstlane_b32", 8, V(1));
            a.sopc("s_cmp_eq_u32", S(8), I(0));
            a.sopp("s_cbranch_scc1", (-6i16) as u16);
            glc_load(a, 2);
            a.sopp("s_waitcnt", 0);
            a.mubuf("buffer_store_dword", 2, 0, 4, I(0), 4, true, false);
        });
        let barriers = |o: &super::super::Output| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            let acquire = rspirv::spirv::MemorySemantics::ACQUIRE.bits();
            let consts: std::collections::HashMap<u32, u32> = m
                .types_global_values
                .iter()
                .filter(|i| i.class.opcode == rspirv::spirv::Op::Constant)
                .filter_map(|i| Some((i.result_id?, match i.operands.first()? { rspirv::dr::Operand::LiteralBit32(v) => *v, _ => return None })))
                .collect();
            m.functions
                .iter()
                .flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))
                .filter(|i| i.class.opcode == rspirv::spirv::Op::MemoryBarrier)
                // (rspirv reads OpMemoryBarrier's semantics as IdMemorySemantics, not IdRef.)
                .filter(|i| matches!(i.operands.get(1), Some(rspirv::dr::Operand::IdMemorySemantics(id) | rspirv::dr::Operand::IdRef(id)) if consts.get(id).is_some_and(|v| v & acquire != 0 && v & 0x8 == 0)))
                .count()
        };
        let plan = crate::analysis::analyze(&poll, 8, 0);
        let mut spec = super::super::tests::cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.tr_set = tr_set::GIVEN;
        let off = translate(&poll, &plan, &spec).unwrap();
        spec.tr_set = tr_set::GIVEN | tr_set::READ_ORDER;
        let on = translate(&poll, &plan, &spec).unwrap();
        assert_eq!((barriers(&off), barriers(&on)), (0, 1), "acquire-only device barriers without and with read_order");
    }
}
