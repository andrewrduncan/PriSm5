//! Control transfers through the program counter: `s_swappc_b64` (a call through an address in
//! SGPRs), `s_setpc_b64` (a return, or a computed jump such as a jump table's) and `s_call_b64`
//! (a relative call).
//!
//! A program's callees are linked into its instruction list by [`link`]: each at its byte
//! offset from the program's first instruction (wrapping for code before it), so `s_getpc_b64`
//! inside it and the return addresses the calls leave keep their values relative to the program.
//! [`PcFlow`] gives the analyses and the translator the extra block starts and the successors of
//! these instructions. Which callee a call reaches is only known when the program runs, so a
//! call's successors are all linked callees, and a computed jump's are every return point, its
//! target when `s_getpc_b64` plus a constant gives it, and every instruction after an
//! unconditional transfer (where a jump table's cases start).

use crate::{decode_program, DecodeError, Enc, Inst};
use std::collections::BTreeSet;

/// Whether `ins` moves the program counter other than by a relative branch.
pub fn is_pc_op(ins: &Inst) -> bool {
    matches!(ins.name(), Some("s_swappc_b64" | "s_setpc_b64")) && ins.enc == Enc::Sop1 || ins.enc == Enc::Sopk && ins.name() == Some("s_call_b64")
}

/// The SGPR number of the null register (a destination nothing keeps).
const NULL: u16 = 125;

/// `s_swappc_b64` whose destination is the null register: the return address is not kept, so it
/// is a jump through its pair as `s_setpc_b64` is (a called function's return written that way:
/// Wolverine's ray programs' material functions, `s_swappc_b64 null, s[14:15]`).
pub fn is_swap_jump(ins: &Inst) -> bool {
    ins.enc == Enc::Sop1 && ins.name() == Some("s_swappc_b64") && ins.sdst() == NULL
}

/// `s_setpc_b64`, or an `s_swappc_b64` that keeps no return address (`is_swap_jump`).
pub fn is_setpc(ins: &Inst) -> bool {
    ins.enc == Enc::Sop1 && ins.name() == Some("s_setpc_b64") || is_swap_jump(ins)
}

/// A call through an SGPR pair: `s_swappc_b64` that keeps its return address.
pub fn is_call(ins: &Inst) -> bool {
    ins.enc == Enc::Sop1 && ins.name() == Some("s_swappc_b64") && !is_swap_jump(ins)
}

/// `s_call_b64`'s target (pc + 4 + simm16 * 4).
pub fn call_target(ins: &Inst) -> Option<u32> {
    (ins.enc == Enc::Sopk && ins.name() == Some("s_call_b64")).then(|| ins.pc.wrapping_add(4).wrapping_add((4 * (ins.simm16() as i16) as i32) as u32))
}

/// Where an instruction's code ends (the next instruction's pc when contiguous).
fn end_pc(ins: &Inst) -> u32 {
    ins.pc.wrapping_add(4 * ins.len as u32)
}

#[derive(Clone, Debug, Default)]
pub struct PcFlow {
    /// Pcs that start blocks because of the program-counter instructions.
    pub starts: BTreeSet<u32>,
    /// First instruction of each linked callee (where the pcs jump).
    pub regions: Vec<u32>,
    /// Return points: the instruction after each call.
    pub returns: Vec<u32>,
    /// Instructions after an unconditional transfer (possible jump-table cases).
    pub after_jumps: Vec<u32>,
    /// `s_setpc_b64` pcs whose target `s_getpc_b64` plus a constant gives.
    pub static_jumps: Vec<(u32, u32)>,
    /// Returns: `s_setpc_b64` pcs in a linked callee through the pair its calls left the
    /// return address in, which nothing in the callee writes, and the points after those calls.
    pub returns_to: Vec<(u32, Vec<u32>)>,
}

impl PcFlow {
    /// The program's flow, or None when it has no program-counter instruction.
    pub fn of(code: &[Inst]) -> Option<PcFlow> {
        if !code.iter().any(is_pc_op) {
            return None;
        }
        let mut f = PcFlow::default();
        for (k, ins) in code.iter().enumerate() {
            let next = code.get(k + 1);
            if k > 0 && end_pc(&code[k - 1]) != ins.pc {
                f.regions.push(ins.pc);
                f.starts.insert(ins.pc);
            }
            let name = ins.name().unwrap_or("");
            let call = is_call(ins) || call_target(ins).is_some();
            let jump = is_setpc(ins) || name == "s_branch" || ins.is_endpgm();
            if let Some(n) = next.filter(|n| n.pc == end_pc(ins)) {
                if call {
                    f.returns.push(n.pc);
                    f.starts.insert(n.pc);
                }
                if jump {
                    f.after_jumps.push(n.pc);
                    f.starts.insert(n.pc);
                }
            }
            if let Some(t) = call_target(ins) {
                f.starts.insert(t);
            }
            if is_setpc(ins) {
                if let Some(t) = static_target(code, k) {
                    f.static_jumps.push((ins.pc, t));
                    f.starts.insert(t);
                }
            }
        }
        // (A callee's code runs from its first instruction to the next callee's; one that keeps
        // the pair its calls wrote returns through it to those calls only, rather than to
        // every point a computed jump could reach, whose states would mix with its own.)
        let bounds: Vec<usize> = code.iter().enumerate().filter(|(_, i)| f.regions.contains(&i.pc)).map(|(k, _)| k).chain([code.len()]).collect();
        for w in bounds.windows(2) {
            let body = &code[w[0]..w[1]];
            for ins in body.iter().filter(|i| is_setpc(i)) {
                let pair = ins.ssrc0();
                if f.static_jumps.iter().any(|(p, _)| *p == ins.pc) || body.iter().any(|i| may_write(i, pair) || may_write(i, pair + 1)) {
                    continue;
                }
                let to: Vec<u32> = code
                    .iter()
                    .zip(code.iter().skip(1))
                    .filter(|(c, n)| is_call(c) && c.sdst() == pair && n.pc == end_pc(c))
                    .map(|(_, n)| n.pc)
                    .collect();
                if !to.is_empty() {
                    f.returns_to.push((ins.pc, to));
                }
            }
        }
        f.starts.retain(|s| code.iter().any(|i| i.pc == *s));
        Some(f)
    }

    /// Successor pcs of a program-counter instruction (`next`: the pc after it in the list),
    /// or None for other instructions.
    pub fn successors(&self, ins: &Inst, next: Option<u32>) -> Option<Vec<u32>> {
        if !is_pc_op(ins) {
            return None;
        }
        if let Some(t) = call_target(ins) {
            return Some(vec![t]);
        }
        Some(if is_call(ins) {
            // No callee linked: the call is skipped (its return point follows).
            if self.regions.is_empty() { next.into_iter().collect() } else { self.regions.clone() }
        } else if let Some(&(_, t)) = self.static_jumps.iter().find(|(p, _)| *p == ins.pc) {
            vec![t]
        } else if let Some((_, to)) = self.returns_to.iter().find(|(p, _)| *p == ins.pc) {
            to.clone()
        } else {
            let mut v: Vec<u32> = self.returns.iter().chain(&self.after_jumps).copied().collect();
            v.sort_unstable();
            v.dedup();
            v
        })
    }
}

/// Whether `ins` may write SGPR `r` (more often than it does: a scalar destination taken two
/// wide, a load's as sixteen, a VOP3's either field).
fn may_write(ins: &Inst, r: u16) -> bool {
    let within = |d: u16, n: u16| (d..d + n).contains(&r);
    match ins.enc {
        Enc::Sop1 if matches!(ins.name(), Some("s_setpc_b64" | "s_rfe_b64")) || is_swap_jump(ins) => false,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => within(ins.sdst(), 2),
        Enc::Smem => within(ins.sdst(), 16),
        Enc::Vop3 | Enc::Vop3p => within(ins.vdst(), 2) || within(ins.sdst(), 2),
        Enc::Vop1 => ins.name().is_some_and(|n| n.starts_with("v_readfirstlane")) && within(ins.vdst(), 1),
        Enc::Vopc => within(crate::OP_VCC_LO, 2) || ins.sdwa_sdst().is_some_and(|d| within(d, 2)),
        _ => false,
    }
}

/// The target of the `s_setpc_b64` at index `k` when the instructions just before it make its
/// address from `s_getpc_b64` plus or minus a constant (`s_add_u32` / `s_sub_u32` of the low
/// half, `s_addc_u32` / `s_subb_u32` of the high half by 0), with nothing else writing the pair.
fn static_target(code: &[Inst], k: usize) -> Option<u32> {
    let pair = code[k].ssrc0();
    let mut delta: i64 = 0;
    for j in (k.saturating_sub(8)..k).rev() {
        let i = &code[j];
        let name = i.name().unwrap_or("");
        let writes = |r: u16| match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
                let d = i.sdst();
                let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
                d == r || wide && d + 1 == r
            }
            Enc::Smem => {
                let d = i.sdst();
                let n = match name.rsplit("dwordx").next().and_then(|s| s.parse::<u16>().ok()) {
                    Some(n) if name.contains("dwordx") => n,
                    _ => 1,
                };
                (d..d + n).contains(&r)
            }
            _ => false,
        };
        if name == "s_getpc_b64" && i.sdst() == pair {
            return Some((end_pc(i) as i64 + delta) as u32);
        }
        if i.enc == Enc::Sop2 && i.sdst() == pair && i.ssrc0() == pair && matches!(name, "s_add_u32" | "s_sub_u32") {
            let c = i.lit.filter(|_| i.ssrc1() == crate::OP_LITERAL).or_else(|| inline_int(i.ssrc1()))?;
            delta += if name == "s_add_u32" { c as i32 as i64 } else { -(c as i32 as i64) };
            continue;
        }
        if i.enc == Enc::Sop2 && i.sdst() == pair + 1 && i.ssrc0() == pair + 1 && matches!(name, "s_addc_u32" | "s_subb_u32") && inline_int(i.ssrc1()).is_some() {
            continue;
        }
        if writes(pair) || writes(pair + 1) || is_pc_op(i) || i.branch_target().is_some() {
            return None;
        }
    }
    None
}

/// Value of an inline integer constant operand (128..=208).
fn inline_int(op: u16) -> Option<u32> {
    match op {
        128..=192 => Some((op - 128) as u32),
        193..=208 => Some((-((op - 192) as i32)) as u32),
        _ => None,
    }
}

/// The instructions a function's flow reaches from its first word: fall-through and branch
/// targets, ending at returns and jumps (`s_setpc_b64`, `s_branch`) and program ends, in address
/// order; a jump to an address made from `s_getpc_b64` is followed too (`static_target`; one
/// through a table is not), and so is a call's target within `words`. None when a reached word does
/// not decode, a branch's target lies outside `words`, or the flow runs past their end.
pub fn decode_reachable(words: &[u32]) -> Option<Vec<Inst>> {
    let mut seen = std::collections::BTreeMap::new();
    let mut todo = vec![0usize];
    while let Some(mut i) = todo.pop() {
        while !seen.contains_key(&i) {
            if i >= words.len() {
                return None;
            }
            let inst = crate::decode(words, i).ok()?;
            let next = i + inst.len as usize;
            if let Some(t) = inst.branch_target() {
                // (Backwards too: a loop.)
                let t = t as usize / 4;
                if t >= words.len() {
                    return None;
                }
                todo.push(t);
            }
            let name = inst.name();
            if name == Some("s_call_b64") {
                // (A helper outside `words`, before the function for one, is not followed.)
                todo.extend(usize::try_from(next as i64 + inst.simm16() as i16 as i64).ok().filter(|&t| t < words.len()));
            }
            let computed = is_setpc(&inst);
            let stop = computed || matches!(name, Some("s_branch" | "s_endpgm" | "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end"));
            seen.insert(i, inst);
            if computed {
                let before: Vec<Inst> = seen.range(i.saturating_sub(24)..=i).map(|(_, x)| x.clone()).collect();
                let t = static_target(&before, before.len() - 1).map(|t| t as usize / 4);
                todo.extend(t.filter(|&t| t < words.len()));
            }
            if stop {
                break;
            }
            i = next;
        }
    }
    Some(seen.into_values().collect())
}

/// A called function's words decoded: as one run, else only what its flow reaches (its words go on
/// past its return: its metadata, or other functions' code and data, which may not decode).
pub fn decode_callee(words: &[u32]) -> Result<Vec<Inst>, DecodeError> {
    decode_program(words).or_else(|e| decode_reachable(words).ok_or(e))
}

/// How many of `words` are a called function: up to the last its flow reaches. (It ends in a return,
/// no program end: a scan for one runs on through whatever lies behind it, other functions and data
/// that change with every frame.) None: its flow does not decode.
pub fn callee_words(words: &[u32]) -> Option<usize> {
    decode_reachable(words)?.last().map(|i| end_pc(i) as usize / 4)
}

/// `main` with callee code linked in: each `(offset, words)` decoded with its pcs at `offset`
/// bytes from the program's start (wrapping below it), the list kept in pc order (code below the
/// program, at wrapped pcs, comes last). A callee inside code already listed adds nothing.
pub fn link(main: &[Inst], parts: &[(i64, &[u32])]) -> Result<Vec<Inst>, DecodeError> {
    let decoded = parts.iter().map(|&(o, w)| Ok((o, decode_callee(w)?))).collect::<Result<Vec<_>, DecodeError>>()?;
    let refs: Vec<(i64, &[Inst])> = decoded.iter().map(|(o, p)| (*o, &p[..])).collect();
    link_decoded(main, &refs)
}

/// A block of code as far as it goes: up to its first instruction `leaves` says ends it (a jump
/// or return through a register) when no branch before that leads past it. What follows in memory
/// is no code of the block's. Used for fused front halves (`front_half`) and called functions.
pub fn ends_at_jump(code: &[Inst], leaves: impl Fn(&Inst) -> bool) -> &[Inst] {
    let Some(j) = code.iter().position(leaves) else { return code };
    let end = code[j].pc;
    if code[..j].iter().any(|i| i.branch_target().is_some_and(|t| t > end)) {
        return code;
    }
    &code[..=j]
}

/// A fused front half's own code: up to its jump to the back half (`s_setpc_b64 s[6:7]`,
/// [`ends_at_jump`]). (GT7's tessellated draws' vertex halves are followed by data, read on to
/// the next `s_endpgm`; a word of it decoded as a buffer access with no resource behind it, and
/// every such hull pass was refused.)
pub fn front_half(code: &[Inst]) -> &[Inst] {
    ends_at_jump(code, |i| i.enc == Enc::Sop1 && i.name() == Some("s_setpc_b64") && i.ssrc0() == 6)
}

/// [`link`] with the parts already decoded (pcs from 0): a fused pair's back half, decoded as a
/// program of its own, linked after the front half at its offset.
pub fn link_decoded(main: &[Inst], parts: &[(i64, &[Inst])]) -> Result<Vec<Inst>, DecodeError> {
    let mut out: Vec<Inst> = main.to_vec();
    for &(offset, decoded) in parts {
        let at = offset as i32 as u32;
        if out.iter().any(|i| i.pc == at) {
            continue;
        }
        let mut part = decoded.to_vec();
        for i in &mut part {
            i.pc = i.pc.wrapping_add(at);
        }
        // Drop what overlaps code already listed.
        let (lo, hi) = (at, part.last().map(end_pc).unwrap_or(at));
        if out.iter().any(|i| i.pc < hi && end_pc(i) > lo) {
            let first_clash = part.iter().position(|p| out.iter().any(|i| p.pc < end_pc(i) && end_pc(p) > i.pc));
            if let Some(n) = first_clash {
                part.truncate(n);
            }
        }
        out.extend(part);
        out.sort_by_key(|i| i.pc);
    }
    Ok(out)
}

/// The mark of a joined pair ([`branch_to_back_half`]), in the unused second word of the front
/// half's jump: what the analysis takes for granted of a merged stage it takes of joined pairs alone.
const JOINED: u32 = u32::from_le_bytes(*b"JOIN");

/// Whether `code` is a front half joined with its back half ([`branch_to_back_half`]).
pub fn joined(code: &[Inst]) -> bool {
    code.iter().any(|i| i.w1 == JOINED && (i.name() == Some("s_branch") || i.name() == Some("s_setpc_b64") && i.ssrc0() == 6))
}

/// A fused front half's jumps to its linked back half (`s_setpc_b64 s[6:7]`, the back half's
/// address a merged stage starts with) as the relative branches they amount to, where `target`
/// (the back half's pc) is within an `s_branch`'s reach: with no program-counter instruction left
/// the program is structured (no dispatcher), as real waves need (GT7's text counts its output
/// with wave ballots). The number replaced; the jumps are marked either way ([`joined`]).
pub fn branch_to_back_half(code: &mut [Inst], target: u32) -> usize {
    let mut n = 0;
    for i in code.iter_mut() {
        if !(i.enc == Enc::Sop1 && i.name() == Some("s_setpc_b64") && i.ssrc0() == 6) {
            continue;
        }
        i.w1 = JOINED;
        let words = (target as i64 - (i.pc as i64 + 4)) / 4;
        if target % 4 != 0 || !(i16::MIN as i64..=i16::MAX as i64).contains(&words) {
            continue;
        }
        let Ok(b) = decode_program(&[0xBF82_0000 | (words as i16 as u16 as u32)]) else { continue };
        let Some(mut b) = b.into_iter().next() else { continue };
        b.pc = i.pc;
        b.w1 = JOINED;
        *i = b;
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A front half ends at its jump to the back half; one that branches past the jump keeps
    /// what follows it.
    #[test]
    fn a_front_half_ends_at_its_jump_to_the_back_half() {
        // s_mov_b32 s0, 0; s_setpc_b64 s[6:7]; then data that decodes as buffer_store_byte
        let w = [0xbe80_0380, 0xbe80_2006, 0xe060_0000, 0x8000_0060, 0xbf81_0000];
        let code = crate::decode_program(&w).unwrap();
        assert_eq!(code[1].name(), Some("s_setpc_b64"));
        assert_eq!(front_half(&code).len(), 2);
        // s_cbranch_scc0 over the jump: kept whole.
        let w = [0xbf84_0001, 0xbe80_2006, 0xbe80_0380, 0xbf81_0000];
        let code = crate::decode_program(&w).unwrap();
        assert_eq!(front_half(&code).len(), code.len());
        // No jump: unchanged.
        let w = [0xbe80_0380, 0xbf81_0000];
        assert_eq!(front_half(&crate::decode_program(&w).unwrap()).len(), 2);
    }


    #[test]
    fn a_callee_ends_where_its_flow_does() {
        // s_cbranch_scc0 to 3 ; s_nop ; s_setpc_b64 s[30:31] ; 3: s_nop ; s_setpc_b64 s[30:31]
        let code = [0xBF84_0002, 0xBF80_0000, 0xBE80_201E, 0xBF80_0000, 0xBE80_201E];
        // Behind it: another function, data that is no instruction, the end of a program.
        for behind in [&[0xBF80_0000, 0xBE80_201E, 0xBF81_0000][..], &[0xE403_0010, 0xBF81_0000]] {
            let all = [&code[..], behind].concat();
            assert_eq!(callee_words(&all), Some(5));
            assert_eq!(decode_callee(&all[..5]).unwrap().len(), 5);
        }
        // A function it calls by a relative call lies behind it: 0: s_call_b64 s[2:3], 2 ;
        // 1: s_setpc_b64 s[30:31] ; 2: data ; 3: s_setpc_b64 s[2:3]
        assert_eq!(callee_words(&[0xBB02_0002, 0xBE80_201E, 0xE403_0010, 0xBE80_2002, 0]), Some(4));
        // One before it is not part of its words: 0: s_call_b64 s[2:3], -3 ; 1: s_setpc_b64 s[30:31]
        assert_eq!(callee_words(&[0xBB02_FFFD, 0xBE80_201E, 0xE403_0010]), Some(2));
        assert_eq!(callee_words(&[0xBF80_0000]), None);
    }

    #[test]
    fn a_callee_keeping_its_return_pair_returns_to_its_calls_only() {
        // Caller: 0: s_swappc_b64 s[14:15], s[14:15] ; 4: s_branch to 12 ; 8: s_endpgm (after a
        // jump) ; 12: s_endpgm. Callee at 0x100: s_setpc_b64 s[14:15] (keeps the pair).
        let main = decode_program(&[0xBE8E_210E, 0xBF82_0001, 0xBF81_0000, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        let f = PcFlow::of(&code).unwrap();
        let ret = code.iter().find(|i| i.pc == 0x100).unwrap();
        assert_eq!(f.successors(ret, None), Some(vec![4]));
        // A callee writing the pair first (a computed jump) keeps every possible target.
        let code = link(&main, &[(0x100, &[0xBE8E_0380, 0xBE80_200E][..])]).unwrap();
        let f = PcFlow::of(&code).unwrap();
        let jump = code.iter().find(|i| i.pc == 0x104).unwrap();
        assert_eq!(f.successors(jump, None), Some(vec![4, 8, 12]));
    }

    /// A callee returning by `s_swappc_b64 null, s[14:15]` (no return address kept): a return, so
    /// its flow ends there (the words behind it are data) and it returns to its calls only.
    #[test]
    fn a_swap_into_null_is_a_return() {
        // s_nop ; s_swappc_b64 null, s[14:15] ; a word that is no instruction (Wolverine's).
        let callee = [0xBF80_0000, 0xBEFD_210E, 0xD31E_2C38];
        let got = decode_callee(&callee).unwrap();
        assert_eq!(got.len(), 2);
        assert!(is_swap_jump(&got[1]) && is_setpc(&got[1]) && !is_call(&got[1]));
        let main = decode_program(&[0xBE8E_210E, 0xBF82_0001, 0xBF81_0000, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &callee[..2])]).unwrap();
        let f = PcFlow::of(&code).unwrap();
        let ret = code.iter().find(|i| i.pc == 0x104).unwrap();
        assert_eq!(f.successors(ret, None), Some(vec![4]));
        // (Not a call: the analysis lists the caller's one only.)
        assert_eq!(crate::analysis::analyze(&code, 16, 0).calls.len(), 1);
        // A tail jump through a pair loaded from a table (s_load_dwordx2 s[14:15], s[0:1], 0 ;
        // s_waitcnt ; s_swappc_b64 null, s[14:15]) is no return to anyone's call: it keeps
        // every possible target.
        let tail = [0xF404_0380, 0xFA00_0000, 0xBF8C_C07F, 0xBEFD_210E];
        let code = link(&main, &[(0x100, &tail[..])]).unwrap();
        let f = PcFlow::of(&code).unwrap();
        let jump = code.iter().find(|i| i.pc == 0x10c).unwrap();
        assert!(is_swap_jump(jump));
        assert_eq!(f.successors(jump, None), Some(vec![4, 8, 12]));
    }

    #[test]
    fn a_return_writes_no_sgpr() {
        // s_mov_b32 s0, 7 ; s_swappc_b64 s[14:15], s[14:15] ; s_buffer_load_dword s4, s[0:3] ;
        // s_endpgm, and a callee that returns at once (its destination field 0: "s0").
        let main = decode_program(&[0xBE80_0387, 0xBE8E_210E, 0xF420_0100, 0xFA00_0000, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let words: Vec<_> = plan.resources.iter().map(|r| r.dwords.clone()).collect();
        assert!(words.iter().any(|d| d.first() == Some(&crate::analysis::Prov::Const(7))), "{words:?}");
    }

    /// Offline: `LINK_CALLER=<bin>`, `LINK_CALLEES=<bin>@<offset hex>,...`, `LINK_USERS=<n>`:
    /// the analysis's resource errors for the caller alone and linked.
    #[test]
    #[ignore]
    fn link_probe() {
        let read = |p: &str| -> Vec<u32> { std::fs::read(p).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        let caller = decode_program(&read(&std::env::var("LINK_CALLER").unwrap())).unwrap();
        let users: u16 = std::env::var("LINK_USERS").map(|v| v.parse().unwrap()).unwrap_or(16);
        let callees: Vec<(i64, Vec<u32>)> = std::env::var("LINK_CALLEES")
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                let (p, o) = s.split_once('@').unwrap();
                (i64::from_str_radix(o.trim_start_matches("-0x").trim_start_matches("0x"), 16).unwrap() * if o.starts_with('-') { -1 } else { 1 }, read(p))
            })
            .collect();
        let show = |what: &str, code: &[Inst]| {
            let plan = crate::analysis::analyze(code, users, 0);
            println!("== {what}: {} instructions, {} errors", code.len(), plan.errors.len());
            for e in &plan.errors {
                println!("  {e}");
            }
        };
        show("alone", &caller);
        let parts: Vec<(i64, &[u32])> = callees.iter().map(|(o, w)| (*o, &w[..])).collect();
        show("linked", &link(&caller, &parts).unwrap());
    }

    #[test]
    fn a_callee_with_data_after_its_return_links_by_its_flow() {
        // 0: s_cbranch_scc0 to 16 ; 4: s_setpc_b64 s[30:31] (return) ; 8: data that is no
        // instruction (0xe4030010, as after Spider-Man 2's ray callees) ; 12: data ;
        // 16: s_setpc_b64 s[30:31]. The forward branch past the first return keeps the linear
        // decode from taking the words at 8 as data.
        let callee = [0xBF84_0003, 0xBE80_201E, 0xE403_0010, 0x0000_0000, 0xBE80_201E];
        assert!(decode_program(&callee).is_err());
        let main = decode_program(&[0xBE8E_2100, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &callee)]).unwrap();
        let got: Vec<(u32, Option<&str>)> = code.iter().map(|i| (i.pc, i.name())).collect();
        assert_eq!(got, [(0, Some("s_swappc_b64")), (4, Some("s_endpgm")), (0x100, Some("s_cbranch_scc0")), (0x104, Some("s_setpc_b64")), (0x110, Some("s_setpc_b64"))]);
        // A reached word that is no instruction still fails.
        assert!(decode_reachable(&[0xE403_0010]).is_none());
        // 0: s_nop ; 4: s_cbranch_scc0 back to 0 ; 8: s_cbranch_scc0 to 20 ; 12: s_setpc_b64 ;
        // 16: data ; 20: s_setpc_b64: a loop before the return is followed too.
        let looped = [0xBF80_0000, 0xBF84_FFFE, 0xBF84_0002, 0xBE80_201E, 0xE403_0010, 0xBE80_201E];
        assert!(decode_program(&looped).is_err());
        let pcs: Vec<u32> = decode_callee(&looped).unwrap().iter().map(|i| i.pc).collect();
        assert_eq!(pcs, [0, 4, 8, 12, 20]);
        // 0: s_cbranch_scc0 to 24 ; 4: s_getpc_b64 s[2:3] ; 8: s_add_u32 s2, s2, 20 ;
        // 12: s_addc_u32 s3, s3, 0 ; 16: s_setpc_b64 s[2:3] (to 28) ; 20: data ;
        // 24, 28: s_setpc_b64 s[30:31]: the jump's target is followed.
        let jumped = [0xBF84_0005, 0xBE82_1F00, 0x8002_9402, 0x8203_8003, 0xBE80_2002, 0xE403_0010, 0xBE80_201E, 0xBE80_201E];
        let pcs: Vec<u32> = decode_reachable(&jumped).unwrap().iter().map(|i| i.pc).collect();
        assert_eq!(pcs, [0, 4, 8, 12, 16, 24, 28]);
        // Running past the end is no function.
        assert!(decode_reachable(&[0xBF80_0000]).is_none());
    }

    #[test]
    fn a_fused_jump_becomes_a_branch() {
        // 0: s_nop; 4: s_setpc_b64 s[6:7]; 8: s_endpgm; back half at 0x400: s_endpgm.
        let main = decode_program(&[0xBF80_0000, 0xBE80_2006, 0xBF81_0000]).unwrap();
        let mut code = link(&main, &[(0x400, &[0xBF81_0000])]).unwrap();
        assert!(PcFlow::of(&code).is_some());
        assert_eq!(branch_to_back_half(&mut code, 0x400), 1);
        assert_eq!(code[1].name(), Some("s_branch"));
        assert_eq!(code[1].pc, 4);
        assert_eq!(code[1].branch_target(), Some(0x400));
        assert!(PcFlow::of(&code).is_none());
        assert!(joined(&code) && !joined(&main));
    }

    #[test]
    fn calls_returns_and_static_jumps() {
        // 0: s_swappc_b64 s[14:15], s[0:1]   4: s_endpgm
        let main = decode_program(&[0xBE8E_2100, 0xBF81_0000]).unwrap();
        assert_eq!(main[0].name(), Some("s_swappc_b64"));
        // Callee at +0x100: s_getpc_b64 s[2:3] ; s_add_u32 s2, s2, 12 ; s_addc_u32 s3, s3, 0 ;
        // s_setpc_b64 s[2:3] (to 0x104 + 12 = 0x110) ; 0x110: s_setpc_b64 s[14:15] (return)
        let callee = [0xBE82_1F00, 0x8002_8C02, 0x8203_8003, 0xBE80_2002, 0xBE80_200E];
        let code = link(&main, &[(0x100, &callee)]).unwrap();
        let pcs: Vec<u32> = code.iter().map(|i| i.pc).collect();
        assert_eq!(pcs, [0, 4, 0x100, 0x104, 0x108, 0x10c, 0x110]);
        let f = PcFlow::of(&code).unwrap();
        assert_eq!(f.regions, [0x100]);
        assert_eq!(f.returns, [4]);
        assert_eq!(f.static_jumps, [(0x10c, 0x110)]);
        assert_eq!(f.successors(&code[0], Some(4)), Some(vec![0x100]));
        assert_eq!(f.successors(&code[5], Some(0x110)), Some(vec![0x110]));
        // The return: every return point and instruction after a jump.
        let r = f.successors(&code[6], None).unwrap();
        assert!(r.contains(&4), "{r:?}");
        // A callee below the program: wrapped pcs, listed last.
        let code = link(&main, &[(-0x40, &callee)]).unwrap();
        assert_eq!(code[2].pc, 0u32.wrapping_sub(0x40));
        assert_eq!(code.last().unwrap().pc, 0u32.wrapping_sub(0x30));
    }
}
