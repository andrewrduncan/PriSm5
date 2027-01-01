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
//! unconditional transfer (where a jump table's cases start). Of a switch laid out in one piece
//! ([`JumpTable`]) they are its cases and where those meet, once its table is known to lead nowhere
//! else ([`prove_switch`]).

use crate::translate::may_write_sgpr_word;
use crate::{decode_program, DecodeError, Enc, Inst};
use crate::HashMap;
use std::collections::BTreeSet;

/// Whether `ins` moves the program counter other than by a relative branch.
pub fn is_pc_op(ins: &Inst) -> bool {
    matches!(ins.name(), Some("s_swappc_b64" | "s_setpc_b64")) && ins.enc == Enc::Sop1 || ins.enc == Enc::Sopk && ins.name() == Some("s_call_b64")
}

/// `s_call_b64`'s target (pc + 4 + simm16 * 4).
pub fn call_target(ins: &Inst) -> Option<u32> {
    (ins.enc == Enc::Sopk && ins.name() == Some("s_call_b64")).then(|| ins.pc.wrapping_add(4).wrapping_add((4 * (ins.simm16() as i16) as i32) as u32))
}

/// Where callees too far from the program for a 32-bit offset are placed ([`bind_call`]): the
/// first one's pc, and the room each has.
pub const FAR_BASE: u32 = 0x4000_0000;
pub const FAR_STEP: u32 = 0x0010_0000;

/// Ties the call at `pc` to the callee linked at `at` (a multiple of 4), whatever its address: for
/// callees more than 2 GiB from the program, whose offset a pc cannot hold. They are linked at
/// `FAR_BASE + k * FAR_STEP`, so the code is the same wherever the title keeps the callee. Kept in
/// the call's unused second word. The callee must not ask for its own address (`s_getpc_b64`),
/// which would be of the place it was linked at; return addresses are the caller's, and right.
///
/// (GTA VI: its ray tracing library, in the title's module, fetches triangles through functions
/// in the heap, 34 GiB away on Linux and further on the Mac. Such calls were skipped: every
/// triangle was at the origin, and the trees built of them were worthless.)
pub fn bind_call(code: &mut [Inst], pc: u32, at: u32) {
    if let Some(i) = code.iter_mut().find(|i| i.pc == pc && i.name() == Some("s_swappc_b64")) {
        i.w1 = at | 1;
    }
}

/// The pc a call is tied to ([`bind_call`]).
pub fn bound_call(ins: &Inst) -> Option<u32> {
    (ins.enc == Enc::Sop1 && ins.w1 & 3 == 1 && ins.w1 >= FAR_BASE && ins.name() == Some("s_swappc_b64")).then_some(ins.w1 & !3)
}

/// Whether `i` writes SGPR `r`, a load of its own width (`crate::flat::writes_sgpr` takes each for
/// the widest).
pub(crate) fn writes_sgpr(i: &Inst, r: u16) -> bool {
    let width = |n: &str| n.rsplit_once("dword").map_or(16, |(_, x)| x.trim_start_matches('x').parse().unwrap_or(1u16));
    crate::flat::writes_sgpr(i, r) && (i.enc != Enc::Smem || r < i.sdst() + i.base_name().map_or(16, width))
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
    /// Returns in a linked region that preserves its callers' return pair.
    pub returns_to: Vec<(u32, Vec<u32>)>,
    /// `s_setpc_b64` pcs that a jump table gives the target of, with where they can lead: for a
    /// program whose only such instruction it is, its cases in one piece.
    pub switches: Vec<(u32, Vec<u32>)>,
}

/// The second word of a one-word `s_setpc_b64` (it has none, `Inst::w1` is 0) whose jump table was
/// read and leads to the cases its code shows and nowhere else ([`prove_switch`]). It goes with the
/// instruction to every reader of the program, so that all take the same successors.
const SWITCH: u32 = 0x5357_4954;

/// The program's switch as its code shows it: the table, and where its jump can lead if the table
/// says nothing else. The table lies behind the program, and only it can tell.
pub fn switch_cases(code: &[Inst]) -> Option<(JumpTable, Vec<u32>)> {
    let t = JumpTable::of(code)?;
    PcFlow::layout(code).cases(code, t).map(|to| (t, to))
}

/// Marks the program's switch as leading to its cases only, when `table` (the words of its
/// [`JumpTable`]; None: not readable) has all its entries and each leads to one of them; else takes
/// the mark away, and the jump keeps every successor. Whether it is marked.
pub fn prove_switch(code: &mut [Inst], table: Option<&[u32]>) -> bool {
    let Some((t, to)) = switch_cases(code) else { return false };
    let proven = table.is_some_and(|w| w.len() == t.entries as usize && w.iter().all(|&w| t.target(w).is_some_and(|p| to.contains(&p))));
    if let Some(i) = code.iter_mut().find(|i| i.pc == t.jump) {
        i.w1 = if proven { SWITCH } else { 0 };
    }
    proven
}

/// The mark of [`prove_switch`] for code kept from a program that had it. Whether it has one now.
pub fn mark_proven(code: &mut [Inst]) -> bool {
    let Some((t, _)) = switch_cases(code) else { return false };
    code.iter_mut().filter(|i| i.pc == t.jump).for_each(|i| i.w1 = SWITCH);
    true
}

/// Whether `ins` is a switch's jump with the mark of [`prove_switch`].
pub fn is_proven(ins: &Inst) -> bool {
    ins.enc == Enc::Sop1 && ins.w1 == SWITCH && ins.name() == Some("s_setpc_b64")
}

/// A switch's table of distances in the code's memory, behind the program: the jump goes to the
/// address `base` minus (or plus) the word its number picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpTable {
    /// The `s_setpc_b64`.
    pub jump: u32,
    /// What the distances count from, and where the first one lies: offsets from the program.
    pub base: u32,
    pub at: u32,
    pub entries: u32,
    pub minus: bool,
}

impl JumpTable {
    /// The table of the program's only instruction that moves the program counter, where it is
    /// made as compilers do: `s_min_u32 n, n, last; s_lshl_b32 n, n, 2; s_load_dword w, s[b:b+1],
    /// at + n; s_sub_u32 b, b, w; s_subb_u32 b+1, b+1, 0; s_setpc_b64 s[b:b+1]`, with
    /// `s[b:b+1]` from `s_getpc_b64` and a constant.
    pub fn of(code: &[Inst]) -> Option<JumpTable> {
        let mut ops = code.iter().enumerate().filter(|(_, i)| is_pc_op(i));
        let (k, jump) = ops.next().filter(|(_, i)| i.name() == Some("s_setpc_b64"))?;
        if ops.next().is_some() {
            return None;
        }
        // The nearest instruction before `from` that writes `r`, with no way in between.
        let start = code[..k].iter().rposition(|i| i.branch_target().is_some()).map_or(0, |b| b + 1);
        let entered = code.iter().filter_map(|i| i.branch_target()).filter(|&t| t <= jump.pc).max().unwrap_or(0);
        let made = |r: u16, from: usize| (start..from).rev().take_while(|&j| code[j].pc >= entered).find(|&j| may_write_sgpr_word(&code[j], r));
        let pair = jump.ssrc0();
        let sum = made(pair, k)?;
        let (name, i) = (code[sum].name()?, &code[sum]);
        let minus = name == "s_sub_u32";
        if !minus && name != "s_add_u32" || i.ssrc0() != pair {
            return None;
        }
        let load = made(i.ssrc1(), sum)?;
        let l = &code[load];
        if l.base_name() != Some("s_load_dword") || l.smem_sbase() != pair || made(pair, sum).is_some_and(|j| j > load) {
            return None;
        }
        let scaled = made(l.smem_soffset(), load)?;
        let x = &code[scaled];
        if x.name() != Some("s_lshl_b32") || inline_int(x.ssrc1()) != Some(2) {
            return None;
        }
        let least = made(x.ssrc0(), scaled)?;
        let m = &code[least];
        let last = [m.ssrc0(), m.ssrc1()].into_iter().find_map(inline_int).filter(|&n| m.name() == Some("s_min_u32") && n <= 64)?;
        // (The high half follows the low one, and nothing else touches either.)
        let high = made(pair + 1, k)?;
        if high < sum || !carries(code, sum, high, pair) || (load..high).any(|j| j != sum && may_write_sgpr_word(&code[j], pair + 1)) {
            return None;
        }
        let base = JumpTable::base(code, load, pair, start, entered)?;
        // (Offsets from the program are signed words: one the sum leaves that range by is none.)
        let at = base + l.smem_offset() as i64;
        let end = at + 4 * (last as i64 + 1);
        Some(JumpTable { jump: jump.pc, base: offset(base)?, at: offset(at).filter(|_| offset(end).is_some())?, entries: last + 1, minus })
    }

    /// The offset from the program that `s[pair:pair+1]` holds before the load at `load`: from the
    /// nearest `s_getpc_b64` on, no way in or out, and every instruction that may write either half
    /// one of a constant's sum below 2 GiB with its carry. Anything else: None. (`from_getpc` is
    /// more lenient: it knows scalar writers only.)
    fn base(code: &[Inst], load: usize, pair: u16, start: usize, entered: u32) -> Option<i64> {
        let from = (start..load).rev().find(|&j| code[j].name() == Some("s_getpc_b64") && code[j].sdst() == pair)?;
        if code[from].pc < entered {
            return None;
        }
        let mut base = end_pc(&code[from]) as i64;
        let mut writers = (from + 1..load).filter(|&j| may_write_sgpr_word(&code[j], pair) || may_write_sgpr_word(&code[j], pair + 1));
        while let Some(low) = writers.next() {
            let (high, i) = (writers.next()?, &code[low]);
            let c = match i.name()? {
                "s_add_u32" if i.ssrc0() == pair => i.ssrc1(),
                "s_add_u32" if i.ssrc1() == pair => i.ssrc0(),
                "s_sub_u32" if i.ssrc0() == pair => i.ssrc1(),
                _ => return None,
            };
            let c = if c == crate::OP_LITERAL { i.lit? } else { inline_int(c)? };
            if i.sdst() != pair || c > i32::MAX as u32 || !carries(code, low, high, pair) {
                return None;
            }
            base = if i.name() == Some("s_add_u32") { base + c as i64 } else { base - c as i64 };
        }
        Some(base)
    }

    /// Where the table's word `w` leads; None: 2 GiB or more from the program (the address is 64
    /// bits wide and the word has no sign: it does not come round).
    pub fn target(&self, w: u32) -> Option<u32> {
        let base = self.base as i32 as i64;
        offset(if self.minus { base - w as i64 } else { base + w as i64 })
    }
}

/// A distance from the program as the signed word that offsets are kept as.
fn offset(at: i64) -> Option<u32> {
    i32::try_from(at).ok().map(|at| at as u32)
}

/// Whether the instruction at `high` adds 0 to the high half of `pair` with the carry of the sum
/// at `low` of its low half.
fn carries(code: &[Inst], low: usize, high: usize, pair: u16) -> bool {
    let i = &code[high];
    let zero = |r: u16| inline_int(r) == Some(0);
    let sum = match (code[low].name(), i.name()) {
        (Some("s_add_u32"), Some("s_addc_u32")) => i.ssrc0() == pair + 1 && zero(i.ssrc1()) || i.ssrc1() == pair + 1 && zero(i.ssrc0()),
        (Some("s_sub_u32"), Some("s_subb_u32")) => i.ssrc0() == pair + 1 && zero(i.ssrc1()),
        _ => false,
    };
    // (Scalar operations between them would leave another carry.)
    sum && i.sdst() == pair + 1 && low < high
        && code[low + 1..high].iter().all(|i| !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc) || i.name().is_some_and(|n| n.starts_with("s_mov_") || n.starts_with("s_movk_")))
}

impl PcFlow {
    /// The program's flow, or None when it has no program-counter instruction.
    pub fn of(code: &[Inst]) -> Option<PcFlow> {
        if !code.iter().any(is_pc_op) {
            return None;
        }
        let mut f = PcFlow::layout(code);
        // (Only with the mark: the code's shape alone does not say where the table leads.)
        if let Some(t) = code.iter().find(|i| is_proven(i)).and_then(|_| JumpTable::of(code)) {
            f.switches.extend(f.cases(code, t).map(|to| (t.jump, to)));
        }
        Some(f)
    }

    /// The flow without its switch.
    fn layout(code: &[Inst]) -> PcFlow {
        let mut f = PcFlow::default();
        for (k, ins) in code.iter().enumerate() {
            let next = code.get(k + 1);
            if k > 0 && end_pc(&code[k - 1]) != ins.pc {
                f.regions.push(ins.pc);
                f.starts.insert(ins.pc);
            }
            let name = ins.name().unwrap_or("");
            let call = name == "s_swappc_b64" || call_target(ins).is_some();
            let jump = name == "s_setpc_b64" || name == "s_branch" || ins.is_endpgm();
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
            if name == "s_setpc_b64" {
                if let Some(t) = static_target(code, k) {
                    f.static_jumps.push((ins.pc, t));
                    f.starts.insert(t);
                }
            }
        }
        f.find_returns(code);
        f.starts.retain(|s| code.iter().any(|i| i.pc == *s));
        f
    }

    /// The cases of a switch laid out in one piece behind its jump: each ends by going to the
    /// place where all of them meet. Instructions after a transfer elsewhere are then the other
    /// sides of plain `if`s, each of which a branch leads to; where one is not, or the cases do
    /// not meet, the jump keeps every successor.
    ///
    /// (Black Flag's particles read their vertices by a switch over the format. Taken to lead to
    /// an `else` 6 KiB on too, past the loads of the draw's constants, it left those unknown from
    /// there: the rain looked its map of roofs up by trial in a ring that moves each frame, never
    /// found it and took every drop to be under one.)
    fn cases(&self, code: &[Inst], t: JumpTable) -> Option<Vec<u32>> {
        if !self.regions.is_empty() || !self.static_jumps.is_empty() {
            return None;
        }
        let k = code.iter().position(|i| i.pc == t.jump)?;
        let first = code.get(k + 1)?.pc;
        let meet = code[k + 1..].iter().find(|i| i.name() == Some("s_branch")).and_then(|i| i.branch_target()).filter(|&m| m > first)?;
        let inside = |pc: u32| (first..meet).contains(&pc);
        let one_way = code.iter().filter(|i| inside(i.pc)).all(|i| !i.is_endpgm() && i.branch_target().is_none_or(|to| to == meet || inside(to) && i.name() != Some("s_branch")));
        // (Only the jump leads in.)
        let alone = !code.iter().any(|i| !inside(i.pc) && i.branch_target().is_some_and(inside));
        let explained = self.after_jumps.iter().all(|&a| inside(a) || a == meet || code.iter().any(|i| i.branch_target() == Some(a)));
        if !one_way || !alone || !explained || !code.iter().any(|i| i.pc == meet) {
            return None;
        }
        let mut to: Vec<u32> = self.after_jumps.iter().copied().filter(|&a| inside(a)).chain([meet]).collect();
        to.sort_unstable();
        to.dedup();
        Some(to)
    }

    /// Narrow only self-contained functions that do not touch the return address. Nested calls,
    /// other computed jumps, writes to either half and entries without a matching call retain
    /// the ordinary conservative successors.
    fn find_returns(&mut self, code: &[Inst]) {
        let bounds: Vec<usize> = code.iter().enumerate().skip(1).filter(|(_, i)| self.regions.binary_search(&i.pc).is_ok()).map(|(k, _)| k).chain([code.len()]).collect();
        for w in bounds.windows(2) {
            let body = &code[w[0]..w[1]];
            // A preceding region that falls through supplies no call's return-address proof.
            let previous = &code[w[0] - 1];
            if !previous.is_endpgm() && !matches!(previous.name(), Some("s_setpc_b64" | "s_branch")) {
                continue;
            }
            let pcs: BTreeSet<_> = body.iter().map(|i| i.pc).collect();
            let contains = |pc| pcs.contains(&pc);
            let Some(last) = body.last().filter(|i| i.name() == Some("s_setpc_b64")) else { continue };
            let pair = last.ssrc0();
            if pair >= crate::OP_VCC_LO || pair % 2 != 0 || returns_only(body, pair).is_err()
                || body.iter().any(|i| i.name().is_none() || i.name() == Some("s_rfe_b64")) {
                continue;
            }
            // A branch or static jump entering from outside has no call's return-address proof.
            if code.iter().filter(|i| !contains(i.pc)).any(|i| i.branch_target().is_some_and(contains))
                || self.static_jumps.iter().any(|(from, to)| !contains(*from) && contains(*to)) {
                continue;
            }
            // An unresolved jump outside can reach the ordinary jump-table cases inside.
            if self.after_jumps.iter().copied().any(contains) && code.iter().any(|i| !contains(i.pc)
                && i.name() == Some("s_setpc_b64") && !self.static_jumps.iter().any(|(p, _)| *p == i.pc)) {
                continue;
            }
            let calls: Vec<_> = code.iter().enumerate().filter(|(_, i)| {
                if let Some(to) = call_target(i).or_else(|| bound_call(i)) { contains(to) }
                else { i.enc == Enc::Sop1 && i.name() == Some("s_swappc_b64") }
            }).collect();
            if calls.is_empty() || calls.iter().any(|(k, i)| i.sdst() != pair || !code.get(k + 1).is_some_and(|n| n.pc == end_pc(i))) {
                continue;
            }
            let mut to: Vec<_> = calls.iter().map(|(_, i)| end_pc(i)).collect();
            to.sort_unstable();
            to.dedup();
            for ret in body.iter().filter(|i| i.name() == Some("s_setpc_b64") && i.ssrc0() == pair) {
                self.returns_to.push((ret.pc, to.clone()));
            }
        }
    }

    /// Successor pcs of a program-counter instruction (`next`: the pc after it in the list),
    /// or None for other instructions.
    pub fn successors(&self, ins: &Inst, next: Option<u32>) -> Option<Vec<u32>> {
        if !is_pc_op(ins) {
            return None;
        }
        if let Some(t) = call_target(ins).or_else(|| bound_call(ins)) {
            return Some(vec![t]);
        }
        Some(if ins.name() == Some("s_swappc_b64") {
            // No callee linked: the call is skipped (its return point follows).
            if self.regions.is_empty() { next.into_iter().collect() } else { self.regions.clone() }
        } else if let Some(&(_, t)) = self.static_jumps.iter().find(|(p, _)| *p == ins.pc) {
            vec![t]
        } else if let Some((_, to)) = self.returns_to.iter().find(|(p, _)| *p == ins.pc) {
            to.clone()
        } else if let Some((_, to)) = self.switches.iter().find(|(p, _)| *p == ins.pc) {
            to.clone()
        } else {
            let mut v: Vec<u32> = self.returns.iter().chain(&self.after_jumps).copied().collect();
            v.sort_unstable();
            v.dedup();
            v
        })
    }
}

/// The target of the `s_setpc_b64` at index `k` when the instructions just before it make its
/// address from `s_getpc_b64` plus or minus a constant (`s_add_u32` / `s_sub_u32` of the low
/// half, `s_addc_u32` / `s_subb_u32` of the high half by 0), with nothing else writing the pair.
fn static_target(code: &[Inst], k: usize) -> Option<u32> {
    from_getpc(code, k, code[k].ssrc0(), 8)
}

/// What `static_target` says of its jump, for the address in `pair` before the instruction at
/// index `k`, made at most `back` instructions before it.
fn from_getpc(code: &[Inst], k: usize, pair: u16, back: usize) -> Option<u32> {
    let mut delta: i64 = 0;
    for j in (k.saturating_sub(back)..k).rev() {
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
        // (A sum's constant stands on either side.)
        let to = |r: u16, sums: &str| match i.enc == Enc::Sop2 && i.sdst() == r {
            true if i.ssrc0() == r => Some(i.ssrc1()),
            true if i.ssrc1() == r && name == sums => Some(i.ssrc0()),
            _ => None,
        };
        if let Some(c) = to(pair, "s_add_u32").filter(|_| matches!(name, "s_add_u32" | "s_sub_u32")) {
            let c = i.lit.filter(|_| c == crate::OP_LITERAL).or_else(|| inline_int(c))?;
            delta += if name == "s_add_u32" { c as i32 as i64 } else { -(c as i32 as i64) };
            continue;
        }
        if matches!(name, "s_addc_u32" | "s_subb_u32") && to(pair + 1, "s_addc_u32").and_then(inline_int).is_some() {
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

/// `main` with callee code linked in: each `(offset, words)` decoded with its pcs at `offset`
/// bytes from the program's start (wrapping below it), the list kept in pc order (code below the
/// program, at wrapped pcs, comes last). A callee inside code already listed adds nothing.
pub fn link(main: &[Inst], parts: &[(i64, &[u32])]) -> Result<Vec<Inst>, DecodeError> {
    let decoded = parts.iter().map(|&(o, w)| Ok((o, decode_program(w)?))).collect::<Result<Vec<_>, DecodeError>>()?;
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
/// [`ends_at_jump`]). (Some tessellated draws' vertex halves are followed by data, read on to
/// the next `s_endpgm`; a word of it decoded as a buffer access with no resource behind it, and
/// every such hull pass was refused.)
pub fn front_half(code: &[Inst]) -> &[Inst] {
    ends_at_jump(code, |i| i.enc == Enc::Sop1 && i.name() == Some("s_setpc_b64") && i.ssrc0() == 6)
}

/// [`link`] with the parts already decoded (pcs from 0): a fused pair's back half, decoded as a
/// program of its own, linked after the front half at its offset.
pub fn link_decoded(main: &[Inst], parts: &[(i64, &[Inst])]) -> Result<Vec<Inst>, DecodeError> {
    let mut out: Vec<Inst> = main.to_vec();
    if !parts.is_empty() {
        out.iter_mut().filter(|i| is_proven(i)).for_each(|i| i.w1 = 0);
    }
    for &(offset, decoded) in parts {
        let at = offset as i32 as u32;
        if out.iter().any(|i| i.pc == at) {
            continue;
        }
        let mut part = decoded.to_vec();
        for i in &mut part {
            i.pc = i.pc.wrapping_add(at);
            if is_proven(i) {
                i.w1 = 0;
            }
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
/// the program is structured (no dispatcher), as real waves need (a text program counts its output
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

/// Instructions the called functions may add to a program ([`inline_calls`]).
const INLINE_MOST: usize = 8192;

/// `code` (a program with its far callees linked, every call tied to its own: [`bind_call`]) with
/// each call replaced by the function it calls: no program-counter instruction is left, so the
/// program is translated structured. In the dispatcher every register lives across every block,
/// and a driver spills what a large program does not fit into the card's registers: GTA VI's
/// triangle grouping (4900 instructions around six calls of a function of 53) ran so.
///
/// Every pc is a new one, branches lead where they led. Err (why) where that would not be the same
/// program: a computed jump or a call to code not tied to it, an address the program asks for,
/// a function that calls, ends the program, leaves its own code or does anything to its return
/// address but return to it, or a return address the program may read afterwards.
pub fn inline_calls(code: &[Inst], wave64: bool) -> Result<Vec<Inst>, &'static str> {
    let main_len = code.iter().position(|i| i.pc >= FAR_BASE).unwrap_or(code.len());
    let (main, far) = code.split_at(main_len);
    if main.is_empty() || main.windows(2).any(|w| end_pc(&w[0]) != w[1].pc) {
        return Err("the program is not in one piece");
    }
    if code.iter().any(|i| i.name() == Some("s_getpc_b64")) {
        return Err("it asks for its own address");
    }
    let index: HashMap<u32, usize> = main.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    // What the new list holds, and where its branches go: places in the new list, known once the
    // program's own instructions have theirs.
    enum To {
        /// Instruction of the program.
        Main(usize),
        /// Place in the new list.
        New(usize),
    }
    let mut out: Vec<(Inst, Option<To>)> = Vec::with_capacity(code.len());
    let mut place = vec![0usize; main.len()];
    for (k, ins) in main.iter().enumerate() {
        place[k] = out.len();
        if !is_pc_op(ins) {
            let to = match ins.branch_target() {
                Some(t) => Some(To::Main(*index.get(&t).ok_or("a branch out of the program")?)),
                None => None,
            };
            out.push((ins.clone(), to));
            continue;
        }
        let at = bound_call(ins).ok_or("a computed jump, or a call to unknown code")?;
        let ret = ins.sdst();
        let first = far.iter().position(|i| i.pc == at).ok_or("a call to code that is not there")?;
        let body = &far[first..];
        let body = &body[..body.iter().position(|i| i.pc >= at + FAR_STEP).unwrap_or(body.len())];
        returns_only(body, ret)?;
        if !dead_after(main, &index, k + 1, ret, wave64) {
            return Err("the return address may be read");
        }
        // (Without the return at its end: the next instruction follows.)
        let (start, end) = (out.len(), out.len() + body.len() - 1);
        if end + (main.len() - k) > main.len() + INLINE_MOST {
            return Err("too large with its functions in place");
        }
        for i in &body[..body.len() - 1] {
            if is_pc_op(i) {
                out.push((branch(), Some(To::New(end))));
                continue;
            }
            let to = i.branch_target().map(|t| To::New(start + body.iter().position(|x| x.pc == t).unwrap()));
            out.push((i.clone(), to));
        }
    }
    // (Something of the program's follows every call: `dead_after` found it.)
    let mut pc = main[0].pc;
    for (i, _) in out.iter_mut() {
        i.pc = pc;
        pc = end_pc(i);
    }
    let pcs: Vec<u32> = out.iter().map(|(i, _)| i.pc).collect();
    out.into_iter()
        .map(|(mut i, to)| {
            let Some(to) = to else { return Ok(i) };
            let t = pcs[match to {
                To::Main(k) => place[k],
                To::New(n) => n,
            }];
            let words = (t as i64 - end_pc(&i) as i64) / 4;
            if !(i16::MIN as i64..=i16::MAX as i64).contains(&words) {
                return Err("a branch too long");
            }
            i.w0 = i.w0 & 0xFFFF_0000 | words as i16 as u16 as u32;
            Ok(i)
        })
        .collect()
}

/// An `s_branch`, its target still to be set.
fn branch() -> Inst {
    decode_program(&[0xBF82_0000]).ok().and_then(|v| v.into_iter().next()).expect("s_branch decodes")
}

/// Whether the function `body` ends in a return to the address in SGPRs `ret` and `ret` + 1,
/// touches these no other way and stays within its own code.
fn returns_only(body: &[Inst], ret: u16) -> Result<(), &'static str> {
    let returns = |i: &Inst| i.name() == Some("s_setpc_b64") && i.ssrc0() == ret;
    if !body.last().is_some_and(returns) {
        return Err("a function that does not end in its return");
    }
    for i in body {
        if returns(i) {
            continue;
        }
        if is_pc_op(i) || i.is_endpgm() {
            return Err("a function that calls, jumps or ends the program");
        }
        if (ret..ret + 2).any(|r| crate::translate::may_write_sgpr_word(i, r) || crate::wavered::reads_sgpr(i, r)) {
            return Err("a function that uses its return address");
        }
        if i.branch_target().is_some_and(|t| !body.iter().any(|x| x.pc == t)) {
            return Err("a function that leaves its code");
        }
    }
    Ok(())
}

/// Whether nothing the program `main` may run from its instruction `from` on reads SGPR `r` or
/// `r` + 1 before writing it (a call to a tied function reads no address).
fn dead_after(main: &[Inst], index: &HashMap<u32, usize>, from: usize, r: u16, wave64: bool) -> bool {
    // (Per instruction: the halves still holding the address there, as bits already looked at.)
    let mut seen = vec![0u8; main.len()];
    let mut open = vec![(from, 3u8)];
    while let Some((k, held)) = open.pop() {
        let Some(i) = main.get(k) else { return false };
        // (The one half without the other is another state.)
        if seen[k] & 1 << held != 0 {
            continue;
        }
        seen[k] |= 1 << held;
        let holds = |h: u16| held & 1 << h != 0;
        if bound_call(i).is_none() && (0..2).any(|h| holds(h) && crate::wavered::reads_sgpr(i, r + h)) {
            return false;
        }
        let left = (0..2).filter(|&h| holds(h) && !surely_writes(i, r + h, wave64)).fold(0u8, |m, h| m | 1 << h);
        if left == 0 || i.is_endpgm() {
            continue;
        }
        if let Some(t) = i.branch_target() {
            let Some(&t) = index.get(&t) else { return false };
            open.push((t, left));
            if i.name() == Some("s_branch") {
                continue;
            }
        }
        open.push((k + 1, left));
    }
    true
}

/// Whether instruction `i` writes SGPR `r` whatever the state (false where not sure).
fn surely_writes(i: &Inst, r: u16, wave64: bool) -> bool {
    let Some(n) = i.base_name() else { return false };
    // (A compare writes the whole lane mask, 0 for lanes switched off; v_cmpx writes EXEC.)
    let mask = match i.enc {
        Enc::Vopc => i.sdwa_sdst(),
        Enc::Vop3 if crate::vop3_kind(i.op) == crate::Vop3Kind::FromVopc => Some(i.vdst()),
        _ => None,
    };
    if let Some(d) = mask {
        return !n.starts_with("v_cmpx") && (d..d + if wave64 { 2 } else { 1 }).contains(&r);
    }
    let words = match i.enc {
        Enc::Sop1 | Enc::Sop2 if n.contains("cmov") || n.contains("movrel") => 0,
        Enc::Sop1 | Enc::Sop2 if ["_b64", "_u64", "_i64"].iter().any(|e| n.ends_with(e)) => 2,
        Enc::Sop1 | Enc::Sop2 => 1,
        Enc::Smem if n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword") => match n.rsplit("dword").next() {
            Some("") => 1,
            Some(x) => x.trim_start_matches('x').parse().unwrap_or(0),
            None => 0,
        },
        _ => 0,
    };
    (i.sdst()..i.sdst() + words).contains(&r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_return_keeps_the_callers_resource_words() {
        // s_mov_b32 s0, 7; call through s[14:15]; s_buffer_load_dword s4, s[0:3]; end.
        // The return's unused destination field is zero; it does not write s[0:1].
        let main = decode_program(&[0xBE80_0387, 0xBE8E_210E, 0xF420_0100, 0xFA00_0000, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let words: Vec<_> = plan.resources.iter().map(|r| r.dwords.clone()).collect();
        assert!(words.iter().any(|d| d.first() == Some(&crate::analysis::Prov::Const(7))), "{words:?}");
        let reference = decode_program(&[0xBE80_0387, 0xF420_0100, 0xFA00_0000, 0xBF81_0000]).unwrap();
        let expected = crate::analysis::analyze(&reference, 4, 0);
        assert_eq!(words, expected.resources.iter().map(|r| r.dwords.clone()).collect::<Vec<_>>(), "the returning function has no resource-word effect");
    }

    #[test]
    fn linked_return_reaches_its_calls_without_unrelated_jump_cases() {
        let main = decode_program(&[0xBE8E_210E, 0xBF82_0001, 0xBF81_0000, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        let flow = PcFlow::of(&code).unwrap();
        assert_eq!(flow.successors(code.last().unwrap(), None), Some(vec![4]));
    }

    #[test]
    fn linked_return_with_an_unproved_pair_keeps_all_successors() {
        let main = decode_program(&[0xBE8E_210E, 0xBF82_0001, 0xBF81_0000, 0xBF81_0000]).unwrap();
        for body in [
            vec![0xBE8E_0380, 0xBE80_200E], // writes the low half
            vec![0xBE8F_0380, 0xBE80_200E], // writes the high half
            vec![0xBE82_030E, 0xBE80_200E], // reads the return address (conservative)
            vec![0xBE90_2100, 0xBE80_200E], // calls on
        ] {
            let code = link(&main, &[(0x100, &body)]).unwrap();
            let flow = PcFlow::of(&code).unwrap();
            assert!(flow.returns_to.is_empty(), "{body:x?}");
            let to = flow.successors(code.last().unwrap(), None).unwrap();
            assert!(to.contains(&4) && to.contains(&8) && to.contains(&12), "{to:?}");
        }
        // A call writes a different return pair; no proof about s[14:15].
        let main = decode_program(&[0xBE90_2100, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        assert!(PcFlow::of(&code).unwrap().returns_to.is_empty());
        // A branch into a callee does not establish any return-address value.
        let main = decode_program(&[0xBE8E_2100, 0xBF82_003E, 0xBF81_0000]).unwrap();
        assert_eq!(main[1].branch_target(), Some(0x100));
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        assert!(PcFlow::of(&code).unwrap().returns_to.is_empty());
    }

    #[test]
    fn linked_return_handles_direct_calls_and_refuses_region_fallthrough() {
        // Relative call from 0 to 0x100, with the return address in s[14:15].
        let op = crate::tables::SOPK.iter().find(|(_, n)| *n == "s_call_b64").unwrap().0;
        let main = decode_program(&[0xB000_0000 | (op as u32) << 23 | 14 << 16 | 63, 0xBF81_0000]).unwrap();
        assert_eq!(call_target(&main[0]), Some(0x100));
        let code = link(&main, &[(0x100, &[0xBE80_200E][..])]).unwrap();
        assert_eq!(PcFlow::of(&code).unwrap().successors(code.last().unwrap(), None), Some(vec![4]));
        let main = decode_program(&[0xBE8E_2100, 0xBF81_0000]).unwrap();
        let code = link(&main, &[(0x100, &[0xBF80_0000][..]), (0x200, &[0xBE80_200E][..])]).unwrap();
        assert!(PcFlow::of(&code).unwrap().returns_to.is_empty(), "fall-through supplied no return-address proof");
    }

    #[test]
    fn linked_return_ignores_unused_destinations_but_calls_write_their_pair() {
        for name in ["s_setpc_b64", "s_rfe_b64"] {
            let op = crate::tables::SOP1.iter().find(|(_, n)| *n == name).unwrap().0;
            for dst in [0, 4, 14, 100] {
                let code = decode_program(&[0xBE80_000E | (dst as u32) << 16 | (op as u32) << 8]).unwrap();
                assert_eq!(code[0].name(), Some(name));
                for r in 0..128 {
                    assert!(!crate::translate::may_write_sgpr_word(&code[0], r), "{name} s{dst}, word {r}");
                    assert!(!crate::translate::may_write_sgpr(&code[0], r), "{name} s{dst}, pair {r}");
                }
            }
        }
        let call = decode_program(&[0xBE8E_2100]).unwrap();
        assert!(crate::translate::may_write_sgpr_word(&call[0], 14));
        assert!(crate::translate::may_write_sgpr_word(&call[0], 15));
        assert!(!crate::translate::may_write_sgpr_word(&call[0], 0));
    }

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

    /// A switch as compilers make it, the way Black Flag's particles read their vertices, and an
    /// `if` with an `else` behind it.
    fn a_switch(other: u32) -> Vec<u32> {
        vec![
            0xBE84_1F00, // 00: s_getpc_b64 s[4:5]
            0x8004_04FF, 0x100, // 04: s_add_u32 s4, 0x100, s4 (0x104)
            0x8205_0580, // 0c: s_addc_u32 s5, 0, s5
            0x8380_8200, // 10: s_min_u32 s0, s0, 2
            0x8F00_8200, // 14: s_lshl_b32 s0, s0, 2
            0xF400_0082, 0x0000_0010, // 18: s_load_dword s2, s[4:5], 0x10 + s0
            0x8084_0204, // 20: s_sub_u32 s4, s4, s2
            0x8285_8005, // 24: s_subb_u32 s5, s5, 0
            0xBE80_2004, // 28: s_setpc_b64 s[4:5]
            0x7E00_0280, // 2c: v_mov_b32 v0, 0
            0xBF82_0003, // 30: s_branch 0x40
            0x7E00_0281, // 34: v_mov_b32 v0, 1
            other, // 38: s_branch 0x40
            0x7E00_0282, // 3c: v_mov_b32 v0, 2
            0xBF84_0002, // 40: s_cbranch_scc0 0x4c
            0x7E02_0280, // 44: v_mov_b32 v1, 0
            0xBF82_0001, // 48: s_branch 0x50
            0x7E02_0281, // 4c: v_mov_b32 v1, 1
            0xBF81_0000, // 50: s_endpgm
        ]
    }

    #[test]
    fn a_switch_leads_to_its_cases_and_where_they_meet() {
        let mut code = decode_program(&a_switch(0xBF82_0001)).unwrap();
        let t = JumpTable::of(&code).expect("a table");
        assert_eq!(t, JumpTable { jump: 0x28, base: 0x104, at: 0x114, entries: 3, minus: true });
        assert_eq!(t.target(0xD8), Some(0x2c));
        // Exact, not modulo 4 GiB: a base below the program, and words that come round.
        let below = JumpTable { base: 0x1000u32.wrapping_neg(), ..t };
        assert_eq!((below.target(0x102Cu32.wrapping_neg()), below.target(4)), (None, Some(0x1004u32.wrapping_neg())));
        assert_eq!(JumpTable { minus: false, ..t }.target(0xD8u32.wrapping_neg()), None);
        assert_eq!((JumpTable { minus: false, ..below }).target(0x102C), Some(0x2c));
        let leads = |code: &[Inst]| PcFlow::of(code).unwrap().successors(code.iter().find(|i| i.pc == 0x28).unwrap(), None).unwrap();
        let (wide, narrow) = (vec![0x2c, 0x34, 0x3c, 0x4c], vec![0x2c, 0x34, 0x3c, 0x40]);
        assert_eq!(PcFlow::of(&code).unwrap().after_jumps, wide);
        assert_eq!(leads(&code), wide, "the shape alone proves nothing");
        let table = |to: [u32; 3]| to.map(|t| 0x104 - t);
        assert!(prove_switch(&mut code, Some(&table([0x2c, 0x34, 0x40]))));
        assert_eq!(leads(&code), narrow, "not the else at 0x4c");
        // Linked with other code it is one of several, and the mark goes.
        let far = decode_program(&[0xBE80_200E]).unwrap();
        assert!(!link_decoded(&code, &[(0x400, &far[..])]).unwrap().iter().any(is_proven));
        // A case outside, a table not read or not whole: every successor again.
        for bad in [Some(&table([0x2c, 0x34, 0x4c])[..]), None, Some(&table([0x2c, 0x34, 0x40])[..2])] {
            assert!(mark_proven(&mut code) && leads(&code) == narrow);
            assert!(!prove_switch(&mut code, bad));
            assert_eq!(leads(&code), wide);
        }
    }

    /// Anything that may put another value into either half of the address, on any way to the jump,
    /// and the table is not known: the one read would not be the one the program uses.
    #[test]
    fn a_table_at_an_address_not_proven_is_none() {
        let good = a_switch(0xBF82_0001);
        // `words` before the word at `at`: 1 the first sum, 3 its carry, 4 the clamp, 6 the load, 8 the second sum, 9 its carry, 10 the jump.
        let with = |at: usize, words: &[u32]| {
            let mut w = good.clone();
            w.splice(at..at, words.iter().copied());
            decode_program(&w).unwrap()
        };
        let first_lane = |s: u32| 0x7E00_0500 | s << 17; // v_readfirstlane_b32 s, v0
        assert_eq!(with(4, &[first_lane(4)])[3].name(), Some("v_readfirstlane_b32"));
        assert!(JumpTable::of(&with(4, &[0x7E06_0280])).is_some(), "a vector register is no matter");
        assert!(JumpTable::of(&with(4, &[first_lane(3)])).is_some(), "nor another scalar one");
        // Before and after the sum with its constant, between the load and the jump.
        for half in [4, 5] {
            for at in [1, 4, 6, 8, 9, 10] {
                assert!(JumpTable::of(&with(at, &[first_lane(half)])).is_none(), "s{half} written before word {at}");
            }
            // s_mov_b32; v_cmp_eq_u32 (VOP3) into the pair; s_movreld_b32: anywhere.
            for w in [vec![0xBE80_0380 | half << 16], vec![0xD4C2_0000 | half, 0x0002_0100], vec![0xBE80_3080]] {
                assert!(JumpTable::of(&with(4, &w)).is_none(), "s{half} by {w:x?}");
            }
        }
        // Another carry, a high half that is not 0, and a way in behind the address.
        assert!(JumpTable::of(&with(3, &[0xBF06_8000])).is_none(), "s_cmp_eq_u32 before the carry");
        let mut other = good.clone();
        other[3] = 0x8205_0581;
        assert!(JumpTable::of(&decode_program(&other).unwrap()).is_none(), "s_addc_u32 of 1");
        // Sums that leave the signed range together, each being within it; back within it is fine.
        let sums = |list: &[(u32, u32)]| {
            let mut w = good.clone();
            for &(add, c) in list.iter().rev() {
                // s_add_u32 s4, c, s4 and its carry, or s_sub_u32 s4, s4, c and its borrow.
                w.splice(1..1, if add != 0 { [0x8004_04FF, c, 0x8205_0580] } else { [0x8084_FF04, c, 0x8285_8005] });
            }
            JumpTable::of(&decode_program(&w).unwrap()).map(|t| t.base)
        };
        assert_eq!(sums(&[]), Some(0x104));
        assert_eq!(sums(&[(1, 0x6000_0000)]), Some(0x6000_0104));
        assert_eq!(sums(&[(1, 0x6000_0000), (1, 0x6000_0000)]), None);
        assert_eq!(sums(&[(1, 0x6000_0000), (1, 0x6000_0000), (0, 0x6000_0000)]), Some(0x6000_0104));
        assert_eq!(sums(&[(0, 0x1104)]), Some(0x1000u32.wrapping_neg()));
        assert_eq!(sums(&[(0, 0x7000_0000), (0, 0x7000_0000)]), None);
        assert_eq!(sums(&[(1, 0x7FFF_FEFB)]), None, "the table's end past the range");
        let mut back = good.clone();
        *back.last_mut().unwrap() = 0xBF82_0000 | (0x10i32 / 4 - 0x54 / 4) as u16 as u32; // 50: s_branch 0x10
        back.push(0xBF81_0000);
        assert!(JumpTable::of(&decode_program(&back).unwrap()).is_none(), "entered at the clamp");
    }

    #[test]
    fn cases_that_do_not_meet_keep_every_successor() {
        // The second case goes to 0x50, past where the first does.
        let mut code = decode_program(&a_switch(0xBF82_0005)).unwrap();
        assert!(!mark_proven(&mut code) && !prove_switch(&mut code, Some(&[0xD8, 0xD0, 0xC4])));
        let f = PcFlow::of(&code).unwrap();
        assert!(f.switches.is_empty());
        assert_eq!(f.successors(&code.iter().find(|i| i.pc == 0x28).unwrap().clone(), None), Some(vec![0x2c, 0x34, 0x3c, 0x4c]));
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

    /// A program with two calls to far functions, one of them with an early return.
    fn two_calls() -> Vec<Inst> {
        let main = decode_program(&[
            0xBE8E_2100, // 0: s_swappc_b64 s[14:15], s[0:1]
            0xBE8E_0302, // 4: s_mov_b32 s14, s2
            0xBE8F_0303, // 8: s_mov_b32 s15, s3
            0xBF88_0002, // c: s_cbranch_execz 0x18
            0xBE8E_210E, // 10: s_swappc_b64 s[14:15], s[14:15]
            0x7E06_0283, // 14: v_mov_b32 v3, 3
            0xBF81_0000, // 18: s_endpgm
        ])
        .unwrap();
        // v_mov_b32 v1, 5 ; s_setpc_b64 s[14:15]
        let a = [0x7E02_0285, 0xBE80_200E];
        // s_cbranch_execz +1 ; s_setpc_b64 s[14:15] ; v_mov_b32 v2, 7 ; s_setpc_b64 s[14:15]
        let b = [0xBF88_0001, 0xBE80_200E, 0x7E04_0287, 0xBE80_200E];
        let mut code = link(&main, &[(FAR_BASE as i64, &a), ((FAR_BASE + FAR_STEP) as i64, &b)]).unwrap();
        bind_call(&mut code, 0, FAR_BASE);
        bind_call(&mut code, 0x10, FAR_BASE + FAR_STEP);
        code
    }

    #[test]
    fn called_functions_go_in_place() {
        let code = inline_calls(&two_calls(), true).unwrap();
        assert!(PcFlow::of(&code).is_none());
        let text: Vec<(u32, &str, Option<u32>)> = code.iter().map(|i| (i.pc, i.name().unwrap(), i.branch_target())).collect();
        assert_eq!(
            text,
            [
                (0, "v_mov_b32", None),
                (4, "s_mov_b32", None),
                (8, "s_mov_b32", None),
                // (Over the function and what follows it.)
                (0xc, "s_cbranch_execz", Some(0x20)),
                (0x10, "s_cbranch_execz", Some(0x18)),
                // The early return: to what follows the call.
                (0x14, "s_branch", Some(0x1c)),
                (0x18, "v_mov_b32", None),
                (0x1c, "v_mov_b32", None),
                (0x20, "s_endpgm", None),
            ]
        );
    }

    /// What would not be the same program stays with its calls.
    #[test]
    fn calls_that_cannot_go_in_place_stay() {
        // The return address read after the call: s_mov_b32 s4, s14.
        let far = |main: &[u32], callee: &[u32]| {
            let mut c = link(&decode_program(main).unwrap(), &[(FAR_BASE as i64, callee)]).unwrap();
            bind_call(&mut c, 0, FAR_BASE);
            inline_calls(&c, true).err()
        };
        let ret = [0xBE80_200E];
        assert_eq!(far(&[0xBE8E_2100, 0xBF81_0000], &ret), None);
        assert_eq!(far(&[0xBE8E_2100, 0xBE84_030E, 0xBF81_0000], &ret), Some("the return address may be read"));
        // Read around a loop: 4: s_cbranch_scc0 back to 0xffff.. (itself), then the read of the high half.
        assert_eq!(far(&[0xBE8E_2100, 0xBF84_FFFF, 0xBE84_030F, 0xBF81_0000], &ret), Some("the return address may be read"));
        // The function writes the return address, calls on, or never returns.
        assert_eq!(far(&[0xBE8E_2100, 0xBF81_0000], &[0xBE8E_0380, 0xBE80_200E]), Some("a function that uses its return address"));
        assert_eq!(far(&[0xBE8E_2100, 0xBF81_0000], &[0xBE90_2100, 0xBE80_200E]), Some("a function that calls, jumps or ends the program"));
        assert_eq!(far(&[0xBE8E_2100, 0xBF81_0000], &[0xBF81_0000]), Some("a function that does not end in its return"));
        // A compare writes both halves in a program of 64 lanes, one in one of 32:
        // v_cmp_eq_u32 s[14:15], v34, v36 (SDWA) ; s_and_b64 s[14:15], s[14:15], vcc.
        let over = [0xBE8E_2100, 0x7D84_48F9, 0x0606_8E22, 0x878E_6A0E, 0xBF81_0000];
        assert_eq!(far(&over, &ret), None);
        let mut c = link(&decode_program(&over).unwrap(), &[(FAR_BASE as i64, &ret)]).unwrap();
        bind_call(&mut c, 0, FAR_BASE);
        assert_eq!(inline_calls(&c, false).err(), Some("the return address may be read"));
        // A function that writes the register after the return address.
        assert_eq!(far(&[0xBE8E_2100, 0xBF81_0000], &[0xBE90_0380, 0xBE80_200E]), None);
        // The program asks for its address, or a call is not tied.
        assert_eq!(far(&[0xBE8E_2100, 0xBE84_1F00, 0xBF81_0000], &ret), Some("it asks for its own address"));
        let near = link(&decode_program(&[0xBE8E_2100, 0xBF81_0000]).unwrap(), &[(0x100, &ret)]).unwrap();
        assert!(inline_calls(&near, true).is_err());
    }
}
