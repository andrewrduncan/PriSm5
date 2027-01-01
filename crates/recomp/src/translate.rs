//! Whole modules to arm64: every function of a module's image translated into one block of
//! code (the module's *blob*), placed at a fixed distance after the image wherever the module
//! is loaded. Guest addresses are computed relative to the code, so the blob needs no
//! relocation.
//!
//! Guest control flow:
//! - direct branches and calls inside the module are host branches;
//! - `call` pushes the guest return address on the guest stack, as x86 does, and the pair
//!   (guest return address, host return address) on the host stack, then `bl`s; `ret` pops
//!   both and returns natively when the guest address popped is the one the pair expects
//!   (nearly always). When it isn't (`longjmp`, exceptions, fibers), `ret_miss` looks for the
//!   address further up the host stack, then falls back to `dispatch`. The host return address
//!   of a pair is always the translation of its guest address, so the pairs are only a cache:
//!   dropping or skipping them costs time, never correctness.
//! - indirect branches go through `dispatch`: the thread's lookup cache, then `Cpu::resolve`
//!   (which knows each loaded module's entry points).
//!
//! Flags: each instruction is translated knowing which flags are live after it, from a
//! liveness analysis over its function. Flags are taken as dead across calls and returns and
//! at jumps to other functions (the x86-64 ABI), and as all live where the successors are
//! unknown.

use crate::a64::{Asm, Cond, Label, Shift, Size, SP};
use crate::image::Image;
use crate::lift::{Lifter, cond_of, guest_addr, x86_flags};
use crate::state::{LOOKUP_ENTRIES, flag, host, off};
use iced_x86::{ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};
use std::collections::{BTreeMap, HashMap, HashSet};

const T0: u32 = host::T[0];
const T1: u32 = host::T[1];
const T2: u32 = host::T[2];
const T3: u32 = host::T[3];
const T4: u32 = host::T[4];
const T5: u32 = host::T[5];
const TB: u32 = host::T[7];
const TA: u32 = host::T[8];
const CPU: u32 = host::CPU;
const RSP: u32 = host::gpr(4);
const RCX: u32 = host::gpr(1);
const LR: u32 = 30;
/// `brk` immediates of guest faults: x86's #GP (privileged instructions, `int n`, reserved
/// bits), and `int3` (a breakpoint, SIGTRAP on x86 too). `int n` is `brk #(BRK_INT + n)`.
pub const BRK_GP: u16 = 0xf4;
pub const BRK_INT3: u16 = 0xcc;
pub const BRK_INT: u16 = 0x100;

/// The host-stack pair that marks where the host entered guest code (its guest address).
pub const SENTINEL: u64 = !0;

/// A module's translation.
pub struct Translation {
    /// The code, to be placed at the image's base plus `blob_offset`.
    pub code: Vec<u32>,
    pub blob_offset: u64,
    /// The guest addresses (offsets in the image) translated code can be entered at, with the
    /// word offset of their translation, sorted.
    pub entries: Vec<(u64, u32)>,
    pub stubs: Stubs,
    pub stats: Stats,
    /// Where each guest instruction's translation starts: (word offset, guest offset), in
    /// code order. (For faults: the guest instruction a host address belongs to.)
    pub pcmap: Vec<(u32, u32)>,
}

impl Translation {
    /// The guest instruction (offset in the image) whose translation holds word `w`.
    pub fn guest_of(&self, w: u32) -> Option<u64> {
        let p = self.pcmap.partition_point(|e| e.0 <= w);
        (p > 0).then(|| self.pcmap[p - 1].1 as u64)
    }
}

/// The blob's shared pieces (word offsets).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stubs {
    /// Continue at the guest address in T0.
    pub dispatch: u32,
    /// Host to guest: called (`blr`) with the guest's state in the host registers, the guest
    /// address to start at in `Cpu::rip` and the guest return address on the guest stack;
    /// returns when the guest returns to that address.
    pub enter: u32,
    /// Back to the host from guest code (what the guest return address `enter` was given
    /// resolves to).
    pub exit: u32,
    /// A trap: what an address no translation covers resolves to.
    pub fail: u32,
    /// A `ret` whose guest address isn't the one its host-stack pair expects: T0 = the guest
    /// address returned to, T1 = it xor the pair's.
    pub ret_miss: u32,
}

#[derive(Default, Debug)]
pub struct Stats {
    pub functions: usize,
    /// Code reached by direct branches outside every `.eh_frame` function (the PLT, mostly).
    pub extra_regions: usize,
    pub instructions: usize,
    pub jump_tables: usize,
    pub jump_tables_unresolved: usize,
    /// Indirect jumps through a pointer in the image (`jmp [rip+X]`: the PLT's, mostly).
    pub got_jumps: usize,
    /// Direct branch targets with no translation (dispatched at run time).
    pub targets_unbound: usize,
    pub untranslated: BTreeMap<String, (usize, String)>,
    /// The title's patches (`patches`): calls placed, instructions relaxed.
    pub patch_calls: usize,
    pub relaxed: usize,
    /// Copies of the dispatch stubs in the blob (`ISLAND_WORDS`), and guest branch targets
    /// some branch could not reach directly (reached through `dispatch`).
    pub islands: usize,
    pub far_targets: usize,
}

impl Stats {
    pub fn untranslated_count(&self) -> usize {
        self.untranslated.values().map(|v| v.0).sum()
    }
}

/// Where a module's blob sits, from its image's start.
pub fn blob_offset(img: &Image) -> u64 {
    (img.bytes.len() as u64).div_ceil(1 << 20) << 20
}

/// A stretch of code translated together: an `.eh_frame` function (possibly cut short where
/// it runs into code already translated), or code found by following branches.
enum Unit {
    Range(u64, u64),
    List(Vec<Instruction>),
}

/// The instructions that start in [s, e). (The last one whole, also where it ends past `e`: code
/// patched into a game doesn't keep to the function table, as in a Gran Turismo 7 copy, whose
/// `add rsp, 8` across a function's end was cut into an invalid instruction.)
fn decode_range(img: &Image, s: u64, e: u64) -> Vec<Instruction> {
    let mut out = Vec::new();
    let room = (e as usize + 15).min(img.bytes.len());
    let mut d = Decoder::with_ip(64, &img.bytes[s as usize..room], s, DecoderOptions::NONE);
    while d.can_decode() && d.ip() < e {
        out.push(d.decode());
    }
    out
}

/// The flags `i` reads, and the flags it certainly writes (those whose earlier values are dead).
fn flag_use(i: &Instruction) -> (u64, u64) {
    let reads = x86_flags(i.rflags_read()) & flag::ARITH;
    let mut kill = x86_flags(i.rflags_modified()) & flag::ARITH;
    // A shift or rotate by cl leaves the flags alone when the count is 0 (and one by an
    // immediate that masks to 0 always does).
    if matches!(i.mnemonic(), Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror | Mnemonic::Rcl | Mnemonic::Rcr | Mnemonic::Shld | Mnemonic::Shrd) {
        let by_cl = (0..i.op_count()).any(|k| i.op_kind(k) == OpKind::Register && i.op_register(k) == Register::CL);
        let imm = (0..i.op_count()).find(|&k| matches!(i.op_kind(k), OpKind::Immediate8));
        let w64 = (0..i.op_count()).any(|k| (i.op_kind(k) == OpKind::Register && i.op_register(k).size() == 8) || (i.op_kind(k) == OpKind::Memory && i.memory_size().size() == 8));
        let zero = imm.is_some_and(|k| i.immediate(k) & if w64 { 63 } else { 31 } == 0);
        if by_cl || zero {
            kill = 0;
        }
    }
    // A repeated compare or scan with a count of 0 leaves them alone too.
    if matches!(i.mnemonic(), Mnemonic::Cmpsb | Mnemonic::Cmpsw | Mnemonic::Cmpsd | Mnemonic::Cmpsq | Mnemonic::Scasb | Mnemonic::Scasw | Mnemonic::Scasd | Mnemonic::Scasq) && (i.has_repe_prefix() || i.has_repne_prefix()) {
        kill = 0;
    }
    match i.flow_control() {
        // (The callee is free to change them.)
        FlowControl::Call | FlowControl::IndirectCall => (reads, flag::ARITH),
        _ => (reads, kill),
    }
}

fn can_fall_through(i: &Instruction) -> bool {
    matches!(i.flow_control(), FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall | FlowControl::ConditionalBranch) && !i.is_invalid()
}

/// Whether `i` writes `r` (any part of its full register).
fn writes(f: &mut InstructionInfoFactory, i: &Instruction, r: Register) -> bool {
    if matches!(i.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
        // (The callee may change any register the ABI doesn't preserve.)
        return !matches!(r.full_register(), Register::RBX | Register::RBP | Register::RSP | Register::R12 | Register::R13 | Register::R14 | Register::R15);
    }
    f.info(i).used_registers().iter().any(|u| u.register().full_register() == r.full_register() && matches!(u.access(), OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite))
}

/// The last instruction before `insns[from]` (in address order, within `n`) that writes `r`.
fn writer(f: &mut InstructionInfoFactory, insns: &[Instruction], from: usize, r: Register, n: usize) -> Option<usize> {
    (from.saturating_sub(n)..from).rev().find(|&m| writes(f, &insns[m], r))
}

/// The instructions whose write of `r` reaches `insns[at]` along the unit's control flow
/// (direct branches, falling through, and the jump-table edges `tables` known, (jump,
/// target) positions), or None when the register may also hold what it held on entering the
/// unit (an instruction nothing known leads to is reached), or more than `limit` instructions
/// are walked.
fn reaching(f: &mut InstructionInfoFactory, insns: &[Instruction], at: usize, r: Register, limit: usize, tables: &[(usize, usize)]) -> Option<Vec<usize>> {
    let pos: HashMap<u64, usize> = insns.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); insns.len()];
    for (k, i) in insns.iter().enumerate() {
        if k + 1 < insns.len() && can_fall_through(i) {
            preds[k + 1].push(k);
        }
        if matches!(i.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch)
            && let Some(&t) = pos.get(&i.near_branch_target())
        {
            preds[t].push(k);
        }
    }
    for &(j, t) in tables {
        preds[t].push(j);
    }
    let mut seen = vec![false; insns.len()];
    let mut work: Vec<usize> = preds[at].clone();
    let mut out = Vec::new();
    let mut walked = 0;
    if at == 0 {
        return None;
    }
    while let Some(n) = work.pop() {
        if std::mem::replace(&mut seen[n], true) {
            continue;
        }
        walked += 1;
        if walked > limit {
            return None;
        }
        if writes(f, &insns[n], r) {
            out.push(n);
            continue;
        }
        if n == 0 {
            return None;
        }
        if preds[n].is_empty() {
            // (Alignment padding falling into code is reached from nowhere: dead.)
            if matches!(insns[n].mnemonic(), Mnemonic::Nop | Mnemonic::Int3) {
                continue;
            }
            return None;
        }
        work.extend_from_slice(&preds[n]);
    }
    Some(out)
}

/// A jump table's targets, for the indirect jump `insns[k]`: the shapes compilers emit,
/// position-independent (`lea b, [rip+T]` ... `movsxd x, [b+i*4]; add x, b; jmp x`, either
/// register the sum) or absolute (`jmp [T+i*8]`, `mov x, [b+i*8]; jmp x`, entries relocated).
/// The bound comes from the `cmp i, N; ja` guarding it; without one, entries are read while
/// they land on instructions. Every target must start an instruction of the unit.
///
/// `any`: where the table's address can't be told, every table the unit could mean (each
/// address it loads into the register): the addresses the jump may go to, not a table.
///
/// With the targets, whether they are known to be all of them: false when the table's address
/// was the nearest write's (a guess) or its length unknown (entries read while they land on
/// instructions). Flag liveness takes only a complete list as the jump's successors.
fn jump_table(insns: &[Instruction], k: usize, img: &Image, relative: &HashMap<u64, u64>, is_insn: &dyn Fn(u64) -> bool, edges: &[(usize, usize)], any: bool) -> Option<(Vec<u64>, bool)> {
    let complete = std::cell::Cell::new(true);
    jump_table_inner(insns, k, img, relative, is_insn, edges, any, &complete).map(|t| (t, complete.get()))
}

#[allow(clippy::too_many_arguments)]
fn jump_table_inner(insns: &[Instruction], k: usize, img: &Image, relative: &HashMap<u64, u64>, is_insn: &dyn Fn(u64) -> bool, edges: &[(usize, usize)], any: bool, complete: &std::cell::Cell<bool>) -> Option<Vec<u64>> {
    let f = &mut InstructionInfoFactory::new();
    let j = &insns[k];
    let same = |a: Register, b: Register| a != Register::None && b != Register::None && a.full_register() == b.full_register();
    // The load from the table: (its position, table register or None, index register, scale,
    // displacement, entries relative to the table).
    // (And, for `movsxd x, [b+i*4]; add x, c`: c and where it is added, which must hold b's
    // value.)
    let mut addend: Option<(usize, Register)> = None;
    let load: (usize, Register, Register, u32, u64, bool) = if j.op0_kind() == OpKind::Memory {
        if j.memory_index() == Register::None || j.memory_index_scale() != 8 || j.is_ip_rel_memory_operand() {
            return None;
        }
        (k, j.memory_base(), j.memory_index(), 8, j.memory_displacement64(), false)
    } else {
        let x = j.op0_register();
        let w = writer(f, insns, k, x, 16)?;
        let p = &insns[w];
        if p.mnemonic() == Mnemonic::Add && p.op1_kind() == OpKind::Register && same(p.op0_register(), x) {
            let r = p.op1_register();
            let mut found = None;
            for (l, b) in [(x, r), (r, x)] {
                if let Some(q) = writer(f, insns, w, l, 16) {
                    let m = &insns[q];
                    if m.mnemonic() == Mnemonic::Movsxd && m.op1_kind() == OpKind::Memory && m.memory_index_scale() == 4 && m.memory_base() != Register::None && !m.is_ip_rel_memory_operand() {
                        if !same(m.memory_base(), b) {
                            addend = Some((w, b));
                        }
                        found = Some((q, m.memory_base(), m.memory_index(), 4, m.memory_displacement64(), true));
                        break;
                    }
                }
            }
            found?
        } else if p.mnemonic() == Mnemonic::Mov && p.op1_kind() == OpKind::Memory && p.memory_index_scale() == 8 && !p.is_ip_rel_memory_operand() {
            (w, p.memory_base(), p.memory_index(), 8, p.memory_displacement64(), false)
        } else {
            return None;
        }
    };
    let (at, base, index, scale, disp, pic) = load;
    // The bound: a compare of the index (or a register it was copied from) with an immediate,
    // and the jump past the table on it.
    let mut count = None;
    let mut idx = vec![index];
    for m in (at.saturating_sub(32)..at).rev() {
        let p = &insns[m];
        if p.mnemonic() == Mnemonic::Cmp && p.op0_kind() == OpKind::Register && idx.iter().any(|&r| same(r, p.op0_register())) && p.op1_kind() != OpKind::Register && p.op1_kind() != OpKind::Memory {
            let n = p.immediate(1) & 0xffff_ffff;
            let jcc = insns[m + 1..at].iter().find(|x| x.flow_control() == FlowControl::ConditionalBranch);
            count = match jcc.map(|x| x.condition_code()) {
                Some(ConditionCode::a) => Some(n + 1),
                Some(ConditionCode::ae) => Some(n),
                _ => None,
            };
            break;
        }
        // (`and i, 2^k - 1` bounds it too.)
        if p.mnemonic() == Mnemonic::And && p.op0_kind() == OpKind::Register && idx.iter().any(|&r| same(r, p.op0_register())) && matches!(p.op1_kind(), OpKind::Immediate8 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32 | OpKind::Immediate32to64) {
            let m = p.immediate(1) & 0xffff_ffff;
            if (m + 1).is_power_of_two() {
                count = Some(m + 1);
            }
            break;
        }
        if let Some(&r) = idx.iter().find(|&&r| writes(f, p, r)) {
            let copy = matches!(p.mnemonic(), Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsxd) && p.op1_kind() == OpKind::Register;
            if !copy {
                break;
            }
            idx.retain(|&x| !same(x, r));
            idx.push(p.op1_register());
        }
    }
    // The table at `table`: its targets.
    let targets = |table: u64| -> Option<Vec<u64>> {
        let entry = |n: u64| -> Option<u64> {
            let at = table.checked_add(n * scale as u64)?;
            if pic {
                let b = img.bytes.get(at as usize..at as usize + 4)?;
                Some(table.wrapping_add(i32::from_le_bytes(b.try_into().unwrap()) as i64 as u64))
            } else {
                relative.get(&at).copied()
            }
        };
        let mut out = Vec::new();
        match count {
            Some(n) if n <= 1 << 16 => {
                for e in 0..n {
                    let t = entry(e)?;
                    if !is_insn(t) {
                        return None;
                    }
                    out.push(t);
                }
            }
            _ => {
                complete.set(false);
                for e in 0..4096 {
                    match entry(e) {
                        Some(t) if is_insn(t) => out.push(t),
                        _ => break,
                    }
                }
                if out.is_empty() {
                    return None;
                }
            }
        }
        Some(out)
    };
    if base == Register::None {
        return targets(disp);
    }
    let value = |f: &mut InstructionInfoFactory, at: usize, r: Register, extra: &[(usize, usize)]| value_of(f, insns, at, r, extra, 4);
    let checked = |f: &mut InstructionInfoFactory, b: u64, extra: &[(usize, usize)]| -> bool {
        addend.is_none_or(|(w, c)| value(f, w, c, extra) == Some(b))
    };
    // The table's address in a register: the `lea r, [rip+T]` every write of it reaching the
    // load is (set before a loop, say, or on each path; copied through other registers).
    match value(f, at, base, edges) {
        Some(b) if checked(f, b, edges) => return targets(b.wrapping_add(disp)),
        Some(_) => return None,
        None => {}
    }
    let lea_of = |p: &Instruction| (p.mnemonic() == Mnemonic::Lea && p.is_ip_rel_memory_operand()).then(|| p.memory_displacement64());
    // Code the known flow doesn't reach on the way (reached through this very table, in a
    // loop; or a landing pad, or a jump not resolved). Each address the unit loads into the
    // register, tried: its table is the one if, with the table's own edges, the register holds
    // that address at the load.
    let loads: Vec<u64> = insns.iter().filter(|p| writes(f, p, base)).filter_map(lea_of).collect();
    if any {
        let mut all: Vec<u64> = loads.iter().filter_map(|&c| targets(c.wrapping_add(disp))).flatten().collect();
        all.sort_unstable();
        all.dedup();
        return (!all.is_empty()).then_some(all);
    }
    let mut tried = HashSet::new();
    for c in loads {
        if !tried.insert(c) {
            continue;
        }
        let Some(out) = targets(c.wrapping_add(disp)) else { continue };
        let pos = |g: u64| insns.binary_search_by_key(&g, |x| x.ip()).ok();
        let mut with: Vec<(usize, usize)> = edges.to_vec();
        with.extend(out.iter().filter_map(|&g| pos(g)).map(|p| (k, p)));
        if value(f, at, base, &with) == Some(c) && checked(f, c, &with) {
            return Some(out);
        }
    }
    // Else (the flow still not known) the nearest write before it in the code, as compilers
    // place it.
    complete.set(false);
    let b = lea_of(&insns[writer(f, insns, at, base, 256)?])?;
    if addend.is_some_and(|(w, c)| !same(c, base) && writer(f, insns, w, c, 256).and_then(|v| lea_of(&insns[v]).or_else(|| copy_of(&insns[v]).and_then(|r| writer(f, insns, v, r, 256).and_then(|u| lea_of(&insns[u]))))) != Some(b)) {
        return None;
    }
    targets(b.wrapping_add(disp))
}

/// `mov r, s` (64-bit registers): s.
fn copy_of(p: &Instruction) -> Option<Register> {
    (p.mnemonic() == Mnemonic::Mov && p.op0_kind() == OpKind::Register && p.op1_kind() == OpKind::Register && p.op0_register().is_gpr64() && p.op1_register().is_gpr64()).then(|| p.op1_register())
}

/// The address register `r` holds at `insns[at]`: the `lea r, [rip+T]` (or a 64-bit copy of
/// a register holding it, `depth` copies deep) every write of it reaching there is.
fn value_of(f: &mut InstructionInfoFactory, insns: &[Instruction], at: usize, r: Register, edges: &[(usize, usize)], depth: u32) -> Option<u64> {
    let ws = reaching(f, insns, at, r, 1 << 16, edges)?;
    let mut t = None;
    for w in ws {
        let p = &insns[w];
        let a = if p.mnemonic() == Mnemonic::Lea && p.is_ip_rel_memory_operand() {
            p.memory_displacement64()
        } else if let Some(s) = copy_of(p).filter(|_| depth > 0) {
            value_of(f, insns, w, s, edges, depth - 1)?
        } else {
            return None;
        };
        if t.is_some_and(|t| t != a) {
            return None;
        }
        t = Some(a);
    }
    t
}

/// One unit's analysis: its instructions, the flags live after each, its jump tables.
struct Analysed {
    insns: Vec<Instruction>,
    live_out: Vec<u64>,
    tables: HashMap<usize, Vec<u64>>,
    /// The tables whose targets may not be all of them (`jump_table`).
    partial: HashSet<usize>,
    /// Where the indirect jumps not resolved may go (each table the unit could mean): entry
    /// points, for `dispatch` to find.
    maybe: Vec<u64>,
}

fn analyse(insns: Vec<Instruction>, img: &Image, relative: &HashMap<u64, u64>, starts: &HashSet<u64>) -> Analysed {
    let n = insns.len();
    let pos = |ip: u64| insns.binary_search_by_key(&ip, |x| x.ip()).ok();
    let is_insn = |ip: u64| pos(ip).is_some();
    // (Again while more are found: code reached only through one table can hold another's
    // base.)
    let mut tables: HashMap<usize, Vec<u64>> = HashMap::new();
    let mut partial: HashSet<usize> = HashSet::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    loop {
        let before = tables.len();
        for k in 0..n {
            if insns[k].flow_control() == FlowControl::IndirectBranch
                && !tables.contains_key(&k)
                && let Some((t, complete)) = jump_table(&insns, k, img, relative, &is_insn, &edges, false)
            {
                edges.extend(t.iter().filter_map(|&g| pos(g)).map(|p| (k, p)));
                if !complete {
                    partial.insert(k);
                }
                tables.insert(k, t);
            }
        }
        if tables.len() == before {
            break;
        }
    }
    let uses: Vec<(u64, u64)> = insns.iter().map(flag_use).collect();
    let mut live_in = vec![0u64; n];
    let mut live_out = vec![0u64; n];
    let elsewhere = |t: u64| if starts.contains(&t) { 0 } else { flag::ARITH };
    loop {
        let mut changed = false;
        for k in (0..n).rev() {
            let i = &insns[k];
            let fall = || if k + 1 < n && insns[k + 1].ip() == i.next_ip() { live_in[k + 1] } else { flag::ARITH };
            let target = |t: u64| match pos(t) {
                Some(p) => live_in[p],
                None => elsewhere(t),
            };
            let out = if i.is_invalid() {
                0
            } else {
                match i.flow_control() {
                    FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => fall(),
                    FlowControl::ConditionalBranch => fall() | target(i.near_branch_target()),
                    FlowControl::UnconditionalBranch => target(i.near_branch_target()),
                    FlowControl::IndirectBranch => match tables.get(&k) {
                        Some(ts) if !partial.contains(&k) => ts.iter().fold(0, |a, &t| a | target(t)),
                        _ => flag::ARITH,
                    },
                    _ => 0,
                }
            };
            let v = uses[k].0 | (out & !uses[k].1);
            if v != live_in[k] || out != live_out[k] {
                live_in[k] = v;
                live_out[k] = out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut maybe = Vec::new();
    for k in 0..n {
        if insns[k].flow_control() == FlowControl::IndirectBranch
            && !tables.contains_key(&k)
            && let Some((t, _)) = jump_table(&insns, k, img, relative, &is_insn, &edges, true)
        {
            maybe.extend(t);
        }
    }
    Analysed { insns, live_out, tables, partial, maybe }
}

/// Decodes from `seed` along every path (outside the functions `inside` covers): code reached
/// by branches that no `.eh_frame` entry describes.
fn descend(img: &Image, seed: u64, inside: &dyn Fn(u64) -> bool, seen: &mut HashSet<u64>) -> Vec<Instruction> {
    let mut out = Vec::new();
    let mut work = vec![seed];
    while let Some(s) = work.pop() {
        let mut ip = s;
        loop {
            if ip < img.code.0 || ip >= img.code.1 || inside(ip) || !seen.insert(ip) {
                break;
            }
            let i = Decoder::with_ip(64, &img.bytes[ip as usize..img.code.1 as usize], ip, DecoderOptions::NONE).decode();
            out.push(i);
            if i.is_invalid() {
                break;
            }
            match i.flow_control() {
                FlowControl::ConditionalBranch => work.push(i.near_branch_target()),
                FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => {}
                _ => break,
            }
            ip = i.next_ip();
        }
    }
    out.sort_by_key(|i| i.ip());
    out
}

struct Emitter<'a> {
    a: Asm,
    blob: u64,
    labels: HashMap<u64, Label>,
    dispatch: Label,
    ret_miss: Label,
    stats: &'a mut Stats,
    pcmap: Vec<(u32, u32)>,
    patches: &'a crate::patches::Applied,
    /// Guest targets reached by their address instead of a direct branch (out of its reach).
    far: HashSet<u64>,
    /// Where the stubs `dispatch` and `ret_miss` name were placed.
    island: usize,
    /// The thunk room of each island ([`thunk_words`]).
    thunk_words: usize,
}

/// A blob's code between copies of the dispatch stubs: `b` and `bl` reach ±32 Mi words (128
/// MiB), so every branch to `dispatch` or `ret_miss` reaches the copy before its unit while
/// units stay under the other half. (Modules this size or smaller have the one copy at the
/// blob's start.)
const ISLAND_WORDS: usize = 1 << 24;
/// Room in each island (and after the stubs) for code made while the translation runs: an
/// access patched to reach relocated guest memory (`rt::relocate_fault`) branches to code
/// placed here, within a branch's reach (islands are 64 MiB apart, a branch reaches 128 MiB).
/// Filled with [`THUNK_MARK`] until used. 512 KiB is some 6000 thunks a room, and each access
/// has two or three rooms in reach (128 KiB ran out in Madden with all its memory relocated,
/// `DS_RELOCATE_ALL`); 512 KiB ran out in Gran Turismo 7, whose pools nearly all lie where macOS
/// lets nothing be mapped: 64 MiB of code, over 32,000 accesses patched before its first race. So
/// a room is a sixteenth of the code, from 512 KiB up to 4 MiB.
pub fn thunk_words(code_bytes: u64) -> usize {
    (code_bytes as usize / 16 / 4).clamp(1 << 17, 1 << 20) & !3
}
/// Instructions between a conditional branch and its target that a short branch surely spans (1 MiB:
/// 16 words for each).
const NEAR_INSNS: usize = 1 << 14;
/// `udf #0x5054`: a word of unused thunk room (no translation emits it otherwise).
pub const THUNK_MARK: u32 = 0x0000_5054;

fn thunk_area(a: &mut Asm, words: usize) {
    for _ in 0..words {
        a.emit(THUNK_MARK);
    }
}

impl Emitter<'_> {
    fn label(&mut self, g: u64) -> Label {
        if let Some(&l) = self.labels.get(&g) {
            return l;
        }
        let l = self.a.label();
        self.labels.insert(g, l);
        l
    }

    /// Branch to guest `t` on `c` (`None`: always), as a short branch when `near` (in the same
    /// unit, at most [`NEAR_INSNS`] away), else over an inverted one.
    fn branch_if(&mut self, c: Option<Cond>, t: u64, near: bool) {
        let l = self.label(t);
        // (A conditional branch `near` stays in its unit; a `b` reaches as far as any.)
        if (c.is_none() || !near) && self.far.contains(&t) {
            // (Out of a branch's reach: by its address; T0 and flags are free at a branch.)
            let skip = self.a.label();
            if let Some(c) = c {
                self.a.b_cond(c.invert(), skip);
            }
            self.a.adr_far(T0, l);
            self.a.br(T0);
            self.a.bind(skip);
            return;
        }
        match c {
            None => self.a.b(l),
            Some(c) if near => self.a.b_cond(c, l),
            Some(c) => {
                let skip = self.a.label();
                self.a.b_cond(c.invert(), skip);
                self.a.b(l);
                self.a.bind(skip);
            }
        }
    }

    /// Pushes the guest return address (and the host pair), then `bl`s to `to` (None: to
    /// `dispatch` with the target in T2 moved to T0), or `blr`s where `far`.
    fn call(&mut self, i: &Instruction, to: Option<Label>, far: bool) {
        let a = &mut self.a;
        guest_addr(a, T0, i.next_ip(), Some(self.blob));
        a.str_pre(Size::X, T0, RSP, -8);
        let after = a.label();
        a.adr(T1, after);
        a.stp_pre(T0, T1, SP, -16);
        match to {
            Some(l) if far => {
                a.adr_far(T2, l);
                a.blr(T2);
            }
            Some(l) => a.bl(l),
            None => {
                a.mov(true, T0, T2);
                a.bl(self.dispatch);
            }
        }
        a.bind(after);
    }

    fn unit(&mut self, u: &Analysed) {
        let local_ret_miss = self.a.label();
        let mut used_ret_miss = false;
        // (Within a conditional branch's reach too, 2^18 words: Street Fighter 6 has a function of
        // more. An instruction comes to a few words, `NEAR_INSNS` of them to far fewer than that.)
        let near = |k: usize, t: u64| u.insns.binary_search_by_key(&t, |x| x.ip()).is_ok_and(|to| to.abs_diff(k) < NEAR_INSNS);
        for (k, i) in u.insns.iter().enumerate() {
            if let Some(&l) = self.labels.get(&i.ip()) {
                self.a.bind(l);
            }
            self.stats.instructions += 1;
            self.pcmap.push((self.a.len() as u32, i.ip() as u32));
            if i.is_invalid() {
                self.a.emit(0); // udf #0: x86's #UD is SIGILL too.
                continue;
            }
            let live = u.live_out[k];
            // (The title's patches: a call before the instruction, its accesses unordered.)
            if let Some(arg) = self.patches.call(i.ip()) {
                crate::glue::call_host(&mut self.a, crate::state::off::PATCH, arg);
                self.stats.patch_calls += 1;
            }
            let relaxed = self.patches.relaxed(i.ip());
            self.stats.relaxed += relaxed as usize;
            match i.flow_control() {
                FlowControl::Next => {
                    let mark = self.a.len();
                    let mut l = Lifter::new(&mut self.a, live);
                    l.guest_pc = Some(self.blob);
                    l.relaxed = relaxed;
                    if let Err(e) = l.lift(i) {
                        self.a.code.truncate(mark);
                        self.a.emit(0);
                        let s = self.stats.untranslated.entry(format!("{:?}", i.code())).or_insert((0, format!("{i}: {}", e.0)));
                        s.0 += 1;
                    }
                }
                FlowControl::Call => {
                    let t = i.near_branch_target();
                    let l = self.label(t);
                    self.call(i, Some(l), self.far.contains(&t));
                }
                FlowControl::IndirectCall => {
                    let mut l = Lifter::new(&mut self.a, live);
                    l.guest_pc = Some(self.blob);
                    l.relaxed = relaxed;
                    if l.operand0_into(i, T2).is_err() {
                        self.a.emit(0);
                        continue;
                    }
                    self.call(i, None, false);
                }
                FlowControl::Return => {
                    let a = &mut self.a;
                    a.ldr_post(Size::X, T0, RSP, 8);
                    if i.op_count() > 0 {
                        a.mov_imm(true, T1, i.immediate16() as u64);
                        a.add(true, RSP, RSP, T1);
                    }
                    a.ldp_post(T1, LR, SP, 16);
                    a.eor(true, T1, T1, T0);
                    a.cbnz(true, T1, local_ret_miss);
                    a.ret();
                    used_ret_miss = true;
                }
                FlowControl::UnconditionalBranch => {
                    self.branch_if(None, i.near_branch_target(), true);
                }
                FlowControl::IndirectBranch => {
                    let mut l = Lifter::new(&mut self.a, live);
                    l.guest_pc = Some(self.blob);
                    l.relaxed = relaxed;
                    if l.operand0_into(i, T0).is_err() {
                        self.a.emit(0);
                        continue;
                    }
                    self.a.b(self.dispatch);
                }
                FlowControl::ConditionalBranch => {
                    let t = i.near_branch_target();
                    let nr = near(k, t);
                    match i.mnemonic() {
                        Mnemonic::Jrcxz | Mnemonic::Jecxz => {
                            let skip = self.a.label();
                            self.a.cbnz(i.mnemonic() == Mnemonic::Jrcxz, RCX, skip);
                            self.branch_if(None, t, nr);
                            self.a.bind(skip);
                        }
                        Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne => {
                            if i.op0_register() == Register::ECX || i.op1_register() == Register::ECX {
                                self.a.emit(0);
                                self.stats.untranslated.entry(format!("{:?}", i.code())).or_insert((0, format!("{i}: ecx count"))).0 += 1;
                                continue;
                            }
                            let skip = self.a.label();
                            self.a.sub_imm(true, RCX, RCX, 1);
                            self.a.cbz(true, RCX, skip);
                            let c = match i.mnemonic() {
                                Mnemonic::Loope => Some(Cond::Eq),
                                Mnemonic::Loopne => Some(Cond::Ne),
                                _ => None,
                            };
                            self.branch_if(c, t, nr);
                            self.a.bind(skip);
                        }
                        _ => match i.condition_code() {
                            cc @ (ConditionCode::p | ConditionCode::np) => {
                                // PF lives in bit 2 of the PF/AF register.
                                let skip = self.a.label();
                                if cc == ConditionCode::p {
                                    self.a.tbz(host::PFAF, 2, skip);
                                } else {
                                    self.a.tbnz(host::PFAF, 2, skip);
                                }
                                self.branch_if(None, t, nr);
                                self.a.bind(skip);
                            }
                            cc => {
                                let c = cond_of(cc).expect("condition");
                                self.branch_if(Some(c), t, nr);
                            }
                        },
                    }
                }
                // int3, int n: a trap; ud2 and the like: an illegal instruction.
                FlowControl::Interrupt => match i.mnemonic() {
                    Mnemonic::Int3 => self.a.brk(BRK_INT3),
                    Mnemonic::Int => self.a.brk(BRK_INT + i.immediate8() as u16),
                    _ => self.a.brk(BRK_GP),
                },
                _ => self.a.emit(0),
            }
            // Falling off the unit's code (into the next function, or code elsewhere).
            if can_fall_through(i) && (k + 1 == u.insns.len() || u.insns[k + 1].ip() != i.next_ip()) {
                self.branch_if(None, i.next_ip(), false);
            }
        }
        if used_ret_miss {
            self.a.bind(local_ret_miss);
            self.a.b(self.ret_miss);
        }
    }
}

/// The shared stubs, at the blob's start.
/// `dispatch` and `ret_miss` bound here (their word offsets).
fn dispatch_stubs(a: &mut Asm, dispatch_l: Label, ret_miss_l: Label) -> (u32, u32) {
    // dispatch: T0 = the guest address.
    a.bind(dispatch_l);
    let dispatch = a.len() as u32;
    let miss = a.label();
    a.ldr(Size::X, TB, CPU, off::LOOKUP as i64);
    a.eor_sh(true, TA, T0, T0, Shift::Lsr, 15);
    a.and_imm(true, TA, TA, LOOKUP_ENTRIES as u64 - 1);
    a.add_sh(true, TB, TB, TA, Shift::Lsl, 4);
    a.ldp(TA, TB, TB, 0);
    a.eor(true, TA, TA, T0);
    a.cbnz(true, TA, miss);
    a.br(TB);
    a.bind(miss);
    a.str(Size::X, T0, CPU, off::TARGET as i64);
    crate::glue::call_host_with(a, off::RESOLVE, |_| {});
    a.ldr(Size::X, T0, CPU, off::TARGET as i64);
    a.br(T0);

    // ret_miss: T0 = the guest address returned to, T1 = it xor the popped pair's.
    a.bind(ret_miss_l);
    let ret_miss = a.len() as u32;
    let scan = a.label();
    a.eor(true, T1, T1, T0);
    a.add_imm(true, T2, T1, 1);
    a.cbnz(true, T2, scan);
    // (The pair popped was the host's entry mark: it stays.)
    a.sub_imm(true, SP, SP, 16);
    a.b(dispatch_l);
    a.bind(scan);
    let (top, fail, found) = (a.label(), a.label(), a.label());
    a.mov_from_sp(T3);
    a.movz(true, T4, 16, 0);
    a.bind(top);
    a.ldp(T1, T2, SP, 0);
    a.add_imm(true, T5, T1, 1);
    a.cbz(true, T5, fail);
    a.add_imm(true, SP, SP, 16);
    a.eor(true, T5, T1, T0);
    a.cbz(true, T5, found);
    a.sub_imm(true, T4, T4, 1);
    a.cbnz(true, T4, top);
    a.bind(fail);
    a.mov_to_sp(T3);
    a.b(dispatch_l);
    a.bind(found);
    a.br(T2);
    (dispatch, ret_miss)
}

fn stubs(e: &mut Emitter) -> Stubs {
    let (dispatch, ret_miss) = dispatch_stubs(&mut e.a, e.dispatch, e.ret_miss);
    let a = &mut e.a;
    // enter / exit.
    let enter = a.len() as u32;
    let exit_l = a.label();
    a.movn(true, T0, 0, 0);
    a.stp_pre(T0, LR, SP, -16);
    a.ldr(Size::X, T0, RSP, 0);
    a.adr(T1, exit_l);
    a.stp_pre(T0, T1, SP, -16);
    a.ldr(Size::X, T0, CPU, off::RIP as i64);
    a.b(e.dispatch);
    a.bind(exit_l);
    let exit = a.len() as u32;
    let again = a.new_bound();
    a.ldp_post(T0, T1, SP, 16);
    a.add_imm(true, T2, T0, 1);
    a.cbnz(true, T2, again);
    a.br(T1);

    let fail = a.len() as u32;
    a.brk(0x5e);
    thunk_area(a, e.thunk_words);
    Stubs { dispatch, enter, exit, fail, ret_miss }
}

/// Translates every function of `img`.
/// The values relocations put in the image: (offset, value as an image offset).
fn relative_values(img: &Image) -> HashMap<u64, u64> {
    let mut relative = HashMap::new();
    for r in &img.relocs {
        match r.symbol {
            None => {
                relative.insert(r.offset, r.addend as u64);
            }
            Some(Some(a)) => {
                relative.insert(r.offset, a.wrapping_add(r.addend as u64));
            }
            _ => {}
        }
    }
    relative
}

/// What translating more of a module at run time needs, kept from its image.
pub struct More {
    patches: crate::patches::Applied,
    img: Image,
    relative: HashMap<u64, u64>,
    starts: HashSet<u64>,
}

/// Code translated at run time ([`More::translate`]): its words, to go at the chunk's offset,
/// and its entry points and pc map with word offsets from the chunk's start.
pub struct Chunk {
    pub code: Vec<u32>,
    pub entries: Vec<(u64, u32)>,
    pub pcmap: Vec<(u32, u32)>,
}

impl More {
    pub fn new(img: Image) -> Result<More, String> {
        More::patched(img, crate::patches::Applied::default())
    }

    /// [`More::new`] with the title's patches for the module.
    pub fn patched(img: Image, patches: crate::patches::Applied) -> Result<More, String> {
        let starts = img.functions()?.iter().map(|f| f.0).collect();
        let relative = relative_values(&img);
        Ok(More { patches, img, relative, starts })
    }

    /// The code reached from `seed` (an image offset) that the module's translation lacks,
    /// translated to go at image offset `at`: followed until it reaches code `known` says has
    /// a translation. `dispatch` and `ret_miss` are the module's stubs (image offsets); they
    /// must be within a branch's reach (128 MiB) of `at`.
    pub fn translate(&self, seed: u64, at: u64, dispatch: u64, ret_miss: u64, known: &dyn Fn(u64) -> bool) -> Result<Chunk, String> {
        let img = &self.img;
        if seed < img.code.0 || seed >= img.code.1 {
            return Err(format!("{seed:#x} is not in the module's code"));
        }
        let mut seen = HashSet::new();
        let insns = descend(img, seed, &|ip| ip != seed && known(ip), &mut seen);
        if insns.is_empty() {
            return Err(format!("no code at {seed:#x}"));
        }
        let mut entries: HashSet<u64> = HashSet::from([seed]);
        let mut targets: HashSet<u64> = HashSet::new();
        for i in &insns {
            if matches!(i.flow_control(), FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch) {
                targets.insert(i.near_branch_target());
            }
            if matches!(i.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
                entries.insert(i.next_ip());
            }
        }
        let mut stats = Stats::default();
        let mut a = Asm::new();
        let dispatch_l = a.label();
        let ret_miss_l = a.label();
        // (The stubs through branches here, at the chunk's start.)
        for (l, to) in [(dispatch_l, dispatch), (ret_miss_l, ret_miss)] {
            a.bind(l);
            let d = (to as i64 - (at + 4 * a.len() as u64) as i64) / 4;
            if !(-(1 << 25)..1 << 25).contains(&d) {
                return Err(format!("the stubs are out of a branch's reach of {at:#x}"));
            }
            a.emit(0x1400_0000 | (d as u32 & 0x03ff_ffff));
        }
        let mut em = Emitter { a, blob: at, labels: HashMap::new(), dispatch: dispatch_l, ret_miss: ret_miss_l, stats: &mut stats, pcmap: Vec::new(), patches: &self.patches, far: HashSet::new(), island: 0, thunk_words: 0 };
        for &t in targets.iter().chain(entries.iter()) {
            em.label(t);
        }
        let an = analyse(insns, img, &self.relative, &self.starts);
        let mut table_entries = Vec::new();
        for &t in an.tables.values().flatten().chain(an.maybe.iter()) {
            table_entries.push(t);
            em.label(t);
        }
        em.unit(&an);
        let mut out: Vec<(u64, u32)> = Vec::new();
        for g in entries.iter().chain(table_entries.iter()) {
            if let Some(p) = em.labels.get(g).and_then(|l| em.a.label_pos(*l)) {
                out.push((*g, p));
            }
        }
        out.sort_unstable();
        out.dedup();
        let unbound: Vec<(u64, Label)> = em.labels.iter().filter(|(_, l)| em.a.label_pos(**l).is_none()).map(|(g, l)| (*g, *l)).collect();
        for (g, l) in unbound {
            em.a.bind(l);
            guest_addr(&mut em.a, T0, g, Some(at));
            em.a.b(em.dispatch);
        }
        let pcmap = std::mem::take(&mut em.pcmap);
        let mut a = em.a;
        a.finish()?;
        Ok(Chunk { code: a.code, entries: out, pcmap })
    }
}

pub fn translate(img: &Image) -> Result<Translation, String> {
    translate_patched(img, &crate::patches::Applied::default())
}

/// [`translate`] with the title's patches for the module.
pub fn translate_patched(img: &Image, patches: &crate::patches::Applied) -> Result<Translation, String> {
    let _progress = crate::progress::Over;
    let funcs = img.functions()?;
    let mut stats = Stats { functions: funcs.len(), ..Default::default() };
    let starts_v: Vec<u64> = funcs.iter().map(|f| f.0).collect();
    let inside = |ip: u64| match funcs.binary_search_by_key(&ip, |f| f.0) {
        Ok(_) => true,
        Err(0) => false,
        Err(p) => ip < funcs[p - 1].1,
    };
    let relative = relative_values(img);
    // (The loader relocates after the translation is made, which reads the image as the file
    // has it: a relocation in a function's instructions would leave the translation with the
    // unrelocated value. Position-independent modules have none; one that has is refused.)
    if let Some(r) = img.relocs.iter().find(|r| inside(r.offset) || inside(r.offset + 7)) {
        return Err(format!("a relocation in code at {:#x} ({}): text relocations are not translated", r.offset, r.name));
    }

    // Pass 1: the units (functions, cut where they run into code translated before them,
    // and the code outside them reached by branches), the labels every branch needs, and the
    // entry points.
    let code_len = (img.code.1 - img.code.0) as usize;
    let mut started = vec![0u64; code_len.div_ceil(64)];
    let bit = |v: &mut Vec<u64>, ip: u64| -> bool {
        let o = (ip - img.code.0) as usize;
        let was = v[o / 64] >> (o % 64) & 1 != 0;
        v[o / 64] |= 1 << (o % 64);
        was
    };
    let mut units = Vec::new();
    let mut targets: HashSet<u64> = HashSet::new();
    // Addresses only fallen through to (after a call that doesn't return, mostly).
    let mut falls: HashSet<u64> = HashSet::new();
    let mut entries: HashSet<u64> = starts_v.iter().copied().collect();
    entries.insert(img.entry);
    let mut outside = Vec::new();
    let in_code = |t: u64| t >= img.code.0 && t < img.code.1;
    let note = |i: &Instruction, targets: &mut HashSet<u64>, entries: &mut HashSet<u64>, outside: &mut Vec<u64>, falls: &mut HashSet<u64>| {
        match i.flow_control() {
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch => {
                let t = i.near_branch_target();
                targets.insert(t);
                falls.remove(&t);
                if in_code(t) && !inside(t) {
                    outside.push(t);
                }
                // (Functions only called directly too: code translated at run time calls them, and
                // would translate each again, and all it calls. STAR WARS: Galactic Racer made
                // 43,287 such pieces before its first picture.)
                if i.flow_control() == FlowControl::Call && in_code(t) {
                    entries.insert(t);
                }
            }
            _ => {}
        }
        if matches!(i.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
            entries.insert(i.next_ip());
        }
        if i.mnemonic() == Mnemonic::Lea && i.is_ip_rel_memory_operand() && in_code(i.memory_displacement64()) {
            // (A function whose address is taken, translated also where no function list has it.)
            let t = i.memory_displacement64();
            entries.insert(t);
            if !inside(t) {
                outside.push(t);
            }
        }
    };
    for &(s, e) in &funcs {
        let insns = decode_range(img, s, e);
        let mut end = e;
        for (k, i) in insns.iter().enumerate() {
            if bit(&mut started, i.ip()) {
                // Runs into code translated already: continue there.
                targets.insert(i.ip());
                end = i.ip();
                break;
            }
            note(i, &mut targets, &mut entries, &mut outside, &mut falls);
            if can_fall_through(i) && k + 1 == insns.len() {
                targets.insert(i.next_ip());
                falls.insert(i.next_ip());
            }
        }
        if end > s {
            units.push(Unit::Range(s, end));
        }
    }
    // Where the module can be entered from outside its code (its entry, init and fini, its
    // symbols, the code addresses in its data): translated, as entry points, also where no
    // function holds them.
    let roots: Vec<u64> = std::iter::once(img.entry)
        .chain(img.init.iter().copied())
        .chain(img.symbols.iter().map(|s| s.1))
        .chain(relative.values().copied())
        .filter(|&r| in_code(r))
        .collect();
    for r in roots {
        entries.insert(r);
        if !inside(r) {
            outside.push(r);
        }
    }
    let mut seen = HashSet::new();
    while let Some(t) = outside.pop() {
        let list = descend(img, t, &inside, &mut seen);
        if list.is_empty() {
            continue;
        }
        let mut kept = Vec::new();
        for (k, i) in list.iter().enumerate() {
            if bit(&mut started, i.ip()) {
                targets.insert(i.ip());
                continue;
            }
            note(i, &mut targets, &mut entries, &mut outside, &mut falls);
            if can_fall_through(i) && (k + 1 == list.len() || list[k + 1].ip() != i.next_ip()) {
                targets.insert(i.next_ip());
                falls.insert(i.next_ip());
            }
            kept.push(*i);
        }
        if !kept.is_empty() {
            stats.extra_regions += 1;
            units.push(Unit::List(kept));
        }
    }

    // Pass 2: each unit analysed and emitted.
    // (Again, with the targets some branch could not reach branched to by their address, while
    // any are: modules over 128 MiB of translation. Those within `SPARE` of being so too: the
    // longer branches move the code after them, and NBA 2K27's was still being pushed out of
    // reach, by 2,287 words, after four rounds.)
    const SPARE: i64 = 1 << 20;
    let blob = blob_offset(img);
    let starts: HashSet<u64> = starts_v.iter().copied().collect();
    let mut far: HashSet<u64> = HashSet::new();
    let (functions, extra_regions) = (stats.functions, stats.extra_regions);
    for attempt in 0.. {
        let mut stats = Stats { functions, extra_regions, far_targets: far.len(), islands: 1, ..Default::default() };
        let mut a = Asm::new();
        let dispatch = a.label();
        let ret_miss = a.label();
        let mut em = Emitter { a, blob, labels: HashMap::new(), dispatch, ret_miss, stats: &mut stats, pcmap: Vec::new(), patches, far: std::mem::take(&mut far), island: 0, thunk_words: thunk_words(img.code.1 - img.code.0) };
        for &t in targets.iter().chain(entries.iter()) {
            em.label(t);
        }
        let mut stub = stubs(&mut em);
        let mut table_entries = Vec::new();
        crate::progress::begin(units.len(), attempt);
        for u in &units {
            crate::progress::unit_done();
            if em.a.len() - em.island >= ISLAND_WORDS {
                // (Units never fall through to the next: the stubs' copy goes between two.)
                (em.dispatch, em.ret_miss) = (em.a.label(), em.a.label());
                em.island = em.a.len();
                dispatch_stubs(&mut em.a, em.dispatch, em.ret_miss);
                thunk_area(&mut em.a, em.thunk_words);
                em.stats.islands += 1;
            }
            let insns = match u {
                Unit::Range(s, e) => decode_range(img, *s, *e),
                Unit::List(l) => l.clone(),
            };
            let an = analyse(insns, img, &relative, &starts);
            if let Ok(v) = std::env::var("RECOMP_SHOW_TABLE") {
                for (k, ts) in &an.tables {
                    if format!("{:x}", an.insns[*k].ip()) == v {
                        eprintln!("table at {v}: {:x?}", ts);
                    }
                }
            }
            for ts in an.tables.values() {
                em.stats.jump_tables += 1;
                table_entries.extend_from_slice(ts);
                // (Labelled before the unit is emitted, so they are bound in it.)
                for &t in ts {
                    em.label(t);
                }
            }
            for &t in &an.maybe {
                table_entries.push(t);
                em.label(t);
            }
            for (k, i) in an.insns.iter().enumerate() {
                if i.flow_control() == FlowControl::IndirectBranch && !an.tables.contains_key(&k) && i.is_ip_rel_memory_operand() {
                    em.stats.got_jumps += 1;
                } else if i.flow_control() == FlowControl::IndirectBranch && !an.tables.contains_key(&k) {
                    em.stats.jump_tables_unresolved += 1;
                    if std::env::var_os("RECOMP_SHOW_JUMPS").is_some() && !i.is_ip_rel_memory_operand() {
                        let from = k.saturating_sub(6);
                        eprintln!("-- {:#x}", i.ip());
                        for x in &an.insns[from..=k] {
                            eprintln!("   {:#x} {x}", x.ip());
                        }
                    }
                }
            }
            em.unit(&an);
        }
        // The entry points: those translated.
        let mut out: Vec<(u64, u32)> = Vec::new();
        for g in entries.iter().chain(table_entries.iter()) {
            if let Some(p) = em.labels.get(g).and_then(|l| em.a.label_pos(*l)) {
                out.push((*g, p));
            }
        }
        out.sort_unstable();
        out.dedup();
        // Branch targets nothing translated: dispatched at run time.
        let mut unbound: Vec<(u64, Label)> = em.labels.iter().filter(|(_, l)| em.a.label_pos(**l).is_none()).map(|(g, l)| (*g, *l)).collect();
        unbound.sort_unstable_by_key(|x| x.0);
        em.stats.targets_unbound = unbound.iter().filter(|(g, _)| targets.contains(g) && !falls.contains(g)).count();
        if std::env::var_os("RECOMP_SHOW_UNBOUND").is_some() {
            for (g, _) in unbound.iter().filter(|(g, _)| targets.contains(g) && !falls.contains(g)).take(20) {
                eprintln!("unbound target {g:#x} (in code: {}, inside a function: {})", in_code(*g), inside(*g));
            }
        }
        if em.stats.islands > 1 {
            // A last copy, near the code translated at run time after the blob (`More`).
            (em.dispatch, em.ret_miss) = (em.a.label(), em.a.label());
            (stub.dispatch, stub.ret_miss) = dispatch_stubs(&mut em.a, em.dispatch, em.ret_miss);
            em.stats.islands += 1;
        }
        for (g, l) in unbound {
            em.a.bind(l);
            guest_addr(&mut em.a, T0, g, Some(blob));
            em.a.b(em.dispatch);
        }
        let by_label: HashMap<u32, u64> = em.labels.iter().map(|(g, l)| (l.0, *g)).collect();
        let guest = |l: &Label| by_label.get(&l.0).copied().filter(|g| !em.far.contains(g));
        // (Ends: `far` grows each time.)
        if em.a.out_of_reach(0).iter().any(|l| guest(l).is_some()) {
            let more_far: Vec<u64> = em.a.out_of_reach(SPARE).iter().filter_map(guest).collect();
            far = std::mem::take(&mut em.far);
            far.extend(more_far);
            continue;
        }
        let pcmap = std::mem::take(&mut em.pcmap);
        let mut a = em.a;
        a.finish()?;
        return Ok(Translation { code: a.code, blob_offset: blob, entries: out, stubs: stub, stats, pcmap });
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A function longer than a conditional branch reaches: its far branches, both ways, go over
    /// an inverted one, and those near their target stay short.
    #[test]
    fn conditional_branches_reach_across_a_long_function() {
        // jne end ; jne next ; next: add rax, rbx (many) ; jne start ; end: ret
        const ADDS: usize = 300_000;
        let mut bytes = vec![0x0f, 0x85, 0, 0, 0, 0, 0x75, 0x00];
        for _ in 0..ADDS {
            bytes.extend([0x48, 0x01, 0xd8]);
        }
        let back = bytes.len() as u64;
        bytes.extend([0x0f, 0x85]);
        bytes.extend((-(back as i32 + 6)).to_le_bytes());
        let end = bytes.len() as u64;
        bytes[2..6].copy_from_slice(&(end as u32 - 6).to_le_bytes());
        bytes.push(0xc3);
        // iced-x86 1.21 calculates an instruction's length by subtracting pointers
        // truncated to u32 (decoder.rs:1421). In debug that panics if the host
        // allocation crosses 4 GiB, independently of the guest branches tested here.
        // Keep every byte and guest address, moving only the fixture's allocation.
        let fits = |b: &Vec<u8>| {
            let start = b.as_ptr() as u64;
            start >> 32 == (start + b.len() as u64) >> 32
        };
        for _ in 0..4 {
            if fits(&bytes) { break; }
            // Allocate the replacement while the old allocation is still live.
            bytes = bytes.clone();
        }
        assert!(fits(&bytes), "fixture must not cross the decoder's truncated-pointer boundary");
        let len = bytes.len() as u64;
        let img = Image { bytes, code: (0, len), entry: 0, eh_frame_hdr: None, writable: Vec::new(), relocs: Vec::new(), symbols: Vec::new(), init: Vec::new(), function_list: Some(vec![(0, len)]) };
        let t = translate(&img).unwrap();
        let at = |g: u64| t.pcmap.iter().find(|x| x.1 as u64 == g).unwrap().0 as usize;
        assert!(at(end) - at(0) > 1 << 18, "{} words", at(end) - at(0));
        for (from, to) in [(0, end), (back, 0)] {
            // b.eq over a b to the target.
            let w = at(from);
            assert_eq!(t.code[w], 0x5400_0000 | 2 << 5 | Cond::Eq as u32, "from {from:#x}");
            assert_eq!(t.code[w + 1], 0x1400_0000 | (at(to) as i64 - (w as i64 + 1)) as u32 & 0x03ff_ffff, "from {from:#x}");
        }
        assert_eq!(t.code[at(6)], 0x5400_0000 | 1 << 5 | Cond::Ne as u32);
    }

    /// AVX-512 instructions trap, as on the console's processor, and what is around them is
    /// translated (Assassin's Creed Black Flag's libaegir_f.prx has some).
    #[test]
    fn avx512_instructions_trap() {
        // vpmovzxbw zmm1, ymm2 ; vaddps xmm17, xmm2, xmm3 ; ret
        let bytes = vec![0x62, 0xf2, 0x7d, 0x48, 0x30, 0xca, 0x62, 0xe1, 0x6c, 0x08, 0x58, 0xcb, 0xc3];
        let len = bytes.len() as u64;
        let img = Image { bytes, code: (0, len), entry: 0, eh_frame_hdr: None, writable: Vec::new(), relocs: Vec::new(), symbols: Vec::new(), init: Vec::new(), function_list: Some(vec![(0, len)]) };
        let t = translate(&img).unwrap();
        for g in [0, 6] {
            let w = t.pcmap.iter().find(|x| x.1 as u64 == g).unwrap().0 as usize;
            assert_eq!(t.code[w], 0, "at {g:#x}");
        }
        assert_eq!(t.stats.untranslated.values().map(|x| x.0).sum::<usize>(), 2, "{:?}", t.stats.untranslated);
    }
}
