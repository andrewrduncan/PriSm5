//! Whole-wave reductions: sections of code that turn EXEC on for every lane of the wave,
//! combine one VGPR across the lanes through cross-lane steps (DPP rows, permlanes, lane
//! reads) and leave the result, the reduction of that VGPR over the lanes EXEC had on, in an
//! SGPR:
//!
//! ```text
//! s_orn2_saveexec_b64 vcc, exec           ; EXEC = every lane, the old EXEC kept
//! v_cndmask_b32 v1, 0, v0                 ; the input where EXEC was on, 0 elsewhere
//! v_or_b32 v1, dpp, v1 (row_shr:1)        ; ... combined along rows
//! v_or_b32 v1, dpp, v1 (row_shr:2) ...
//! v_permlanex16_b32 v0, v1, -1, -1        ; ... across rows
//! v_or_b32 v1, v1, v0
//! s_mov_b64 exec, vcc                     ; EXEC back
//! v_readlane_b32 s2, v1, 31               ; ... across halves
//! v_readlane_b32 s3, v1, 63
//! s_or_b32 s0, s2, s3                     ; the OR over the lanes EXEC had on
//! ```
//!
//! (Waves of 32 the same with the `_b32` forms, a lane mask then one SGPR, not a pair.)
//!
//! No instruction sequence is matched: [`find`] runs the section's lanes symbolically, each
//! value the set of input lanes it combines, and accepts a section when an SGPR ends up
//! combining every lane of the wave exactly as its operation needs (once each for a sum, at
//! least once for OR, AND, minimum and maximum). Where a subgroup holds the whole wave, a
//! subgroup reduction of the input over the invocations present computes the same value
//! however many lanes were inactive: lanes outside EXEC contribute the operation's identity,
//! and those are the lanes a translation of the wave has elsewhere. Stepping the section lane
//! by lane instead relays partial values through such lanes, which are absent there.

use crate::{Enc, Ext, Inst, OP_EXEC_LO, OP_VCC_LO, OP_VGPR0};

/// The reduction a section computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedOp {
    Or,
    And,
    Add,
    MaxU,
    MinU,
    MaxI,
    MinI,
}

impl RedOp {
    /// The operation's identity: what lanes outside EXEC contribute.
    pub fn identity(self) -> u32 {
        match self {
            RedOp::Or | RedOp::Add | RedOp::MaxU => 0,
            RedOp::And | RedOp::MinU => u32::MAX,
            RedOp::MaxI => i32::MIN as u32,
            RedOp::MinI => i32::MAX as u32,
        }
    }
    fn idempotent(self) -> bool {
        self != RedOp::Add
    }
    fn of_vector(name: &str) -> Option<RedOp> {
        Some(match name {
            "v_or_b32" => RedOp::Or,
            "v_and_b32" => RedOp::And,
            "v_add_u32" | "v_add_nc_u32" => RedOp::Add,
            "v_max_u32" => RedOp::MaxU,
            "v_min_u32" => RedOp::MinU,
            "v_max_i32" => RedOp::MaxI,
            "v_min_i32" => RedOp::MinI,
            _ => return None,
        })
    }
    fn of_scalar(name: &str) -> Option<RedOp> {
        Some(match name {
            "s_or_b32" => RedOp::Or,
            "s_and_b32" => RedOp::And,
            "s_add_u32" | "s_add_i32" => RedOp::Add,
            "s_max_u32" => RedOp::MaxU,
            "s_min_u32" => RedOp::MinU,
            "s_max_i32" => RedOp::MaxI,
            "s_min_i32" => RedOp::MinI,
            _ => return None,
        })
    }
}

/// A whole-wave reduction found by [`find`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    /// Index of the instruction that turns every lane on.
    pub widen: usize,
    /// Index of the v_cndmask that selects the input (`x` where the saved EXEC is on, the
    /// identity elsewhere), and the VGPR it writes.
    pub input: usize,
    pub input_vgpr: u16,
    pub op: RedOp,
    /// Index of the instruction that leaves the whole reduction in `dst` (an SGPR).
    pub result: usize,
    pub dst: u16,
    /// Indices of the section's instructions (from `widen` to `result`) whose values only the
    /// section reads: its cross-lane steps and their partial values.
    pub steps: Vec<usize>,
    /// VGPRs and SGPRs the section writes on the way (partial values, the saved EXEC aside).
    pub vgprs: Vec<u16>,
    pub sgprs: Vec<u16>,
}

/// A lane's value: the set of input lanes it combines (bit i: lane i), with a sum counting
/// each lane once at most (`sum_ok` false once one was counted twice).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Lv {
    set: u64,
    twice: bool,
}

const EMPTY: Lv = Lv { set: 0, twice: false };

fn combine(a: Lv, b: Lv) -> Lv {
    Lv { set: a.set | b.set, twice: a.twice || b.twice || a.set & b.set != 0 }
}

/// Inline constant or literal value of a scalar source operand.
fn const_value(i: &Inst, op: u16) -> Option<u32> {
    match op {
        128..=192 => Some((op - 128) as u32),
        193..=208 => Some((-((op - 192) as i32)) as u32),
        crate::OP_LITERAL => i.lit,
        _ => None,
    }
}

/// Source lane of DPP16 control `ctrl` for lane `l` of a wave of `n`, or None where the
/// source is out of range (row shifts past the row's ends).
fn dpp16_src(ctrl: u32, l: usize) -> Option<Option<usize>> {
    let row = l & !15;
    let j = l & 15;
    let s = match ctrl {
        0x000..=0x0FF => (j & !3) | ((ctrl >> ((j & 3) * 2)) & 3) as usize,
        0x101..=0x10F => {
            let s = j + (ctrl & 15) as usize;
            if s > 15 {
                return Some(None);
            }
            s
        }
        0x111..=0x11F => {
            let n = (ctrl & 15) as usize;
            if j < n {
                return Some(None);
            }
            j - n
        }
        0x121..=0x12F => (j + 16 - (ctrl & 15) as usize) & 15,
        0x140 => 15 - j,
        0x141 => (j & 8) | (7 - (j & 7)),
        0x150..=0x15F => (ctrl & 15) as usize,
        0x160..=0x16F => j ^ (ctrl & 15) as usize,
        // (Row broadcasts and wave shifts are not RDNA controls; anything else: unknown.)
        _ => return None,
    };
    Some(Some(row | s))
}

struct Sim {
    lanes: usize,
    /// Tracked VGPRs: each lane's value.
    v: crate::HashMap<u16, Vec<Lv>>,
    /// Tracked SGPRs.
    s: crate::HashMap<u16, Lv>,
    op: Option<RedOp>,
}

impl Sim {
    fn op_is(&mut self, op: RedOp) -> bool {
        *self.op.get_or_insert(op) == op
    }
    /// Lane `l`'s source value of VGPR operand `src` (9-bit operand), through a DPP16 control
    /// (`dpp`): Some(None) where the lane takes no source (out of range, no bound_ctrl), None if
    /// untracked or unknown.
    fn vsrc(&self, src: u16, dpp: Option<u32>, l: usize) -> Option<Option<Lv>> {
        if src < OP_VGPR0 {
            return None;
        }
        let vals = self.v.get(&(src - OP_VGPR0))?;
        let Some(d) = dpp else { return Some(Some(vals[l])) };
        let (ctrl, bc) = (crate::bits(d, 8, 9), crate::bits(d, 19, 1) != 0);
        let (row_mask, bank_mask) = (crate::bits(d, 28, 4), crate::bits(d, 24, 4));
        // (Rows and banks the masks leave out keep their old values: unknown here.)
        if row_mask != 0xF || bank_mask != 0xF {
            return None;
        }
        match dpp16_src(ctrl, l)? {
            Some(s) if s < self.lanes => Some(Some(vals[s])),
            Some(_) => None,
            None if bc => Some(Some(EMPTY)),
            None => Some(None),
        }
    }
}

/// The whole-wave reductions of `code` (see the module notes).
pub fn find(code: &[Inst], wave64: bool) -> Vec<Section> {
    let starts = crate::translate::block_starts(code);
    let mut out = Vec::new();
    for k in 0..code.len() {
        if let Some(saved) = widens(code, k, wave64) {
            if let Ok(s) = run(code, &starts, k, saved, if wave64 { 64 } else { 32 }) {
                out.push(s);
            }
        }
    }
    out
}

/// Whether the partial values section `s` leaves (its VGPRs and SGPRs but the result) are dead
/// after it for every invocation that ran it with its lane on: for each instruction that may
/// read one, every path back from it meets a write of it before the section, a vector write
/// only where the lane that reads was on as well (followed back through EXEC narrowing,
/// restores from saved copies and the saves themselves), or reaches the program's start
/// without the section. A translation that computes only the result exactly then runs the
/// same program. (Lanes EXEC had off before the section keep there what the section left on
/// the hardware too: partial values of the steps, which no program reads.)
pub fn partials_dead(code: &[Inst], s: &Section) -> bool {
    partials_live_at(code, s).is_none()
}

/// A bounded merge of independent per-lane lists: replacing MinU by this lane's head only
/// removes waiting iterations. It accepts counted lists and four-register sentinel lists;
/// unknown control, shared effects, escaping minima and partial input masks are refused.
/// The caller still needs `partials_dead` and the result's SCC check.
pub fn minimum_walks_list(code: &[Inst], s: &Section) -> bool {
    list_walk(code, s).is_some() || sentinel_walk(code, s).is_some()
}

/// Fixed scalar writes only, for scratch liveness (a possible indexed/conditional write is no kill).
fn walk_sdefs(i: &Inst, wave64: bool) -> Vec<u16> {
    let n = i.base_name().unwrap_or("");
    let scalar = match i.enc {
        Enc::Sop1 => ["s_mov_b", "s_not_b", "s_or_saveexec_b", "s_orn2_saveexec_b"].iter().any(|p| n.starts_with(p)),
        Enc::Sop2 => ["s_add_", "s_sub_", "s_and_", "s_andn2_", "s_or_", "s_xor_", "s_mul_", "s_min_", "s_max_", "s_lshl_", "s_lshr_", "s_ashr_", "s_bfe_", "s_cselect_b"].iter().any(|p| n.starts_with(p)),
        Enc::Sopk => matches!(n, "s_movk_i32" | "s_addk_i32" | "s_mulk_i32"),
        Enc::Smem => n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"),
        _ => false,
    };
    let mut out: Vec<_> = if scalar { (0..128).filter(|&r| crate::translate::may_write_sgpr_word(i, r)).collect() }
        else if matches!(n, "v_readlane_b32" | "v_readfirstlane_b32") { vec![i.vdst()] }
        else if matches!(i.enc, Enc::Vopc | Enc::Vop2 | Enc::Vop3) {
            let mut v: Vec<_> = (0..128).filter(|&r| crate::translate::may_write_sgpr_word(i, r)).collect();
            if !wave64 { v.truncate(1); }
            v
        } else { Vec::new() };
    if crate::uniform::writes_scc(i) { out.push(crate::OP_SCC); }
    out
}

fn walk_sreads(i: &Inst, r: u16) -> bool {
    if r != crate::OP_SCC {
        // A buffer SMEM descriptor is four words, not the address pair of s_load.
        return reads_sgpr(i, r) || i.enc == Enc::Smem
            && i.base_name().is_some_and(|n| n.starts_with("s_buffer_load"))
            && i.smem_sbase() <= r && r < i.smem_sbase() + 4;
    }
    let n = i.base_name().unwrap_or("");
    n.starts_with("s_cselect") || n.starts_with("s_cmov") || n.starts_with("s_cbranch_scc")
        || matches!(n, "s_addc_u32" | "s_subb_u32") || reads_special(i, r)
        || matches!(i.enc, Enc::Sop1) && i.ssrc0() == r
        || matches!(i.enc, Enc::Sop2 | Enc::Sopc) && (i.ssrc0() == r || i.ssrc1() == r)
}

/// Scratch from a loop must not be read after leaving it, on any CFG path, before replacement.
fn walk_dead_after(code: &[Inst], first: usize, regs: &[u16], wave64: bool) -> bool {
    let cfg = crate::uniform::Cfg::new(code);
    let mut work = vec![(first, regs.to_vec())];
    let mut seen = crate::HashSet::default();
    while let Some((mut k, mut live)) = work.pop() {
        if !seen.insert((k, live.clone())) { continue; }
        if seen.len() > 4096 { return false; }
        while k < code.len() && !live.is_empty() {
            let i = &code[k];
            if live.iter().any(|&r| walk_sreads(i, r)) { return false; }
            let defs = walk_sdefs(i, wave64);
            live.retain(|r| !defs.contains(r));
            if i.is_endpgm() { break; }
            if i.branch_target().is_some() || i.base_name().is_some_and(|n| n.contains("setpc") || n.contains("swappc")) {
                let b = cfg.starts.partition_point(|&a| a <= k) - 1;
                if cfg.succ[b].is_empty() { return false; }
                for &to in &cfg.succ[b] {
                    let Some(&at) = cfg.starts.get(to) else { return false };
                    work.push((at, live.clone()));
                }
                break;
            }
            k += 1;
        }
    }
    true
}

fn list_walk(code: &[Inst], s: &Section) -> Option<()> {
    if s.op != RedOp::MinU || s.widen >= s.input || s.input >= s.result || s.result >= code.len() { return None; }
    // Without alias analysis, any global write in this shader might change a waiting lane's
    // reloaded list or payload. LDS is a separate address space; vertex exports are allowed.
    if code.iter().any(|i| matches!(i.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat | Enc::Mimg | Enc::Smem)
        && i.base_name().is_none_or(|n| n.contains("store") || n.contains("atomic"))) { return None; }
    let wave64 = code[s.widen].base_name()?.ends_with("b64");
    let words = if wave64 { 2 } else { 1 };
    let mask = |n: &str| format!("s_{n}_b{}", if wave64 { 64 } else { 32 });
    let name = |j: usize, n: &str| code.get(j).is_some_and(|i| i.base_name() == Some(n));
    let wait = |i: &Inst| i.base_name().is_some_and(|n| n == "s_nop" || n.starts_with("s_waitcnt"));
    let pair = |r: u16| (r..r + words).collect::<Vec<_>>();
    let saved = widens(code, s.widen, wave64)?;
    // The sentinel's cselect consumes this saved active mask, not an arbitrary old VCC.
    if saved != OP_VCC_LO || s.dst >= 106 { return None; }
    let input = &code[s.input];
    let imask = if input.enc == Enc::Vop2 { OP_VCC_LO } else { input.src(2) };
    if imask != saved { return None; } // A subset of EXEC is not this lane's list participation.
    let head = input.src(1).checked_sub(OP_VGPR0)?;
    if head > 255 { return None; }
    // Immediately preceding the reduction: index = cursor + base; head = list[index].
    let load = (0..s.widen).rev().find(|&j| !wait(&code[j]))?;
    let l = &code[load];
    if l.enc != Enc::Mubuf || l.base_name()? != "buffer_load_dword" || l.vdst() != head
        || l.buf_offen() || !l.buf_idxen() || crate::bits(l.w0, 16, 1) != 0 || crate::bits(l.w1, 23, 1) != 0 { return None; }
    let add = load.checked_sub(1)?;
    let a = &code[add];
    if a.base_name()? != "v_add_u32" || a.vdst() as u32 != crate::bits(l.w1, 0, 8) { return None; }
    let cursor = a.src(0).checked_sub(OP_VGPR0)?;
    let base = a.src(1).checked_sub(OP_VGPR0)?;
    if a.enc != Enc::Vop2 || a.ext != Ext::None || [cursor, base].contains(&a.vdst()) { return None; }
    let header = add.checked_sub(5)?;
    if !name(header, "s_cbranch_execz") || !name(header + 1, "v_cmp_ge_u32") { return None; }
    let bound = &code[header + 1];
    let count = bound.src(1).checked_sub(OP_VGPR0)?;
    if bound.src(0) != OP_VGPR0 + cursor || bound.ext != Ext::None || bound.enc != Enc::Vopc
        || a.vdst() == count || cursor == base || cursor == count || head == cursor || head == base || head == count { return None; }
    let remove = |j: usize, dst: u16| {
        let i = &code[j];
        i.base_name() == Some(mask("andn2").as_str()) && i.sdst() == dst && i.ssrc0() == dst && i.ssrc1() == OP_VCC_LO
    };
    if !remove(header + 2, OP_EXEC_LO) || !name(header + 4, "s_cbranch_execz") { return None; }
    let active = code[header + 3].sdst();
    if !remove(header + 3, active) || !equals_exec(code, header, active, wave64) { return None; }
    // add is header+5, not header+6 (checked below to keep all intervening instructions known).
    if add != header + 5 { return None; }
    let done_pc = code[header].branch_target()?;
    let done = code.binary_search_by_key(&done_pc, |i| i.pc).ok()?;
    if code[header + 4].branch_target()? != done_pc || done <= s.result + 10 || done < 5 { return None; }
    let restore = &code[done];
    if restore.base_name()? != mask("mov") || restore.sdst() != OP_EXEC_LO { return None; }
    let outer = restore.ssrc0();
    if outer >= 104 || active >= 104 || pair(active).iter().any(|r| pair(outer).contains(r)) || !equals_exec(code, header, outer, wave64) { return None; }
    let protected: Vec<_> = pair(active).into_iter().chain(pair(outer)).collect();
    if pair(saved).iter().any(|r| protected.contains(r)) || protected.contains(&s.dst) { return None; }
    let j = s.result + 1;
    let sentinel = &code[j];
    if sentinel.base_name()? != "s_cmp_eq_u32" || ![(sentinel.ssrc0(), sentinel.ssrc1()), (sentinel.ssrc1(), sentinel.ssrc0())]
        .iter().any(|&(a, b)| a == s.dst && const_value(sentinel, b) == Some(u32::MAX)) { return None; }
    let cmp = &code[j + 1];
    let scalar0 = sdwa_scalars(cmp)[0].unwrap_or(cmp.src(0));
    let unequal = cmp.sdwa_sdst().or_else(|| (cmp.enc == Enc::Vop3).then(|| cmp.vdst()))?;
    if cmp.base_name()? != "v_cmp_lg_u32" || scalar0 != s.dst || cmp.src(1) != OP_VGPR0 + head
        || unequal == OP_VCC_LO || pair(unequal).iter().any(|r| protected.contains(r) || *r == s.dst) { return None; }
    if let Ext::Sdwa(d) = cmp.ext {
        // Full dword operands, without sign/absolute/negate modifiers; scalar source0 only.
        if crate::bits(d, 16, 3) != 6 || crate::bits(d, 24, 3) != 6
            || d & ((7 << 19) | (7 << 27) | (1 << 31)) != 0 { return None; }
    } else if cmp.vop3_abs() != 0 || cmp.vop3_neg() != 0 { return None; }
    let cs = &code[j + 2];
    if cs.base_name()? != mask("cselect") || cs.sdst() != OP_VCC_LO || cs.ssrc0() != OP_VCC_LO
        || const_value(cs, cs.ssrc1()) != Some(0) || !remove(j + 3, OP_EXEC_LO) || !remove(j + 4, active)
        || !name(j + 5, "s_cbranch_execz") || code[j + 5].branch_target()? != done_pc { return None; }
    let select = &code[j + 6];
    if select.base_name()? != "v_cndmask_b32" || select.enc != Enc::Vop3 || select.ext != Ext::None
        || select.vop3_abs() != 0 || select.vop3_neg() != 0 || select.vop3_clamp() || select.vop3_omod() != 0 || select.vop3_opsel() != 0 || select.src(2) != unequal { return None; }
    let process = const_value(select, select.src(0))?;
    let waiting = const_value(select, select.src(1))?;
    let status = select.vdst();
    if process == waiting || [cursor, count, base, head].contains(&status)
        || [cursor, count, base, head].iter().any(|v| s.vgprs.contains(v)) { return None; }
    // A widened reduction also runs lanes that already finished their lists. Its temporaries
    // must not clobber a parked lane's cursor or invariant inputs. The status may alias a
    // temporary: select replaces it for every active lane before its first read, and the
    // inactive lanes never rejoin active. partials_dead covers its eventual outside use.
    let cmpeq = |i: &Inst, value: u32| i.base_name() == Some("v_cmpx_eq_u32")
        && i.enc == Enc::Vopc && i.ext == Ext::None && i.src(1) == OP_VGPR0 + status && const_value(i, i.src(0)) == Some(value);
    if !cmpeq(&code[j + 7], process) || !name(j + 8, "s_cbranch_execz") { return None; }
    let latch = code.binary_search_by_key(&code[j + 8].branch_target()?, |i| i.pc).ok()?;
    if latch <= j + 9 || latch + 5 != done { return None; }
    let lm = &code[latch];
    if lm.base_name()? != mask("mov") || lm.sdst() != OP_EXEC_LO || lm.ssrc0() != active
        || !cmpeq(&code[latch + 1], waiting) || !name(latch + 2, "s_cbranch_execz")
        || code[latch + 2].branch_target()? != done_pc || !name(latch + 3, "v_mov_b32")
        || code[latch + 3].vdst() != status || !name(latch + 4, "s_branch")
        || code[latch + 4].branch_target()? != code[header].pc { return None; }
    let body = j + 9;
    let advance = &code[body];
    if advance.base_name()? != "v_add_u32" || advance.vdst() != cursor
        || advance.enc != Enc::Vop2 || advance.ext != Ext::None || advance.src(1) != OP_VGPR0 + cursor || const_value(advance, advance.src(0)) != Some(1) { return None; }
    // No edge from elsewhere may enter half-way through the proof's loop.
    for (k, i) in code.iter().enumerate() {
        if k < header || k >= done {
            if i.branch_target().is_some_and(|pc| code[header].pc <= pc && pc < done_pc) { return None; }
            if i.base_name().is_some_and(|n| n.contains("setpc") || n.contains("swappc")) { return None; }
        }
    }
    // The reduction itself may not hide an effect executed on waiting iterations.
    for k in s.widen + 1..s.result {
        let i = &code[k];
        let restoring = i.base_name() == Some(mask("mov").as_str()) && i.sdst() == OP_EXEC_LO && i.ssrc0() == saved;
        if !s.steps.contains(&k) && !restoring && !wait(i) { return None; }
    }
    let mut body_writes: Vec<_> = code[body..latch].iter().flat_map(|i|
        (0..128).filter(move |&r| crate::translate::may_write_sgpr_word(i, r))
            .chain(crate::uniform::writes_scc(i).then_some(crate::OP_SCC))).collect();
    body_writes.sort_unstable(); body_writes.dedup();
    let mut undefined = body_writes.clone();
    undefined.extend(s.sgprs.iter().copied());
    undefined.push(crate::OP_SCC);
    undefined.retain(|r| *r != s.dst);
    // These canonical tests have already replaced their comparison masks and SCC.
    for i in &code[j..body] {
        let defs = walk_sdefs(i, wave64);
        undefined.retain(|r| !defs.contains(r));
    }
    let mut scratch = s.sgprs.clone();
    scratch.extend([s.dst, crate::OP_SCC]);
    let mut candidate = vec![s.dst];
    let mut partials = s.vgprs.clone();
    let mut masks: Vec<_> = pair(OP_EXEC_LO).into_iter().chain(protected.iter().copied()).chain(pair(unequal)).chain(pair(OP_VCC_LO)).collect();
    for (k, i) in code[body..latch].iter().enumerate() {
        let n = i.base_name()?;
        // A wave-shared scratch value carried from the previous processed head can depend on
        // other lanes' scheduling. Every such word needs its own definition in this body.
        if undefined.iter().any(|&r| walk_sreads(i, r)) { return None; }
        let defs = walk_sdefs(i, wave64);
        undefined.retain(|r| !defs.contains(r));
        if partials.iter().any(|&v| reads_vgpr(i, v)) { return None; }
        partials.retain(|&v| !vgpr_written(i, v));
        if reads_special(i, crate::OP_VCCZ) || reads_special(i, crate::OP_EXECZ) { return None; }
        if i.branch_target().is_some() || writes_by_index(i) || reads_by_index(i) || !matches!(i.ext, Ext::None | Ext::Sdwa(_))
            || n.starts_with("v_interp") || n.contains("lane") || n.contains("perm") || n.contains("barrier") || n.contains("sendmsg")
            || n.contains("atomic") || n.contains("store") || n.contains("write") || n.contains("swap")
            || n.contains("setpc") || n.contains("swappc") || n.contains("setreg") || n.contains("getreg") || n.contains("mbcnt") || n.contains("cmov") || n.contains("movrel") { return None; }
        if !matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc | Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Smem | Enc::Sopp) { return None; }
        if i.enc == Enc::Sopp && !wait(i) { return None; }
        if i.enc == Enc::Smem && !(n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword")) { return None; }
        // Do not silently classify control/mode/cache scalar instructions as pure ALU.
        if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
            && walk_sdefs(i, wave64).is_empty() { return None; }
        if i.enc == Enc::Sopc && !n.starts_with("s_cmp_") { return None; }
        if !wait(i) && (crate::translate::may_write_sgpr_word(i, OP_EXEC_LO)
            || crate::translate::may_write_sgpr_word(i, OP_EXEC_LO + 1)) { return None; }
        if protected.iter().any(|&r| crate::translate::may_write_sgpr_word(i, r))
            || [base, count].iter().any(|&v| writes_vgpr(i, v)) || k != 0 && writes_vgpr(i, cursor) { return None; }
        // Candidate data may form scalar read addresses under head==minimum, but cannot reach
        // vector data, comparisons, exports or stores. The loaded payload itself is untainted.
        let uses = candidate.iter().any(|&r| walk_sreads(i, r));
        if uses && !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem) { return None; }
        let mask_read = |r: u16| match i.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
                (0..valu_sources(i)).any(|k| i.src(k) == r) || sdwa_scalars(i).into_iter().flatten().any(|s| s == r)
                    || i.enc == Enc::Vop2 && (n == "v_cndmask_b32" || n.contains("_co_ci") || n.contains("addc") || n.contains("subb")) && pair(OP_VCC_LO).contains(&r)
            }
            _ => walk_sreads(i, r),
        };
        if n == "v_cndmask_b32" {
            let selector = if i.enc == Enc::Vop2 { OP_VCC_LO } else { i.src(2) };
            if !pair(selector).iter().all(|r| masks.contains(r)) { return None; }
        }
        if masks.iter().any(|&r| mask_read(r)) {
            if n != "v_cndmask_b32" { return None; }
            let selector = if i.enc == Enc::Vop2 { OP_VCC_LO } else { i.src(2) };
            if masks.iter().any(|&r| (i.src(0) == r || i.src(1) == r) || mask_read(r) && !pair(selector).contains(&r)) { return None; }
        }
        masks.retain(|r| !defs.contains(r));
        if matches!(i.enc, Enc::Vopc) || i.enc == Enc::Vop3 && crate::vop3_kind(i.op) == crate::Vop3Kind::FromVopc
            || i.enc == Enc::Vop2 && n.contains("_co_") { masks.extend(defs.iter().copied()); }
        if uses && i.enc != Enc::Smem && defs.is_empty() { return None; }
        candidate.retain(|r| !defs.contains(r));
        if uses && i.enc != Enc::Smem { candidate.extend(defs.iter().copied()); }
        scratch.extend((0..128).filter(|&r| crate::translate::may_write_sgpr_word(i, r)));
        if crate::uniform::writes_scc(i) { scratch.push(crate::OP_SCC); }
    }
    scratch.sort_unstable(); scratch.dedup();
    // Body scratch must not feed the next header, including its resource descriptors.
    let mut live = scratch.clone();
    for i in &code[header..=s.result] {
        if live.iter().any(|&r| walk_sreads(i, r)) { return None; }
        let defs = walk_sdefs(i, wave64);
        live.retain(|r| !defs.contains(r));
    }
    walk_dead_after(code, done + 1, &scratch, wave64).then_some(())
}

/// A fixed four-element register list. The loop discards all occurrences of its minimum,
/// and the selected lanes execute an independent straight body. At most four bodies run per
/// lane; a wave minimum only schedules those bodies, it cannot change their local order.
fn sentinel_walk(code: &[Inst], s: &Section) -> Option<()> {
    if s.op != RedOp::MinU || s.widen >= s.input || s.input >= s.result || s.result + 2 >= code.len() { return None; }
    let wide = code.get(s.widen)?.base_name()?.ends_with("b64");
    let words = if wide { 2 } else { 1 };
    let pair = |r: u16| (r..r + words).collect::<Vec<_>>();
    let mask = |n: &str| format!("s_{n}_b{}", if wide { 64 } else { 32 });
    let wait = |i: &Inst| i.base_name().is_some_and(|n| n == "s_nop" || n.starts_with("s_waitcnt"));
    let plain = |i: &Inst| match i.ext {
        Ext::None => i.enc != Enc::Vop3 || i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0,
        Ext::Sdwa(d) => crate::bits(d, 16, 3) == 6 && crate::bits(d, 24, 3) == 6
            && d & ((7 << 19) | (7 << 27) | (1 << 31)) == 0
            && (i.enc == Enc::Vopc || crate::bits(d, 8, 3) == 6 && d & (7 << 13) == 0),
        _ => false,
    };
    let cmp = |i: &Inst, name: &str| -> Option<(u16, u16, u16)> {
        if i.base_name()? != name || !plain(i) { return None; }
        let dst = if i.enc == Enc::Vopc { i.sdwa_sdst().unwrap_or(OP_VCC_LO) }
            else if i.enc == Enc::Vop3 { i.vdst() } else { return None };
        if dst >= 104 && dst != OP_VCC_LO || dst + words > 104 && dst < 104 { return None; }
        Some((dst, sdwa_scalars(i)[0].unwrap_or(i.src(0)), sdwa_scalars(i)[1].unwrap_or(i.src(1))))
    };
    // First reject mutable global payloads, as for the counted walk. A waiting lane may load
    // its value later, so immutability is required for every memory read of the body.
    if code.iter().any(|i| matches!(i.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat | Enc::Mimg | Enc::Smem)
        && i.base_name().is_none_or(|n| n.contains("store") || n.contains("atomic"))) { return None; }
    let header = s.widen.checked_sub(11)?;
    let mut heads = Vec::new();
    let mut predicates = crate::HashMap::default();
    for i in &code[header..header + 4] {
        let (dst, a, b) = cmp(i, "v_cmp_lg_u32")?;
        let v = if const_value(i, a) == Some(u32::MAX) { b.checked_sub(OP_VGPR0)? }
            else if const_value(i, b) == Some(u32::MAX) { a.checked_sub(OP_VGPR0)? } else { return None };
        if v > 255 || heads.contains(&v) || pair(dst).iter().any(|r| predicates.contains_key(r)) { return None; }
        heads.push(v);
        for r in pair(dst) { predicates.insert(r, 1u8 << (heads.len() - 1)); }
    }
    for i in &code[header + 4..header + 7] {
        if i.base_name()? != mask("or") || i.sdst() >= 104 && i.sdst() != OP_VCC_LO || i.sdst() < 104 && i.sdst() + words > 104 { return None; }
        let (a, b) = (*predicates.get(&i.ssrc0())?, *predicates.get(&i.ssrc1())?);
        if pair(i.ssrc0()).iter().any(|r| predicates.get(r) != Some(&a)) || pair(i.ssrc1()).iter().any(|r| predicates.get(r) != Some(&b)) { return None; }
        let set = a | b;
        for r in pair(i.sdst()) { predicates.insert(r, set); }
    }
    let set = &code[header + 7];
    if set.base_name()? != mask("mov") || set.sdst() != OP_EXEC_LO || predicates.get(&set.ssrc0()) != Some(&15) { return None; }
    let active = set.ssrc0();
    if active >= 104 || code[header + 8].base_name()? != "s_cbranch_execz" { return None; }
    let done_pc = code[header + 8].branch_target()?;
    let done = code.binary_search_by_key(&done_pc, |i| i.pc).ok()?;
    // Local minimum: two ordinary unsigned minima account for all four values, once each.
    let a = &code[header + 9]; let b = &code[header + 10];
    if a.base_name()? != "v_min_u32" || a.enc != Enc::Vop2 || !plain(a)
        || b.base_name()? != "v_min3_u32" || b.enc != Enc::Vop3 || !plain(b) { return None; }
    let mut inputs = Vec::new();
    for r in [a.src(0), a.src(1)] { inputs.push(r.checked_sub(OP_VGPR0)?); }
    let mut temporary = 0;
    for r in [b.src(0), b.src(1), b.src(2)] {
        if r == OP_VGPR0 + a.vdst() { temporary += 1; } else { inputs.push(r.checked_sub(OP_VGPR0)?); }
    }
    inputs.sort_unstable(); let mut expected = heads.clone(); expected.sort_unstable();
    let head = b.vdst();
    if temporary != 1 || inputs != expected || heads.contains(&a.vdst()) || heads.contains(&head)
        || heads.iter().chain([head].iter()).any(|v| s.vgprs.contains(v)) { return None; }
    if widens(code, s.widen, wide)? != OP_VCC_LO || code[s.widen].ssrc0() != active { return None; }
    let input = &code[s.input];
    if input.src(1) != OP_VGPR0 + head || (if input.enc == Enc::Vop2 { OP_VCC_LO } else { input.src(2) }) != OP_VCC_LO { return None; }
    for k in s.widen + 1..s.result {
        let i = &code[k];
        let restore = i.base_name() == Some(mask("mov").as_str()) && i.sdst() == OP_EXEC_LO && i.ssrc0() == OP_VCC_LO;
        if !s.steps.contains(&k) && !restore && !wait(i) { return None; }
    }
    let gate = &code[s.result + 1];
    if gate.base_name()? != "v_cmpx_eq_u32" || gate.enc != Enc::Vopc || !plain(gate)
        || gate.src(0) != s.dst || gate.src(1) != OP_VGPR0 + head { return None; }
    let skip = &code[s.result + 2];
    if skip.base_name()? != "s_cbranch_execz" { return None; }
    let latch = code.binary_search_by_key(&skip.branch_target()?, |i| i.pc).ok()?;
    if latch + 2 != done || latch <= s.result + 3 { return None; }
    let lm = &code[latch];
    if lm.base_name()? != mask("mov") || lm.sdst() != OP_EXEC_LO || lm.ssrc0() != active
        || code[latch + 1].base_name()? != "s_branch" || code[latch + 1].branch_target()? != code[header].pc { return None; }
    // An outer mask is restored before any vector instruction or control after the loop.
    let restore = (done..code.len().min(done + 4)).find(|&k| code[k].base_name() == Some(mask("mov").as_str()) && code[k].sdst() == OP_EXEC_LO)?;
    if code[done..restore].iter().any(|i| !wait(i) && i.enc != Enc::Smem) { return None; }
    let outer = code[restore].ssrc0();
    if outer >= 104 || pair(active).iter().any(|r| pair(outer).contains(r)) || !equals_exec(code, header, outer, wide) { return None; }
    if code[header..done].iter().any(|i| pair(outer).iter().any(|r| walk_sdefs(i, wide).contains(r))) { return None; }
    let protected: Vec<_> = pair(active).into_iter().chain(pair(outer)).collect();
    if pair(OP_VCC_LO).iter().any(|r| protected.contains(r)) || protected.contains(&s.dst) { return None; }
    for (k, i) in code.iter().enumerate() {
        if k < header || k >= done {
            if i.branch_target().is_some_and(|pc| code[header].pc <= pc && pc < done_pc)
                || i.base_name().is_some_and(|n| n.contains("setpc") || n.contains("swappc")) { return None; }
        }
    }
    let body = &code[s.result + 3..latch];
    let mut scratch: Vec<_> = body.iter().flat_map(|i| walk_sdefs(i, wide)).chain(s.sgprs.iter().copied()).chain([s.dst, crate::OP_SCC]).collect();
    scratch.sort_unstable(); scratch.dedup();
    let mut undefined = scratch.clone(); undefined.retain(|r| *r != s.dst && !pair(OP_VCC_LO).contains(r));
    let mut candidates = vec![s.dst];
    let mut masks = crate::HashMap::default();
    // Incoming EXEC/predicate words describe other lanes as well. Until replaced in this
    // body they are neither private data nor an equality selector for one of its four IDs.
    let mut old_masks: Vec<_> = predicates.keys().copied().chain(protected.iter().copied())
        .chain(pair(OP_EXEC_LO)).chain(pair(OP_VCC_LO)).filter(|r| *r != s.dst).collect();
    let mut consumed = Vec::new();
    let mut partials = s.vgprs.clone();
    for i in body {
        let n = i.base_name()?;
        let explicit_mask_read = |r: u16| match i.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
                (0..valu_sources(i)).any(|k| i.src(k) == r) || sdwa_scalars(i).into_iter().flatten().any(|s| s == r)
                    || i.enc == Enc::Vop2 && (n == "v_cndmask_b32" || n.contains("_co_ci") || n.contains("addc") || n.contains("subb")) && pair(OP_VCC_LO).contains(&r)
            }
            _ => walk_sreads(i, r),
        };
        if old_masks.iter().any(|&r| explicit_mask_read(r)) { return None; }
        if undefined.iter().any(|&r| walk_sreads(i, r)) || partials.iter().any(|&v| reads_vgpr(i, v)) { return None; }
        if i.branch_target().is_some() || writes_by_index(i) || reads_by_index(i) || !matches!(i.ext, Ext::None | Ext::Sdwa(_))
            || n.starts_with("v_cmpx") || n.starts_with("v_interp") || n.contains("lane") || n.contains("perm") || n.contains("barrier") || n.contains("sendmsg")
            || n.contains("atomic") || n.contains("store") || n.contains("write") || n.contains("swap") || n.contains("setpc") || n.contains("swappc")
            || n.contains("setreg") || n.contains("getreg") || n.contains("mbcnt") || n.contains("cmov") || n.contains("movrel") { return None; }
        if !matches!(i.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc | Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Smem | Enc::Sopp)
            || i.enc == Enc::Sopp && !wait(i)
            || i.enc == Enc::Smem && !(n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"))
            || i.enc == Enc::Sopc && !n.starts_with("s_cmp_") { return None; }
        let defs = walk_sdefs(i, wide);
        if defs.iter().any(|&r| r >= 104 && !pair(OP_VCC_LO).contains(&r) && r != crate::OP_SCC) { return None; }
        if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk) && defs.is_empty()
            || protected.iter().any(|&r| defs.contains(&r)) || defs.contains(&OP_EXEC_LO) || defs.contains(&(OP_EXEC_LO + 1))
            || reads_special(i, crate::OP_VCCZ) || reads_special(i, crate::OP_EXECZ) { return None; }
        let equality = cmp(i, "v_cmp_eq_u32").and_then(|(dst, a, b)| {
            [(a,b), (b,a)].into_iter().find_map(|(a,b)| (a == s.dst && candidates.contains(&a)).then(|| b.checked_sub(OP_VGPR0)).flatten().filter(|v| heads.contains(v)).map(|v| (dst,v)))
        });
        let uses = candidates.iter().any(|&r| walk_sreads(i, r));
        if uses && equality.is_none() && !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem) { return None; }
        if uses && equality.is_none() && i.enc != Enc::Smem && defs.is_empty() { return None; }
        if n == "v_cndmask_b32" {
            if !plain(i) { return None; }
            let selector = if i.enc == Enc::Vop2 { OP_VCC_LO } else { i.src(2) };
            let selected = *masks.get(&selector)?;
            if pair(selector).iter().any(|r| masks.get(r) != Some(&selected)) { return None; }
            if heads.contains(&i.vdst()) {
                if selected != i.vdst() || i.src(0) != OP_VGPR0 + selected || const_value(i, i.src(1)) != Some(u32::MAX) || consumed.contains(&selected) { return None; }
                consumed.push(selected);
            }
        } else if heads.iter().any(|&v| writes_vgpr(i, v)) { return None; }
        // A predicate's words are selectors only, never raw data or an address.
        for &r in masks.keys() {
            if walk_sreads(i, r) {
                let selector = if i.enc == Enc::Vop2 { OP_VCC_LO } else { i.src(2) };
                let scalar = sdwa_scalars(i);
                if n != "v_cndmask_b32" || !pair(selector).contains(&r)
                    || scalar[0].unwrap_or(i.src(0)) == r || scalar[1].unwrap_or(i.src(1)) == r { return None; }
            }
        }
        undefined.retain(|r| !defs.contains(r));
        partials.retain(|&v| !vgpr_written(i, v));
        candidates.retain(|r| !defs.contains(r));
        if uses && equality.is_none() && i.enc != Enc::Smem { candidates.extend(defs.iter().copied()); }
        old_masks.retain(|r| !defs.contains(r));
        masks.retain(|r, _| !defs.contains(r));
        if let Some((dst, v)) = equality { for r in pair(dst) { masks.insert(r, v); } }
    }
    consumed.sort_unstable(); if consumed != expected { return None; }
    // No previous iteration's scalar scratch may feed the next header or escape the loop.
    let mut live = scratch.clone();
    for i in &code[header..=s.result] {
        if live.iter().any(|&r| walk_sreads(i, r)) { return None; }
        let defs = walk_sdefs(i, wide); live.retain(|r| !defs.contains(r));
    }
    walk_dead_after(code, done, &scratch, wide).then_some(())
}

/// Where [`partials_dead`] finds a partial value read (or gives up), if it does.
pub fn partials_live_at(code: &[Inst], s: &Section) -> Option<u32> {
    let cfg = crate::uniform::Cfg::new(code);
    let nb = cfg.starts.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, ss) in cfg.succ.iter().enumerate() {
        for &t in ss.iter().filter(|&&t| t < nb) {
            preds[t].push(b);
        }
    }
    let block_of = |k: usize| cfg.starts.partition_point(|&x| x <= k) - 1;
    let mut vs: Vec<u16> = s.vgprs.clone();
    vs.sort_unstable();
    vs.dedup();
    let mut ss: Vec<u16> = s.sgprs.iter().copied().filter(|&r| r != s.dst).collect();
    ss.sort_unstable();
    ss.dedup();
    let in_section = |k: usize| k >= s.widen && k <= s.result;
    // (A section's input reads its VGPR only in the lanes the saved EXEC has on: as if before
    // the widening. Walks from such reads start there.)
    let inputs: crate::HashMap<usize, usize> = find(code, true).iter().chain(find(code, false).iter()).map(|x| (x.input, x.widen)).collect();
    // (Instructions between a widening and its restore, in its block: every lane on.)
    let starts = crate::translate::block_starts(code);
    let mut all_on = vec![false; code.len()];
    let wave64 = code[s.widen].base_name().is_some_and(|n| n.ends_with("b64"));
    for k in 0..code.len() {
        let Some(saved) = widens(code, k, wave64) else { continue };
        let mut m = k + 1;
        while m < code.len() && !starts.contains(&code[m].pc) {
            let x = &code[m];
            if x.enc == Enc::Sop1 && x.base_name() == Some(mask_mov(wave64)) && x.sdst() == OP_EXEC_LO && x.ssrc0() == saved {
                break;
            }
            if crate::translate::may_write_sgpr(x, OP_EXEC_LO) || crate::translate::may_write_sgpr(x, saved) {
                break;
            }
            all_on[m] = true;
            m += 1;
        }
    }
    for (j, i) in code.iter().enumerate() {
        if in_section(j) {
            continue;
        }
        let j = inputs.get(&j).copied().unwrap_or(j);
        let reads_v: Vec<u16> = vs.iter().copied().filter(|&v| vgpr_read(i, v)).collect();
        let reads_s: Vec<u16> = ss.iter().copied().filter(|&r| reads_sgpr(i, r)).collect();
        for v in reads_v {
            if !written_back(code, wave64, &cfg, &preds, &block_of, &all_on, j, s.result, Some(v), None) {
                if std::env::var_os("WAVERED_DEBUG").is_some() {
                    eprintln!("v{v} live at {:#x}: {}", i.pc, crate::disasm(i));
                }
                return Some(i.pc);
            }
        }
        for r in reads_s {
            if !written_back(code, wave64, &cfg, &preds, &block_of, &all_on, j, s.result, None, Some(r)) {
                if std::env::var_os("WAVERED_DEBUG").is_some() {
                    eprintln!("s{r} live at {:#x}: {}", i.pc, crate::disasm(i));
                }
                return Some(i.pc);
            }
        }
    }
    None
}

/// Whether every path back from `code[j]` (a read of VGPR `v` or SGPR `sr`, its lane on) meets a
/// write of it before instruction `result`, or reaches the program's start ([`partials_dead`]).
#[allow(clippy::too_many_arguments)]
fn written_back(code: &[Inst], wave64: bool, cfg: &crate::uniform::Cfg, preds: &[Vec<usize>], block_of: &dyn Fn(usize) -> usize, all_on: &[bool], j: usize, result: usize, v: Option<u16>, sr: Option<u16>) -> bool {
    // (Position: the instruction before which the walk stands; lane known on there; SGPR pairs
    // known to hold the lane's bit.)
    type St = (usize, bool, Vec<u16>);
    let mut work: Vec<St> = vec![(j, true, Vec::new())];
    let mut seen: crate::HashSet<St> = Default::default();
    let mut steps = 0usize;
    while let Some((mut k, mut on, mut bits)) = work.pop() {
        loop {
            steps += 1;
            if steps > 400_000 {
                return false;
            }
            let b = block_of(k);
            if k == cfg.starts[b] {
                if b == 0 {
                    // (The program's start: the section never ran on this path.)
                    break;
                }
                for &p in &preds[b] {
                    if std::env::var_os("WAVERED_TRACE").is_some() {
                        eprintln!("  {:#x} <- block at {:#x}..{:#x}", code[cfg.starts[b]].pc, code[cfg.starts[p]].pc, code[cfg.end(p) - 1].pc);
                    }
                    let st = (cfg.end(p), on, bits.clone());
                    if seen.insert(st.clone()) {
                        work.push(st);
                    }
                }
                break;
            }
            k -= 1;
            if k == result {
                if std::env::var_os("WAVERED_TRACE").is_some() {
                    eprintln!("  reached the result from {:#x} (on {on}, bits {bits:?})", code[j].pc);
                }
                return false;
            }
            let i = &code[k];
            if let Some(v) = v {
                // (A write where the lane may have been off: the value may be older; on.)
                if vgpr_written(i, v) && (on || all_on[k]) {
                    break;
                }
            }
            if let Some(r) = sr {
                if crate::translate::may_write_sgpr(i, r) {
                    break;
                }
            }
            // EXEC, followed back: the lane on after `i` says what about before it.
            let n = i.base_name().unwrap_or("");
            let writes_exec = writes_mask(i, OP_EXEC_LO, wave64) || n.starts_with("v_cmpx");
            // (A save of EXEC into a pair known to hold the lane's bit: on before.)
            let save = (i.enc == Enc::Sop1 && n == mask_mov(wave64) && i.ssrc0() == OP_EXEC_LO).then(|| i.sdst()).or_else(|| n.contains("saveexec").then(|| i.sdst()));
            if writes_exec {
                if narrows_exec(i) {
                    // (On after: on before.)
                } else if i.enc == Enc::Sop1 && n == mask_mov(wave64) && i.sdst() == OP_EXEC_LO && i.ssrc0() < 106 {
                    if on && !bits.contains(&i.ssrc0()) {
                        bits.push(i.ssrc0());
                        bits.sort_unstable();
                    }
                    on = false;
                } else {
                    on = false;
                }
            }
            if let Some(d) = save {
                if d != OP_EXEC_LO && bits.contains(&d) {
                    on = true;
                }
            }
            // Pairs written otherwise no longer tell.
            bits.retain(|&p| save == Some(p) || !writes_mask(i, p, wave64));
            if save.is_some_and(|d| bits.contains(&d)) {
                bits.retain(|&p| Some(p) != save);
            }
        }
    }
    true
}

/// Whether EXEC after `i` is a subset of EXEC before it: v_cmpx, s_and_saveexec, and AND /
/// ANDN2 of EXEC into EXEC.
fn narrows_exec(i: &Inst) -> bool {
    let Some(n) = i.base_name() else { return false };
    n.starts_with("v_cmpx")
        || matches!(n, "s_and_saveexec_b64" | "s_and_saveexec_b32")
        || matches!(n, "s_and_b64" | "s_and_b32") && i.sdst() == OP_EXEC_LO && (i.ssrc0() == OP_EXEC_LO || i.ssrc1() == OP_EXEC_LO)
        || matches!(n, "s_andn2_b64" | "s_andn2_b32") && i.sdst() == OP_EXEC_LO && i.ssrc0() == OP_EXEC_LO
}

/// Whether `i` may read VGPR `v` (any encoding).
fn vgpr_read(i: &Inst, v: u16) -> bool {
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => reads_vgpr(i, v),
        _ => mem_vgpr_rw(i, v).0,
    }
}

/// Whether `i` surely writes VGPR `v` in the lanes it runs (any encoding; a v_writelane only
/// one lane: no).
fn vgpr_written(i: &Inst, v: u16) -> bool {
    // A DWORD SDWA destination replaces the whole register. Smaller destinations may
    // preserve old bits; DPP may preserve lanes. Neither proves the old value dead here.
    let full = match i.ext {
        Ext::None => true,
        Ext::Sdwa(d) => crate::bits(d, 8, 3) == 6,
        _ => false,
    };
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            i.const_lane_op().is_none()
                && i.base_name().is_some_and(|n| !n.contains("writelane"))
                && i.vdst() == v
                && !writes_by_index(i)
                && writes_vgpr(i, v)
                && full
        }
        _ => load_dsts(i).is_some_and(|(d, n)| d <= v && v < d + n),
    }
}

/// The VGPRs a load or sample surely writes (in the lanes it runs): (first, count); None for
/// other memory instructions.
fn load_dsts(i: &Inst) -> Option<(u16, u16)> {
    let n = i.base_name()?;
    let d16 = n.contains("d16") || i.enc == Enc::Mimg && i.mimg_d16();
    let half = |k: u16| if d16 { k.div_ceil(2) } else { k };
    match i.enc {
        Enc::Mimg if n.starts_with("image_sample") || n.starts_with("image_gather") || n.starts_with("image_load") => {
            let k = if n.starts_with("image_gather") { 4 } else { i.mimg_dmask().count_ones() as u16 };
            Some((i.vdst(), half(k)))
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat | Enc::Scratch | Enc::Ds if n.contains("load") || n.starts_with("ds_read") => {
            if n.contains("atomic") || n.contains("lds") {
                return None;
            }
            let k: u16 = if n.contains("x4") || n.contains("b128") || n.contains("xyzw") {
                4
            } else if n.contains("x3") || n.contains("b96") || n.contains("xyz") {
                3
            } else if n.contains("x2") || n.contains("b64") || n.contains("_xy") {
                2
            } else {
                1
            };
            let k = if n.contains("read2") { 2 * k } else { k };
            // (Byte and short loads write a whole dword, d16 ones only half of it: none.)
            if d16 && (n.contains("ubyte") || n.contains("sbyte") || n.contains("short")) {
                return None;
            }
            Some((i.vdst(), half(k)))
        }
        _ => None,
    }
}

/// Each EXEC widening of `code` that is no whole-wave reduction: its pc, and the pc and
/// reason where the section's run stopped (diagnosis).
pub fn refusals(code: &[Inst], wave64: bool) -> Vec<(u32, u32, &'static str)> {
    let starts = crate::translate::block_starts(code);
    (0..code.len())
        .filter_map(|k| {
            let saved = widens(code, k, wave64)?;
            let (j, why) = run(code, &starts, k, saved, if wave64 { 64 } else { 32 }).err()?;
            Some((code[k].pc, code.get(j).map_or(u32::MAX, |i| i.pc), why))
        })
        .collect()
}

/// The move of a lane mask, and whether `i` may write the mask at `r` (an SGPR pair in waves of
/// 64, one SGPR in waves of 32, where EXEC_HI and the SGPR after a mask are something else).
fn mask_mov(wave64: bool) -> &'static str {
    if wave64 { "s_mov_b64" } else { "s_mov_b32" }
}
fn writes_mask(i: &Inst, r: u16, wave64: bool) -> bool {
    // These are mask words, not pointer pairs: writing sN+1 cannot invalidate a wave32 sN.
    crate::translate::may_write_sgpr_word(i, r)
        || wave64 && crate::translate::may_write_sgpr_word(i, r + 1)
}

/// A local excursion that widened EXEC and restored that exact saved mask. Neither the saved
/// mask nor the input mask may have changed inside it. Refuse nested/unknown EXEC writes and
/// block boundaries; an arbitrary restore from some other mask proves nothing.
fn restored_widening(
    code: &[Inst],
    starts: &std::collections::BTreeSet<u32>,
    restore: usize,
    mask: u16,
    wave64: bool,
) -> Option<usize> {
    let i = &code[restore];
    if i.enc != Enc::Sop1 || i.base_name()? != mask_mov(wave64) || i.sdst() != OP_EXEC_LO {
        return None;
    }
    let saved = i.ssrc0();
    let mut j = restore;
    while j > 0 && !starts.contains(&code[j].pc) {
        j -= 1;
        let i = &code[j];
        if widens(code, j, wave64) == Some(saved) {
            return (!writes_mask(i, mask, wave64)).then_some(j);
        }
        if writes_mask(i, saved, wave64)
            || writes_mask(i, mask, wave64)
            || writes_mask(i, OP_EXEC_LO, wave64)
            || i.base_name().is_some_and(|n| n.starts_with("v_cmpx"))
        {
            return None;
        }
    }
    None
}

/// Whether the mask at `m` holds lanes of EXEC only before the widening at `code[k]`: earlier
/// in the block `s_and_b64 m, exec, x` (either order, or a register equal to EXEC) wrote it, and
/// neither it nor EXEC changed after. An input selected with it then takes the identity in every
/// lane the saved EXEC has off, as with the saved EXEC itself (a subset of the lanes, such as
/// those still to visit).
fn within_exec(code: &[Inst], k: usize, m: u16, wave64: bool) -> bool {
    let starts = joins(code);
    if m > 104 && m != OP_VCC_LO && (wave64 || m != OP_VCC_LO + 1) {
        return false;
    }
    let and = if wave64 { "s_and_b64" } else { "s_and_b32" };
    let mut j = k;
    while j > 0 && !starts.contains(&code[j].pc) {
        j -= 1;
        let i = &code[j];
        if writes_mask(i, m, wave64) {
            let exec = |s: u16| s == OP_EXEC_LO || equals_exec(code, j, s, wave64);
            return i.enc == Enc::Sop2
                && i.base_name() == Some(and)
                && i.sdst() == m
                && (exec(i.ssrc0()) || exec(i.ssrc1()));
        }
        if writes_mask(i, OP_EXEC_LO, wave64)
            || i.base_name().is_some_and(|n| n.starts_with("v_cmpx"))
        {
            match restored_widening(code, &starts, j, m, wave64) {
                Some(widen) => j = widen,
                None => return false,
            }
        }
    }
    false
}

/// Whether the mask at `m` holds, before the input at `code[j]`, lanes of EXEC only as it was before
/// the widening at `code[k]`: as [`within_exec`] when nothing writes it between the two, else (or
/// when it came out of spill slots) by [`MaskWords`].
fn input_mask_within_exec(code: &[Inst], k: usize, j: usize, m: u16, wave64: bool) -> bool {
    if !code[k + 1..j].iter().any(|i| writes_mask(i, m, wave64)) && within_exec(code, k, m, wave64) {
        return true;
    }
    if MaskWords::register(m).is_none() {
        return false;
    }
    let joins = joins(code);
    let first = (0..=k).rev().find(|&b| b == 0 || joins.contains(&code[b].pc)).unwrap_or(0);
    let mut w = MaskWords::default();
    code[first..k].iter().for_each(|i| w.step(i));
    let words = if wave64 { 2 } else { 1 };
    let exec: Vec<u32> = (0..words).map(|n| w.word(OP_EXEC_LO + n)).collect();
    code[k..j].iter().for_each(|i| w.step(i));
    (0..words).all(|n| {
        let x = w.word(m + n);
        w.within(x, exec[n as usize])
    })
}

/// The values of SGPR words, and of the VGPR lanes SGPRs are spilled to, followed forward through
/// straight code: equal numbers are equal values, whatever they are. With it which values are an
/// AND of which others, so hold no bit those lack. (Black Flag's terrain material loop keeps
/// EXEC in two spill slots: it moves EXEC from s[6:7], stores both, loads them back, widens, and
/// only then takes `s_and_b64 s6, s6, s100` as its input's mask.)
#[derive(Default)]
struct MaskWords {
    regs: crate::HashMap<u16, u32>,
    slots: crate::HashMap<(u16, u32), u32>,
    /// What each value was ANDed from.
    of: crate::HashMap<u32, [u32; 2]>,
    count: u32,
}

impl MaskWords {
    /// `r` when it is a register a mask may lie in (an SGPR, VCC, EXEC).
    fn register(r: u16) -> Option<u16> {
        (r < 106 || (OP_VCC_LO..OP_VCC_LO + 2).contains(&r) || (OP_EXEC_LO..OP_EXEC_LO + 2).contains(&r)).then_some(r)
    }

    fn fresh(&mut self) -> u32 {
        self.count += 1;
        self.count
    }

    /// The value in register `r` (a new one when nothing is known of it).
    fn word(&mut self, r: u16) -> u32 {
        if let Some(&x) = self.regs.get(&r) {
            return x;
        }
        let x = self.fresh();
        self.regs.insert(r, x);
        x
    }

    fn and(&mut self, a: u32, b: u32) -> u32 {
        let x = self.fresh();
        self.of.insert(x, [a, b]);
        x
    }

    /// Whether every bit of value `x` is one of value `y`.
    fn within(&self, x: u32, y: u32) -> bool {
        // (An AND is numbered after what it was made from: the walk ends.)
        x == y || self.of.get(&x).is_some_and(|p| p.iter().any(|&a| self.within(a, y)))
    }

    fn step(&mut self, i: &Inst) {
        if let Some((write, vgpr, lane)) = i.const_lane_op() {
            if write {
                let x = match Self::register(i.src(0)) {
                    Some(r) => self.word(r),
                    None => self.fresh(),
                };
                self.slots.insert((vgpr, lane), x);
            } else {
                let x = match self.slots.get(&(vgpr, lane)) {
                    Some(&x) => x,
                    None => self.fresh(),
                };
                self.slots.insert((vgpr, lane), x);
                self.regs.insert(i.vdst(), x);
            }
            return;
        }
        let name = i.base_name().unwrap_or("");
        let words = if name.ends_with("_b64") { 2 } else { 1 };
        // What the instruction leaves, from the values before it.
        let mut left: Vec<(u16, u32)> = Vec::new();
        for n in 0..words {
            match name {
                "s_mov_b32" | "s_mov_b64" => {
                    if let Some(a) = Self::register(i.ssrc0()) {
                        left.push((i.sdst() + n, self.word(a + n)));
                    }
                }
                "s_and_b32" | "s_and_b64" => {
                    let (a, b) = (Self::register(i.ssrc0()), Self::register(i.ssrc1()));
                    let a = a.map(|a| self.word(a + n));
                    let b = b.map(|b| self.word(b + n));
                    if let Some(x) = a.or(b) {
                        let x = self.and(x, b.unwrap_or(x));
                        left.push((i.sdst() + n, x));
                    }
                }
                _ if i.enc == Enc::Sop1 && name.contains("saveexec") => left.push((i.sdst() + n, self.word(OP_EXEC_LO + n))),
                _ => {}
            }
        }
        self.regs.retain(|&r, _| !crate::translate::may_write_sgpr_word(i, r));
        self.slots.retain(|&(v, _), _| {
            !match i.enc {
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => writes_vgpr(i, v),
                Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
                _ => mem_vgpr(i, v),
            }
        });
        self.regs.extend(left);
    }
}

/// Where control may come from somewhere else than the instruction before: branch targets, and what
/// follows a jump or an end. (A block that starts after a conditional branch no other jump leads to
/// is entered from that branch alone: what held before it holds in the block.)
fn joins(code: &[Inst]) -> std::collections::BTreeSet<u32> {
    let mut starts = crate::translate::block_starts(code);
    let mut targets: std::collections::BTreeSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    // (Calls, returns and computed jumps lead there too.)
    if let Some(f) = crate::pcflow::PcFlow::of(code) {
        targets.extend(f.starts);
    }
    for w in code.windows(2) {
        let falls = w[0].enc == Enc::Sopp && w[0].branch_target().is_some() && w[0].base_name() != Some("s_branch");
        if falls && !targets.contains(&w[1].pc) {
            starts.remove(&w[1].pc);
        }
    }
    starts
}

/// The mask the instruction at `k` saves EXEC in, if it turns every lane on.
fn widens(code: &[Inst], k: usize, wave64: bool) -> Option<u16> {
    let i = &code[k];
    if i.enc != Enc::Sop1 {
        return None;
    }
    let (or, orn2) = if wave64 { ("s_or_saveexec_b64", "s_orn2_saveexec_b64") } else { ("s_or_saveexec_b32", "s_orn2_saveexec_b32") };
    let n = i.base_name()?;
    let all = n == or && const_value(i, i.ssrc0()) == Some(u32::MAX) || n == orn2 && (i.ssrc0() == OP_EXEC_LO || equals_exec(code, k, i.ssrc0(), wave64));
    all.then(|| i.sdst())
}

/// Whether the mask at `s` holds EXEC before `code[k]`: earlier in the block, EXEC was
/// moved from it or it from EXEC, and neither changed after.
fn equals_exec(code: &[Inst], k: usize, s: u16, wave64: bool) -> bool {
    let starts = joins(code);
    let mut j = k;
    while j > 0 {
        j -= 1;
        let i = &code[j];
        let copy = i.enc == Enc::Sop1
            && i.base_name() == Some(mask_mov(wave64))
            && (i.sdst() == OP_EXEC_LO && i.ssrc0() == s
                || i.sdst() == s && i.ssrc0() == OP_EXEC_LO);
        if copy {
            return true;
        }
        if writes_mask(i, s, wave64) {
            return false;
        }
        if writes_mask(i, OP_EXEC_LO, wave64)
            || i.base_name().is_some_and(|n| n.starts_with("v_cmpx"))
        {
            match restored_widening(code, &starts, j, s, wave64) {
                Some(widen) => {
                    j = widen;
                    if starts.contains(&code[widen].pc) {
                        return false;
                    }
                    continue;
                }
                None => return false,
            }
        }
        if starts.contains(&i.pc) {
            return false;
        }
    }
    false
}

/// Runs the section that starts at `k` (EXEC saved in the mask at `saved`) to the end of its
/// block.
fn run(code: &[Inst], starts: &std::collections::BTreeSet<u32>, k: usize, saved: u16, lanes: usize) -> Result<Section, (usize, &'static str)> {
    let wave64 = lanes == 64;
    let full: u64 = if wave64 { u64::MAX } else { (1u64 << lanes) - 1 };
    let mut sim = Sim { lanes, v: Default::default(), s: Default::default(), op: None };
    let mut all_on = true;
    let mut input: Option<(usize, u16)> = None;
    let mut steps = Vec::new();
    let (mut vgprs, mut sgprs) = (Vec::new(), Vec::new());
    let mut j = k + 1;
    while j < code.len() && !starts.contains(&code[j].pc) && j < k + 96 {
        let i = &code[j];
        let name = i.base_name().unwrap_or("");
        let mut stepped = false;
        // The input: v_cndmask_b32 vD, identity, vX with the saved EXEC as the mask.
        if all_on && input.is_none() && name == "v_cndmask_b32" && matches!(i.ext, Ext::None) {
            let (c, x, m) = match i.enc {
                Enc::Vop2 => (i.src(0), i.src(1), OP_VCC_LO),
                Enc::Vop3 if i.vop3_abs() == 0 && i.vop3_neg() == 0 => (i.src(0), i.src(1), i.src(2)),
                _ => (0, 0, 0),
            };
            if (m == saved || input_mask_within_exec(code, k, j, m, wave64)) && x >= OP_VGPR0 {
                if let Some(id) = const_value(i, c) {
                    let ok_ = [RedOp::Or, RedOp::And, RedOp::MaxI, RedOp::MinI].iter().any(|o| o.identity() == id);
                    if ok_ {
                        let d = i.vdst();
                        sim.v.insert(d, (0..lanes).map(|l| Lv { set: 1 << l, twice: false }).collect());
                        input = Some((j, d));
                        // (The identity fixes the operation family; the first combining step names it.)
                        sim.op = None;
                        vgprs.push(d);
                        steps.push(j);
                        j += 1;
                        continue;
                    }
                }
            }
        }
        if input.is_some() {
            stepped = step(&mut sim, i, name, all_on, lanes, &mut vgprs, &mut sgprs);
        }
        if stepped {
            steps.push(j);
            // A whole result: the section ends here.
            if let Some(dst) = scalar_dst(i) {
                if let (Some(lv), Some(op)) = (sim.s.get(&dst), sim.op) {
                    if lv.set == full && (op.idempotent() || !lv.twice) {
                        let (input, input_vgpr) = input.ok_or((j, "no input"))?;
                        // The identity the input selected must be this operation's.
                        let c = match code[input].enc {
                            Enc::Vop2 => code[input].src(0),
                            _ => code[input].src(0),
                        };
                        if const_value(&code[input], c) != Some(op.identity()) {
                            return Err((input, "the input's identity is not the operation's"));
                        }
                        sgprs.retain(|&r| r != dst);
                        return Ok(Section { widen: k, input, input_vgpr, op, result: j, dst, steps, vgprs, sgprs });
                    }
                }
            }
            j += 1;
            continue;
        }
        // EXEC back to the saved mask.
        if name == mask_mov(wave64) && i.enc == Enc::Sop1 && i.sdst() == OP_EXEC_LO && i.ssrc0() == saved {
            all_on = false;
            j += 1;
            continue;
        }
        if matches!(name, "s_waitcnt" | "s_nop" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_lgkmcnt" | "s_waitcnt_expcnt") {
            j += 1;
            continue;
        }
        // With EXEC back, other instructions run as they would anywhere: they must not read
        // what the section tracks; what they overwrite is no longer tracked.
        if !all_on {
            let reads = sim.s.keys().any(|&r| reads_sgpr(i, r)) || sim.v.keys().any(|&v| reads_vgpr(i, v));
            let exec = writes_mask(i, OP_EXEC_LO, wave64);
            if reads || exec {
                return Err((j, "an instruction reading a partial value"));
            }
            sim.s.retain(|&r, _| !crate::translate::may_write_sgpr(i, r));
            sim.v.retain(|&v, _| !writes_vgpr(i, v));
            j += 1;
            continue;
        }
        // Anything else: it must not read or write what the section tracks, the saved EXEC,
        // or EXEC.
        if touches(i, &sim, saved, wave64) {
            return Err((j, if input.is_none() { "an instruction before the input" } else { "an instruction the section cannot step" }));
        }
        j += 1;
    }
    Err((j, "no whole result by the end of the block"))
}

/// Whether `i` may read or write a tracked register, the saved EXEC, or EXEC.
fn touches(i: &Inst, sim: &Sim, saved: u16, wave64: bool) -> bool {
    let masks: &[u16] = if wave64 { &[saved, saved + 1, OP_EXEC_LO, OP_EXEC_LO + 1] } else { &[saved, OP_EXEC_LO] };
    // Spill slots (a constant lane, EXEC ignored): exactly their operands.
    if let Some((write, vgpr, _)) = i.const_lane_op() {
        let sgpr = if write { i.src(0) } else { i.vdst() };
        return masks.contains(&sgpr) || sim.s.contains_key(&sgpr) || sim.v.contains_key(&vgpr);
    }
    if sim.s.keys().chain(masks).any(|&r| crate::translate::may_write_sgpr(i, r) || reads_sgpr(i, r)) {
        return true;
    }
    sim.v.keys().any(|&v| touches_vgpr(i, v))
        // (VALU and memory instructions run under EXEC: under the widened one here. Spill
        // slots, v_writelane / v_readlane of a constant lane, ignore EXEC.)
        || !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem)
}

/// Conservative: whether `i` may read SGPR `r` (any scalar source field naming it or a range
/// from it).
pub(crate) fn reads_sgpr(i: &Inst, r: u16) -> bool {
    // (Operands of 64-bit forms span two SGPRs; M0-relative moves read any.)
    let n = i.base_name().unwrap_or("");
    if n.is_empty() || n.contains("movrel") {
        return true;
    }
    let w: u16 = if n.contains("64") { 2 } else { 1 };
    let near = |o: u16| o <= r && r < o.saturating_add(w);
    match i.enc {
        Enc::Sop1 | Enc::Sopc => near(i.ssrc0()) || i.enc == Enc::Sopc && near(i.ssrc1()),
        Enc::Sop2 => near(i.ssrc0()) || near(i.ssrc1()),
        // (SOPP: branches on VCC or EXEC read them; SOPK: the SDST field is a source but for s_movk.)
        Enc::Sopp => match i.base_name() {
            Some("s_cbranch_vccz" | "s_cbranch_vccnz") => r == OP_VCC_LO || r == OP_VCC_LO + 1,
            Some("s_cbranch_execz" | "s_cbranch_execnz") => r == OP_EXEC_LO || r == OP_EXEC_LO + 1,
            Some(n) => n.starts_with("s_setpc") || n.starts_with("s_sendmsg") && r == crate::OP_M0,
            None => true,
        },
        Enc::Sopk => i.base_name() != Some("s_movk_i32") && (i.sdst() == r || i.base_name().is_none_or(|n| n.contains("setreg") || n.contains("call"))),
        // (Base pair and offset SGPR; s_store_* data too.)
        Enc::Smem => r == i.smem_sbase() || r == i.smem_sbase() + 1 || r == i.smem_soffset() || i.base_name().is_none_or(|n| !n.contains("load")),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            let implicit_vcc = i.enc == Enc::Vop2 && (n.starts_with("v_cndmask") || n.contains("_co_ci") || n.contains("addc") || n.contains("subb"));
            (0..valu_sources(i)).any(|k| near(i.src(k)))
                || sdwa_scalars(i).into_iter().flatten().any(near)
                || implicit_vcc && (r == OP_VCC_LO || r == OP_VCC_LO + 1)
                || r == OP_EXEC_LO
                || r == OP_EXEC_LO + 1
        }
        // (Resource, sampler, offset and base SGPRs.)
        Enc::Mubuf | Enc::Mtbuf => {
            let rs = (crate::bits(i.w1, 16, 5) * 4) as u16;
            rs <= r && r < rs + 4 || r == crate::bits(i.w1, 24, 8) as u16
        }
        Enc::Mimg => {
            let (rs, sa) = (i.mimg_srsrc(), i.mimg_ssamp());
            rs <= r && r < rs + 8 || sa <= r && r < sa + 4
        }
        Enc::Global | Enc::Scratch => {
            let sa = crate::bits(i.w1, 16, 7) as u16;
            sa <= r && r < sa + 2
        }
        Enc::Ds => r == crate::OP_M0,
        Enc::Flat | Enc::Exp | Enc::Vintrp => r == crate::OP_M0 || r >= OP_EXEC_LO,
    }
}

/// The scalar operands an SDWA form names in place of its VGPR sources (the extension's S0 and
/// S1 bits; source 1 is the instruction's own VSRC1 field, which [`Inst::src`] reads as a VGPR).
fn sdwa_scalars(i: &Inst) -> [Option<u16>; 2] {
    let Ext::Sdwa(d) = i.ext else { return [None, None] };
    let s0 = (crate::bits(d, 23, 1) != 0).then(|| crate::bits(d, 0, 8) as u16);
    let s1 = (i.enc != Enc::Vop1 && crate::bits(d, 31, 1) != 0).then(|| crate::bits(i.w0, 9, 8) as u16);
    [s0, s1]
}

/// Whether the vector instruction `i` reads the special operand `op` ([`crate::OP_SCC`],
/// [`crate::OP_VCCZ`], [`crate::OP_EXECZ`]) as a source; one without a name counts.
pub(crate) fn reads_special(i: &Inst, op: u16) -> bool {
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            i.base_name().is_none() || (0..valu_sources(i)).any(|k| i.src(k) == op) || sdwa_scalars(i).into_iter().flatten().any(|o| o == op)
        }
        _ => false,
    }
}

/// Source operands a vector ALU instruction reads (its fields past them are unused).
fn valu_sources(i: &Inst) -> usize {
    match i.enc {
        Enc::Vop1 => 1,
        Enc::Vop2 | Enc::Vopc => 2,
        Enc::Vop3 => match crate::vop3_kind(i.op) {
            crate::Vop3Kind::FromVop1 => 1,
            crate::Vop3Kind::FromVop2 => {
                let n = i.base_name().unwrap_or("");
                if n.starts_with("v_cndmask") || n.contains("_co_ci") || n.contains("addc") || n.contains("subb") {
                    3
                } else {
                    2
                }
            }
            crate::Vop3Kind::FromVopc => 2,
            _ => {
                let n = i.base_name().unwrap_or("");
                if n.is_empty() {
                    3
                } else if crate::wavemask::vop3_two_sources(n) || matches!(n, "v_readlane_b32" | "v_writelane_b32") {
                    2
                } else {
                    3
                }
            }
        },
        _ => 3,
    }
}

/// Conservative: whether `i` may read or write VGPR `v` through a memory, export or
/// interpolation operand (address, data, destination; ranges as wide as the encodings allow).
fn mem_vgpr(i: &Inst, v: u16) -> bool {
    let (r, w) = mem_vgpr_rw(i, v);
    r || w
}

/// [`mem_vgpr`] split: (may read `v`, may write `v`).
fn mem_vgpr_rw(i: &Inst, v: u16) -> (bool, bool) {
    let at = |base: u32, n: u16| {
        let b = base as u16;
        b <= v && v < b + n
    };
    let w1 = |lo: u32| crate::bits(i.w1, lo, 8);
    // Data dwords by the name (one more for compare-swaps and status returns), unknown: 5.
    let n = i.base_name().unwrap_or("");
    let mut data: u16 = if n.is_empty() {
        5
    } else if n.contains("x4") || n.contains("b128") {
        4
    } else if n.contains("x3") || n.contains("b96") {
        3
    } else if n.contains("x2") || n.contains("b64") || n.contains("xy") && !n.contains("xyz") {
        2
    } else if n.contains("xyzw") {
        4
    } else if n.contains("xyz") {
        3
    } else {
        1
    };
    if n.contains("cmpswap") {
        data *= 2;
    }
    let pair = if n.contains("read2") { 2 } else { 1 };
    // (Stores and atomics read their data; loads, samples and returning atomics write theirs.)
    let stores = n.contains("store") || n.contains("write") || n.contains("atomic") || n.is_empty();
    let returns = !(n.contains("store") || n.contains("write") && i.enc == Enc::Ds) || n.contains("_rtn") || i.glc() && n.contains("atomic") || n.is_empty();
    match i.enc {
        Enc::Mubuf | Enc::Mtbuf => {
            let tfe = crate::bits(i.w1, 23, 1) as u16;
            let d = at(w1(8), data + tfe);
            // (Address VGPRs: an offset and an index, as OFFEN and IDXEN say.)
            let addrs = (crate::bits(i.w0, 12, 1) + crate::bits(i.w0, 13, 1)) as u16;
            (at(w1(0), addrs) || stores && d, returns && d)
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            // (A 64-bit address, or a 32-bit offset beside an SGPR base: SADDR not off.)
            let saddr = crate::bits(i.w1, 16, 7);
            let addrs = if i.enc != Enc::Flat && saddr != 0x7D && saddr != 0x7F { 1 } else { 2 };
            (at(w1(0), addrs) || stores && at(w1(8), data), returns && at(w1(24), data))
        }
        Enc::Ds => {
            // (addtid forms address by the lane: no address VGPR; reads and appends take no data; a
            // swizzle's source is in the address field.)
            let addr = !n.contains("addtid") && !n.contains("append") && !n.contains("consume") && !n.contains("gws") || n.is_empty();
            let reads_data = !(n.starts_with("ds_read") || n.contains("append") || n.contains("consume")) || n.is_empty();
            let two = n.contains("2") || n.contains("cmpst") || n.contains("mskor") || n.contains("wrap") || n.is_empty();
            (addr && at(w1(0), 1) || reads_data && at(w1(8), data) || reads_data && two && at(w1(16), data), returns && at(w1(24), data * pair))
        }
        Enc::Mimg => {
            let lanes = (i.mimg_dmask().count_ones().max(1) as u16).max(if n.contains("gather4") { 4 } else { 1 });
            // (NSA: each address a VGPR of its own, the first in the usual field.)
            let nsa = crate::bits(i.w0, 1, 2) as usize * 4;
            let first = if nsa > 0 { 1 } else { mimg_addresses(i) };
            let d = at(w1(8), lanes + i.mimg_tfe_lwe().min(1) as u16 + if n.contains("cmpswap") { lanes } else { 0 });
            (at(w1(0), first) || i.nsa[..nsa.min(12)].iter().any(|&a| at(a as u32, 1)) || stores && d, returns && d)
        }
        Enc::Exp => ((0..4).any(|k| at(w1(8 * k), 1)), false),
        Enc::Vintrp => (at(crate::bits(i.w0, 0, 8), 1), at(crate::bits(i.w0, 18, 8), 1)),
        _ => (true, true),
    }
}

/// Conservative count of a non-NSA image instruction's address VGPRs: the dimension's
/// coordinates and the variant's extras (offset, bias, compare, derivatives, LOD, clamp; 16-bit
/// addresses would pack two to a VGPR: fewer); 16 for what it does not know.
fn mimg_addresses(i: &Inst) -> u16 {
    let Some(n) = i.base_name() else { return 16 };
    let Some(rest) = n.strip_prefix("image_") else { return 16 };
    if rest.starts_with("bvh") {
        return 16;
    }
    // (dim: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array, 6 2D MSAA, 7 2D MSAA array.)
    let coords: u16 = match i.mimg_dim() {
        0 => 1,
        1 => 2,
        2 | 3 | 5 | 6 => 3,
        4 => 2,
        _ => 4,
    };
    let derivs = match i.mimg_dim() {
        0 | 4 => 2,
        2 => 6,
        _ => 4,
    };
    let mut k = coords;
    for t in rest.split('_').skip(1) {
        k += match t {
            "o" | "b" | "c" | "l" | "cl" | "mip" => 1,
            "d" | "cd" => derivs,
            "lz" | "g16" => 0,
            _ => 0,
        };
    }
    k
}

/// Conservative: whether `i` may read or write VGPR `v`.
pub(crate) fn touches_vgpr(i: &Inst, v: u16) -> bool {
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => reads_vgpr(i, v) || writes_vgpr(i, v),
        _ => mem_vgpr(i, v),
    }
}

/// Conservative: whether the vector ALU instruction `i` may write VGPR `v` (memory
/// instructions: [`mem_vgpr`]).
fn writes_vgpr(i: &Inst, v: u16) -> bool {
    match i.enc {
        Enc::Vopc => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            if i.enc == Enc::Vop3 && crate::vop3_kind(i.op) == crate::Vop3Kind::FromVopc || matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) {
                return false;
            }
            let w = if i.base_name().is_none_or(|n| n.contains("64")) { 2 } else { 1 };
            // (A swap writes its source as well.)
            i.vdst() <= v && v < i.vdst() + w || swaps(i) && i.src(0) == OP_VGPR0 + v || writes_by_index(i)
        }
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
        _ => mem_vgpr(i, v),
    }
}

/// Pcs of the v_readlane_b32 of a constant lane L of a VGPR V that read SGPR spill slots: on
/// every path to it, the last instruction that may write V's lane L is a v_writelane_b32 of
/// lane L of V. Translations keep each such slot as scalar state of the invocation
/// (`lane_slots`), as they keep SGPRs: the read takes the invocation's own value, as a read of
/// an SGPR does. (A compiler reuses VGPRs: the same VGPR may hold vector values elsewhere.)
pub fn slot_reads(code: &[Inst]) -> crate::HashSet<u32> {
    let cfg = crate::uniform::Cfg::new(code);
    let nb = cfg.starts.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, ss) in cfg.succ.iter().enumerate() {
        for &t in ss.iter().filter(|&&t| t < nb) {
            preds[t].push(b);
        }
    }
    let block_of = |k: usize| cfg.starts.partition_point(|&s| s <= k) - 1;
    let mut out = crate::HashSet::default();
    for (k, i) in code.iter().enumerate() {
        let Some((false, v, lane)) = i.const_lane_op() else { continue };
        // Backwards from k: each path must meet the slot's v_writelane before any other write.
        let mut seen = vec![false; nb];
        let mut work: Vec<(usize, usize)> = vec![(block_of(k), k)];
        let mut ok_ = true;
        'paths: while let Some((b, from)) = work.pop() {
            let mut j = from;
            loop {
                if j == cfg.starts[b] {
                    if b == 0 || preds[b].is_empty() {
                        ok_ = false;
                        break 'paths;
                    }
                    for &p in &preds[b] {
                        if !seen[p] {
                            seen[p] = true;
                            work.push((p, cfg.end(p)));
                        }
                    }
                    break;
                }
                j -= 1;
                let x = &code[j];
                match x.const_lane_op() {
                    Some((true, w, l)) if w == v && l == lane => break,
                    Some(_) => {}
                    None => {
                        let writes = match x.enc {
                            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => writes_vgpr(x, v),
                            Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
                            _ => mem_vgpr(x, v),
                        };
                        if writes {
                            ok_ = false;
                            break 'paths;
                        }
                    }
                }
            }
        }
        if ok_ {
            out.insert(i.pc);
        }
    }
    out
}

/// [`reads_vgpr`] and [`writes_vgpr`] of any instruction, memory operands by [`mem_vgpr_rw`].
pub(crate) fn vgpr_rw(i: &Inst, v: u16) -> (bool, bool) {
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => (false, false),
        // (SDWA: bits 23 and 31 say which sources are SGPRs; VOP2's field of source 1 reads as a VGPR.)
        Enc::Vop2 | Enc::Vopc if matches!(i.ext, Ext::Sdwa(d) if crate::bits(d, 31, 1) != 0) => {
            let Ext::Sdwa(d) = i.ext else { unreachable!() };
            let w = if i.base_name().is_none_or(|n| n.contains("64")) { 2 } else { 1 };
            let s0 = crate::bits(d, 0, 8) as u16;
            let r0 = crate::bits(d, 23, 1) == 0 && s0 <= v && v < s0 + w;
            (r0 || accumulates(i) && i.vdst() <= v && v < i.vdst() + w, writes_vgpr(i, v))
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => (reads_vgpr(i, v), writes_vgpr(i, v)),
        _ => mem_vgpr_rw(i, v),
    }
}

/// Conservative: whether `i` may read VGPR `v`.
pub(crate) fn reads_vgpr(i: &Inst, v: u16) -> bool {
    reads_named(i, v) || reads_by_index(i)
}

/// Whether `i` names VGPR `v` as one it reads, whatever M0 chooses beside it.
pub(crate) fn reads_named(i: &Inst, v: u16) -> bool {
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            // (SDWA: src0 an SGPR when bit 23 says so.)
            let ext_src = match i.ext {
                Ext::Dpp16(d) | Ext::Dpp8(d, _) => Some(crate::bits(d, 0, 8) as u16),
                Ext::Sdwa(d) if crate::bits(d, 23, 1) == 0 => Some(crate::bits(d, 0, 8) as u16),
                _ => None,
            };
            // (Multiply-accumulate forms read their destination too; wide operands span 2.)
            // (Operands of 64-bit forms span two VGPRs; others one.)
            let w = if i.base_name().is_none_or(|n| n.contains("64")) { 2 } else { 1 };
            (0..valu_sources(i)).any(|n| {
                let o = i.src(n);
                o >= OP_VGPR0 && o - OP_VGPR0 <= v && v < o - OP_VGPR0 + w
            }) || ext_src.is_some_and(|s| s <= v && v < s + w)
                || accumulates(i) && i.vdst() <= v && v < i.vdst() + w
        }
        _ => true,
    }
}

/// `v_swap_b32`: each of its two VGPRs is read and written.
pub(crate) fn swaps(i: &Inst) -> bool {
    i.base_name() == Some("v_swap_b32")
}

/// Whether `i` writes a VGPR that M0 chooses: any, as far as its code tells.
pub(crate) fn writes_by_index(i: &Inst) -> bool {
    matches!(i.base_name(), Some("v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"))
}

/// [`vgpr_rw`] of the registers `i` names, whatever M0 chooses beside them: for a program whose M0
/// is known otherwise (`reenc`).
pub(crate) fn vgpr_named(i: &Inst, v: u16) -> bool {
    if writes_by_index(i) || reads_by_index(i) {
        return i.vdst() == v || i.src(0) == OP_VGPR0 + v;
    }
    let (r, w) = vgpr_rw(i, v);
    r || w
}

/// Whether `i` reads a VGPR that M0 chooses.
pub(crate) fn reads_by_index(i: &Inst) -> bool {
    matches!(i.base_name(), Some("v_movrels_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"))
}

/// Vector instructions that read their destination (multiply-accumulate, dot accumulate, a swap),
/// and unknown ones.
fn accumulates(i: &Inst) -> bool {
    swaps(i) || i.base_name().is_none_or(|n| n.contains("mac") || n.contains("dot") || n.starts_with("v_writelane") || n.contains("_co_ci") || n.contains("addc") || n.contains("subb"))
}

/// The SGPR a combining or copying scalar step writes.
fn scalar_dst(i: &Inst) -> Option<u16> {
    match i.base_name()? {
        "v_readlane_b32" | "v_readfirstlane_b32" => Some(i.vdst()),
        _ if i.enc == Enc::Sop2 || i.enc == Enc::Sop1 => Some(i.sdst()),
        _ => None,
    }
}

/// One step of the section: a combine, a copy, a permlane or a lane read of tracked values.
/// Returns whether `i` was such a step (and applies it).
fn step(sim: &mut Sim, i: &Inst, name: &str, all_on: bool, lanes: usize, vgprs: &mut Vec<u16>, sgprs: &mut Vec<u16>) -> bool {
    match i.enc {
        Enc::Vop3 | Enc::Vop1 if name == "v_readlane_b32" => {
            let (Some(vals), Some(l)) = (sim.v.get(&(i.src(0).wrapping_sub(OP_VGPR0))), const_value(i, i.src(1))) else { return false };
            if i.src(0) < OP_VGPR0 || l as usize >= lanes {
                return false;
            }
            let x = vals[l as usize];
            sim.s.insert(i.vdst(), x);
            sgprs.push(i.vdst());
            true
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if all_on => {
            let dpp = match i.ext {
                Ext::Dpp16(d) => Some(d),
                Ext::None => None,
                _ => return false,
            };
            if i.enc == Enc::Vop3 && (i.vop3_abs() != 0 || i.vop3_neg() != 0 || crate::bits(i.w0, 15, 1) != 0 || crate::bits(i.w1, 27, 2) != 0) {
                return false;
            }
            let d = i.vdst();
            // (DPP: the source VGPR is in the control dword.)
            let src0 = dpp.map_or(i.src(0), |x| OP_VGPR0 + crate::bits(x, 0, 8) as u16);
            if let Some(op) = RedOp::of_vector(name) {
                if i.enc == Enc::Vop3 && dpp.is_some() {
                    return false;
                }
                let (a, b) = (src0, i.src(1));
                let old = sim.v.get(&d).cloned();
                let mut vals = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    let (Some(x), Some(Some(y))) = (sim.vsrc(a, dpp, l), sim.vsrc(b, None, l)) else { return false };
                    vals.push(match x {
                        Some(x) => combine(x, y),
                        // (No source: the lane keeps its old value.)
                        None => match &old {
                            Some(o) => o[l],
                            None => return false,
                        },
                    });
                }
                if !sim.op_is(op) {
                    return false;
                }
                sim.v.insert(d, vals);
                vgprs.push(d);
                return true;
            }
            if name == "v_mov_b32" {
                let old = sim.v.get(&d).cloned();
                let mut vals = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    match sim.vsrc(src0, dpp, l) {
                        Some(Some(x)) => vals.push(x),
                        Some(None) => match &old {
                            Some(o) => vals.push(o[l]),
                            None => return false,
                        },
                        None => return false,
                    }
                }
                sim.v.insert(d, vals);
                vgprs.push(d);
                return true;
            }
            if matches!(name, "v_permlane16_b32" | "v_permlanex16_b32") && i.enc == Enc::Vop3 && dpp.is_none() {
                let (Some(s1), Some(s2)) = (const_value(i, i.src(1)), const_value(i, i.src(2))) else { return false };
                let Some(src) = sim.v.get(&(i.src(0).wrapping_sub(OP_VGPR0))).cloned() else { return false };
                if i.src(0) < OP_VGPR0 {
                    return false;
                }
                let x16 = name == "v_permlanex16_b32";
                let mut vals = Vec::with_capacity(lanes);
                for l in 0..lanes {
                    let j = l & 15;
                    let sel = if j < 8 { (s1 >> (4 * j)) & 15 } else { (s2 >> (4 * (j - 8))) & 15 } as usize;
                    let row = if x16 { (l & !15) ^ 16 } else { l & !15 };
                    vals.push(src[row | sel]);
                }
                sim.v.insert(d, vals);
                vgprs.push(d);
                return true;
            }
            false
        }
        Enc::Sop2 => {
            let Some(op) = RedOp::of_scalar(name) else { return false };
            let (Some(&a), Some(&b)) = (sim.s.get(&i.ssrc0()), sim.s.get(&i.ssrc1())) else { return false };
            if !sim.op_is(op) {
                return false;
            }
            sim.s.insert(i.sdst(), combine(a, b));
            sgprs.push(i.sdst());
            true
        }
        Enc::Sop1 if name == "s_mov_b32" => {
            let Some(&a) = sim.s.get(&i.ssrc0()) else { return false };
            sim.s.insert(i.sdst(), a);
            sgprs.push(i.sdst());
            true
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The light-mask OR of a tiled lighting pass (row_shr DPP, v_permlanex16, v_readlane of
    /// lanes 31 and 63) is one OR over the wave, of v0 where EXEC was on.
    #[test]
    fn finds_a_wave_or() {
        let words = include!("wavered_or_words.in");
        let code = crate::decode_program(&words).unwrap();
        let secs = find(&code, true);
        assert_eq!(secs.len(), 1, "{secs:?}");
        let s = &secs[0];
        assert_eq!((s.op, s.dst, code[s.result].base_name()), (RedOp::Or, 0, Some("s_or_b32")));
        assert_eq!(code[s.input].src(1), OP_VGPR0);
        assert!(partials_dead(&code, s), "{s:?}");
        // Without the permlane the rows' ORs never meet: no section.
        let mut w2 = words.to_vec();
        let k = code.iter().position(|i| i.base_name() == Some("v_permlanex16_b32")).unwrap();
        let at = (code[k].pc / 4) as usize;
        // (v_permlanex16 v0, v1, -1, -1 -> v_mov_b32 v0, v1 (VOP1) + s_nop.)
        w2[at] = 0x7E00_0301;
        w2[at + 1] = 0xBF80_0000;
        let code2 = crate::decode_program(&w2).unwrap();
        assert!(find(&code2, true).is_empty());
    }

    /// A minimum over the lanes of a mask taken from EXEC before the widening (Ghost of
    /// Yotei's light-list walk: `s_and_b64 s6, exec, s24`, the input `v_cndmask v13, -1, v11,
    /// s6`) is a whole-wave reduction as well; with a mask not made from EXEC, no section.
    #[test]
    fn finds_a_wave_min_over_a_mask_within_exec() {
        let words = [
            0x8786187E, 0x361404FF, 0x000000FF, 0xD553000B, 0x04261708, 0xBEEA287E, 0xD501000D, 0x001A16C1, 0x261A1AFA, 0xFF01110D, 0x261A1AFA, 0xFF01120D, 0x261A1AFA, 0xFF01140D, 0x261A1AFA,
            0xFF01180D, 0xD778100C, 0x0305830D, 0x261A190D, 0xBEFE046A, 0xD7600006, 0x00013F0D, 0xD7600007, 0x00017F0D, 0x83880706, 0x7D8A16F9, 0x06868608, 0xBF810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("s_and_b64"));
        let secs = find(&code, true);
        assert_eq!(secs.len(), 1, "{secs:?}");
        let s = &secs[0];
        assert_eq!((s.op, s.dst, s.input_vgpr, code[s.result].base_name()), (RedOp::MinU, 8, 13, Some("s_min_u32")));
        assert!(partials_dead(&code, s), "{s:?}");
        // s6 a copy of s24 instead (lanes EXEC may have off): refused.
        let mut w2 = words;
        w2[0] = 0xBE86_0418;
        let code2 = crate::decode_program(&w2).unwrap();
        assert_eq!(code2[0].base_name(), Some("s_mov_b64"));
        assert!(find(&code2, true).is_empty());
    }

    /// Assassin's Creed Black Flag's terrain material loop: `s_mov_b64 exec, s26` ends the block
    /// before, and an `s_cbranch_execz` out of the loop stands between it and the widening. The
    /// block is entered from that branch alone, so s26 is still EXEC there; with a jump from
    /// elsewhere to the block, nothing is known of s26.
    #[test]
    fn finds_a_wave_min_after_a_branch_out_of_the_loop() {
        let tail = [
            0x361404FF, 0x000000FF, 0xD553000B, 0x04261708, 0xBEEA281A, 0xD501000D, 0x001A16C1, 0x261A1AFA, 0xFF01110D, 0x261A1AFA, 0xFF01120D, 0x261A1AFA, 0xFF01140D, 0x261A1AFA,
            0xFF01180D, 0xD778100C, 0x0305830D, 0x261A190D, 0xBEFE046A, 0xD7600006, 0x00013F0D, 0xD7600007, 0x00017F0D, 0x83880706, 0x7D8A16F9, 0x06868608, 0xBF810000,
        ];
        // [s_branch / s_nop], s_mov_b64 exec, s26; s_cbranch_execz (to the end); s_and_b64 s6, s26, s24
        let program = |first: u32| {
            let mut w = vec![first, 0xBEFE_041A, 0xBF88_0000 | (tail.len() as u32), 0x8786_181A];
            w.extend(tail);
            crate::decode_program(&w).unwrap()
        };
        let code = program(0xBF80_0000);
        assert_eq!((code[1].base_name(), code[2].base_name(), code[3].base_name()), (Some("s_mov_b64"), Some("s_cbranch_execz"), Some("s_and_b64")));
        let secs = find(&code, true);
        assert_eq!(secs.len(), 1, "{:x?}", refusals(&code, true));
        assert_eq!((secs[0].op, secs[0].dst), (RedOp::MinU, 8));
        assert!(partials_dead(&code, &secs[0]));
        // (s_cbranch_scc1 to the s_and_b64.)
        let code = program(0xBF85_0002);
        assert_eq!(code[0].branch_target(), Some(code[3].pc));
        assert!(find(&code, true).is_empty());
    }

    #[test]
    fn an_exec_alias_before_a_block_entry_is_not_proved_at_its_restore() {
        use crate::asm::{Asm, Src::*};
        let mut a = Asm::new();
        a.sopp("s_cbranch_scc0", 2); // Another predecessor bypasses the copy.
        a.sop1("s_mov_b32", 20, Code(OP_EXEC_LO));
        a.sopp("s_branch", 0); // Target is exactly the next widening.
        a.sop1("s_orn2_saveexec_b32", 60, Code(OP_EXEC_LO));
        a.sop1("s_mov_b32", OP_EXEC_LO, S(60));
        let code = crate::decode_program(&a.words()).unwrap();
        assert!(crate::translate::block_starts(&code).contains(&code[3].pc));
        assert!(!equals_exec(&code, code.len(), 20, false));
    }

    fn minimum_with_gap(gap: impl FnOnce(&mut crate::asm::Asm)) -> Vec<Inst> {
        let mut a = crate::asm::Asm::new();
        gap(&mut a);
        let words: Vec<u32> = MIN32[..3]
            .iter()
            .copied()
            .chain(a.words())
            .chain(MIN32[3..].iter().copied())
            .collect();
        crate::decode_program(&words).unwrap()
    }

    #[test]
    fn wave32_masks_survive_writes_to_the_next_scalar_word() {
        use crate::asm::Src::*;
        let code = minimum_with_gap(|a| {
            a.sop1("s_mov_b32", 31, I(0));
        });
        let found = find(&code, false);
        assert_eq!(found.len(), 1);
        assert!(partials_dead(&code, &found[0]));
        for wide in [false, true] {
            let code = minimum_with_gap(|a| {
                a.sop1(
                    if wide { "s_mov_b64" } else { "s_mov_b32" },
                    if wide { 29 } else { 30 },
                    I(0),
                );
            });
            assert!(
                find(&code, false).is_empty(),
                "a real write to mask word30 must invalidate the proof"
            );
        }
    }

    #[test]
    fn wave64_masks_track_both_words_but_not_the_next_one() {
        use crate::asm::{Asm, Src::*};
        for (written, expected) in [(8, true), (7, false), (6, false)] {
            let mut a = Asm::new();
            a.sop2("s_and_b64", 6, Code(OP_EXEC_LO), S(24));
            a.sop1("s_mov_b32", written, I(0));
            a.sop1("s_orn2_saveexec_b64", OP_VCC_LO, Code(OP_EXEC_LO));
            let code = crate::decode_program(&a.words()).unwrap();
            assert_eq!(
                within_exec(&code, code.len() - 1, 6, true),
                expected,
                "write to s{written}"
            );
        }
    }

    #[test]
    fn a_mask_stays_within_exec_across_a_proved_widen_restore_pair() {
        use crate::asm::Src::*;
        let code = minimum_with_gap(|a| {
            a.sop1("s_orn2_saveexec_b32", 60, Code(OP_EXEC_LO));
            a.sopp("s_nop", 0);
            a.sop1("s_mov_b32", OP_EXEC_LO, S(60));
        });
        let found = find(&code, false);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(partials_dead(&code, &found[0]));
    }

    #[test]
    fn changed_masks_or_saved_exec_and_unmatched_restores_remain_refused() {
        use crate::asm::Src::*;
        for mutation in 0..5 {
            let code = minimum_with_gap(|a| {
                a.sop1("s_orn2_saveexec_b32", 60, Code(OP_EXEC_LO));
                match mutation {
                    0 => {
                        a.sop1("s_mov_b32", 60, I(0));
                    }
                    1 => {
                        a.sop1("s_mov_b32", 30, I(0));
                    }
                    2 => {
                        a.sop1("s_mov_b32", OP_EXEC_LO, I(0));
                    }
                    3 => {
                        a.sopp("s_cbranch_scc1", 0);
                    }
                    _ => {}
                }
                a.sop1(
                    "s_mov_b32",
                    OP_EXEC_LO,
                    S(if mutation == 4 { 61 } else { 60 }),
                );
            });
            assert!(
                find(&code, false).is_empty(),
                "mutation{mutation} must remain unproved"
            );
        }
        let mut words = MIN32;
        words[6] = (words[6] & !0x1ff) | 128; // cndmask identity0 is wrong for unsigned minimum.
        assert!(find(&crate::decode_program(&words).unwrap(), false).is_empty());
    }

    /// `s_andn2_wrexec_b32 s62, s61` writes EXEC as well as s62: the mask made before it may hold
    /// lanes EXEC has lost since.
    #[test]
    fn a_wrexec_after_the_mask_ends_the_proof() {
        use crate::asm::Src::*;
        let code = minimum_with_gap(|a| {
            a.sop1("s_andn2_wrexec_b32", 62, S(61));
        });
        assert!(code.iter().any(|i| i.base_name() == Some("s_andn2_wrexec_b32")));
        assert!(find(&code, false).is_empty());
    }

    #[test]
    fn only_a_whole_word_sdwa_overwrite_kills_a_reduction_partial() {
        use crate::asm::{Asm, Src::*};
        for (dst, unused, dead) in [
            (6, 0, true),
            (6, 2, true),
            (4, 2, false),
            (5, 2, false),
            (0, 2, false),
        ] {
            let mut a = Asm::new();
            a.vop2("v_mul_f32", 79, Code(249), 3);
            let mut words = MIN32[..MIN32.len() - 1].to_vec();
            words.extend(a.words());
            words.push(0x0606_0002 | dst << 8 | unused << 11);
            let mut a = Asm::new();
            a.vop1("v_mov_b32", 80, V(79));
            a.sopp("s_endpgm", 0);
            words.extend(a.words());
            let code = crate::decode_program(&words).unwrap();
            let sections = find(&code, false);
            assert_eq!(sections.len(), 1);
            assert_eq!(
                partials_dead(&code, &sections[0]),
                dead,
                "SDWA dst_sel{dst}, unused{unused}"
            );
        }
    }

    /// The minimum of Black Flag's terrain material loop with its masks spilled: EXEC moved from
    /// s[6:7], both words kept in lanes 25 and 11 of v51 and loaded back, and the input's mask made
    /// after the widening (`s_and_b64 s6, s6, s100`). Refused, its pixels asked lanes 31 and 63 of
    /// the wave for the least layer, got 0 and never ended: rocks left black by the loop watchdog.
    #[test]
    fn finds_a_wave_min_whose_mask_is_made_from_spilled_exec_after_the_widening() {
        use crate::asm::{Asm, Mods, Src::*};
        // From the input `v_cndmask v13, -1, v11, s6` to the minimum in s8.
        let tail = [
            0xD501000D, 0x001A16C1, 0x261A1AFA, 0xFF01110D, 0x261A1AFA, 0xFF01120D, 0x261A1AFA, 0xFF01140D, 0x261A1AFA, 0xFF01180D, 0xD778100C, 0x0305830D, 0x261A190D, 0xBEFE046A,
            0xD7600006, 0x00013F0D, 0xD7600007, 0x00017F0D, 0x83880706, 0xBF810000,
        ];
        let program = |change: u32| {
            let store = |a: &mut Asm, s: u16, lane: u32| a.vop3("v_writelane_b32", 51, &[S(s), I(lane as i32)], Mods::default());
            let load = |a: &mut Asm, s: u16, lane: u32| a.vop3("v_readlane_b32", s, &[V(51), I(lane as i32)], Mods::default());
            let mut a = Asm::new();
            store(&mut a, 7, 25);
            if change == 1 {
                a.sop1("s_mov_b32", 7, S(40)); // EXEC's high word is another than the one stored.
            }
            a.sop1("s_mov_b64", OP_EXEC_LO, S(6));
            store(&mut a, 6, 11);
            match change {
                2 => store(&mut a, 40, 11),                                   // another value in the slot
                3 => a.vop1("v_mov_b32", 51, V(3)),                           // the slots' VGPR reused
                4 => a.vopc("v_cmpx_lg_u32", V(3), 4),                        // fewer lanes on than stored
                _ => {}
            }
            load(&mut a, 6, if change == 5 { 12 } else { 11 });
            load(&mut a, 7, 25);
            a.sop1("s_orn2_saveexec_b64", OP_VCC_LO, Code(OP_EXEC_LO));
            match change {
                6 => a.sop1("s_mov_b64", 6, S(100)),                          // a mask not within EXEC
                7 => a.sop2("s_or_b64", 6, S(6), S(100)),
                8 => a.sop2("s_and_b64", 6, S(100), S(6)),                    // the other way round
                _ => a.sop2("s_and_b64", 6, S(6), S(100)),
            }
            let mut w = a.words();
            w.extend(tail);
            crate::decode_program(&w).unwrap()
        };
        for (change, ok) in [(0, true), (1, false), (2, false), (3, false), (4, false), (5, false), (6, false), (7, false), (8, true)] {
            let code = program(change);
            let secs = find(&code, true);
            assert_eq!(secs.len(), ok as usize, "change {change}: {:x?}", refusals(&code, true));
            if ok {
                assert_eq!((secs[0].op, secs[0].dst, secs[0].input_vgpr), (RedOp::MinU, 8, 13));
                assert!(partials_dead(&code, &secs[0]));
            }
        }
    }

    /// A swap reads and writes both its registers, whichever is asked for, and a spill slot in its
    /// source does not outlive it.
    #[test]
    fn a_swap_reads_and_writes_both_registers() {
        use crate::asm::{Asm, Mods, Src::*};
        let program = |swap: bool| {
            let mut a = Asm::new();
            a.vop3("v_writelane_b32", 51, &[S(6), I(11)], Mods::default());
            if swap {
                a.vop1("v_swap_b32", 3, V(51));
            }
            a.vop3("v_readlane_b32", 6, &[V(51), I(11)], Mods::default());
            a.sopp("s_endpgm", 0);
            crate::decode_program(&a.words()).unwrap()
        };
        let (kept, swapped) = (program(false), program(true));
        let i = &swapped[1];
        for v in [3, 51] {
            assert_eq!((reads_vgpr(i, v), writes_vgpr(i, v), vgpr_rw(i, v)), (true, true, (true, true)), "v{v}");
            assert!(crate::translate::may_write_vgpr(i, v), "v{v}");
        }
        assert!(!reads_vgpr(i, 4) && !writes_vgpr(i, 4) && !writes_vgpr(i, 50) && !crate::translate::may_write_vgpr(i, 50));
        assert_eq!((slot_reads(&kept).len(), slot_reads(&swapped).len()), (1, 0));
    }

    /// A register chosen by M0 may be any: a spill slot does not outlive such a write, no register is
    /// surely replaced by it, and such a read may be of any.
    #[test]
    fn a_register_chosen_by_m0_may_be_any() {
        use crate::asm::{Asm, Mods, Src::*};
        for (name, writes, reads) in [("v_movreld_b32", true, false), ("v_movrels_b32", false, true), ("v_movrelsd_b32", true, true), ("v_movrelsd_2_b32", true, true), ("v_swaprel_b32", true, true)] {
            let mut a = Asm::new();
            a.vop3("v_writelane_b32", 51, &[S(6), I(11)], Mods::default());
            a.vop1(name, 8, V(2));
            a.vop3("v_readlane_b32", 6, &[V(51), I(11)], Mods::default());
            a.sopp("s_endpgm", 0);
            let code = crate::decode_program(&a.words()).unwrap();
            let i = &code[1];
            assert_eq!((writes_vgpr(i, 51), crate::translate::may_write_vgpr(i, 51), reads_vgpr(i, 51)), (writes, writes, reads), "{name}");
            assert_eq!(slot_reads(&code).len(), !writes as usize, "{name}");
            assert!(!writes || !vgpr_written(i, 8), "{name}: v8 is perhaps not the one written");
            assert_eq!([2, 8, 51].map(|v| vgpr_named(i, v)), [true, true, false], "{name}");
        }
    }

    /// A swap writes BOTH vector registers. Its source can hold EXEC's spill slots.
    #[test]
    fn a_swap_over_the_spilled_mask_leaves_it_unknown() {
        use crate::asm::{Asm, Mods, Src::*};
        let tail = [
            0xD501000D, 0x001A16C1, 0x261A1AFA, 0xFF01110D, 0x261A1AFA, 0xFF01120D,
            0x261A1AFA, 0xFF01140D, 0x261A1AFA, 0xFF01180D, 0xD778100C, 0x0305830D,
            0x261A190D, 0xBEFE046A, 0xD7600006, 0x00013F0D, 0xD7600007, 0x00017F0D,
            0x83880706, 0xBF810000,
        ];
        let program = |change: u32| {
            let mut a = Asm::new();
            a.vop3("v_writelane_b32", 51, &[S(7), I(25)], Mods::default());
            a.sop1("s_mov_b64", OP_EXEC_LO, S(6));
            a.vop3("v_writelane_b32", 51, &[S(6), I(11)], Mods::default());
            match change {
                1 => a.vop3("v_writelane_b32", 51, &[S(40), I(11)], Mods::default()),
                2 => a.vop1("v_swap_b32", 3, V(51)),
                _ => {}
            }
            a.vop3("v_readlane_b32", 6, &[V(51), I(11)], Mods::default());
            a.vop3("v_readlane_b32", 7, &[V(51), I(25)], Mods::default());
            a.sop1("s_orn2_saveexec_b64", OP_VCC_LO, Code(OP_EXEC_LO));
            a.sop2("s_and_b64", 6, S(6), S(100));
            let mut words = a.words();
            words.extend(tail);
            crate::decode_program(&words).unwrap()
        };
        assert_eq!(find(&program(0), true).len(), 1, "untouched spill control");
        assert!(find(&program(1), true).is_empty(), "second store control");
        let swapped = program(2);
        let sections = find(&swapped, true);
        assert!(sections.is_empty(), "v_swap writes source v51 as well: its spill mask is unknown");
    }

    /// A mask within EXEC before the widening, written anew after it: what it held no longer counts.
    #[test]
    fn a_mask_changed_after_the_widening_is_not_the_one_before_it() {
        use crate::asm::{Asm, Src::*};
        // (MIN32: the widening is its word 3, the mask s30.)
        let program = |f: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            f(&mut a);
            let w: Vec<u32> = MIN32[..4].iter().copied().chain(a.words()).chain(MIN32[4..].iter().copied()).collect();
            crate::decode_program(&w).unwrap()
        };
        assert_eq!(find(&program(&|a| a.sop1("s_mov_b32", 31, I(0))), false).len(), 1);
        assert!(find(&program(&|a| a.sop1("s_mov_b32", 30, S(80))), false).is_empty());
        assert_eq!(find(&program(&|a| a.sop2("s_and_b32", 30, S(30), S(81))), false).len(), 1);
    }

    /// A synthetic bounded list merge. No title bytes or hashes participate in admission.
    pub fn list_walk_words(change: u32) -> Vec<u32> {
        use crate::asm::{Asm, Mods, Src::*};
        let mut a = Asm::new();
        let external_entry = (change == 13).then_some(0);
        if external_entry.is_some() { a.sopp("s_branch", 0); }
        a.vop1("v_mov_b32", 70, I(0));
        a.vop1("v_mov_b32", 71, I(2));
        a.vop1("v_mov_b32", 72, I(0));
        a.vop1("v_mov_b32", 20, I(0));
        a.sop1("s_mov_b32", 8, Code(OP_EXEC_LO));
        a.sop1("s_mov_b32", 10, Code(OP_EXEC_LO));
        a.sop2("s_and_b32", 12, Code(OP_EXEC_LO), S(80));
        let header = a.words().len();
        let mut done_branches = vec![a.words().len()];
        a.sopp("s_cbranch_execz", 0);
        a.vopc("v_cmp_ge_u32", V(70), 71);
        a.sop2("s_andn2_b32", OP_EXEC_LO, Code(OP_EXEC_LO), Code(OP_VCC_LO));
        a.sop2("s_andn2_b32", 10, S(10), Code(OP_VCC_LO));
        done_branches.push(a.words().len());
        a.sopp("s_cbranch_execz", 0);
        a.vop2("v_add_u32", 75, V(70), 72);
        a.mubuf("buffer_load_dword", 76, 75, 64, I(0), 0, false, true);
        a.sop1("s_orn2_saveexec_b32", OP_VCC_LO, Code(OP_EXEC_LO));
        if change == 3 {
            a.vop3("v_cndmask_b32", 79, &[I(-1), V(76), S(12)], Mods::default());
        } else {
            a.vop2("v_cndmask_b32", 79, I(-1), 76);
        }
        let mut words = a.words();
        // Canonical row/half reduction, independently recognised by find().
        words.extend_from_slice(&MIN32[7..21]);
        let mut tail = Asm::new();
        tail.sopc("s_cmp_eq_u32", I(-1), S(74));
        tail.vop3("v_cmp_lg_u32", 32, &[S(74), V(76)], Mods::default());
        tail.sop2("s_cselect_b32", OP_VCC_LO, Code(OP_VCC_LO), I(0));
        tail.sop2("s_andn2_b32", OP_EXEC_LO, Code(OP_EXEC_LO), Code(OP_VCC_LO));
        tail.sop2("s_andn2_b32", 10, S(10), Code(OP_VCC_LO));
        done_branches.push(words.len() + tail.words().len());
        tail.sopp("s_cbranch_execz", 0);
        tail.vop3("v_cndmask_b32", 77, &[I(3), I(4), S(32)], Mods::default());
        tail.vopc("v_cmpx_eq_u32", I(3), 77);
        let to_latch = words.len() + tail.words().len();
        tail.sopp("s_cbranch_execz", 0);
        tail.vop2("v_add_u32", 70, I(if change == 4 { 2 } else { 1 }), 70);
        match change {
            1 => tail.vop1("v_mov_b32", 22, S(74)), // raw minimum reaches vector data
            2 => tail.mubuf("buffer_store_dword", 20, 75, 64, I(0), 0, false, true),
            5 => tail.vop1("v_readfirstlane_b32", 40, V(20)),
            6 => tail.vop1("v_mov_b32", 71, I(3)), // list length changes
            7 => tail.vop1("v_movreld_b32", 1, V(2)),
            9 => { tail.vop1("v_mov_b32", 22, S(40)); tail.sop2("s_add_u32", 40, S(40), I(1)); }
            10 => tail.vop1("v_mov_b32", 22, V(79)), // an unreplaced reduction partial
            11 => tail.vop3("v_cndmask_b32", 22, &[I(0), I(1), S(40)], Mods::default()),
            12 => tail.vop1("v_mov_b32", 22, Code(crate::OP_VCCZ)), // all lanes' predicate, not own bit
            _ => {}
        }
        tail.vop2("v_add_u32", 20, V(20), 76);
        tail.vop1("v_mov_b32", 77, I(4));
        let latch = words.len() + tail.words().len();
        tail.sop1("s_mov_b32", OP_EXEC_LO, S(10));
        tail.vopc("v_cmpx_eq_u32", I(4), 77);
        done_branches.push(words.len() + tail.words().len());
        tail.sopp("s_cbranch_execz", 0);
        tail.vop1("v_mov_b32", 77, I(0));
        let back = words.len() + tail.words().len();
        tail.sopp("s_branch", 0);
        let done = words.len() + tail.words().len();
        tail.sop1("s_mov_b32", OP_EXEC_LO, S(8));
        if change == 8 { tail.vop1("v_mov_b32", 22, S(74)); }
        if change == 14 { tail.mubuf("buffer_store_dword", 20, 75, 64, I(0), 0, false, true); }
        tail.end();
        words.extend(tail.words());
        let patch = |w: &mut Vec<u32>, at: usize, to: usize| w[at] |= ((to as i32 - at as i32 - 1) as i16 as u16) as u32;
        for at in done_branches { patch(&mut words, at, done); }
        patch(&mut words, to_latch, latch);
        patch(&mut words, back, header);
        if let Some(at) = external_entry { patch(&mut words, at, header); }
        words
    }

    /// Four immutable register values, consumed by equality and a sentinel, not a cursor.
    pub fn sentinel_walk_words(wide: bool, change: u32) -> Vec<u32> {
        use crate::asm::{Asm, Mods, Src::*};
        let mut a = Asm::new();
        let mov = if wide { "s_mov_b64" } else { "s_mov_b32" };
        let or = if wide { "s_or_b64" } else { "s_or_b32" };
        a.sop1(mov, 8, Code(OP_EXEC_LO));
        let header = a.words().len();
        for (mask, v) in [(32, 70), (34, 71), (36, 72), (38, 73)] {
            a.vop3("v_cmp_lg_u32", mask, &[I(-1), V(v)], Mods::default());
        }
        a.sop2(or, OP_VCC_LO, S(32), S(34));
        a.sop2(or, OP_VCC_LO, S(36), Code(OP_VCC_LO));
        a.sop2(or, 10, S(38), Code(OP_VCC_LO));
        a.sop1(mov, OP_EXEC_LO, S(10));
        let exit = a.words().len(); a.sopp("s_cbranch_execz", 0);
        a.vop2("v_min_u32", 75, V(70), 71);
        a.vop3("v_min3_u32", 76, &[V(72), V(75), V(73)], Mods::default());
        a.sop1(if wide { "s_orn2_saveexec_b64" } else { "s_orn2_saveexec_b32" }, OP_VCC_LO, S(10));
        a.vop2("v_cndmask_b32", 79, I(-1), 76);
        let mut words = a.words();
        // Four row shifts: assembler-independent DPP controls, no title bytes.
        words.extend_from_slice(&MIN32[7..15]);
        let mut t = Asm::new();
        t.vop3("v_permlanex16_b32", 78, &[V(79), I(-1), I(-1)], Mods { opsel: 2, ..Mods::default() });
        t.vop2("v_min_u32", 79, V(79), 78);
        t.sop1(mov, OP_EXEC_LO, Code(OP_VCC_LO));
        t.vop3("v_readlane_b32", 74, &[V(79), I(31)], Mods::default());
        if wide {
            t.vop3("v_readlane_b32", 77, &[V(79), I(63)], Mods::default());
            t.sop2("s_min_u32", 74, S(74), S(77));
        }
        t.vopc("v_cmpx_eq_u32", S(74), 76);
        let skip = words.len() + t.words().len(); t.sopp("s_cbranch_execz", 0);
        if change == 15 { t.vop1("v_mov_b32", 81, Code(OP_VCC_LO)); }
        for (mask, v) in [(32, 70), (34, 71), (36, 72), (38, 73)] {
            let mask = if change == 14 && v == 73 { OP_VCC_LO } else { mask };
            t.vop3("v_cmp_eq_u32", mask, &[S(74), V(v)], Mods::default());
        }
        for (mask, v) in [(32, 70), (34, 71), (36, 72), (38, 73)] {
            if change == 7 && v == 73 { continue; }
            let mask = if change == 8 && v == 73 { 32 } else if change == 14 && v == 73 { OP_VCC_LO } else { mask };
            t.vop3("v_cndmask_b32", v, &[V(v), I(if change == 1 && v == 73 { -2 } else { -1 }), S(mask)], Mods::default());
        }
        t.vop3("v_mul_lo_u32", 80, &[I(7), V(80)], Mods::default());
        t.vop2("v_add_u32", 80, V(76), 80);
        match change {
            2 => t.vop1("v_mov_b32", 81, S(74)),
            3 => t.mubuf("buffer_store_dword",80,0,64,I(0),0,false,true),
            4 => t.vop1("v_readfirstlane_b32",40,V(80)),
            5 => t.vop1("v_movreld_b32",1,V(2)),
            6 => t.sop1(mov,10,I(0)),
            9 => t.vop1("v_mov_b32",73,I(2)),
            10 => t.vop1("v_mov_b32",81,S(32)),
            11 => {t.vop1("v_mov_b32",81,S(44));t.sop2("s_add_u32",44,S(44),I(1));},
            _ => {}
        }
        let latch = words.len() + t.words().len();
        t.sop1(mov, OP_EXEC_LO, S(10));
        let back = words.len() + t.words().len(); t.sopp("s_branch", 0);
        let done = words.len() + t.words().len();
        t.sop1(mov, OP_EXEC_LO, S(8));
        if change == 12 {t.vop1("v_mov_b32",81,S(74));}
        if change == 13 {t.mubuf("buffer_store_dword",80,0,64,I(0),0,false,true);}
        t.end(); words.extend(t.words());
        if change == 14 {
            let code = crate::decode_program(&words).unwrap();
            let add = code.iter().rfind(|i| i.base_name() == Some("v_add_u32")).unwrap();
            let mut sdwa = Asm::new(); sdwa.vop2("v_cndmask_b32", 80, Code(249), 81);
            let at = add.pc as usize / 4;
            // Replace this 1-word add by a 2-word SDWA form; patch all relative branches below.
            words.splice(at..at + add.len as usize, sdwa.words().into_iter().chain([0x0686_066a]));
            // This mutation is handled by the caller below, before branch targets are decoded.
            let delta = 2usize - add.len as usize;
            for (at, to) in [(exit, done + delta), (skip, latch + delta), (back + delta, header)] {
                words[at] |= ((to as i32 - at as i32 - 1) as i16 as u16) as u32;
            }
            return words;
        }
        for (at, to) in [(exit, done), (skip, latch), (back, header)] {
            words[at] |= ((to as i32 - at as i32 - 1) as i16 as u16) as u32;
        }
        words
    }

    #[test]
    fn a_sentinel_walk_proof_requires_consuming_all_four_values() {
        for wide in [false, true] {
            for change in 0..=15 {
                let code = crate::decode_program(&sentinel_walk_words(wide, change)).unwrap();
                let secs = find(&code, wide);
                assert_eq!(secs.len(), 1, "fixture {wide}/{change}: {secs:?}");
                assert!(partials_dead(&code, &secs[0]), "fixture {wide}/{change}");
                assert_eq!(minimum_walks_list(&code, &secs[0]), change == 0, "fixture {wide}/{change}");
            }
        }
    }

    /// Independent execution of the original wave schedule, then each lane alone, for the
    /// same decoded shader. Empty slots, duplicate/unsorted IDs and partial waves are included.
    #[test]
    fn sentinel_walk_wave_schedule_equals_each_lanes_order() {
        use crate::asm::{Asm, Src::*};
        struct Memory(Vec<u8>);
        impl crate::emu::Env for Memory {
            fn read(&mut self, a: u64, out: &mut [u8]) -> bool {
                let at = a.checked_sub(0x1000).expect("input address") as usize;
                out.copy_from_slice(self.0.get(at..at + out.len()).expect("input bounds")); true
            }
            fn write(&mut self, _: u64, _: &[u8]) { panic!("private walk wrote memory") }
            fn texel(&mut self, _: &[u32;8], _:u32, _:u32, _:u32, _:u32) -> Option<[u32;4]> { None }
            fn store_texel(&mut self, _: &[u32;8], _:u32, _:u32, _:u32, _:u32, _: [u32;4]) { panic!("image write") }
        }
        fn run(data: &[u32], wide: bool, active: u32, own: Option<u32>) -> Vec<u32> {
            let mut a = Asm::new();
            if let Some(l) = own { a.vop1("v_mov_b32", 0, L(l)); }
            for (s,v) in [(64,0x1000),(65,16<<16),(66,64),(67,(1<<28)|(20<<12)|0xFAC)] { a.sop1("s_mov_b32",s,L(v)); }
            a.mubuf("buffer_load_dwordx4",70,0,64,I(0),0,false,true);
            a.vop1("v_mov_b32",80,I(0));
            let mut words=a.words(); words.extend(sentinel_walk_words(wide,0));
            let code=crate::decode_program(&words).unwrap();
            let sections=find(&code,wide); assert_eq!(sections.len(),1);
            assert!(minimum_walks_list(&code,&sections[0]));
            let mut env=Memory(data.iter().flat_map(|v| v.to_le_bytes()).collect());
            let size=if wide {64} else {32};
            let launch=crate::emu::Launch {wave64:wide,local_size:[size,1,1],rsrc2:0,user:vec![],group:[0;3],
                threads:[if own.is_some(){1}else{active},1,1],lds_bytes:0,code_base:0,float_mode:0xc0,probe:None};
            let result=std::cell::RefCell::new(vec![0;size as usize]);
            let mut group=crate::emu::Group::new(&code,&mut env,launch);
            group.trace=Some(Box::new(|_,_,_,v| result.borrow_mut().copy_from_slice(&v[80][..size as usize])));
            group.run(100_000).unwrap(); drop(group); result.into_inner()
        }
        for wide in [false,true] {
            let lanes=if wide {64}else{32};
            for seed in 0..4 {
                let data:Vec<u32>=(0..64*4).map(|k| if (k+seed)%7==0 || k/4==0 {u32::MAX} else {((k*17+seed)%13) | if seed == 3 { 0x8000_0000 } else { 0 }}).collect();
                for active in [1,17,lanes-1,lanes] {
                    // Accurate whole-wave run first; the one-lane schedule follows it.
                    let full=run(&data,wide,active,None);
                    for lane in 0..active as usize {
                        let mut ids=data[4*lane..4*lane+4].to_vec(); ids.sort_unstable();ids.dedup();ids.retain(|&v|v!=u32::MAX);
                        let expected=ids.into_iter().fold(0u32,|a,v| a.wrapping_mul(7).wrapping_add(v));
                        assert_eq!(full[lane],expected,"wave{lanes} seed{seed} lane{lane}");
                        assert_eq!(run(&data,wide,active,Some(lane as u32))[0],expected,"own lane{lane}");
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "local binary in DS_SENTINEL_CODE; no title bytes in the repository"]
    fn sentinel_walk_real_program_admission() {
        let path=std::env::var_os("DS_SENTINEL_CODE").expect("local code");
        let bytes=std::fs::read(path).unwrap();
        let words:Vec<_>=bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
        let code=crate::decode_program(&words).unwrap();
        let sections = find(&code,true);
        assert!(sections.first().is_some_and(|sec| minimum_walks_list(&code, sec)), "the supplied loop's first reduction must be proved");
        let mut proven=0;
        for sec in sections {
            let admitted=minimum_walks_list(&code,&sec);
            eprintln!("SENTINEL result={:#x} dead={} admitted={admitted}",code[sec.result].pc,partials_dead(&code,&sec));
            proven+=usize::from(admitted);
        }
        assert!(proven>0,"the actual sentinel loop must be proved");
    }

    #[test]
    fn a_list_walk_proof_takes_only_the_bounded_local_walk() {
        for change in 0..=14 {
            let code = crate::decode_program(&list_walk_words(change)).unwrap();
            let secs = find(&code, false);
            assert!(secs.len() <= 1, "fixture {change}");
            assert_eq!(secs.first().is_some_and(|s| minimum_walks_list(&code, s)), change == 0, "fixture {change}");
            if change == 0 {
                assert!(partials_dead(&code, &secs[0]));
                let mut other = secs[0].clone();
                other.op = RedOp::Or;
                assert!(!minimum_walks_list(&code, &other));
            }
        }
        let bare = crate::decode_program(&MIN32).unwrap();
        assert!(!minimum_walks_list(&bare, &find(&bare, false)[0]));
    }

    /// Independent interpreter: a real wave's scheduling versus one console lane at a time.
    /// Empty, duplicate, unsorted and sentinel-terminated immutable lists share this program.
    #[test]
    fn list_walk_is_identical_when_other_lanes_only_change_the_schedule() {
        use crate::asm::{Asm, Src::*};
        struct Lists(Vec<u8>);
        impl crate::emu::Env for Lists {
            fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
                let at = addr.checked_sub(0x1000).and_then(|a| usize::try_from(a).ok()).expect("list address");
                let data = self.0.get(at..at + out.len()).expect("list read must be mapped");
                out.copy_from_slice(data); true
            }
            fn write(&mut self, _: u64, _: &[u8]) { panic!("private walk must not write memory") }
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> { None }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) { panic!("no image writes") }
        }
        fn run(data: &[u32], lane: Option<u32>) -> [u32; 32] {
            let mut seed = Asm::new();
            if let Some(l) = lane { seed.vop1("v_mov_b32", 0, L(l)); }
            seed.vop1("v_mov_b32", 70, I(0));
            seed.vop2("v_and_b32", 71, I(3), 0);
            seed.vop2("v_lshlrev_b32", 72, I(2), 0);
            seed.vop1("v_mov_b32", 20, I(0));
            for (reg, value) in [(64, 0x1000), (65, 4 << 16), (66, 128), (67, (1 << 28) | (20 << 12) | 0xFAC)] {
                seed.sop1("s_mov_b32", reg, L(value));
            }
            // Replace only the fixture's initial inputs. All internal branches are relative.
            let mut words = seed.words();
            words.extend_from_slice(&list_walk_words(0)[4..]);
            let code = crate::decode_program(&words).unwrap();
            let sections = find(&code, false);
            assert_eq!(sections.len(), 1);
            assert!(minimum_walks_list(&code, &sections[0]));
            let mut memory = Lists(data.iter().flat_map(|v| v.to_le_bytes()).collect());
            let launch = crate::emu::Launch { wave64: false, local_size: [32, 1, 1], rsrc2: 0,
                user: vec![], group: [0; 3], threads: [if lane.is_some() {1} else {32}, 1, 1],
                lds_bytes: 0, code_base: 0, float_mode: 0xc0, probe: None };
            let result = std::cell::Cell::new([0; 32]);
            let mut group = crate::emu::Group::new(&code, &mut memory, launch);
            group.trace = Some(Box::new(|_, _, _, v| result.set(v[20][..32].try_into().unwrap())));
            group.run(100_000).unwrap();
            drop(group);
            result.get()
        }
        for seed in 0u32..8 {
            let data: Vec<_> = (0u32..128).map(|k| if (k + seed) % 13 == 0 { u32::MAX }
                else { k.wrapping_mul(17).wrapping_add(seed) % 11 }).collect();
            let wave = run(&data, None);
            for lane in 0..32 {
                let end = lane * 4 + (lane & 3);
                let expected: u32 = data[lane * 4..end].iter().copied().take_while(|&v| v != u32::MAX).sum();
                assert_eq!(wave[lane], expected, "seed {seed}, lane {lane}");
                assert_eq!(run(&data, Some(lane as u32))[0], expected, "single lane {lane}");
            }
        }
    }

    #[test]
    #[ignore = "needs DS_LIST_PROOF_CODES pointing to local code binaries; no title data in repo"]
    fn list_walk_proof_real_programs() {
        let root = std::path::PathBuf::from(std::env::var_os("DS_LIST_PROOF_CODES").unwrap_or_else(|| "/target/list-proof-codes".into()));
        for f in std::fs::read_dir(root).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|s| s == "bin")) {
            let data = std::fs::read(f.path()).unwrap();
            let words: Vec<_> = data.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let code = crate::decode_program(&words).unwrap();
            for wide in [false, true] {
                for sec in find(&code, wide) {
                    eprintln!("LIST_PROOF {:?} wave{} result={:#x} op={:?} dead={} proof={}", f.file_name(), if wide {64} else {32}, code[sec.result].pc, sec.op, partials_dead(&code, &sec), minimum_walks_list(&code, &sec));
                }
            }
        }
    }

    /// A wave32 light-list walk's minimum: EXEC put back from s73, the mask `s_and_b32 s30, s73,
    /// s80` within it, `s_orn2_saveexec_b32`, the input `v_cndmask v79, -1, v76, s30`.
    pub const MIN32: [u32; 23] = [
        0xBEFE_0349, 0x871E_5049, 0x7E9A_0284, 0xBEEA_4049, 0xBF8C_3F70, 0xD501_004F, 0x007A_98C1,
        0x269E_9EFA, 0xFF01_114F, 0x269E_9EFA, 0xFF01_124F, 0x269E_9EFA, 0xFF01_144F, 0x269E_9EFA,
        0xFF01_184F, 0xBEFE_036A, 0xD760_001E, 0x0001_1F4F, 0xD760_001F, 0x0001_3F4F, 0x83CA_1F1E,
        0x901E_884A, 0xBF81_0000,
    ];
    #[test]
    fn finds_a_wave32_min() {
        let code = crate::decode_program(&MIN32).unwrap();
        let secs = find(&code, false);
        assert_eq!(secs.len(), 1, "{secs:?}");
        let s = &secs[0];
        assert_eq!((s.op, s.dst, s.input_vgpr, code[s.result].base_name()), (RedOp::MinU, 74, 79, Some("s_min_u32")));
        assert!(partials_dead(&code, s), "{s:?}");
        // (No widening of a wave of 64: EXEC_LO is half its mask.)
        assert!(find(&code, true).is_empty());
        // EXEC from another register than the mask's s73: the mask may hold lanes EXEC has off.
        let mut w2 = MIN32;
        assert_eq!(w2[0], 0xBEFE_0349);
        w2[0] = 0xBEFE_034A;
        assert!(find(&crate::decode_program(&w2).unwrap(), false).is_empty());
    }
}

#[cfg(test)]
mod slot_tests {
    /// A v_readlane of a constant lane reads a spill slot where the last write to the VGPR is
    /// that lane's v_writelane; after a vector write reuses the VGPR it reads a lane's value.
    #[test]
    fn slot_reads_follow_the_last_write() {
        let words = [
            0x7E34_0280, // v_mov_b32 v26, 0
            0xD761_001A, 0x0001_1A00, // v_writelane_b32 v26, s0, 13
            0xD760_0001, 0x0001_1B1A, // v_readlane_b32 s1, v26, 13: the slot
            0xD760_0002, 0x0001_1B1A, // v_readlane_b32 s2, v26, 13: the slot
            0x7E34_0301, // v_mov_b32 v26, v1
            0xD760_0003, 0x0001_1B1A, // v_readlane_b32 s3, v26, 13: lane 13's value
            0xBF81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        for s in super::find(&code, true) {
            println!("section {:#x}..{:#x} live at {:x?} ({:?} {:?})", code[s.widen].pc, code[s.result].pc, super::partials_live_at(&code, &s), s.vgprs, s.sgprs);
        }
        let reads = super::slot_reads(&code);
        let pcs: Vec<u32> = code.iter().filter(|i| i.base_name() == Some("v_readlane_b32")).map(|i| i.pc).collect();
        assert_eq!(pcs.iter().map(|pc| reads.contains(pc)).collect::<Vec<_>>(), [true, true, false]);
    }
}

#[cfg(test)]
mod probe {
    /// (Diagnosis: `WAVERED_BIN=<program.bin> WAVERED_VGPR=<n>`, the instructions that keep VGPR
    /// n from being a spill slot.)
    #[test]
    #[ignore]
    fn spill_killers() {
        let (Ok(f), Ok(v)) = (std::env::var("WAVERED_BIN"), std::env::var("WAVERED_VGPR")) else { return };
        let v: u16 = v.parse().unwrap();
        let b = std::fs::read(f).unwrap();
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let code = crate::decode_program(&w).unwrap();
        for i in code.iter().filter(|i| i.const_lane_op().is_none() && super::touches_vgpr(i, v)) {
            println!("{:#x}: {}", i.pc, crate::disasm(i));
        }
        for s in super::find(&code, true) {
            println!("section {:#x}..{:#x} live at {:x?} ({:?} {:?})", code[s.widen].pc, code[s.result].pc, super::partials_live_at(&code, &s), s.vgprs, s.sgprs);
        }
        let reads = super::slot_reads(&code);
        for i in code.iter().filter(|i| i.const_lane_op().is_some_and(|(w, x, _)| !w && x == v)) {
            println!("{:#x}: slot read {}", i.pc, reads.contains(&i.pc));
        }
    }
}

#[cfg(test)]
mod probe_all {
    /// (Diagnosis: `WAVERED_DIR=<dir of program .bin>`: each section's live partial values.)
    #[test]
    #[ignore]
    fn live_partials() {
        let Ok(dir) = std::env::var("WAVERED_DIR") else { return };
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let b = std::fs::read(e.path()).unwrap();
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(code) = crate::decode_program(&w) else { continue };
            for s in super::find(&code, true) {
                if std::env::var_os("WAVERED_RESULTS").is_some() {
                    let n = 6.min(code.len() - s.result - 1);
                    let after: Vec<String> = code[s.result + 1..s.result + 1 + n].iter().map(|i| i.base_name().unwrap_or("?").to_string()).collect();
                    println!("result {} then {}", code[s.result].base_name().unwrap_or("?"), after.join(" "));
                    continue;
                }
                if let Some(pc) = super::partials_live_at(&code, &s) {
                    let d = code.iter().find(|i| i.pc == pc).map(crate::disasm).unwrap_or_default();
                    println!("{} {:#x}: {}", e.path().file_stem().unwrap().to_string_lossy(), pc, d);
                }
            }
        }
    }
}
