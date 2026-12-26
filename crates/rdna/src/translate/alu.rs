//! Scalar and vector ALU semantics, keyed by gfx10 instruction names.

use super::{e, ok, Stage, R, T};
use crate::{bits, Enc, Ext, Inst, OP_EXEC_HI, OP_EXEC_LO, OP_VCC_LO};
use rspirv::spirv::{self, GlslStd450Op as GLOp, Word};

// ---------------------------------------------------------------------------
// Shared helpers

/// 64-bit scalar operand: SGPR pair or a constant.
fn s64(tr: &mut T, ins: &Inst, op: u16) -> R<(Word, Word)> {
    if op < 128 {
        return Ok((tr.sreg(op as u32)?, tr.sreg(op as u32 + 1)?));
    }
    // src_shared_base, src_private_base: the aperture's base in the upper half.
    if let 235 | 237 = op {
        return Ok((tr.u(0), tr.u(if op == 235 { super::SHARED_BASE } else { super::PRIVATE_BASE })));
    }
    let lo = tr.operand(ins, op)?;
    // Inline integer constants are sign-extended; literals and float constants zero-extended.
    let hi = if (193..=208).contains(&op) { tr.u(0xFFFF_FFFF) } else { tr.u(0) };
    Ok((lo, hi))
}

fn set_s64(tr: &mut T, d: u16, lo: Word, hi: Word) -> R<()> {
    tr.set_sreg(d as u32, lo)?;
    tr.set_sreg(d as u32 + 1, hi)
}

fn to64(tr: &mut T, lo: Word, hi: Word) -> R<Word> {
    let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    e(tr.b.bitcast(tr.t.u64, None, v))
}

fn from64(tr: &mut T, v: Word) -> R<(Word, Word)> {
    let p = e(tr.b.bitcast(tr.t.v2u, None, v))?;
    Ok((e(tr.b.composite_extract(tr.t.u32, None, p, [0]))?, e(tr.b.composite_extract(tr.t.u32, None, p, [1]))?))
}

fn nonzero(tr: &mut T, v: Word) -> R<Word> {
    let z = tr.u(0);
    e(tr.b.i_not_equal(tr.t.bool_, None, v, z))
}

fn nonzero64(tr: &mut T, lo: Word, hi: Word) -> R<Word> {
    let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
    nonzero(tr, o)
}

/// The f32 `x`'s bits without the sign, and the exponent field all ones, for the bit tests below.
fn abs_bits(tr: &mut T, x: Word) -> R<(Word, Word)> {
    let bits = tr.to_u(x)?;
    let m = tr.u(0x7fff_ffff);
    let abs = e(tr.b.bitwise_and(tr.t.u32, None, bits, m))?;
    Ok((abs, tr.u(0x7f80_0000)))
}

/// Whether the f32 `x` is a NaN (exponent all ones, fraction nonzero), read from its bits: a
/// driver free to assume no NaNs (a module without `SignedZeroInfNanPreserve`, the RTX 40
/// series and older here) may fold `OpIsNan` to false, never an integer test.
pub(crate) fn nan_bits(tr: &mut T, x: Word) -> R<Word> {
    let (abs, inf) = abs_bits(tr, x)?;
    e(tr.b.u_greater_than(tr.t.bool_, None, abs, inf))
}

/// Whether the f32 `x` is a NaN or an infinity (exponent all ones), from its bits as `nan_bits`.
pub(crate) fn nonfinite_bits(tr: &mut T, x: Word) -> R<Word> {
    let (abs, inf) = abs_bits(tr, x)?;
    e(tr.b.u_greater_than_equal(tr.t.bool_, None, abs, inf))
}

/// Whole-quad mode: each 4-bit group becomes 0xF if any bit is set.
fn wqm32(tr: &mut T, v: Word) -> R<Word> {
    let mut acc = tr.u(0);
    for q in 0..8 {
        let m = tr.u(0xF << (q * 4));
        let g = e(tr.b.bitwise_and(tr.t.u32, None, v, m))?;
        let nz = nonzero(tr, g)?;
        let z = tr.u(0);
        let sel = e(tr.b.select(tr.t.u32, None, nz, m, z))?;
        acc = e(tr.b.bitwise_or(tr.t.u32, None, acc, sel))?;
    }
    Ok(acc)
}

/// Quad mask: bit i set if any bit of 4-bit group i is set (8 groups per dword).
fn quadmask32(tr: &mut T, v: Word) -> R<Word> {
    let mut acc = tr.u(0);
    for q in 0..8 {
        let m = tr.u(0xF << (q * 4));
        let g = e(tr.b.bitwise_and(tr.t.u32, None, v, m))?;
        let nz = nonzero(tr, g)?;
        let bit = tr.u(1 << q);
        let z = tr.u(0);
        let sel = e(tr.b.select(tr.t.u32, None, nz, bit, z))?;
        acc = e(tr.b.bitwise_or(tr.t.u32, None, acc, sel))?;
    }
    Ok(acc)
}

/// Integer compare by mnemonic ("eq", "lg"/"ne", "gt", "ge", "lt", "le", "f", "t"/"tru").
fn int_cmp(tr: &mut T, a: Word, b: Word, cmp: &str, signed: bool) -> R<Option<Word>> {
    let bt = tr.t.bool_;
    Ok(Some(match (cmp, signed) {
        ("eq", _) => e(tr.b.i_equal(bt, None, a, b))?,
        ("lg" | "ne", _) => e(tr.b.i_not_equal(bt, None, a, b))?,
        ("gt", true) => e(tr.b.s_greater_than(bt, None, a, b))?,
        ("ge", true) => e(tr.b.s_greater_than_equal(bt, None, a, b))?,
        ("lt", true) => e(tr.b.s_less_than(bt, None, a, b))?,
        ("le", true) => e(tr.b.s_less_than_equal(bt, None, a, b))?,
        ("gt", false) => e(tr.b.u_greater_than(bt, None, a, b))?,
        ("ge", false) => e(tr.b.u_greater_than_equal(bt, None, a, b))?,
        ("lt", false) => e(tr.b.u_less_than(bt, None, a, b))?,
        ("le", false) => e(tr.b.u_less_than_equal(bt, None, a, b))?,
        ("f", _) => tr.bool_c(false),
        ("t" | "tru", _) => tr.bool_c(true),
        _ => return Ok(None),
    }))
}

/// Signed overflow of r = a + b.
fn add_overflow(tr: &mut T, a: Word, b: Word, r: Word) -> R<Word> {
    let u = tr.t.u32;
    let x1 = e(tr.b.bitwise_xor(u, None, a, r))?;
    let x2 = e(tr.b.bitwise_xor(u, None, b, r))?;
    let m = e(tr.b.bitwise_and(u, None, x1, x2))?;
    let s = tr.u(31);
    let top = e(tr.b.shift_right_logical(u, None, m, s))?;
    nonzero(tr, top)
}

/// Signed overflow of r = a - b.
fn sub_overflow(tr: &mut T, a: Word, b: Word, r: Word) -> R<Word> {
    let u = tr.t.u32;
    let x1 = e(tr.b.bitwise_xor(u, None, a, b))?;
    let x2 = e(tr.b.bitwise_xor(u, None, a, r))?;
    let m = e(tr.b.bitwise_and(u, None, x1, x2))?;
    let s = tr.u(31);
    let top = e(tr.b.shift_right_logical(u, None, m, s))?;
    nonzero(tr, top)
}

fn mul_hi(tr: &mut T, a: Word, b: Word, signed: bool) -> R<Word> {
    let u = tr.t.u32;
    if signed {
        let i = tr.t.i32;
        let st = tr.b.type_struct([i, i]);
        let (ai, bi) = (tr.to_i(a)?, tr.to_i(b)?);
        let r = e(tr.b.s_mul_extended(st, None, ai, bi))?;
        let hi = e(tr.b.composite_extract(i, None, r, [1]))?;
        tr.to_u(hi)
    } else {
        let st = tr.b.type_struct([u, u]);
        let r = e(tr.b.u_mul_extended(st, None, a, b))?;
        e(tr.b.composite_extract(u, None, r, [1]))
    }
}

/// ((1 << size) - 1) << offset, both masked to 5 bits.
fn bfm32(tr: &mut T, size: Word, offset: Word) -> R<Word> {
    let u = tr.t.u32;
    let k31 = tr.u(31);
    let one = tr.u(1);
    let sa = e(tr.b.bitwise_and(u, None, size, k31))?;
    let sb = e(tr.b.bitwise_and(u, None, offset, k31))?;
    let m = e(tr.b.shift_left_logical(u, None, one, sa))?;
    let m = e(tr.b.i_sub(u, None, m, one))?;
    e(tr.b.shift_left_logical(u, None, m, sb))
}

/// Bit-field extract with a 32-bit width that may be 32 or more (whole value).
fn bfe(tr: &mut T, v: Word, off: Word, width: Word, signed: bool) -> R<Word> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    // OpBitField*Extract is undefined when offset + count > 32: clamp count.
    let k32 = tr.u(32);
    let room = e(tr.b.i_sub(u, None, k32, off))?;
    let w = tr.glsl2(u, GLOp::UMin, width, room)?;
    let r = if signed { e(tr.b.bit_field_s_extract(u, None, v, off, w))? } else { e(tr.b.bit_field_u_extract(u, None, v, off, w))? };
    let z = tr.u(0);
    let wz = e(tr.b.i_equal(bt, None, width, z))?;
    e(tr.b.select(u, None, wz, z, r))
}

// ---------------------------------------------------------------------------
// Scalar

pub fn scalar(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    match ins.enc {
        Enc::Sopp => sopp(tr, ins, name),
        Enc::Sopk => sopk(tr, ins, name),
        Enc::Sopc => sopc(tr, ins, name),
        Enc::Sop1 => sop1(tr, ins, name),
        Enc::Sop2 => sop2(tr, ins, name),
        _ => Ok(()),
    }
}

fn unsupported(tr: &mut T, ins: &Inst) {
    tr.warn(format!("{:#x}: unsupported {}", ins.pc, ins.name().unwrap_or("<unknown>")));
}

/// The VGPR with number `idx` (its low 8 bits) of those in `regs` (ascending, alike above `bit`,
/// not empty): a tree of selects on the index's bits, from `bit` down. Another number gives one of
/// them: nothing in the program writes that register. Where the index is one value for the
/// subgroup (native waves: M0 as the hardware holds it), the tree's upper levels branch on it:
/// seven scalar branches for the 115 vector selects GTA VI's lighting programs had a read.
fn select_vreg(tr: &mut T, idx: Word, regs: &[u32], bit: u32) -> R<Word> {
    if let [r] = regs {
        return tr.vreg(*r);
    }
    let (low, high) = regs.split_at(regs.partition_point(|r| r >> bit & 1 == 0));
    match (low, high) {
        (some, []) | ([], some) => select_vreg(tr, idx, some, bit - 1),
        _ if tr.native_wave && regs.len() > 4 => {
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let (m, z) = (tr.u(1 << bit), tr.u(0));
            let x = e(tr.b.bitwise_and(u, None, idx, m))?;
            let set = e(tr.b.i_not_equal(bt, None, x, z))?;
            let (then, other, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::DONT_FLATTEN))?;
            ok(tr.b.branch_conditional(set, then, other, []))?;
            let mut ways = Vec::new();
            for (label, side) in [(then, high), (other, low)] {
                e(tr.b.begin_block(Some(label)))?;
                let v = select_vreg(tr, idx, side, bit - 1)?;
                ways.push((v, tr.current_label()?));
                ok(tr.b.branch(merge))?;
            }
            e(tr.b.begin_block(Some(merge)))?;
            e(tr.b.phi(u, None, ways))
        }
        _ => {
            let a = if bit == 0 { tr.vreg(low[0])? } else { select_vreg(tr, idx, low, bit - 1)? };
            let b = if bit == 0 { tr.vreg(high[0])? } else { select_vreg(tr, idx, high, bit - 1)? };
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let m = tr.u(1 << bit);
            let z = tr.u(0);
            let x = e(tr.b.bitwise_and(u, None, idx, m))?;
            let set = e(tr.b.i_not_equal(bt, None, x, z))?;
            e(tr.b.select(u, None, set, b, a))
        }
    }
}

/// A relative read over register variables (`relative_form`): register `idx` (0..255) among those
/// below `tr.rel_top`, else the tail array's entry.
fn rel_read(tr: &mut T, tail: Word, idx: Word) -> R<Word> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let top = tr.rel_top;
    let regs: Vec<u32> = (0..top).collect();
    let kt = tr.u(top);
    let inside = e(tr.b.u_less_than(bt, None, idx, kt))?;
    let pt = tr.t.fn_u32;
    if crate::translate::relative_form() == 1 {
        let p = e(tr.b.access_chain(pt, None, tail, [idx]))?;
        let past = e(tr.b.load(u, None, p, None, []))?;
        let named = rel_pick(tr, idx, &regs)?;
        return e(tr.b.select(u, None, inside, named, past));
    }
    // (Form 2: branches; the tail only where the index is past the named registers.)
    let (named_l, past_l, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::DONT_FLATTEN))?;
    ok(tr.b.branch_conditional(inside, named_l, past_l, []))?;
    e(tr.b.begin_block(Some(named_l)))?;
    let bit = 31 - top.saturating_sub(1).max(1).leading_zeros();
    let a = rel_tree_read(tr, idx, &regs, bit)?;
    let la = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(past_l)))?;
    let p = e(tr.b.access_chain(pt, None, tail, [idx]))?;
    let b = e(tr.b.load(u, None, p, None, []))?;
    let lb = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    e(tr.b.phi(u, None, [(a, la), (b, lb)]))
}

/// Register `idx` among `regs` by compare and select (the last one where none matches).
fn rel_pick(tr: &mut T, idx: Word, regs: &[u32]) -> R<Word> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let mut acc = tr.vreg(*regs.last().ok_or("relative read without registers")?)?;
    for &r in regs[..regs.len() - 1].iter().rev() {
        let x = tr.vreg(r)?;
        let k = tr.u(r);
        let hit = e(tr.b.i_equal(bt, None, idx, k))?;
        acc = e(tr.b.select(u, None, hit, x, acc))?;
    }
    Ok(acc)
}

/// Form 2's read: branches on the index's bits from `bit` down until 8 registers or fewer remain.
fn rel_tree_read(tr: &mut T, idx: Word, regs: &[u32], bit: u32) -> R<Word> {
    let (low, high) = regs.split_at(regs.partition_point(|r| r >> bit & 1 == 0));
    match (low, high) {
        _ if regs.len() <= 8 => rel_pick(tr, idx, regs),
        (some, []) | ([], some) => rel_tree_read(tr, idx, some, bit - 1),
        _ => {
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let (m, z) = (tr.u(1 << bit), tr.u(0));
            let x = e(tr.b.bitwise_and(u, None, idx, m))?;
            let set = e(tr.b.i_not_equal(bt, None, x, z))?;
            let (then, other, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::DONT_FLATTEN))?;
            ok(tr.b.branch_conditional(set, then, other, []))?;
            let mut ways = Vec::new();
            for (label, side) in [(then, high), (other, low)] {
                e(tr.b.begin_block(Some(label)))?;
                let v = rel_tree_read(tr, idx, side, bit - 1)?;
                ways.push((v, tr.current_label()?));
                ok(tr.b.branch(merge))?;
            }
            e(tr.b.begin_block(Some(merge)))?;
            e(tr.b.phi(u, None, ways))
        }
    }
}

/// A relative write over register variables (`relative_form`): `val` to register `idx` in the
/// lanes EXEC holds, among the registers below `tr.rel_top`, else to the tail array's entry.
fn rel_write(tr: &mut T, tail: Word, idx: Word, val: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let top = tr.rel_top;
    let regs: Vec<u32> = (0..top).collect();
    let act = tr.active()?;
    let kt = tr.u(top);
    let inside = e(tr.b.u_less_than(bt, None, idx, kt))?;
    let pt = tr.t.fn_u32;
    if crate::translate::relative_form() == 1 {
        rel_put(tr, idx, &regs, val, act)?;
        let past = e(tr.b.logical_not(bt, None, inside))?;
        let go = e(tr.b.logical_and(bt, None, past, act))?;
        let p = e(tr.b.access_chain(pt, None, tail, [idx]))?;
        let old = e(tr.b.load(u, None, p, None, []))?;
        let nv = e(tr.b.select(u, None, go, val, old))?;
        return ok(tr.b.store(p, nv, None, []));
    }
    let (named_l, past_l, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::DONT_FLATTEN))?;
    ok(tr.b.branch_conditional(inside, named_l, past_l, []))?;
    e(tr.b.begin_block(Some(named_l)))?;
    let bit = 31 - top.saturating_sub(1).max(1).leading_zeros();
    rel_tree_write(tr, idx, &regs, bit, val, act)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(past_l)))?;
    let p = e(tr.b.access_chain(pt, None, tail, [idx]))?;
    let old = e(tr.b.load(u, None, p, None, []))?;
    let nv = e(tr.b.select(u, None, act, val, old))?;
    ok(tr.b.store(p, nv, None, []))?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// `val` into the one of `regs` that `idx` names, where `act`: a compare and select per register.
fn rel_put(tr: &mut T, idx: Word, regs: &[u32], val: Word, act: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    for &r in regs {
        let k = tr.u(r);
        let hit = e(tr.b.i_equal(bt, None, idx, k))?;
        let hit = e(tr.b.logical_and(bt, None, hit, act))?;
        let old = tr.vreg(r)?;
        let nv = e(tr.b.select(u, None, hit, val, old))?;
        tr.set_vreg_raw(r, nv)?;
    }
    Ok(())
}

fn rel_tree_write(tr: &mut T, idx: Word, regs: &[u32], bit: u32, val: Word, act: Word) -> R<()> {
    let (low, high) = regs.split_at(regs.partition_point(|r| r >> bit & 1 == 0));
    match (low, high) {
        _ if regs.len() <= 8 => rel_put(tr, idx, regs, val, act),
        (some, []) | ([], some) => rel_tree_write(tr, idx, some, bit - 1, val, act),
        _ => {
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let (m, z) = (tr.u(1 << bit), tr.u(0));
            let x = e(tr.b.bitwise_and(u, None, idx, m))?;
            let set = e(tr.b.i_not_equal(bt, None, x, z))?;
            let (then, other, merge) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::DONT_FLATTEN))?;
            ok(tr.b.branch_conditional(set, then, other, []))?;
            for (label, side) in [(then, high), (other, low)] {
                e(tr.b.begin_block(Some(label)))?;
                rel_tree_write(tr, idx, side, bit - 1, val, act)?;
                ok(tr.b.branch(merge))?;
            }
            e(tr.b.begin_block(Some(merge)))?;
            Ok(())
        }
    }
}

fn sopp(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    // `Spec::ngg_mesh`: GS_ALLOC_REQ (message 9) gives the subgroup's vertex and primitive
    // counts in M0 ([11:0], [22:12]); the mesh stage declares its output from them.
    if name == "s_sendmsg" && ins.simm16() & 0xF == 9 {
        if let Some([_, _, alloc]) = tr.ngg {
            let m0 = tr.sreg(crate::OP_M0 as u32)?;
            return ok(tr.b.store(alloc, m0, None, []));
        }
    }
    match name {
        "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_sendmsg" | "s_sendmsghalt" | "s_sleep" | "s_setprio" | "s_icache_inv" | "s_incperflevel" | "s_decperflevel" | "s_ttracedata" | "s_ttracedata_imm" | "s_waitcnt_depctr" | "s_round_mode" | "s_denorm_mode" | "s_wait_idle" | "s_code_end" | "s_wakeup" => {}
        // (No debugger: `Inst::is_debug_branch`.)
        _ if ins.is_debug_branch() => {}
        "s_barrier" => {
            if tr.spec.stage == Stage::Compute {
                let _wg = tr.u(spirv::Scope::Workgroup as u32);
                let sem = tr.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY | spirv::MemorySemantics::UNIFORM_MEMORY).bits());
                tr.barrier(super::Why::SBarrier, sem)?;
                tr.lds_state = 0;
            }
        }
        // A debugger trap (asserts): no trap handler here, so a no-op; reported once a session.
        "s_trap" => {
            static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SEEN.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tr.warn(format!("{:#x}: s_trap {} treated as a no-op (reported once)", ins.pc, ins.simm16() & 0xFF));
            }
        }
        _ => unsupported(tr, ins),
    }
    Ok(())
}

fn sopk(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let d = ins.sdst() as u32;
    let imm_s = ins.simm16() as i16 as i32 as u32;
    let imm_u = ins.simm16() as u32;
    match name {
        "s_movk_i32" => {
            let v = tr.u(imm_s);
            tr.set_sreg(d, v)?;
        }
        "s_cmovk_i32" => {
            let c = tr.get_scc()?;
            let old = tr.sreg(d)?;
            let v = tr.u(imm_s);
            let r = e(tr.b.select(u, None, c, v, old))?;
            tr.set_sreg(d, r)?;
        }
        n if n.starts_with("s_cmpk_") => {
            let (cmp, ty) = n["s_cmpk_".len()..].rsplit_once('_').unwrap_or(("", ""));
            let signed = ty == "i32";
            let a = tr.sreg(d)?;
            let k = if signed { tr.u(imm_s) } else { tr.u(imm_u) };
            match int_cmp(tr, a, k, cmp, signed)? {
                Some(c) => tr.set_scc(c)?,
                None => unsupported(tr, ins),
            }
        }
        "s_addk_i32" => {
            let a = tr.sreg(d)?;
            let k = tr.u(imm_s);
            let r = e(tr.b.i_add(u, None, a, k))?;
            let ov = add_overflow(tr, a, k, r)?;
            tr.set_scc(ov)?;
            tr.set_sreg(d, r)?;
        }
        "s_mulk_i32" => {
            let a = tr.sreg(d)?;
            let k = tr.u(imm_s);
            let r = e(tr.b.i_mul(u, None, a, k))?;
            tr.set_sreg(d, r)?;
        }
        "s_getreg_b32" => {
            tr.warn(format!("{:#x}: s_getreg_b32 {:#x} returns 0", ins.pc, ins.simm16()));
            let z = tr.u(0);
            tr.set_sreg(d, z)?;
        }
        // Mode/trap registers are not modeled; waits are implicit.
        // The wave waits for its stores to complete: what it writes next (a counter, a queue slot's
        // ready flag) other workgroups see after them. Without it a driver may have the atomic that
        // publishes a work item done before the item itself, and its reader takes an empty one
        // (Unreal's cluster culling: whole clusters of a still scene missing in some frames).
        "s_waitcnt_vscnt" => {
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::UNIFORM_MEMORY | spirv::MemorySemantics::IMAGE_MEMORY).bits());
            ok(tr.b.memory_barrier(scope, sem))?;
        }
        "s_setreg_b32" | "s_setreg_imm32_b32" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" | "s_version" => {}
        _ => unsupported(tr, ins),
    }
    Ok(())
}

fn sopc(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let c = if let Some(rest) = name.strip_prefix("s_bitcmp") {
        // s_bitcmp{0,1}_b{32,64}: SCC = bit S1 of S0 is 0/1.
        let want_one = rest.starts_with('1');
        let wide = rest.ends_with("b64");
        let b = tr.operand(ins, ins.ssrc1())?;
        let set = if wide {
            let (lo, hi) = s64(tr, ins, ins.ssrc0())?;
            let a = to64(tr, lo, hi)?;
            let k = tr.u(63);
            let sh = e(tr.b.bitwise_and(u, None, b, k))?;
            let x = e(tr.b.shift_right_logical(tr.t.u64, None, a, sh))?;
            let x = e(tr.b.u_convert(u, None, x))?;
            let one = tr.u(1);
            let m = e(tr.b.bitwise_and(u, None, x, one))?;
            nonzero(tr, m)?
        } else {
            let a = tr.operand(ins, ins.ssrc0())?;
            let k = tr.u(31);
            let sh = e(tr.b.bitwise_and(u, None, b, k))?;
            let x = e(tr.b.shift_right_logical(u, None, a, sh))?;
            let one = tr.u(1);
            let m = e(tr.b.bitwise_and(u, None, x, one))?;
            nonzero(tr, m)?
        };
        if want_one { set } else { e(tr.b.logical_not(bt, None, set))? }
    } else if let Some(rest) = name.strip_prefix("s_cmp_") {
        let (cmp, ty) = rest.rsplit_once('_').unwrap_or(("", ""));
        if ty == "u64" {
            let (alo, ahi) = s64(tr, ins, ins.ssrc0())?;
            let (blo, bhi) = s64(tr, ins, ins.ssrc1())?;
            let a = to64(tr, alo, ahi)?;
            let b = to64(tr, blo, bhi)?;
            match cmp {
                "eq" => e(tr.b.i_equal(bt, None, a, b))?,
                _ => e(tr.b.i_not_equal(bt, None, a, b))?,
            }
        } else {
            let a = tr.operand(ins, ins.ssrc0())?;
            let b = tr.operand(ins, ins.ssrc1())?;
            match int_cmp(tr, a, b, cmp, ty == "i32")? {
                Some(c) => c,
                None => {
                    unsupported(tr, ins);
                    tr.bool_c(false)
                }
            }
        }
    } else {
        unsupported(tr, ins);
        return Ok(());
    };
    tr.set_scc(c)
}

/// Applies a 32-bit bitwise op by name stem ("and", "or", "xor", "andn2",
/// "orn2", "nand", "nor", "xnor", "andn1", "orn1").
fn bitop(tr: &mut T, stem: &str, a: Word, b: Word) -> R<Option<Word>> {
    let u = tr.t.u32;
    Ok(Some(match stem {
        "and" => e(tr.b.bitwise_and(u, None, a, b))?,
        "or" => e(tr.b.bitwise_or(u, None, a, b))?,
        "xor" => e(tr.b.bitwise_xor(u, None, a, b))?,
        "andn2" => {
            let nb = e(tr.b.not(u, None, b))?;
            e(tr.b.bitwise_and(u, None, a, nb))?
        }
        "orn2" => {
            let nb = e(tr.b.not(u, None, b))?;
            e(tr.b.bitwise_or(u, None, a, nb))?
        }
        "andn1" => {
            let na = e(tr.b.not(u, None, a))?;
            e(tr.b.bitwise_and(u, None, na, b))?
        }
        "orn1" => {
            let na = e(tr.b.not(u, None, a))?;
            e(tr.b.bitwise_or(u, None, na, b))?
        }
        "nand" => {
            let t = e(tr.b.bitwise_and(u, None, a, b))?;
            e(tr.b.not(u, None, t))?
        }
        "nor" => {
            let t = e(tr.b.bitwise_or(u, None, a, b))?;
            e(tr.b.not(u, None, t))?
        }
        "xnor" => {
            let t = e(tr.b.bitwise_xor(u, None, a, b))?;
            e(tr.b.not(u, None, t))?
        }
        _ => return Ok(None),
    }))
}

fn sop1(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let d = ins.sdst();
    let s = ins.ssrc0();
    // s_*_saveexec_b{32,64} / s_andn{1,2}_wrexec_b{32,64}
    if let Some(stem) = name.strip_suffix("_saveexec_b64").or_else(|| name.strip_suffix("_saveexec_b32")).or_else(|| name.strip_suffix("_wrexec_b64")).or_else(|| name.strip_suffix("_wrexec_b32")) {
        let wide = name.ends_with("_b64");
        let wrexec = name.contains("_wrexec_");
        let stem = stem.trim_start_matches("s_");
        let (slo, shi) = if wide { s64(tr, ins, s)? } else { (tr.operand(ins, s)?, tr.u(0)) };
        let elo = tr.sreg(OP_EXEC_LO as u32)?;
        let ehi = tr.sreg(OP_EXEC_HI as u32)?;
        let (Some(nlo), Some(nhi)) = (bitop(tr, stem, slo, elo)?, bitop(tr, stem, shi, ehi)?) else {
            unsupported(tr, ins);
            return Ok(());
        };
        let nhi = if wide { nhi } else { ehi };
        let (dlo, dhi) = if wrexec { (nlo, nhi) } else { (elo, ehi) };
        if wide {
            set_s64(tr, d, dlo, dhi)?;
        } else {
            tr.set_sreg(d as u32, dlo)?;
        }
        tr.set_sreg(OP_EXEC_LO as u32, nlo)?;
        tr.set_sreg(OP_EXEC_HI as u32, nhi)?;
        let nz = if wide { nonzero64(tr, nlo, nhi)? } else { nonzero(tr, nlo)? };
        return tr.set_scc(nz);
    }
    if tr.sg.leaders.contains(&ins.pc) {
        // EXEC for an append's atomic (`Appends`): the subgroup's first
        // active invocation alone.
        let lead = tr.subgroup_leader()?;
        let lo = tr.bool_to_u(lead)?;
        tr.set_sreg(OP_EXEC_LO as u32, lo)?;
        if name == "s_mov_b64" {
            let z = tr.u(0);
            tr.set_sreg(OP_EXEC_HI as u32, z)?;
        }
        return Ok(());
    }
    // (Per lane, a constant lane mask moved into EXEC: this lane's bit of it, `native::exec_constant_slice`.)
    if super::native::exec_constant_slice(tr, ins, name)? {
        return Ok(());
    }
    match name {
        "s_mov_b32" => {
            let v = tr.operand(ins, s)?;
            tr.set_sreg(d as u32, v)?;
        }
        "s_mov_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            set_s64(tr, d, lo, hi)?;
        }
        "s_cmov_b32" => {
            let c = tr.get_scc()?;
            let v = tr.operand(ins, s)?;
            let old = tr.sreg(d as u32)?;
            let r = e(tr.b.select(u, None, c, v, old))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_cmov_b64" => {
            let c = tr.get_scc()?;
            let (lo, hi) = s64(tr, ins, s)?;
            let (olo, ohi) = (tr.sreg(d as u32)?, tr.sreg(d as u32 + 1)?);
            let rl = e(tr.b.select(u, None, c, lo, olo))?;
            let rh = e(tr.b.select(u, None, c, hi, ohi))?;
            set_s64(tr, d, rl, rh)?;
        }
        "s_not_b32" => {
            let v = tr.operand(ins, s)?;
            let r = e(tr.b.not(u, None, v))?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_not_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let rl = e(tr.b.not(u, None, lo))?;
            let rh = e(tr.b.not(u, None, hi))?;
            let nz = nonzero64(tr, rl, rh)?;
            tr.set_scc(nz)?;
            set_s64(tr, d, rl, rh)?;
        }
        "s_wqm_b32" | "s_wqm_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let rl = wqm32(tr, lo)?;
            let wide = name.ends_with("b64");
            let rh = if wide { wqm32(tr, hi)? } else { tr.u(0) };
            let nz = nonzero64(tr, rl, rh)?;
            tr.set_scc(nz)?;
            if wide { set_s64(tr, d, rl, rh)? } else { tr.set_sreg(d as u32, rl)? }
        }
        "s_quadmask_b32" | "s_quadmask_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let ql = quadmask32(tr, lo)?;
            let r = if name.ends_with("b64") {
                let qh = quadmask32(tr, hi)?;
                let k8 = tr.u(8);
                let qh = e(tr.b.shift_left_logical(u, None, qh, k8))?;
                e(tr.b.bitwise_or(u, None, ql, qh))?
            } else {
                ql
            };
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            if name.ends_with("b64") {
                let z = tr.u(0);
                set_s64(tr, d, r, z)?;
            } else {
                tr.set_sreg(d as u32, r)?;
            }
        }
        "s_brev_b32" => {
            let v = tr.operand(ins, s)?;
            let r = e(tr.b.bit_reverse(u, None, v))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_brev_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let rl = e(tr.b.bit_reverse(u, None, hi))?;
            let rh = e(tr.b.bit_reverse(u, None, lo))?;
            set_s64(tr, d, rl, rh)?;
        }
        "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" => {
            let v = tr.operand(ins, s)?;
            let x = if name.starts_with("s_bcnt0") { e(tr.b.not(u, None, v))? } else { v };
            let r = e(tr.b.bit_count(u, None, x))?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let (lo, hi) = if name.starts_with("s_bcnt0") { (e(tr.b.not(u, None, lo))?, e(tr.b.not(u, None, hi))?) } else { (lo, hi) };
            let a = e(tr.b.bit_count(u, None, lo))?;
            let b = e(tr.b.bit_count(u, None, hi))?;
            let r = e(tr.b.i_add(u, None, a, b))?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_ff0_i32_b32" | "s_ff1_i32_b32" => {
            let v = tr.operand(ins, s)?;
            let x = if name.starts_with("s_ff0") { e(tr.b.not(u, None, v))? } else { v };
            let r = tr.glsl1(tr.t.i32, GLOp::FindILsb, x)?;
            let r = tr.to_u(r)?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_ff0_i32_b64" | "s_ff1_i32_b64" => {
            let (lo, hi) = s64(tr, ins, s)?;
            let (lo, hi) = if name.starts_with("s_ff0") { (e(tr.b.not(u, None, lo))?, e(tr.b.not(u, None, hi))?) } else { (lo, hi) };
            let a = tr.glsl1(tr.t.i32, GLOp::FindILsb, lo)?;
            let b = tr.glsl1(tr.t.i32, GLOp::FindILsb, hi)?;
            let a = tr.to_u(a)?;
            let b = tr.to_u(b)?;
            let k32 = tr.u(32);
            let b32 = e(tr.b.i_add(u, None, b, k32))?;
            let neg1 = tr.u(u32::MAX);
            let bvalid = e(tr.b.i_not_equal(bt, None, b, neg1))?;
            let bres = e(tr.b.select(u, None, bvalid, b32, neg1))?;
            let avalid = e(tr.b.i_not_equal(bt, None, a, neg1))?;
            let r = e(tr.b.select(u, None, avalid, a, bres))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_flbit_i32_b32" | "s_flbit_i32" => {
            // Bit index counted from the MSB of the first 1 (b32) or the first
            // bit differing from the sign (i32); -1 if none.
            let v = tr.operand(ins, s)?;
            let m = if name == "s_flbit_i32" {
                let vi = tr.to_i(v)?;
                tr.glsl1(tr.t.i32, GLOp::FindSMsb, vi)?
            } else {
                tr.glsl1(tr.t.i32, GLOp::FindUMsb, v)?
            };
            let m = tr.to_u(m)?;
            let k31 = tr.u(31);
            let r = e(tr.b.i_sub(u, None, k31, m))?;
            let neg1 = tr.u(u32::MAX);
            let none = e(tr.b.i_equal(bt, None, m, neg1))?;
            let r = e(tr.b.select(u, None, none, neg1, r))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
            // Leading zeros of the 64-bit value (b64), or leading bits equal
            // to the sign (i64: the b64 count of the value xor its sign);
            // -1 if no bit qualifies (0, or -1 for i64).
            let (lo, hi) = s64(tr, ins, s)?;
            let (lo, hi) = if name == "s_flbit_i32_i64" {
                let k31 = tr.u(31);
                let sign = e(tr.b.shift_right_arithmetic(u, None, hi, k31))?;
                (e(tr.b.bitwise_xor(u, None, lo, sign))?, e(tr.b.bitwise_xor(u, None, hi, sign))?)
            } else {
                (lo, hi)
            };
            let mh = tr.glsl1(tr.t.i32, GLOp::FindUMsb, hi)?;
            let ml = tr.glsl1(tr.t.i32, GLOp::FindUMsb, lo)?;
            let mh = tr.to_u(mh)?;
            let ml = tr.to_u(ml)?;
            let k31 = tr.u(31);
            let k63 = tr.u(63);
            let rh = e(tr.b.i_sub(u, None, k31, mh))?;
            let rl = e(tr.b.i_sub(u, None, k63, ml))?;
            let neg1 = tr.u(u32::MAX);
            let lnone = e(tr.b.i_equal(bt, None, ml, neg1))?;
            let rl = e(tr.b.select(u, None, lnone, neg1, rl))?;
            let hnone = e(tr.b.i_equal(bt, None, mh, neg1))?;
            let r = e(tr.b.select(u, None, hnone, rl, rh))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_sext_i32_i8" | "s_sext_i32_i16" => {
            let v = tr.operand(ins, s)?;
            let z = tr.u(0);
            let w = tr.u(if name.ends_with("i8") { 8 } else { 16 });
            let r = e(tr.b.bit_field_s_extract(u, None, v, z, w))?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_bitset0_b32" | "s_bitset1_b32" => {
            let v = tr.operand(ins, s)?;
            let one = tr.u(1);
            let k = tr.u(31);
            let idx = e(tr.b.bitwise_and(u, None, v, k))?;
            let bit = e(tr.b.shift_left_logical(u, None, one, idx))?;
            let old = tr.sreg(d as u32)?;
            let r = if name == "s_bitset0_b32" {
                let nb = e(tr.b.not(u, None, bit))?;
                e(tr.b.bitwise_and(u, None, old, nb))?
            } else {
                e(tr.b.bitwise_or(u, None, old, bit))?
            };
            tr.set_sreg(d as u32, r)?;
        }
        "s_bitset0_b64" | "s_bitset1_b64" => {
            let v = tr.operand(ins, s)?;
            let k = tr.u(63);
            let idx = e(tr.b.bitwise_and(u, None, v, k))?;
            let one = tr.u(1);
            let z = tr.u(0);
            let one64 = to64(tr, one, z)?;
            let bit = e(tr.b.shift_left_logical(tr.t.u64, None, one64, idx))?;
            let (olo, ohi) = (tr.sreg(d as u32)?, tr.sreg(d as u32 + 1)?);
            let old = to64(tr, olo, ohi)?;
            let r = if name == "s_bitset0_b64" {
                let nb = e(tr.b.not(tr.t.u64, None, bit))?;
                e(tr.b.bitwise_and(tr.t.u64, None, old, nb))?
            } else {
                e(tr.b.bitwise_or(tr.t.u64, None, old, bit))?
            };
            let (l, h) = from64(tr, r)?;
            set_s64(tr, d, l, h)?;
        }
        "s_swappc_b64" | "s_setpc_b64" => {
            // (The dispatcher follows these: `emit_pc_jump`. Reached only outside it.)
            if name == "s_swappc_b64" {
                let (lo, hi) = super::pc_address(tr, ins.pc.wrapping_add(4))?;
                set_s64(tr, d, lo, hi)?;
            }
            tr.warn(format!("{:#x}: {name} outside the dispatcher: the code at the SGPR address is not followed", ins.pc));
        }
        "s_getpc_b64" => {
            // Address of the next instruction: the program's address (from
            // the SGPR data) plus its offset.
            let (lo, hi) = super::pc_address(tr, ins.pc.wrapping_add(4))?;
            set_s64(tr, d, lo, hi)?;
        }
        "s_abs_i32" => {
            let v = tr.operand(ins, s)?;
            let i = tr.to_i(v)?;
            let a = tr.glsl1(tr.t.i32, GLOp::SAbs, i)?;
            let r = tr.to_u(a)?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            tr.set_sreg(d as u32, r)?;
        }
        "s_movrels_b32" | "s_movrels_b64" | "s_movreld_b32" | "s_movreld_b64" => {
            // Relative SGPR addressing through M0.
            let m0 = tr.sreg(crate::OP_M0 as u32)?;
            let n = if name.ends_with("b64") { 2 } else { 1 };
            let pt = tr.t.fn_u32;
            let k127 = tr.u(127);
            for k in 0..n {
                if name.starts_with("s_movrels") {
                    let base = tr.u(s as u32 + k);
                    let idx = e(tr.b.i_add(u, None, base, m0))?;
                    let idx = e(tr.b.bitwise_and(u, None, idx, k127))?;
                    let p = e(tr.b.access_chain(pt, None, tr.sgpr, [idx]))?;
                    let v = e(tr.b.load(u, None, p, None, []))?;
                    tr.set_sreg(d as u32 + k, v)?;
                } else {
                    let v = if s < 128 { tr.sreg(s as u32 + k)? } else { tr.operand(ins, s)? };
                    let base = tr.u(d as u32 + k);
                    let idx = e(tr.b.i_add(u, None, base, m0))?;
                    let idx = e(tr.b.bitwise_and(u, None, idx, k127))?;
                    let p = e(tr.b.access_chain(pt, None, tr.sgpr, [idx]))?;
                    ok(tr.b.store(p, v, None, []))?;
                }
            }
        }
        "s_bitreplicate_b64_b32" => {
            let v = tr.operand(ins, s)?;
            let mut lo = tr.u(0);
            let mut hi = tr.u(0);
            for i in 0..32u32 {
                let ki = tr.u(i);
                let one = tr.u(1);
                let b = e(tr.b.shift_right_logical(u, None, v, ki))?;
                let b = e(tr.b.bitwise_and(u, None, b, one))?;
                let three = tr.u(3);
                let pair = e(tr.b.i_mul(u, None, b, three))?;
                let sh = tr.u((2 * i) % 32);
                let p = e(tr.b.shift_left_logical(u, None, pair, sh))?;
                if i < 16 {
                    lo = e(tr.b.bitwise_or(u, None, lo, p))?;
                } else {
                    hi = e(tr.b.bitwise_or(u, None, hi, p))?;
                }
            }
            set_s64(tr, d, lo, hi)?;
        }
        _ => unsupported(tr, ins),
    }
    Ok(())
}

fn sop2(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let d = ins.sdst();
    if tr.sg.lane0.contains(&ins.pc) {
        // An append's election (`s_and X, exec, 1`, `Appends`): lane 0's
        // bit alone, for the election's other uses (each invocation is not
        // lane 0 of a wave of its own here); SCC as before.
        let act = tr.active()?;
        let lane = tr.lane()?;
        let z = tr.u(0);
        let first = e(tr.b.i_equal(bt, None, lane, z))?;
        let c = e(tr.b.logical_and(bt, None, act, first))?;
        let lo = tr.bool_to_u(c)?;
        tr.set_scc(act)?;
        return if name.ends_with("_b64") { set_s64(tr, d, lo, z) } else { tr.set_sreg(d as u32, lo) };
    }
    // (A constant field of lanes as EXEC: this lane's bit of it.)
    if super::native::exec_constant_slice(tr, ins, name)? {
        return Ok(());
    }
    // 64-bit bitwise ops.
    if let Some(stem) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b64")) {
        if matches!(stem, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor") {
            let (alo, ahi) = s64(tr, ins, ins.ssrc0())?;
            let (blo, bhi) = s64(tr, ins, ins.ssrc1())?;
            let rl = bitop(tr, stem, alo, blo)?.unwrap();
            let rh = bitop(tr, stem, ahi, bhi)?.unwrap();
            let nz = nonzero64(tr, rl, rh)?;
            tr.set_scc(nz)?;
            return set_s64(tr, d, rl, rh);
        }
    }
    match name {
        "s_cselect_b64" => {
            let (alo, ahi) = s64(tr, ins, ins.ssrc0())?;
            let (blo, bhi) = s64(tr, ins, ins.ssrc1())?;
            let c = tr.get_scc()?;
            let rl = e(tr.b.select(u, None, c, alo, blo))?;
            let rh = e(tr.b.select(u, None, c, ahi, bhi))?;
            return set_s64(tr, d, rl, rh);
        }
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
            let (alo, ahi) = s64(tr, ins, ins.ssrc0())?;
            let b = tr.operand(ins, ins.ssrc1())?;
            let a = to64(tr, alo, ahi)?;
            let k = tr.u(63);
            let sh = e(tr.b.bitwise_and(u, None, b, k))?;
            let r = match name {
                "s_lshl_b64" => e(tr.b.shift_left_logical(tr.t.u64, None, a, sh))?,
                "s_lshr_b64" => e(tr.b.shift_right_logical(tr.t.u64, None, a, sh))?,
                _ => e(tr.b.shift_right_arithmetic(tr.t.u64, None, a, sh))?,
            };
            let (l, h) = from64(tr, r)?;
            let nz = nonzero64(tr, l, h)?;
            tr.set_scc(nz)?;
            return set_s64(tr, d, l, h);
        }
        "s_bfm_b64" => {
            let a = tr.operand(ins, ins.ssrc0())?;
            let b = tr.operand(ins, ins.ssrc1())?;
            let one = tr.u(1);
            let z = tr.u(0);
            let one64 = to64(tr, one, z)?;
            let k = tr.u(63);
            let size = e(tr.b.bitwise_and(u, None, a, k))?;
            let off = e(tr.b.bitwise_and(u, None, b, k))?;
            let m = e(tr.b.shift_left_logical(tr.t.u64, None, one64, size))?;
            let m = e(tr.b.i_sub(tr.t.u64, None, m, one64))?;
            let r = e(tr.b.shift_left_logical(tr.t.u64, None, m, off))?;
            let (l, h) = from64(tr, r)?;
            return set_s64(tr, d, l, h);
        }
        "s_bfe_u64" | "s_bfe_i64" => {
            let (alo, ahi) = s64(tr, ins, ins.ssrc0())?;
            let b = tr.operand(ins, ins.ssrc1())?;
            let a = to64(tr, alo, ahi)?;
            let k63 = tr.u(63);
            let off = e(tr.b.bitwise_and(u, None, b, k63))?;
            let s16 = tr.u(16);
            let wsh = e(tr.b.shift_right_logical(u, None, b, s16))?;
            let k127 = tr.u(0x7F);
            let w = e(tr.b.bitwise_and(u, None, wsh, k127))?;
            let k64 = tr.u(64);
            let room = e(tr.b.i_sub(u, None, k64, off))?;
            let w = tr.glsl2(u, GLOp::UMin, w, room)?;
            // (Shifts, not a 64-bit OpBitField*Extract, which Vulkan allows only with
            // maintenance9: the field moved to the top, then down by 64 - width; both shifts
            // below 64 for widths of 1 or more, width 0 gives 0.)
            let u64t = tr.t.u64;
            let up = e(tr.b.i_sub(u, None, room, w))?;
            let top = e(tr.b.shift_left_logical(u64t, None, a, up))?;
            let down = e(tr.b.i_sub(u, None, k64, w))?;
            let k63b = tr.u(63);
            let down = tr.glsl2(u, GLOp::UMin, down, k63b)?;
            let r = if name == "s_bfe_u64" { e(tr.b.shift_right_logical(u64t, None, top, down))? } else { e(tr.b.shift_right_arithmetic(u64t, None, top, down))? };
            let z0 = tr.u(0);
            let wz = e(tr.b.i_equal(tr.t.bool_, None, w, z0))?;
            let zero64 = tr.u64c(0);
            let r = e(tr.b.select(u64t, None, wz, zero64, r))?;
            let (l, h) = from64(tr, r)?;
            let nz = nonzero64(tr, l, h)?;
            tr.set_scc(nz)?;
            return set_s64(tr, d, l, h);
        }
        _ => {}
    }
    let a = tr.operand(ins, ins.ssrc0())?;
    let b = tr.operand(ins, ins.ssrc1())?;
    let k31 = tr.u(31);
    let r: Word = match name {
        "s_add_u32" => {
            let r = e(tr.b.i_add(u, None, a, b))?;
            let c = e(tr.b.u_less_than(bt, None, r, a))?;
            tr.set_scc(c)?;
            r
        }
        "s_sub_u32" => {
            let r = e(tr.b.i_sub(u, None, a, b))?;
            let c = e(tr.b.u_less_than(bt, None, a, b))?;
            tr.set_scc(c)?;
            r
        }
        "s_add_i32" => {
            let r = e(tr.b.i_add(u, None, a, b))?;
            let ov = add_overflow(tr, a, b, r)?;
            tr.set_scc(ov)?;
            r
        }
        "s_sub_i32" => {
            let r = e(tr.b.i_sub(u, None, a, b))?;
            let ov = sub_overflow(tr, a, b, r)?;
            tr.set_scc(ov)?;
            r
        }
        "s_addc_u32" | "s_subb_u32" => {
            let c = tr.get_scc()?;
            let ci = tr.bool_to_u(c)?;
            if name == "s_addc_u32" {
                let t = e(tr.b.i_add(u, None, a, b))?;
                let r = e(tr.b.i_add(u, None, t, ci))?;
                let c1 = e(tr.b.u_less_than(bt, None, t, a))?;
                let c2 = e(tr.b.u_less_than(bt, None, r, t))?;
                let co = e(tr.b.logical_or(bt, None, c1, c2))?;
                tr.set_scc(co)?;
                r
            } else {
                let t = e(tr.b.i_sub(u, None, a, b))?;
                let r = e(tr.b.i_sub(u, None, t, ci))?;
                let c1 = e(tr.b.u_less_than(bt, None, a, b))?;
                let c2 = e(tr.b.u_less_than(bt, None, t, ci))?;
                let co = e(tr.b.logical_or(bt, None, c1, c2))?;
                tr.set_scc(co)?;
                r
            }
        }
        "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
            let signed = name.ends_with("i32");
            let pick_a = if name.starts_with("s_min") { int_cmp(tr, a, b, "lt", signed)?.unwrap() } else { int_cmp(tr, a, b, "gt", signed)?.unwrap() };
            tr.set_scc(pick_a)?;
            e(tr.b.select(u, None, pick_a, a, b))?
        }
        "s_cselect_b32" => {
            let c = tr.get_scc()?;
            e(tr.b.select(u, None, c, a, b))?
        }
        "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
            let stem = &name[2..name.len() - 4];
            let r = bitop(tr, stem, a, b)?.unwrap();
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            r
        }
        "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
            let sh = e(tr.b.bitwise_and(u, None, b, k31))?;
            let r = match name {
                "s_lshl_b32" => e(tr.b.shift_left_logical(u, None, a, sh))?,
                "s_lshr_b32" => e(tr.b.shift_right_logical(u, None, a, sh))?,
                _ => e(tr.b.shift_right_arithmetic(u, None, a, sh))?,
            };
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            r
        }
        "s_bfm_b32" => bfm32(tr, a, b)?,
        "s_mul_i32" => e(tr.b.i_mul(u, None, a, b))?,
        "s_mul_hi_u32" => mul_hi(tr, a, b, false)?,
        "s_mul_hi_i32" => mul_hi(tr, a, b, true)?,
        "s_bfe_u32" | "s_bfe_i32" => {
            let off = e(tr.b.bitwise_and(u, None, b, k31))?;
            let s16 = tr.u(16);
            let wsh = e(tr.b.shift_right_logical(u, None, b, s16))?;
            let k7f = tr.u(0x7F);
            let w = e(tr.b.bitwise_and(u, None, wsh, k7f))?;
            let r = bfe(tr, a, off, w, name == "s_bfe_i32")?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            r
        }
        "s_absdiff_i32" => {
            let ai = tr.to_i(a)?;
            let bi = tr.to_i(b)?;
            let df = e(tr.b.i_sub(tr.t.i32, None, ai, bi))?;
            let ab = tr.glsl1(tr.t.i32, GLOp::SAbs, df)?;
            let r = tr.to_u(ab)?;
            let nz = nonzero(tr, r)?;
            tr.set_scc(nz)?;
            r
        }
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            // D = (S0 << n) + S1; SCC = unsigned carry out of the 64-bit sum.
            let n = (name.as_bytes()[6] - b'0') as u32;
            let z = tr.u(0);
            let a64 = to64(tr, a, z)?;
            let b64 = to64(tr, b, z)?;
            let kn = tr.u(n);
            let sh = e(tr.b.shift_left_logical(tr.t.u64, None, a64, kn))?;
            let sum = e(tr.b.i_add(tr.t.u64, None, sh, b64))?;
            let (l, h) = from64(tr, sum)?;
            let c = nonzero(tr, h)?;
            tr.set_scc(c)?;
            l
        }
        "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
            let k16 = tr.u(16);
            let m = tr.u(0xFFFF);
            let lo = if name == "s_pack_hh_b32_b16" { e(tr.b.shift_right_logical(u, None, a, k16))? } else { e(tr.b.bitwise_and(u, None, a, m))? };
            let hi = if name == "s_pack_ll_b32_b16" {
                e(tr.b.shift_left_logical(u, None, b, k16))?
            } else {
                let mh = tr.u(0xFFFF_0000);
                e(tr.b.bitwise_and(u, None, b, mh))?
            };
            e(tr.b.bitwise_or(u, None, lo, hi))?
        }
        _ => {
            unsupported(tr, ins);
            return Ok(());
        }
    };
    tr.set_sreg(d as u32, r)
}

// ---------------------------------------------------------------------------
// Vector operand model

#[derive(Clone, Copy)]
struct Sdwa {
    dst_sel: u32,
    dst_unused: u32,
    src_sel: [u32; 2],
    sext: [bool; 2],
}

/// Normalized vector instruction.
struct V {
    vop3: bool,
    vop3p: bool,
    /// VGPR destination, or the SGPR destination of compares / readlane.
    dst: u16,
    src: [u16; 3],
    abs: u32,
    neg: u32,
    clamp: bool,
    omod: u32,
    opsel: u32,
    /// VOP3P op_sel_hi (3 bits) and neg_hi.
    opsel_hi: u32,
    neg_hi: u32,
    sdwa: Option<Sdwa>,
    /// DPP: source-0 value fetched from another lane, and the write enable.
    dpp: Option<(Word, Word)>,
    /// Compare / carry-out SGPR destination.
    sdst: u16,
    lit: Option<u32>,
}

/// Operand codes of SDWA sources: VGPR unless the S bit selects the scalar space.
fn sdwa_src(code: u32, scalar: bool) -> u16 {
    if scalar { code as u16 } else { crate::OP_VGPR0 + code as u16 }
}

fn prep(tr: &mut T, ins: &Inst) -> R<V> {
    let mut v = V {
        vop3: false,
        vop3p: false,
        dst: ins.vdst(),
        src: [ins.src(0), ins.src(1), 0],
        abs: 0,
        neg: 0,
        clamp: false,
        omod: 0,
        opsel: 0,
        opsel_hi: 0,
        neg_hi: 0,
        sdwa: None,
        dpp: None,
        sdst: OP_VCC_LO,
        lit: ins.lit,
    };
    match ins.enc {
        Enc::Vop3 => {
            v.vop3 = true;
            v.src = [ins.src(0), ins.src(1), ins.src(2)];
            v.neg = ins.vop3_neg();
            v.omod = ins.vop3_omod();
            if ins.is_vop3b() {
                v.sdst = ins.vop3_sdst();
            } else {
                v.abs = ins.vop3_abs();
                v.clamp = ins.vop3_clamp();
                v.opsel = ins.vop3_opsel();
                // Compares (and v_readlane) write the SGPR in the VDST field.
                v.sdst = ins.vdst();
            }
        }
        Enc::Vop3p => {
            v.vop3 = true;
            v.vop3p = true;
            v.src = [ins.src(0), ins.src(1), ins.src(2)];
            v.neg = bits(ins.w1, 29, 3);
            v.neg_hi = bits(ins.w0, 8, 3);
            v.opsel = bits(ins.w0, 11, 3);
            v.opsel_hi = bits(ins.w1, 27, 2) | (bits(ins.w0, 14, 1) << 2);
            v.clamp = bits(ins.w0, 15, 1) != 0;
        }
        _ => match ins.ext {
            Ext::Sdwa(d) => {
                v.src[0] = sdwa_src(bits(d, 0, 8), bits(d, 23, 1) != 0);
                if ins.enc != Enc::Vop1 {
                    v.src[1] = sdwa_src(bits(ins.w0, 9, 8), bits(d, 31, 1) != 0);
                }
                v.neg = bits(d, 20, 1) | (bits(d, 28, 1) << 1);
                v.abs = bits(d, 21, 1) | (bits(d, 29, 1) << 1);
                let (dst_sel, dst_unused) = if ins.enc == Enc::Vopc {
                    if let Some(sd) = ins.sdwa_sdst() {
                        v.sdst = sd;
                    }
                    (6, 0)
                } else {
                    v.clamp = bits(d, 13, 1) != 0;
                    v.omod = bits(d, 14, 2);
                    (bits(d, 8, 3), bits(d, 11, 2))
                };
                v.sdwa = Some(Sdwa { dst_sel, dst_unused, src_sel: [bits(d, 16, 3), bits(d, 24, 3)], sext: [bits(d, 19, 1) != 0, bits(d, 27, 1) != 0] });
            }
            Ext::Dpp16(d) => {
                v.src[0] = crate::OP_VGPR0 + bits(d, 0, 8) as u16;
                v.neg = bits(d, 20, 1) | (bits(d, 22, 1) << 1);
                v.abs = bits(d, 21, 1) | (bits(d, 23, 1) << 1);
                v.dpp = Some(dpp16(tr, ins, d)?);
            }
            Ext::Dpp8(d, fi) => {
                v.src[0] = crate::OP_VGPR0 + bits(d, 0, 8) as u16;
                v.dpp = Some(dpp8(tr, d, fi)?);
            }
            Ext::None => {}
        },
    }
    Ok(v)
}

/// Lane of the source for DPP16 controls within rows of 16 lanes, and
/// whether the row offset stays in range.
fn dpp16(tr: &mut T, ins: &Inst, d: u32) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let ctrl = bits(d, 8, 9);
    let fi = bits(d, 18, 1) != 0;
    let bc = bits(d, 19, 1) != 0;
    let row_mask = bits(d, 28, 4);
    let bank_mask = bits(d, 24, 4);
    let lane = tr.subgroup_lane()?;
    let k15 = tr.u(15);
    let l = e(tr.b.bitwise_and(u, None, lane, k15))?;
    let nk15 = tr.u(!15);
    let rowbase = e(tr.b.bitwise_and(u, None, lane, nk15))?;
    let t = tr.bool_c(true);
    let (src_l, in_range) = match ctrl {
        0x000..=0x0FF => {
            // quad_perm
            let k3 = tr.u(3);
            let q = e(tr.b.bitwise_and(u, None, l, k3))?;
            let qbase = e(tr.b.i_sub(u, None, l, q))?;
            let two = tr.u(2);
            let sh = e(tr.b.i_mul(u, None, q, two))?;
            let c = tr.u(ctrl);
            let sel = e(tr.b.shift_right_logical(u, None, c, sh))?;
            let sel = e(tr.b.bitwise_and(u, None, sel, k3))?;
            (e(tr.b.bitwise_or(u, None, qbase, sel))?, t)
        }
        0x101..=0x10F => {
            let n = tr.u(ctrl & 15);
            let s = e(tr.b.i_add(u, None, l, n))?;
            let ok_ = e(tr.b.u_less_than_equal(bt, None, s, k15))?;
            (e(tr.b.bitwise_and(u, None, s, k15))?, ok_)
        }
        0x111..=0x11F => {
            let n = tr.u(ctrl & 15);
            let ok_ = e(tr.b.u_greater_than_equal(bt, None, l, n))?;
            let s = e(tr.b.i_sub(u, None, l, n))?;
            (e(tr.b.bitwise_and(u, None, s, k15))?, ok_)
        }
        0x121..=0x12F => {
            let n = tr.u(ctrl & 15);
            let s = e(tr.b.i_sub(u, None, l, n))?;
            (e(tr.b.bitwise_and(u, None, s, k15))?, t)
        }
        0x140 => (e(tr.b.i_sub(u, None, k15, l))?, t),
        0x141 => {
            let k8 = tr.u(8);
            let k7 = tr.u(7);
            let hi = e(tr.b.bitwise_and(u, None, l, k8))?;
            let lo = e(tr.b.bitwise_and(u, None, l, k7))?;
            let m = e(tr.b.i_sub(u, None, k7, lo))?;
            (e(tr.b.bitwise_or(u, None, hi, m))?, t)
        }
        0x150..=0x15F => (tr.u(ctrl & 15), t),
        0x160..=0x16F => {
            let x = tr.u(ctrl & 15);
            (e(tr.b.bitwise_xor(u, None, l, x))?, t)
        }
        _ => {
            tr.warn(format!("{:#x}: unsupported DPP control {ctrl:#x}", ins.pc));
            (l, t)
        }
    };
    let src = e(tr.b.bitwise_or(u, None, rowbase, src_l))?;
    let raw = tr.vreg(bits(d, 0, 8))?;
    // Source lane enabled (EXEC bit of the emulated lane) unless fetch-inactive.
    let (val, live) = if fi { tr.lane_fetch(raw, src)? } else { tr.lane_fetch_active(raw, src)? };
    let valid = e(tr.b.logical_and(bt, None, in_range, live))?;
    let z = tr.u(0);
    let val = e(tr.b.select(u, None, valid, val, z))?;
    // Invalid sources disable the lane unless bound_ctrl substitutes zero.
    let mut enable = if bc { tr.bool_c(true) } else { valid };
    if row_mask != 0xF || bank_mask != 0xF {
        let hw = tr.lane()?;
        let k4 = tr.u(4);
        let row = e(tr.b.shift_right_logical(u, None, hw, k4))?;
        let k3 = tr.u(3);
        let row = e(tr.b.bitwise_and(u, None, row, k3))?;
        let rm = tr.u(row_mask);
        let rb = e(tr.b.shift_right_logical(u, None, rm, row))?;
        let two = tr.u(2);
        let bank = e(tr.b.shift_right_logical(u, None, l, two))?;
        let bm = tr.u(bank_mask);
        let bb = e(tr.b.shift_right_logical(u, None, bm, bank))?;
        let both = e(tr.b.bitwise_and(u, None, rb, bb))?;
        let one = tr.u(1);
        let both = e(tr.b.bitwise_and(u, None, both, one))?;
        let en = nonzero(tr, both)?;
        enable = e(tr.b.logical_and(bt, None, enable, en))?;
    }
    Ok((val, enable))
}

fn dpp8(tr: &mut T, d: u32, fi: bool) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let lane = tr.subgroup_lane()?;
    let k7 = tr.u(7);
    let l = e(tr.b.bitwise_and(u, None, lane, k7))?;
    let base = e(tr.b.i_sub(u, None, lane, l))?;
    let three = tr.u(3);
    let sh = e(tr.b.i_mul(u, None, l, three))?;
    let sel = tr.u(d >> 8);
    let s = e(tr.b.shift_right_logical(u, None, sel, sh))?;
    let s = e(tr.b.bitwise_and(u, None, s, k7))?;
    let src = e(tr.b.bitwise_or(u, None, base, s))?;
    let raw = tr.vreg(bits(d, 0, 8))?;
    let (val, _) = if fi { tr.lane_fetch(raw, src)? } else { tr.lane_fetch_active(raw, src)? };
    let t = tr.bool_c(true);
    Ok((val, t))
}

/// Raw 32-bit value of source `k` (SDWA selection and DPP applied).
fn usrc(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    let raw = match (k, v.dpp) {
        (0, Some((val, _))) => val,
        _ => tr.operand(ins, v.src[k])?,
    };
    match v.sdwa {
        Some(s) if k < 2 && s.src_sel[k] != 6 => {
            let u = tr.t.u32;
            let sel = s.src_sel[k];
            let (off, w) = if sel < 4 { (sel * 8, 8) } else { ((sel - 4) * 16, 16) };
            let o = tr.u(off);
            let wk = tr.u(w);
            Ok(if s.sext[k] { e(tr.b.bit_field_s_extract(u, None, raw, o, wk))? } else { e(tr.b.bit_field_u_extract(u, None, raw, o, wk))? })
        }
        _ => Ok(raw),
    }
}

/// Float value of source `k` with abs/neg modifiers.
fn fsrc(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    let raw = usrc(tr, ins, v, k)?;
    let mut x = tr.to_f(raw)?;
    if v.abs >> k & 1 != 0 {
        x = tr.glsl1(tr.t.f32, GLOp::FAbs, x)?;
    }
    if v.neg >> k & 1 != 0 {
        x = e(tr.b.f_negate(tr.t.f32, None, x))?;
    }
    Ok(x)
}

/// Source `k` with abs/neg applied as sign-bit operations (moves, selects).
fn bsrc(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    let mut x = usrc(tr, ins, v, k)?;
    let u = tr.t.u32;
    if v.abs >> k & 1 != 0 {
        let m = tr.u(0x7FFF_FFFF);
        x = e(tr.b.bitwise_and(u, None, x, m))?;
    }
    if v.neg >> k & 1 != 0 {
        let m = tr.u(0x8000_0000);
        x = e(tr.b.bitwise_xor(u, None, x, m))?;
    }
    Ok(x)
}

/// v_cvt_pkrtz_f16_f32 rounds toward zero, as its name says (`DS_TR_PKRTZ=0`: rounded to
/// nearest even as before 2026-12-11, where a finite value past 65504 became infinity, for
/// A/B runs).
fn pkrtz_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TR_PKRTZ").ok().as_deref() != Some("0"))
}

/// Two f32 packed as f16 bits (low, high) rounded toward zero: packed to
/// nearest even, then each half whose magnitude came out above its input's
/// (rounded away from zero, including a finite value made infinite) is
/// stepped down by one in magnitude, its sign-magnitude bits less one (never
/// borrowing: such a half is nonzero). NaN and infinity compare false and
/// stay as packed.
fn pack_half_rtz(b: &mut rspirv::dr::Builder, glsl: Word, t: (Word, Word, Word, Word), v: Word) -> R<Word> {
    let (u, bt, v2f, bv2) = t;
    let packed = e(b.ext_inst(u, None, glsl, GLOp::PackHalf2x16 as u32, [rspirv::dr::Operand::IdRef(v)]))?;
    let back = e(b.ext_inst(v2f, None, glsl, GLOp::UnpackHalf2x16 as u32, [rspirv::dr::Operand::IdRef(packed)]))?;
    let back = e(b.ext_inst(v2f, None, glsl, GLOp::FAbs as u32, [rspirv::dr::Operand::IdRef(back)]))?;
    let input = e(b.ext_inst(v2f, None, glsl, GLOp::FAbs as u32, [rspirv::dr::Operand::IdRef(v)]))?;
    let away = e(b.f_ord_greater_than(bv2, None, back, input))?;
    let lo_away = e(b.composite_extract(bt, None, away, [0]))?;
    let hi_away = e(b.composite_extract(bt, None, away, [1]))?;
    let zero = b.constant_bit32(u, 0);
    let one = b.constant_bit32(u, 1);
    let hi_one = b.constant_bit32(u, 1 << 16);
    let lo = e(b.select(u, None, lo_away, one, zero))?;
    let hi = e(b.select(u, None, hi_away, hi_one, zero))?;
    let step = e(b.bitwise_or(u, None, lo, hi))?;
    e(b.i_sub(u, None, packed, step))
}

/// 16-bit compares and integer arithmetic are translated (`DS_TR_OPS16=0`:
/// left untranslated as before 2026-10-12, for A/B runs).
fn ops16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TR_OPS16").ok().as_deref() != Some("0"))
}

/// 16-bit source `k` in the low bits (zero-extended): the low half, or the
/// high half with VOP3 op_sel (SDWA selections are applied by `usrc`);
/// inline float constants are their f16 encodings.
fn src16(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    const HALF_CONSTS: [u32; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
    let u = tr.t.u32;
    let op = v.src[k];
    let raw = match op {
        240..=248 if !(k == 0 && v.dpp.is_some()) => tr.u(HALF_CONSTS[(op - 240) as usize]),
        _ => usrc(tr, ins, v, k)?,
    };
    let raw = if v.vop3 && v.opsel >> k & 1 != 0 {
        let k16 = tr.u(16);
        e(tr.b.shift_right_logical(u, None, raw, k16))?
    } else {
        raw
    };
    let m = tr.u(0xFFFF);
    e(tr.b.bitwise_and(u, None, raw, m))
}

/// 16-bit integer source `k` as a 32-bit value (sign-extended for i16).
fn isrc16(tr: &mut T, ins: &Inst, v: &V, k: usize, signed: bool) -> R<Word> {
    let x = src16(tr, ins, v, k)?;
    if !signed {
        return Ok(x);
    }
    let z = tr.u(0);
    let w = tr.u(16);
    e(tr.b.bit_field_s_extract(tr.t.u32, None, x, z, w))
}

/// f16 source `k` as f32 with abs/neg modifiers.
fn fsrc16(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    let f = tr.t.f32;
    fsrc16_as(tr, ins, v, k, f)
}

/// f16 source `k` with abs/neg modifiers as a value of `ty` ([`f16_ty`]'s).
fn fsrc16_as(tr: &mut T, ins: &Inst, v: &V, k: usize, ty: Word) -> R<Word> {
    let h = src16(tr, ins, v, k)?;
    let mut x = half_as(tr, ty, h, false)?;
    if v.abs >> k & 1 != 0 {
        x = tr.glsl1(ty, GLOp::FAbs, x)?;
    }
    if v.neg >> k & 1 != 0 {
        x = e(tr.b.f_negate(ty, None, x))?;
    }
    Ok(x)
}

/// The value of inline float constant operand `op` (240-248: 0.5, -0.5, 1.0, -1.0, 2.0,
/// -2.0, 4.0, -4.0, 1/(2*pi)) where an instruction reads it as f16: the constant itself, not
/// a half of its f32 encoding (VOP3P mix and packed sources).
pub(crate) fn mix_half_const(op: u16) -> Option<f32> {
    const C: [f32; 9] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.159_154_94];
    (240..=248).contains(&op).then(|| C[(op - 240) as usize])
}

/// Packed-math source `k`'s low or high f16 half as a value of `ty` ([`f16_ty`]'s): the half op_sel (low result) or
/// op_sel_hi (high result) picks (VOP3P; VOP2 takes each source's matching half), negated by
/// neg / neg_hi. An inline constant is its f16 value in the low half and zero in the high one
/// (compilers clear op_sel_hi to use it twice; UE5's upscaler adds {-2.0, 0} with one).
fn pk_src(tr: &mut T, ins: &Inst, v: &V, k: usize, hi: bool, ty: Word) -> R<Word> {
    const HALF_CONSTS: [u32; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
    let op = v.src[k];
    let raw = match op {
        240..=248 => {
            tr.u(HALF_CONSTS[(op - 240) as usize])
        }
        _ => usrc(tr, ins, v, k)?,
    };
    let sel = if !v.vop3p {
        hi
    } else if hi {
        v.opsel_hi >> k & 1 != 0
    } else {
        v.opsel >> k & 1 != 0
    };
    let mut x = half_as(tr, ty, raw, sel)?;
    let neg = if hi { v.neg_hi } else { v.neg };
    if v.vop3p && neg >> k & 1 != 0 {
        x = e(tr.b.f_negate(ty, None, x))?;
    }
    Ok(x)
}

/// Packed-math source `k`'s low or high 16-bit half as a 32-bit integer (zero- or
/// sign-extended), the half chosen as by [`pk_src`]. neg / neg_hi flip the half's top bit here too:
/// compilers write the constants -1 and -1024 as a negated 0x7FFF and 0x7C00 (UE5's motion pass
/// makes its +1 / -1 signs so; without the flip they were -32767 and +32767).
fn pk_isrc(tr: &mut T, ins: &Inst, v: &V, k: usize, hi: bool, signed: bool) -> R<Word> {
    let u = tr.t.u32;
    let raw = usrc(tr, ins, v, k)?;
    let sel = if !v.vop3p {
        hi
    } else if hi {
        v.opsel_hi >> k & 1 != 0
    } else {
        v.opsel >> k & 1 != 0
    };
    let neg = if hi { v.neg_hi } else { v.neg };
    let raw = if v.vop3p && neg >> k & 1 != 0 {
        let top = tr.u(if sel { 0x8000_0000 } else { 0x8000 });
        e(tr.b.bitwise_xor(u, None, raw, top))?
    } else {
        raw
    };
    let at = tr.u(if sel { 16 } else { 0 });
    let w = tr.u(16);
    if signed {
        e(tr.b.bit_field_s_extract(u, None, raw, at, w))
    } else {
        e(tr.b.bit_field_u_extract(u, None, raw, at, w))
    }
}

/// Writes a 16-bit result: the low half of the destination, or the high half
/// with VOP3 op_sel[3]; gfx10 16-bit instructions keep the other half.
fn out16(tr: &mut T, v: &V, x: Word) -> R<()> {
    let u = tr.t.u32;
    let m = tr.u(0xFFFF);
    let x = e(tr.b.bitwise_and(u, None, x, m))?;
    if v.sdwa.is_some() {
        return uout(tr, v, x);
    }
    let old = tr.vreg(v.dst as u32)?;
    let r = if v.opsel & 8 != 0 {
        let k16 = tr.u(16);
        let hi = e(tr.b.shift_left_logical(u, None, x, k16))?;
        let lo = e(tr.b.bitwise_and(u, None, old, m))?;
        e(tr.b.bitwise_or(u, None, lo, hi))?
    } else {
        let mh = tr.u(0xFFFF_0000);
        let hi = e(tr.b.bitwise_and(u, None, old, mh))?;
        e(tr.b.bitwise_or(u, None, hi, x))?
    };
    uout(tr, v, r)
}

/// The f32 bits of the f64 with bits (lo, hi), rounded to nearest even: infinity past the
/// largest f32, subnormal or zero results below the smallest normal, a quiet NaN of the same
/// sign for a NaN. f64 subnormals (below 2^-1022) round to a signed zero.
fn f64_bits_to_f32(tr: &mut T, lo: Word, hi: Word) -> R<Word> {
    let (u, bt, u64t) = (tr.t.u32, tr.t.bool_, tr.t.u64);
    let i = tr.t.i32;
    let k31 = tr.u(0x8000_0000);
    let sign = e(tr.b.bitwise_and(u, None, hi, k31))?;
    let k20 = tr.u(20);
    let kexp = tr.u(0x7FF);
    let eh = e(tr.b.shift_right_logical(u, None, hi, k20))?;
    let e64 = e(tr.b.bitwise_and(u, None, eh, kexp))?;
    // The significand with its implicit bit (absent for zero and subnormals).
    let bits = to64(tr, lo, hi)?;
    let fracm = tr.u64c((1u64 << 52) - 1);
    let frac = e(tr.b.bitwise_and(u64t, None, bits, fracm))?;
    let z32 = tr.u(0);
    let normal64 = e(tr.b.i_not_equal(bt, None, e64, z32))?;
    let imp = tr.u64c(1u64 << 52);
    let z64 = tr.u64c(0);
    let implicit = e(tr.b.select(u64t, None, normal64, imp, z64))?;
    let mant = e(tr.b.bitwise_or(u64t, None, frac, implicit))?;
    // The f32 exponent field, signed: e64 - 1023 + 127.
    let e64i = tr.to_i(e64)?;
    let k896 = tr.i(896);
    let e32 = e(tr.b.i_sub(i, None, e64i, k896))?;
    let one_i = tr.i(1);
    let normal = e(tr.b.s_greater_than_equal(bt, None, e32, one_i))?;
    // Shift: 29 for a normal result, 30 - e32 for a subnormal one, at most 63 (all lost).
    let k30 = tr.i(30);
    let sub_shift = e(tr.b.i_sub(i, None, k30, e32))?;
    let k29 = tr.i(29);
    let shift = e(tr.b.select(i, None, normal, k29, sub_shift))?;
    let k63 = tr.i(63);
    let shift = tr.glsl2(i, GLOp::SMin, shift, k63)?;
    let shift = tr.to_u(shift)?;
    let q = e(tr.b.shift_right_logical(u64t, None, mant, shift))?;
    let one64 = tr.u64c(1);
    let below = e(tr.b.shift_left_logical(u64t, None, one64, shift))?;
    let low_mask = e(tr.b.i_sub(u64t, None, below, one64))?;
    let rem = e(tr.b.bitwise_and(u64t, None, mant, low_mask))?;
    let one_u = tr.u(1);
    let sm1 = e(tr.b.i_sub(u, None, shift, one_u))?;
    let half = e(tr.b.shift_left_logical(u64t, None, one64, sm1))?;
    let q_odd = e(tr.b.bitwise_and(u64t, None, q, one64))?;
    let odd = e(tr.b.i_not_equal(bt, None, q_odd, z64))?;
    let gt = e(tr.b.u_greater_than(bt, None, rem, half))?;
    let eq = e(tr.b.i_equal(bt, None, rem, half))?;
    let tie_up = e(tr.b.logical_and(bt, None, eq, odd))?;
    let up = e(tr.b.logical_or(bt, None, gt, tie_up))?;
    let up = e(tr.b.select(u, None, up, one_u, z32))?;
    let q32 = e(tr.b.u_convert(u, None, q))?;
    // A normal result: (e32 - 1) << 23 plus q, whose bit 23 is the implicit one.
    let em1 = e(tr.b.i_sub(i, None, e32, one_i))?;
    let em1 = tr.to_u(em1)?;
    let k23 = tr.u(23);
    let ef = e(tr.b.shift_left_logical(u, None, em1, k23))?;
    let ef = e(tr.b.select(u, None, normal, ef, z32))?;
    let field = e(tr.b.i_add(u, None, ef, q32))?;
    let field = e(tr.b.i_add(u, None, field, up))?;
    // Overflow, infinity and NaN.
    let inf = tr.u(0x7F80_0000);
    let k255 = tr.i(255);
    let over = e(tr.b.s_greater_than_equal(bt, None, e32, k255))?;
    let field = e(tr.b.select(u, None, over, inf, field))?;
    let special = e(tr.b.i_equal(bt, None, e64, kexp))?;
    let fz = e(tr.b.i_not_equal(bt, None, frac, z64))?;
    let qnan = tr.u(0x7FC0_0000);
    let sp = e(tr.b.select(u, None, fz, qnan, inf))?;
    let field = e(tr.b.select(u, None, special, sp, field))?;
    e(tr.b.bitwise_or(u, None, field, sign))
}

/// 64-bit vector source (VGPR pair, SGPR pair or constant).
fn vsrc64(tr: &mut T, ins: &Inst, op: u16) -> R<(Word, Word)> {
    if op >= 256 {
        let r = (op - 256) as u32;
        return Ok((tr.vreg(r)?, tr.vreg(r + 1)?));
    }
    s64(tr, ins, op)
}

/// The f64 value of source `k` (`f64_op`): a VGPR or SGPR pair; an inline integer constant
/// sign-extended to 64 bits (read as a double's bits, as the hardware does), an inline float
/// constant as that double, a literal as the high dword (the low one zero); then abs and neg.
fn f64src(tr: &mut T, ins: &Inst, v: &V, k: usize) -> R<Word> {
    let op = v.src[k];
    let f64t = tr.b.type_float(64, None);
    let (lo, hi) = match op {
        240..=248 => {
            let x: f64 = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.15915494309189535][(op - 240) as usize];
            let b = x.to_bits();
            (tr.u(b as u32), tr.u((b >> 32) as u32))
        }
        255 => {
            let l = tr.operand(ins, op)?;
            (tr.u(0), l)
        }
        _ => vsrc64(tr, ins, op)?,
    };
    let w = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    let mut x = e(tr.b.bitcast(f64t, None, w))?;
    if v.abs >> k & 1 != 0 {
        x = tr.glsl1(f64t, GLOp::FAbs, x)?;
    }
    if v.neg >> k & 1 != 0 {
        x = e(tr.b.f_negate(f64t, None, x))?;
    }
    Ok(x)
}

/// f64 VALU operations (`super::float64`): sources as doubles (`f64src`; 32-bit ones for the
/// conversions from i32 / u32 / f32), the double result (clamped to [0, 1] with the clamp bit)
/// to the destination pair, or a 32-bit one for the conversions to integers (saturating, NaN 0,
/// as the hardware's).
fn f64_op(tr: &mut T, ins: &Inst, v: &V, name: &str) -> R<()> {
    tr.b.capability(spirv::Capability::Float64);
    let (u, i) = (tr.t.u32, tr.t.i32);
    let f64t = tr.b.type_float(64, None);
    let cf = |tr: &mut T, x: f64| tr.b.constant_bit64(f64t, x.to_bits());
    let r = match name {
        "v_cvt_f64_i32" => {
            let a = usrc(tr, ins, v, 0)?;
            let a = tr.to_i(a)?;
            e(tr.b.convert_s_to_f(f64t, None, a))?
        }
        "v_cvt_f64_u32" => {
            let a = usrc(tr, ins, v, 0)?;
            e(tr.b.convert_u_to_f(f64t, None, a))?
        }
        "v_cvt_f64_f32" => {
            let a = fsrc(tr, ins, v, 0)?;
            e(tr.b.f_convert(f64t, None, a))?
        }
        "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
            let a = f64src(tr, ins, v, 0)?;
            let signed = name == "v_cvt_i32_f64";
            let (lo, hi) = if signed { (i32::MIN as f64, i32::MAX as f64) } else { (0.0, u32::MAX as f64) };
            let (klo, khi) = (cf(tr, lo), cf(tr, hi));
            let c = tr.glsl3(f64t, GLOp::FClamp, a, klo, khi)?;
            let r = if signed {
                let x = e(tr.b.convert_f_to_s(i, None, c))?;
                tr.to_u(x)?
            } else {
                e(tr.b.convert_f_to_u(u, None, c))?
            };
            let bt = tr.t.bool_;
            let nan = e(tr.b.is_nan(bt, None, a))?;
            let z = tr.u(0);
            let r = e(tr.b.select(u, None, nan, z, r))?;
            return uout(tr, v, r);
        }
        _ => {
            let a = f64src(tr, ins, v, 0)?;
            match name {
                "v_rcp_f64" => {
                    let one = cf(tr, 1.0);
                    e(tr.b.f_div(f64t, None, one, a))?
                }
                "v_rsq_f64" => tr.glsl1(f64t, GLOp::InverseSqrt, a)?,
                "v_sqrt_f64" => tr.glsl1(f64t, GLOp::Sqrt, a)?,
                "v_trunc_f64" => tr.glsl1(f64t, GLOp::Trunc, a)?,
                "v_floor_f64" => tr.glsl1(f64t, GLOp::Floor, a)?,
                "v_ceil_f64" => tr.glsl1(f64t, GLOp::Ceil, a)?,
                "v_rndne_f64" => tr.glsl1(f64t, GLOp::RoundEven, a)?,
                "v_fract_f64" => {
                    let fl = tr.glsl1(f64t, GLOp::Floor, a)?;
                    let d = e(tr.b.f_sub(f64t, None, a, fl))?;
                    let below = cf(tr, f64::from_bits(0x3FEF_FFFF_FFFF_FFFF));
                    tr.glsl2(f64t, GLOp::FMin, d, below)?
                }
                _ => {
                    let b = f64src(tr, ins, v, 1)?;
                    match name {
                        "v_mul_f64" => e(tr.b.f_mul(f64t, None, a, b))?,
                        "v_add_f64" => e(tr.b.f_add(f64t, None, a, b))?,
                        "v_min_f64" => tr.glsl2(f64t, GLOp::NMin, a, b)?,
                        "v_max_f64" => tr.glsl2(f64t, GLOp::NMax, a, b)?,
                        _ => {
                            let c = f64src(tr, ins, v, 2)?;
                            tr.glsl3(f64t, GLOp::Fma, a, b, c)?
                        }
                    }
                }
            }
        }
    };
    let r = if v.clamp {
        let (z, one) = (cf(tr, 0.0), cf(tr, 1.0));
        tr.glsl3(f64t, GLOp::FClamp, r, z, one)?
    } else {
        r
    };
    let p = e(tr.b.bitcast(tr.t.v2u, None, r))?;
    let en = write_enable(tr, v)?;
    for k in 0..2u32 {
        let x = e(tr.b.composite_extract(u, None, p, [k]))?;
        let old = tr.vreg(v.dst as u32 + k)?;
        let nv = e(tr.b.select(u, None, en, x, old))?;
        tr.set_vreg_raw(v.dst as u32 + k, nv)?;
    }
    Ok(())
}

/// Lane write enable: EXEC bit and DPP validity.
fn write_enable(tr: &mut T, v: &V) -> R<Word> {
    let act = tr.active()?;
    match v.dpp {
        Some((_, en)) => e(tr.b.logical_and(tr.t.bool_, None, act, en)),
        None => Ok(act),
    }
}

/// Writes a 32-bit result to the VGPR destination (SDWA destination
/// selection, lane predicate).
fn uout(tr: &mut T, v: &V, x: Word) -> R<()> {
    let u = tr.t.u32;
    let mut x = x;
    if let Some(s) = v.sdwa {
        if s.dst_sel != 6 {
            let (off, w) = if s.dst_sel < 4 { (s.dst_sel * 8, 8) } else { ((s.dst_sel - 4) * 16, 16) };
            let mask = ((1u64 << w) - 1) as u32;
            let km = tr.u(mask);
            let ko = tr.u(off);
            let field = e(tr.b.bitwise_and(u, None, x, km))?;
            let placed = e(tr.b.shift_left_logical(u, None, field, ko))?;
            x = match s.dst_unused {
                2 => {
                    // preserve the other bits of the destination
                    let old = tr.vreg(v.dst as u32)?;
                    let hole = tr.u(!(mask << off));
                    let kept = e(tr.b.bitwise_and(u, None, old, hole))?;
                    e(tr.b.bitwise_or(u, None, kept, placed))?
                }
                1 => {
                    // sign-extend the field into the bits above it
                    let z = tr.u(0);
                    let kw = tr.u(w);
                    let sx = e(tr.b.bit_field_s_extract(u, None, x, z, kw))?;
                    let sxp = e(tr.b.shift_left_logical(u, None, sx, ko))?;
                    let low = tr.u(((1u64 << off) - 1) as u32);
                    let sxp_hi = {
                        let nl = e(tr.b.not(u, None, low))?;
                        e(tr.b.bitwise_and(u, None, sxp, nl))?
                    };
                    sxp_hi
                }
                _ => placed,
            };
        }
    }
    // Inside a lane guard the lane is active (and DPP never is).
    if tr.lane_guard && v.dpp.is_none() {
        return tr.set_vreg_raw(v.dst as u32, x);
    }
    let en = write_enable(tr, v)?;
    let old = tr.vreg(v.dst as u32)?;
    let nv = e(tr.b.select(u, None, en, x, old))?;
    tr.set_vreg_raw(v.dst as u32, nv)
}

/// Writes a float result with output modifiers.
fn fout(tr: &mut T, v: &V, x: Word) -> R<()> {
    let mut x = x;
    let k = match v.omod {
        1 => Some(2.0),
        2 => Some(4.0),
        3 => Some(0.5),
        _ => None,
    };
    if let Some(k) = k {
        let kk = tr.f(k);
        x = e(tr.b.f_mul(tr.t.f32, None, x, kk))?;
    }
    if v.clamp {
        let z = tr.f(0.0);
        let o = tr.f(1.0);
        x = tr.glsl3(tr.t.f32, GLOp::NClamp, x, z, o)?;
    }
    let u = tr.to_u(x)?;
    uout(tr, v, u)
}

/// Writes a per-lane boolean as a lane mask (see `T::lane_mask`) to an SGPR
/// pair (VCC or an explicit destination; one SGPR in wave32).
fn write_mask(tr: &mut T, ins: &Inst, sdst: u16, c: Word) -> R<()> {
    let (lo, hi) = tr.lane_mask(ins.pc, c)?;
    tr.set_sreg(sdst as u32, lo)?;
    if tr.spec.wave64 {
        tr.set_sreg(sdst as u32 + 1, hi)?;
    }
    Ok(())
}

/// Lane bit of a mask operand (VCC or an SGPR pair).
fn read_mask(tr: &mut T, ins: &Inst, op: u16) -> R<Word> {
    let (lo, hi) = if tr.spec.wave64 { s64(tr, ins, op)? } else { (tr.operand(ins, op)?, tr.u(0)) };
    tr.mask_bit(lo, hi)
}

fn fcmp(tr: &mut T, a: Word, b: Word, c: &str) -> R<Option<Word>> {
    let bt = tr.t.bool_;
    Ok(Some(match c {
        "f" => tr.bool_c(false),
        "lt" => e(tr.b.f_ord_less_than(bt, None, a, b))?,
        "eq" => e(tr.b.f_ord_equal(bt, None, a, b))?,
        "le" => e(tr.b.f_ord_less_than_equal(bt, None, a, b))?,
        "gt" => e(tr.b.f_ord_greater_than(bt, None, a, b))?,
        "lg" if native(Native::Compare) => e(tr.b.f_ord_not_equal(bt, None, a, b))?,
        // (Each operand compared with itself: the driver keeps these, the conformance cases show.)
        "o" | "u" if native(Native::Compare) => {
            let mut ordered = e(tr.b.f_ord_equal(bt, None, a, a))?;
            if a != b {
                let bb = e(tr.b.f_ord_equal(bt, None, b, b))?;
                ordered = e(tr.b.logical_and(bt, None, ordered, bb))?;
            }
            if c == "o" { ordered } else { e(tr.b.logical_not(bt, None, ordered))? }
        }
        // Ordered not-equal as less-or-greater (the same for every input, NaN and +-0
        // included): SPIRV-Cross writes OpFOrdNotEqual as MSL's `!=`, true for a NaN.
        "lg" => {
            let lt = e(tr.b.f_ord_less_than(bt, None, a, b))?;
            let gt = e(tr.b.f_ord_greater_than(bt, None, a, b))?;
            e(tr.b.logical_or(bt, None, lt, gt))?
        }
        "ge" => e(tr.b.f_ord_greater_than_equal(bt, None, a, b))?,
        // (Ordered / unordered from the bits, `nan_bits`: v_cmp_u x, x is the title's NaN test,
        // and `OpUnordered` may be folded as `OpIsNan` may.)
        "o" | "u" => {
            let na = nan_bits(tr, a)?;
            let nb = nan_bits(tr, b)?;
            let un = e(tr.b.logical_or(bt, None, na, nb))?;
            if c == "u" {
                un
            } else {
                e(tr.b.logical_not(bt, None, un))?
            }
        }
        "nge" => e(tr.b.f_unord_less_than(bt, None, a, b))?,
        "nlg" => e(tr.b.f_unord_equal(bt, None, a, b))?,
        "ngt" => e(tr.b.f_unord_less_than_equal(bt, None, a, b))?,
        "nle" => e(tr.b.f_unord_greater_than(bt, None, a, b))?,
        "neq" => e(tr.b.f_unord_not_equal(bt, None, a, b))?,
        "nlt" => e(tr.b.f_unord_greater_than_equal(bt, None, a, b))?,
        "tru" => tr.bool_c(true),
        _ => return Ok(None),
    }))
}

/// v_cmp_class_f32 inspects the encoding, including subnormals and both NaN
/// classes. Floating comparisons can flush subnormals and, without float-controls
/// preservation, need not distinguish NaNs. Do not implement a bit classification
/// with floating arithmetic (the fog history rejection tests mask 56).
/// `half`: v_cmp_class_f16, `raw` a half in the low bits (one widened to f32 has no subnormals).
fn fclass_bits(b: &mut rspirv::dr::Builder, u: Word, bt: Word, raw: Word, mask: Word, half: bool) -> R<Word> {
    let [sign, inf, min_normal, quiet_bit] = if half { [0x8000, 0x7c00, 0x0400, 0x0200] } else { [0x8000_0000, 0x7f80_0000, 0x0080_0000, 0x0040_0000] };
    let zero = b.constant_bit32(u, 0);
    let magnitude = b.constant_bit32(u, sign - 1);
    let sign = b.constant_bit32(u, sign);
    let inf = b.constant_bit32(u, inf);
    let min_normal = b.constant_bit32(u, min_normal);
    let quiet_bit = b.constant_bit32(u, quiet_bit);
    let abs = e(b.bitwise_and(u, None, raw, magnitude))?;
    let sign = e(b.bitwise_and(u, None, raw, sign))?;
    let neg = e(b.i_not_equal(bt, None, sign, zero))?;
    let nan = e(b.u_greater_than(bt, None, abs, inf))?;
    let isinf = e(b.i_equal(bt, None, abs, inf))?;
    let iszero = e(b.i_equal(bt, None, abs, zero))?;
    let small = e(b.u_less_than(bt, None, abs, min_normal))?;
    let quiet = e(b.bitwise_and(u, None, raw, quiet_bit))?;
    let quiet = e(b.i_not_equal(bt, None, quiet, zero))?;
    // Pick one of the ten ISA class bits, then test the requested mask.
    let mut class_bit = |negative, positive| {
        let n = b.constant_bit32(u, 1u32 << negative);
        let p = b.constant_bit32(u, 1u32 << positive);
        e(b.select(u, None, neg, n, p))
    };
    let normal_class = class_bit(3, 8)?;
    let denorm_class = class_bit(4, 7)?;
    let zero_class = class_bit(5, 6)?;
    let inf_class = class_bit(2, 9)?;
    let snan = b.constant_bit32(u, 1);
    let qnan = b.constant_bit32(u, 2);
    let nan_class = e(b.select(u, None, quiet, qnan, snan))?;
    let class = e(b.select(u, None, small, denorm_class, normal_class))?;
    let class = e(b.select(u, None, iszero, zero_class, class))?;
    let class = e(b.select(u, None, isinf, inf_class, class))?;
    let class = e(b.select(u, None, nan, nan_class, class))?;
    let selected = e(b.bitwise_and(u, None, mask, class))?;
    e(b.i_not_equal(bt, None, selected, zero))
}

/// Masks of the lanes below this one (lo, hi) for v_mbcnt.
pub(super) fn lane_masks(tr: &mut T) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let lane = tr.lane()?;
    let one = tr.u(1);
    let k32 = tr.u(32);
    let k31 = tr.u(31);
    let lo_full = e(tr.b.u_greater_than_equal(bt, None, lane, k32))?;
    let shl = e(tr.b.bitwise_and(u, None, lane, k31))?;
    let m = e(tr.b.shift_left_logical(u, None, one, shl))?;
    let m = e(tr.b.i_sub(u, None, m, one))?;
    let all = tr.u(u32::MAX);
    let lo = e(tr.b.select(u, None, lo_full, all, m))?;
    let z = tr.u(0);
    let hi = e(tr.b.select(u, None, lo_full, m, z))?;
    Ok((lo, hi))
}

/// DX9-style multiply: 0 * anything = 0.
fn legacy_mul(tr: &mut T, a: Word, b: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let z = tr.f(0.0);
    let az = e(tr.b.f_ord_equal(bt, None, a, z))?;
    let bz = e(tr.b.f_ord_equal(bt, None, b, z))?;
    let any = e(tr.b.logical_or(bt, None, az, bz))?;
    let m = e(tr.b.f_mul(f, None, a, b))?;
    e(tr.b.select(f, None, any, z, m))
}

/// v_cube{id,sc,tc,ma}_f32.
fn cube_op(tr: &mut T, which: &str, x: Word, y: Word, z: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let ax = tr.glsl1(f, GLOp::FAbs, x)?;
    let ay = tr.glsl1(f, GLOp::FAbs, y)?;
    let az = tr.glsl1(f, GLOp::FAbs, z)?;
    let zero = tr.f(0.0);
    let zmaj = {
        let a = e(tr.b.f_ord_greater_than_equal(bt, None, az, ax))?;
        let b = e(tr.b.f_ord_greater_than_equal(bt, None, az, ay))?;
        e(tr.b.logical_and(bt, None, a, b))?
    };
    let ymaj = {
        let a = e(tr.b.f_ord_greater_than_equal(bt, None, ay, ax))?;
        let nz = e(tr.b.logical_not(bt, None, zmaj))?;
        e(tr.b.logical_and(bt, None, a, nz))?
    };
    let zneg = e(tr.b.f_ord_less_than(bt, None, z, zero))?;
    let yneg = e(tr.b.f_ord_less_than(bt, None, y, zero))?;
    let xneg = e(tr.b.f_ord_less_than(bt, None, x, zero))?;
    let nx = e(tr.b.f_negate(f, None, x))?;
    let ny = e(tr.b.f_negate(f, None, y))?;
    let nz = e(tr.b.f_negate(f, None, z))?;
    match which {
        "id" => {
            let (c0, c1, c2, c3, c4, c5) = (tr.f(0.0), tr.f(1.0), tr.f(2.0), tr.f(3.0), tr.f(4.0), tr.f(5.0));
            let zid = e(tr.b.select(f, None, zneg, c5, c4))?;
            let yid = e(tr.b.select(f, None, yneg, c3, c2))?;
            let xid = e(tr.b.select(f, None, xneg, c1, c0))?;
            let t = e(tr.b.select(f, None, ymaj, yid, xid))?;
            e(tr.b.select(f, None, zmaj, zid, t))
        }
        "sc" => {
            let zsc = e(tr.b.select(f, None, zneg, nx, x))?;
            let xsc = e(tr.b.select(f, None, xneg, z, nz))?;
            let t = e(tr.b.select(f, None, ymaj, x, xsc))?;
            e(tr.b.select(f, None, zmaj, zsc, t))
        }
        "tc" => {
            let ytc = e(tr.b.select(f, None, yneg, nz, z))?;
            let t = e(tr.b.select(f, None, ymaj, ytc, ny))?;
            e(tr.b.select(f, None, zmaj, ny, t))
        }
        _ => {
            let two = tr.f(2.0);
            let m = e(tr.b.select(f, None, ymaj, ay, ax))?;
            let m = e(tr.b.select(f, None, zmaj, az, m))?;
            e(tr.b.f_mul(f, None, m, two))
        }
    }
}

/// f16 half (0 low, 1 high) of a 32-bit value as f32.
pub(crate) fn half_to_f(tr: &mut T, raw: Word, hi: bool) -> R<Word> {
    let v = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, raw)?;
    e(tr.b.composite_extract(tr.t.f32, None, v, [hi as u32]))
}

/// f32 -> f16 bits as the hardware's format conversion makes them (buffer and
/// image stores through a 16-bit float format, d16 image data): rounded to
/// nearest even, but a finite value past the half range saturates to
/// +-65504 instead of becoming infinity (measured on AMD and Metal storage
/// and colour writes, 2026-12-11); infinity and NaN stay. `DS_TR_PKRTZ=0`
/// reverts to the plain pack, for A/B runs.
pub(crate) fn f_to_half_sat(tr: &mut T, x: Word) -> R<Word> {
    if !pkrtz_exact() {
        return f_to_half(tr, x);
    }
    let x = saturate_half_range(&mut tr.b, tr.glsl, (tr.t.f32, tr.t.bool_), x)?;
    f_to_half(tr, x)
}

/// x, or +-65504 for a finite x past it (NaN and infinity unchanged).
fn saturate_half_range(b: &mut rspirv::dr::Builder, glsl: Word, t: (Word, Word), x: Word) -> R<Word> {
    // (A clamp, and x itself where the compare fails: NaN and infinity. Three instructions on AMD;
    // the sign times the limit, chosen by two compares, took eight for every channel a program
    // reads into 16 bits.)
    let (f, bt) = t;
    let ax = e(b.ext_inst(f, None, glsl, GLOp::FAbs as u32, [rspirv::dr::Operand::IdRef(x)]))?;
    let inf = b.constant_bit32(f, f32::INFINITY.to_bits());
    let finite = e(b.f_ord_less_than(bt, None, ax, inf))?;
    let (low, high) = (b.constant_bit32(f, (-65504f32).to_bits()), b.constant_bit32(f, 65504f32.to_bits()));
    let clamped = e(b.ext_inst(f, None, glsl, GLOp::FClamp as u32, [x, low, high].map(rspirv::dr::Operand::IdRef)))?;
    e(b.select(f, None, finite, clamped, x))
}

static NATIVE_F16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The device converts f32 to f16 itself (Vulkan `shaderFloat16`): `f_to_half` uses OpFConvert
/// (a few instructions) instead of rounding in integer ops (~35: 16 ms a 4K pass of an fp16
/// heavy title shader, 2026-12-15). Set by the runtime before translating; `DS_TR_NATIVE_F16=0`
/// keeps the integer path (A/B runs).
pub fn set_native_f16(on: bool) {
    let on = on && std::env::var("DS_TR_NATIVE_F16").ok().as_deref() != Some("0");
    NATIVE_F16.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_native_f16`] is on (translations made with it differ: the runtime keys its
/// translation store by it).
pub fn native_f16() -> bool {
    NATIVE_F16.load(std::sync::atomic::Ordering::Relaxed)
}

/// The parts of [`set_native_float`], as `DS_TR_NATIVE_FLOAT`'s bits.
#[derive(Clone, Copy)]
enum Native {
    Compare = 1,
    Fma = 2,
    MinMax = 4,
    Fract = 8,
    Half = 16,
    /// Denormal inputs left to the instruction: of min and max.
    Flush = 32,
    /// f16 min3, max3 and med3.
    Trinary16 = 64,
    /// As `Flush`, of the multiply-add.
    FlushFma = 128,
    /// As `Flush`, of min3, max3 and med3.
    FlushThree = 256,
    /// f32 to 32-bit integers: the instruction saturates and gives 0 for a NaN, as the console's
    /// (its driver passes SPIR-V's conversions through; what those leave undefined past the range
    /// is then the instruction's). Seven instructions otherwise. Not among [`NATIVE_PARTS`] yet.
    /// Each needs its `NoContraction`: without it Mesa makes a truncation of `float(int(x))`,
    /// which keeps a NaN (until 2026-12-19 they had none).
    Convert = 512,
}

/// The parts used where nothing else is asked for: all.
const NATIVE_PARTS: u32 = 511;
/// The parts of a given set with its conversions' bit ([`native_float`]).
pub(super) const NATIVE_PARTS_CONVERT: u32 = NATIVE_PARTS | Native::Convert as u32;

static NATIVE_FLOAT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The device's float instructions are the console's own (AMD's, its driver in its default float
/// mode: f32 denormals flushed, f16 ones kept): min, max and med3 order zeros and NaNs, and fma
/// flushes denormal inputs, as the console's do. Then each is one instruction instead of the
/// steps other devices need to give the same result (~12 for an fma, ~28 for a med3), and f16
/// arithmetic (with `set_native_f16`) is done on halves instead of on their f32 widening. Set by
/// the runtime before translating.
///
/// [`NATIVE_PARTS_CONVERT`] by default; `DS_TR_NATIVE_FLOAT` names other parts ([`Native`]'s bits; 0: none, 511: without the conversions).
/// Until 2026-12-17 only min, max and the f16 parts were on: the medians left a UE5 title's races
/// black. Every one of these instructions needs its `NoContraction` (the end of the translation)
/// and only the medians of halves may be AMD's trinary extension's (`trinary`, `native_med3`).
pub fn set_native_float(on: bool) {
    // (With the conversions since 2026-12-20, `Native::Convert`: exact since their
    // `NoContraction`.)
    let parts = std::env::var("DS_TR_NATIVE_FLOAT").ok().and_then(|v| v.parse().ok()).unwrap_or(NATIVE_PARTS_CONVERT);
    NATIVE_FLOAT.store(if on { parts } else { 0 }, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's own native parts, on its thread.
    pub(super) static NATIVE_FLOAT_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Whether the conversions of floats to integers are left to the device ([`Native::Convert`]).
pub(super) fn native_convert() -> bool {
    native(Native::Convert)
}

/// The session's native parts (`DS_TR_NATIVE_FLOAT` on this device), whatever set is in force.
pub fn native_float_session() -> u32 {
    #[cfg(test)]
    if let Some(v) = NATIVE_FLOAT_HERE.with(|c| c.get()) {
        return v;
    }
    session_parts()
}

fn session_parts() -> u32 {
    #[cfg(test)]
    if let Some(v) = NATIVE_SESSION_HERE.with(|c| c.get()) {
        return v;
    }
    NATIVE_FLOAT.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// The session's parts for one test's thread (a given set still chooses its own).
    pub(crate) static NATIVE_SESSION_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The native parts ([`Native`]'s bits); translations with others differ.
pub fn native_float() -> u32 {
    #[cfg(test)]
    if let Some(v) = NATIVE_FLOAT_HERE.with(|c| c.get()) {
        return v;
    }
    let parts = session_parts();
    // (A given set, `Spec::tr_set`, where the device's instructions are on at all: the default
    // parts, and with its bit the conversions too, whatever `DS_TR_NATIVE_FLOAT` asked for at the
    // start: both sides of a comparison are what their sets say.)
    let set = crate::translate::tr_set_now();
    if parts == 0 || set & crate::translate::tr_set::GIVEN == 0 {
        parts
    } else if set & crate::translate::tr_set::NATIVE_FLOAT != 0 {
        NATIVE_PARTS | Native::Convert as u32
    } else {
        NATIVE_PARTS
    }
}

fn native(part: Native) -> bool {
    native_float() & part as u32 != 0
}

/// Three-operand min, max and median.
#[derive(Clone, Copy)]
enum Trinary {
    Min,
    Max,
    Mid,
}

/// Min3, max3 or the median of three of `ty`, as pairs of GLSL's NMin / NMax. The instructions of
/// SPV_AMD_shader_trinary_minmax leave a NaN operand undefined, and RADV compiles them without the module's NaN
/// rule or a `NoContraction` (its vtn_amd.c), so a NaN came through. The driver makes one
/// instruction of a pair where it can.
fn trinary(tr: &mut T, ty: Word, op: Trinary, a: Word, b: Word, c: Word) -> R<Word> {
    let pair = match op {
        Trinary::Min => GLOp::NMin,
        Trinary::Max => GLOp::NMax,
        Trinary::Mid => {
            let low = tr.glsl2(ty, GLOp::NMin, a, b)?;
            let high = tr.glsl2(ty, GLOp::NMax, a, b)?;
            let high = tr.glsl2(ty, GLOp::NMin, high, c)?;
            return tr.glsl2(ty, GLOp::NMax, low, high);
        }
    };
    let ab = tr.glsl2(ty, pair, a, b)?;
    tr.glsl2(ty, pair, ab, c)
}

/// A multiply-add rounded once, of `ty`. (GLSL's Fma may be split into a multiply and an add,
/// each rounded and its denormals flushed: RADV does so where nothing else keeps them together.
/// On halves that rounds twice, so there it is always the strict one; an f32 stand-in is exact.)
fn fma(tr: &mut T, ty: Word, a: Word, b: Word, c: Word) -> R<Word> {
    if !native(Native::Fma) && ty == tr.t.f32 {
        return tr.glsl3(ty, GLOp::Fma, a, b, c);
    }
    if !tr.strict_fma {
        tr.strict_fma = true;
        tr.b.extension("SPV_KHR_fma");
        tr.b.capability(rspirv::spirv::Capability::FMAKHR);
    }
    e(tr.b.fma_khr(ty, None, a, b, c))
}

/// Median of three of `ty` where float instructions are native: with a NaN among them the
/// smallest of the others, as [`fmed3`] (RDNA4's own gives another operand there).
///
/// Of halves it is AMD's own instruction, of f32 a pair ([`trinary`]); neither serves for both.
/// As pairs, the halves' medians made a UE5 title's walls brighten by 5% for single frames, always
/// at the same step of its 16-frame cycle (2026-12-17: in every race, and in none with the
/// instruction). The f32 instruction turns the same title's races black once denormals are left to
/// it. Alone in a program both forms give the console's result for every triple of NaN, zeros,
/// infinities, denormals and ordinary values (RX 9070 XT, RADV 26.3.2): what differs is what the
/// driver makes of them among a program's other instructions.
fn native_med3(tr: &mut T, ty: Word, a: Word, b: Word, c: Word) -> R<Word> {
    let bt = tr.t.bool_;
    let mid = if ty == tr.t.f32 {
        trinary(tr, ty, Trinary::Mid, a, b, c)?
    } else {
        const FMID3_AMD: u32 = 7;
        let set = tr.trinary_set();
        e(tr.b.ext_inst(ty, None, set, FMID3_AMD, [a, b, c].map(rspirv::dr::Operand::IdRef)))?
    };
    let least = trinary(tr, ty, Trinary::Min, a, b, c)?;
    let mut ordered = e(tr.b.f_ord_equal(bt, None, a, a))?;
    for x in [b, c] {
        let x = e(tr.b.f_ord_equal(bt, None, x, x))?;
        ordered = e(tr.b.logical_and(bt, None, ordered, x))?;
    }
    e(tr.b.select(ty, None, ordered, mid, least))
}

/// The type f16 instructions compute in: the device's f16 where its arithmetic is the console's,
/// else f32 (the exact widening, the result rounded once).
fn f16_ty(tr: &mut T) -> Word {
    if native(Native::Half) && native_f16() {
        tr.b.capability(rspirv::spirv::Capability::Float16);
        tr.b.type_float(16, None)
    } else {
        tr.t.f32
    }
}

/// `x` as a constant of `ty` ([`f16_ty`]'s).
fn f16_const(tr: &mut T, ty: Word, x: f32) -> Word {
    if ty == tr.t.f32 {
        return tr.f(x);
    }
    tr.b.constant_bit32(ty, half_bits(x))
}

/// The f16 encoding of a constant f16 holds exactly (or of 1/(2*pi), rounded).
fn half_bits(x: f32) -> u32 {
    let b = x.to_bits();
    let (s, a) = (b >> 16 & 0x8000, b & 0x7FFF_FFFF);
    if a == 0 { s } else { s | ((a - 0x3800_0000 + 0x1000) >> 13) }
}

/// The low or high half of `raw` as a value of `ty` ([`f16_ty`]'s).
fn half_as(tr: &mut T, ty: Word, raw: Word, hi: bool) -> R<Word> {
    if ty == tr.t.f32 {
        return half_to_f(tr, raw, hi);
    }
    let h2 = tr.b.type_vector(ty, 2);
    let v = e(tr.b.bitcast(h2, None, raw))?;
    e(tr.b.composite_extract(ty, None, v, [hi as u32]))
}

/// The dword of two halves, values of `ty` ([`f16_ty`]'s).
fn halves_to_u(tr: &mut T, ty: Word, lo: Word, hi: Word) -> R<Word> {
    let u = tr.t.u32;
    if ty == tr.t.f32 {
        let (lo, hi) = (f_to_half(tr, lo)?, f_to_half(tr, hi)?);
        let k16 = tr.u(16);
        let hi = e(tr.b.shift_left_logical(u, None, hi, k16))?;
        return e(tr.b.bitwise_or(u, None, lo, hi));
    }
    let h2 = tr.b.type_vector(ty, 2);
    let pair = e(tr.b.composite_construct(h2, None, [lo, hi]))?;
    e(tr.b.bitcast(u, None, pair))
}

/// f32 -> f16 bits in the low 16 bits (high bits zero), rounded to nearest even as
/// V_CVT_F16_F32 and every f16 ALU result are (f16 denormals kept, a finite value past
/// 65520 infinity, NaN quiet with its top payload bits). Done in integer ops: GLSL's
/// packHalf2x16 leaves the rounding open, and RADV rounds it toward zero (the fp16
/// conformance cases on the rig, 2026-12-14: 1.0 came out 0x3bff), which biases every
/// f16 result low.
pub(crate) fn f_to_half(tr: &mut T, x: Word) -> R<Word> {
    if native_f16() {
        // The device's own conversion (Float16): V_CVT_F16_F32, round to nearest even.
        tr.b.capability(rspirv::spirv::Capability::Float16);
        let h = tr.b.type_float(16, None);
        let h2 = tr.b.type_vector(h, 2);
        let v = e(tr.b.f_convert(h, None, x))?;
        let z = tr.b.constant_bit32(h, 0);
        let pair = e(tr.b.composite_construct(h2, None, [v, z]))?;
        return e(tr.b.bitcast(tr.t.u32, None, pair));
    }
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let bits = tr.to_u(x)?;
    let (k16, k13, k23) = (tr.u(16), tr.u(13), tr.u(23));
    let sign = e(tr.b.shift_right_logical(u, None, bits, k16))?;
    let m8000 = tr.u(0x8000);
    let sign = e(tr.b.bitwise_and(u, None, sign, m8000))?;
    let mabs = tr.u(0x7FFF_FFFF);
    let a = e(tr.b.bitwise_and(u, None, bits, mabs))?;
    // Normal halves: rebias the exponent, round the 13 dropped bits to nearest even;
    // past the range this reaches 0x7C00 or beyond, clamped to infinity.
    let rebias = tr.u(0x3800_0000);
    let n = e(tr.b.i_sub(u, None, a, rebias))?;
    let one = tr.u(1);
    let lsb = e(tr.b.shift_right_logical(u, None, a, k13))?;
    let lsb = e(tr.b.bitwise_and(u, None, lsb, one))?;
    let fff = tr.u(0xFFF);
    let n = e(tr.b.i_add(u, None, n, fff))?;
    let n = e(tr.b.i_add(u, None, n, lsb))?;
    let n = e(tr.b.shift_right_logical(u, None, n, k13))?;
    let inf = tr.u(0x7C00);
    let n = tr.glsl2(u, GLOp::UMin, n, inf)?;
    // Denormal halves (|x| < 2^-14): the 24-bit significand shifted down by 126 - exponent
    // (14..25; 25 leaves nothing), rounded to nearest even.
    let ex = e(tr.b.shift_right_logical(u, None, a, k23))?;
    let k126 = tr.u(126);
    let sh = e(tr.b.i_sub(u, None, k126, ex))?;
    let (k14, k25) = (tr.u(14), tr.u(25));
    let sh = tr.glsl3(u, GLOp::UClamp, sh, k14, k25)?;
    let (mm, hid) = (tr.u(0x7F_FFFF), tr.u(0x80_0000));
    let m = e(tr.b.bitwise_and(u, None, a, mm))?;
    let m = e(tr.b.bitwise_or(u, None, m, hid))?;
    let q = e(tr.b.shift_right_logical(u, None, m, sh))?;
    let back = e(tr.b.shift_left_logical(u, None, q, sh))?;
    let rem = e(tr.b.i_sub(u, None, m, back))?;
    let sh1 = e(tr.b.i_sub(u, None, sh, one))?;
    let half = e(tr.b.shift_left_logical(u, None, one, sh1))?;
    let qodd = e(tr.b.bitwise_and(u, None, q, one))?;
    let rem2 = e(tr.b.i_add(u, None, rem, qodd))?;
    let up = e(tr.b.u_greater_than(bt, None, rem2, half))?;
    let z = tr.u(0);
    let inc = e(tr.b.select(u, None, up, one, z))?;
    let d = e(tr.b.i_add(u, None, q, inc))?;
    let min_normal = tr.u(0x3880_0000);
    let small = e(tr.b.u_less_than(bt, None, a, min_normal))?;
    let r = e(tr.b.select(u, None, small, d, n))?;
    // NaN: quiet, top payload bits kept.
    let finf = tr.u(0x7F80_0000);
    let nan = e(tr.b.u_greater_than(bt, None, a, finf))?;
    let pay = e(tr.b.shift_right_logical(u, None, a, k13))?;
    let m3ff = tr.u(0x3FF);
    let pay = e(tr.b.bitwise_and(u, None, pay, m3ff))?;
    let q7e = tr.u(0x7E00);
    let pay = e(tr.b.bitwise_or(u, None, pay, q7e))?;
    let r = e(tr.b.select(u, None, nan, pay, r))?;
    e(tr.b.bitwise_or(u, None, r, sign))
}

// ---------------------------------------------------------------------------
// Vector

/// V_MED3_F32 / V_MED3_F16 as the hardware does it (AMD's RDNA2 ISA reference): with a NaN
/// among the inputs the result is V_MIN3 of them, the smallest of the others; else the median.
/// The median of NMin/NMax alone gave the first input's partner (a NaN first or second) or the
/// larger of the first two (a NaN third): the fog's slice clamp med3(71.0, x, 0) made a NaN x
/// slice 71 where the console makes it 0.
/// An f32 min / max input: a denormal flushed to a zero of its sign (the hardware flushes min /
/// max / med3 inputs under the titles' FLOAT_MODE; Metal's min and max keep them).
fn flush_in(tr: &mut T, x: Word, of: Native) -> R<Word> {
    if native(of) {
        return Ok(x);
    }
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let bits = tr.to_u(x)?;
    let (ke, ks, z) = (tr.u(0x7F80_0000), tr.u(0x8000_0000), tr.u(0));
    let exp = e(tr.b.bitwise_and(u, None, bits, ke))?;
    let den = e(tr.b.i_equal(bt, None, exp, z))?;
    let sign = e(tr.b.bitwise_and(u, None, bits, ks))?;
    let r = e(tr.b.select(u, None, den, sign, bits))?;
    tr.to_f(r)
}

/// f32 min (`max` false) / max as the hardware orders them: a NaN operand gives the other
/// (IEEE_MODE off), and -0 is below +0 (GLSL's NMin / NMax may return either zero): equal
/// operands give the OR (min) / AND (max) of their bits.
fn fminmax(tr: &mut T, a: Word, b: Word, max: bool) -> R<Word> {
    let (f, u, bt) = (tr.t.f32, tr.t.u32, tr.t.bool_);
    let m = tr.glsl2(f, if max { GLOp::NMax } else { GLOp::NMin }, a, b)?;
    if native(Native::MinMax) {
        return Ok(m);
    }
    let eq = e(tr.b.f_ord_equal(bt, None, a, b))?;
    let (ab, bb) = (tr.to_u(a)?, tr.to_u(b)?);
    let z = if max { e(tr.b.bitwise_and(u, None, ab, bb))? } else { e(tr.b.bitwise_or(u, None, ab, bb))? };
    let z = tr.to_f(z)?;
    e(tr.b.select(f, None, eq, z, m))
}

fn fmed3(tr: &mut T, a: Word, b: Word, c: Word) -> R<Word> {
    let f = tr.t.f32;
    if native(Native::MinMax) {
        return native_med3(tr, f, a, b, c);
    }
    let mn = fminmax(tr, a, b, false)?;
    let mx = fminmax(tr, a, b, true)?;
    let m2 = fminmax(tr, mx, c, false)?;
    let med = fminmax(tr, mn, m2, true)?;
    let min3 = fminmax(tr, mn, c, false)?;
    let bt = tr.t.bool_;
    let na = nan_bits(tr, a)?;
    let nb = nan_bits(tr, b)?;
    let nc = nan_bits(tr, c)?;
    let n1 = e(tr.b.logical_or(bt, None, na, nb))?;
    let n = e(tr.b.logical_or(bt, None, n1, nc))?;
    e(tr.b.select(f, None, n, min3, med))
}

/// Writes an f16 result (an f32 that came from f16 inputs, so exact) with output modifiers.
fn fout16(tr: &mut T, v: &V, x: Word) -> R<()> {
    let f = tr.t.f32;
    fout16_as(tr, v, x, f)
}

/// Writes an f16 result, a value of `ty` ([`f16_ty`]'s), with output modifiers.
fn fout16_as(tr: &mut T, v: &V, x: Word, ty: Word) -> R<()> {
    let mut x = x;
    let k = match v.omod {
        1 => Some(2.0),
        2 => Some(4.0),
        3 => Some(0.5),
        _ => None,
    };
    if let Some(k) = k {
        let kk = f16_const(tr, ty, k);
        x = e(tr.b.f_mul(ty, None, x, kk))?;
    }
    if v.clamp {
        let z = f16_const(tr, ty, 0.0);
        let o = f16_const(tr, ty, 1.0);
        x = tr.glsl3(ty, GLOp::NClamp, x, z, o)?;
    }
    if !(native(Native::Half) && native_f16()) {
        let h = f_to_half(tr, x)?;
        return out16(tr, v, h);
    }
    // The half goes into its place in the destination directly (an f32 rounded once first).
    let h = f16_ty(tr);
    if ty != h {
        x = e(tr.b.f_convert(h, None, x))?;
    }
    let h2 = tr.b.type_vector(h, 2);
    let u = tr.t.u32;
    let pair = if v.sdwa.is_some() {
        let z = f16_const(tr, h, 0.0);
        e(tr.b.composite_construct(h2, None, [x, z]))?
    } else {
        let old = tr.vreg(v.dst as u32)?;
        let old = e(tr.b.bitcast(h2, None, old))?;
        e(tr.b.composite_insert(h2, None, x, old, [(v.opsel & 8 != 0) as u32]))?
    };
    let r = e(tr.b.bitcast(u, None, pair))?;
    uout(tr, v, r)
}

pub fn vector(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.base_name().unwrap_or("");
    let v = prep(tr, ins)?;
    let f = tr.t.f32;
    let u = tr.t.u32;
    let i = tr.t.i32;
    let bt = tr.t.bool_;
    // Compares.
    if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
        let is_x = name.starts_with("v_cmpx_");
        let (cmp, ty) = rest.rsplit_once('_').unwrap_or(("", ""));
        let c = match (cmp, ty) {
            ("class", "f32") => {
                let a = bsrc(tr, ins, &v, 0)?;
                let m = usrc(tr, ins, &v, 1)?;
                Some(fclass_bits(&mut tr.b, u, bt, a, m, false)?)
            }
            ("class", "f16") => {
                // (abs and neg on the bits, as nothing else may change them.)
                let mut a = src16(tr, ins, &v, 0)?;
                if v.abs & 1 != 0 {
                    let k = tr.u(0x7fff);
                    a = e(tr.b.bitwise_and(u, None, a, k))?;
                }
                if v.neg & 1 != 0 {
                    let k = tr.u(0x8000);
                    a = e(tr.b.bitwise_xor(u, None, a, k))?;
                }
                let m = usrc(tr, ins, &v, 1)?;
                Some(fclass_bits(&mut tr.b, u, bt, a, m, true)?)
            }
            (_, "f32") => {
                let a = fsrc(tr, ins, &v, 0)?;
                let b = fsrc(tr, ins, &v, 1)?;
                fcmp(tr, a, b, cmp)?
            }
            (_, "i32" | "u32") => {
                let mut a = usrc(tr, ins, &v, 0)?;
                let mut b = usrc(tr, ins, &v, 1)?;
                // A lane-0 election: every invocation is lane 0 of its wave.
                match tr.elections.get(&ins.pc) {
                    Some(0) => a = tr.u(0),
                    Some(_) => b = tr.u(0),
                    None => {}
                }
                int_cmp(tr, a, b, cmp, ty == "i32")?
            }
            (_, "i64" | "u64") => {
                let (alo, ahi) = vsrc64(tr, ins, v.src[0])?;
                let (blo, bhi) = vsrc64(tr, ins, v.src[1])?;
                let a = to64(tr, alo, ahi)?;
                let b = to64(tr, blo, bhi)?;
                int_cmp(tr, a, b, cmp, ty == "i64")?
            }
            // Doubles, with the device's Float64 (ordered and unordered by OpIsNan: `fcmp` looks at
            // the bits of an f32).
            (_, "f64") if cmp != "class" && super::float64() => {
                tr.b.capability(spirv::Capability::Float64);
                let a = f64src(tr, ins, &v, 0)?;
                let b = f64src(tr, ins, &v, 1)?;
                match cmp {
                    "o" | "u" => {
                        let na = e(tr.b.is_nan(bt, None, a))?;
                        let nb = e(tr.b.is_nan(bt, None, b))?;
                        let un = e(tr.b.logical_or(bt, None, na, nb))?;
                        Some(if cmp == "u" { un } else { e(tr.b.logical_not(bt, None, un))? })
                    }
                    _ => fcmp(tr, a, b, cmp)?,
                }
            }
            // 16-bit compares (f16 halves widen exactly to f32).
            (_, "f16") if cmp != "class" && ops16() => {
                let a = fsrc16(tr, ins, &v, 0)?;
                let b = fsrc16(tr, ins, &v, 1)?;
                fcmp(tr, a, b, cmp)?
            }
            (_, "i16" | "u16") if ops16() => {
                let a = isrc16(tr, ins, &v, 0, ty == "i16")?;
                let b = isrc16(tr, ins, &v, 1, ty == "i16")?;
                int_cmp(tr, a, b, cmp, ty == "i16")?
            }
            _ => None,
        };
        let Some(c) = c else {
            unsupported(tr, ins);
            return Ok(());
        };
        if is_x {
            // gfx10: v_cmpx writes EXEC only.
            let (lo, hi) = tr.lane_mask(ins.pc, c)?;
            tr.set_sreg(OP_EXEC_LO as u32, lo)?;
            tr.set_sreg(OP_EXEC_HI as u32, hi)?;
        } else {
            write_mask(tr, ins, v.sdst, c)?;
        }
        return Ok(());
    }
    match name {
        "v_nop" => {}
        "v_mov_b32" => {
            let a = bsrc(tr, ins, &v, 0)?;
            uout(tr, &v, a)?;
        }
        "v_movreld_b32" | "v_movrels_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" => {
            // Relative VGPR addressing: index offsets from M0 (movrelsd_2:
            // source offset M0[9:0], destination offset M0[25:16]).
            let m0 = tr.sreg(crate::OP_M0 as u32)?;
            let (soff, doff) = match name {
                "v_movrelsd_2_b32" => {
                    let k = tr.u(0x3FF);
                    let k16 = tr.u(16);
                    let so = e(tr.b.bitwise_and(u, None, m0, k))?;
                    let d = e(tr.b.shift_right_logical(u, None, m0, k16))?;
                    let dof = e(tr.b.bitwise_and(u, None, d, k))?;
                    (Some(so), Some(dof))
                }
                "v_movrels_b32" => (Some(m0), None),
                "v_movreld_b32" => (None, Some(m0)),
                _ => (Some(m0), Some(m0)),
            };
            // M0 of few known values (`relative::m0_sets`): a select among the candidate
            // registers, each a variable of its own.
            if let Some(vals) = tr.m0_sets.get(&ins.pc).cloned() {
                let split = |m: u32| -> (u32, u32) {
                    match name {
                        "v_movrelsd_2_b32" => (m & 0x3FF, (m >> 16) & 0x3FF),
                        _ => (m, m),
                    }
                };
                let val = match v.src[0] {
                    sv if sv >= 256 && name != "v_movreld_b32" => {
                        let mut acc: Option<Word> = None;
                        for &m in &vals {
                            let r = tr.vreg(((sv - 256) as u32).wrapping_add(split(m).0) & 255)?;
                            acc = Some(match acc {
                                None => r,
                                Some(prev) => {
                                    let km = tr.u(m);
                                    let hit = e(tr.b.i_equal(tr.t.bool_, None, m0, km))?;
                                    e(tr.b.select(u, None, hit, r, prev))?
                                }
                            });
                        }
                        acc.ok_or("relative move without M0 values")?
                    }
                    _ => bsrc(tr, ins, &v, 0)?,
                };
                if doff.is_some() {
                    let act = tr.active()?;
                    for &m in &vals {
                        let idx = (v.dst as u32).wrapping_add(split(m).1) & 255;
                        let km = tr.u(m);
                        let hit = e(tr.b.i_equal(tr.t.bool_, None, m0, km))?;
                        let hit = e(tr.b.logical_and(tr.t.bool_, None, hit, act))?;
                        let old = tr.vreg(idx)?;
                        let nv = e(tr.b.select(u, None, hit, val, old))?;
                        tr.set_vreg_raw(idx, nv)?;
                    }
                } else {
                    uout(tr, &v, val)?;
                }
                return Ok(());
            }
            // Register variables (`relative_form`): a choice among the named registers, the
            // tail array past them.
            if let Some(tail) = tr.vtail {
                let k255 = tr.u(255);
                return match name {
                    "v_movrels_b32" if v.src[0] >= 256 => {
                        let base = tr.u((v.src[0] - 256) as u32);
                        let idx = e(tr.b.i_add(u, None, base, m0))?;
                        let idx = e(tr.b.bitwise_and(u, None, idx, k255))?;
                        let val = rel_read(tr, tail, idx)?;
                        uout(tr, &v, val)
                    }
                    "v_movrels_b32" => {
                        let val = bsrc(tr, ins, &v, 0)?;
                        uout(tr, &v, val)
                    }
                    _ => {
                        let val = bsrc(tr, ins, &v, 0)?;
                        let base = tr.u(v.dst as u32);
                        let idx = e(tr.b.i_add(u, None, base, m0))?;
                        let idx = e(tr.b.bitwise_and(u, None, idx, k255))?;
                        rel_write(tr, tail, idx, val)
                    }
                };
            }
            let pt = tr.t.fn_u32;
            let k255 = tr.u(255);
            let val = match (soff, v.src[0]) {
                (Some(off), sv) if sv >= 256 && !tr.rel_reads.is_empty() => {
                    let base = tr.u((sv - 256) as u32);
                    let idx = e(tr.b.i_add(u, None, base, off))?;
                    let regs = std::mem::take(&mut tr.rel_reads);
                    let r = select_vreg(tr, idx, &regs, 7);
                    tr.rel_reads = regs;
                    r?
                }
                (Some(off), sv) if sv >= 256 => {
                    let base = tr.u((sv - 256) as u32);
                    let idx = e(tr.b.i_add(u, None, base, off))?;
                    let idx = e(tr.b.bitwise_and(u, None, idx, k255))?;
                    let p = e(tr.b.access_chain(pt, None, tr.vgpr, [idx]))?;
                    e(tr.b.load(u, None, p, None, []))?
                }
                _ => bsrc(tr, ins, &v, 0)?,
            };
            match doff {
                Some(off) => {
                    let base = tr.u(v.dst as u32);
                    let idx = e(tr.b.i_add(u, None, base, off))?;
                    let idx = e(tr.b.bitwise_and(u, None, idx, k255))?;
                    let p = e(tr.b.access_chain(pt, None, tr.vgpr, [idx]))?;
                    let act = tr.active()?;
                    let old = e(tr.b.load(u, None, p, None, []))?;
                    let nv = e(tr.b.select(u, None, act, val, old))?;
                    ok(tr.b.store(p, nv, None, []))?;
                }
                None => uout(tr, &v, val)?,
            }
        }
        "v_cndmask_b32" => {
            let a = bsrc(tr, ins, &v, 0)?;
            let b = bsrc(tr, ins, &v, 1)?;
            let c = if v.vop3 { read_mask(tr, ins, v.src[2])? } else { read_mask(tr, ins, OP_VCC_LO)? };
            let r = e(tr.b.select(u, None, c, b, a))?;
            uout(tr, &v, r)?;
        }
        "v_readfirstlane_b32" => {
            // Where all lanes run the block together, the first active lane's
            // value, as hardware: loops that take a bit of the first lane's
            // mask and clear it in every lane end only then (a lane reading
            // its own empty mask toggles bit 31 forever while a lockstep vote
            // keeps the loop going). In divergent code each lane emulates its
            // own wave, so it reads its own value.
            // An atomic's result is the invocation's own (see
            // `atomic_result_reads`).
            // An append's result done per subgroup: its leader's.
            let a = usrc(tr, ins, &v, 0)?;
            let r = if tr.sg.results.contains(&ins.pc) {
                tr.leader_read(a)?
            } else if tr.uniformity.is_uniform(ins.pc) && !tr.own_lane_reads.contains(&ins.pc) || tr.wave_firsts.contains(&ins.pc) {
                // (Subgroups of 64, `WavePlan`: the first invocation present in divergent code.)
                tr.wave_read_first(ins, a)?
            } else {
                a
            };
            tr.set_sreg(v.dst as u32, r)?;
        }
        "v_readlane_b32" => {
            // A lane written by v_writelane (SGPR spill) reads its slot;
            // otherwise the lane's value via a subgroup shuffle.
            let slot = ins.const_lane_op().and_then(|(_, g, l)| tr.lane_slots.get(&(g as u32, l)).copied());
            let a = match slot {
                Some(var) => e(tr.b.load(u, None, var, None, []))?,
                // An atomic's result: the invocation's own (see
                // `atomic_result_reads`), or its subgroup leader's
                // (`Appends`).
                None if tr.sg.results.contains(&ins.pc) => {
                    let x = tr.operand(ins, v.src[0])?;
                    tr.leader_read(x)?
                }
                None if tr.own_lane_reads.contains(&ins.pc) => tr.operand(ins, v.src[0])?,
                // (Lane from s_ff1 of a mask that holds only this invocation's bit: the first
                // invocation of the subgroup with the mask's bit, `first_lane_reads`.)
                None if tr.first_lane_reads.contains_key(&ins.pc) => {
                    let m = tr.first_lane_reads[&ins.pc];
                    let x = tr.operand(ins, v.src[0])?;
                    let (lo, hi) = if tr.spec.wave64 { s64(tr, ins, m)? } else { (tr.operand(ins, m)?, tr.u(0)) };
                    tr.first_masked_read(x, lo, hi)?
                }
                None => {
                    let x = tr.operand(ins, v.src[0])?;
                    let l = tr.operand(ins, v.src[1])?;
                    tr.wave_read(ins, x, l)?
                }
            };
            tr.set_sreg(v.dst as u32, a)?;
        }
        "v_writelane_b32" => {
            // Writes only that lane: the VGPR changes only in the invocation
            // emulating it (spill slots keep constant-lane values for readback).
            let a = tr.operand(ins, v.src[0])?;
            match ins.const_lane_op() {
                Some((_, g, l)) => {
                    if let Some(&var) = tr.lane_slots.get(&(g as u32, l)) {
                        ok(tr.b.store(var, a, None, []))?;
                    }
                    // (The lane select wraps at the wave's size: lane 37 of a wave32 is lane 5.)
                    let lid = tr.lane()?;
                    let kl = tr.u(l & if tr.spec.wave64 { 63 } else { 31 });
                    let here = e(tr.b.i_equal(bt, None, lid, kl))?;
                    let old = tr.vreg(v.dst as u32)?;
                    let nv = e(tr.b.select(u, None, here, a, old))?;
                    tr.set_vreg_raw(v.dst as u32, nv)?;
                }
                None => {
                    let l = tr.operand(ins, v.src[1])?;
                    let lid = tr.lane()?;
                    let km = tr.u(if tr.spec.wave64 { 63 } else { 31 });
                    let l = e(tr.b.bitwise_and(u, None, l, km))?;
                    let here = e(tr.b.i_equal(bt, None, lid, l))?;
                    let old = tr.vreg(v.dst as u32)?;
                    let nv = e(tr.b.select(u, None, here, a, old))?;
                    tr.set_vreg_raw(v.dst as u32, nv)?;
                }
            }
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            // Lane i of each row of 16 reads lane sel[i] of the same row
            // (permlane16) or of the other row of its 32-lane half (x16).
            let x = tr.vreg((v.src[0].saturating_sub(256)) as u32)?;
            let s1 = tr.operand(ins, v.src[1])?;
            let s2 = tr.operand(ins, v.src[2])?;
            let lane = tr.subgroup_lane()?;
            let k15 = tr.u(15);
            let l = e(tr.b.bitwise_and(u, None, lane, k15))?;
            let k8 = tr.u(8);
            let hi_half = e(tr.b.u_greater_than_equal(bt, None, l, k8))?;
            let selw = e(tr.b.select(u, None, hi_half, s2, s1))?;
            let k7 = tr.u(7);
            let li = e(tr.b.bitwise_and(u, None, l, k7))?;
            let k4 = tr.u(4);
            let sh = e(tr.b.i_mul(u, None, li, k4))?;
            let sel = e(tr.b.shift_right_logical(u, None, selw, sh))?;
            let sel = e(tr.b.bitwise_and(u, None, sel, k15))?;
            let nk15 = tr.u(!15);
            let rowbase = e(tr.b.bitwise_and(u, None, lane, nk15))?;
            let rowbase = if name == "v_permlanex16_b32" {
                let k16 = tr.u(16);
                e(tr.b.bitwise_xor(u, None, rowbase, k16))?
            } else {
                rowbase
            };
            let src = e(tr.b.bitwise_or(u, None, rowbase, sel))?;
            // op_sel[0] = fetch inactive, op_sel[1] = bound control (0 for
            // invalid sources; otherwise the destination is kept).
            let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
            let (r, valid) = if fi { tr.lane_fetch(x, src)? } else { tr.lane_fetch_active(x, src)? };
            let r = if bc {
                r
            } else {
                let old = tr.vreg(v.dst as u32)?;
                e(tr.b.select(u, None, valid, r, old))?
            };
            uout(tr, &v, r)?;
        }
        "v_swap_b32" => {
            let a = tr.vreg(v.dst as u32)?;
            let b = tr.operand(ins, v.src[0])?;
            uout(tr, &v, b)?;
            if v.src[0] >= 256 {
                let act = tr.active()?;
                let old = tr.vreg((v.src[0] - 256) as u32)?;
                let nv = e(tr.b.select(u, None, act, a, old))?;
                tr.set_vreg_raw((v.src[0] - 256) as u32, nv)?;
            }
        }
        // ---- float arithmetic
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_min_f32" | "v_max_f32" | "v_ldexp_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let r = if name == "v_ldexp_f32" {
                let b = usrc(tr, ins, &v, 1)?;
                let bi = tr.to_i(b)?;
                tr.glsl2(f, GLOp::Ldexp, a, bi)?
            } else {
                let b = fsrc(tr, ins, &v, 1)?;
                match name {
                    "v_add_f32" => e(tr.b.f_add(f, None, a, b))?,
                    "v_sub_f32" => e(tr.b.f_sub(f, None, a, b))?,
                    "v_subrev_f32" => e(tr.b.f_sub(f, None, b, a))?,
                    "v_mul_f32" => e(tr.b.f_mul(f, None, a, b))?,
                    "v_mul_legacy_f32" => legacy_mul(tr, a, b)?,
                    "v_min_f32" | "v_max_f32" => {
                        let (a, b) = (flush_in(tr, a, Native::Flush)?, flush_in(tr, b, Native::Flush)?);
                        fminmax(tr, a, b, name == "v_max_f32")?
                    }
                    _ => unreachable!(),
                }
            };
            fout(tr, &v, r)?;
        }
        "v_mac_f32" | "v_fmac_f32" | "v_fmac_legacy_f32" | "v_mac_legacy_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let b = fsrc(tr, ins, &v, 1)?;
            let dv = tr.vreg(v.dst as u32)?;
            let d = tr.to_f(dv)?;
            let r = match name {
                "v_fmac_f32" => {
                    let (a, b, d) = (flush_in(tr, a, Native::FlushFma)?, flush_in(tr, b, Native::FlushFma)?, flush_in(tr, d, Native::FlushFma)?);
                    fma(tr, f, a, b, d)?
                }
                "v_mac_f32" => {
                    let m = e(tr.b.f_mul(f, None, a, b))?;
                    e(tr.b.f_add(f, None, m, d))?
                }
                _ => {
                    let m = legacy_mul(tr, a, b)?;
                    e(tr.b.f_add(f, None, m, d))?
                }
            };
            fout(tr, &v, r)?;
        }
        "v_madmk_f32" | "v_madak_f32" | "v_fmamk_f32" | "v_fmaak_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let b = fsrc(tr, ins, &v, 1)?;
            let k = tr.f(f32::from_bits(v.lit.unwrap_or(0)));
            let (x, y, z) = if name.ends_with("mk_f32") { (a, k, b) } else { (a, b, k) };
            let r = if name.starts_with("v_fma") {
                fma(tr, f, x, y, z)?
            } else {
                let m = e(tr.b.f_mul(f, None, x, y))?;
                e(tr.b.f_add(f, None, m, z))?
            };
            fout(tr, &v, r)?;
        }
        "v_mad_f32" | "v_fma_f32" | "v_fma_legacy_f32" | "v_mad_legacy_f32" | "v_div_fmas_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let b = fsrc(tr, ins, &v, 1)?;
            let c = fsrc(tr, ins, &v, 2)?;
            let r = match name {
                "v_mad_f32" => {
                    let m = e(tr.b.f_mul(f, None, a, b))?;
                    e(tr.b.f_add(f, None, m, c))?
                }
                // Denormal inputs flushed (Metal's fma keeps them; its multiply and add do not).
                "v_fma_f32" => {
                    let (a, b, c) = (flush_in(tr, a, Native::FlushFma)?, flush_in(tr, b, Native::FlushFma)?, flush_in(tr, c, Native::FlushFma)?);
                    fma(tr, f, a, b, c)?
                }
                "v_div_fmas_f32" => fma(tr, f, a, b, c)?,
                _ => {
                    let m = legacy_mul(tr, a, b)?;
                    e(tr.b.f_add(f, None, m, c))?
                }
            };
            fout(tr, &v, r)?;
        }
        "v_min3_f32" | "v_max3_f32" | "v_med3_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let b = fsrc(tr, ins, &v, 1)?;
            let c = fsrc(tr, ins, &v, 2)?;
            let (a, b, c) = (flush_in(tr, a, Native::FlushThree)?, flush_in(tr, b, Native::FlushThree)?, flush_in(tr, c, Native::FlushThree)?);
            let r = match name {
                "v_min3_f32" | "v_max3_f32" => {
                    let max = name == "v_max3_f32";
                    if native(Native::MinMax) {
                        trinary(tr, f, if max { Trinary::Max } else { Trinary::Min }, a, b, c)?
                    } else {
                        let m = fminmax(tr, a, b, max)?;
                        fminmax(tr, m, c, max)?
                    }
                }
                _ => fmed3(tr, a, b, c)?,
            };
            fout(tr, &v, r)?;
        }
        // ---- f16 arithmetic: on the f32 widening, rounded once to f16 (an f32 sum or product
        // of two halves is exact or rounds innocuously; the fused ones round twice at worst).
        "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_fma_f16" | "v_fmac_f16" => {
            let h = f16_ty(tr);
            let a = fsrc16_as(tr, ins, &v, 0, h)?;
            let b = fsrc16_as(tr, ins, &v, 1, h)?;
            let r = match name {
                "v_add_f16" => e(tr.b.f_add(h, None, a, b))?,
                "v_sub_f16" => e(tr.b.f_sub(h, None, a, b))?,
                "v_subrev_f16" => e(tr.b.f_sub(h, None, b, a))?,
                "v_mul_f16" => e(tr.b.f_mul(h, None, a, b))?,
                "v_fma_f16" => {
                    let c = fsrc16_as(tr, ins, &v, 2, h)?;
                    fma(tr, h, a, b, c)?
                }
                _ => {
                    // The accumulator: the destination's half (op_sel[3] in VOP3).
                    let old = tr.vreg(v.dst as u32)?;
                    let c = half_as(tr, h, old, v.opsel & 8 != 0)?;
                    fma(tr, h, a, b, c)?
                }
            };
            fout16_as(tr, &v, r, h)?;
        }
        // ---- packed f16 (VOP3P; v_pk_fmac_f16 is VOP2): each half on its own, the low half's
        // sources chosen by op_sel and the high half's by op_sel_hi, neg / neg_hi per half.
        "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_fma_f16" | "v_pk_min_f16" | "v_pk_max_f16" | "v_pk_fmac_f16" => {
            let h = f16_ty(tr);
            let nsrc = if name == "v_pk_fma_f16" { 3 } else { 2 };
            let old = if name == "v_pk_fmac_f16" { Some(tr.vreg(v.dst as u32)?) } else { None };
            let mut halves = [0; 2];
            for (half, out) in halves.iter_mut().enumerate() {
                let hi = half == 1;
                let mut x = [0; 3];
                for (k, xk) in x.iter_mut().enumerate().take(nsrc) {
                    *xk = pk_src(tr, ins, &v, k, hi, h)?;
                }
                let r = match name {
                    "v_pk_add_f16" => e(tr.b.f_add(h, None, x[0], x[1]))?,
                    "v_pk_mul_f16" => e(tr.b.f_mul(h, None, x[0], x[1]))?,
                    "v_pk_min_f16" => tr.glsl2(h, GLOp::NMin, x[0], x[1])?,
                    "v_pk_max_f16" => tr.glsl2(h, GLOp::NMax, x[0], x[1])?,
                    "v_pk_fma_f16" => fma(tr, h, x[0], x[1], x[2])?,
                    _ => {
                        let c = half_as(tr, h, old.unwrap(), hi)?;
                        fma(tr, h, x[0], x[1], c)?
                    }
                };
                let r = if v.clamp {
                    let (z, o) = (f16_const(tr, h, 0.0), f16_const(tr, h, 1.0));
                    tr.glsl3(h, GLOp::NClamp, r, z, o)?
                } else {
                    r
                };
                *out = r;
            }
            let r = halves_to_u(tr, h, halves[0], halves[1])?;
            uout(tr, &v, r)?;
        }
        // ---- packed 16-bit integers (VOP3P): each half on its own, sources' halves chosen
        // as for packed f16 (op_sel for the low result, op_sel_hi for the high); clamp
        // saturates the add/sub forms.
        "v_pk_add_u16" | "v_pk_add_i16" | "v_pk_sub_u16" | "v_pk_sub_i16" | "v_pk_mul_lo_u16" | "v_pk_lshlrev_b16" | "v_pk_lshrrev_b16" | "v_pk_ashrrev_i16" | "v_pk_max_u16" | "v_pk_max_i16" | "v_pk_min_u16" | "v_pk_min_i16" | "v_pk_mad_u16" | "v_pk_mad_i16" => {
            let signed = name.ends_with("i16");
            let mut halves = [0; 2];
            for (h, out) in halves.iter_mut().enumerate() {
                let hi = h == 1;
                let a = pk_isrc(tr, ins, &v, 0, hi, signed)?;
                let b = pk_isrc(tr, ins, &v, 1, hi, signed || name == "v_pk_ashrrev_i16")?;
                let k15 = tr.u(15);
                let r = match name {
                    "v_pk_add_u16" | "v_pk_add_i16" | "v_pk_sub_u16" | "v_pk_sub_i16" => {
                        let r = if name.starts_with("v_pk_add") { e(tr.b.i_add(u, None, a, b))? } else { e(tr.b.i_sub(u, None, a, b))? };
                        if v.clamp {
                            let (lo, hi) = if signed { (tr.i(-32768), tr.i(32767)) } else { (tr.i(0), tr.i(65535)) };
                            let ri = tr.to_i(r)?;
                            let c = tr.glsl3(i, GLOp::SClamp, ri, lo, hi)?;
                            tr.to_u(c)?
                        } else {
                            r
                        }
                    }
                    "v_pk_mul_lo_u16" => e(tr.b.i_mul(u, None, a, b))?,
                    "v_pk_max_u16" => tr.glsl2(u, GLOp::UMax, a, b)?,
                    "v_pk_min_u16" => tr.glsl2(u, GLOp::UMin, a, b)?,
                    "v_pk_max_i16" | "v_pk_min_i16" => {
                        let (ai, bi) = (tr.to_i(a)?, tr.to_i(b)?);
                        let r = tr.glsl2(i, if name == "v_pk_max_i16" { GLOp::SMax } else { GLOp::SMin }, ai, bi)?;
                        tr.to_u(r)?
                    }
                    "v_pk_lshlrev_b16" | "v_pk_lshrrev_b16" | "v_pk_ashrrev_i16" => {
                        let sh = e(tr.b.bitwise_and(u, None, a, k15))?;
                        match name {
                            "v_pk_lshlrev_b16" => e(tr.b.shift_left_logical(u, None, b, sh))?,
                            "v_pk_lshrrev_b16" => e(tr.b.shift_right_logical(u, None, b, sh))?,
                            _ => e(tr.b.shift_right_arithmetic(u, None, b, sh))?,
                        }
                    }
                    _ => {
                        let c = pk_isrc(tr, ins, &v, 2, hi, signed)?;
                        let p = e(tr.b.i_mul(u, None, a, b))?;
                        let r = e(tr.b.i_add(u, None, p, c))?;
                        if v.clamp {
                            let (lo, hi) = if signed { (tr.i(-32768), tr.i(32767)) } else { (tr.i(0), tr.i(65535)) };
                            let ri = tr.to_i(r)?;
                            let c = tr.glsl3(i, GLOp::SClamp, ri, lo, hi)?;
                            tr.to_u(c)?
                        } else {
                            r
                        }
                    }
                };
                let m = tr.u(0xFFFF);
                *out = e(tr.b.bitwise_and(u, None, r, m))?;
            }
            let k16 = tr.u(16);
            let hi = e(tr.b.shift_left_logical(u, None, halves[1], k16))?;
            let r = e(tr.b.bitwise_or(u, None, halves[0], hi))?;
            uout(tr, &v, r)?;
        }
        "v_med3_i16" | "v_med3_u16" | "v_min3_i16" | "v_min3_u16" | "v_max3_i16" | "v_max3_u16" if ops16() => {
            let signed = name.ends_with("i16");
            let a = isrc16(tr, ins, &v, 0, signed)?;
            let b = isrc16(tr, ins, &v, 1, signed)?;
            let c = isrc16(tr, ins, &v, 2, signed)?;
            let (mn, mx, ty) = if signed { (GLOp::SMin, GLOp::SMax, i) } else { (GLOp::UMin, GLOp::UMax, u) };
            let (a, b, c) = if signed { (tr.to_i(a)?, tr.to_i(b)?, tr.to_i(c)?) } else { (a, b, c) };
            let r = match &name[..5] {
                "v_min" => {
                    let m = tr.glsl2(ty, mn, a, b)?;
                    tr.glsl2(ty, mn, m, c)?
                }
                "v_max" => {
                    let m = tr.glsl2(ty, mx, a, b)?;
                    tr.glsl2(ty, mx, m, c)?
                }
                _ => {
                    let lo = tr.glsl2(ty, mn, a, b)?;
                    let hi = tr.glsl2(ty, mx, a, b)?;
                    let m2 = tr.glsl2(ty, mn, hi, c)?;
                    tr.glsl2(ty, mx, lo, m2)?
                }
            };
            let r = if signed { tr.to_u(r)? } else { r };
            out16(tr, &v, r)?;
        }
        // ---- f16 min/max (computed on the exact f32 widening, written back as f16 bits)
        "v_min_f16" | "v_max_f16" | "v_min3_f16" | "v_max3_f16" | "v_med3_f16" => {
            let h = f16_ty(tr);
            let a = fsrc16_as(tr, ins, &v, 0, h)?;
            let b = fsrc16_as(tr, ins, &v, 1, h)?;
            let r = match name {
                "v_min_f16" => tr.glsl2(h, GLOp::NMin, a, b)?,
                "v_max_f16" => tr.glsl2(h, GLOp::NMax, a, b)?,
                _ => {
                    let c = fsrc16_as(tr, ins, &v, 2, h)?;
                    match name {
                        "v_med3_f16" if native(Native::Trinary16) => native_med3(tr, h, a, b, c)?,
                        _ if native(Native::Trinary16) => trinary(tr, h, if name == "v_min3_f16" { Trinary::Min } else { Trinary::Max }, a, b, c)?,
                        "v_min3_f16" => {
                            let m = tr.glsl2(h, GLOp::NMin, a, b)?;
                            tr.glsl2(h, GLOp::NMin, m, c)?
                        }
                        "v_max3_f16" => {
                            let m = tr.glsl2(h, GLOp::NMax, a, b)?;
                            tr.glsl2(h, GLOp::NMax, m, c)?
                        }
                        _ if h != f => {
                            // (The f32 steps on the exact widenings.)
                            let (a, b, c) = (e(tr.b.f_convert(f, None, a))?, e(tr.b.f_convert(f, None, b))?, e(tr.b.f_convert(f, None, c))?);
                            let m = fmed3(tr, a, b, c)?;
                            e(tr.b.f_convert(h, None, m))?
                        }
                        _ => fmed3(tr, a, b, c)?,
                    }
                }
            };
            fout16_as(tr, &v, r, h)?;
        }
        // ---- f16 unary math: on the exact f32 widening, rounded once to f16 (sin/cos take
        // revolutions, as their f32 forms).
        "v_fract_f16" | "v_trunc_f16" | "v_ceil_f16" | "v_rndne_f16" | "v_floor_f16" | "v_exp_f16" | "v_log_f16" | "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_sin_f16" | "v_cos_f16" => {
            // (sin and cos of the f32 widening: the angle in radians would round in f16.)
            let h = if matches!(name, "v_sin_f16" | "v_cos_f16") { f } else { f16_ty(tr) };
            let a = fsrc16_as(tr, ins, &v, 0, h)?;
            let r = match name {
                "v_fract_f16" => tr.glsl1(h, GLOp::Fract, a)?,
                "v_trunc_f16" => tr.glsl1(h, GLOp::Trunc, a)?,
                "v_ceil_f16" => tr.glsl1(h, GLOp::Ceil, a)?,
                "v_rndne_f16" => tr.glsl1(h, GLOp::RoundEven, a)?,
                "v_floor_f16" => tr.glsl1(h, GLOp::Floor, a)?,
                "v_exp_f16" => tr.glsl1(h, GLOp::Exp2, a)?,
                "v_log_f16" => tr.glsl1(h, GLOp::Log2, a)?,
                "v_rcp_f16" => {
                    let one = f16_const(tr, h, 1.0);
                    e(tr.b.f_div(h, None, one, a))?
                }
                "v_rsq_f16" => tr.glsl1(h, GLOp::InverseSqrt, a)?,
                "v_sqrt_f16" => tr.glsl1(h, GLOp::Sqrt, a)?,
                _ => {
                    let two_pi = tr.f(std::f32::consts::TAU);
                    let x = e(tr.b.f_mul(h, None, a, two_pi))?;
                    tr.glsl1(h, if name == "v_sin_f16" { GLOp::Sin } else { GLOp::Cos }, x)?
                }
            };
            fout16_as(tr, &v, r, h)?;
        }
        // ---- f16 multiply-add with a literal: the literal's low half is the f16 constant K
        // (mk: a * K + b; ak: a * b + K).
        "v_fmamk_f16" | "v_fmaak_f16" => {
            let h = f16_ty(tr);
            let a = fsrc16_as(tr, ins, &v, 0, h)?;
            let b = fsrc16_as(tr, ins, &v, 1, h)?;
            let kh = tr.u(v.lit.unwrap_or(0) & 0xFFFF);
            let k = half_as(tr, h, kh, false)?;
            let (x, y, z) = if name == "v_fmamk_f16" { (a, k, b) } else { (a, b, k) };
            let r = fma(tr, h, x, y, z)?;
            fout16_as(tr, &v, r, h)?;
        }
        // ---- 16-bit integer to f16: exact in f32, rounded once to f16.
        "v_cvt_f16_i16" | "v_cvt_f16_u16" => {
            let signed = name == "v_cvt_f16_i16";
            let x = isrc16(tr, ins, &v, 0, signed)?;
            let r = if signed {
                let xi = tr.to_i(x)?;
                e(tr.b.convert_s_to_f(f, None, xi))?
            } else {
                e(tr.b.convert_u_to_f(f, None, x))?
            };
            fout16(tr, &v, r)?;
        }
        // ---- f16 to 16-bit integer, plain (truncated) or normalized (rounded to nearest
        // even): saturated to the type's range, a NaN gives 0, as the hardware.
        "v_cvt_i16_f16" | "v_cvt_u16_f16" | "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
            let a = fsrc16(tr, ins, &v, 0)?;
            let signed = name.contains("_i16_");
            let x = if name.starts_with("v_cvt_norm") {
                let (lo, hi, scale) = if signed { (-1.0, 1.0, 32767.0) } else { (0.0, 1.0, 65535.0) };
                let (lo, hi, scale) = (tr.f(lo), tr.f(hi), tr.f(scale));
                let c = tr.glsl3(f, GLOp::NClamp, a, lo, hi)?;
                let s = e(tr.b.f_mul(f, None, c, scale))?;
                tr.glsl1(f, GLOp::RoundEven, s)?
            } else {
                let (lo, hi) = if signed { (-32768.0, 32767.0) } else { (0.0, 65535.0) };
                let (lo, hi) = (tr.f(lo), tr.f(hi));
                tr.glsl3(f, GLOp::NClamp, a, lo, hi)?
            };
            let r = if signed {
                let xi = e(tr.b.convert_f_to_s(i, None, x))?;
                tr.to_u(xi)?
            } else {
                e(tr.b.convert_f_to_u(u, None, x))?
            };
            let n = nan_bits(tr, a)?;
            let z = tr.u(0);
            let r = e(tr.b.select(u, None, n, z, r))?;
            out16(tr, &v, r)?;
        }
        // ---- f64 to f32 on the bits, rounded to nearest even (no Float64 capability: Metal
        // has none). The 53-bit significand (implicit bit included) is shifted right by 29 for
        // a normal result, further for a subnormal one; the integer sum of exponent field and
        // rounded significand carries into the exponent, and up to infinity, by itself.
        "v_cvt_f32_f64" => {
            let (lo, mut hi) = vsrc64(tr, ins, v.src[0])?;
            if v.abs & 1 != 0 {
                let m = tr.u(0x7FFF_FFFF);
                hi = e(tr.b.bitwise_and(u, None, hi, m))?;
            }
            if v.neg & 1 != 0 {
                let m = tr.u(0x8000_0000);
                hi = e(tr.b.bitwise_xor(u, None, hi, m))?;
            }
            let r = f64_bits_to_f32(tr, lo, hi)?;
            let r = tr.to_f(r)?;
            fout(tr, &v, r)?;
        }
        "v_fract_f32" | "v_trunc_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_floor_f32" | "v_exp_f32" | "v_log_f32" | "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_sin_f32" | "v_cos_f32" | "v_frexp_mant_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let r = match name {
                // x - floor(x), below 1.0 (a tiny negative x would give 1.0); an infinity gives
                // NaN (inf - inf), which the ordered compare passes through.
                "v_fract_f32" if native(Native::Fract) => tr.glsl1(f, GLOp::Fract, a)?,
                "v_fract_f32" => {
                    let fl = tr.glsl1(f, GLOp::Floor, a)?;
                    let d = e(tr.b.f_sub(f, None, a, fl))?;
                    let one = tr.f(1.0);
                    let big = e(tr.b.f_ord_greater_than_equal(tr.t.bool_, None, d, one))?;
                    let below = tr.f(f32::from_bits(0x3F7F_FFFF));
                    e(tr.b.select(f, None, big, below, d))?
                }
                "v_trunc_f32" => tr.glsl1(f, GLOp::Trunc, a)?,
                "v_ceil_f32" => tr.glsl1(f, GLOp::Ceil, a)?,
                "v_rndne_f32" => tr.glsl1(f, GLOp::RoundEven, a)?,
                "v_floor_f32" => tr.glsl1(f, GLOp::Floor, a)?,
                "v_exp_f32" => tr.glsl1(f, GLOp::Exp2, a)?,
                "v_log_f32" => tr.glsl1(f, GLOp::Log2, a)?,
                "v_rcp_f32" | "v_rcp_iflag_f32" => {
                    let one = tr.f(1.0);
                    e(tr.b.f_div(f, None, one, a))?
                }
                "v_rsq_f32" => tr.glsl1(f, GLOp::InverseSqrt, a)?,
                "v_sqrt_f32" => tr.glsl1(f, GLOp::Sqrt, a)?,
                "v_sin_f32" | "v_cos_f32" => {
                    // Input in revolutions.
                    let two_pi = tr.f(std::f32::consts::TAU);
                    let x = e(tr.b.f_mul(f, None, a, two_pi))?;
                    tr.glsl1(f, if name == "v_sin_f32" { GLOp::Sin } else { GLOp::Cos }, x)?
                }
                _ => {
                    let st = tr.b.type_struct([f, i]);
                    let fr = e(tr.b.ext_inst(st, None, tr.glsl, GLOp::FrexpStruct as u32, [rspirv::dr::Operand::IdRef(a)]))?;
                    e(tr.b.composite_extract(f, None, fr, [0]))?
                }
            };
            fout(tr, &v, r)?;
        }
        "v_frexp_exp_i32_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let st = tr.b.type_struct([f, i]);
            let fr = e(tr.b.ext_inst(st, None, tr.glsl, GLOp::FrexpStruct as u32, [rspirv::dr::Operand::IdRef(a)]))?;
            let ex = e(tr.b.composite_extract(i, None, fr, [1]))?;
            let r = tr.to_u(ex)?;
            uout(tr, &v, r)?;
        }
        "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
            let x = fsrc(tr, ins, &v, 0)?;
            let y = fsrc(tr, ins, &v, 1)?;
            let z = fsrc(tr, ins, &v, 2)?;
            let r = cube_op(tr, &name[6..8], x, y, z)?;
            fout(tr, &v, r)?;
        }
        "v_div_scale_f32" => {
            // No scaling needed: pass src0 through; VCC = 0.
            let a = fsrc(tr, ins, &v, 0)?;
            fout(tr, &v, a)?;
            let fl = tr.bool_c(false);
            write_mask(tr, ins, v.sdst, fl)?;
        }
        "v_div_fixup_f32" => {
            // src0 already holds the quotient computed by the preceding sequence.
            let a = fsrc(tr, ins, &v, 0)?;
            fout(tr, &v, a)?;
        }
        // ---- conversions
        "v_cvt_f32_i32" | "v_cvt_f32_u32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let r = if name == "v_cvt_f32_i32" {
                let ai = tr.to_i(a)?;
                e(tr.b.convert_s_to_f(f, None, ai))?
            } else {
                e(tr.b.convert_u_to_f(f, None, a))?
            };
            fout(tr, &v, r)?;
        }
        "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_rpi_i32_f32" | "v_cvt_flr_i32_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let r = match name {
                "v_cvt_u32_f32" if native(Native::Convert) => e(tr.b.convert_f_to_u(u, None, a))?,
                "v_cvt_i32_f32" if native(Native::Convert) => {
                    let x = e(tr.b.convert_f_to_s(i, None, a))?;
                    tr.to_u(x)?
                }
                "v_cvt_u32_f32" => {
                    let z = tr.f(0.0);
                    let mx = tr.f(4294967040.0);
                    let c = tr.glsl3(f, GLOp::NClamp, a, z, mx)?;
                    let cv = e(tr.b.convert_f_to_u(u, None, c))?;
                    // Saturated as the hardware does it: 2^32 and above (infinity too) give
                    // 0xffffffff (NClamp's bound gave 0xffffff00); a NaN gives 0, from the bits.
                    let bt = tr.t.bool_;
                    let top = tr.f(4294967296.0);
                    let over = e(tr.b.f_ord_greater_than_equal(bt, None, a, top))?;
                    let all = tr.u(u32::MAX);
                    let cv = e(tr.b.select(u, None, over, all, cv))?;
                    let n = nan_bits(tr, a)?;
                    let zu = tr.u(0);
                    e(tr.b.select(u, None, n, zu, cv))?
                }
                _ => {
                    let x = match name {
                        "v_cvt_rpi_i32_f32" => {
                            let h = tr.f(0.5);
                            let s = e(tr.b.f_add(f, None, a, h))?;
                            tr.glsl1(f, GLOp::Floor, s)?
                        }
                        "v_cvt_flr_i32_f32" => tr.glsl1(f, GLOp::Floor, a)?,
                        _ => a,
                    };
                    let lo = tr.f(-2147483648.0);
                    let hi = tr.f(2147483520.0);
                    let c = tr.glsl3(f, GLOp::NClamp, x, lo, hi)?;
                    let cv = e(tr.b.convert_f_to_s(i, None, c))?;
                    let cv = tr.to_u(cv)?;
                    // Saturated as the hardware does it: 2^31 and above (infinity too) give
                    // 0x7fffffff, where NClamp's bound gave 0x7fffff80; a NaN converts to 0 (the
                    // D3D rule; NClamp made it -2147483648), tested on the source's bits (floor
                    // and +0.5 keep a NaN, a driver free to assume none need not).
                    let bt = tr.t.bool_;
                    let top = tr.f(2147483648.0);
                    let over = e(tr.b.f_ord_greater_than_equal(bt, None, x, top))?;
                    let imax = tr.u(0x7fff_ffff);
                    let cv = e(tr.b.select(u, None, over, imax, cv))?;
                    let n = nan_bits(tr, a)?;
                    let z = tr.u(0);
                    e(tr.b.select(u, None, n, z, cv))?
                }
            };
            uout(tr, &v, r)?;
        }
        "v_cvt_off_f32_i4" => {
            let a = usrc(tr, ins, &v, 0)?;
            let z = tr.u(0);
            let k4 = tr.u(4);
            let s = e(tr.b.bit_field_s_extract(u, None, a, z, k4))?;
            let si = tr.to_i(s)?;
            let x = e(tr.b.convert_s_to_f(f, None, si))?;
            let k = tr.f(1.0 / 16.0);
            let r = e(tr.b.f_mul(f, None, x, k))?;
            fout(tr, &v, r)?;
        }
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let a = usrc(tr, ins, &v, 0)?;
            let k = (name.as_bytes()[name.len() - 1] - b'0') as u32;
            let off = tr.u(k * 8);
            let w = tr.u(8);
            let x = e(tr.b.bit_field_u_extract(u, None, a, off, w))?;
            let r = e(tr.b.convert_u_to_f(f, None, x))?;
            fout(tr, &v, r)?;
        }
        // (gfx10: the other half of the destination is kept, as by every 16-bit result. UE5's
        // temporal upscaler holds one channel in the high halves while it converts another into
        // the low ones; zeroed, its history was rejected on three of every four rows.)
        "v_cvt_f16_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            fout16(tr, &v, a)?;
        }
        "v_cvt_f32_f16" => {
            let a = usrc(tr, ins, &v, 0)?;
            let mut x = half_to_f(tr, a, v.opsel & 1 != 0)?;
            if v.abs & 1 != 0 {
                x = tr.glsl1(f, GLOp::FAbs, x)?;
            }
            if v.neg & 1 != 0 {
                x = e(tr.b.f_negate(f, None, x))?;
            }
            fout(tr, &v, x)?;
        }
        "v_cvt_pkrtz_f16_f32" | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => {
            let a = fsrc(tr, ins, &v, 0)?;
            let b = fsrc(tr, ins, &v, 1)?;
            // (The norm packs: a NaN packs as 0, as the hardware; GLSL's packs clamp with
            // FClamp, undefined for a NaN.)
            let (a, b) = if name == "v_cvt_pkrtz_f16_f32" {
                (a, b)
            } else {
                let z = tr.f(0.0);
                let na = nan_bits(tr, a)?;
                let a = e(tr.b.select(f, None, na, z, a))?;
                let nb = nan_bits(tr, b)?;
                let b = e(tr.b.select(f, None, nb, z, b))?;
                (a, b)
            };
            let vv = e(tr.b.composite_construct(tr.t.v2f, None, [a, b]))?;
            let op = match name {
                "v_cvt_pknorm_i16_f32" => GLOp::PackSnorm2x16,
                "v_cvt_pknorm_u16_f32" => GLOp::PackUnorm2x16,
                _ => GLOp::PackHalf2x16,
            };
            let r = if op == GLOp::PackHalf2x16 && pkrtz_exact() {
                let glsl = tr.glsl;
                let bv2 = tr.b.type_vector(tr.t.bool_, 2);
                pack_half_rtz(&mut tr.b, glsl, (u, tr.t.bool_, tr.t.v2f, bv2), vv)?
            } else {
                tr.glsl1(u, op, vv)?
            };
            uout(tr, &v, r)?;
        }
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let m = tr.u(0xFFFF);
            let s16 = tr.u(16);
            let (a, b) = if name == "v_cvt_pk_u16_u32" {
                (tr.glsl2(u, GLOp::UMin, a, m)?, tr.glsl2(u, GLOp::UMin, b, m)?)
            } else {
                let lo = tr.i(-32768);
                let hi = tr.i(32767);
                let (ai, bi) = (tr.to_i(a)?, tr.to_i(b)?);
                let ca = tr.glsl3(i, GLOp::SClamp, ai, lo, hi)?;
                let cb = tr.glsl3(i, GLOp::SClamp, bi, lo, hi)?;
                (tr.to_u(ca)?, tr.to_u(cb)?)
            };
            let al = e(tr.b.bitwise_and(u, None, a, m))?;
            let bl = e(tr.b.bitwise_and(u, None, b, m))?;
            let bh = e(tr.b.shift_left_logical(u, None, bl, s16))?;
            let r = e(tr.b.bitwise_or(u, None, al, bh))?;
            uout(tr, &v, r)?;
        }
        "v_cvt_pk_u8_f32" => {
            // d = (src2 & ~(0xff << 8*byte)) | (u8(src0) << 8*byte)
            let x = fsrc(tr, ins, &v, 0)?;
            let by = usrc(tr, ins, &v, 1)?;
            let base = usrc(tr, ins, &v, 2)?;
            let z = tr.f(0.0);
            let m255 = tr.f(255.0);
            let c = tr.glsl3(f, GLOp::NClamp, x, z, m255)?;
            let rn = tr.glsl1(f, GLOp::RoundEven, c)?;
            let q = e(tr.b.convert_f_to_u(u, None, rn))?;
            let k3 = tr.u(3);
            let k8 = tr.u(8);
            let bi = e(tr.b.bitwise_and(u, None, by, k3))?;
            let sh = e(tr.b.i_mul(u, None, bi, k8))?;
            let kff = tr.u(0xFF);
            let mask = e(tr.b.shift_left_logical(u, None, kff, sh))?;
            let nm = e(tr.b.not(u, None, mask))?;
            let kept = e(tr.b.bitwise_and(u, None, base, nm))?;
            let ins_ = e(tr.b.shift_left_logical(u, None, q, sh))?;
            let r = e(tr.b.bitwise_or(u, None, kept, ins_))?;
            uout(tr, &v, r)?;
        }
        "v_pack_b32_f16" => {
            // A bit move, always in integers: the halves are kept as they are (the titles' float
            // mode keeps f16 denormals; no neg/abs is applied here). Through the device's half
            // type they were not: titles pack 16-bit integers with it (Madden 27's sun shadow
            // pass packs a pixel's x and y for an a16 image_load), and below 1024 those are f16
            // denormals, which Metal (through SPIRV-Cross) flushed to zero. Every pixel then
            // read the scene depth of row 0, and whole views lost their sunlight.
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let k16 = tr.u(16);
            let m = tr.u(0xFFFF);
            let a = if v.opsel & 1 != 0 { e(tr.b.shift_right_logical(u, None, a, k16))? } else { a };
            let b = if v.opsel & 2 != 0 { e(tr.b.shift_right_logical(u, None, b, k16))? } else { b };
            let al = e(tr.b.bitwise_and(u, None, a, m))?;
            let bl = e(tr.b.bitwise_and(u, None, b, m))?;
            let bh = e(tr.b.shift_left_logical(u, None, bl, k16))?;
            let r = e(tr.b.bitwise_or(u, None, al, bh))?;
            uout(tr, &v, r)?;
        }
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            // Sources are f32, or f16 halves when op_sel_hi is set (op_sel
            // picks the half); neg_hi acts as abs.
            let mut s = [0; 3];
            for (k, sk) in s.iter_mut().enumerate() {
                let f16_src = v.opsel_hi >> k & 1 != 0;
                let mut x = match mix_half_const(v.src[k]) {
                    // An inline float constant in an f16 source is its f16 value (the low
                    // half of the f32 encoding is 0: 1.0 read as 0.0 made the terrain's
                    // splat weights P0 * (1 - i - j), faceted per triangle).
                    Some(c) if f16_src => tr.f(c),
                    _ => {
                        let raw = tr.operand(ins, v.src[k])?;
                        if f16_src { half_to_f(tr, raw, v.opsel >> k & 1 != 0)? } else { tr.to_f(raw)? }
                    }
                };
                if v.neg_hi >> k & 1 != 0 {
                    x = tr.glsl1(f, GLOp::FAbs, x)?;
                }
                if v.neg >> k & 1 != 0 {
                    x = e(tr.b.f_negate(f, None, x))?;
                }
                *sk = x;
            }
            let mut r = fma(tr, f, s[0], s[1], s[2])?;
            if v.clamp {
                let z = tr.f(0.0);
                let o = tr.f(1.0);
                r = tr.glsl3(f, GLOp::NClamp, r, z, o)?;
            }
            if name == "v_fma_mix_f32" {
                let ru = tr.to_u(r)?;
                uout(tr, &v, ru)?;
            } else if native(Native::Half) && native_f16() {
                // (Into the named half; the op_sel bits name sources here.)
                let to = V { opsel: if name == "v_fma_mixhi_f16" { 8 } else { 0 }, omod: 0, clamp: false, ..v };
                fout16(tr, &to, r)?;
            } else {
                let h = f_to_half(tr, r)?;
                let old = tr.vreg(v.dst as u32)?;
                let res = if name == "v_fma_mixlo_f16" {
                    let mh = tr.u(0xFFFF_0000);
                    let keep = e(tr.b.bitwise_and(u, None, old, mh))?;
                    e(tr.b.bitwise_or(u, None, keep, h))?
                } else {
                    let ml = tr.u(0xFFFF);
                    let keep = e(tr.b.bitwise_and(u, None, old, ml))?;
                    let k16 = tr.u(16);
                    let hs = e(tr.b.shift_left_logical(u, None, h, k16))?;
                    e(tr.b.bitwise_or(u, None, keep, hs))?
                };
                uout(tr, &v, res)?;
            }
        }
        // ---- 16-bit integer arithmetic (VOP3 on gfx10: v_add_nc_u16 ...)
        "v_add_u16" | "v_sub_u16" | "v_add_i16" | "v_sub_i16" | "v_mul_lo_u16" | "v_max_u16" | "v_max_i16" | "v_min_u16" | "v_min_i16" | "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" | "v_mad_u16" | "v_mad_i16" if ops16() => {
            let signed = name.ends_with("i16");
            let a = isrc16(tr, ins, &v, 0, signed)?;
            let b = isrc16(tr, ins, &v, 1, signed || name == "v_ashrrev_i16")?;
            let k15 = tr.u(15);
            let r = match name {
                "v_add_u16" | "v_sub_u16" | "v_add_i16" | "v_sub_i16" => {
                    let r = if name.starts_with("v_add") { e(tr.b.i_add(u, None, a, b))? } else { e(tr.b.i_sub(u, None, a, b))? };
                    if v.clamp {
                        // Saturating forms (the exact result fits in 32 bits).
                        let (lo, hi) = if signed { (tr.i(-32768), tr.i(32767)) } else { (tr.i(0), tr.i(65535)) };
                        let ri = tr.to_i(r)?;
                        let c = tr.glsl3(i, GLOp::SClamp, ri, lo, hi)?;
                        tr.to_u(c)?
                    } else {
                        r
                    }
                }
                "v_mul_lo_u16" => e(tr.b.i_mul(u, None, a, b))?,
                "v_max_u16" => tr.glsl2(u, GLOp::UMax, a, b)?,
                "v_min_u16" => tr.glsl2(u, GLOp::UMin, a, b)?,
                "v_max_i16" | "v_min_i16" => {
                    let (ai, bi) = (tr.to_i(a)?, tr.to_i(b)?);
                    let r = tr.glsl2(i, if name == "v_max_i16" { GLOp::SMax } else { GLOp::SMin }, ai, bi)?;
                    tr.to_u(r)?
                }
                "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                    let sh = e(tr.b.bitwise_and(u, None, a, k15))?;
                    match name {
                        "v_lshlrev_b16" => e(tr.b.shift_left_logical(u, None, b, sh))?,
                        "v_lshrrev_b16" => e(tr.b.shift_right_logical(u, None, b, sh))?,
                        _ => e(tr.b.shift_right_arithmetic(u, None, b, sh))?,
                    }
                }
                _ => {
                    // v_mad_u16 / v_mad_i16: a * b + c.
                    let c = isrc16(tr, ins, &v, 2, signed)?;
                    let p = e(tr.b.i_mul(u, None, a, b))?;
                    let r = e(tr.b.i_add(u, None, p, c))?;
                    if v.clamp {
                        if signed {
                            let (lo, hi) = (tr.i(-32768), tr.i(32767));
                            let ri = tr.to_i(r)?;
                            let c = tr.glsl3(i, GLOp::SClamp, ri, lo, hi)?;
                            tr.to_u(c)?
                        } else {
                            let m = tr.u(0xFFFF);
                            tr.glsl2(u, GLOp::UMin, r, m)?
                        }
                    } else {
                        r
                    }
                }
            };
            out16(tr, &v, r)?;
        }
        // ---- integer arithmetic
        "v_add_u32" | "v_sub_u32" | "v_subrev_u32" | "v_add_i32" | "v_sub_i32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let (x, y) = if name == "v_subrev_u32" { (b, a) } else { (a, b) };
            let add = name.starts_with("v_add");
            let mut r = if add { e(tr.b.i_add(u, None, x, y))? } else { e(tr.b.i_sub(u, None, x, y))? };
            if v.clamp {
                // Saturating forms.
                if name.ends_with("u32") {
                    let lim = if add { tr.u(u32::MAX) } else { tr.u(0) };
                    let ovf = if add { e(tr.b.u_less_than(bt, None, r, x))? } else { e(tr.b.u_less_than(bt, None, x, y))? };
                    r = e(tr.b.select(u, None, ovf, lim, r))?;
                } else {
                    let ovf = if add { add_overflow(tr, x, y, r)? } else { sub_overflow(tr, x, y, r)? };
                    let k31 = tr.u(31);
                    let sx = e(tr.b.shift_right_arithmetic(u, None, x, k31))?;
                    let maxi = tr.u(0x7FFF_FFFF);
                    let lim = e(tr.b.bitwise_xor(u, None, sx, maxi))?;
                    r = e(tr.b.select(u, None, ovf, lim, r))?;
                }
            }
            uout(tr, &v, r)?;
        }
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32" => {
            // VOP2 forms use VCC for carry in/out; VOP3B uses src2 / sdst.
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let carry_out = if v.vop3 { v.sdst } else { OP_VCC_LO };
            let cin = if name.contains("addc") || name.contains("subb") {
                let c = if v.vop3 { read_mask(tr, ins, v.src[2])? } else { read_mask(tr, ins, OP_VCC_LO)? };
                Some(tr.bool_to_u(c)?)
            } else {
                None
            };
            let (x, y) = if name.contains("rev") { (b, a) } else { (a, b) };
            let (r, co) = if name.starts_with("v_add") {
                let t = e(tr.b.i_add(u, None, x, y))?;
                let c1 = e(tr.b.u_less_than(bt, None, t, x))?;
                match cin {
                    Some(ci) => {
                        let r = e(tr.b.i_add(u, None, t, ci))?;
                        let c2 = e(tr.b.u_less_than(bt, None, r, t))?;
                        (r, e(tr.b.logical_or(bt, None, c1, c2))?)
                    }
                    None => (t, c1),
                }
            } else {
                let t = e(tr.b.i_sub(u, None, x, y))?;
                let c1 = e(tr.b.u_less_than(bt, None, x, y))?;
                match cin {
                    Some(ci) => {
                        let r = e(tr.b.i_sub(u, None, t, ci))?;
                        let c2 = e(tr.b.u_less_than(bt, None, t, ci))?;
                        (r, e(tr.b.logical_or(bt, None, c1, c2))?)
                    }
                    None => (t, c1),
                }
            };
            uout(tr, &v, r)?;
            write_mask(tr, ins, carry_out, co)?;
        }
        "v_add3_u32" | "v_xad_u32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_xor3_b32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let k31 = tr.u(31);
            let r = match name {
                "v_add3_u32" => {
                    let t = e(tr.b.i_add(u, None, a, b))?;
                    e(tr.b.i_add(u, None, t, c))?
                }
                "v_xad_u32" => {
                    let t = e(tr.b.bitwise_xor(u, None, a, b))?;
                    e(tr.b.i_add(u, None, t, c))?
                }
                "v_lshl_add_u32" => {
                    let s = e(tr.b.bitwise_and(u, None, b, k31))?;
                    let t = e(tr.b.shift_left_logical(u, None, a, s))?;
                    e(tr.b.i_add(u, None, t, c))?
                }
                "v_add_lshl_u32" => {
                    let t = e(tr.b.i_add(u, None, a, b))?;
                    let s = e(tr.b.bitwise_and(u, None, c, k31))?;
                    e(tr.b.shift_left_logical(u, None, t, s))?
                }
                "v_lshl_or_b32" => {
                    let s = e(tr.b.bitwise_and(u, None, b, k31))?;
                    let t = e(tr.b.shift_left_logical(u, None, a, s))?;
                    e(tr.b.bitwise_or(u, None, t, c))?
                }
                "v_and_or_b32" => {
                    let t = e(tr.b.bitwise_and(u, None, a, b))?;
                    e(tr.b.bitwise_or(u, None, t, c))?
                }
                "v_or3_b32" => {
                    let t = e(tr.b.bitwise_or(u, None, a, b))?;
                    e(tr.b.bitwise_or(u, None, t, c))?
                }
                _ => {
                    let t = e(tr.b.bitwise_xor(u, None, a, b))?;
                    e(tr.b.bitwise_xor(u, None, t, c))?
                }
            };
            uout(tr, &v, r)?;
        }
        "v_mul_lo_u32" | "v_mul_lo_i32" | "v_mul_hi_u32" | "v_mul_hi_i32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let r = match name {
                "v_mul_hi_u32" => mul_hi(tr, a, b, false)?,
                "v_mul_hi_i32" => mul_hi(tr, a, b, true)?,
                _ => e(tr.b.i_mul(u, None, a, b))?,
            };
            uout(tr, &v, r)?;
        }
        "v_mul_u32_u24" | "v_mul_hi_u32_u24" | "v_mul_i32_i24" | "v_mul_hi_i32_i24" | "v_mad_u32_u24" | "v_mad_i32_i24" | "v_mad_u32_u16" | "v_mad_i32_i16" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let signed = name.contains("_i32_");
            let w = tr.u(if name.ends_with("16") { 16 } else { 24 });
            let z = tr.u(0);
            let (ea, eb) = if signed {
                (e(tr.b.bit_field_s_extract(u, None, a, z, w))?, e(tr.b.bit_field_s_extract(u, None, b, z, w))?)
            } else {
                (e(tr.b.bit_field_u_extract(u, None, a, z, w))?, e(tr.b.bit_field_u_extract(u, None, b, z, w))?)
            };
            let r = if name.contains("_hi_") { mul_hi(tr, ea, eb, signed)? } else { e(tr.b.i_mul(u, None, ea, eb))? };
            let r = if name.starts_with("v_mad") {
                let c = usrc(tr, ins, &v, 2)?;
                e(tr.b.i_add(u, None, r, c))?
            } else {
                r
            };
            uout(tr, &v, r)?;
        }
        "v_mad_u64_u32" | "v_mad_i64_i32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let (clo, chi) = vsrc64(tr, ins, v.src[2])?;
            let c = to64(tr, clo, chi)?;
            let u64t = tr.t.u64;
            let (a64, b64) = if name == "v_mad_i64_i32" {
                let i64t = tr.b.type_int(64, 1);
                let (ai, bi) = (tr.to_i(a)?, tr.to_i(b)?);
                let a = e(tr.b.s_convert(i64t, None, ai))?;
                let b = e(tr.b.s_convert(i64t, None, bi))?;
                (e(tr.b.bitcast(u64t, None, a))?, e(tr.b.bitcast(u64t, None, b))?)
            } else {
                (e(tr.b.u_convert(u64t, None, a))?, e(tr.b.u_convert(u64t, None, b))?)
            };
            let m = e(tr.b.i_mul(u64t, None, a64, b64))?;
            let r = e(tr.b.i_add(u64t, None, m, c))?;
            let (l, h) = from64(tr, r)?;
            let en = tr.active()?;
            for (k, x) in [(0u32, l), (1, h)] {
                let old = tr.vreg(v.dst as u32 + k)?;
                let nv = e(tr.b.select(u, None, en, x, old))?;
                tr.set_vreg_raw(v.dst as u32 + k, nv)?;
            }
            let fl = tr.bool_c(false);
            write_mask(tr, ins, v.sdst, fl)?;
        }
        "v_min_i32" | "v_max_i32" | "v_min_u32" | "v_max_u32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let r = match name {
                "v_min_i32" | "v_max_i32" => {
                    let (x, y) = (tr.to_i(a)?, tr.to_i(b)?);
                    let m = tr.glsl2(i, if name == "v_min_i32" { GLOp::SMin } else { GLOp::SMax }, x, y)?;
                    tr.to_u(m)?
                }
                "v_min_u32" => tr.glsl2(u, GLOp::UMin, a, b)?,
                _ => tr.glsl2(u, GLOp::UMax, a, b)?,
            };
            uout(tr, &v, r)?;
        }
        "v_min3_i32" | "v_max3_i32" | "v_med3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_u32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let signed = name.ends_with("i32");
            let (mn, mx, ty) = if signed { (GLOp::SMin, GLOp::SMax, i) } else { (GLOp::UMin, GLOp::UMax, u) };
            let (a, b, c) = if signed { (tr.to_i(a)?, tr.to_i(b)?, tr.to_i(c)?) } else { (a, b, c) };
            let r = match &name[..5] {
                "v_min" => {
                    let m = tr.glsl2(ty, mn, a, b)?;
                    tr.glsl2(ty, mn, m, c)?
                }
                "v_max" => {
                    let m = tr.glsl2(ty, mx, a, b)?;
                    tr.glsl2(ty, mx, m, c)?
                }
                _ => {
                    let lo = tr.glsl2(ty, mn, a, b)?;
                    let hi = tr.glsl2(ty, mx, a, b)?;
                    let m2 = tr.glsl2(ty, mn, hi, c)?;
                    tr.glsl2(ty, mx, lo, m2)?
                }
            };
            let r = if signed { tr.to_u(r)? } else { r };
            uout(tr, &v, r)?;
        }
        "v_lshrrev_b32" | "v_ashrrev_i32" | "v_lshlrev_b32" | "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_xnor_b32" | "v_bfm_b32" | "v_bcnt_u32_b32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let k31 = tr.u(31);
            let r = match name {
                "v_lshrrev_b32" => {
                    let s = e(tr.b.bitwise_and(u, None, a, k31))?;
                    e(tr.b.shift_right_logical(u, None, b, s))?
                }
                "v_ashrrev_i32" => {
                    let s = e(tr.b.bitwise_and(u, None, a, k31))?;
                    e(tr.b.shift_right_arithmetic(u, None, b, s))?
                }
                "v_lshlrev_b32" => {
                    let s = e(tr.b.bitwise_and(u, None, a, k31))?;
                    e(tr.b.shift_left_logical(u, None, b, s))?
                }
                "v_and_b32" => e(tr.b.bitwise_and(u, None, a, b))?,
                "v_or_b32" => e(tr.b.bitwise_or(u, None, a, b))?,
                "v_xor_b32" => e(tr.b.bitwise_xor(u, None, a, b))?,
                "v_xnor_b32" => {
                    let t = e(tr.b.bitwise_xor(u, None, a, b))?;
                    e(tr.b.not(u, None, t))?
                }
                "v_bfm_b32" => bfm32(tr, a, b)?,
                _ => {
                    let c = e(tr.b.bit_count(u, None, a))?;
                    e(tr.b.i_add(u, None, c, b))?
                }
            };
            uout(tr, &v, r)?;
        }
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            // popcount(mask & lanes_below) + src1. Lane masks (EXEC/VCC and
            // compare results) hold only this lane's bit: in a wave of one no
            // active lane is below, so they count 0. Other masks (-1 for the
            // lane id) use the hardware lane index. Wave-mask mode has the
            // wave's masks, an append done per subgroup its subgroup's.
            let m = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            // (An inline constant is a number, never a compare's mask: 1 counts lane 0 for every
            // lane above it.)
            let number = (129..=208).contains(&v.src[0]) || v.src[0] == 255;
            let m = if tr.wave_masks || tr.sg.ranks.contains(&ins.pc) || number {
                m
            } else {
                let one = tr.u(1);
                let lane_mask = e(tr.b.u_less_than_equal(bt, None, m, one))?;
                let zero = tr.u(0);
                e(tr.b.select(u, None, lane_mask, zero, m))?
            };
            let (lo, hi) = lane_masks(tr)?;
            let lm = if name == "v_mbcnt_lo_u32_b32" { lo } else { hi };
            let x = e(tr.b.bitwise_and(u, None, m, lm))?;
            let c = e(tr.b.bit_count(u, None, x))?;
            let r = e(tr.b.i_add(u, None, c, b))?;
            uout(tr, &v, r)?;
        }
        "v_not_b32" | "v_bfrev_b32" | "v_ffbh_u32" | "v_ffbh_i32" | "v_ffbl_b32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let r = match name {
                "v_not_b32" => e(tr.b.not(u, None, a))?,
                "v_bfrev_b32" => e(tr.b.bit_reverse(u, None, a))?,
                "v_ffbl_b32" => {
                    let r = tr.glsl1(i, GLOp::FindILsb, a)?;
                    tr.to_u(r)?
                }
                _ => {
                    // Count from the MSB; -1 if none.
                    let m = if name == "v_ffbh_u32" {
                        tr.glsl1(i, GLOp::FindUMsb, a)?
                    } else {
                        let ai = tr.to_i(a)?;
                        tr.glsl1(i, GLOp::FindSMsb, ai)?
                    };
                    let m = tr.to_u(m)?;
                    let k31 = tr.u(31);
                    let r = e(tr.b.i_sub(u, None, k31, m))?;
                    let neg1 = tr.u(u32::MAX);
                    let none = e(tr.b.i_equal(bt, None, m, neg1))?;
                    e(tr.b.select(u, None, none, neg1, r))?
                }
            };
            uout(tr, &v, r)?;
        }
        "v_bfe_u32" | "v_bfe_i32" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let k31 = tr.u(31);
            let off = e(tr.b.bitwise_and(u, None, b, k31))?;
            let w = e(tr.b.bitwise_and(u, None, c, k31))?;
            let r = bfe(tr, a, off, w, name == "v_bfe_i32")?;
            uout(tr, &v, r)?;
        }
        // Sums of absolute differences: of the bytes (sad_u8; sad_hi_u8 the sum at bit 16; msad_u8
        // skipping bytes whose src1 byte is 0), the halves (sad_u16) or the dwords (sad_u32), plus
        // src2.
        "v_sad_u8" | "v_sad_hi_u8" | "v_sad_u16" | "v_sad_u32" | "v_msad_u8" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let (w, n) = match name {
                "v_sad_u16" => (16, 2),
                "v_sad_u32" => (32, 1),
                _ => (8, 4),
            };
            let bt = tr.t.bool_;
            let mut sum = tr.u(0);
            for k in 0..n {
                let (x, y) = if w == 32 {
                    (a, b)
                } else {
                    let (ko, kw) = (tr.u(k * w), tr.u(w));
                    (e(tr.b.bit_field_u_extract(u, None, a, ko, kw))?, e(tr.b.bit_field_u_extract(u, None, b, ko, kw))?)
                };
                let hi = tr.glsl2(u, GLOp::UMax, x, y)?;
                let lo = tr.glsl2(u, GLOp::UMin, x, y)?;
                let mut d = e(tr.b.i_sub(u, None, hi, lo))?;
                if name == "v_msad_u8" {
                    let z = tr.u(0);
                    let live = e(tr.b.i_not_equal(bt, None, y, z))?;
                    d = e(tr.b.select(u, None, live, d, z))?;
                }
                sum = e(tr.b.i_add(u, None, sum, d))?;
            }
            if name == "v_sad_hi_u8" {
                let k16 = tr.u(16);
                sum = e(tr.b.shift_left_logical(u, None, sum, k16))?;
            }
            let r = e(tr.b.i_add(u, None, sum, c))?;
            uout(tr, &v, r)?;
        }
        // Per byte, the rounded average: (src0 + src1 + src2's bit 0 of that byte) >> 1.
        "v_lerp_u8" => {
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let mut r = tr.u(0);
            for k in 0..4u32 {
                let (ko, k8, k1) = (tr.u(8 * k), tr.u(8), tr.u(1));
                let x = e(tr.b.bit_field_u_extract(u, None, a, ko, k8))?;
                let y = e(tr.b.bit_field_u_extract(u, None, b, ko, k8))?;
                let z = e(tr.b.bit_field_u_extract(u, None, c, ko, k1))?;
                let s = e(tr.b.i_add(u, None, x, y))?;
                let s = e(tr.b.i_add(u, None, s, z))?;
                let s = e(tr.b.shift_right_logical(u, None, s, k1))?;
                let s = e(tr.b.shift_left_logical(u, None, s, ko))?;
                r = e(tr.b.bitwise_or(u, None, r, s))?;
            }
            uout(tr, &v, r)?;
        }
        "v_bfi_b32" => {
            let m = usrc(tr, ins, &v, 0)?;
            let a = usrc(tr, ins, &v, 1)?;
            let b = usrc(tr, ins, &v, 2)?;
            let x = e(tr.b.bitwise_and(u, None, m, a))?;
            let nm = e(tr.b.not(u, None, m))?;
            let y = e(tr.b.bitwise_and(u, None, nm, b))?;
            let r = e(tr.b.bitwise_or(u, None, x, y))?;
            uout(tr, &v, r)?;
        }
        "v_alignbit_b32" | "v_alignbyte_b32" => {
            // ({a,b} >> shift)[31:0]
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let c = usrc(tr, ins, &v, 2)?;
            let wide = to64(tr, b, a)?;
            let k = tr.u(if name == "v_alignbit_b32" { 31 } else { 3 });
            let mut sh = e(tr.b.bitwise_and(u, None, c, k))?;
            if name == "v_alignbyte_b32" {
                let k3 = tr.u(3);
                sh = e(tr.b.shift_left_logical(u, None, sh, k3))?;
            }
            let r64 = e(tr.b.shift_right_logical(tr.t.u64, None, wide, sh))?;
            let r = e(tr.b.u_convert(u, None, r64))?;
            uout(tr, &v, r)?;
        }
        "v_perm_b32" => {
            // Byte permute of {src0, src1} by selector src2.
            let a = usrc(tr, ins, &v, 0)?;
            let b = usrc(tr, ins, &v, 1)?;
            let s = usrc(tr, ins, &v, 2)?;
            let wide = to64(tr, b, a)?;
            let mut r = tr.u(0);
            for k in 0..4u32 {
                let ko = tr.u(k * 8);
                let k8 = tr.u(8);
                let sel = e(tr.b.bit_field_u_extract(u, None, s, ko, k8))?;
                let k7 = tr.u(7);
                let idx = e(tr.b.bitwise_and(u, None, sel, k7))?;
                let k3 = tr.u(3);
                let sh = e(tr.b.shift_left_logical(u, None, idx, k3))?;
                let byte64 = e(tr.b.shift_right_logical(tr.t.u64, None, wide, sh))?;
                let byte = e(tr.b.u_convert(u, None, byte64))?;
                let kff = tr.u(0xFF);
                let byte = e(tr.b.bitwise_and(u, None, byte, kff))?;
                // Selectors >= 12 produce constants (0x00 for 12, 0xff for >= 13).
                let k12 = tr.u(12);
                let k13 = tr.u(13);
                let is12 = e(tr.b.i_equal(bt, None, sel, k12))?;
                let ge13 = e(tr.b.u_greater_than_equal(bt, None, sel, k13))?;
                let k8b = tr.u(8);
                let lt8 = e(tr.b.u_less_than(bt, None, sel, k8b))?;
                let z = tr.u(0);
                let x = e(tr.b.select(u, None, lt8, byte, z))?;
                let x = e(tr.b.select(u, None, is12, z, x))?;
                let x = e(tr.b.select(u, None, ge13, kff, x))?;
                let xs = e(tr.b.shift_left_logical(u, None, x, ko))?;
                r = e(tr.b.bitwise_or(u, None, r, xs))?;
            }
            uout(tr, &v, r)?;
        }
        // ---- f64 arithmetic, with the device's Float64 (`super::float64`; Metal has none): the
        // operands' register pairs as doubles, the result back in a pair.
        "v_cvt_f64_i32" | "v_cvt_f64_u32" | "v_cvt_f64_f32" | "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_rcp_f64" | "v_rsq_f64" | "v_sqrt_f64" | "v_mul_f64" | "v_add_f64" | "v_fma_f64" | "v_min_f64" | "v_max_f64" | "v_trunc_f64" | "v_floor_f64" | "v_ceil_f64" | "v_rndne_f64" | "v_fract_f64"
            if super::float64() =>
        {
            f64_op(tr, ins, &v, name)?;
        }
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
            let s = usrc(tr, ins, &v, 0)?;
            let (blo, bhi) = vsrc64(tr, ins, v.src[1])?;
            let b = to64(tr, blo, bhi)?;
            let k = tr.u(63);
            let sh = e(tr.b.bitwise_and(u, None, s, k))?;
            let r = match name {
                "v_lshlrev_b64" => e(tr.b.shift_left_logical(tr.t.u64, None, b, sh))?,
                "v_lshrrev_b64" => e(tr.b.shift_right_logical(tr.t.u64, None, b, sh))?,
                _ => e(tr.b.shift_right_arithmetic(tr.t.u64, None, b, sh))?,
            };
            let (l, h) = from64(tr, r)?;
            let en = tr.active()?;
            for (k, x) in [(0u32, l), (1, h)] {
                let old = tr.vreg(v.dst as u32 + k)?;
                let nv = e(tr.b.select(u, None, en, x, old))?;
                tr.set_vreg_raw(v.dst as u32 + k, nv)?;
            }
        }
        _ => unsupported(tr, ins),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{
        dr::{Builder, Operand},
        spirv::{FunctionControl, Op},
    };

    /// The emitted class test as a function of the value's bits and the mask.
    fn class_evaluator(half: bool) -> impl Fn(u32, u32) -> bool {
        let mut b = Builder::new();
        let u = b.type_int(32, 0);
        let bt = b.type_bool();
        let ty = b.type_function(bt, [u, u]);
        b.begin_function(bt, None, FunctionControl::NONE, ty).unwrap();
        let raw = b.function_parameter(u).unwrap();
        let mask = b.function_parameter(u).unwrap();
        b.begin_block(None).unwrap();
        let result = fclass_bits(&mut b, u, bt, raw, mask, half).unwrap();
        b.ret_value(result).unwrap();
        b.end_function().unwrap();
        let module = b.module();
        let mut constants = std::collections::HashMap::new();
        for i in &module.types_global_values {
            if i.class.opcode == Op::Constant {
                let Operand::LiteralBit32(v) = i.operands[0] else { panic!("constant") };
                constants.insert(i.result_id.unwrap(), v);
            }
        }
        move |bits, m| {
            let mut values = constants.clone();
            values.insert(raw, bits);
            values.insert(mask, m);
            for i in &module.functions[0].blocks[0].instructions {
                let args: Vec<u32> = i.operands.iter().map(|o| match o {
                    Operand::IdRef(id) => values[id],
                    _ => panic!("non-id operand: {o:?}"),
                }).collect();
                let x = match i.class.opcode {
                    Op::BitwiseAnd => args[0] & args[1],
                    Op::IEqual => (args[0] == args[1]) as u32,
                    Op::INotEqual => (args[0] != args[1]) as u32,
                    Op::UGreaterThan => (args[0] > args[1]) as u32,
                    Op::ULessThan => (args[0] < args[1]) as u32,
                    Op::Select => if args[0] != 0 { args[1] } else { args[2] },
                    Op::ReturnValue => return args[0] != 0,
                    op => panic!("classification must use integer operations, got {op:?}"),
                };
                values.insert(i.result_id.unwrap(), x);
            }
            panic!("no result")
        }
    }

    #[test]
    fn half_classes_are_told_by_their_own_encoding() {
        let eval = class_evaluator(true);
        let cases = [
            (0x7c01, 0), (0xfdff, 0), (0x7e00, 1), (0xffff, 1), (0xfc00, 2), (0xbc00, 3), (0x8400, 3),
            (0x8001, 4), (0x83ff, 4), (0x8000, 5), (0, 6), (1, 7), (0x03ff, 7), (0x0400, 8), (0x7bff, 8), (0x7c00, 9),
        ];
        for (bits, class) in cases {
            for mask in 0..1024 {
                assert_eq!(eval(bits, mask), mask & (1 << class) != 0, "bits={bits:04x} mask={mask}");
            }
        }
    }

    // Execute the emitted integer expression, not a second copy of its algorithm.
    // This needs neither a Vulkan device nor any title data.
    #[test]
    fn class_spirv_distinguishes_all_ieee_classes_and_nan_payloads() {
        let eval = class_evaluator(false);
        let cases = [
            (0x7f80_0001, 0), (0xffbf_ffff, 0),
            (0x7fc0_0000, 1), (0xffff_ffff, 1), (0x7fff_e000, 1),
            (0xff80_0000, 2), (0xbf80_0000, 3), (0x8080_0000, 3),
            (0x8000_0001, 4), (0x807f_ffff, 4), (0x8000_0000, 5),
            (0, 6), (1, 7), (0x007f_ffff, 7),
            (0x0080_0000, 8), (0x7f7f_ffff, 8), (0x7f80_0000, 9),
        ];
        for (bits, class) in cases {
            for mask in 0..1024 {
                assert_eq!(eval(bits, mask), mask & (1 << class) != 0, "bits={bits:08x} mask={mask}");
            }
        }
        // Every sign/quiet combination and a selection of payloads must be rejected
        // by the scatter's negative-finite mask, including half NaNs widened to f32.
        for sign in [0, 0x8000_0000] {
            for payload in [1, 0x2000, 0x3f_ffff, 0x40_0000, 0x7f_ffff] {
                assert!(!eval(sign | 0x7f80_0000 | payload, 56));
            }
        }
    }

    // The emitted pack, run with the GLSL packs modelled as the hardware's
    // round-to-nearest-even conversion, against the emulator's bit-exact
    // round-toward-zero reference.
    #[test]
    fn pkrtz_spirv_rounds_toward_zero() {
        use crate::emu::{f32_to_half, f32_to_half_rtz, half_to_f32};
        let mut b = Builder::new();
        let glsl = b.ext_inst_import("GLSL.std.450");
        let u = b.type_int(32, 0);
        let f = b.type_float(32, None);
        let bt = b.type_bool();
        let v2f = b.type_vector(f, 2);
        let bv2 = b.type_vector(bt, 2);
        let ty = b.type_function(u, [v2f]);
        b.begin_function(u, None, FunctionControl::NONE, ty).unwrap();
        let arg = b.function_parameter(v2f).unwrap();
        b.begin_block(None).unwrap();
        let result = pack_half_rtz(&mut b, glsl, (u, bt, v2f, bv2), arg).unwrap();
        b.ret_value(result).unwrap();
        b.end_function().unwrap();
        let module = b.module();
        let mut constants: std::collections::HashMap<Word, Vec<u32>> = std::collections::HashMap::new();
        for i in &module.types_global_values {
            if i.class.opcode == Op::Constant {
                let Operand::LiteralBit32(v) = i.operands[0] else { panic!("constant") };
                constants.insert(i.result_id.unwrap(), vec![v]);
            }
        }
        let fl = |x: u32| f32::from_bits(x);
        let eval = |x: f32, y: f32| -> u32 {
            let mut values = constants.clone();
            values.insert(arg, vec![x.to_bits(), y.to_bits()]);
            for i in &module.functions[0].blocks[0].instructions {
                let get = |k: usize, values: &std::collections::HashMap<Word, Vec<u32>>| match &i.operands[k] {
                    Operand::IdRef(id) => values[id].clone(),
                    o => panic!("operand {o:?}"),
                };
                let r: Vec<u32> = match i.class.opcode {
                    Op::ExtInst => {
                        let Operand::LiteralExtInstInteger(op) = i.operands[1] else { panic!("ext inst") };
                        let a = get(2, &values);
                        match op {
                            x if x == GLOp::PackHalf2x16 as u32 => vec![f32_to_half(fl(a[0])) as u32 | (f32_to_half(fl(a[1])) as u32) << 16],
                            x if x == GLOp::UnpackHalf2x16 as u32 => vec![half_to_f32(a[0] as u16).to_bits(), half_to_f32((a[0] >> 16) as u16).to_bits()],
                            x if x == GLOp::FAbs as u32 => a.iter().map(|v| v & 0x7fff_ffff).collect(),
                            op => panic!("ext inst {op}"),
                        }
                    }
                    Op::FOrdGreaterThan => {
                        let (a, c) = (get(0, &values), get(1, &values));
                        a.iter().zip(&c).map(|(p, q)| (fl(*p) > fl(*q)) as u32).collect()
                    }
                    Op::CompositeExtract => {
                        let Operand::LiteralBit32(k) = i.operands[1] else { panic!("index") };
                        vec![get(0, &values)[k as usize]]
                    }
                    Op::Select => vec![if get(0, &values)[0] != 0 { get(1, &values)[0] } else { get(2, &values)[0] }],
                    Op::BitwiseOr => vec![get(0, &values)[0] | get(1, &values)[0]],
                    Op::ISub => vec![get(0, &values)[0].wrapping_sub(get(1, &values)[0])],
                    Op::ReturnValue => return get(0, &values)[0],
                    op => panic!("unexpected {op:?}"),
                };
                values.insert(i.result_id.unwrap(), r);
            }
            panic!("no result")
        };
        let mut cases: Vec<f32> = vec![
            65504.0, 65519.0, 65520.0, 65535.0, 70000.0, 1e6, f32::MAX, -65519.0, -65520.0, -70000.0, -1e6,
            f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, 0.0, -0.0, 1.0, -1.0, 1.9999, 2.0, -1.9999,
            0.1, -0.1, 1.0 / 3.0, 3.14159, 1000.7, 6.0e-5, 6.1e-5, 5.96e-8, 3.0e-8, 1.0e-7, -1.0e-7, 1.0e-40,
            f32::from_bits(0x3880_1fff), f32::from_bits(0x3880_1000), f32::from_bits(0x3880_3000),
        ];
        // And a sweep of bit patterns across the half range and past it.
        let mut x = 0x3300_0000u32;
        while x < 0x4800_0000 {
            cases.push(f32::from_bits(x));
            cases.push(-f32::from_bits(x));
            x += 0x0000_1235;
        }
        for &a in &cases {
            let got = eval(a, -a);
            let want = f32_to_half_rtz(a) as u32 | (f32_to_half_rtz(-a) as u32) << 16;
            assert_eq!(got, want, "x={a:e} ({:#010x}): {got:#010x} != {want:#010x}", a.to_bits());
        }
        // The named edges.
        assert_eq!(f32_to_half_rtz(65520.0), 0x7bff);
        assert_eq!(f32_to_half_rtz(70000.0), 0x7bff);
        assert_eq!(f32_to_half_rtz(-1e6), 0xfbff);
        assert_eq!(f32_to_half_rtz(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_half_rtz(1.9999), 0x3fff);
        assert_eq!(f32_to_half_rtz(f32::NAN) & 0x7c00, 0x7c00);
        assert_ne!(f32_to_half_rtz(f32::NAN) & 0x3ff, 0);
    }

    // The format conversion's saturation, emitted and run, then packed as the
    // hardware rounds (to nearest even): finite overflow to +-65504.
    #[test]
    fn half_format_conversion_saturates_finite_overflow() {
        use crate::emu::f32_to_half;
        let mut b = Builder::new();
        let glsl = b.ext_inst_import("GLSL.std.450");
        let f = b.type_float(32, None);
        let bt = b.type_bool();
        let ty = b.type_function(f, [f]);
        b.begin_function(f, None, FunctionControl::NONE, ty).unwrap();
        let arg = b.function_parameter(f).unwrap();
        b.begin_block(None).unwrap();
        let result = saturate_half_range(&mut b, glsl, (f, bt), arg).unwrap();
        b.ret_value(result).unwrap();
        b.end_function().unwrap();
        let module = b.module();
        let mut constants = std::collections::HashMap::new();
        for i in &module.types_global_values {
            if i.class.opcode == Op::Constant {
                let Operand::LiteralBit32(v) = i.operands[0] else { panic!("constant") };
                constants.insert(i.result_id.unwrap(), v);
            }
        }
        let fl = f32::from_bits;
        let eval = |x: f32| -> f32 {
            let mut values = constants.clone();
            values.insert(arg, x.to_bits());
            for i in &module.functions[0].blocks[0].instructions {
                let id = |k: usize| match &i.operands[k] {
                    Operand::IdRef(id) => values[id],
                    o => panic!("operand {o:?}"),
                };
                let r: u32 = match i.class.opcode {
                    Op::ExtInst => {
                        let Operand::LiteralExtInstInteger(op) = i.operands[1] else { panic!("ext inst") };
                        let a = fl(id(2));
                        match op {
                            x if x == GLOp::FAbs as u32 => a.abs().to_bits(),
                            x if x == GLOp::FClamp as u32 => a.clamp(fl(id(3)), fl(id(4))).to_bits(),
                            op => panic!("ext inst {op}"),
                        }
                    }
                    Op::FOrdLessThan => (fl(id(0)) < fl(id(1))) as u32,
                    Op::Select => if id(0) != 0 { id(1) } else { id(2) },
                    Op::ReturnValue => return fl(id(0)),
                    op => panic!("unexpected {op:?}"),
                };
                values.insert(i.result_id.unwrap(), r);
            }
            panic!("no result")
        };
        let cases: [(f32, u16); 16] = [
            (65504.0, 0x7bff), (65519.0, 0x7bff), (65520.0, 0x7bff), (70000.0, 0x7bff), (1e6, 0x7bff), (f32::MAX, 0x7bff),
            (-65520.0, 0xfbff), (-70000.0, 0xfbff), (-1e6, 0xfbff),
            (f32::INFINITY, 0x7c00), (f32::NEG_INFINITY, 0xfc00),
            (1.0, 0x3c00), (-2.0, 0xc000), (0.0, 0x0000), (-0.0, 0x8000), (5.96e-8, 0x0001),
        ];
        for (x, want) in cases {
            assert_eq!(f32_to_half(eval(x)), want, "x={x:e}");
        }
        // Ordinary values keep round-to-nearest-even (unchanged by the saturation).
        let mut x = 0x3300_0000u32;
        while x < 0x477f_e000 {
            for v in [fl(x), -fl(x)] {
                assert_eq!(eval(v).to_bits(), v.to_bits(), "x={v:e}");
            }
            x += 0x0000_1235;
        }
        let n = eval(f32::NAN);
        assert!(n.is_nan());
        assert_eq!(f32_to_half(n) & 0x7c00, 0x7c00);
    }
}
