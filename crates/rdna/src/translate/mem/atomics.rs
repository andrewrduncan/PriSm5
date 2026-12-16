//! Atomic operations on memory.

use super::*;

pub(super) fn atomic_op(tr: &mut T, op: &str, p: Word, scope: spirv::Scope, v: Word, cmp: Option<Word>) -> R<Option<Word>> {
    let u = tr.t.u32;
    atomic_op_ty(tr, u, op, p, scope, v, cmp)
}

/// `atomic_op` on a pointer to a 32-bit integer of type `u` (u32, or i32 for signed image texels).
pub(super) fn atomic_op_ty(tr: &mut T, u: Word, op: &str, p: Word, scope: spirv::Scope, v: Word, cmp: Option<Word>) -> R<Option<Word>> {
    let scope = tr.u(scope as u32);
    let sem = tr.u(0);
    Ok(Some(match op {
        "swap" => e(tr.b.atomic_exchange(u, None, p, scope, sem, v))?,
        "cmpswap" => {
            let c = cmp.unwrap_or(v);
            e(tr.b.atomic_compare_exchange(u, None, p, scope, sem, sem, v, c))?
        }
        "add" => e(tr.b.atomic_i_add(u, None, p, scope, sem, v))?,
        "sub" => e(tr.b.atomic_i_sub(u, None, p, scope, sem, v))?,
        "smin" | "min_i32" => e(tr.b.atomic_s_min(u, None, p, scope, sem, v))?,
        "umin" | "min_u32" => e(tr.b.atomic_u_min(u, None, p, scope, sem, v))?,
        "smax" | "max_i32" => e(tr.b.atomic_s_max(u, None, p, scope, sem, v))?,
        "umax" | "max_u32" => e(tr.b.atomic_u_max(u, None, p, scope, sem, v))?,
        "and" => e(tr.b.atomic_and(u, None, p, scope, sem, v))?,
        "or" => e(tr.b.atomic_or(u, None, p, scope, sem, v))?,
        "xor" => e(tr.b.atomic_xor(u, None, p, scope, sem, v))?,
        _ => return Ok(None),
    }))
}

/// `act` without fragment helper lanes: memory writes (atomics) from helper invocations have no
/// effect on hardware.
pub(super) fn not_helper(tr: &mut T, act: Word) -> R<Word> {
    if tr.spec.stage != Stage::Fragment {
        return Ok(act);
    }
    let bt = tr.t.bool_;
    let hv = match tr.helper_var {
        Some(v) => v,
        None => {
            let v = tr.input(bt, Some(BuiltIn::HelperInvocation), None);
            tr.helper_var = Some(v);
            v
        }
    };
    let h = e(tr.b.load(bt, None, hv, None, []))?;
    let nh = e(tr.b.logical_not(bt, None, h))?;
    e(tr.b.logical_and(bt, None, act, nh))
}

/// An atomic read-modify-write of the u32 at `p` by compare-exchange loop: `f(old)` gives the
/// new value. The old value.
pub(super) fn atomic_cas(tr: &mut T, p: Word, f: &mut dyn FnMut(&mut T, Word) -> R<Word>) -> R<Word> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (hdr, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.branch(hdr))?;
    e(tr.b.begin_block(Some(hdr)))?;
    ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let old = e(tr.b.atomic_load(u, None, p, scope, sem))?;
    let new = f(tr, old)?;
    let r = e(tr.b.atomic_compare_exchange(u, None, p, scope, sem, sem, new, old))?;
    let done = e(tr.b.i_equal(bt, None, r, old))?;
    ok(tr.b.branch_conditional(done, merge, cont, []))?;
    e(tr.b.begin_block(Some(cont)))?;
    ok(tr.b.branch(hdr))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(r)
}

/// Atomics SPIR-V has no instruction for, done by compare-exchange: float min/max (fmin, fmax,
/// min_f32, max_f32), inc and dec (wrapping at the operand), csub (saturating at 0).
pub(super) fn atomic_emulated(tr: &mut T, op: &str, p: Word, v: Word) -> R<Option<Word>> {
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let op = op.to_string();
    if !matches!(op.as_str(), "fmin" | "fmax" | "min_f32" | "max_f32" | "fadd" | "add_f32" | "inc" | "dec" | "csub") {
        return Ok(None);
    }
    let r = atomic_cas(tr, p, &mut |tr, old| {
        Ok(match op.as_str() {
            "fadd" | "add_f32" => {
                let a = e(tr.b.bitcast(f, None, old))?;
                let b = e(tr.b.bitcast(f, None, v))?;
                let m = e(tr.b.f_add(f, None, a, b))?;
                e(tr.b.bitcast(u, None, m))?
            }
            "fmin" | "fmax" | "min_f32" | "max_f32" => {
                let a = e(tr.b.bitcast(f, None, old))?;
                let b = e(tr.b.bitcast(f, None, v))?;
                let m = if op.contains("min") { tr.glsl2(f, GLOp::NMin, a, b)? } else { tr.glsl2(f, GLOp::NMax, a, b)? };
                e(tr.b.bitcast(u, None, m))?
            }
            "inc" => {
                // old >= v ? 0 : old + 1
                let one = tr.u(1);
                let z = tr.u(0);
                let n = e(tr.b.i_add(u, None, old, one))?;
                let ge = e(tr.b.u_greater_than_equal(bt, None, old, v))?;
                e(tr.b.select(u, None, ge, z, n))?
            }
            "dec" => {
                // old == 0 || old > v ? v : old - 1
                let one = tr.u(1);
                let z = tr.u(0);
                let n = e(tr.b.i_sub(u, None, old, one))?;
                let is0 = e(tr.b.i_equal(bt, None, old, z))?;
                let gt = e(tr.b.u_greater_than(bt, None, old, v))?;
                let w = e(tr.b.logical_or(bt, None, is0, gt))?;
                e(tr.b.select(u, None, w, v, n))?
            }
            _ => {
                // csub: old - v, clamped at 0.
                let z = tr.u(0);
                let n = e(tr.b.i_sub(u, None, old, v))?;
                let lt = e(tr.b.u_less_than(bt, None, old, v))?;
                e(tr.b.select(u, None, lt, z, n))?
            }
        })
    })?;
    Ok(Some(r))
}

/// A 64-bit atomic on the u64 at `p` (`crate::translate::buffer_int64_atomics`). The old value (low, high).
pub(super) fn atomic_u64(tr: &mut T, op: &str, p: Word, v: [Word; 2], cmp: Option<[Word; 2]>) -> R<Option<(Word, Word)>> {
    tr.b.capability(spirv::Capability::Int64Atomics);
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let x = u64_of(tr, v[0], v[1])?;
    let c = match cmp {
        Some(c) => Some(u64_of(tr, c[0], c[1])?),
        None => None,
    };
    let Some(old) = atomic_op_ty(tr, u64t, op, p, spirv::Scope::Device, x, c)? else { return Ok(None) };
    let w = e(tr.b.bitcast(tr.t.v2u, None, old))?;
    Ok(Some((e(tr.b.composite_extract(u, None, w, [0]))?, e(tr.b.composite_extract(u, None, w, [1]))?)))
}

/// A 64-bit atomic (`*_x2`) on two dwords (`lo`, `hi` pointers) where the device has no 64-bit
/// atomics: read, combine, write back. Not atomic as a whole. Nothing is written when the value
/// stays the same: programs poll with `or_x2` of 0, and writing back what was read undid what
/// another wave had published since. `cmpswap_x2` compares both dwords. The old value (low, high).
pub(super) fn atomic_x2(tr: &mut T, op: &str, lo: Word, hi: Word, v: [Word; 2], cmp: Option<[Word; 2]>) -> R<Option<(Word, Word)>> {
    let (u, u64t, bt) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let (ma, ops) = aligned(4);
    let ol = e(tr.b.load(u, None, lo, ma, ops.clone()))?;
    let oh = e(tr.b.load(u, None, hi, ma, ops.clone()))?;
    let old = u64_of(tr, ol, oh)?;
    let x = u64_of(tr, v[0], v[1])?;
    let new = match op {
        "swap" => x,
        "cmpswap" => {
            let c = cmp.unwrap_or(v);
            let c = u64_of(tr, c[0], c[1])?;
            let eq = e(tr.b.i_equal(bt, None, old, c))?;
            e(tr.b.select(u64t, None, eq, x, old))?
        }
        "add" => e(tr.b.i_add(u64t, None, old, x))?,
        "sub" => e(tr.b.i_sub(u64t, None, old, x))?,
        "and" => e(tr.b.bitwise_and(u64t, None, old, x))?,
        "or" => e(tr.b.bitwise_or(u64t, None, old, x))?,
        "xor" => e(tr.b.bitwise_xor(u64t, None, old, x))?,
        "umin" | "umax" | "smin" | "smax" => {
            let lt = if op.starts_with('u') { e(tr.b.u_less_than(bt, None, x, old))? } else { e(tr.b.s_less_than(bt, None, x, old))? };
            let (a, b) = if op.ends_with("min") { (x, old) } else { (old, x) };
            e(tr.b.select(u64t, None, lt, a, b))?
        }
        _ => return Ok(None),
    };
    let nv = e(tr.b.bitcast(tr.t.v2u, None, new))?;
    let nl = e(tr.b.composite_extract(u, None, nv, [0]))?;
    let nh = e(tr.b.composite_extract(u, None, nv, [1]))?;
    let changed = e(tr.b.i_not_equal(bt, None, new, old))?;
    tr.guarded(changed, &mut |tr| {
        ok(tr.b.store(lo, nl, ma, ops.clone()))?;
        ok(tr.b.store(hi, nh, ma, ops.clone()))
    })?;
    Ok(Some((ol, oh)))
}
