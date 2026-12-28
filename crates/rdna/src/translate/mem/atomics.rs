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
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (ma, ops) = aligned(4);
    let read = vol(tr, ma);
    let ol = e(tr.b.load(u, None, lo, read, ops.clone()))?;
    let oh = e(tr.b.load(u, None, hi, read, ops.clone()))?;
    let Some((old, new)) = x2_new(tr, op, [ol, oh], v, cmp)? else { return Ok(None) };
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

/// `atomic_x2` on a buffer: sums and bits by an atomic on each half (a sum's carry goes into the
/// high one's), so that none is lost; an operand that changes nothing (a poll: `or_x2` of 0) only
/// reads, past the GPU core's cache. The others read and write as `atomic_x2`. Both halves in one
/// access of the u64 at `pair` wherever the buffer has such a view: Metal promises no more for it
/// than for two, but on Apple's GPUs it is whole, while in two a reader met the halves of
/// different writes (a chained prefix sum's state with the value before it).
pub(super) fn buffer_atomic_x2(tr: &mut T, op: &str, lo: Word, hi: Word, pair: Option<Word>, v: [Word; 2], cmp: Option<[Word; 2]>) -> R<Option<(Word, Word)>> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let was = std::mem::replace(&mut tr.volatile_loads, true);
    let r = (|| {
        if !matches!(op, "add" | "sub" | "and" | "or" | "xor") {
            let Some(p) = pair else { return atomic_x2(tr, op, lo, hi, v, cmp) };
            let old = load_pair(tr, p)?;
            let Some((was, new)) = x2_new(tr, op, old, v, cmp)? else { return Ok(None) };
            let changed = e(tr.b.i_not_equal(bt, None, new, was))?;
            tr.guarded(changed, &mut |tr| {
                let (ma, ops) = aligned(8);
                ok(tr.b.store(p, new, ma, ops))
            })?;
            return Ok(Some((old[0], old[1])));
        }
        let none = tr.u(if op == "and" { u32::MAX } else { 0 });
        let l = e(tr.b.i_equal(bt, None, v[0], none))?;
        let h = e(tr.b.i_equal(bt, None, v[1], none))?;
        let idle = e(tr.b.logical_and(bt, None, l, h))?;
        let old = super::paging::either(
            tr,
            idle,
            &[u, u],
            &mut |tr| {
                if let Some(p) = pair {
                    return Ok(load_pair(tr, p)?.to_vec());
                }
                let (ma, ops) = aligned(4);
                let ma = vol(tr, ma);
                Ok(vec![e(tr.b.load(u, None, lo, ma, ops.clone()))?, e(tr.b.load(u, None, hi, ma, ops))?])
            },
            &mut |tr| {
                let dev = spirv::Scope::Device;
                let ol = atomic_op(tr, op, lo, dev, v[0], None)?.ok_or("64-bit atomic's low half")?;
                let mut x = v[1];
                if matches!(op, "add" | "sub") {
                    // (Past the low half's end: a sum smaller than what was added, or less there
                    // than is taken.)
                    let over = if op == "add" {
                        let sum = e(tr.b.i_add(u, None, ol, v[0]))?;
                        e(tr.b.u_less_than(bt, None, sum, v[0]))?
                    } else {
                        e(tr.b.u_less_than(bt, None, ol, v[0]))?
                    };
                    let (z, one) = (tr.u(0), tr.u(1));
                    let c = e(tr.b.select(u, None, over, one, z))?;
                    x = e(tr.b.i_add(u, None, x, c))?;
                }
                let oh = atomic_op(tr, op, hi, dev, x, None)?.ok_or("64-bit atomic's high half")?;
                Ok(vec![ol, oh])
            },
        )?;
        Ok(Some((old[0], old[1])))
    })();
    tr.volatile_loads = was;
    r
}

/// The u64 at `p` in one load: (low, high).
fn load_pair(tr: &mut T, p: Word) -> R<[Word; 2]> {
    let (ma, ops) = aligned(8);
    let ma = vol(tr, ma);
    let x = e(tr.b.load(tr.t.u64, None, p, ma, ops))?;
    let w = e(tr.b.bitcast(tr.t.v2u, None, x))?;
    Ok([e(tr.b.composite_extract(tr.t.u32, None, w, [0]))?, e(tr.b.composite_extract(tr.t.u32, None, w, [1]))?])
}

/// What a 64-bit atomic makes of the value `old` (low, high): (that value, the new one) as u64.
fn x2_new(tr: &mut T, op: &str, old: [Word; 2], v: [Word; 2], cmp: Option<[Word; 2]>) -> R<Option<(Word, Word)>> {
    let (u64t, bt) = (tr.t.u64, tr.t.bool_);
    let old = u64_of(tr, old[0], old[1])?;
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
    Ok(Some((old, new)))
}

/// Locks of `lds_locked_x2`, dwords after the program's own LDS (`T::lds_locks`).
pub(super) const LDS_LOCKS: u32 = 64;

/// A 64-bit LDS atomic on the dword pair at dword `i`, one invocation at a time under the pair's
/// lock: workgroup memory has 32-bit atomics only (Metal), and these operations need both halves
/// at once. The old value (low, high).
///
/// A lane that has its turn stays in the loop until every lane of its subgroup has had one: were it
/// to leave alone, a compiler may move what it does under the lock past the loop, where it waits
/// for lanes that wait for the lock. (`subgroupAny` as the loop's condition forbids that.)
pub(super) fn lds_locked_x2(tr: &mut T, op: &str, i: Word, v: [Word; 2], cmp: Option<[Word; 2]>) -> R<Option<(Word, Word)>> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (z, one) = (tr.u(0), tr.u(1));
    let i1 = e(tr.b.i_add(u, None, i, one))?;
    let (lo, hi) = (tr.lds_ptr(i)?, tr.lds_ptr(i1)?);
    let Some(base) = tr.lds_locks else {
        // (No room for the locks beside the program's LDS: both halves, not at once.)
        return atomic_x2(tr, op, lo, hi, v, cmp);
    };
    let (kb, km) = (tr.u(base), tr.u(LDS_LOCKS - 1));
    let k = e(tr.b.shift_right_logical(u, None, i, one))?;
    let k = e(tr.b.bitwise_and(u, None, k, km))?;
    let k = e(tr.b.i_add(u, None, kb, k))?;
    let lock = tr.lds_ptr(k)?;
    let scope = tr.u(spirv::Scope::Workgroup as u32);
    let mem = tr.lds_semantics();
    let acquire = tr.u((spirv::MemorySemantics::ACQUIRE | mem).bits());
    let release = tr.u((spirv::MemorySemantics::RELEASE | mem).bits());
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    tr.b.capability(spirv::Capability::GroupNonUniform);
    tr.b.capability(spirv::Capability::GroupNonUniformVote);
    let (no, yes) = (tr.b.constant_false(bt), tr.b.constant_true(bt));
    let [pre, hdr, body, attempt, held, tried, turn, cont, merge] = std::array::from_fn(|_| tr.b.id());
    let [done1, lo1, hi1] = std::array::from_fn(|_| tr.b.id());
    ok(tr.b.branch(pre))?;
    e(tr.b.begin_block(Some(pre)))?;
    ok(tr.b.branch(hdr))?;
    e(tr.b.begin_block(Some(hdr)))?;
    let done = e(tr.b.phi(bt, None, [(no, pre), (done1, cont)]))?;
    let old_lo = e(tr.b.phi(u, None, [(z, pre), (lo1, cont)]))?;
    let old_hi = e(tr.b.phi(u, None, [(z, pre), (hi1, cont)]))?;
    ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    ok(tr.b.selection_merge(turn, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(done, turn, attempt, []))?;
    e(tr.b.begin_block(Some(attempt)))?;
    let was = e(tr.b.atomic_exchange(u, None, lock, scope, acquire, one))?;
    let free = e(tr.b.i_equal(bt, None, was, z))?;
    ok(tr.b.selection_merge(tried, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(free, held, tried, []))?;
    e(tr.b.begin_block(Some(held)))?;
    // (Atomic loads and stores: other lanes read these dwords at any time.)
    let l = e(tr.b.atomic_load(u, None, lo, scope, z))?;
    let h = e(tr.b.atomic_load(u, None, hi, scope, z))?;
    let new = x2_new(tr, op, [l, h], v, cmp)?;
    if let Some((_, new)) = new {
        let w = e(tr.b.bitcast(tr.t.v2u, None, new))?;
        let nl = e(tr.b.composite_extract(u, None, w, [0]))?;
        let nh = e(tr.b.composite_extract(u, None, w, [1]))?;
        ok(tr.b.atomic_store(lo, scope, z, nl))?;
        ok(tr.b.atomic_store(hi, scope, z, nh))?;
    }
    ok(tr.b.atomic_store(lock, scope, release, z))?;
    ok(tr.b.branch(tried))?;
    e(tr.b.begin_block(Some(tried)))?;
    let d2 = e(tr.b.phi(bt, None, [(no, attempt), (yes, held)]))?;
    let l2 = e(tr.b.phi(u, None, [(z, attempt), (l, held)]))?;
    let h2 = e(tr.b.phi(u, None, [(z, attempt), (h, held)]))?;
    ok(tr.b.branch(turn))?;
    e(tr.b.begin_block(Some(turn)))?;
    e(tr.b.phi(bt, Some(done1), [(yes, body), (d2, tried)]))?;
    e(tr.b.phi(u, Some(lo1), [(old_lo, body), (l2, tried)]))?;
    e(tr.b.phi(u, Some(hi1), [(old_hi, body), (h2, tried)]))?;
    let left = e(tr.b.logical_not(bt, None, done1))?;
    let any = e(tr.b.group_non_uniform_any(bt, None, sg, left))?;
    ok(tr.b.branch_conditional(any, cont, merge, []))?;
    e(tr.b.begin_block(Some(cont)))?;
    ok(tr.b.branch(hdr))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(new.map(|_| (lo1, hi1)))
}
