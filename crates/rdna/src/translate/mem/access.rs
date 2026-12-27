//! Reads and writes of bound buffers, dword by dword or as vectors.

use super::*;

pub(super) fn dword_ptr(tr: &mut T, var: Word, idx: Word) -> R<Word> {
    let var = if tr.scalar_load { tr.scalar_view(var) } else { var };
    let z = tr.u(0);
    e(tr.b.access_chain(tr.t.sb_u32, None, var, [z, idx]))
}

/// `Spec::addresses`: the resource a buffer placeholder stands for.
pub(super) fn addressed(tr: &T, var: Word) -> Option<usize> {
    tr.buffer_res.get(&var).copied()
}

/// The u64 of two dwords (low, high).
pub(super) fn u64_of(tr: &mut T, lo: Word, hi: Word) -> R<Word> {
    let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    e(tr.b.bitcast(tr.t.u64, None, v))
}

/// A device pointer to `ty` (`bytes` wide) at byte `off` of the bound range
/// of address-mode resource `r`, and whether the access lies inside the
/// range; outside it the pointer is the zero page's (loads read 0; stores
/// and atomics are skipped by their callers).
pub(super) fn addr_ref(tr: &mut T, r: usize, off: Word, ty: Word, bytes: u32) -> R<(Word, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    if let Some(v) = tr.rt_vsharp.filter(|v| v.r == r) {
        return rt_ref(tr, v, off, ty, bytes);
    }
    let (base, range) = match tr.addr_vals.get(&r) {
        Some(&v) => v,
        None => {
            let lo = tr.addr_info(r, 0)?;
            let hi = tr.addr_info(r, 1)?;
            let range = tr.addr_info(r, 2)?;
            (u64_of(tr, lo, hi)?, range)
        }
    };
    // off + bytes <= range without wrapping: range >= bytes, off <= range - bytes.
    let nb = tr.u(bytes);
    let fits = e(tr.b.u_greater_than_equal(b, None, range, nb))?;
    let lim = e(tr.b.i_sub(u, None, range, nb))?;
    let le = e(tr.b.u_less_than_equal(b, None, off, lim))?;
    let inr = e(tr.b.logical_and(b, None, fits, le))?;
    let o = e(tr.b.u_convert(u64t, None, off))?;
    let a = e(tr.b.i_add(u64t, None, base, o))?;
    let z = zero_page(tr)?;
    let a = e(tr.b.select(u64t, None, inr, a, z))?;
    let p = tr.guest_access_ptr(ty, a)?;
    Ok((p, inr))
}

/// A pointer to dword `idx` of buffer `var`, and for an address-mode
/// resource whether the dword lies inside its range (writes must check).
pub(super) fn dword_ref(tr: &mut T, var: Word, idx: Word) -> R<(Word, Option<Word>)> {
    if let Some(r) = addressed(tr, var) {
        let two = tr.u(2);
        let off = e(tr.b.shift_left_logical(tr.t.u32, None, idx, two))?;
        let u = tr.t.u32;
        let (p, inr) = addr_ref(tr, r, off, u, 4)?;
        return Ok((p, Some(inr)));
    }
    if crate::translate::soft_bounds() {
        // (`SOFT_BOUNDS`: inside the resource's bound bytes, from its resource info (bias,
        // bound size: what robust access would allow), else dword 0, whose access the caller
        // skips. A variable that is no resource of the plan keeps no check.)
        if let Some(r) = tr.buffers.iter().find(|e| *e.1 == var).map(|e| *e.0) {
            let u = tr.t.u32;
            let two = tr.u(2);
            let byte = e(tr.b.shift_left_logical(u, None, idx, two))?;
            let bias = tr.res_info(r, 0)?;
            let size = tr.res_info(r, 2)?;
            let rel = e(tr.b.i_sub(u, None, byte, bias))?;
            let inr = e(tr.b.u_less_than(tr.t.bool_, None, rel, size))?;
            let z = tr.u(0);
            let safe = e(tr.b.select(u, None, inr, idx, z))?;
            return Ok((dword_ptr(tr, var, safe)?, Some(inr)));
        }
    }
    Ok((dword_ptr(tr, var, idx)?, None))
}

/// A pointer to the u64 at dword `idx` (even: the hardware wants 64-bit atomics aligned) of
/// buffer `var`, with `dword_ref`'s range check; None when the buffer has no such view.
pub(super) fn u64_ref(tr: &mut T, var: Word, idx: Word) -> R<Option<(Word, Option<Word>)>> {
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let one = tr.u(1);
    let i = e(tr.b.shift_right_logical(u, None, idx, one))?;
    if let Some(r) = addressed(tr, var) {
        let three = tr.u(3);
        let off = e(tr.b.shift_left_logical(u, None, i, three))?;
        let (p, inr) = addr_ref(tr, r, off, u64t, 8)?;
        return Ok(Some((p, Some(inr))));
    }
    let Some(view) = tr.vec_view(var, crate::translate::U64_VIEW) else { return Ok(None) };
    let pt = tr.b.type_pointer(None, StorageClass::StorageBuffer, u64t);
    let z = tr.u(0);
    Ok(Some((e(tr.b.access_chain(pt, None, view, [z, i]))?, None)))
}

/// `ma` with Volatile added while a glc load is translated (`T::volatile_loads`).
pub(super) fn vol(tr: &T, ma: Option<spirv::MemoryAccess>) -> Option<spirv::MemoryAccess> {
    if tr.volatile_loads { Some(ma.unwrap_or(spirv::MemoryAccess::NONE) | spirv::MemoryAccess::VOLATILE) } else { ma }
}

/// The Aligned memory operand of a device-pointer access of `n` bytes.
pub(in crate::translate) fn aligned(n: u32) -> (Option<spirv::MemoryAccess>, [Operand; 1]) {
    (Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(n)])
}

pub(super) fn load_dword(tr: &mut T, var: Word, idx: Word) -> R<Word> {
    let (p, inr) = dword_ref(tr, var, idx)?;
    if let (Some(c), None) = (inr, addressed(tr, var)) {
        // Software bounds: the read past the binding gives 0.
        let v = e(tr.b.load(tr.t.u32, None, p, vol(tr, None), []))?;
        let z = tr.u(0);
        return e(tr.b.select(tr.t.u32, None, c, v, z));
    }
    if inr.is_some() {
        let (ma, ops) = aligned(4);
        return e(tr.b.load(tr.t.u32, None, p, vol(tr, ma), ops));
    }
    e(tr.b.load(tr.t.u32, None, p, vol(tr, None), []))
}

pub(super) fn store_dword(tr: &mut T, var: Word, idx: Word, v: Word) -> R<()> {
    let (p, inr) = dword_ref(tr, var, idx)?;
    match inr {
        Some(c) => tr.guarded(c, &mut |tr| {
            let (ma, ops) = aligned(4);
            ok(tr.b.store(p, v, ma, ops))
        }),
        None => ok(tr.b.store(p, v, None, [])),
    }
}

/// How an aligned 8/16-byte access of a buffer is made: through a vector
/// view of its binding, or (address mode) a device pointer and its range
/// check.
#[derive(Clone, Copy)]
pub(super) enum VecAccess {
    View(Word),
    Addr(Word, Word),
}

pub(super) fn vec_access(tr: &mut T, var: Word, addr: Word, n: u32) -> R<Option<VecAccess>> {
    if n != 2 && n != 4 {
        return Ok(None);
    }
    if let Some(r) = addressed(tr, var) {
        let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
        let (p, inr) = addr_ref(tr, r, addr, vt, 4 * n)?;
        return Ok(Some(VecAccess::Addr(p, inr)));
    }
    // (Software bounds: dword by dword, each checked.)
    if crate::translate::soft_bounds() {
        return Ok(None);
    }
    Ok(tr.vec_view(var, n).map(VecAccess::View))
}

/// Whether the dwords of a load of buffer `var` that is not one access are loaded in a loop: in long
/// programs whose addresses are checked (`checked_address`), through a V# only known when the program
/// runs. Each dword looks its page up with every address on the way checked; four copies of that behind each load, for the case
/// that it lies across the range's end or off its 16 bytes, were 43 % of a program whose pipeline
/// took 8 s to compile.
fn looped(tr: &T, var: Word) -> bool {
    tr.check_addresses && crate::translate::high_addresses() && tr.rt_span.is_none() && addressed(tr, var).is_some_and(|r| tr.rt_vsharp.is_some_and(|v| v.r == r))
}

/// The `n` dwords from the one at byte address `addr` on, one after the other in a loop: what
/// [`load_dword`] gives for each. (No variable takes them: every turn moves the values one place
/// down, and after the last they stand in order.)
fn load_dwords_in_turn(tr: &mut T, var: Word, addr: Word, n: u32) -> R<Vec<Word>> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let (two, zero, one, end) = (tr.u(2), tr.u(0), tr.u(1), tr.u(n));
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let before = tr.current_label()?;
    let (head, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.branch(head))?;
    e(tr.b.begin_block(Some(head)))?;
    let (next_k, x) = (tr.b.id(), tr.b.id());
    let k = e(tr.b.phi(u, None, [(zero, before), (next_k, cont)]))?;
    // (Place j takes what stood at j + 1, the last one the dword loaded.)
    let places: Vec<Word> = (1..n).map(|_| tr.b.id()).collect();
    for (j, &p) in places.iter().enumerate() {
        let from = places.get(j + 1).copied().unwrap_or(x);
        e(tr.b.phi(u, Some(p), [(zero, before), (from, cont)]))?;
    }
    ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::DONT_UNROLL, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    let i = e(tr.b.i_add(u, None, idx, k))?;
    let v = load_dword(tr, var, i)?;
    e(tr.b.copy_object(u, Some(x), v))?;
    ok(tr.b.branch(cont))?;
    e(tr.b.begin_block(Some(cont)))?;
    e(tr.b.i_add(u, Some(next_k), k, one))?;
    let more = e(tr.b.u_less_than(bt, None, next_k, end))?;
    ok(tr.b.branch_conditional(more, head, merge, []))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(places.into_iter().chain([x]).collect())
}

/// Loads `n` dwords at byte address `addr`: one 8/16-byte access when the
/// address is aligned to it (n = 2 or 4), else dword by dword (`bytes`:
/// unaligned-safe byte loads instead of dword-truncated addresses).
pub(super) fn load_dwords(tr: &mut T, var: Word, addr: Word, n: u32, bytes: bool) -> R<Vec<Word>> {
    let u = tr.t.u32;
    let scalar = |tr: &mut T| -> R<Vec<Word>> {
        let mut v = Vec::new();
        if bytes {
            for k in 0..n {
                let o = tr.u(4 * k);
                let a = e(tr.b.i_add(u, None, addr, o))?;
                v.push(load_bytes(tr, var, a, 4)?);
            }
        } else if n == 4 && looped(tr, var) {
            v = load_dwords_in_turn(tr, var, addr, n)?;
        } else {
            let two = tr.u(2);
            let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
            for k in 0..n {
                let kk = tr.u(k);
                let i = e(tr.b.i_add(u, None, idx, kk))?;
                v.push(load_dword(tr, var, i)?);
            }
        }
        Ok(v)
    };
    let Some(how) = vec_access(tr, var, addr, n)? else { return scalar(tr) };
    let mask = tr.u(4 * n - 1);
    let low = e(tr.b.bitwise_and(u, None, addr, mask))?;
    let z = tr.u(0);
    let mut aligned_ = e(tr.b.i_equal(tr.t.bool_, None, low, z))?;
    if let VecAccess::Addr(_, inr) = how {
        aligned_ = e(tr.b.logical_and(tr.t.bool_, None, aligned_, inr))?;
    }
    let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(aligned_, then_b, else_b, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
    let vv = match how {
        VecAccess::View(view) => {
            let sh = tr.u(if n == 2 { 3 } else { 4 });
            let idx = e(tr.b.shift_right_logical(u, None, addr, sh))?;
            let pt = tr.b.type_pointer(None, StorageClass::StorageBuffer, vt);
            let p = e(tr.b.access_chain(pt, None, view, [z, idx]))?;
            e(tr.b.load(vt, None, p, vol(tr, None), []))?
        }
        VecAccess::Addr(p, _) => {
            let (ma, ops) = aligned(4 * n);
            e(tr.b.load(vt, None, p, vol(tr, ma), ops))?
        }
    };
    let mut va = Vec::new();
    for k in 0..n {
        va.push(e(tr.b.composite_extract(u, None, vv, [k]))?);
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(else_b)))?;
    let vs = scalar(tr)?;
    // (The scalar path may open blocks: it ends in the block being emitted
    // now, which the phi names; an invalid phi crashed the driver's
    // compiler, 2026-11-10.)
    let else_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    let mut out = Vec::new();
    for k in 0..n as usize {
        out.push(e(tr.b.phi(u, None, [(va[k], then_b), (vs[k], else_end)]))?);
    }
    Ok(out)
}

/// Makes the store `f` through a V# the page table is asked for (`T::rt_vsharp`) in guest memory
/// and in the mirror: made only where reads look, the CPU never saw it, or later work of the GPU
/// read what the mirror held before. Every other store: once.
fn both_copies(tr: &mut T, f: &mut dyn FnMut(&mut T) -> R<()>) -> R<()> {
    if tr.rt_vsharp.is_none() || tr.spec.pt_linear || !crate::translate::mirror_pages() {
        return f(tr);
    }
    let mut done = Ok(());
    for copy in [Side::Home, Side::Mirror] {
        tr.rt_copy = Some(copy);
        done = done.and_then(|()| f(tr));
    }
    tr.rt_copy = None;
    done
}

/// Stores dwords at byte address `addr` (one 8/16-byte store when aligned).
pub(super) fn store_dwords(tr: &mut T, var: Word, addr: Word, vals: &[Word]) -> R<()> {
    both_copies(tr, &mut |tr| store_dwords_once(tr, var, addr, vals))
}

fn store_dwords_once(tr: &mut T, var: Word, addr: Word, vals: &[Word]) -> R<()> {
    let u = tr.t.u32;
    let n = vals.len() as u32;
    let scalar = |tr: &mut T| -> R<()> {
        let two = tr.u(2);
        let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
        for (k, v) in vals.iter().enumerate() {
            let kk = tr.u(k as u32);
            let i = e(tr.b.i_add(u, None, idx, kk))?;
            store_dword(tr, var, i, *v)?;
        }
        Ok(())
    };
    let Some(how) = vec_access(tr, var, addr, n)? else { return scalar(tr) };
    let mask = tr.u(4 * n - 1);
    let low = e(tr.b.bitwise_and(u, None, addr, mask))?;
    let z = tr.u(0);
    let mut aligned_ = e(tr.b.i_equal(tr.t.bool_, None, low, z))?;
    if let VecAccess::Addr(_, inr) = how {
        aligned_ = e(tr.b.logical_and(tr.t.bool_, None, aligned_, inr))?;
    }
    let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(aligned_, then_b, else_b, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
    let vv = e(tr.b.composite_construct(vt, None, vals.to_vec()))?;
    match how {
        VecAccess::View(view) => {
            let sh = tr.u(if n == 2 { 3 } else { 4 });
            let idx = e(tr.b.shift_right_logical(u, None, addr, sh))?;
            let pt = tr.b.type_pointer(None, StorageClass::StorageBuffer, vt);
            let p = e(tr.b.access_chain(pt, None, view, [z, idx]))?;
            ok(tr.b.store(p, vv, None, []))?;
        }
        VecAccess::Addr(p, _) => {
            let (ma, ops) = aligned(4 * n);
            ok(tr.b.store(p, vv, ma, ops))?;
        }
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(else_b)))?;
    scalar(tr)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// Loads `nbytes` (1..=4) little-endian bytes at an arbitrary byte address.
pub(super) fn load_bytes(tr: &mut T, var: Word, addr: Word, nbytes: u32) -> R<Word> {
    if crate::translate::funnel_loads() {
        return load_bytes_funnel(tr, var, addr, nbytes);
    }
    let u = tr.t.u32;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let lo = load_dword(tr, var, idx)?;
    let one = tr.u(1);
    let idx1 = e(tr.b.i_add(u, None, idx, one))?;
    let hi = load_dword(tr, var, idx1)?;
    let wide = {
        let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
        e(tr.b.bitcast(tr.t.u64, None, v))?
    };
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
    let shifted = e(tr.b.shift_right_logical(tr.t.u64, None, wide, sh))?;
    let r = e(tr.b.u_convert(u, None, shifted))?;
    if nbytes >= 4 {
        return Ok(r);
    }
    let m = tr.u((1u32 << (nbytes * 8)) - 1);
    e(tr.b.bitwise_and(u, None, r, m))
}

/// `load_bytes` with 32-bit shifts (`DS_FUNNEL_LOADS=1`): the dword at the address, and the
/// next one only when the bytes reach into it; `(lo >> s) | (hi << (32 - s))` for a shift `s`
/// of 8, 16 or 24 bits is the low dword of the pair shifted right by `s`, as before.
pub(super) fn load_bytes_funnel(tr: &mut T, var: Word, addr: Word, nbytes: u32) -> R<Word> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let lo = load_dword(tr, var, idx)?;
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
    let lo_sh = e(tr.b.shift_right_logical(u, None, lo, sh))?;
    // The bytes reach the next dword: sub + nbytes > 4.
    let room = tr.u(4 - nbytes.min(4));
    let spill = e(tr.b.u_greater_than(bt, None, sub, room))?;
    let start = tr.current_label()?;
    let (merge, two_b) = (tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(spill, two_b, merge, []))?;
    e(tr.b.begin_block(Some(two_b)))?;
    let one = tr.u(1);
    let idx1 = e(tr.b.i_add(u, None, idx, one))?;
    let hi = load_dword(tr, var, idx1)?;
    let k32 = tr.u(32);
    let back = e(tr.b.i_sub(u, None, k32, sh))?;
    let hi_sh = e(tr.b.shift_left_logical(u, None, hi, back))?;
    let both = e(tr.b.bitwise_or(u, None, lo_sh, hi_sh))?;
    let two_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    let r = e(tr.b.phi(u, None, [(both, two_end), (lo_sh, start)]))?;
    if nbytes >= 4 {
        return Ok(r);
    }
    let m = tr.u((1u32 << (nbytes * 8)) - 1);
    e(tr.b.bitwise_and(u, None, r, m))
}

/// Stores the low `nbytes` (1 or 2) bytes of `v` at a byte address
/// (atomic read-modify-write of the containing dword).
pub(super) fn store_bytes(tr: &mut T, var: Word, addr: Word, v: Word, nbytes: u32) -> R<()> {
    both_copies(tr, &mut |tr| store_bytes_once(tr, var, addr, v, nbytes))
}

fn store_bytes_once(tr: &mut T, var: Word, addr: Word, v: Word, nbytes: u32) -> R<()> {
    let u = tr.t.u32;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
    let m = tr.u((1u32 << (nbytes * 8)) - 1);
    let mask = e(tr.b.shift_left_logical(u, None, m, sh))?;
    let vm = e(tr.b.bitwise_and(u, None, v, m))?;
    let vs = e(tr.b.shift_left_logical(u, None, vm, sh))?;
    let (p, inr) = dword_ref(tr, var, idx)?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let nm = e(tr.b.not(u, None, mask))?;
    let mut rmw = |tr: &mut T| -> R<()> {
        e(tr.b.atomic_and(u, None, p, scope, sem, nm))?;
        e(tr.b.atomic_or(u, None, p, scope, sem, vs))?;
        Ok(())
    };
    match inr {
        Some(c) => tr.guarded(c, &mut rmw)?,
        None => rmw(tr)?,
    }
    if nbytes < 2 {
        return Ok(());
    }
    // A 2-byte store at byte 3 of a dword: its high byte is byte 0 of the next one.
    let bt = tr.t.bool_;
    let straddles = e(tr.b.i_equal(bt, None, sub, k3))?;
    tr.guarded(straddles, &mut |tr| {
        let one = tr.u(1);
        let next = e(tr.b.i_add(u, None, idx, one))?;
        let k8 = tr.u(8);
        let hi = e(tr.b.shift_right_logical(u, None, vm, k8))?;
        let (p, inr) = dword_ref(tr, var, next)?;
        let keep = tr.u(!0xFFu32);
        let mut rmw = |tr: &mut T| -> R<()> {
            e(tr.b.atomic_and(u, None, p, scope, sem, keep))?;
            e(tr.b.atomic_or(u, None, p, scope, sem, hi))?;
            Ok(())
        };
        match inr {
            Some(c) => tr.guarded(c, &mut rmw),
            None => rmw(tr),
        }
    })
}

// ---------------------------------------------------------------------------
// Scalar memory
