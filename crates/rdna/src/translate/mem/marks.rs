//! The written-bit map: which bytes a program stored, for the write-back.

use super::*;

/// `Spec::write_marks`: sets the bits of `n` dwords (1..=4, a constant)
/// from dword `d0` of resource `r`'s binding in the written-bit map, when
/// the resource is marked and the dwords lie inside its bound bytes. Run it
/// where the store happens (active lanes). (`Spec::mark_twice`: twice.)
pub(super) fn mark_dwords(tr: &mut T, r: usize, d0: Word, n: u32) -> R<()> {
    mark_dwords_once(tr, r, d0, n)?;
    if tr.spec.mark_twice {
        mark_dwords_once(tr, r, d0, n)?;
    }
    Ok(())
}

pub(super) fn mark_dwords_once(tr: &mut T, r: usize, d0: Word, n: u32) -> R<()> {
    let Some(marks) = tr.marks else { return Ok(()) };
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let base = tr.addr_info(r, 3)?;
    let none = tr.u(u32::MAX);
    let marked = e(tr.b.i_not_equal(b, None, base, none))?;
    // The binding's dwords end at bias + bound bytes (rounded up: robust
    // access takes the last dword whole): d0 + n <= that, without wrapping.
    let bias = tr.res_info(r, 0)?;
    let bound = tr.res_info(r, 2)?;
    let k3 = tr.u(3);
    let end = e(tr.b.i_add(u, None, bound, bias))?;
    let end = e(tr.b.i_add(u, None, end, k3))?;
    let two = tr.u(2);
    let bdw = e(tr.b.shift_right_logical(u, None, end, two))?;
    let nn = tr.u(n);
    let fits = e(tr.b.u_greater_than_equal(b, None, bdw, nn))?;
    let lim = e(tr.b.i_sub(u, None, bdw, nn))?;
    let le = e(tr.b.u_less_than_equal(b, None, d0, lim))?;
    let inr = e(tr.b.logical_and(b, None, fits, le))?;
    let cond = e(tr.b.logical_and(b, None, marked, inr))?;
    tr.guarded(cond, &mut |tr| {
        let (five, k31, k32) = (tr.u(5), tr.u(31), tr.u(32));
        let w = e(tr.b.shift_right_logical(u, None, d0, five))?;
        let w = e(tr.b.i_add(u, None, base, w))?;
        let lo = e(tr.b.bitwise_and(u, None, d0, k31))?;
        let bits = tr.u((1u32 << n) - 1);
        let z = tr.u(0);
        // The bits in its word, and those past the word's end in the next.
        let m0 = e(tr.b.shift_left_logical(u, None, bits, lo))?;
        let m1 = if n > 1 {
            let end = e(tr.b.i_add(u, None, lo, nn))?;
            let spill = e(tr.b.u_greater_than(b, None, end, k32))?;
            let sh = e(tr.b.i_sub(u, None, k32, lo))?;
            let hi = e(tr.b.shift_right_logical(u, None, bits, sh))?;
            e(tr.b.select(u, None, spill, hi, z))?
        } else {
            z
        };
        // C5 (`Spec::marks_held`): no bits for words in held pages (the
        // spill's word is in the next page when `w` is its page's last).
        let (m0, m1) = if tr.spec.marks_held {
            let m0 = held_cleared(tr, marks, w, m0)?;
            let m1 = if n > 1 {
                let one = tr.u(1);
                let w1 = e(tr.b.i_add(u, None, w, one))?;
                held_cleared(tr, marks, w1, m1)?
            } else {
                m1
            };
            (m0, m1)
        } else {
            (m0, m1)
        };
        if tr.spec.marks_part {
            return mark_partitioned(tr, marks, w, m0, m1, n);
        }
        if tr.spec.marks_lean {
            if let Some(last) = tr.mark_last {
                return mark_runs(tr, marks, last, w, m0, (n > 1).then_some(m1));
            }
            return mark_lean(tr, marks, w, m0, (n > 1).then_some(m1));
        }
        // Lanes whose words lie within four of the first active lane's
        // (consecutive stores: usually all) combine their bits: one lane
        // stores at most five words for them. The others store their own.
        tr.b.capability(spirv::Capability::GroupNonUniform);
        tr.b.capability(spirv::Capability::GroupNonUniformBallot);
        tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
        let sg = tr.u(spirv::Scope::Subgroup as u32);
        let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, w))?;
        let dl = e(tr.b.i_sub(u, None, w, first))?;
        let k4 = tr.u(4);
        let near = e(tr.b.u_less_than(b, None, dl, k4))?;
        let (merge, near_b, far_b) = (tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(near, near_b, far_b, []))?;
        e(tr.b.begin_block(Some(near_b)))?;
        let words = if n > 1 { 5 } else { 4 };
        let mut ors = Vec::with_capacity(words);
        for k in 0..words as u32 {
            let kk = tr.u(k);
            let at0 = e(tr.b.i_equal(b, None, dl, kk))?;
            let mut c = e(tr.b.select(u, None, at0, m0, z))?;
            if n > 1 && k > 0 {
                let km = tr.u(k - 1);
                let at1 = e(tr.b.i_equal(b, None, dl, km))?;
                let c1 = e(tr.b.select(u, None, at1, m1, z))?;
                c = e(tr.b.bitwise_or(u, None, c, c1))?;
            }
            ors.push(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, c, None))?);
        }
        let el = e(tr.b.group_non_uniform_elect(b, None, sg))?;
        let once = tr.spec.touch_test;
        tr.guarded(el, &mut |tr| {
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            for (k, &o) in ors.iter().enumerate() {
                let z = tr.u(0);
                let any = e(tr.b.i_not_equal(tr.t.bool_, None, o, z))?;
                tr.guarded(any, &mut |tr| {
                    let kk = tr.u(k as u32);
                    let wk = e(tr.b.i_add(u, None, first, kk))?;
                    let z = tr.u(0);
                    let p = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, wk]))?;
                    let scope = tr.u(spirv::Scope::Device as u32);
                    let sem = tr.u(0);
                    e(tr.b.atomic_or(u, None, p, scope, sem, o))?;
                    if once {
                        return Ok(());
                    }
                    touch_page(tr, marks, wk)
                })?;
            }
            if once {
                // (`Spec::touch_test`: the words lie in the first word's page
                // or the next; each page with a set word touched once.)
                let (z, k31, k32) = (tr.u(0), tr.u(31), tr.u(32));
                let lo = e(tr.b.bitwise_and(u, None, first, k31))?;
                let (mut in_lo, mut in_hi) = (z, z);
                for (k, &o) in ors.iter().enumerate() {
                    let kk = tr.u(k as u32);
                    let at = e(tr.b.i_add(u, None, lo, kk))?;
                    let same = e(tr.b.u_less_than(tr.t.bool_, None, at, k32))?;
                    let a = e(tr.b.select(u, None, same, o, z))?;
                    let c = e(tr.b.select(u, None, same, z, o))?;
                    in_lo = e(tr.b.bitwise_or(u, None, in_lo, a))?;
                    in_hi = e(tr.b.bitwise_or(u, None, in_hi, c))?;
                }
                let any_lo = e(tr.b.i_not_equal(tr.t.bool_, None, in_lo, z))?;
                tr.guarded(any_lo, &mut |tr| touch_page(tr, marks, first))?;
                let any_hi = e(tr.b.i_not_equal(tr.t.bool_, None, in_hi, z))?;
                tr.guarded(any_hi, &mut |tr| {
                    let last = tr.u(ors.len() as u32 - 1);
                    let wl = e(tr.b.i_add(tr.t.u32, None, first, last))?;
                    touch_page(tr, marks, wl)
                })?;
            }
            let _ = (scope, sem);
            Ok(())
        })?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(far_b)))?;
        if tr.spec.marks_held {
            let any0 = e(tr.b.i_not_equal(b, None, m0, z))?;
            tr.guarded(any0, &mut |tr| {
                let (u, z) = (tr.t.u32, tr.u(0));
                let scope = tr.u(spirv::Scope::Device as u32);
                let sem = tr.u(0);
                let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
                e(tr.b.atomic_or(u, None, p0, scope, sem, m0))?;
                touch_page(tr, marks, w)
            })?;
        } else {
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            e(tr.b.atomic_or(u, None, p0, scope, sem, m0))?;
            touch_page(tr, marks, w)?;
        }
        if n > 1 {
            let any = e(tr.b.i_not_equal(b, None, m1, z))?;
            tr.guarded(any, &mut |tr| {
                let one = tr.u(1);
                let w1 = e(tr.b.i_add(u, None, w, one))?;
                let z = tr.u(0);
                let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
                let scope = tr.u(spirv::Scope::Device as u32);
                let sem = tr.u(0);
                e(tr.b.atomic_or(u, None, p1, scope, sem, m1))?;
                if !tr.spec.touch_test {
                    return touch_page(tr, marks, w1);
                }
                // (`Spec::touch_test`: its page only when it is the next.)
                let k31 = tr.u(31);
                let lo = e(tr.b.bitwise_and(u, None, w, k31))?;
                let next = e(tr.b.i_equal(tr.t.bool_, None, lo, k31))?;
                tr.guarded(next, &mut |tr| touch_page(tr, marks, w1))
            })?;
        }
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        Ok(())
    })
}

/// C5 (`Spec::marks_held`): `bits` for map word `w`, or 0 when the word's
/// page is held (bit `w / 32` of the map's held region, MARK_HELD_AT). The
/// region changes only between batches (the runtime's copies), so a plain
/// load.
pub(super) fn held_cleared(tr: &mut T, marks: Word, w: Word, bits: Word) -> R<Word> {
    use crate::kernels::MARK_HELD_AT;
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (five, k10, k31, one, z) = (tr.u(5), tr.u(10), tr.u(31), tr.u(1), tr.u(0));
    let hw = e(tr.b.shift_right_logical(u, None, w, k10))?;
    let at = tr.u(crate::kernels::mark_layout().held);
    let hw = e(tr.b.i_add(u, None, at, hw))?;
    let hp = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, hw]))?;
    let hv = e(tr.b.load(u, None, hp, None, []))?;
    let page = e(tr.b.shift_right_logical(u, None, w, five))?;
    let pbit = e(tr.b.bitwise_and(u, None, page, k31))?;
    let hb = e(tr.b.shift_right_logical(u, None, hv, pbit))?;
    let hb = e(tr.b.bitwise_and(u, None, hb, one))?;
    let held = e(tr.b.i_not_equal(b, None, hb, z))?;
    e(tr.b.select(u, None, held, z, bits))
}

/// `Spec::marks_lean`: this lane's bits `m0` into map word `w` (and `m1` into the next), and their
/// pages touched, without a word to the other lanes. Stores of one page mark it again and again
/// between write-backs, so most find their bits set and leave the atomic out.
fn mark_lean(tr: &mut T, marks: Word, w: Word, m0: Word, m1: Option<Word>) -> R<()> {
    let (u, b, z) = (tr.t.u32, tr.t.bool_, tr.u(0));
    if tr.spec.marks_held {
        // (A held page's word has no bits: nothing stored or touched.)
        let any = e(tr.b.i_not_equal(b, None, m0, z))?;
        tr.guarded(any, &mut |tr| {
            or_unless_set(tr, marks, w, m0)?;
            touch_page(tr, marks, w)
        })?;
    } else {
        or_unless_set(tr, marks, w, m0)?;
        touch_page(tr, marks, w)?;
    }
    let Some(m1) = m1 else { return Ok(()) };
    let spills = e(tr.b.i_not_equal(b, None, m1, z))?;
    tr.guarded(spills, &mut |tr| {
        let one = tr.u(1);
        let w1 = e(tr.b.i_add(u, None, w, one))?;
        or_unless_set(tr, marks, w1, m1)?;
        // (Its page is another only when `w` is its page's last word; a held page's bits are
        // none, so the first word's page may be untouched.)
        if tr.spec.marks_held {
            return touch_page(tr, marks, w1);
        }
        let k31 = tr.u(31);
        let lo = e(tr.b.bitwise_and(u, None, w, k31))?;
        let next = e(tr.b.i_equal(b, None, lo, k31))?;
        tr.guarded(next, &mut |tr| touch_page(tr, marks, w1))
    })
}

/// [`mark_lean`] with what the invocation knows of the map from its earlier stores
/// ([`crate::translate::mark_runs`]; `last`: the map word it marked last, the bits it knows set
/// there, and the page it last saw touched). `mark_lean` loads the map word and then the page's
/// touched bit at every store and waits for each, where the title's store waits for nothing: a
/// loop appending to a list ran five memory round trips an entry. A program's stores come in
/// runs, the fields of one record or the entries of one list, so the word is mostly the one
/// before: bits known set are left alone, others of that word are ORed in without a look (its
/// page is touched), and only another word is loaded and its page looked at, unless that is the
/// page before. The bits and pages are those `mark_lean` sets: what is known set was loaded or
/// set by this invocation in this dispatch, and bits are cleared only by the write-back, between
/// barriers.
fn mark_runs(tr: &mut T, marks: Word, last: [Word; 3], w: Word, m0: Word, m1: Option<Word>) -> R<()> {
    mark_run_word(tr, marks, last, w, m0)?;
    let Some(m1) = m1 else { return Ok(()) };
    let (u, b, z) = (tr.t.u32, tr.t.bool_, tr.u(0));
    let spills = e(tr.b.i_not_equal(b, None, m1, z))?;
    tr.guarded(spills, &mut |tr| {
        let one = tr.u(1);
        let w1 = e(tr.b.i_add(u, None, w, one))?;
        mark_run_word(tr, marks, last, w1, m1)
    })
}

/// One map word of [`mark_runs`]: `bits` into word `w`.
fn mark_run_word(tr: &mut T, marks: Word, [last_w, last_bits, last_page]: [Word; 3], w: Word, bits: Word) -> R<()> {
    let (u, b, z) = (tr.t.u32, tr.t.bool_, tr.u(0));
    let lw = e(tr.b.load(u, None, last_w, None, []))?;
    let lb = e(tr.b.load(u, None, last_bits, None, []))?;
    let same = e(tr.b.i_equal(b, None, lw, w))?;
    let other = e(tr.b.logical_not(b, None, same))?;
    let known = e(tr.b.select(u, None, same, lb, z))?;
    let unknown = e(tr.b.not(u, None, known))?;
    let missing = e(tr.b.bitwise_and(u, None, bits, unknown))?;
    // (A held page's word has no bits, `Spec::marks_held`: nothing stored or touched.)
    let any = e(tr.b.i_not_equal(b, None, missing, z))?;
    tr.guarded(any, &mut |tr| {
        tr.guarded(same, &mut |tr| {
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            let (scope, sem) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
            e(tr.b.atomic_or(u, None, p, scope, sem, missing))?;
            let all = e(tr.b.bitwise_or(u, None, lb, bits))?;
            ok(tr.b.store(last_bits, all, None, []))
        })?;
        tr.guarded(other, &mut |tr| {
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            let cur = e(tr.b.load(u, None, p, None, []))?;
            let set = e(tr.b.bitwise_and(u, None, cur, bits))?;
            let short = e(tr.b.i_not_equal(b, None, set, bits))?;
            tr.guarded(short, &mut |tr| {
                let (scope, sem) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
                e(tr.b.atomic_or(u, None, p, scope, sem, bits))?;
                Ok(())
            })?;
            let all = e(tr.b.bitwise_or(u, None, cur, bits))?;
            ok(tr.b.store(last_w, w, None, []))?;
            ok(tr.b.store(last_bits, all, None, []))?;
            let five = tr.u(5);
            let page = e(tr.b.shift_right_logical(u, None, w, five))?;
            let lp = e(tr.b.load(u, None, last_page, None, []))?;
            let new = e(tr.b.i_not_equal(b, None, lp, page))?;
            tr.guarded(new, &mut |tr| {
                touch_page(tr, marks, w)?;
                ok(tr.b.store(last_page, page, None, []))
            })
        })
    })
}

/// ORs `bits` into map word `w` unless a load finds them set. (Bits are cleared only by the
/// write-back, between barriers: a load can be behind other lanes' atomics, which costs an atomic,
/// but never shows a bit that is not set.)
fn or_unless_set(tr: &mut T, marks: Word, w: Word, bits: Word) -> R<()> {
    let (u, b, z) = (tr.t.u32, tr.t.bool_, tr.u(0));
    let p = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
    let cur = e(tr.b.load(u, None, p, None, []))?;
    let set = e(tr.b.bitwise_and(u, None, cur, bits))?;
    let missing = e(tr.b.i_not_equal(b, None, set, bits))?;
    tr.guarded(missing, &mut |tr| {
        let (scope, sem) = (tr.u(spirv::Scope::Device as u32), tr.u(0));
        e(tr.b.atomic_or(u, None, p, scope, sem, bits))?;
        Ok(())
    })
}

/// `Spec::marks_part`: the active lanes marking map word `w` (bits `m0`,
/// and `m1` in the next word for a store spilling past it; `n` dwords) form
/// a partition by `w`; its lowest lane ORs the partition's bits into the
/// word (and the next) and touches their pages as the other paths do.
pub(super) fn mark_partitioned(tr: &mut T, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    tr.b.capability(spirv::Capability::GroupNonUniform);
    tr.b.capability(spirv::Capability::GroupNonUniformBallot);
    tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
    tr.b.capability(spirv::Capability::GroupNonUniformPartitionedEXT);
    tr.b.extension("SPV_NV_shader_subgroup_partitioned");
    if tr.spec.part_twice {
        // (Ballast: the same reduction and OR once more, the page left
        // alone; the bits are set already, the map ends the same.)
        mark_partitioned_or(tr, marks, w, m0, m1, n)?;
    }
    mark_part_lanes(tr, marks, w, m0, m1, n)
}

/// `mark_partitioned` without the page touch (`Spec::part_twice`).
pub(super) fn mark_partitioned_or(tr: &mut T, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let part = e(tr.b.group_non_uniform_partition_ext(tr.t.v4u, None, w))?;
    let or0 = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m0, Some(part)))?;
    let or1 = if n > 1 { Some(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m1, Some(part)))?) } else { None };
    let lead = e(tr.b.group_non_uniform_ballot_find_lsb(u, None, sg, part))?;
    let me = tr.subgroup_lane()?;
    let is_lead = e(tr.b.i_equal(b, None, me, lead))?;
    tr.guarded(is_lead, &mut |tr| {
        let u = tr.t.u32;
        let z = tr.u(0);
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
        e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
        if let Some(o1) = or1 {
            let one = tr.u(1);
            let w1 = e(tr.b.i_add(u, None, w, one))?;
            let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
            e(tr.b.atomic_or(u, None, p1, scope, sem, o1))?;
        }
        Ok(())
    })
}

/// The partitioned reduction over the active lanes by map word `w`, its
/// lowest lane the leader (`mark_lead`).
pub(super) fn mark_part_lanes(tr: &mut T, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let part = e(tr.b.group_non_uniform_partition_ext(tr.t.v4u, None, w))?;
    let or0 = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m0, Some(part)))?;
    let or1 = if n > 1 { Some(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m1, Some(part)))?) } else { None };
    let lead = e(tr.b.group_non_uniform_ballot_find_lsb(u, None, sg, part))?;
    let me = tr.subgroup_lane()?;
    let is_lead = e(tr.b.i_equal(b, None, me, lead))?;
    tr.guarded(is_lead, &mut |tr| mark_lead(tr, marks, w, or0, or1))
}

/// The leader's part of a mark: the OR of the lanes' bits into map word
/// `w` (and the next for `or1`), and the pages touched.
pub(super) fn mark_lead(tr: &mut T, marks: Word, w: Word, or0: Word, or1: Option<Word>) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let z = tr.u(0);
    if tr.spec.marks_held {
        // (C5: a held page's word has no bits; nothing stored or touched.)
        let any0 = e(tr.b.i_not_equal(b, None, or0, z))?;
        tr.guarded(any0, &mut |tr| {
            let (u, z) = (tr.t.u32, tr.u(0));
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
            touch_page(tr, marks, w)
        })?;
    } else {
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
        e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
        touch_page(tr, marks, w)?;
    }
    if let Some(o1) = or1 {
        let any = e(tr.b.i_not_equal(b, None, o1, z))?;
        tr.guarded(any, &mut |tr| {
            let u = tr.t.u32;
            let one = tr.u(1);
            let w1 = e(tr.b.i_add(u, None, w, one))?;
            let z = tr.u(0);
            let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            e(tr.b.atomic_or(u, None, p1, scope, sem, o1))?;
            if !tr.spec.touch_test {
                return touch_page(tr, marks, w1);
            }
            // (`Spec::touch_test`: its page only when it is the next.)
            let k31 = tr.u(31);
            let lo = e(tr.b.bitwise_and(u, None, w, k31))?;
            let next = e(tr.b.i_equal(tr.t.bool_, None, lo, k31))?;
            tr.guarded(next, &mut |tr| touch_page(tr, marks, w1))
        })?;
    }
    Ok(())
}

/// After marking map word `w`: its page's touched bit, and on the page's
/// first touch in the batch its index appended to the touched-page list
/// (`kernels::MARK_LIST_AT`; past MARK_LIST_CAP entries only counted: a
/// range gather takes the rest).
pub(super) fn touch_page(tr: &mut T, marks: Word, w: Word) -> R<()> {
    use crate::kernels::MARK_PAGE_BITS_AT;
    if tr.spec.marks_untouched {
        return Ok(());
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (five, k31, one, z) = (tr.u(5), tr.u(31), tr.u(1), tr.u(0));
    let page = e(tr.b.shift_right_logical(u, None, w, five))?;
    let pw = e(tr.b.shift_right_logical(u, None, page, five))?;
    let at = tr.u(crate::kernels::mark_layout().page_bits);
    let pw = e(tr.b.i_add(u, None, at, pw))?;
    let pbit = e(tr.b.bitwise_and(u, None, page, k31))?;
    let pb = e(tr.b.shift_left_logical(u, None, one, pbit))?;
    let pp = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, pw]))?;
    if tr.spec.touch_test {
        // (`Spec::touch_test`: a bit found set was set in this batch, its
        // page listed by the store whose atomic found it clear; bits are
        // cleared only by the write-back, between barriers. A stale clear
        // read only costs the atomic. `Spec::touch_twice`, ballast: the
        // test twice, its loads volatile so neither is merged away.)
        let access = tr.spec.touch_twice.then_some(spirv::MemoryAccess::VOLATILE);
        for _ in 0..(1 + tr.spec.touch_twice as u32) {
            let cur = e(tr.b.load(u, None, pp, access, []))?;
            let set = e(tr.b.bitwise_and(u, None, cur, pb))?;
            let clear = e(tr.b.i_equal(b, None, set, z))?;
            tr.guarded(clear, &mut |tr| touch_set(tr, marks, pp, page, pb))?;
        }
        return Ok(());
    }
    touch_set(tr, marks, pp, page, pb)
}

/// `touch_page`'s atomic on the page-bits word `pp` setting bit `pb` of page
/// `page`, and the list append when it found the bit clear.
pub(super) fn touch_set(tr: &mut T, marks: Word, pp: Word, page: Word, pb: Word) -> R<()> {
    use crate::kernels::{MARK_LIST_AT, MARK_LIST_CAP};
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let z = tr.u(0);
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let old = e(tr.b.atomic_or(u, None, pp, scope, sem, pb))?;
    let had = e(tr.b.bitwise_and(u, None, old, pb))?;
    let first = e(tr.b.i_equal(b, None, had, z))?;
    tr.guarded(first, &mut |tr| {
        let (u, b) = (tr.t.u32, tr.t.bool_);
        let z = tr.u(0);
        let one = tr.u(1);
        let la = tr.u(crate::kernels::mark_layout().list);
        let pc = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, la]))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let idx = e(tr.b.atomic_i_add(u, None, pc, scope, sem, one))?;
        let capc = tr.u(MARK_LIST_CAP);
        let room = e(tr.b.u_less_than(b, None, idx, capc))?;
        tr.guarded(room, &mut |tr| {
            let u = tr.t.u32;
            let z = tr.u(0);
            let l0 = tr.u(crate::kernels::mark_layout().list + 4);
            let li = e(tr.b.i_add(u, None, l0, idx))?;
            let pl = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, li]))?;
            ok(tr.b.store(pl, page, None, []))
        })
    })
}

/// `mark_dwords` for a store of `nbytes` (1 or 2) at byte `addr`: the one or
/// two dwords holding them.
pub(super) fn mark_bytes(tr: &mut T, r: usize, addr: Word, nbytes: u32) -> R<()> {
    if tr.marks.is_none() {
        return Ok(());
    }
    let u = tr.t.u32;
    let two = tr.u(2);
    let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
    if nbytes == 1 {
        return mark_dwords(tr, r, d0, 1);
    }
    // A short at byte 3 of a dword spans two.
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let spans = e(tr.b.i_equal(tr.t.bool_, None, sub, k3))?;
    let (merge, two_b, one_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(spans, two_b, one_b, []))?;
    e(tr.b.begin_block(Some(two_b)))?;
    mark_dwords(tr, r, d0, 2)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(one_b)))?;
    mark_dwords(tr, r, d0, 1)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}
