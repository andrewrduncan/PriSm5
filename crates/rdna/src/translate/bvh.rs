//! Ray intersection: `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` (RDNA2).
//!
//! The instruction tests one ray against one node of a bounding volume hierarchy; the program
//! walks the tree (it keeps the stack, steps into instances and transforms the ray). Hosts offer
//! no access to this unit for trees in the console's format, so the test is done in arithmetic,
//! as the hardware documents it:
//!
//! - A node pointer is the node's offset in 64-byte units times 8, its kind in the low 3 bits:
//!   0-3 a triangle of a triangle node, 4 a box node with 16-bit bounds, 5 one with 32-bit
//!   bounds; 6 and 7 (instances, procedural geometry) are the program's to handle and answer as
//!   a box node with nothing hit.
//! - A box node holds four child pointers, then four boxes (minimum and maximum corner). The
//!   result: the pointers of the children whose box the ray enters before its extent, nearest
//!   first when the descriptor asks for sorting, 0xFFFFFFFF in the other places.
//! - A triangle node holds five vertices and, in its last dword, a byte per triangle that names
//!   the corners whose weights are returned as I and J. The result, not yet divided: the hit
//!   distance's numerator (+infinity for a miss) and denominator, then I and J, or with the
//!   descriptor's return mode 0 the triangle's id byte and whether it was hit. The denominator's
//!   sign is the facing.
//!
//! The triangle test is the watertight one of Woop, Benthin and Wald (JCGT 2013), so that rays
//! do not slip between triangles that share an edge.
//!
//! One SPIR-V function per module ([`emit_function`]) does the test; every instruction calls it.
//!
//! Where the device offers the instruction itself (`Spec::bvh_hw`: AMD cards under RADV with
//! `drivers/radv-bvh`'s patch), each instruction becomes that one ([`hardware`]). What it answers
//! differs from the arithmetic in known ways, `docs/ray-tracing.md`.

use super::mem::{addr_vgpr, aligned, checked_address, either, guest_ptr, load_mirror_address, page_table, pt_translate_on, report_miss, zero_page};
use super::{e, ok, R, T};
use crate::Inst;
use rspirv::spirv::{self, GlslStd450Op as GLOp, StorageClass, Word};

/// The module's intersection function: its id and its type, made at the first use and defined
/// after the program's own function.
#[derive(Clone, Copy)]
pub(crate) struct BvhFn {
    id: Word,
    ty: Word,
}

const MISS: u32 = u32::MAX;

/// How the memory accesses around the card's ray test are translated (`DS_RT_PATHS`, a sum; programs
/// with [`Spec::bvh_hw`](super::Spec::bvh_hw) only, part of their key). 1: a FLAT access whose
/// lanes are all in the LDS or scratch aperture (a walk's stack) looks nothing up in the page
/// table. 2: an address outside the table's span takes two loads to find, not three. 4 (an experiment
/// for `--run-dispatch` with `DS_RUN_TITLE_MEMORY=3`): as if all memory lay in one piece, nothing is
/// looked up. Default: 3.
pub(crate) fn paths() -> u32 {
    static PATHS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PATHS.get_or_init(|| std::env::var("DS_RT_PATHS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3))
}

/// The tree's size checked in the arithmetic (`DS_BVH_SIZE`): 1 counts the box tests whose box
/// node, or a box child they return, lies past the size the descriptor gives (words 2 and 3, 42 bits of
/// 64-byte nodes less one), and the first such in the page table's feedback words
/// (`PT_TREE_OUT`), and the leaf lists read past their record count (`PT_LEAF_OUT`,
/// `buffer_lists`); 2 also answers "nothing hit" for a box node past it, as a fetch the hardware bounds
/// by that size would (RADV gives its own descriptors the whole address space as their size so
/// that no node lies past it). 0: neither (the default; programs keep their keys).
pub(crate) fn size_mode() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("DS_BVH_SIZE").ok().and_then(|v| v.trim().parse().ok()).filter(|m| *m <= 2).unwrap_or(0))
}

/// Indexed buffer reads of two words in a loop with a ray test (`size_mode`): leaf lists read the
/// way Ratchet & Clank's walk reads them (`buffer_load_dwordx2 ... idxen`).
pub(super) fn buffer_lists(code: &[Inst]) -> crate::HashSet<u32> {
    let loops: Vec<(u32, u32)> = code.iter().filter_map(|i| i.branch_target().filter(|&t| t <= i.pc).map(|t| (t, i.pc))).collect();
    let tests: Vec<u32> = code.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))).map(|i| i.pc).collect();
    let in_walk = |pc: u32| loops.iter().any(|&(a, b)| (a..=b).contains(&pc) && tests.iter().any(|t| (a..=b).contains(t)));
    code.iter().filter(|i| i.name() == Some("buffer_load_dwordx2") && i.buf_idxen() && in_walk(i.pc)).map(|i| i.pc).collect()
}

/// Whether a leaf entry that is not there ends its list (`DS_BVH_LIST_END=1`). GTA VI's leaves are
/// lists of 8 bytes an entry, a node pointer and a word whose top bit marks the last. A ray in a
/// tree that is not mapped, or sent outside its own by a damaged child pointer, onto memory that
/// reads 0 finds no such mark and walks on to the walk's limit of
/// 65,535 steps. No entry can be all zeros: the tree's header lies at node 0.
///
/// 1: in programs with [`Spec::bvh_hw`](super::Spec::bvh_hw), which only those that test rays have,
/// so every other program keeps its key and its stored pipeline. 2: in all programs, and all keys
/// change (tests on devices without the instruction).
pub(crate) fn list_end(spec: &super::Spec) -> bool {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| std::env::var("DS_BVH_LIST_END").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) {
        0 => false,
        1 => spec.bvh_hw,
        _ => true,
    }
}

/// The reads of leaf lists: 64-bit loads by address, without an offset, in the smallest loop
/// around an intersection instruction.
pub(super) fn list_reads(code: &[Inst]) -> crate::HashSet<u32> {
    let loops: Vec<(u32, u32)> = code.iter().filter_map(|i| i.branch_target().filter(|&t| t <= i.pc).map(|t| (t, i.pc))).collect();
    let mut out = crate::HashSet::default();
    for t in code.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))) {
        let Some(&(a, b)) = loops.iter().filter(|&&(a, b)| a <= t.pc && t.pc <= b).min_by_key(|&&(a, b)| b - a) else { continue };
        let lists = code.iter().filter(|i| (a..=b).contains(&i.pc) && matches!(i.name(), Some("global_load_dwordx2" | "flat_load_dwordx2")) && i.flat_offset() == 0);
        out.extend(lists.map(|i| i.pc));
    }
    out
}

/// The two words `entry` of a leaf list, or where they are zero (there is no such entry) all ones:
/// the last entry, of a node of no kind.
pub(super) fn entry_or_end(tr: &mut T, entry: &mut [Word]) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (z, end) = (tr.u(0), tr.u(MISS));
    let any = e(tr.b.bitwise_or(u, None, entry[0], entry[1]))?;
    let none = e(tr.b.i_equal(b, None, any, z))?;
    for x in entry {
        *x = e(tr.b.select(u, None, none, end, *x))?;
    }
    Ok(())
}

/// Translates one intersection instruction: a call of the module's function.
pub(super) fn intersect(tr: &mut T, ins: &Inst) -> R<()> {
    let (u, f, u64t, v3f, b) = (tr.t.u32, tr.t.f32, tr.t.u64, tr.t.v3f, tr.t.bool_);
    let wide = ins.name().is_some_and(|n| n.starts_with("image_bvh64"));
    if tr.spec.bvh_miss {
        // (`Spec::bvh_miss`: nothing hit, the tree not read. A box node's answer is four empty
        // places; a triangle's an infinite distance over 1, weights 0, not hit.)
        let node_lo = tr.vreg(addr_vgpr(ins, 0))?;
        let (k3, k7, miss) = (tr.u(3), tr.u(7), tr.u(MISS));
        let kind = e(tr.b.bitwise_and(u, None, node_lo, k7))?;
        let tri = e(tr.b.u_less_than_equal(b, None, kind, k3))?;
        let words = [tr.u(f32::INFINITY.to_bits()), tr.u(1.0f32.to_bits()), tr.u(0), tr.u(0)];
        let vd = ins.vdst() as u32;
        for (k, w) in words.into_iter().enumerate() {
            let x = e(tr.b.select(u, None, tri, w, miss))?;
            tr.set_vreg(vd + k as u32, x)?;
        }
        return Ok(());
    }
    let a16 = ins.mimg_a16();
    let mut regs = (0..).map(|k| addr_vgpr(ins, k));
    let mut next = |tr: &mut T| -> R<Word> { tr.vreg(regs.next().expect("endless")) };
    let node_lo = next(tr)?;
    let node_hi = if wide { next(tr)? } else { tr.u(0) };
    let extent = next(tr)?;
    let extent = tr.to_f(extent)?;
    let vec3 = |tr: &mut T, next: &mut dyn FnMut(&mut T) -> R<Word>| -> R<Word> {
        let mut c = [0; 3];
        for x in &mut c {
            let v = next(tr)?;
            *x = tr.to_f(v)?;
        }
        e(tr.b.composite_construct(v3f, None, c))
    };
    let origin = vec3(tr, &mut next)?;
    let (dir, inv) = if a16 {
        // (Direction and inverse direction as six 16-bit floats in three VGPRs.)
        let mut h = Vec::new();
        for _ in 0..3 {
            let v = next(tr)?;
            let p = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, v)?;
            for k in 0..2 {
                h.push(e(tr.b.composite_extract(f, None, p, [k]))?);
            }
        }
        (e(tr.b.composite_construct(v3f, None, [h[0], h[1], h[2]]))?, e(tr.b.composite_construct(v3f, None, [h[3], h[4], h[5]]))?)
    } else {
        (vec3(tr, &mut next)?, vec3(tr, &mut next)?)
    };
    // The descriptor: the tree's base (256-byte units, 40 bits), whether hit boxes are sorted
    // (word 1 bit 31) and the triangle return mode (word 3 bit 24).
    let sr = ins.mimg_srsrc() as u32;
    let (w0, w1, w3) = (tr.sreg(sr)?, tr.sreg(sr + 1)?, tr.sreg(sr + 3)?);
    let (k8, k24, k31, one, z) = (tr.u(8), tr.u(24), tr.u(31), tr.u(1), tr.u(0));
    let bit = |tr: &mut T, w: Word, at: Word| -> R<Word> {
        let x = e(tr.b.bit_field_u_extract(u, None, w, at, one))?;
        e(tr.b.i_not_equal(b, None, x, z))
    };
    let sorted = bit(tr, w1, k31)?;
    let weights = bit(tr, w3, k24)?;
    let hi8 = e(tr.b.bit_field_u_extract(u, None, w1, z, k8))?;
    let wide_of = |tr: &mut T, lo: Word, hi: Word, shift: u64| -> R<Word> {
        let l = e(tr.b.u_convert(u64t, None, lo))?;
        let h = e(tr.b.u_convert(u64t, None, hi))?;
        let k32 = tr.u64c(32);
        let h = e(tr.b.shift_left_logical(u64t, None, h, k32))?;
        let x = e(tr.b.bitwise_or(u64t, None, l, h))?;
        let s = tr.u64c(shift);
        e(tr.b.shift_left_logical(u64t, None, x, s))
    };
    let base = wide_of(tr, w0, hi8, 8)?;
    let m7 = tr.u(!7);
    let at = e(tr.b.bitwise_and(u, None, node_lo, m7))?;
    let off = wide_of(tr, at, node_hi, 3)?;
    let addr = e(tr.b.i_add(u64t, None, base, off))?;
    let k7 = tr.u(7);
    let kind = e(tr.b.bitwise_and(u, None, node_lo, k7))?;

    // (A lane that is off asks for a kind that reads nothing; its registers stay as they are.)
    let act = tr.active()?;
    let kind = e(tr.b.select(u, None, act, kind, k7))?;
    // The tree's size (`size_mode`): the bytes past the base its nodes may lie in.
    let size = if size_mode() != 0 && !tr.spec.bvh_hw && !tr.spec.pt_linear {
        let w2 = tr.sreg(sr + 2)?;
        let k10 = tr.u(10);
        let hi = e(tr.b.bit_field_u_extract(u, None, w3, z, k10))?;
        let n = wide_of(tr, w2, hi, 0)?;
        let one64 = tr.u64c(1);
        let n = e(tr.b.i_add(u64t, None, n, one64))?;
        let six = tr.u64c(6);
        let limit = e(tr.b.shift_left_logical(u64t, None, n, six))?;
        let past = e(tr.b.u_greater_than_equal(b, None, off, limit))?;
        // (Only box nodes lie in the tree's nodes: a leaf's pointer is its list's index.)
        let (k4, k5) = (tr.u(4), tr.u(5));
        let is4 = e(tr.b.i_equal(b, None, kind, k4))?;
        let is5 = e(tr.b.i_equal(b, None, kind, k5))?;
        let is_box = e(tr.b.logical_or(b, None, is4, is5))?;
        let past = e(tr.b.logical_and(b, None, past, is_box))?;
        Some((limit, past))
    } else {
        None
    };
    let kind_asked = kind;
    let kind = match size {
        Some((_, past)) if size_mode() == 2 => e(tr.b.select(u, None, past, k7, kind))?,
        _ => kind,
    };
    let call = Call { addr, kind, extent, origin, dir, inv, sorted, weights };
    let r = if tr.spec.bvh_hw { hardware(tr, &call, w1, w3)? } else { arithmetic(tr, &call)? };
    if let Some((limit, past)) = size {
        note_out_of_tree(tr, act, kind_asked, off, past, limit, r, base)?;
        // (The lane's last box test, for a list read past its end later: `note_leaf_out`.)
        let (k4, k5) = (tr.u(4), tr.u(5));
        let is4 = e(tr.b.i_equal(b, None, kind_asked, k4))?;
        let is5 = e(tr.b.i_equal(b, None, kind_asked, k5))?;
        let boxed = e(tr.b.logical_or(b, None, is4, is5))?;
        let boxed = e(tr.b.logical_and(b, None, boxed, act))?;
        let (vo, vr) = last_box_vars(tr);
        let off32 = e(tr.b.u_convert(u, None, off))?;
        tr.guarded(boxed, &mut |tr| {
            ok(tr.b.store(vo, off32, None, []))?;
            ok(tr.b.store(vr, r, None, []))
        })?;
    }
    let vd = ins.vdst() as u32;
    for k in 0..4 {
        let c = e(tr.b.composite_extract(u, None, r, [k]))?;
        tr.set_vreg(vd + k, c)?;
    }
    Ok(())
}

/// `size_mode`: counts a box test whose node lies past the tree's size (`past`), or that returns a
/// child past it, and records the first in the page table's feedback words (`PT_TREE_OUT`: a
/// count; the node's offset in the tree; the child pointer, or the node's own kind for a node
/// past the size, with bit 63 set; the tree's base).
#[allow(clippy::too_many_arguments)]
fn note_out_of_tree(tr: &mut T, act: Word, kind: Word, off: Word, past: Word, limit: Word, r: Word, base: Word) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let (k4, k5, k7, miss, m7) = (tr.u(4), tr.u(5), tr.u(7), tr.u(MISS), tr.u(!7));
    let is4 = e(tr.b.i_equal(b, None, kind, k4))?;
    let is5 = e(tr.b.i_equal(b, None, kind, k5))?;
    let is_box = e(tr.b.logical_or(b, None, is4, is5))?;
    // (The first child past the size, in the order returned.)
    let mut out_child = tr.u64c(0);
    let mut any = e(tr.b.logical_and(b, None, act, past))?;
    let three = tr.u64c(3);
    for k in (0..4).rev() {
        let c = e(tr.b.composite_extract(u, None, r, [k]))?;
        let there = e(tr.b.i_not_equal(b, None, c, miss))?;
        let at = e(tr.b.bitwise_and(u, None, c, m7))?;
        let at = e(tr.b.u_convert(u64t, None, at))?;
        let at = e(tr.b.shift_left_logical(u64t, None, at, three))?;
        let beyond = e(tr.b.u_greater_than_equal(b, None, at, limit))?;
        // (A box child only: a leaf child's pointer is its list's index, not a node's place.)
        let ck = e(tr.b.bitwise_and(u, None, c, k7))?;
        let c4 = e(tr.b.i_equal(b, None, ck, k4))?;
        let c5 = e(tr.b.i_equal(b, None, ck, k5))?;
        let cbox = e(tr.b.logical_or(b, None, c4, c5))?;
        let beyond = e(tr.b.logical_and(b, None, beyond, cbox))?;
        let hit = e(tr.b.logical_and(b, None, there, beyond))?;
        let hit = e(tr.b.logical_and(b, None, hit, is_box))?;
        let hit = e(tr.b.logical_and(b, None, hit, act))?;
        let c64 = e(tr.b.u_convert(u64t, None, c))?;
        out_child = e(tr.b.select(u64t, None, hit, c64, out_child))?;
        any = e(tr.b.logical_or(b, None, any, hit))?;
    }
    // (A node past the size: its own kind, marked.)
    let k64 = e(tr.b.u_convert(u64t, None, kind))?;
    let mark = tr.u64c(1 << 63);
    let own = e(tr.b.bitwise_or(u64t, None, k64, mark))?;
    let what = e(tr.b.select(u64t, None, past, own, out_child))?;
    let pt = page_table(tr)?;
    tr.guarded(any, &mut |tr| {
        let (u, u64t) = (tr.t.u32, tr.t.u64);
        let fo = tr.u64c(crate::translate::PT_FEEDBACK);
        let fa = e(tr.b.i_add(u64t, None, pt, fo))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let fp = e(tr.b.convert_u_to_ptr(p64, None, fa))?;
        let (ma, ops) = aligned(8);
        let fb = e(tr.b.load(u64t, None, fp, ma, ops))?;
        let at = |tr: &mut T, k: u64| -> R<Word> {
            let ko = tr.u64c(crate::translate::PT_TREE_OUT + k);
            e(tr.b.i_add(tr.t.u64, None, fb, ko))
        };
        let ca = at(tr, 0)?;
        let cp = e(tr.b.convert_u_to_ptr(p32, None, ca))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let (sem, one, zero) = (tr.u(0), tr.u(1), tr.u(0));
        let was = e(tr.b.atomic_i_add(u, None, cp, scope, sem, one))?;
        let boolt = tr.t.bool_;
        let first = e(tr.b.i_equal(boolt, None, was, zero))?;
        tr.guarded(first, &mut |tr| {
            for (k, v) in [(8u64, off), (16, what), (24, base)] {
                let a = at(tr, k)?;
                let p = e(tr.b.convert_u_to_ptr(p64, None, a))?;
                let (ma, ops) = aligned(8);
                ok(tr.b.store(p, v, ma, ops))?;
            }
            // (The size it was checked against, in 64-byte nodes, beside the count.)
            let six = tr.u64c(6);
            let nodes = e(tr.b.shift_right_logical(tr.t.u64, None, limit, six))?;
            let nodes = e(tr.b.u_convert(tr.t.u32, None, nodes))?;
            let a = at(tr, 4)?;
            let p = e(tr.b.convert_u_to_ptr(p32, None, a))?;
            let (ma, ops) = aligned(4);
            ok(tr.b.store(p, nodes, ma, ops))?;
            Ok(())
        })
    })
}

/// The Private variables of the lane's last box test (`T::bvh_last`), made at the first use.
fn last_box_vars(tr: &mut T) -> (Word, Word) {
    if let Some(v) = tr.bvh_last {
        return v;
    }
    let po = tr.b.type_pointer(None, StorageClass::Private, tr.t.u32);
    let pr = tr.b.type_pointer(None, StorageClass::Private, tr.t.v4u);
    let v = (tr.global_var(po, StorageClass::Private), tr.global_var(pr, StorageClass::Private));
    tr.bvh_last = Some(v);
    v
}

/// `size_mode`: counts the lanes of an indexed read in a ray test's loop (`buffer_lists`) whose
/// index is at or past the V#'s record count, and apart those far past it (more than the one
/// entry after the last), recording the first of those (`PT_LEAF_OUT`: the two u32 counts; pc and
/// index; the record count; the V#'s base, or 0 where the V# is the binding's).
pub(super) fn note_leaf_out(tr: &mut T, pc: u32, idx: Word, records: Word, base: Word) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let act = tr.active()?;
    let past = e(tr.b.u_greater_than_equal(b, None, idx, records))?;
    let any = e(tr.b.logical_and(b, None, act, past))?;
    let far = e(tr.b.u_greater_than(b, None, idx, records))?;
    let i64v = e(tr.b.u_convert(u64t, None, idx))?;
    let k32 = tr.u64c(32);
    let pc64 = tr.u64c(pc as u64);
    let pc64 = e(tr.b.shift_left_logical(u64t, None, pc64, k32))?;
    let pi = e(tr.b.bitwise_or(u64t, None, pc64, i64v))?;
    let n64 = e(tr.b.u_convert(u64t, None, records))?;
    let pt = page_table(tr)?;
    let _ = u;
    tr.guarded(any, &mut |tr| {
        let (u, u64t) = (tr.t.u32, tr.t.u64);
        let fo = tr.u64c(crate::translate::PT_FEEDBACK);
        let fa = e(tr.b.i_add(u64t, None, pt, fo))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let fp = e(tr.b.convert_u_to_ptr(p64, None, fa))?;
        let (ma, ops) = aligned(8);
        let fb = e(tr.b.load(u64t, None, fp, ma, ops))?;
        let at = |tr: &mut T, k: u64| -> R<Word> {
            let ko = tr.u64c(crate::translate::PT_LEAF_OUT + k);
            e(tr.b.i_add(tr.t.u64, None, fb, ko))
        };
        let ca = at(tr, 0)?;
        let cp = e(tr.b.convert_u_to_ptr(p32, None, ca))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let (sem, one, zero) = (tr.u(0), tr.u(1), tr.u(0));
        e(tr.b.atomic_i_add(u, None, cp, scope, sem, one))?;
        let _ = zero;
        // (Far past it, not just the one entry after the last: counted at +4, the first recorded.)
        tr.guarded(far, &mut |tr| {
            let fa = at(tr, 4)?;
            let fp = e(tr.b.convert_u_to_ptr(p32, None, fa))?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let (sem, one, zero) = (tr.u(0), tr.u(1), tr.u(0));
            let was = e(tr.b.atomic_i_add(tr.t.u32, None, fp, scope, sem, one))?;
            let boolt = tr.t.bool_;
            let first = e(tr.b.i_equal(boolt, None, was, zero))?;
            tr.guarded(first, &mut |tr| {
                for (k, v) in [(8u64, pi), (16, n64), (24, base)] {
                    let a = at(tr, k)?;
                    let p = e(tr.b.convert_u_to_ptr(p64, None, a))?;
                    let (ma, ops) = aligned(8);
                    ok(tr.b.store(p, v, ma, ops))?;
                }
                // (Its last box test: the node's offset and the children it was returned.)
                if let Some((vo, vr)) = tr.bvh_last {
                    let o = e(tr.b.load(tr.t.u32, None, vo, None, []))?;
                    let rv = e(tr.b.load(tr.t.v4u, None, vr, None, []))?;
                    let mut words = vec![o];
                    for k in 0..4 {
                        words.push(e(tr.b.composite_extract(tr.t.u32, None, rv, [k]))?);
                    }
                    for (k, w) in words.into_iter().enumerate() {
                        let a = at(tr, 32 + 4 * k as u64)?;
                        let p = e(tr.b.convert_u_to_ptr(p32, None, a))?;
                        let (ma, ops) = aligned(4);
                        ok(tr.b.store(p, w, ma, ops))?;
                    }
                }
                Ok(())
            })
        })
    })
}

/// One instruction's operands: the node's guest address and kind, the ray, and the descriptor's
/// two switches.
struct Call {
    addr: Word,
    kind: Word,
    extent: Word,
    origin: Word,
    dir: Word,
    inv: Word,
    sorted: Word,
    weights: Word,
}

/// The test in arithmetic: a call of the module's function.
fn arithmetic(tr: &mut T, c: &Call) -> R<Word> {
    let (u, f, u64t, v3f, v4u, b) = (tr.t.u32, tr.t.f32, tr.t.u64, tr.t.v3f, tr.t.v4u, tr.t.bool_);
    let func = match tr.bvh_fn {
        Some(x) => x,
        None => {
            let ty = tr.b.type_function(v4u, [u64t, u, f, v3f, v3f, v3f, b, b, u64t, u64t]);
            let x = BvhFn { id: tr.b.id(), ty };
            tr.bvh_fn = Some(x);
            x
        }
    };
    let (pt, zero) = (page_table(tr)?, zero_page(tr)?);
    e(tr.b.function_call(v4u, None, func.id, [c.addr, c.kind, c.extent, c.origin, c.dir, c.inv, c.sorted, c.weights, pt, zero]))
}

/// The test by the device's own instruction (`Spec::bvh_hw`), on the node where it lies for the
/// GPU. The descriptor spans all memory and the node pointer carries the whole device address, so
/// one descriptor serves every lane. A node the guest does not map is the zero page's: an empty
/// triangle, or for a box node kind 7, which answers "nothing hit" as the arithmetic does.
///
/// A box node with 32-bit bounds is 128 bytes at a multiple of 64, so it can lie across two pages;
/// where those are apart for the GPU the test is done in arithmetic.
///
/// Two rules of the arithmetic are put back on the card's answer for a triangle, from its words
/// alone: a hit past the extent is a miss (+infinity over 1; a NaN too), and with return mode 0
/// the id is the triangle's byte (the card gives the node's last dword plus the triangle's number).
fn hardware(tr: &mut T, c: &Call, w1: Word, w3: Word) -> R<Word> {
    use crate::translate::PT_PAGE_SHIFT;
    let (u, u64t, v4u, b) = (tr.t.u32, tr.t.u64, tr.t.v4u, tr.t.bool_);
    let (k3, k5, k7) = (tr.u(3), tr.u(5), tr.u(7));
    let reads = e(tr.b.u_less_than_equal(b, None, c.kind, k5))?;
    let (dev, mapped, on) = pt_translate_on(tr, c.addr)?;
    let there = e(tr.b.logical_and(b, None, reads, mapped))?;
    let unmapped = e(tr.b.logical_not(b, None, mapped))?;
    let absent = e(tr.b.logical_and(b, None, reads, unmapped))?;
    report_miss(tr, absent, c.addr)?;
    let zero = zero_page(tr)?;
    let at = e(tr.b.select(u64t, None, there, dev, zero))?;
    let at = checked_address(tr, at)?;
    let tri = e(tr.b.u_less_than_equal(b, None, c.kind, k3))?;
    let keeps = e(tr.b.logical_or(b, None, there, tri))?;
    let kind = e(tr.b.select(u, None, keeps, c.kind, k7))?;

    // Whether the node's second half lies elsewhere.
    let low = e(tr.b.u_convert(u, None, c.addr))?;
    let (pm, last) = (tr.u((1 << PT_PAGE_SHIFT) - 1), tr.u((1 << PT_PAGE_SHIFT) - 64));
    let low = e(tr.b.bitwise_and(u, None, low, pm))?;
    let ends = e(tr.b.i_equal(b, None, low, last))?;
    let is5 = e(tr.b.i_equal(b, None, kind, k5))?;
    let crosses = e(tr.b.logical_and(b, None, ends, is5))?;
    let apart = e(tr.b.logical_not(b, None, on))?;
    let split = e(tr.b.logical_and(b, None, crosses, apart))?;

    // The node pointer: the address in 64-byte units times 8 (42 bits of units), and the kind.
    let (three, units) = (tr.u64c(3), tr.u64c(((1 << 42) - 1) << 3));
    let node = e(tr.b.shift_right_logical(u64t, None, at, three))?;
    let node = e(tr.b.bitwise_and(u64t, None, node, units))?;
    let k = e(tr.b.u_convert(u64t, None, kind))?;
    let node = e(tr.b.bitwise_or(u64t, None, node, k))?;
    let v2u = tr.b.type_vector(u, 2);
    let node = e(tr.b.bitcast(v2u, None, node))?;
    // The descriptor: base 0, every address (size 2^42 - 1), type 8 (a tree); from the program's the
    // box growth (word 1 bits 23-30), the sorting (bit 31) and the triangle return mode (word 3 bit
    // 24). The bits later generations gave a meaning (sort order, pointer flags) stay clear.
    let (grow_sort, mode) = (tr.u(0xFF80_0000), tr.u(1 << 24));
    let d1 = e(tr.b.bitwise_and(u, None, w1, grow_sort))?;
    let d3 = e(tr.b.bitwise_and(u, None, w3, mode))?;
    let (d0, d2, fixed) = (tr.u(0), tr.u(u32::MAX), tr.u(8 << 28 | 0x3FF));
    let d3 = e(tr.b.bitwise_or(u, None, d3, fixed))?;
    let desc = e(tr.b.composite_construct(v4u, None, [d0, d1, d2, d3]))?;
    let set = *tr.bvh_set.get_or_insert_with(|| tr.b.ext_inst_import(crate::translate::BVH_SET));
    let args = [desc, node, c.extent, c.origin, c.dir, c.inv].map(rspirv::dr::Operand::IdRef);
    let whole = Call { kind: k5, ..*c };
    let r = either(tr, split, &[v4u], &mut |tr| Ok(vec![arithmetic(tr, &whole)?]), &mut |tr| Ok(vec![e(tr.b.ext_inst(v4u, None, set, crate::translate::BVH_INTERSECT_RAY, args.clone()))?]))?[0];

    let f = tr.t.f32;
    let mut w = [0; 4];
    for (k, x) in w.iter_mut().enumerate() {
        *x = e(tr.b.composite_extract(u, None, r, [k as u32]))?;
    }
    let (num, den) = (tr.to_f(w[0])?, tr.to_f(w[1])?);
    let dist = e(tr.b.f_div(f, None, num, den))?;
    let near = e(tr.b.f_ord_less_than_equal(b, None, dist, c.extent))?;
    let inf = tr.f(f32::INFINITY);
    let finite = e(tr.b.f_ord_less_than(b, None, dist, inf))?;
    let hit = e(tr.b.logical_and(b, None, near, finite))?;
    let (inf, one, z, k1, k8) = (tr.u(f32::INFINITY.to_bits()), tr.u(1f32.to_bits()), tr.u(0), tr.u(1), tr.u(8));
    let num = e(tr.b.select(u, None, hit, w[0], inf))?;
    let den = e(tr.b.select(u, None, hit, w[1], one))?;
    let ids = e(tr.b.i_sub(u, None, w[2], c.kind))?;
    let number = e(tr.b.bitwise_and(u, None, c.kind, k3))?;
    let at = e(tr.b.i_mul(u, None, number, k8))?;
    let id = e(tr.b.bit_field_u_extract(u, None, ids, at, k8))?;
    let flag = e(tr.b.select(u, None, hit, k1, z))?;
    let r2 = e(tr.b.select(u, None, c.weights, w[2], id))?;
    let r3 = e(tr.b.select(u, None, c.weights, w[3], flag))?;
    let fixed = e(tr.b.composite_construct(v4u, None, [num, den, r2, r3]))?;
    let v4b = tr.b.type_vector(b, 4);
    let tri = e(tr.b.composite_construct(v4b, None, [tri; 4]))?;
    e(tr.b.select(v4u, None, tri, fixed, r))
}

/// Defines the module's intersection function (after the program's own function ended).
pub(super) fn emit_function(tr: &mut T) -> R<()> {
    let Some(func) = tr.bvh_fn else { return Ok(()) };
    let (u, f, u64t, v3f, v4u, b) = (tr.t.u32, tr.t.f32, tr.t.u64, tr.t.v3f, tr.t.v4u, tr.t.bool_);
    e(tr.b.begin_function(v4u, Some(func.id), spirv::FunctionControl::NONE, func.ty))?;
    let mut p = [0; 10];
    for (x, t) in p.iter_mut().zip([u64t, u, f, v3f, v3f, v3f, b, b, u64t, u64t]) {
        *x = e(tr.b.function_parameter(t))?;
    }
    let [addr, kind, extent, origin, dir, inv, sorted, weights, pt, zero] = p;
    e(tr.b.begin_block(None))?;
    let p_v4u = tr.b.type_pointer(None, StorageClass::Function, v4u);
    let miss = tr.u(MISS);
    let nothing = tr.b.constant_composite(v4u, [miss; 4]);
    let result = tr.b.variable(p_v4u, None, StorageClass::Function, Some(nothing));
    // (Values the program's function loaded do not exist here: these come as parameters.)
    (tr.pt_addr, tr.zero_addr) = (Some(pt), Some(zero));
    // (The handed-in base too: here it is the table's address less the table's place in the block;
    // under `pt_linear` `pt` is the block's address itself.)
    if tr.base.is_some() && tr.spec.pt_linear {
        tr.base = Some(pt);
    } else if tr.base.is_some() {
        let k = tr.u64c(super::block_table());
        tr.base = Some(e(tr.b.i_sub(u64t, None, pt, k))?);
    }
    if super::mirror_pages() {
        tr.mirror_addr = Some(load_mirror_address(tr, pt)?);
    }
    tr.one_piece = None;
    let xyz = |tr: &mut T, v: Word| -> R<[Word; 3]> {
        let mut c = [0; 3];
        for (k, x) in c.iter_mut().enumerate() {
            *x = e(tr.b.composite_extract(f, None, v, [k as u32]))?;
        }
        Ok(c)
    };
    let ray = Ray { origin: xyz(tr, origin)?, dir: xyz(tr, dir)?, inv: xyz(tr, inv)?, extent };
    let (k3, k4, k5) = (tr.u(3), tr.u(4), tr.u(5));
    let reads = e(tr.b.u_less_than_equal(b, None, kind, k5))?;
    tr.guarded(reads, &mut |tr| {
        // Every node kind's first 64 bytes; a page the guest does not map answers as a miss (and
        // is reported, so that it is mapped from then on).
        let mut mapped = tr.bool_c(true);
        let head = load_rows(tr, addr, 4, &mut mapped)?;
        let absent = e(tr.b.logical_not(b, None, mapped))?;
        report_miss(tr, absent, addr)?;
        let tri = e(tr.b.u_less_than_equal(b, None, kind, k3))?;
        tr.guarded(tri, &mut |tr| {
            let r = triangle(tr, &head, kind, &ray, weights, mapped)?;
            ok(tr.b.store(result, r, None, []))
        })?;
        for half in [false, true] {
            let is = e(tr.b.i_equal(b, None, kind, if half { k4 } else { k5 }))?;
            let go = e(tr.b.logical_and(b, None, is, mapped))?;
            tr.guarded(go, &mut |tr| {
                let mut rows = head.clone();
                let mut all = mapped;
                if !half {
                    let k64 = tr.u64c(64);
                    let a = e(tr.b.i_add(u64t, None, addr, k64))?;
                    rows.extend(load_rows(tr, a, 3, &mut all)?);
                }
                let r = boxes(tr, &rows, half, &ray, sorted, all)?;
                ok(tr.b.store(result, r, None, []))
            })?;
        }
        Ok(())
    })?;
    let r = e(tr.b.load(v4u, None, result, None, []))?;
    ok(tr.b.ret_value(r))?;
    ok(tr.b.end_function())?;
    Ok(())
}

struct Ray {
    origin: [Word; 3],
    dir: [Word; 3],
    inv: [Word; 3],
    extent: Word,
}

/// `n` rows of four dwords at guest address `addr` (at most 64 bytes, which no page boundary
/// splits: nodes are 64-byte aligned); `mapped` stays set while the guest maps them.
fn load_rows(tr: &mut T, addr: Word, n: u32, mapped: &mut Word) -> R<Vec<Word>> {
    let (u64t, v4u, b) = (tr.t.u64, tr.t.v4u, tr.t.bool_);
    let (first, ok_) = guest_ptr(tr, addr, v4u)?;
    *mapped = e(tr.b.logical_and(b, None, *mapped, ok_))?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, v4u);
    let at = e(tr.b.convert_ptr_to_u(u64t, None, first))?;
    let (ma, ops) = aligned(16);
    let mut rows = Vec::new();
    for k in 0..n {
        let q = tr.u64c(16 * k as u64);
        let a = e(tr.b.i_add(u64t, None, at, q))?;
        let p = e(tr.b.convert_u_to_ptr(pt, None, a))?;
        rows.push(e(tr.b.load(v4u, None, p, ma, ops.clone()))?);
    }
    Ok(rows)
}

/// Dword `k` of a node's rows.
fn dword(tr: &mut T, rows: &[Word], k: u32) -> R<Word> {
    let u = tr.t.u32;
    e(tr.b.composite_extract(u, None, rows[(k / 4) as usize], [k % 4]))
}

/// The box node in `rows`: the children the ray enters (module documentation).
fn boxes(tr: &mut T, rows: &[Word], half: bool, ray: &Ray, sorted: Word, mapped: Word) -> R<Word> {
    let (u, f, b, v4u) = (tr.t.u32, tr.t.f32, tr.t.bool_, tr.t.v4u);
    let (miss, zero, inf) = (tr.u(MISS), tr.f(0.0), tr.f(f32::INFINITY));
    // (The hardware widens boxes by its rounding; here the exit distance by one part in 2^22.)
    let grow = tr.f(1.0 + f32::EPSILON * 2.0);
    // A ray with a NaN enters no box. (Were its slabs' NaNs dropped as those below, it would
    // enter every one, and walk the whole tree.)
    let mut sane = mapped;
    let mut behind = [0; 3];
    for x in ray.origin.iter().chain(&ray.inv).chain([&ray.extent]) {
        let is = e(tr.b.f_ord_equal(b, None, *x, *x))?;
        sane = e(tr.b.logical_and(b, None, sane, is))?;
    }
    for c in 0..3 {
        behind[c] = e(tr.b.f_ord_less_than(b, None, ray.inv[c], zero))?;
    }
    let mut hits: Vec<(Word, Word)> = Vec::new();
    for i in 0..4 {
        let child = dword(tr, rows, i)?;
        let mut corner = [[0; 3]; 2];
        for m in 0..2 {
            for c in 0..3 {
                let k = i * 6 + m * 3 + c;
                corner[m as usize][c as usize] = if half {
                    let w = dword(tr, rows, 4 + k / 2)?;
                    let p = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, w)?;
                    e(tr.b.composite_extract(f, None, p, [k % 2]))?
                } else {
                    let w = dword(tr, rows, 4 + k)?;
                    tr.to_f(w)?
                };
            }
        }
        // The slabs, near and far plane by the direction's sign: an empty box (minimum over
        // maximum) is entered after it is left.
        let (mut near, mut far) = (zero, ray.extent);
        for c in 0..3 {
            let mut t = [0; 2];
            for m in 0..2 {
                let d = e(tr.b.f_sub(f, None, corner[m][c], ray.origin[c]))?;
                t[m] = e(tr.b.f_mul(f, None, d, ray.inv[c]))?;
            }
            let a = e(tr.b.select(f, None, behind[c], t[1], t[0]))?;
            let z = e(tr.b.select(f, None, behind[c], t[0], t[1]))?;
            let z = e(tr.b.f_mul(f, None, z, grow))?;
            // (NMin / NMax drop the NaN of a ray that runs inside a slab's plane.)
            near = tr.glsl2(f, GLOp::NMax, near, a)?;
            far = tr.glsl2(f, GLOp::NMin, far, z)?;
        }
        let enters = e(tr.b.f_ord_less_than_equal(b, None, near, far))?;
        let used = e(tr.b.i_not_equal(b, None, child, miss))?;
        // (A NaN minimum marks an unused box.)
        let real = e(tr.b.f_ord_equal(b, None, corner[0][0], corner[0][0]))?;
        let mut hit = sane;
        for x in [enters, used, real] {
            hit = e(tr.b.logical_and(b, None, hit, x))?;
        }
        hits.push((e(tr.b.select(f, None, hit, near, inf))?, e(tr.b.select(u, None, hit, child, miss))?));
    }
    // A sorting network; without sorting the children keep their places.
    for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
        let ((da, ca), (db, cb)) = (hits[i], hits[j]);
        let later = e(tr.b.f_ord_greater_than(b, None, da, db))?;
        let swap = e(tr.b.logical_and(b, None, later, sorted))?;
        hits[i] = (e(tr.b.select(f, None, swap, db, da))?, e(tr.b.select(u, None, swap, cb, ca))?);
        hits[j] = (e(tr.b.select(f, None, swap, da, db))?, e(tr.b.select(u, None, swap, ca, cb))?);
    }
    let c: Vec<Word> = hits.iter().map(|h| h.1).collect();
    e(tr.b.composite_construct(v4u, None, c))
}

/// Triangle `kind` (0-3) of the triangle node in `rows` (module documentation).
fn triangle(tr: &mut T, rows: &[Word], kind: Word, ray: &Ray, weights: Word, mapped: Word) -> R<Word> {
    let (u, f, b, v4u) = (tr.t.u32, tr.t.f32, tr.t.bool_, tr.t.v4u);
    let (zero, k8) = (tr.f(0.0), tr.u(8));
    // The triangles' corners among the node's five vertices.
    const CORNERS: [[u32; 4]; 3] = [[0, 1, 2, 2], [1, 3, 3, 4], [2, 2, 4, 0]];
    let ks: Vec<Word> = (0..4).map(|k| tr.u(k)).collect();
    let is: Vec<Word> = ks.iter().map(|&k| e(tr.b.i_equal(b, None, kind, k))).collect::<R<_>>()?;
    // The direction's largest axis becomes z; x and y follow, exchanged for a negative z so that
    // the winding stays.
    let mut mag = [0; 3];
    for c in 0..3 {
        mag[c] = tr.glsl1(f, GLOp::FAbs, ray.dir[c])?;
    }
    let x_y = e(tr.b.f_ord_greater_than_equal(b, None, mag[0], mag[1]))?;
    let x_z = e(tr.b.f_ord_greater_than_equal(b, None, mag[0], mag[2]))?;
    let y_z = e(tr.b.f_ord_greater_than_equal(b, None, mag[1], mag[2]))?;
    let z_is_x = e(tr.b.logical_and(b, None, x_y, x_z))?;
    let not_x = e(tr.b.logical_not(b, None, z_is_x))?;
    let z_is_y = e(tr.b.logical_and(b, None, not_x, y_z))?;
    let turn = |tr: &mut T, v: [Word; 3]| -> R<[Word; 3]> {
        // (kx, ky, kz) = (y, z, x), (z, x, y) or (x, y, z).
        let mut out = [0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let s = e(tr.b.select(f, None, z_is_y, v[(k + 2) % 3], v[k]))?;
            *o = e(tr.b.select(f, None, z_is_x, v[(k + 1) % 3], s))?;
        }
        Ok(out)
    };
    let d = turn(tr, ray.dir)?;
    let back = e(tr.b.f_ord_less_than(b, None, d[2], zero))?;
    let exchange = |tr: &mut T, v: [Word; 3]| -> R<[Word; 3]> { Ok([e(tr.b.select(f, None, back, v[1], v[0]))?, e(tr.b.select(f, None, back, v[0], v[1]))?, v[2]]) };
    let d = exchange(tr, d)?;
    let one = tr.f(1.0);
    let sz = e(tr.b.f_div(f, None, one, d[2]))?;
    let sx = e(tr.b.f_mul(f, None, d[0], sz))?;
    let sy = e(tr.b.f_mul(f, None, d[1], sz))?;
    let mut v = [[0; 3]; 3];
    for (i, which) in CORNERS.iter().enumerate() {
        let mut p = [0; 3];
        for (c, x) in p.iter_mut().enumerate() {
            let mut w = dword(tr, rows, which[0] * 3 + c as u32)?;
            for k in 1..4 {
                let o = dword(tr, rows, which[k] * 3 + c as u32)?;
                w = e(tr.b.select(u, None, is[k], o, w))?;
            }
            let w = tr.to_f(w)?;
            *x = e(tr.b.f_sub(f, None, w, ray.origin[c]))?;
        }
        let p = turn(tr, p)?;
        let p = exchange(tr, p)?;
        let shear = |tr: &mut T, s: Word, a: Word| -> R<Word> {
            let m = e(tr.b.f_mul(f, None, s, p[2]))?;
            e(tr.b.f_sub(f, None, a, m))
        };
        v[i] = [shear(tr, sx, p[0])?, shear(tr, sy, p[1])?, e(tr.b.f_mul(f, None, sz, p[2]))?];
    }
    // The edge functions: the weights of corners 0, 1 and 2.
    let edge = |tr: &mut T, p: [Word; 3], q: [Word; 3]| -> R<Word> {
        let a = e(tr.b.f_mul(f, None, p[0], q[1]))?;
        let c = e(tr.b.f_mul(f, None, p[1], q[0]))?;
        e(tr.b.f_sub(f, None, a, c))
    };
    let w = [edge(tr, v[2], v[1])?, edge(tr, v[0], v[2])?, edge(tr, v[1], v[0])?];
    let (mut neg, mut pos) = (tr.bool_c(false), tr.bool_c(false));
    let (mut det, mut t) = (zero, zero);
    for k in 0..3 {
        let n = e(tr.b.f_ord_less_than(b, None, w[k], zero))?;
        neg = e(tr.b.logical_or(b, None, neg, n))?;
        let p = e(tr.b.f_ord_greater_than(b, None, w[k], zero))?;
        pos = e(tr.b.logical_or(b, None, pos, p))?;
        det = e(tr.b.f_add(f, None, det, w[k]))?;
        let m = e(tr.b.f_mul(f, None, w[k], v[k][2]))?;
        t = e(tr.b.f_add(f, None, t, m))?;
    }
    let both = e(tr.b.logical_and(b, None, neg, pos))?;
    let inside = e(tr.b.logical_not(b, None, both))?;
    let solid = e(tr.b.f_ord_not_equal(b, None, det, zero))?;
    // In front of the origin and before the extent: 0 <= t / det <= extent.
    let dist = e(tr.b.f_div(f, None, t, det))?;
    let ahead = e(tr.b.f_ord_greater_than_equal(b, None, dist, zero))?;
    let near = e(tr.b.f_ord_less_than_equal(b, None, dist, ray.extent))?;
    let mut hit = mapped;
    for x in [inside, solid, ahead, near] {
        hit = e(tr.b.logical_and(b, None, hit, x))?;
    }
    // This triangle's byte of the node's last dword.
    let ids = dword(tr, rows, 15)?;
    let at = e(tr.b.i_mul(u, None, kind, k8))?;
    let id = e(tr.b.bit_field_u_extract(u, None, ids, at, k8))?;
    let mut ij = [0; 2];
    for (k, o) in ij.iter_mut().enumerate() {
        let (s, two) = (tr.u(2 * k as u32), tr.u(2));
        let n = e(tr.b.bit_field_u_extract(u, None, id, s, two))?;
        let (k1, k2) = (tr.u(1), tr.u(2));
        let is1 = e(tr.b.i_equal(b, None, n, k1))?;
        let is2 = e(tr.b.i_equal(b, None, n, k2))?;
        let x = e(tr.b.select(f, None, is2, w[2], w[0]))?;
        let x = e(tr.b.select(f, None, is1, w[1], x))?;
        *o = tr.to_u(x)?;
    }
    let inf = tr.f(f32::INFINITY);
    let num = e(tr.b.select(f, None, hit, t, inf))?;
    let den = e(tr.b.select(f, None, hit, det, one))?;
    let (num, den) = (tr.to_u(num)?, tr.to_u(den)?);
    let (u0, u1) = (tr.u(0), tr.u(1));
    let hit_u = e(tr.b.select(u, None, hit, u1, u0))?;
    let r2 = e(tr.b.select(u, None, weights, ij[0], id))?;
    let r3 = e(tr.b.select(u, None, weights, ij[1], hit_u))?;
    e(tr.b.composite_construct(v4u, None, [num, den, r2, r3]))
}
