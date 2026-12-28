//! Guest memory by address: GLOBAL, FLAT and SCRATCH.

use super::*;

/// The guest address a GLOBAL/FLAT instruction's lanes reach: VADDR's 64-bit pair, or with an
/// SADDR the SGPR pair plus VADDR's 32-bit offset, plus the instruction offset.
pub(super) fn guest_address(tr: &mut T, ins: &Inst) -> R<Word> {
    guest_address_at(tr, ins, ins.flat_offset())
}

/// [`guest_address`] with `offset` for the instruction's.
fn guest_address_at(tr: &mut T, ins: &Inst, offset: i32) -> R<Word> {
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let va = ins.flat_addr() as u32;
    let sa = ins.flat_saddr();
    let base = if ins.enc == Enc::Global && sa < crate::OP_NULL {
        let lo = tr.sreg(sa as u32)?;
        let hi = tr.sreg(sa as u32 + 1)?;
        let b = u64_of(tr, lo, hi)?;
        let o = tr.vreg(va)?;
        let o = e(tr.b.u_convert(u64t, None, o))?;
        e(tr.b.i_add(u64t, None, b, o))?
    } else {
        let lo = tr.vreg(va)?;
        let hi = tr.vreg(va + 1)?;
        u64_of(tr, lo, hi)?
    };
    let _ = u;
    let k = tr.u64c(offset as i64 as u64);
    e(tr.b.i_add(u64t, None, base, k))
}

/// A u32 device pointer for guest address `a` (dword aligned) and whether the page table maps
/// it; unmapped, the pointer is the zero page's (loads read 0, writes are skipped by callers).
pub(super) fn guest_dword_ptr(tr: &mut T, a: Word) -> R<(Word, Word)> {
    let u = tr.t.u32;
    guest_ptr(tr, a, u)
}

/// Where a store to the dword at guest address `a` goes: its pointers, each with whether to store
/// there. Guest memory itself, so that the CPU sees it, and the mirror's copy where later GPU
/// reads find it (the write-back knows nothing of stores through pointers).
pub(super) fn guest_store_ptrs(tr: &mut T, a: Word) -> R<Vec<(Word, Word)>> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let (home, mirrored, ok_) = pt_lookup(tr, a, None)?;
    let z = zero_page(tr)?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let mut to = vec![(home, ok_)];
    // (Flagged or not: `mirror_copy`.)
    if mirrored.is_some() {
        let (there, go) = mirror_copy(tr, a)?;
        to.push((there, e(tr.b.logical_and(b, None, ok_, go))?));
    }
    to.into_iter()
        .map(|(dev, go)| {
            let d = e(tr.b.select(u64t, None, go, dev, z))?;
            Ok((e(tr.b.convert_u_to_ptr(pt, None, d))?, go))
        })
        .collect()
}

/// `guest_dword_ptr` to a `ty` (its alignment is the caller's).
pub(in crate::translate) fn guest_ptr(tr: &mut T, a: Word, ty: Word) -> R<(Word, Word)> {
    let u64t = tr.t.u64;
    let (dev, ok_) = pt_translate(tr, a, None)?;
    let z = zero_page(tr)?;
    let d = e(tr.b.select(u64t, None, ok_, dev, z))?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
    Ok((e(tr.b.convert_u_to_ptr(pt, None, d))?, ok_))
}

/// GLOBAL with a 64-bit VGPR address (or an SGPR base the plan did not bind) and FLAT: each
/// lane's guest address through the guest page table (`Output::guest_reads`). Loads from pages
/// it does not map read 0 and count as misses (`report_miss`, the last such address kept);
/// stores and atomics there are dropped. FLAT dword loads and stores in the LDS or scratch
/// apertures go to that memory ([`Aperture`]); atomics and narrower accesses there are dropped.
pub fn guest_global(tr: &mut T, ins: &Inst) -> R<()> {
    // (glc loads: coherent across workgroups, `T::volatile_loads`.)
    tr.volatile_loads = ins.glc();
    let saved_write = tr.memory_write;
    let name = ins.name().unwrap_or("");
    tr.memory_write = name.contains("_store_") || name.contains("_atomic_");
    let r = guest_global_inner(tr, ins);
    tr.memory_write = saved_write;
    tr.volatile_loads = false;
    r
}

/// The aperture a FLAT address may lie in: whether it does (and the memory exists), and the
/// dword index there. A program's own stack of tree nodes runs from LDS over into scratch this
/// way. (No ordering barrier as for DS instructions: an invocation sees its own stores.)
pub(super) struct Aperture {
    inside: Word,
    dword: Word,
    scratch: bool,
}

impl Aperture {
    /// The apertures guest address `a` is tested against: LDS when the program has any, scratch
    /// when it has SCRATCH instructions.
    fn of(tr: &mut T, ins: &Inst, a: Word) -> R<Vec<Aperture>> {
        let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
        let mut out = Vec::new();
        if ins.enc != Enc::Flat {
            return Ok(out);
        }
        let k32 = tr.u64c(32);
        let hi = e(tr.b.shift_right_logical(u64t, None, a, k32))?;
        let hi = e(tr.b.u_convert(u, None, hi))?;
        let lo = e(tr.b.u_convert(u, None, a))?;
        let two = tr.u(2);
        let dword = e(tr.b.shift_right_logical(u, None, lo, two))?;
        for (base, scratch, there) in [(crate::translate::SHARED_BASE, false, tr.lds.is_some()), (crate::translate::PRIVATE_BASE, true, tr.has_scratch)] {
            if there {
                let k = tr.u(base);
                out.push(Aperture { inside: e(tr.b.i_equal(b, None, hi, k))?, dword, scratch });
            }
        }
        Ok(out)
    }

    /// A pointer to dword `j` of the access; outside the aperture, to the memory's first dword.
    fn ptr(&self, tr: &mut T, j: u32) -> R<Word> {
        let (u, b) = (tr.t.u32, tr.t.bool_);
        let (kj, z) = (tr.u(j), tr.u(0));
        let d = e(tr.b.i_add(u, None, self.dword, kj))?;
        let d = e(tr.b.select(u, None, self.inside, d, z))?;
        if !self.scratch {
            return tr.lds_ptr(d);
        }
        let arr = tr.scratch_var();
        let cap = tr.u(crate::translate::SCRATCH_DWORDS);
        let inr = e(tr.b.u_less_than(b, None, d, cap))?;
        let i = e(tr.b.select(u, None, inr, d, cap))?;
        let pp = tr.b.type_pointer(None, StorageClass::Private, u);
        e(tr.b.access_chain(pp, None, arr, [i]))
    }
}

/// Whether an access goes to guest memory: its lane is active (`act`) and its address in none of
/// `apertures`; None where that is not asked (no aperture, or [`bvh::paths`](crate::translate::bvh::paths)
/// leaves the way off).
fn outside(tr: &mut T, apertures: &[Aperture], act: Word) -> R<Option<Word>> {
    if apertures.is_empty() || !tr.spec.bvh_hw || crate::translate::bvh::paths() & 1 == 0 {
        return Ok(None);
    }
    let b = tr.t.bool_;
    let mut go = act;
    for ap in apertures {
        let out = e(tr.b.logical_not(b, None, ap.inside))?;
        go = e(tr.b.logical_and(b, None, go, out))?;
    }
    Ok(Some(go))
}

pub(super) fn guest_global_inner(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let kind = name.strip_prefix("global_").or_else(|| name.strip_prefix("flat_")).unwrap_or(name);
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    if tr.page_runs.contains_key(&ins.pc) {
        let n = smem_dwords(name);
        let act = tr.active()?;
        if let Some(mut vals) = run_dwords(tr, ins.pc, n, act, &mut |tr, min| guest_address_at(tr, ins, min))? {
            if n == 2 && tr.bvh_lists.contains(&ins.pc) {
                crate::translate::bvh::entry_or_end(tr, &mut vals)?;
            }
            for (j, v) in vals.into_iter().enumerate() {
                tr.set_vreg(ins.vdst() as u32 + j as u32, v)?;
            }
            return Ok(());
        }
    }
    let a = guest_address(tr, ins)?;
    let m3 = tr.u64c(!3u64);
    let a4 = e(tr.b.bitwise_and(u64t, None, a, m3))?;
    let lowb = {
        let l = e(tr.b.u_convert(u, None, a))?;
        let k3 = tr.u(3);
        e(tr.b.bitwise_and(u, None, l, k3))?
    };
    let at = |tr: &mut T, j: u32| -> R<Word> {
        let k = tr.u64c(4 * j as u64);
        e(tr.b.i_add(tr.t.u64, None, a4, k))
    };
    let act = tr.active()?;
    let (ma, ops) = aligned(4);
    let apertures = Aperture::of(tr, ins, a)?;
    let dwords = |k: &str| match k {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    };
    if let Some(k) = kind.strip_prefix("load_") {
        let rdst = ins.vdst() as u32;
        if let Some(n) = dwords(k) {
            let (mut vals, all) = match outside(tr, &apertures, act)? {
                // (Not read where no lane's address is a guest one.)
                Some(go) => {
                    let mut tys = vec![u; n as usize];
                    tys.push(b);
                    let (z, t) = (tr.u(0), tr.bool_c(true));
                    let mut v = either(
                        tr,
                        go,
                        &tys,
                        &mut |tr| {
                            let (mut v, all) = guest_dwords(tr, a4, n, None)?;
                            v.push(all);
                            Ok(v)
                        },
                        &mut |_| {
                            let mut v = vec![z; n as usize];
                            v.push(t);
                            Ok(v)
                        },
                    )?;
                    let all = v.pop().ok_or("no values")?;
                    (v, all)
                }
                None => guest_dwords(tr, a4, n, None)?,
            };
            let mut miss = e(tr.b.logical_not(b, None, all))?;
            for (j, v) in vals.iter_mut().enumerate() {
                for ap in &apertures {
                    let p = ap.ptr(tr, j as u32)?;
                    let x = e(tr.b.load(u, None, p, None, []))?;
                    *v = e(tr.b.select(u, None, ap.inside, x, *v))?;
                }
            }
            if n == 2 && tr.bvh_lists.contains(&ins.pc) {
                crate::translate::bvh::entry_or_end(tr, &mut vals)?;
            }
            for (j, v) in vals.into_iter().enumerate() {
                tr.set_vreg(rdst + j as u32, v)?;
            }
            for ap in &apertures {
                let out = e(tr.b.logical_not(b, None, ap.inside))?;
                miss = e(tr.b.logical_and(b, None, miss, out))?;
            }
            let miss = e(tr.b.logical_and(b, None, miss, act))?;
            return report_miss(tr, miss, a);
        }
        let nb = match k {
            "ubyte" | "sbyte" => 1,
            "ushort" | "sshort" => 2,
            _ => {
                tr.warn(format!("{:#x}: {name} through the guest page table unsupported", ins.pc));
                return Ok(());
            }
        };
        let (p, ok_) = guest_dword_ptr(tr, a4)?;
        let w = e(tr.b.load(u, None, p, ma, ops))?;
        let k8 = tr.u(8);
        let sh = e(tr.b.i_mul(u, None, lowb, k8))?;
        let width = tr.u(nb * 8);
        let v = if k.starts_with('s') { e(tr.b.bit_field_s_extract(u, None, w, sh, width))? } else { e(tr.b.bit_field_u_extract(u, None, w, sh, width))? };
        tr.set_vreg(rdst, v)?;
        let nok = e(tr.b.logical_not(b, None, ok_))?;
        let miss = e(tr.b.logical_and(b, None, nok, act))?;
        return report_miss(tr, miss, a);
    }
    let vd = ins.flat_data() as u32;
    if let Some(k) = kind.strip_prefix("store_") {
        if let Some(n) = dwords(k) {
            let mut vals = Vec::new();
            for j in 0..n {
                vals.push(tr.store_vreg(vd + j)?);
            }
            for ap in &apertures {
                let go = e(tr.b.logical_and(b, None, act, ap.inside))?;
                tr.guarded(go, &mut |tr| {
                    for (j, &v) in vals.iter().enumerate() {
                        let p = ap.ptr(tr, j as u32)?;
                        ok(tr.b.store(p, v, None, []))?;
                    }
                    Ok(())
                })?;
            }
            let go = outside(tr, &apertures, act)?;
            let mut guest = |tr: &mut T| -> R<()> {
                for (j, &v) in vals.iter().enumerate() {
                    let aj = at(tr, j as u32)?;
                    for (p, ok_) in guest_store_ptrs(tr, aj)? {
                        let go = e(tr.b.logical_and(b, None, act, ok_))?;
                        tr.guarded(go, &mut |tr| {
                            let (ma, ops) = aligned(4);
                            ok(tr.b.store(p, v, ma, ops))
                        })?;
                    }
                }
                Ok(())
            };
            return match go {
                Some(go) => tr.guarded(go, &mut guest),
                None => guest(tr),
            };
        }
        // Bytes and shorts: their bits of the dword, set by two atomics (other lanes may write
        // the dword's other bytes at the same time).
        let (nb, hi) = match k {
            "byte" => (1, false),
            "byte_d16_hi" => (1, true),
            "short" => (2, false),
            "short_d16_hi" => (2, true),
            _ => {
                tr.warn(format!("{:#x}: {name} through the guest page table unsupported", ins.pc));
                return Ok(());
            }
        };
        let v = tr.store_vreg(vd)?;
        let v = if hi {
            let k16 = tr.u(16);
            e(tr.b.shift_right_logical(u, None, v, k16))?
        } else {
            v
        };
        let fm = tr.u(if nb == 1 { 0xFF } else { 0xFFFF });
        let v = e(tr.b.bitwise_and(u, None, v, fm))?;
        let k8 = tr.u(8);
        let sh = e(tr.b.i_mul(u, None, lowb, k8))?;
        let bits_ = e(tr.b.shift_left_logical(u, None, v, sh))?;
        let mask = e(tr.b.shift_left_logical(u, None, fm, sh))?;
        let keep = e(tr.b.not(u, None, mask))?;
        for (p, ok_) in guest_store_ptrs(tr, a4)? {
            let go = e(tr.b.logical_and(b, None, act, ok_))?;
            tr.guarded(go, &mut |tr| {
                let scope = tr.u(spirv::Scope::Device as u32);
                let sem = tr.u(0);
                e(tr.b.atomic_and(u, None, p, scope, sem, keep))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, bits_))?;
                Ok(())
            })?;
        }
        return Ok(());
    }
    if let Some(op) = kind.strip_prefix("atomic_") {
        if let Some(op) = op.strip_suffix("_x2").filter(|_| crate::translate::buffer_int64_atomics()) {
            let v = [tr.vreg(vd)?, tr.vreg(vd + 1)?];
            let cmp = if op == "cmpswap" { Some([tr.vreg(vd + 2)?, tr.vreg(vd + 3)?]) } else { None };
            let (glc, rdst) = (bits(ins.w0, 16, 1) != 0, ins.vdst() as u32);
            let m7 = tr.u64c(!7u64);
            let a8 = e(tr.b.bitwise_and(u64t, None, a, m7))?;
            let (p, ok_) = guest_ptr(tr, a8, u64t)?;
            let act = not_helper(tr, act)?;
            let go = e(tr.b.logical_and(b, None, act, ok_))?;
            let op = op.to_string();
            return tr.guarded(go, &mut |tr| {
                match atomic_u64(tr, &op, p, v, cmp)? {
                    Some((l, h)) if glc => {
                        tr.set_vreg_raw(rdst, l)?;
                        tr.set_vreg_raw(rdst + 1, h)?;
                    }
                    Some(_) => {}
                    None => tr.warn(format!("{:#x}: unsupported 64-bit atomic {op}", ins.pc)),
                }
                Ok(())
            });
        }
        if op.ends_with("_x2") {
            tr.warn(format!("{:#x}: {name} through the guest page table unsupported", ins.pc));
            return Ok(());
        }
        let v = tr.vreg(vd)?;
        let cmp = if op == "cmpswap" { Some(tr.vreg(vd + 1)?) } else { None };
        let glc = bits(ins.w0, 16, 1) != 0;
        let rdst = ins.vdst() as u32;
        let (p, ok_) = guest_dword_ptr(tr, a4)?;
        let act = not_helper(tr, act)?;
        let go = e(tr.b.logical_and(b, None, act, ok_))?;
        let op = op.to_string();
        return tr.guarded(go, &mut |tr| {
            let old = match atomic_op(tr, &op, p, spirv::Scope::Device, v, cmp)? {
                Some(o) => Some(o),
                None => atomic_emulated(tr, &op, p, v)?,
            };
            if let (Some(old), true) = (old, glc) {
                tr.set_vreg_raw(rdst, old)?;
            }
            Ok(())
        });
    }
    tr.warn(format!("{:#x}: {name} through the guest page table unsupported", ins.pc));
    Ok(())
}

/// SCRATCH: each lane's own memory (`T::scratch_var`), addressed in bytes by the SGPR (SADDR)
/// or else the VGPR, plus the signed offset. Accesses past [`crate::translate::SCRATCH_DWORDS`] read 0
/// and write a dump dword. Dword accesses drop the address's low two bits, as the guest
/// page table path does.
pub fn scratch(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let kind = name.strip_prefix("scratch_").unwrap_or(name);
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let sa = ins.flat_saddr();
    let base = if sa < crate::OP_NULL { tr.sreg(sa as u32)? } else { tr.vreg(ins.flat_addr() as u32)? };
    let k = tr.u(ins.flat_offset() as u32);
    let a = e(tr.b.i_add(u, None, base, k))?;
    let arr = tr.scratch_var();
    let (two, k3, k8) = (tr.u(2), tr.u(3), tr.u(8));
    let d0 = e(tr.b.shift_right_logical(u, None, a, two))?;
    let lowb = e(tr.b.bitwise_and(u, None, a, k3))?;
    let shift = e(tr.b.i_mul(u, None, lowb, k8))?;
    let pp = tr.b.type_pointer(None, StorageClass::Private, u);
    let slot = |tr: &mut T, j: u32| -> R<(Word, Word)> {
        let kj = tr.u(j);
        let d = e(tr.b.i_add(u, None, d0, kj))?;
        let cap = tr.u(crate::translate::SCRATCH_DWORDS);
        let inr = e(tr.b.u_less_than(b, None, d, cap))?;
        let i = e(tr.b.select(u, None, inr, d, cap))?;
        Ok((e(tr.b.access_chain(pp, None, arr, [i]))?, inr))
    };
    let dwords = |k: &str| match k {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    };
    let z = tr.u(0);
    if let Some(k) = kind.strip_prefix("load_") {
        let rdst = ins.vdst() as u32;
        if let Some(n) = dwords(k) {
            let mut vals = Vec::new();
            for j in 0..n {
                let (p, inr) = slot(tr, j)?;
                let v = e(tr.b.load(u, None, p, None, []))?;
                vals.push(e(tr.b.select(u, None, inr, v, z))?);
            }
            for (j, v) in vals.into_iter().enumerate() {
                tr.set_vreg(rdst + j as u32, v)?;
            }
            return Ok(());
        }
        // ubyte / sbyte / ushort / sshort, and their D16 forms (into the low or high half of
        // the VGPR, the other half kept; sbyte_d16 sign-extends to 16 bits).
        let (width, signed, d16, hi) = match k {
            "ubyte" => (8, false, false, false),
            "sbyte" => (8, true, false, false),
            "ushort" => (16, false, false, false),
            "sshort" => (16, true, false, false),
            "ubyte_d16" => (8, false, true, false),
            "ubyte_d16_hi" => (8, false, true, true),
            "sbyte_d16" => (8, true, true, false),
            "sbyte_d16_hi" => (8, true, true, true),
            "short_d16" => (16, false, true, false),
            "short_d16_hi" => (16, false, true, true),
            _ => {
                tr.warn(format!("{:#x}: {name} unsupported", ins.pc));
                return Ok(());
            }
        };
        let (p, inr) = slot(tr, 0)?;
        let w = e(tr.b.load(u, None, p, None, []))?;
        let w = e(tr.b.select(u, None, inr, w, z))?;
        let wd = tr.u(width);
        let v = if signed { e(tr.b.bit_field_s_extract(u, None, w, shift, wd))? } else { e(tr.b.bit_field_u_extract(u, None, w, shift, wd))? };
        let v = if d16 {
            let old = tr.vreg(rdst)?;
            let (off, k16) = (tr.u(if hi { 16 } else { 0 }), tr.u(16));
            e(tr.b.bit_field_insert(u, None, old, v, off, k16))?
        } else {
            v
        };
        return tr.set_vreg(rdst, v);
    }
    let vd = ins.flat_data() as u32;
    let act = tr.active()?;
    if let Some(k) = kind.strip_prefix("store_") {
        if let Some(n) = dwords(k) {
            let mut vals = Vec::new();
            for j in 0..n {
                vals.push(tr.store_vreg(vd + j)?);
            }
            let mut ptrs = Vec::new();
            for j in 0..n {
                ptrs.push(slot(tr, j)?.0);
            }
            return tr.guarded(act, &mut |tr| {
                for (p, v) in ptrs.iter().zip(&vals) {
                    ok(tr.b.store(*p, *v, None, []))?;
                }
                Ok(())
            });
        }
        let (width, hi) = match k {
            "byte" => (8, false),
            "byte_d16_hi" => (8, true),
            "short" => (16, false),
            "short_d16_hi" => (16, true),
            _ => {
                tr.warn(format!("{:#x}: {name} unsupported", ins.pc));
                return Ok(());
            }
        };
        let v = tr.store_vreg(vd)?;
        let v = if hi {
            let k16 = tr.u(16);
            e(tr.b.shift_right_logical(u, None, v, k16))?
        } else {
            v
        };
        let (p, _) = slot(tr, 0)?;
        let wd = tr.u(width);
        return tr.guarded(act, &mut |tr| {
            let w = e(tr.b.load(u, None, p, None, []))?;
            let nw = e(tr.b.bit_field_insert(u, None, w, v, shift, wd))?;
            ok(tr.b.store(p, nw, None, []))
        });
    }
    tr.warn(format!("{:#x}: {name} unsupported", ins.pc));
    Ok(())
}

/// GLOBAL instructions with an SGPR base: the base is a bound resource.
pub fn global(tr: &mut T, ins: &Inst) -> R<()> {
    // (glc loads: coherent across workgroups, `T::volatile_loads`.)
    tr.volatile_loads = ins.glc();
    let r = global_inner(tr, ins);
    tr.volatile_loads = false;
    r
}

pub(super) fn global_inner(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else {
        return guest_global(tr, ins);
    };
    let u = tr.t.u32;
    let var = tr.buffers[&r];
    let off = tr.vreg(ins.flat_addr() as u32)?;
    let k = tr.u(ins.flat_offset() as u32);
    let a = e(tr.b.i_add(u, None, off, k))?;
    let bias = tr.res_info(r, 0)?;
    let addr = e(tr.b.i_add(u, None, a, bias))?;
    let name = name.replacen("global_", "buffer_", 1);
    mem_access(tr, ins, &name, r, var, addr, 0, 0xFAC)
}
