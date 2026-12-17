//! Guest addresses on the GPU: the page table, the mirror, and accesses looked up through them.

use super::*;

/// The guest page table's device address ([`crate::translate::PT_BASE`]).
pub(in crate::translate) fn page_table(tr: &mut T) -> R<Word> {
    match tr.pt_addr {
        Some(p) => Ok(p),
        None => {
            let lo = tr.addr_header(2)?;
            let hi = tr.addr_header(3)?;
            u64_of(tr, lo, hi)
        }
    }
}

/// The mirror's device address, kept behind the page table's entries ([`crate::translate::PT_MIRROR`]).
pub(in crate::translate) fn load_mirror_address(tr: &mut T, pt: Word) -> R<Word> {
    let u64t = tr.t.u64;
    let off = tr.u64c(crate::translate::PT_MIRROR);
    let a = e(tr.b.i_add(u64t, None, pt, off))?;
    let a = checked_address(tr, a)?;
    let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
    let p = e(tr.b.convert_u_to_ptr(pty, None, a))?;
    let (ma, ops) = aligned(8);
    e(tr.b.load(u64t, None, p, ma, ops))
}

/// The zero page's device address (loaded once in the entry block).
pub(in crate::translate) fn zero_page(tr: &mut T) -> R<Word> {
    match tr.zero_addr {
        Some(z) => Ok(z),
        None => {
            let zlo = tr.addr_header(0)?;
            let zhi = tr.addr_header(1)?;
            u64_of(tr, zlo, zhi)
        }
    }
}

/// GPU-resolved chains: the device address of guest address `a` (u64)
/// through the guest page table, and whether the table maps it (else the
/// address is meaningless: callers use the zero page). `linear`: the
/// GPU-resolved buffer it is read for; with `Spec::pt_linear` every such
/// read goes to one buffer at guest offsets instead (front end 2's mirror),
/// inside the span only: a buffer's through the device address in its
/// address entry, a scalar load's (`linear` None) through the address
/// block header's dwords 2-3, which then hold the mirror's device address
/// in place of the page table's (since 2026-11-18: before, loads read
/// through the page table of host import windows, across PCIe).
///
/// A page flagged [`crate::translate::PT_IN_MIRROR`] is read in the mirror.
pub(super) fn pt_translate(tr: &mut T, a: Word, linear: Option<usize>) -> R<(Word, Word)> {
    let (home, mirrored, ok_) = pt_lookup(tr, a, linear)?;
    let dev = match mirrored {
        Some((flag, m)) => e(tr.b.select(tr.t.u64, None, flag, m, home))?,
        None => home,
    };
    Ok((dev, ok_))
}

/// The values `f` gives where `cond` holds, else those `g` gives (of the types `tys`), each computed
/// in a block of its own.
pub(super) fn either(tr: &mut T, cond: Word, tys: &[Word], f: &mut dyn FnMut(&mut T) -> R<Vec<Word>>, g: &mut dyn FnMut(&mut T) -> R<Vec<Word>>) -> R<Vec<Word>> {
    let (merge, yes, no) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(cond, yes, no, []))?;
    e(tr.b.begin_block(Some(yes)))?;
    let vf = f(tr)?;
    let yes_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(no)))?;
    let vg = g(tr)?;
    let no_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    tys.iter().zip(vf.into_iter().zip(vg)).map(|(&t, (x, y))| e(tr.b.phi(t, None, [(x, yes_end), (y, no_end)]))).collect()
}

/// The `n` dwords at guest address `a` (dword aligned) through the page table, 0 where it does
/// not map them, and whether it maps them all. At most two pages hold them, and nearly always one
/// does: then one lookup serves them all, and the driver sees `n` loads side by side. (A lookup
/// for each dword made the costliest programs of STAR WARS Galactic Racer ten times as long as
/// the title's, 2026-12-17.)
pub(super) fn guest_dwords(tr: &mut T, a: Word, n: u32, linear: Option<usize>) -> R<(Vec<Word>, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let (dev0, ok0) = pt_translate(tr, a, linear)?;
    let z = zero_page(tr)?;
    let zero = tr.u(0);
    let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let read = |tr: &mut T, dev: Word| -> R<Word> {
        let p = e(tr.b.convert_u_to_ptr(pty, None, dev))?;
        let (ma, ops) = aligned(4);
        e(tr.b.load(u, None, p, vol(tr, ma), ops))
    };
    // One page: from the first dword's address.
    let one_page = &mut |tr: &mut T| -> R<Vec<Word>> {
        let base = e(tr.b.select(u64t, None, ok0, dev0, z))?;
        let base = checked_address(tr, base)?;
        let mut out = Vec::with_capacity(n as usize + 1);
        for j in 0..n {
            let k = tr.u64c(4 * j as u64);
            let at = if j == 0 { base } else { e(tr.b.i_add(u64t, None, base, k))? };
            let v = read(tr, at)?;
            out.push(e(tr.b.select(u, None, ok0, v, zero))?);
        }
        out.push(ok0);
        Ok(out)
    };
    if n == 1 {
        let mut v = one_page(tr)?;
        v.truncate(1);
        return Ok((v, ok0));
    }
    let pm = tr.u64c((1u64 << crate::translate::PT_PAGE_SHIFT) - 1);
    let low = e(tr.b.bitwise_and(u64t, None, a, pm))?;
    let low = e(tr.b.u_convert(u, None, low))?;
    let last_fit = tr.u((1 << crate::translate::PT_PAGE_SHIFT) - 4 * n);
    let one = e(tr.b.u_less_than_equal(b, None, low, last_fit))?;
    let mut tys = vec![u; n as usize];
    tys.push(b);
    let mut v = either(tr, one, &tys, one_page, &mut |tr| {
        let k = tr.u64c(4 * (n as u64 - 1));
        let al = e(tr.b.i_add(u64t, None, a, k))?;
        let (dev1, ok1) = pt_translate(tr, al, linear)?;
        let mut out = Vec::with_capacity(n as usize + 1);
        for j in 0..n {
            // Dword j: on the first page unless low + 4j reaches the next.
            let k = tr.u(4 * j);
            let at = e(tr.b.i_add(u, None, low, k))?;
            let page = tr.u(1 << crate::translate::PT_PAGE_SHIFT);
            let first = e(tr.b.u_less_than(b, None, at, page))?;
            let o0 = tr.u64c(4 * j as u64);
            let d0 = e(tr.b.i_add(u64t, None, dev0, o0))?;
            let o1 = tr.u64c(4 * (n - 1 - j) as u64);
            let d1 = e(tr.b.i_sub(u64t, None, dev1, o1))?;
            let dev = e(tr.b.select(u64t, None, first, d0, d1))?;
            let ok_ = e(tr.b.select(b, None, first, ok0, ok1))?;
            let dev = e(tr.b.select(u64t, None, ok_, dev, z))?;
            let dev = checked_address(tr, dev)?;
            let v = read(tr, dev)?;
            out.push(e(tr.b.select(u, None, ok_, v, zero))?);
        }
        out.push(e(tr.b.logical_and(b, None, ok0, ok1))?);
        Ok(out)
    })?;
    let all = v.pop().ok_or("no values")?;
    Ok((v, all))
}

/// `pt_translate`'s parts: the address in guest memory itself (its import), whether the mirror
/// holds the page current and the address there, and whether the table maps it.
#[allow(clippy::type_complexity)]
pub(super) fn pt_lookup(tr: &mut T, a: Word, linear: Option<usize>) -> R<(Word, Option<(Word, Word)>, Word)> {
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let pt = page_table(tr)?;
    let lo_c = tr.u64c(crate::translate::PT_BASE);
    let hi_c = tr.u64c(crate::translate::PT_END);
    let ge = e(tr.b.u_greater_than_equal(b, None, a, lo_c))?;
    let lt = e(tr.b.u_less_than(b, None, a, hi_c))?;
    let inside = e(tr.b.logical_and(b, None, ge, lt))?;
    let rel = e(tr.b.i_sub(u64t, None, a, lo_c))?;
    let z64 = tr.u64c(0);
    let rel = e(tr.b.select(u64t, None, inside, rel, z64))?;
    if tr.spec.pt_linear {
        let base = match linear {
            Some(r) => {
                let lo = tr.addr_info(r, 0)?;
                let hi = tr.addr_info(r, 1)?;
                u64_of(tr, lo, hi)?
            }
            None => pt,
        };
        let dev = e(tr.b.i_add(u64t, None, base, rel))?;
        return Ok((dev, None, inside));
    }
    let sh = tr.u64c(crate::translate::PT_PAGE_SHIFT as u64);
    let three = tr.u64c(3);
    let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
    // (The directory's walk only for addresses outside the span: they are rare, and it is a load
    // and most of a lookup's instructions.)
    let ea = either(
        tr,
        inside,
        &[u64t],
        &mut |tr| {
            let page = e(tr.b.shift_right_logical(u64t, None, rel, sh))?;
            let eoff = e(tr.b.shift_left_logical(u64t, None, page, three))?;
            Ok(vec![e(tr.b.i_add(u64t, None, pt, eoff))?])
        },
        &mut |tr| {
            // The entry in the leaf the directory names (`PT_DIR`), the directory's entry 0
            // (always 0) where there is none.
            let space = tr.u64c(crate::translate::PT_SPACE);
            let far = e(tr.b.u_less_than(b, None, a, space))?;
            let dsh = tr.u64c(crate::translate::PT_DIR_SHIFT as u64);
            let d = e(tr.b.shift_right_logical(u64t, None, a, dsh))?;
            let d = e(tr.b.select(u64t, None, far, d, z64))?;
            let doff = e(tr.b.shift_left_logical(u64t, None, d, three))?;
            let dir = tr.u64c(crate::translate::PT_DIR);
            let da0 = e(tr.b.i_add(u64t, None, pt, dir))?;
            let da = e(tr.b.i_add(u64t, None, da0, doff))?;
            let da = checked_address(tr, da)?;
            let dp = e(tr.b.convert_u_to_ptr(pty, None, da))?;
            let (ma, ops) = aligned(8);
            let leaf = e(tr.b.load(u64t, None, dp, ma, ops))?;
            let has = e(tr.b.i_not_equal(b, None, leaf, z64))?;
            let ap = e(tr.b.shift_right_logical(u64t, None, a, sh))?;
            let lm = tr.u64c((1u64 << (crate::translate::PT_DIR_SHIFT - crate::translate::PT_PAGE_SHIFT)) - 1);
            let li = e(tr.b.bitwise_and(u64t, None, ap, lm))?;
            let loff = e(tr.b.shift_left_logical(u64t, None, li, three))?;
            let la = e(tr.b.i_add(u64t, None, leaf, loff))?;
            Ok(vec![e(tr.b.select(u64t, None, has, la, da0))?])
        },
    )?[0];
    let ea = checked_address(tr, ea)?;
    let ep = e(tr.b.convert_u_to_ptr(pty, None, ea))?;
    let (ma, ops) = aligned(8);
    let entry = e(tr.b.load(u64t, None, ep, ma, ops))?;
    let mapped = e(tr.b.i_not_equal(b, None, entry, z64))?;
    let m = tr.u64c((1u64 << crate::translate::PT_PAGE_SHIFT) - 1);
    let low = e(tr.b.bitwise_and(u64t, None, a, m))?;
    let one = tr.u64c(crate::translate::PT_IN_MIRROR);
    let flag = e(tr.b.bitwise_and(u64t, None, entry, one))?;
    let flagged = e(tr.b.i_not_equal(b, None, flag, z64))?;
    // (Regions and the mirror are the span's: entries outside it carry no flags.)
    let reported = e(tr.b.logical_and(b, None, inside, mapped))?;
    report_region(tr, pt, entry, rel, reported)?;
    let address = tr.u64c(!crate::translate::PT_FLAGS);
    let page_at = e(tr.b.bitwise_and(u64t, None, entry, address))?;
    let home = e(tr.b.i_add(u64t, None, page_at, low))?;
    let base = match tr.mirror_addr {
        Some(x) => x,
        None => load_mirror_address(tr, pt)?,
    };
    let there = e(tr.b.i_add(u64t, None, base, rel))?;
    Ok((home, Some((flagged, there)), mapped))
}

/// Device address `a` for a load, in long programs (`T::fresh_header`) of a driver whose device
/// addresses all have their upper 17 bits set ([`crate::translate::set_high_addresses`]): the zero
/// page's when `a` has not. RADV (Mesa 26.2.4) overwrites registers that still hold part of an
/// address in some of them, and the load would lose the device.
pub(in crate::translate) fn checked_address(tr: &mut T, a: Word) -> R<Word> {
    if !tr.fresh_header || !crate::translate::high_addresses() {
        return Ok(a);
    }
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let sh = tr.u64c(47);
    let top = e(tr.b.shift_right_logical(u64t, None, a, sh))?;
    let set = tr.u64c(0x1FFFF);
    let good = e(tr.b.i_equal(b, None, top, set))?;
    let z = zero_page(tr)?;
    e(tr.b.select(u64t, None, good, a, z))
}

/// Tells the runtime that programs read the region of the byte `rel` into the table's span, where
/// its `entry` (mapped: `ok_`) says it does not know ([`crate::translate::PT_KNOWN`]).
pub(super) fn report_region(tr: &mut T, pt: Word, entry: Word, rel: Word, ok_: Word) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let z64 = tr.u64c(0);
    let known = tr.u64c(crate::translate::PT_KNOWN);
    let known = e(tr.b.bitwise_and(u64t, None, entry, known))?;
    let unknown = e(tr.b.i_equal(b, None, known, z64))?;
    let news = e(tr.b.logical_and(b, None, unknown, ok_))?;
    tr.guarded(news, &mut |tr| {
        let off = tr.u64c(crate::translate::PT_FEEDBACK);
        let at = e(tr.b.i_add(u64t, None, pt, off))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let p = e(tr.b.convert_u_to_ptr(p64, None, at))?;
        let (ma, ops) = aligned(8);
        let words = e(tr.b.load(u64t, None, p, ma, ops))?;
        let sh = tr.u64c(crate::translate::PT_REGION_SHIFT as u64);
        let region = e(tr.b.shift_right_logical(u64t, None, rel, sh))?;
        let two = tr.u64c(2);
        let k = e(tr.b.shift_left_logical(u64t, None, region, two))?;
        let first = tr.u64c(crate::translate::PT_REGIONS);
        let k = e(tr.b.i_add(u64t, None, k, first))?;
        let a = e(tr.b.i_add(u64t, None, words, k))?;
        let pu = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let p = e(tr.b.convert_u_to_ptr(pu, None, a))?;
        let one = tr.u(1);
        let (ma, ops) = aligned(4);
        ok(tr.b.store(p, one, ma, ops))
    })
}

/// `addr_ref` for a GPU-resolved resource (`Spec::gpu_res`): byte `off` of
/// the V#'s range at guest address base + off, through the page table.
pub(super) fn rt_ref(tr: &mut T, v: crate::translate::RtVsharp, off: Word, ty: Word, bytes: u32) -> R<(Word, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let nb = tr.u(bytes);
    let fits = e(tr.b.u_greater_than_equal(b, None, v.range, nb))?;
    let lim = e(tr.b.i_sub(u, None, v.range, nb))?;
    let le = e(tr.b.u_less_than_equal(b, None, off, lim))?;
    let inr = e(tr.b.logical_and(b, None, fits, le))?;
    let o = e(tr.b.u_convert(u64t, None, off))?;
    let ga = e(tr.b.i_add(u64t, None, v.base, o))?;
    // (A V# only in the program's registers has no binding, so no address entry either: the
    // header's address, as for scalar loads.)
    let entry = (!tr.plan.resources[v.r].runtime).then_some(v.r);
    let (dev, mapped) = pt_translate(tr, ga, entry)?;
    let inr = e(tr.b.logical_and(b, None, inr, mapped))?;
    let z = zero_page(tr)?;
    let a = e(tr.b.select(u64t, None, inr, dev, z))?;
    let a = checked_address(tr, a)?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
    let p = e(tr.b.convert_u_to_ptr(pt, None, a))?;
    Ok((p, inr))
}

/// A GPU-resolved resource's V# from the four SGPRs at `sr` (`Spec::gpu_res`).
pub(super) fn rt_vsharp(tr: &mut T, r: usize, sr: u32) -> R<crate::translate::RtVsharp> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let w0 = tr.sreg(sr)?;
    let w1 = tr.sreg(sr + 1)?;
    let w2 = tr.sreg(sr + 2)?;
    let w3 = tr.sreg(sr + 3)?;
    let m16 = tr.u(0xFFFF);
    let hi = e(tr.b.bitwise_and(u, None, w1, m16))?;
    // Aligned down to 16 bytes (vector accesses check their alignment
    // against the offset, as for the CPU path's placements).
    let k15 = tr.u(15);
    let bias = e(tr.b.bitwise_and(u, None, w0, k15))?;
    let nk15 = tr.u(!15);
    let lo_al = e(tr.b.bitwise_and(u, None, w0, nk15))?;
    let base = u64_of(tr, lo_al, hi)?;
    let sixteen = tr.u(16);
    let st = e(tr.b.shift_right_logical(u, None, w1, sixteen))?;
    let m14 = tr.u(0x3FFF);
    let stride = e(tr.b.bitwise_and(u, None, st, m14))?;
    // OOB_SELECT (word 3 bits 28-29): 2 checks nothing.
    let k28 = tr.u(28);
    let os = e(tr.b.shift_right_logical(u, None, w3, k28))?;
    let three = tr.u(3);
    let os = e(tr.b.bitwise_and(u, None, os, three))?;
    let two = tr.u(2);
    let one = tr.u(1);
    let unchecked = e(tr.b.i_equal(b, None, os, two))?;
    let z = tr.u(0);
    let structured = e(tr.b.i_not_equal(b, None, stride, z))?;
    let idx_checked = e(tr.b.u_less_than_equal(b, None, os, one))?;
    let idx_checked = e(tr.b.logical_and(b, None, idx_checked, structured))?;
    let all = tr.u(u32::MAX);
    let limit = e(tr.b.select(u, None, idx_checked, w2, all))?;
    let bytes = e(tr.b.i_mul(u, None, w2, stride))?;
    let extent = e(tr.b.select(u, None, structured, bytes, w2))?;
    let extent = e(tr.b.i_add(u, None, extent, bias))?;
    let range = e(tr.b.select(u, None, unchecked, all, extent))?;
    Ok(crate::translate::RtVsharp { r, base, bias, stride, limit, range })
}

/// GPU-resolved chains: counts a read through a page the table does not
/// map when `miss` holds (the table's feedback words: count, the guest
/// address). Call at an instruction's top level (it opens a block).
/// Nothing under `Spec::pt_linear`: the header's address is the mirror's
/// there, and the u64 at its feedback offset is guest data (a command
/// chunk's first words, used as an atomic's address, lost the device on
/// 2026-11-18); reads outside the span read zeros, uncounted.
pub(in crate::translate) fn report_miss(tr: &mut T, miss: Word, guest: Word) -> R<()> {
    if tr.spec.pt_linear {
        return Ok(());
    }
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let pt = page_table(tr)?;
    tr.guarded(miss, &mut |tr| {
        let off = tr.u64c(crate::translate::PT_FEEDBACK);
        let fa = e(tr.b.i_add(u64t, None, pt, off))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let fp = e(tr.b.convert_u_to_ptr(p64, None, fa))?;
        let (ma, ops) = aligned(8);
        let fb = e(tr.b.load(u64t, None, fp, ma, ops))?;
        let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let cp = e(tr.b.convert_u_to_ptr(p32, None, fb))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let one = tr.u(1);
        e(tr.b.atomic_i_add(u, None, cp, scope, sem, one))?;
        let eight = tr.u64c(8);
        let la = e(tr.b.i_add(u64t, None, fb, eight))?;
        let lp = e(tr.b.convert_u_to_ptr(p64, None, la))?;
        let (ma, ops) = aligned(8);
        ok(tr.b.store(lp, guest, ma, ops))
    })
}

/// A GPU-resolved resource's first byte through the page table: a read of
/// its range would miss when the table does not map the page (counted).
pub(super) fn check_rt_base(tr: &mut T, v: crate::translate::RtVsharp) -> R<()> {
    // (Read from the mirror: no table entry to miss, `Spec::pt_linear`.)
    if tr.spec.pt_linear {
        return Ok(());
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (_, mapped) = pt_translate(tr, v.base, None)?;
    let z = tr.u(0);
    let some = e(tr.b.u_greater_than(b, None, v.range, z))?;
    let not_mapped = e(tr.b.logical_not(b, None, mapped))?;
    let miss = e(tr.b.logical_and(b, None, some, not_mapped))?;
    let _ = u;
    report_miss(tr, miss, v.base)
}

/// Whether resource `r` is GPU-resolved (`Spec::gpu_res`)
/// or has its V# only in the program's registers (`Resource::runtime`).
pub(super) fn gpu_resolved(tr: &T, r: usize) -> bool {
    r < 64 && tr.spec.gpu_res & (1u64 << r) != 0 || tr.plan.resources[r].runtime
}

/// A GPU-resolved s_load (`Spec::gpu_loads`): `n` dwords from the address
/// its base SGPRs hold (plus its offsets) through the guest page table;
/// dwords on pages the table does not map read 0. A load spans at most two
/// pages.
pub(super) fn gpu_smem(tr: &mut T, ins: &Inst, d: u32, n: u32) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let sb = ins.smem_sbase() as u32;
    let lo = tr.sreg(sb)?;
    let hi = tr.sreg(sb + 1)?;
    let m16 = tr.u(0xFFFF);
    let hi = e(tr.b.bitwise_and(u, None, hi, m16))?;
    let base = u64_of(tr, lo, hi)?;
    let act = tr.bool_c(true);
    let found = run_dwords(tr, ins.pc, n, act, &mut |tr, min| {
        let k = tr.u64c(min as i64 as u64);
        e(tr.b.i_add(u64t, None, base, k))
    })?;
    if let Some(vals) = found {
        for (j, v) in vals.into_iter().enumerate() {
            tr.set_sreg(d + j as u32, v)?;
        }
        return Ok(());
    }
    let off = tr.u64c(ins.smem_offset() as i64 as u64);
    let mut a = e(tr.b.i_add(u64t, None, base, off))?;
    if ins.smem_soffset() != crate::OP_NULL {
        let so = tr.operand(ins, ins.smem_soffset())?;
        let so = e(tr.b.u_convert(u64t, None, so))?;
        a = e(tr.b.i_add(u64t, None, a, so))?;
    }
    let am = tr.u64c(!3u64);
    let a = e(tr.b.bitwise_and(u64t, None, a, am))?;
    let (vals, all) = guest_dwords(tr, a, n, None)?;
    let miss = e(tr.b.logical_not(b, None, all))?;
    report_miss(tr, miss, a)?;
    for (j, v) in vals.into_iter().enumerate() {
        tr.set_sreg(d + j as u32, v)?;
    }
    Ok(())
}

/// An s_buffer_load through a V# only known when the program runs (`Output::guest_reads`): the
/// V#'s base, stride and record count from its SGPRs, `n` dwords at the instruction's offsets
/// through the guest page table; dwords past the V#'s range (records, times the stride when it
/// has one) and on pages the table does not map read 0.
pub(super) fn gpu_sbuf(tr: &mut T, ins: &Inst, d: u32, n: u32) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let sb = ins.smem_sbase() as u32;
    let w0 = tr.sreg(sb)?;
    let w1 = tr.sreg(sb + 1)?;
    let w2 = tr.sreg(sb + 2)?;
    let m16 = tr.u(0xFFFF);
    let hi = e(tr.b.bitwise_and(u, None, w1, m16))?;
    let base = u64_of(tr, w0, hi)?;
    let k16 = tr.u(16);
    let stride = e(tr.b.shift_right_logical(u, None, w1, k16))?;
    let m14 = tr.u(0x3FFF);
    let stride = e(tr.b.bitwise_and(u, None, stride, m14))?;
    let zero = tr.u(0);
    let strided = e(tr.b.i_not_equal(b, None, stride, zero))?;
    let rs = e(tr.b.u_convert(u64t, None, stride))?;
    let rn = e(tr.b.u_convert(u64t, None, w2))?;
    let rbytes = e(tr.b.i_mul(u64t, None, rs, rn))?;
    let limit = e(tr.b.select(u64t, None, strided, rbytes, rn))?;
    let mut off = tr.u(ins.smem_offset() as u32);
    if ins.smem_soffset() != crate::OP_NULL {
        let so = tr.operand(ins, ins.smem_soffset())?;
        off = e(tr.b.i_add(u, None, off, so))?;
    }
    let km = tr.u(!3);
    let off = e(tr.b.bitwise_and(u, None, off, km))?;
    let o64 = e(tr.b.u_convert(u64t, None, off))?;
    let a = e(tr.b.i_add(u64t, None, base, o64))?;
    let am = tr.u64c(!3);
    let a = e(tr.b.bitwise_and(u64t, None, a, am))?;
    let (vals, _) = guest_dwords(tr, a, n, None)?;
    for (j, v) in vals.into_iter().enumerate() {
        let past = tr.u64c(4 * (j as u64 + 1));
        let end = e(tr.b.i_add(u64t, None, o64, past))?;
        let inr = e(tr.b.u_less_than_equal(b, None, end, limit))?;
        let v = e(tr.b.select(u, None, inr, v, zero))?;
        tr.set_sreg(d + j as u32, v)?;
    }
    Ok(())
}

/// Loads the address-mode resources' addresses and ranges and the zero
/// page's address (`T::addr_vals`); call in the entry block, after the SGPR
/// data's base is known.
pub fn preload_addresses(tr: &mut T) -> R<()> {
    let mut rs: Vec<usize> = tr.buffer_res.values().copied().collect();
    rs.sort_unstable();
    for r in rs.into_iter().filter(|&r| !tr.plan.resources[r].runtime).collect::<Vec<_>>() {
        let lo = tr.addr_info(r, 0)?;
        let hi = tr.addr_info(r, 1)?;
        let range = tr.addr_info(r, 2)?;
        let base = u64_of(tr, lo, hi)?;
        tr.addr_vals.insert(r, (base, range));
    }
    let zlo = tr.addr_header(0)?;
    let zhi = tr.addr_header(1)?;
    tr.zero_addr = Some(u64_of(tr, zlo, zhi)?);
    if tr.spec.gpu_loads != 0 || tr.spec.gpu_res != 0 {
        let lo = tr.addr_header(2)?;
        let hi = tr.addr_header(3)?;
        let pt = u64_of(tr, lo, hi)?;
        tr.pt_addr = Some(pt);
        if !tr.spec.pt_linear {
            tr.mirror_addr = Some(load_mirror_address(tr, pt)?);
        }
    }
    Ok(())
}
