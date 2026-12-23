//! Guest addresses on the GPU: the page table, the mirror, and accesses looked up through them.

use super::*;

/// The guest page table's device address ([`crate::translate::PT_BASE`]).
pub(in crate::translate) fn page_table(tr: &mut T) -> R<Word> {
    if let Some(a) = crate::translate::fixed_addresses().filter(|_| !tr.spec.pt_linear) {
        return Ok(tr.u64c(a.table));
    }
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
    if let Some(a) = crate::translate::fixed_addresses() {
        return Ok(tr.u64c(a.mirror));
    }
    let u64t = tr.t.u64;
    let off = tr.u64c(crate::translate::PT_MIRROR);
    let a = e(tr.b.i_add(u64t, None, pt, off))?;
    let a = checked_address(tr, a)?;
    let p = tr.read_ptr(u64t, a)?;
    let (ma, ops) = aligned(8);
    e(tr.b.load(u64t, None, p, ma, ops))
}

/// The zero page's device address (loaded once in the entry block).
pub(in crate::translate) fn zero_page(tr: &mut T) -> R<Word> {
    if let Some(a) = crate::translate::fixed_addresses() {
        return Ok(tr.u64c(a.zero));
    }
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
pub(in crate::translate) fn pt_translate(tr: &mut T, a: Word, linear: Option<usize>) -> R<(Word, Word)> {
    let (home, mirrored, ok_) = pt_lookup(tr, a, linear)?;
    let dev = match mirrored {
        Some((flag, m)) => e(tr.b.select(tr.t.u64, None, flag, m, home))?,
        None => home,
    };
    Ok((dev, ok_))
}

/// The values `f` gives where `cond` holds, else those `g` gives (of the types `tys`), each computed
/// in a block of its own.
pub(in crate::translate) fn either(tr: &mut T, cond: Word, tys: &[Word], f: &mut dyn FnMut(&mut T) -> R<Vec<Word>>, g: &mut dyn FnMut(&mut T) -> R<Vec<Word>>) -> R<Vec<Word>> {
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
    let read = |tr: &mut T, dev: Word| -> R<Word> {
        let p = tr.guest_access_ptr(u, dev)?;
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
///
/// Nearly every lookup is of an address in the table's span whose region the runtime knows is
/// read ([`crate::translate::PT_KNOWN`]): that way is one load and one branch not taken, its
/// place in the table worked out in 32 bits (which a driver adds to the table's address in the
/// load itself). All else is behind the branch ([`rare_entry`]).
#[allow(clippy::type_complexity)]
pub(super) fn pt_lookup(tr: &mut T, a: Word, linear: Option<usize>) -> R<(Word, Option<(Word, Word)>, Word)> {
    use crate::translate::{PT_BASE, PT_DIR, PT_END, PT_FLAGS, PT_IN_MIRROR, PT_KNOWN, PT_PAGE_SHIFT};
    const { assert!(PT_DIR <= u32::MAX as u64) };
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    if let Some(d) = tr.one_piece {
        let (dev, yes) = (e(tr.b.i_add(u64t, None, a, d))?, tr.bool_c(true));
        return Ok((dev, None, yes));
    }
    let pt = page_table(tr)?;
    let first = tr.u64c(PT_BASE);
    let rel = e(tr.b.i_sub(u64t, None, a, first))?;
    let span = tr.u64c(PT_END - PT_BASE);
    let inside = e(tr.b.u_less_than(b, None, rel, span))?;
    let z64 = tr.u64c(0);
    if tr.spec.pt_linear {
        let rel = e(tr.b.select(u64t, None, inside, rel, z64))?;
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
    // (Outside the span: the directory's entry 0, always 0.)
    let sh = tr.u64c(PT_PAGE_SHIFT as u64);
    let page = e(tr.b.shift_right_logical(u64t, None, rel, sh))?;
    let page = e(tr.b.u_convert(u, None, page))?;
    let three = tr.u(3);
    let at = e(tr.b.shift_left_logical(u, None, page, three))?;
    // (With `direct` its block's entry of the directory, so that the leaf is the next load.)
    let direct = crate::translate::bvh::walk_paths(tr) & 2 != 0;
    let none = if direct { directory_entry(tr, a)? } else { tr.u(PT_DIR as u32) };
    let at = e(tr.b.select(u, None, inside, at, none))?;
    let at = e(tr.b.u_convert(u64t, None, at))?;
    let ea = e(tr.b.i_add(u64t, None, pt, at))?;
    let n = if tr.next_page.is_some() { 2 } else { 1 };
    let first = load_entries(tr, ea, n)?;
    let found = first[0];
    let known = tr.u64c(PT_KNOWN);
    let known = e(tr.b.bitwise_and(u64t, None, found, known))?;
    let rare = e(tr.b.i_equal(b, None, known, z64))?;
    let entries = either(tr, rare, &vec![u64t; n], &mut |tr| rare_entry(tr, pt, a, rel, inside, &first, direct), &mut |_| Ok(first.clone()))?;
    let entry = entries[0];
    if let Some(&next) = entries.get(1) {
        tr.next_page = Some(follows(tr, entry, next)?);
    }
    let mapped = e(tr.b.i_not_equal(b, None, entry, z64))?;
    let m = tr.u64c((1u64 << PT_PAGE_SHIFT) - 1);
    let low = e(tr.b.bitwise_and(u64t, None, a, m))?;
    let address = tr.u64c(!PT_FLAGS);
    let page_at = e(tr.b.bitwise_and(u64t, None, entry, address))?;
    let home = e(tr.b.i_add(u64t, None, page_at, low))?;
    // (No page is ever in the mirror: its own address alone.)
    if !crate::translate::mirror_pages() {
        return Ok((home, None, mapped));
    }
    // (The mirror is the span's: entries outside it carry no flags.)
    let one = tr.u64c(PT_IN_MIRROR);
    let flag = e(tr.b.bitwise_and(u64t, None, entry, one))?;
    let flagged = e(tr.b.i_not_equal(b, None, flag, z64))?;
    let base = match tr.mirror_addr {
        Some(x) => x,
        None => load_mirror_address(tr, pt)?,
    };
    let there = e(tr.b.i_add(u64t, None, base, rel))?;
    Ok((home, Some((flagged, there)), mapped))
}

/// The offset in the table of the directory's entry for guest address `a`'s block (entry 0 past the
/// directory's end).
fn directory_entry(tr: &mut T, a: Word) -> R<Word> {
    use crate::translate::{PT_DIR, PT_DIR_SHIFT, PT_SPACE};
    const { assert!(PT_DIR + (PT_SPACE >> PT_DIR_SHIFT) * 8 <= u32::MAX as u64) };
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let sh = tr.u64c(PT_DIR_SHIFT as u64);
    let d = e(tr.b.shift_right_logical(u64t, None, a, sh))?;
    let blocks = tr.u64c(PT_SPACE >> PT_DIR_SHIFT);
    let there = e(tr.b.u_less_than(b, None, d, blocks))?;
    let d = e(tr.b.u_convert(u, None, d))?;
    let z = tr.u(0);
    let d = e(tr.b.select(u, None, there, d, z))?;
    let three = tr.u(3);
    let d = e(tr.b.shift_left_logical(u, None, d, three))?;
    let dir = tr.u(PT_DIR as u32);
    e(tr.b.i_add(u, None, d, dir))
}

/// [`pt_translate`] for a guest address whose use may run on into the next page: also whether the
/// GPU finds that page mapped and right behind this one. One load gives both pages' entries. (Not
/// so for the last page of a block outside the span, whose neighbour's entry lies in another leaf:
/// told as apart.)
pub(in crate::translate) fn pt_translate_on(tr: &mut T, a: Word) -> R<(Word, Word, Word)> {
    let yes = tr.bool_c(true);
    tr.next_page = Some(yes);
    let r = pt_translate(tr, a, None);
    let on = tr.next_page.take().unwrap_or(yes);
    r.map(|(dev, mapped)| (dev, mapped, on))
}

/// Whether the page of table entry `next` is mapped and lies behind that of `entry` for the GPU:
/// both in the mirror, or neither and their memory adjoining.
fn follows(tr: &mut T, entry: Word, next: Word) -> R<Word> {
    use crate::translate::{PT_FLAGS, PT_IN_MIRROR, PT_PAGE_SHIFT};
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let (z64, mirror, address, page) = (tr.u64c(0), tr.u64c(PT_IN_MIRROR), tr.u64c(!PT_FLAGS), tr.u64c(1 << PT_PAGE_SHIFT));
    let both = e(tr.b.bitwise_and(u64t, None, entry, next))?;
    let both = e(tr.b.bitwise_and(u64t, None, both, mirror))?;
    let both = e(tr.b.i_not_equal(b, None, both, z64))?;
    let any = e(tr.b.bitwise_or(u64t, None, entry, next))?;
    let any = e(tr.b.bitwise_and(u64t, None, any, mirror))?;
    let none = e(tr.b.i_equal(b, None, any, z64))?;
    let home = e(tr.b.bitwise_and(u64t, None, entry, address))?;
    let want = e(tr.b.i_add(u64t, None, home, page))?;
    let home = e(tr.b.bitwise_and(u64t, None, next, address))?;
    let adjoins = e(tr.b.i_equal(b, None, home, want))?;
    let apart = e(tr.b.logical_and(b, None, none, adjoins))?;
    e(tr.b.logical_or(b, None, both, apart))
}

/// The table's entry at device address `at`.
fn load_entry(tr: &mut T, at: Word) -> R<Word> {
    Ok(load_entries(tr, at, 1)?[0])
}

/// The table's `n` (1 or 2) entries from device address `at` on.
fn load_entries(tr: &mut T, at: Word, n: usize) -> R<Vec<Word>> {
    let u64t = tr.t.u64;
    let ty = if n == 1 { u64t } else { tr.b.type_vector(u64t, 2) };
    let at = checked_address(tr, at)?;
    let p = tr.read_ptr(ty, at)?;
    let (ma, ops) = aligned(8);
    let x = e(tr.b.load(ty, None, p, ma, ops))?;
    if n == 1 {
        return Ok(vec![x]);
    }
    (0..2).map(|k| e(tr.b.composite_extract(u64t, None, x, [k]))).collect()
}

/// The entry of guest address `a` where the table's own, `found`, does not say its region is
/// known: in the span (`inside`) that entry all the same, its region reported; outside it the one
/// in the leaf the directory names (`PT_DIR`), or the directory's entry 0 (always 0). `direct`: there
/// `found` is the directory's entry already. `first`: `found`, and with it the next page's entry
/// where that is asked for ([`pt_translate_on`]; as many are returned: 0 for the second where the
/// next page's lies in another leaf).
#[allow(clippy::too_many_arguments)]
fn rare_entry(tr: &mut T, pt: Word, a: Word, rel: Word, inside: Word, first: &[Word], direct: bool) -> R<Vec<Word>> {
    use crate::translate::{PT_BLOCK_READ, PT_DIR, PT_DIR_SHIFT, PT_PAGE_SHIFT, PT_SPACE};
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let z64 = tr.u64c(0);
    let found = first[0];
    let v = either(
        tr,
        inside,
        &vec![u64t; first.len()],
        &mut |tr| {
            let mapped = e(tr.b.i_not_equal(b, None, found, z64))?;
            report_region(tr, pt, rel, mapped)?;
            Ok(first.to_vec())
        },
        &mut |tr| {
            let three = tr.u64c(3);
            let dir = tr.u64c(PT_DIR);
            let da0 = e(tr.b.i_add(u64t, None, pt, dir))?;
            let dir_entry = if direct {
                found
            } else {
                let space = tr.u64c(PT_SPACE);
                let far = e(tr.b.u_less_than(b, None, a, space))?;
                let dsh = tr.u64c(PT_DIR_SHIFT as u64);
                let d = e(tr.b.shift_right_logical(u64t, None, a, dsh))?;
                let d = e(tr.b.select(u64t, None, far, d, z64))?;
                let doff = e(tr.b.shift_left_logical(u64t, None, d, three))?;
                let da = e(tr.b.i_add(u64t, None, da0, doff))?;
                load_entry(tr, da)?
            };
            // (Its flag off: the leaf's address.)
            let flag = tr.u64c(PT_BLOCK_READ);
            let not_flag = tr.u64c(!PT_BLOCK_READ);
            let reported = e(tr.b.bitwise_and(u64t, None, dir_entry, flag))?;
            let unreported = e(tr.b.i_equal(b, None, reported, z64))?;
            let leaf = e(tr.b.bitwise_and(u64t, None, dir_entry, not_flag))?;
            let has = e(tr.b.i_not_equal(b, None, leaf, z64))?;
            let sh = tr.u64c(PT_PAGE_SHIFT as u64);
            let ap = e(tr.b.shift_right_logical(u64t, None, a, sh))?;
            let lm = tr.u64c((1u64 << (PT_DIR_SHIFT - PT_PAGE_SHIFT)) - 1);
            let li = e(tr.b.bitwise_and(u64t, None, ap, lm))?;
            let loff = e(tr.b.shift_left_logical(u64t, None, li, three))?;
            let la = e(tr.b.i_add(u64t, None, leaf, loff))?;
            let la = e(tr.b.select(u64t, None, has, la, da0))?;
            let mut v = load_entries(tr, la, first.len())?;
            let mapped = e(tr.b.i_not_equal(b, None, v[0], z64))?;
            let news = e(tr.b.logical_and(b, None, has, unreported))?;
            let news = e(tr.b.logical_and(b, None, news, mapped))?;
            report_block(tr, pt, a, news)?;
            if let Some(next) = v.get_mut(1) {
                let last = e(tr.b.i_equal(b, None, li, lm))?;
                *next = e(tr.b.select(u64t, None, last, z64, *next))?;
            }
            Ok(v)
        },
    )?;
    Ok(v)
}

/// Device address `a` for a load, in long programs (`T::fresh_header`) of a driver whose device
/// addresses all have their upper 17 bits set ([`crate::translate::set_high_addresses`]): the zero
/// page's when `a` has not. RADV (Mesa 26.2.4) overwrites registers that still hold part of an
/// address in some of them, and the load would lose the device.
pub(in crate::translate) fn checked_address(tr: &mut T, a: Word) -> R<Word> {
    if !tr.check_addresses || !crate::translate::high_addresses() {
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

/// Tells the runtime that programs read the 2 MiB block of guest address `a`, outside the table's
/// span, where `news` (its page's entry is mapped and its directory entry lacks
/// [`crate::translate::PT_BLOCK_READ`]): the block's number into its slot of
/// [`crate::translate::PT_BLOCK_READS`].
fn report_block(tr: &mut T, pt: Word, a: Word, news: Word) -> R<()> {
    use crate::translate::{PT_BLOCK_READS, PT_BLOCK_SLOTS, PT_DIR_SHIFT, PT_FEEDBACK};
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    tr.guarded(news, &mut |tr| {
        let off = tr.u64c(PT_FEEDBACK);
        let at = e(tr.b.i_add(u64t, None, pt, off))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let p = e(tr.b.convert_u_to_ptr(p64, None, at))?;
        let (ma, ops) = aligned(8);
        let words = e(tr.b.load(u64t, None, p, ma, ops))?;
        let sh = tr.u64c(PT_DIR_SHIFT as u64);
        let block = e(tr.b.shift_right_logical(u64t, None, a, sh))?;
        let block = e(tr.b.u_convert(u, None, block))?;
        let m = tr.u(PT_BLOCK_SLOTS as u32 - 1);
        let slot = e(tr.b.bitwise_and(u, None, block, m))?;
        let two = tr.u(2);
        let k = e(tr.b.shift_left_logical(u, None, slot, two))?;
        let k = e(tr.b.u_convert(u64t, None, k))?;
        let first = tr.u64c(PT_BLOCK_READS);
        let k = e(tr.b.i_add(u64t, None, k, first))?;
        let at = e(tr.b.i_add(u64t, None, words, k))?;
        let pu = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let p = e(tr.b.convert_u_to_ptr(pu, None, at))?;
        let (ma, ops) = aligned(4);
        ok(tr.b.store(p, block, ma, ops))
    })
}

/// Tells the runtime that programs read the region of the byte `rel` into the table's span, where
/// `news` (its entry is mapped and does not say so: [`crate::translate::PT_KNOWN`]).
fn report_region(tr: &mut T, pt: Word, rel: Word, news: Word) -> R<()> {
    let (u, u64t) = (tr.t.u32, tr.t.u64);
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
    // (A load of a run, `buf_span`: from the run's pages, where the table maps nothing the zero
    // page; an access the run does not hold, which there should not be, reads as out of range.)
    if let Some((s, off0, len)) = tr.rt_span.filter(|x| bytes <= x.2) {
        let rel = e(tr.b.i_sub(u, None, off, off0))?;
        let last = tr.u(len - bytes);
        let held = e(tr.b.u_less_than_equal(b, None, rel, last))?;
        // (Not a load whose offset wrapped around 4 GiB past the run's first: the run's pages
        // lie 4 GiB above what it means. It reads as out of range, which is not what a load by
        // itself gives: `DS_BUF_RUNS` stays an experiment until such a load looks its own page up.)
        let after = e(tr.b.u_greater_than_equal(b, None, off, off0))?;
        let held = e(tr.b.logical_and(b, None, held, after))?;
        let inr = e(tr.b.logical_and(b, None, inr, held))?;
        let dev = span_byte(tr, s, rel)?;
        let z = zero_page(tr)?;
        let a = e(tr.b.select(u64t, None, inr, dev, z))?;
        let a = checked_address(tr, a)?;
        let p = tr.guest_access_ptr(ty, a)?;
        return Ok((p, inr));
    }
    let o = e(tr.b.u_convert(u64t, None, off))?;
    let ga = e(tr.b.i_add(u64t, None, v.base, o))?;
    // (A V# only in the program's registers has no binding, so no address entry either: the
    // header's address, as for scalar loads.)
    let entry = (!tr.plan.resources[v.r].runtime).then_some(v.r);
    let (dev, mapped) = pt_translate(tr, ga, entry)?;
    // (In the range, on a page the table does not map: kept for `buffer_access` to report.)
    if let Some(var) = tr.rt_missed {
        let nm = e(tr.b.logical_not(b, None, mapped))?;
        let m = e(tr.b.logical_and(b, None, inr, nm))?;
        let old = e(tr.b.load(u64t, None, var, None, []))?;
        let nv = e(tr.b.select(u64t, None, m, ga, old))?;
        ok(tr.b.store(var, nv, None, []))?;
    }
    let inr = e(tr.b.logical_and(b, None, inr, mapped))?;
    let z = zero_page(tr)?;
    let a = e(tr.b.select(u64t, None, inr, dev, z))?;
    let a = checked_address(tr, a)?;
    let p = tr.guest_access_ptr(ty, a)?;
    Ok((p, inr))
}

/// A GPU-resolved resource's V# from the four SGPRs at `sr` (`Spec::gpu_res`).
pub(super) fn rt_vsharp(tr: &mut T, r: usize, sr: u32) -> R<crate::translate::RtVsharp> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let snapshot = !tr.spec.addresses && tr.spec.gpu_res.checked_shr(r as u32).unwrap_or(0) & 1 != 0;
    let mut word = |k| if snapshot { tr.addr_info(r, k) } else { tr.sreg(sr + k) };
    let (w0, w1, w2, w3) = (word(0)?, word(1)?, word(2)?, word(3)?);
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
    // (Not past 4 GiB: a V# over all of it, `address_windows`, keeps its range.)
    let sum = e(tr.b.i_add(u, None, extent, bias))?;
    let wrapped = e(tr.b.u_less_than(b, None, sum, extent))?;
    let extent = e(tr.b.select(u, None, wrapped, all, sum))?;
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
        ok(tr.b.store(lp, guest, ma, ops))?;
        // Also in its block's slot (`PT_MISSES`).
        let sh = tr.u64c(crate::translate::PT_MISS_SHIFT as u64);
        let k = e(tr.b.shift_right_logical(u64t, None, guest, sh))?;
        let m = tr.u64c(crate::translate::PT_MISS_SLOTS - 1);
        let k = e(tr.b.bitwise_and(u64t, None, k, m))?;
        let three = tr.u64c(3);
        let k = e(tr.b.shift_left_logical(u64t, None, k, three))?;
        let first = tr.u64c(crate::translate::PT_MISSES);
        let k = e(tr.b.i_add(u64t, None, k, first))?;
        let sa = e(tr.b.i_add(u64t, None, fb, k))?;
        let sp = e(tr.b.convert_u_to_ptr(p64, None, sa))?;
        let (ma, ops) = aligned(8);
        ok(tr.b.store(sp, guest, ma, ops))?;
        // Its region's miss word (`PT_MISS_REGIONS`), inside the table's span.
        let b = tr.t.bool_;
        let (lo, hi) = (tr.u64c(crate::translate::PT_BASE), tr.u64c(crate::translate::PT_END));
        let ge = e(tr.b.u_greater_than_equal(b, None, guest, lo))?;
        let lt = e(tr.b.u_less_than(b, None, guest, hi))?;
        let inside = e(tr.b.logical_and(b, None, ge, lt))?;
        tr.guarded(inside, &mut |tr| {
            let rel = e(tr.b.i_sub(u64t, None, guest, lo))?;
            let sh = tr.u64c(crate::translate::PT_REGION_SHIFT as u64);
            let region = e(tr.b.shift_right_logical(u64t, None, rel, sh))?;
            let two = tr.u64c(2);
            let k = e(tr.b.shift_left_logical(u64t, None, region, two))?;
            let first = tr.u64c(crate::translate::PT_MISS_REGIONS);
            let k = e(tr.b.i_add(u64t, None, k, first))?;
            let a = e(tr.b.i_add(u64t, None, fb, k))?;
            let pu = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
            let p = e(tr.b.convert_u_to_ptr(pu, None, a))?;
            let one = tr.u(1);
            let (ma, ops) = aligned(4);
            ok(tr.b.store(p, one, ma, ops))
        })?;
        // A read below `PT_NULL_BELOW` (through a pointer that read 0), `DS_TRACE_PT_NULL=1`: the
        // first since the runtime freed the record writes which program, where, and the address,
        // then marks it ready.
        if !crate::translate::null_reads_traced() {
            return Ok(());
        }
        let below = tr.u64c(crate::translate::PT_NULL_BELOW);
        let null = e(tr.b.u_less_than(b, None, guest, below))?;
        tr.guarded(null, &mut |tr| {
            let off = tr.u64c(crate::translate::PT_NULL_READ);
            let ca = e(tr.b.i_add(u64t, None, fb, off))?;
            let pu = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
            let cp = e(tr.b.convert_u_to_ptr(pu, None, ca))?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let (one, zero) = (tr.u(1), tr.u(0));
            let old = e(tr.b.atomic_compare_exchange(u, None, cp, scope, sem, sem, one, zero))?;
            let first = e(tr.b.i_equal(b, None, old, zero))?;
            tr.guarded(first, &mut |tr| {
                let (tag, pc) = (tr.u(tr.code_tag), tr.u(tr.cur_pc));
                for (k, w) in [(4u64, tag), (8, pc)] {
                    let o = tr.u64c(crate::translate::PT_NULL_READ + k);
                    let a = e(tr.b.i_add(u64t, None, fb, o))?;
                    let p = e(tr.b.convert_u_to_ptr(pu, None, a))?;
                    let (ma, ops) = aligned(4);
                    ok(tr.b.store(p, w, ma, ops))?;
                }
                let o = tr.u64c(crate::translate::PT_NULL_READ + 16);
                let a = e(tr.b.i_add(u64t, None, fb, o))?;
                let p = e(tr.b.convert_u_to_ptr(p64, None, a))?;
                let (ma, ops) = aligned(8);
                ok(tr.b.store(p, guest, ma, ops))?;
                // (The words above before the ready mark, device-wide.)
                let dev = tr.u(spirv::Scope::Device as u32);
                let fence = tr.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::UNIFORM_MEMORY).bits());
                ok(tr.b.memory_barrier(dev, fence))?;
                let o = tr.u64c(crate::translate::PT_NULL_READ + 12);
                let a = e(tr.b.i_add(u64t, None, fb, o))?;
                let p = e(tr.b.convert_u_to_ptr(pu, None, a))?;
                let one = tr.u(1);
                let (ma, ops) = aligned(4);
                ok(tr.b.store(p, one, ma, ops))
            })
        })
    })
}

/// An access through a V# in the program's registers (`Resource::runtime`): counts and reports the
/// guest address it reads, `off` from the V#'s base, where the page table does not map it. The base
/// alone, as `check_rt_base` looks at, says nothing of a V# over a whole heap. `act`: whether the
/// lane runs.
pub(super) fn check_rt_at(tr: &mut T, v: crate::translate::RtVsharp, off: Word, act: Option<Word>) -> R<()> {
    if tr.spec.pt_linear {
        return Ok(());
    }
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let o = e(tr.b.u_convert(u64t, None, off))?;
    let a = e(tr.b.i_add(u64t, None, v.base, o))?;
    let (_, mapped) = pt_translate(tr, a, None)?;
    let inside = e(tr.b.u_less_than(b, None, off, v.range))?;
    let not_mapped = e(tr.b.logical_not(b, None, mapped))?;
    let mut miss = e(tr.b.logical_and(b, None, inside, not_mapped))?;
    if let Some(act) = act {
        miss = e(tr.b.logical_and(b, None, miss, act))?;
    }
    report_miss(tr, miss, a)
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
pub(in crate::translate) fn gpu_resolved(tr: &T, r: usize) -> bool {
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
    let vals = match sbuf_run(tr, ins, n, a)? {
        Some(vals) => vals,
        None => guest_dwords(tr, a, n, None)?.0,
    };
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
    for r in rs.into_iter().filter(|&r| tr.spec.addresses && !tr.plan.resources[r].runtime).collect::<Vec<_>>() {
        let lo = tr.addr_info(r, 0)?;
        let hi = tr.addr_info(r, 1)?;
        let range = tr.addr_info(r, 2)?;
        let base = u64_of(tr, lo, hi)?;
        tr.addr_vals.insert(r, (base, range));
    }
    tr.zero_addr = Some(zero_page(tr)?);
    if tr.spec.gpu_loads != 0 || tr.spec.gpu_res != 0 {
        let pt = page_table(tr)?;
        tr.pt_addr = Some(pt);
        if !tr.spec.pt_linear && crate::translate::mirror_pages() {
            tr.mirror_addr = Some(load_mirror_address(tr, pt)?);
            if tr.spec.bvh_hw && crate::translate::bvh::paths() & 4 != 0 {
                let at = tr.u64c(0x405_0000_0000);
                let (dev, _, _) = pt_lookup(tr, at, None)?;
                tr.one_piece = Some(e(tr.b.i_sub(tr.t.u64, None, dev, at))?);
            }
        }
    }
    Ok(())
}

/// Loads the page table's, the mirror's and the zero page's address in the entry block, for a program
/// without `Spec::addresses` that walks a ray's tree: it looks a node up at every step of a loop, and
/// each lookup would load them.
pub fn preload_table(tr: &mut T) -> R<()> {
    let pt = page_table(tr)?;
    let zero = zero_page(tr)?;
    let mirror = load_mirror_address(tr, pt)?;
    (tr.pt_addr, tr.zero_addr, tr.mirror_addr) = (Some(pt), Some(zero), Some(mirror));
    Ok(())
}
