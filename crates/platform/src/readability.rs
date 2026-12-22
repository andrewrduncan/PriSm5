//! Guest-address readability bits, updated under the mapping table lock and read lock-free.
use crate::guestmem::{GUEST_BASE, GUEST_END, Vma, VmaKind};

// ---------------------------------------------------------------------------
// Readability of guest memory per 64 KiB granule (R2): kept under the MEM
// lock at every change of the mapping table (`update`) and read
// without it (`rg_readable`). A granule's `ok` bit: it lies in one usable
// mapping (not reserved, some protection: `readable_span`'s rule); `mixed`:
// part of it is usable, or several mappings share it. Nearly every mapping is 64 KiB aligned, so the
// recording threads' readability checks need no lock, cache or walk of the
// table; mixed granules go the earlier way. (The title's texture streaming
// remaps 64 KiB pieces ~250 times a second in a walk: every change dropped
// the threads' cached runs, and each miss walked up to 64 mappings either
// side under the lock the title's allocator holds: 7.5% of the parallel
// workers' busy samples in the 1-1 walk, FINDINGS.md 2026-11-10 evening.)
// ---------------------------------------------------------------------------

pub const RG_SHIFT: u32 = 16;
pub const RG_GRAN: u64 = 1 << RG_SHIFT;
const RG_LEAF_SHIFT: u32 = 30;
const RG_LEAF_GRANULES: usize = 1 << (RG_LEAF_SHIFT - RG_SHIFT);
const RG_LEAF_WORDS: usize = RG_LEAF_GRANULES / 64;
const RG_LEAVES: usize = (GUEST_END >> RG_LEAF_SHIFT) as usize;

struct RgLeaf {
    ok: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
    mixed: [std::sync::atomic::AtomicU64; RG_LEAF_WORDS],
    /// A mixed granule's usable 4 KiB pages (bit k: page k), `RG_PAGES_VALID` set when they
    /// hold (`rg_update`); 0 from `rg_clear` until the update after a change (`rg_page_readable`).
    pages: [std::sync::atomic::AtomicU32; RG_LEAF_GRANULES],
}

impl RgLeaf {
    /// Usable granules from granule `i` on, within its word of the map.
    #[inline]
    fn run(&self, i: usize) -> u64 {
        let ok = self.ok[i / 64].load(std::sync::atomic::Ordering::Acquire) >> (i % 64);
        u64::from(ok.trailing_ones())
    }
}

/// `RgLeaf::pages`: the bits are the table's.
pub const RG_PAGES_VALID: u32 = 1 << 16;

fn rg_new_leaf() -> Box<RgLeaf> {
    Box::new(RgLeaf {
        ok: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS],
        mixed: [const { std::sync::atomic::AtomicU64::new(0) }; RG_LEAF_WORDS],
        pages: [const { std::sync::atomic::AtomicU32::new(0) }; RG_LEAF_GRANULES],
    })
}

/// A mixed granule's pages as the table had them (under the MEM lock, before the granule is
/// marked mixed by `rg_set_range`).
pub fn rg_set_pages(g: u64, bits: u32) {
    use std::sync::atomic::Ordering;
    let per = RG_LEAF_GRANULES as u64;
    let li = (g / per) as usize;
    if li >= RG_LEAVES {
        return;
    }
    let mut p = RG[li].load(Ordering::Acquire);
    if p.is_null() {
        p = Box::into_raw(rg_new_leaf());
        RG[li].store(p, Ordering::Release);
    }
    unsafe { &*p }.pages[(g % per) as usize].store(bits, Ordering::Release);
}

/// Whether guest [a, a + len) is accessible by the readability map, page by page in mixed
/// granules too: Some when it decides, None when a page's granule is being changed (`rg_clear`)
/// or the range lies outside the guest span (then the table decides). For callers whose answers
/// need not wait for a change in progress to be seen through the table (a texture's hash, which
/// only marks unreadable pieces: `gpu::images::slice_hash`; at GTA VI's office its pieces in
/// partly resident textures' mixed granules took the table's lock thousands of times per
/// texture, 8.2 s a run, behind the title's streaming).
#[inline]
pub fn rg_page_readable(a: u64, len: u64) -> Option<bool> {
    use std::sync::atomic::Ordering;
    let end = a.checked_add(len.max(1))?;
    if a < GUEST_BASE || end > GUEST_END {
        return None;
    }
    let per = RG_LEAF_GRANULES as u64;
    let mut g = a >> RG_SHIFT;
    let g1 = (end - 1) >> RG_SHIFT;
    while g <= g1 {
        let p = RG[(g / per) as usize].load(Ordering::Acquire);
        if p.is_null() {
            return Some(false);
        }
        let leaf = unsafe { &*p };
        let i = (g % per) as usize;
        let (w, b) = (i / 64, 1u64 << (i % 64));
        let n = leaf.run(i);
        if n == 0 {
            if leaf.mixed[w].load(Ordering::Acquire) & b == 0 {
                return Some(false);
            }
            let bits = leaf.pages[i].load(Ordering::Acquire);
            if bits & RG_PAGES_VALID == 0 {
                return None;
            }
            // (The pages of [a, end) in this granule.)
            let gs = g << RG_SHIFT;
            let (lo, hi) = ((a.max(gs) - gs) >> 12, ((end.min(gs + RG_GRAN) - 1) - gs) >> 12);
            let mask = ((1u32 << (hi - lo + 1)) - 1) << lo;
            if bits & mask != mask {
                return Some(false);
            }
            // (Read again: a change between the two loads cleared it.)
            if leaf.mixed[w].load(Ordering::Acquire) & b == 0 || leaf.pages[i].load(Ordering::Acquire) != bits {
                return None;
            }
        }
        g += n.max(1);
    }
    Some(true)
}

static RG: [std::sync::atomic::AtomicPtr<RgLeaf>; RG_LEAVES] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; RG_LEAVES];

/// Sets granules [g0, g1) to (`ok`, `mixed`) (under the MEM lock). Leaves are
/// made only to hold set bits: a missing leaf reads as nothing usable.
pub fn rg_set_range(g0: u64, g1: u64, ok: bool, mixed: bool) {
    use std::sync::atomic::Ordering;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let mut p = RG[li].load(Ordering::Acquire);
        if p.is_null() {
            if !ok && !mixed {
                g = lend;
                continue;
            }
            p = Box::into_raw(rg_new_leaf());
            RG[li].store(p, Ordering::Release);
        }
        let leaf = unsafe { &*p };
        let mut i = (g % per) as usize;
        let iend = (lend - (g / per) * per) as usize;
        while i < iend {
            let w = i / 64;
            let b0 = i % 64;
            let n = (iend - i).min(64 - b0);
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
            if ok {
                leaf.ok[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.ok[w].fetch_and(!m, Ordering::AcqRel);
            }
            if mixed {
                leaf.mixed[w].fetch_or(m, Ordering::AcqRel);
            } else {
                leaf.mixed[w].fetch_and(!m, Ordering::AcqRel);
            }
            i += n;
        }
        g = lend;
    }
}

/// Usable granules over [start, end) made mixed at once (before an
/// unmapping or a protection change: readers go the earlier way, through the
/// table's lock, until the update after the change sets what holds then; a
/// change that fails between leaves them so).
pub fn rg_clear(start: u64, end: u64) {
    use std::sync::atomic::Ordering;
    if end <= start {
        return;
    }
    let per = RG_LEAF_GRANULES as u64;
    let (g0, g1) = (start >> RG_SHIFT, end.saturating_add(RG_GRAN - 1) >> RG_SHIFT);
    let mut g = g0;
    while g < g1 {
        let li = (g / per) as usize;
        let lend = ((g / per + 1) * per).min(g1);
        if li >= RG_LEAVES {
            return;
        }
        let p = RG[li].load(Ordering::Acquire);
        if !p.is_null() {
            let leaf = unsafe { &*p };
            let mut i = (g % per) as usize;
            let iend = (lend - (g / per) * per) as usize;
            // (Mixed granules' pages: the table's way until the update after the change.)
            for k in i..iend {
                leaf.pages[k].store(0, Ordering::Release);
            }
            while i < iend {
                let w = i / 64;
                let b0 = i % 64;
                let n = (iend - i).min(64 - b0);
                let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << b0 };
                let ok = leaf.ok[w].load(Ordering::Acquire) & m;
                if ok != 0 {
                    leaf.mixed[w].fetch_or(ok, Ordering::AcqRel);
                    leaf.ok[w].fetch_and(!ok, Ordering::AcqRel);
                }
                i += n;
            }
        }
        g = lend;
    }
}

/// Whether guest [a, a + len) is accessible by the readability map: Some
/// when it decides (every granule usable, or one with nothing usable), None
/// when a granule is mixed or the range lies outside the guest span (then
/// `readable_span` decides).
#[inline]
pub fn rg_readable(a: u64, len: u64, checked: impl FnOnce(u64, u64, u64, bool) -> Option<bool>) -> Option<bool> {
    use std::sync::atomic::Ordering;
    let end = a.checked_add(len.max(1))?;
    if a < GUEST_BASE || end > GUEST_END {
        return None;
    }
    let (g0, g1) = (a >> RG_SHIFT, (end - 1) >> RG_SHIFT);
    let mut mixed = false;
    let per = RG_LEAF_GRANULES as u64;
    let mut g = g0;
    while g <= g1 {
        let p = RG[(g / per) as usize].load(Ordering::Acquire);
        if p.is_null() {
            return checked(a, len, end, false);
        }
        let leaf = unsafe { &*p };
        let i = (g % per) as usize;
        let (w, b) = (i / 64, 1u64 << (i % 64));
        let n = leaf.run(i);
        if n == 0 {
            if leaf.mixed[w].load(Ordering::Acquire) & b == 0 {
                return checked(a, len, end, false);
            }
            mixed = true;
        }
        g += n.max(1);
    }
    if mixed {
        None
    } else {
        checked(a, len, end, true)
    }
}

/// Where the readable memory from `from` ends, looked for up to `end`, by the readability map
/// alone: whole granules by their bits, partly resident ones (mixed) page by page. `from` when it
/// is not readable; None when the map cannot tell (a mixed granule without its pages, outside the
/// guest span, R2 off): then the table decides. GTA VI's buffer placements past their mappings
/// asked the table (`readable_span`) ~8,000 times in 150 s and waited 3.1-3.5 s for its lock
/// behind the title's unmaps (mh6/mh7, 2026-12-20).
#[inline]
pub fn rg_readable_end(from: u64, end: u64) -> Option<u64> {
    use std::sync::atomic::Ordering;
    if from >= end || from < GUEST_BASE || end > GUEST_END {
        return None;
    }
    let per = RG_LEAF_GRANULES as u64;
    let mut a = from;
    while a < end {
        let g = a >> RG_SHIFT;
        let gs = g << RG_SHIFT;
        let ge = (gs + RG_GRAN).min(end);
        let p = RG[(g / per) as usize].load(Ordering::Acquire);
        if p.is_null() {
            return Some(a);
        }
        let leaf = unsafe { &*p };
        let i = (g % per) as usize;
        let (w, b) = (i / 64, 1u64 << (i % 64));
        // (The usable granules of the word at once: a pool of 128 MiB is 2,048 granules, asked
        // for at each of its placements.)
        let n = leaf.run(i);
        if n != 0 {
            a = ((g + n) << RG_SHIFT).min(end);
            continue;
        }
        if leaf.mixed[w].load(Ordering::Acquire) & b == 0 {
            return Some(a);
        }
        let bits = leaf.pages[i].load(Ordering::Acquire);
        if bits & RG_PAGES_VALID == 0 {
            return None;
        }
        // (The first page from `a`'s on that is not readable.)
        let (lo, hi) = ((a - gs) >> 12, ((ge - 1) - gs) >> 12);
        let stop = lo + u64::from((!(bits >> lo)).trailing_zeros());
        // (Read again: a change between the loads cleared them.)
        if leaf.mixed[w].load(Ordering::Acquire) & b == 0 || leaf.pages[i].load(Ordering::Acquire) != bits {
            return None;
        }
        if stop <= hi {
            return Some((gs + (stop << 12)).max(a));
        }
        a = ge;
    }
    Some(end)
}

/// The whole granules [a, a + len) lies in: readable as a whole when `rg_readable` said so for
/// it.
#[inline]
pub fn rg_span(a: u64, len: u64) -> (u64, u64) {
    let end = a.saturating_add(len.max(1));
    (a & !(RG_GRAN - 1), (end - 1) / RG_GRAN * RG_GRAN + RG_GRAN)
}

/// Number of whole readable granules from `a` within the current bit-map word.
#[inline]
pub fn readable_granules(a: u64) -> u64 {
    use std::sync::atomic::Ordering;
    let g = a >> RG_SHIFT;
    let i = (g % RG_LEAF_GRANULES as u64) as usize;
    let leaf = RG.get((g / RG_LEAF_GRANULES as u64) as usize).map_or(std::ptr::null_mut(), |l| l.load(Ordering::Acquire));
    // (Granules readable from this one on, within its word.)
    if leaf.is_null() { 0 } else { unsafe { &*leaf }.run(i) }
}

/// The readability map's granules over [start, end) made again from the
/// table (under the MEM lock, after a change).
pub fn update(table: &crate::guestmem::MappingTable, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let usable = |v: &Vma| v.kind != VmaKind::Reserved && v.prot != 0;
    let g1 = end.saturating_add(RG_GRAN - 1) >> RG_SHIFT;
    let mut g = start >> RG_SHIFT;
    while g < g1 {
        let gs = g << RG_SHIFT;
        let ge = gs + RG_GRAN;
        match table.find(gs) {
            // Granules wholly inside one mapping: by its kind.
            Some(v) if v.end() >= ge => {
                let last = (v.end() >> RG_SHIFT).min(g1).max(g + 1);
                rg_set_range(g, last, usable(v), false);
                g = last;
                continue;
            }
            // Granules wholly inside a gap: nothing usable.
            None => {
                let next = table.vmas.range(gs..).next().map(|(&k, _)| k).unwrap_or(u64::MAX);
                if next >= ge {
                    let last = (next >> RG_SHIFT).min(g1).max(g + 1);
                    rg_set_range(g, last, false, false);
                    g = last;
                    continue;
                }
            }
            _ => {}
        }
        // A granule shared by several mappings or a gap: mixed when any
        // piece is usable (`ok` is one usable mapping over the whole
        // granule: k such granules hold at most k mappings, which
        // `fe2_place_inner`'s run ends rely on).
        let (mut any_ok, mut any_bad) = (false, false);
        let mut bits = 0u32;
        let mut p = gs;
        while p < ge {
            match table.find(p) {
                Some(v) => {
                    if usable(v) {
                        any_ok = true;
                        // (Its pages in this granule: mappings are whole pages.)
                        let (k0, k1) = ((p - gs) >> 12, ((v.end().min(ge) - gs + 4095) >> 12).min(16));
                        for k in k0..k1 {
                            bits |= 1 << k;
                        }
                    } else {
                        any_bad = true;
                    }
                    p = v.end();
                }
                None => {
                    any_bad = true;
                    p = table.vmas.range(p..).next().map(|(&k, _)| k).unwrap_or(ge).max(p + 1);
                }
            }
        }
        let _ = any_bad;
        if any_ok {
            rg_set_pages(g, RG_PAGES_VALID | bits);
        }
        rg_set_range(g, g + 1, false, any_ok);
        g += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three walks, a granule (and a page of a mixed one) at a time.
    fn plain(from: u64, end: u64, page: impl Fn(u64) -> Option<bool>) -> (Option<u64>, Option<bool>) {
        let mut a = from;
        while a < end {
            match page(a) {
                Some(true) => a = ((a >> 12) + 1) << 12,
                Some(false) => return (Some(a), Some(false)),
                None => return (None, None),
            }
        }
        (Some(end), Some(true))
    }

    /// Runs of usable granules taken a word at a time end where they do granule by granule:
    /// across words and leaves, at holes, at mixed granules and at one being changed.
    #[test]
    fn runs_of_granules_end_where_single_ones_do() {
        // (Granules far from what other tests map; the last leaf's end lies inside.)
        let g0 = (0x7e0_0000_0000u64 >> RG_SHIFT) + RG_LEAF_GRANULES as u64 - 200;
        #[derive(Clone, Copy, PartialEq)]
        enum G { Ok, Hole, Mixed(u32), Changing }
        let mut map = vec![G::Ok; 400];
        for (at, g) in [(0, G::Hole), (70, G::Mixed(0xFFFF)), (135, G::Mixed(0x00FF)), (136, G::Mixed(0xFF00)), (264, G::Changing), (330, G::Hole), (399, G::Hole)] {
            map[at] = g;
        }
        for (i, g) in map.iter().enumerate() {
            let at = g0 + i as u64;
            if let G::Mixed(bits) = g {
                rg_set_pages(at, RG_PAGES_VALID | bits);
            }
            rg_set_range(at, at + 1, *g == G::Ok, matches!(g, G::Mixed(_) | G::Changing));
        }
        let page = |a: u64| match map[((a >> RG_SHIFT) - g0) as usize] {
            G::Ok => Some(true),
            G::Hole => Some(false),
            G::Mixed(bits) => Some(bits >> ((a >> 12) & 15) & 1 != 0),
            G::Changing => None,
        };
        let edges: Vec<u64> = (0..map.len() as u64).step_by(7).chain([1, 63, 64, 65, 69, 70, 71, 134, 135, 136, 137, 199, 200, 201, 263, 264, 265, 329, 330, 331, 398]).collect();
        for &x in &edges {
            for &y in &edges {
                for (o, e) in [(0, 0), (0x1010, 0x8000), (0x8000, 0x7FF0)] {
                    let (from, end) = (((g0 + x) << RG_SHIFT) + o, ((g0 + y) << RG_SHIFT) + e);
                    if from >= end {
                        continue;
                    }
                    let (stop, all) = plain(from, end, page);
                    assert_eq!(rg_readable_end(from, end), stop, "the end of {x}+{o:#x}..{y}+{e:#x}");
                    assert_eq!(rg_page_readable(from, end - from), all, "pages of {x}+{o:#x}..{y}+{e:#x}");
                    // (Whole granules only: the first hole decides, a mixed one before it leaves it open.)
                    let gs = &map[x as usize..=(((end - 1) >> RG_SHIFT) - g0) as usize];
                    let want = if gs.contains(&G::Hole) { Some(false) } else if gs.iter().all(|&g| g == G::Ok) { Some(true) } else { None };
                    assert_eq!(rg_readable(from, end - from, |_, _, _, b| Some(b)), want, "granules of {x}+{o:#x}..{y}+{e:#x}");
                }
            }
        }
        rg_set_range(g0, g0 + map.len() as u64, false, false);
    }

    /// The walk's cost over a 128 MiB pool (`cargo test --release -- --ignored --nocapture pool_walk`).
    #[test]
    #[ignore]
    fn pool_walk_cost() {
        let g0 = 0x7d0_0000_0000u64 >> RG_SHIFT;
        rg_set_range(g0, g0 + 2048, true, false);
        let (a, e) = (g0 << RG_SHIFT, (g0 + 2048) << RG_SHIFT);
        let t = std::time::Instant::now();
        for _ in 0..100_000 {
            assert_eq!(rg_readable_end(std::hint::black_box(a), e), Some(e));
        }
        let words = t.elapsed().as_nanos() as f64 / 1e5;
        // (A granule at a time, as until 2026-12-22.)
        let single = |from: u64, end: u64| {
            let mut g = from >> RG_SHIFT;
            while g < end >> RG_SHIFT {
                let leaf = unsafe { &*RG[(g / RG_LEAF_GRANULES as u64) as usize].load(std::sync::atomic::Ordering::Acquire) };
                let i = (g % RG_LEAF_GRANULES as u64) as usize;
                if leaf.ok[i / 64].load(std::sync::atomic::Ordering::Acquire) & 1 << (i % 64) == 0 {
                    break;
                }
                g += 1;
            }
            g << RG_SHIFT
        };
        let t = std::time::Instant::now();
        for _ in 0..10_000 {
            assert_eq!(single(std::hint::black_box(a), e), e);
        }
        println!("a walk of 128 MiB: {words:.1} ns, a granule at a time {:.1} ns", t.elapsed().as_nanos() as f64 / 1e4);
        rg_set_range(g0, g0 + 2048, false, false);
    }
}
