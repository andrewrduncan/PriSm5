//! Bytes a fill left out of guest memory and still owes it (`tune fill_owed`).
//!
//! `tune fill_partial` (and `tune fill_skip`) leave a zero fill's bytes out of guest memory where
//! GPU-written images lie over the range: the images are cleared instead, and guest memory keeps
//! its old bytes. A title may use the same memory as a buffer too (a list over an old target's
//! memory): a buffer binding then reads the old bytes where the fill should have left zeros. The
//! bytes left out are kept here as owed pieces; whoever reads or writes the memory as a buffer
//! (a shader binding, a copy) has them stored first (`take`), and a later store of the bytes
//! (a fill storing them, a write-back of an image into them, a file read) settles them (`settle`).
//!
//! Owed zeros must never land over newer bytes:
//! - Writes nobody announces (the title's CPU): each piece lies in one page and keeps the hash of
//!   its guest bytes as they were when owed. A piece whose bytes hash otherwise when it is taken
//!   (or that can't be read then) counts as written since: it is dropped, its bytes stay. What a
//!   title loses there: zeros the fill should have left in that piece where the CPU wrote only
//!   part of it (the old bytes beside its write stay, as with `fill_owed` 0). A page that can't be
//!   read when owed is not owed at all, the same way.
//! - Mapping changes (`forget`, from `track::remapped`): pieces in the range are dropped, so no
//!   zeros land in the next owner's memory.
//! - Two recorders: only an executor recording in program order owes and takes (`Exec::store_owed`
//!   callers); a parallel worker or a held executor that meets an owed piece stops its chunk, and
//!   its fills store all their bytes (`Exec::owes_here`).
//! - Edges: a binding takes whole dwords where the bytes beside are owed too; a piece edge inside
//!   a dword whose other bytes were stored since is rounded inward, those up to 3 bytes kept as
//!   they are (counted).
//!
//! One map for all executors, by address, pieces disjoint and each inside one page. The quick test
//! `any` is one relaxed load, so nothing is paid where nothing is owed.

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// At most this many pieces (pages) are owed; a fill that would owe more stores its bytes (`owe`
/// says so).
pub const MAX_PIECES: usize = 16384;

const PAGE: u64 = 4096;

/// A range owed: guest [base, end) holds `v` in every dword once stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owed {
    pub base: u64,
    pub end: u64,
    pub v: u32,
}

/// One owed piece (keyed by its start): its end, value and the hash of its guest bytes when owed.
#[derive(Clone, Copy, Debug)]
struct Piece {
    end: u64,
    v: u32,
    hash: u64,
}

/// Hashes guest [a, b): None when it can't be read (counts as written).
pub type Hasher = fn(u64, u64) -> Option<u64>;

static MAP: Mutex<BTreeMap<u64, Piece>> = Mutex::new(BTreeMap::new());
static LEN: AtomicUsize = AtomicUsize::new(0);

/// [pieces owed, bytes owed, pieces taken (stored), bytes taken, pieces settled, bytes settled,
/// pieces written since they were owed (dropped), their bytes, bytes dropped by mapping changes,
/// edge bytes kept as they are].
pub static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Whether anything is owed at all (one relaxed load).
#[inline]
pub fn any() -> bool {
    LEN.load(Ordering::Relaxed) != 0
}

/// The guest bytes' hash (FNV-1a over words), None where guest memory can't be read.
pub fn guest_hash(a: u64, b: u64) -> Option<u64> {
    (b > a && super::cp::guest_readable(a, b - a)).then(|| raw_hash(a, b))
}

/// FNV-1a over the bytes at [a, b) (readable memory).
fn raw_hash(a: u64, b: u64) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(a as *const u8, (b - a) as usize) };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &x in words.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// How `cut` treats the pieces it finds.
#[derive(Clone, Copy, PartialEq)]
enum Cut {
    /// Their bytes inside the range are being replaced (a later fill owes them anew, a store
    /// wrote them): no check there.
    Replace,
    /// Taken for storing: a piece whose bytes changed since it was owed is dropped whole.
    Take,
}

/// Cuts guest [a, b) out of the map, `out` called with each owed part inside it that still holds
/// its old bytes (`Take`) or with each part inside it (`Replace`). A piece reaching outside the
/// range keeps its outside parts when its bytes are unchanged (re-hashed), else it goes whole:
/// whatever wrote it may have written those parts too.
fn cut(m: &mut BTreeMap<u64, Piece>, a: u64, b: u64, how: Cut, hash: Hasher, mut out: impl FnMut(Owed)) {
    if a >= b {
        return;
    }
    // (Pieces lie in one page: one starting before `a` can reach into the range only from a's page.)
    let from = m.range(..a).next_back().filter(|(_, p)| p.end > a).map_or(a, |(&s, _)| s);
    let found: Vec<(u64, Piece)> = m.range(from..b).map(|(&s, &p)| (s, p)).collect();
    for (s, p) in found {
        m.remove(&s);
        let reaches_out = s < a || p.end > b;
        let unchanged = (how == Cut::Take || reaches_out).then(|| hash(s, p.end) == Some(p.hash));
        if unchanged == Some(false) {
            COUNTS[6].fetch_add(1, Ordering::Relaxed);
            COUNTS[7].fetch_add(p.end - s, Ordering::Relaxed);
            if how == Cut::Replace {
                out(Owed { base: s.max(a), end: p.end.min(b), v: p.v });
            }
            continue;
        }
        out(Owed { base: s.max(a), end: p.end.min(b), v: p.v });
        for (x, e) in [(s, a.min(p.end)), (b.max(s), p.end)] {
            if x < e {
                if let Some(h) = hash(x, e) {
                    m.insert(x, Piece { end: e, v: p.v, hash: h });
                }
            }
        }
    }
}

/// The fill of guest [base, end) with `v` left `parts` (inside it, sorted, disjoint) out of guest
/// memory. False when they cannot all be kept (too many pieces): then nothing new is owed, the
/// caller stores them now. Pages that can't be read now are not owed (their bytes stay).
pub fn owe(parts: &[(u64, u64)], v: u32, hash: Hasher) -> bool {
    let mut g = MAP.lock();
    // (Its bytes replace whatever was owed there before: the later fill's value counts.)
    for &(a, b) in parts {
        cut(&mut g, a, b, Cut::Replace, hash, |_| {});
    }
    let add: u64 = parts.iter().filter(|p| p.0 < p.1).map(|&(a, b)| (b.div_ceil(PAGE) - a / PAGE)).sum();
    if g.len() as u64 + add > MAX_PIECES as u64 {
        LEN.store(g.len(), Ordering::Relaxed);
        return false;
    }
    for &(a, b) in parts {
        let mut x = a;
        while x < b {
            let e = ((x / PAGE + 1) * PAGE).min(b);
            if let Some(h) = hash(x, e) {
                g.insert(x, Piece { end: e, v, hash: h });
                COUNTS[0].fetch_add(1, Ordering::Relaxed);
                COUNTS[1].fetch_add(e - x, Ordering::Relaxed);
            }
            x = e;
        }
    }
    LEN.store(g.len(), Ordering::Relaxed);
    true
}

/// What a fill of guest [base, base + len) leaves out of guest memory: all of it when skipped,
/// else the range minus the guest parts it stores (sorted, disjoint; None: all stored).
pub fn left_out(base: u64, len: u64, skipped: bool, stored: Option<&[(u64, u64)]>) -> Vec<(u64, u64)> {
    let end = base + len;
    match (stored, skipped) {
        (_, true) => vec![(base, end)],
        (None, false) => Vec::new(),
        (Some(p), false) => {
            let mut out = Vec::with_capacity(p.len() + 1);
            let mut at = base;
            for &(a, b) in p {
                if a > at {
                    out.push((at, a.min(end)));
                }
                at = at.max(b);
            }
            if at < end {
                out.push((at, end));
            }
            out
        }
    }
}

/// Guest [base, base + len) was stored (a fill, a copy, a write-back, a file read): nothing is
/// owed there.
pub fn settle(base: u64, len: u64, hash: Hasher) {
    if !any() || len == 0 {
        return;
    }
    let mut g = MAP.lock();
    cut(&mut g, base, base.saturating_add(len), Cut::Replace, hash, |o| {
        COUNTS[4].fetch_add(1, Ordering::Relaxed);
        COUNTS[5].fetch_add(o.end - o.base, Ordering::Relaxed);
    });
    LEN.store(g.len(), Ordering::Relaxed);
}

/// The mapping of guest [base, base + len) changed (unmapped, decommitted, mapped anew, its
/// protection changed): what was owed there is dropped, whole pieces, unchecked. (A protection
/// change keeps the bytes, but nothing is lost by dropping: the old bytes stay, as when written.)
pub fn forget(base: u64, len: u64) {
    if !any() || len == 0 {
        return;
    }
    let mut g = MAP.lock();
    let end = base.saturating_add(len);
    let from = g.range(..base).next_back().filter(|(_, p)| p.end > base).map_or(base, |(&s, _)| s);
    let gone: Vec<u64> = g.range(from..end).map(|(&s, _)| s).collect();
    for s in gone {
        if let Some(p) = g.remove(&s) {
            COUNTS[8].fetch_add(p.end - s, Ordering::Relaxed);
        }
    }
    LEN.store(g.len(), Ordering::Relaxed);
}

/// Whether anything is owed in guest [base, base + len) (not taken).
pub fn overlaps(base: u64, len: u64) -> bool {
    if !any() || len == 0 {
        return false;
    }
    let g = MAP.lock();
    let end = base.saturating_add(len);
    g.range(..end).next_back().is_some_and(|(_, p)| p.end > base)
}

/// What is owed in guest [base, base + len), taken off the map: the caller stores it before the
/// memory is read or written as a buffer. Whole dwords are taken where the bytes beside the range
/// are owed too; pieces written since they were owed are dropped, not returned. Empty (and quick)
/// when nothing is owed there.
pub fn take(base: u64, len: u64, hash: Hasher) -> Vec<Owed> {
    let mut out = Vec::new();
    if !any() || len == 0 {
        return out;
    }
    let mut g = MAP.lock();
    cut(&mut g, base & !3, base.saturating_add(len).next_multiple_of(4), Cut::Take, hash, |o| out.push(o));
    LEN.store(g.len(), Ordering::Relaxed);
    for o in &out {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(o.end - o.base, Ordering::Relaxed);
    }
    out
}

/// The whole dwords of `o` to store, rounded inward (the bytes outside them in its edge dwords,
/// counted, are kept as they are: their dword's other bytes were stored since). None: no whole
/// dword.
pub fn dwords(o: &Owed) -> Option<(u64, u64)> {
    let (a, e) = (o.base.next_multiple_of(4), o.end & !3);
    let kept = if a < e { (a - o.base) + (o.end - e) } else { o.end - o.base };
    if kept != 0 {
        COUNTS[9].fetch_add(kept, Ordering::Relaxed);
    }
    (a < e).then_some((a, e))
}

/// The status line ("" before anything was owed).
pub fn line() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if c[0] == 0 {
        return String::new();
    }
    format!(
        "    fill bytes owed to guest memory (`tune fill_owed`): {} pieces ({} MiB) owed, {} ({} MiB) stored for buffer use, {} ({} MiB) settled by a later store, {} ({} KiB) written since and dropped, {} KiB dropped by mapping changes, {} edge bytes kept, {} owed now\n",
        c[0],
        c[1] >> 20,
        c[2],
        c[3] >> 20,
        c[4],
        c[5] >> 20,
        c[6],
        c[7] >> 10,
        c[8] >> 10,
        c[9],
        LEN.load(Ordering::Relaxed)
    )
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    let mut g = MAP.lock();
    g.clear();
    LEN.store(0, Ordering::Relaxed);
}

/// The owed ranges, touching pieces of one value merged.
#[cfg(test)]
pub(crate) fn snapshot_for_test() -> Vec<Owed> {
    let mut out: Vec<Owed> = Vec::new();
    for (&s, p) in MAP.lock().iter() {
        match out.last_mut() {
            Some(l) if l.end == s && l.v == p.v => l.end = p.end,
            _ => out.push(Owed { base: s, end: p.end, v: p.v }),
        }
    }
    out
}

/// A hasher for tests over addresses nothing reads: bytes never change.
#[cfg(test)]
pub(crate) fn same_hash(_: u64, _: u64) -> Option<u64> {
    Some(0)
}

/// A hasher for tests over real (host) memory.
#[cfg(test)]
pub(crate) fn host_hash(a: u64, b: u64) -> Option<u64> {
    Some(raw_hash(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The map is one for the process: these tests share it, one lock.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn owed_parts_are_taken_where_a_binding_reads_them() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x1000, 0x3000), (0x5000, 0x6000)], 0, same_hash));
        assert!(any());
        // A binding over part of the first range takes that part only.
        assert_eq!(take(0x2000, 0x800, same_hash), vec![Owed { base: 0x2000, end: 0x2800, v: 0 }]);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x2000, v: 0 }, Owed { base: 0x2800, end: 0x3000, v: 0 }, Owed { base: 0x5000, end: 0x6000, v: 0 }]);
        // Across ranges (in pieces of a page).
        let t = take(0x2c00, 0x3000, same_hash);
        assert_eq!((t.first().unwrap().base, t.last().unwrap().end), (0x2c00, 0x5c00));
        assert_eq!(t.iter().map(|o| o.end - o.base).sum::<u64>(), 0x400 + 0xc00);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x2000, v: 0 }, Owed { base: 0x2800, end: 0x2c00, v: 0 }, Owed { base: 0x5c00, end: 0x6000, v: 0 }]);
        assert!(overlaps(0x1fff, 2) && !overlaps(0x2000, 0x800));
        // Nothing there: nothing taken.
        assert!(take(0x8000, 0x100, same_hash).is_empty());
        reset_for_test();
    }

    #[test]
    fn a_later_store_settles_and_a_later_fill_replaces() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x1000, 0x2000)], 0, same_hash));
        settle(0x1800, 0x1000, same_hash);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x1800, v: 0 }]);
        // A later fill with another value over it: its value is owed.
        assert!(owe(&[(0x1400, 0x1c00)], 7, same_hash));
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x1400, v: 0 }, Owed { base: 0x1400, end: 0x1c00, v: 7 }]);
        settle(0, 0x10000, same_hash);
        assert!(!any());
        reset_for_test();
    }

    /// MAIN's point 1: the CPU (or anyone not announcing it) writes owed bytes after the fill;
    /// a binding then must not store zeros over them. The written page is dropped, the rest stored.
    #[test]
    fn a_cpu_write_after_the_fill_keeps_its_bytes() {
        let _s = SERIAL.lock();
        reset_for_test();
        let mut mem = vec![0xabu8; 5 * PAGE as usize];
        let at = (mem.as_ptr() as u64).next_multiple_of(PAGE);
        let off = (at - mem.as_ptr() as u64) as usize;
        assert!(owe(&[(at, at + 3 * PAGE)], 0, host_hash));
        // The CPU writes 8 bytes in the middle page.
        mem[off + PAGE as usize + 100..off + PAGE as usize + 108].fill(0x55);
        let t = take(at, 3 * PAGE, host_hash);
        assert_eq!(t, vec![Owed { base: at, end: at + PAGE, v: 0 }, Owed { base: at + 2 * PAGE, end: at + 3 * PAGE, v: 0 }], "the written page is not stored");
        assert!(!any());
        // A binding over part of a page whose other part the CPU wrote: nothing of the page.
        assert!(owe(&[(at, at + PAGE)], 0, host_hash));
        mem[off + 3000] = 1;
        assert!(take(at, 64, host_hash).is_empty());
        assert!(!any(), "the rest of the written page went too");
        // Unchanged bytes: a part taken, the rest owed (re-hashed) and taken later.
        assert!(owe(&[(at, at + PAGE)], 0, host_hash));
        assert_eq!(take(at, 64, host_hash), vec![Owed { base: at, end: at + 64, v: 0 }]);
        mem[off..off + 64].fill(0);
        assert_eq!(take(at, PAGE, host_hash), vec![Owed { base: at + 64, end: at + PAGE, v: 0 }]);
        drop(mem);
        reset_for_test();
    }

    /// MAIN's point 2: unmap + map anew of an owed range: nothing owed there afterwards.
    #[test]
    fn a_mapping_change_drops_what_is_owed() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x10000, 0x14000)], 0, same_hash));
        forget(0x11000, 0x2000);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x10000, end: 0x11000, v: 0 }, Owed { base: 0x13000, end: 0x14000, v: 0 }]);
        // (A change inside a page drops that page's piece whole.)
        forget(0x13800, 4);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x10000, end: 0x11000, v: 0 }]);
        assert!(take(0x11000, 0x3000, same_hash).is_empty());
        reset_for_test();
    }

    /// MAIN's point 4: an edge inside a dword whose other bytes were stored since is rounded
    /// inward; a binding at an odd address takes whole dwords where the bytes beside are owed.
    #[test]
    fn edges_are_whole_dwords_and_never_newer_bytes() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x1000, 0x1100)], 0, same_hash));
        settle(0x1000, 3, same_hash);
        let t = take(0x1000, 0x10, same_hash);
        assert_eq!(t, vec![Owed { base: 0x1003, end: 0x1010, v: 0 }]);
        assert_eq!(dwords(&t[0]), Some((0x1004, 0x1010)), "byte 0x1003 shares its dword with newer bytes");
        // An odd binding inside owed bytes takes the whole dwords around it.
        assert_eq!(take(0x1021, 2, same_hash), vec![Owed { base: 0x1020, end: 0x1024, v: 0 }]);
        assert_eq!(dwords(&Owed { base: 0x1001, end: 0x1003, v: 0 }), None);
        reset_for_test();
    }

    #[test]
    fn a_fill_leaves_out_the_range_minus_what_it_stores() {
        // m122's fill: 0x185ca70000+0x200000 stored only from 0x185cae0000 to 0x185cc70000.
        assert_eq!(left_out(0x185ca70000, 0x200000, false, Some(&[(0x185cae0000, 0x185cc70000)])), vec![(0x185ca70000, 0x185cae0000)]);
        assert_eq!(left_out(0x1000, 0x3000, false, Some(&[(0x1000, 0x1800), (0x2000, 0x2400)])), vec![(0x1800, 0x2000), (0x2400, 0x4000)]);
        assert_eq!(left_out(0x1000, 0x1000, true, None), vec![(0x1000, 0x2000)]);
        assert!(left_out(0x1000, 0x1000, false, None).is_empty());
        assert!(left_out(0x1000, 0x1000, false, Some(&[(0x1000, 0x2000)])).is_empty());
    }

    #[test]
    fn too_many_pieces_are_refused_and_stored_by_the_caller() {
        let _s = SERIAL.lock();
        reset_for_test();
        let parts: Vec<(u64, u64)> = (0..MAX_PIECES as u64).map(|i| (i * 0x1000, i * 0x1000 + 0x80)).collect();
        assert!(owe(&parts, 0, same_hash));
        assert!(!owe(&[(0x1000_0000, 0x1000_0100)], 0, same_hash));
        assert_eq!(MAP.lock().len(), MAX_PIECES);
        reset_for_test();
    }
}
