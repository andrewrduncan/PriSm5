//! Bytes a fill left out of guest memory and still owes it (`tune fill_owed`).
//!
//! `tune fill_partial` (and `tune fill_skip`) leave a zero fill's bytes out of guest memory where
//! GPU-written images lie over the range: the images are cleared instead, and guest memory keeps
//! its old bytes. A title may use the same memory as a buffer too (a list over an old target's
//! memory): a buffer binding then reads the old bytes where the fill should have left zeros. The
//! bytes left out are kept here as owed ranges; whoever reads or writes the memory as a buffer
//! (a shader binding, a copy) has them stored first (`take`), and a later store of the bytes
//! (a fill storing them, a write-back of an image into them) settles them (`settle`).
//!
//! One list for all executors, sorted by address and kept disjoint. The quick test `any` is one
//! relaxed load, so nothing is paid where nothing is owed. Counts for the status line: ranges
//! owed, ranges stored because a binding read them, ranges settled by a later store.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// At most this many disjoint ranges are owed; a fill that would owe more stores its bytes
/// (`owe` says so).
pub const MAX_RANGES: usize = 512;

/// A range owed: guest [base, end) holds `v` in every dword once stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owed {
    pub base: u64,
    pub end: u64,
    pub v: u32,
}

static LIST: Mutex<Vec<Owed>> = Mutex::new(Vec::new());
static LEN: AtomicUsize = AtomicUsize::new(0);

/// [ranges owed, bytes owed, ranges taken (stored), bytes taken, ranges settled, bytes settled].
pub static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether anything is owed at all (one relaxed load).
#[inline]
pub fn any() -> bool {
    LEN.load(Ordering::Relaxed) != 0
}

/// Cuts [a, b) out of `list`, calling `out` with each piece removed.
fn cut(list: &mut Vec<Owed>, a: u64, b: u64, mut out: impl FnMut(Owed)) {
    if a >= b {
        return;
    }
    let mut i = list.partition_point(|o| o.end <= a);
    while i < list.len() && list[i].base < b {
        let o = list[i];
        out(Owed { base: o.base.max(a), end: o.end.min(b), v: o.v });
        match (o.base < a, o.end > b) {
            (true, true) => {
                list[i].end = a;
                list.insert(i + 1, Owed { base: b, end: o.end, v: o.v });
                return;
            }
            (true, false) => {
                list[i].end = a;
                i += 1;
            }
            (false, true) => {
                list[i].base = b;
                return;
            }
            (false, false) => {
                list.remove(i);
            }
        }
    }
}

/// The fill of guest [base, end) with `v` left `parts` (inside it, sorted, disjoint) out of guest
/// memory. False when they cannot all be kept (too many ranges): then nothing new is owed, the
/// caller stores them now.
pub fn owe(parts: &[(u64, u64)], v: u32) -> bool {
    let mut g = LIST.lock();
    // (Its bytes replace whatever was owed there before: the later fill's value counts.)
    for &(a, b) in parts {
        cut(&mut g, a, b, |_| {});
    }
    let add = parts.iter().filter(|p| p.0 < p.1).count();
    if g.len() + add > MAX_RANGES {
        LEN.store(g.len(), Ordering::Relaxed);
        return false;
    }
    for &(a, b) in parts {
        if a >= b {
            continue;
        }
        let i = g.partition_point(|o| o.end <= a);
        g.insert(i, Owed { base: a, end: b, v });
        // (Merged with a touching neighbour of the same value.)
        if i + 1 < g.len() && g[i + 1].base == b && g[i + 1].v == v {
            g[i].end = g[i + 1].end;
            g.remove(i + 1);
        }
        if i > 0 && g[i - 1].end == a && g[i - 1].v == v {
            g[i - 1].end = g[i].end;
            g.remove(i);
        }
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        COUNTS[1].fetch_add(b - a, Ordering::Relaxed);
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

/// Guest [base, base + len) was stored (a fill, a copy, a write-back): nothing is owed there.
pub fn settle(base: u64, len: u64) {
    if !any() || len == 0 {
        return;
    }
    let mut g = LIST.lock();
    cut(&mut g, base, base.saturating_add(len), |o| {
        COUNTS[4].fetch_add(1, Ordering::Relaxed);
        COUNTS[5].fetch_add(o.end - o.base, Ordering::Relaxed);
    });
    LEN.store(g.len(), Ordering::Relaxed);
}

/// What is owed in guest [base, base + len), taken off the list: the caller stores it before the
/// memory is read or written as a buffer. Empty (and quick) when nothing is owed there.
pub fn take(base: u64, len: u64) -> Vec<Owed> {
    let mut out = Vec::new();
    if !any() || len == 0 {
        return out;
    }
    let mut g = LIST.lock();
    cut(&mut g, base, base.saturating_add(len), |o| out.push(o));
    LEN.store(g.len(), Ordering::Relaxed);
    for o in &out {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(o.end - o.base, Ordering::Relaxed);
    }
    out
}

/// The status line ("" before anything was owed).
pub fn line() -> String {
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if c[0] == 0 {
        return String::new();
    }
    format!(
        "    fill bytes owed to guest memory (`tune fill_owed`): {} ranges ({} MiB) owed, {} ({} MiB) stored for buffer use, {} ({} MiB) settled by a later store, {} owed now\n",
        c[0],
        c[1] >> 20,
        c[2],
        c[3] >> 20,
        c[4],
        c[5] >> 20,
        LEN.load(Ordering::Relaxed)
    )
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    let mut g = LIST.lock();
    g.clear();
    LEN.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn snapshot_for_test() -> Vec<Owed> {
    LIST.lock().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The list is one for the process: these tests share it, one lock.
    static SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn owed_parts_are_taken_where_a_binding_reads_them() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x1000, 0x3000), (0x5000, 0x6000)], 0));
        assert!(any());
        // A binding over part of the first range takes that part only.
        assert_eq!(take(0x2000, 0x800), vec![Owed { base: 0x2000, end: 0x2800, v: 0 }]);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x2000, v: 0 }, Owed { base: 0x2800, end: 0x3000, v: 0 }, Owed { base: 0x5000, end: 0x6000, v: 0 }]);
        // Across ranges.
        assert_eq!(take(0x2c00, 0x3000), vec![Owed { base: 0x2c00, end: 0x3000, v: 0 }, Owed { base: 0x5000, end: 0x5c00, v: 0 }]);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x2000, v: 0 }, Owed { base: 0x2800, end: 0x2c00, v: 0 }, Owed { base: 0x5c00, end: 0x6000, v: 0 }]);
        // Nothing there: nothing taken.
        assert!(take(0x8000, 0x100).is_empty());
        reset_for_test();
    }

    #[test]
    fn a_later_store_settles_and_a_later_fill_replaces() {
        let _s = SERIAL.lock();
        reset_for_test();
        assert!(owe(&[(0x1000, 0x2000)], 0));
        settle(0x1800, 0x1000);
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x1800, v: 0 }]);
        // A later fill with another value over it: its value is owed.
        assert!(owe(&[(0x1400, 0x1c00)], 7));
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x1400, v: 0 }, Owed { base: 0x1400, end: 0x1c00, v: 7 }]);
        // Touching ranges of one value merge.
        assert!(owe(&[(0x1c00, 0x2000)], 7));
        assert_eq!(snapshot_for_test(), vec![Owed { base: 0x1000, end: 0x1400, v: 0 }, Owed { base: 0x1400, end: 0x2000, v: 7 }]);
        settle(0, 0x10000);
        assert!(!any());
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
    fn too_many_ranges_are_refused_and_stored_by_the_caller() {
        let _s = SERIAL.lock();
        reset_for_test();
        let parts: Vec<(u64, u64)> = (0..MAX_RANGES as u64).map(|i| (i * 0x100, i * 0x100 + 0x80)).collect();
        assert!(owe(&parts, 0));
        assert!(!owe(&[(0x100000, 0x100100)], 0));
        assert_eq!(snapshot_for_test().len(), MAX_RANGES);
        reset_for_test();
    }
}
