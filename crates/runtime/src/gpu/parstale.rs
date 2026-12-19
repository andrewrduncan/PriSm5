//! Why parallel chunks are dropped at their turn and recorded again (`DS_PAR_STALE=1`,
//! diagnosis; `par::commit`): a chunk whose reads by the CPU, or whose uploads into the mirror,
//! overlap what an earlier part of its run writes. The writes noted are whole bindings, so an
//! overlap need not be a word one wrote and the other read. Counted by reader and writer
//! program, with the ranges of the last such pair and whether forwarded copies held everything
//! the read took (its words were then the right ones).

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PAR_STALE").ok().as_deref() == Some("1"))
}

/// A chunk's read by the CPU: range, program, what for (`Exec::sync_for`), forwarded.
pub type Read = (u64, u64, u64, usize, bool);
/// A write of a run's part: range, program (0: the command processor).
pub type Write = (u64, u64, u64);

/// Chunks, the last one's ranges: the read's, the write's.
type Pair = (u64, (u64, u64), (u64, u64));
/// By what stopped them, reader, writer, what for, forwarded.
static PAIRS: Mutex<Option<HashMap<(bool, u64, u64, usize, bool), Pair>>> = Mutex::new(None);

/// The first of `reads` that meets one of `writes` (the newest such write), one not forwarded
/// before those that were.
fn culprit(reads: &[Read], writes: &[Write]) -> Option<(Read, Write)> {
    let hit = |r: &Read| r.1 > 0 && r.0.checked_add(r.1).is_some();
    let find = |fwd: bool| {
        reads.iter().filter(|r| r.4 == fwd && hit(r)).find_map(|r| writes.iter().rev().find(|w| w.0 < r.0 + r.1 && r.0 < w.0.saturating_add(w.1)).map(|w| (*r, *w)))
    };
    find(false).or_else(|| find(true))
}

/// A chunk was dropped: for its `uploads`, else for its `reads`. `writes`: the earlier parts'.
pub fn note(uploads: Option<&[(u64, u64)]>, reads: &[Read], writes: &[Write]) {
    let up: Vec<Read>;
    let r = match uploads {
        Some(u) => {
            up = u.iter().map(|&(a, e)| (a, e.saturating_sub(a), 0, 0, false)).collect();
            &up[..]
        }
        None => reads,
    };
    // (No write noted for it: a part's that kept none.)
    let (r, w) = culprit(r, writes).unwrap_or(((0, 0, 0, 0, false), (0, 0, u64::MAX)));
    let mut g = PAIRS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((uploads.is_some(), r.2, w.2, r.3, r.4)).or_default();
    *e = (e.0 + 1, (r.0, r.1), (w.0, w.1));
}

pub fn reset() {
    *PAIRS.lock() = None;
}

/// The profile report's part (empty while nothing was counted).
pub fn line() -> String {
    let g = PAIRS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    let parts: Vec<String> = v
        .iter()
        .take(24)
        .map(|((upload, reader, writer, why, fwd), (n, r, w))| {
            let what = if *upload { "an upload".to_string() } else { format!("{}{} at {reader:#x}", super::exec::SYNC_NAMES[(*why).min(5)], if *fwd { " (forwarded)" } else { "" }) };
            format!("{n} {what} over {writer:#x} (last {:#x}+{:#x} of write {:#x}+{:#x})", r.0, r.1, w.0, w.1)
        })
        .collect();
    format!("    parallel chunks dropped at their turn, read or upload over an earlier part's write: {}\n", parts.join(", "))
}

#[cfg(test)]
#[test]
fn the_read_that_was_not_forwarded_is_named() {
    let w = [(0x1000, 0x100, 7), (0x1080, 0x10, 8), (0x5000, 0x10, 9)];
    let fwd = (0x5000, 4, 1, 1, true);
    let read = (0x1084, 4, 2, 3, false);
    // The newest write there, and the read that took stale words first.
    assert_eq!(culprit(&[fwd, read], &w), Some((read, w[1])));
    assert_eq!(culprit(&[fwd], &w), Some((fwd, w[2])));
    // Ranges that only touch do not meet.
    assert_eq!(culprit(&[(0x1100, 4, 1, 1, false), (0xFFC, 4, 1, 1, false), (0x1000, 0, 1, 1, false)], &w), None);
}
