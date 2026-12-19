//! Waits for GPU work that writes over what a command reads on the CPU, and changes none of it.
//!
//! A program's buffer may be a whole pool (GTA VI's GPU heap: 174 MiB in one V#, its stores at
//! offsets only the GPU knows), and the constants the title wrote for the next dispatches lie in
//! the same pool. Then every preparation that reads them waits for all work recorded so far, to
//! find the words as they were: 3288 of 3295 waits of draws and 43440 of 47743 of dispatches in a
//! run of GTA VI (2026-12-18), ~27 ms a frame over its queues.
//!
//! So the waits are counted by the programs that read. With `tune still_reads 1` programs that
//! waited [`TRUST`] times and never found a word changed do not wait any more, but for every
//! [`CHECK`]th time, which compares again: one change, and they always wait from then on. That is a
//! guess (a program whose descriptors GPU work makes, the same each time, then one day not, reads
//! the old ones for up to `CHECK` commands), so it is off by default.

use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

const TRUST: u32 = 64;
const CHECK: u32 = 32;

#[derive(Default, Clone, Copy)]
struct Waits {
    same: u32,
    changed: u32,
    skipped: u32,
}

impl Waits {
    fn trusted(&self) -> bool {
        self.changed == 0 && self.same >= TRUST
    }
}

/// By the programs of the command (dispatch: the second 0).
static WAITS: Mutex<Option<HashMap<[u64; 2], Waits>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);

/// A command of `programs` waited for what it reads: whether the words were the `same` after.
pub fn note(programs: [u64; 2], same: bool) {
    let mut g = WAITS.lock();
    let w = g.get_or_insert_with(HashMap::new).entry(programs).or_default();
    let before = w.trusted();
    if same {
        w.same = w.same.saturating_add(1);
    } else {
        w.changed += 1;
    }
    if w.trusted() {
        ANY.store(true, Ordering::Relaxed);
    } else if before && super::tune::still_reads() {
        crate::info!("gpu: {:#x}/{:#x} found words changed after {} waits without ({} not waited): it waits from now on", programs[0], programs[1], w.same, w.skipped);
    }
}

/// Whether `programs` never found a word changed, often enough.
pub fn trusted(programs: [u64; 2]) -> bool {
    ANY.load(Ordering::Relaxed) && WAITS.lock().as_ref().and_then(|m| m.get(&programs)).is_some_and(Waits::trusted)
}

/// A command of trusted `programs` would wait: whether it does without (counted).
pub fn skip(programs: [u64; 2]) -> bool {
    let mut g = WAITS.lock();
    let Some(w) = g.as_mut().and_then(|m| m.get_mut(&programs)).filter(|w| w.trusted()) else { return false };
    w.skipped = w.skipped.wrapping_add(1);
    w.skipped % CHECK != 0
}

/// Status line: the programs that waited most, with how often the words were the same, changed,
/// and not waited for.
pub fn line() -> String {
    let mut v: Vec<([u64; 2], Waits)> = WAITS.lock().iter().flatten().map(|(k, w)| (*k, *w)).collect();
    if v.is_empty() {
        return String::new();
    }
    let trusted = v.iter().filter(|(_, w)| w.trusted()).count();
    let skipped: u64 = v.iter().map(|(_, w)| w.skipped as u64).sum();
    let all = v.len();
    v.sort_unstable_by_key(|(_, w)| std::cmp::Reverse(w.same as u64 + w.changed as u64 + w.skipped as u64));
    let top: Vec<String> = v.iter().take(24).map(|(p, w)| format!("{:#x}/{:#x} {}/{}/{}", p[0], p[1], w.same, w.changed, w.skipped)).collect();
    format!("    waits for words GPU work may write, by the programs that read them (same after the wait / changed / not waited for, `tune still_reads`): {all} programs, {trusted} never saw a change, {skipped} waits left out; {}\n", top.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_ends_the_trust() {
        let p = [0xdead_0001, 0];
        for _ in 0..TRUST {
            assert!(!trusted(p) && !skip(p));
            note(p, true);
        }
        assert!(trusted(p));
        // All but every CHECKth do without.
        assert_eq!((0..2 * CHECK).filter(|_| !skip(p)).count(), 2);
        note(p, false);
        assert!(!trusted(p) && !skip(p));
        for _ in 0..2 * TRUST {
            note(p, true);
        }
        assert!(!trusted(p), "once is enough");
    }
}
