//! How far a module's translation has got, for a start screen to show (the runtime's
//! `startprogress`): the units of pass 2 emitted so far out of all of them, and which attempt
//! (a module over 128 MiB of translation is emitted again with its far targets dispatched).

use std::sync::atomic::{AtomicU64, Ordering};

static DONE: AtomicU64 = AtomicU64::new(0);
static TOTAL: AtomicU64 = AtomicU64::new(0);
static ATTEMPT: AtomicU64 = AtomicU64::new(0);

/// A translation's pass 2 begins (again, on a later attempt) over `total` units.
pub(crate) fn begin(total: usize, attempt: u64) {
    DONE.store(0, Ordering::Relaxed);
    TOTAL.store(total as u64, Ordering::Relaxed);
    ATTEMPT.store(attempt, Ordering::Relaxed);
}

pub(crate) fn unit_done() {
    DONE.fetch_add(1, Ordering::Relaxed);
}

/// (units emitted, units in all, attempt from 0); `total` 0 while none is under way.
pub fn get() -> (u64, u64, u64) {
    (DONE.load(Ordering::Relaxed), TOTAL.load(Ordering::Relaxed), ATTEMPT.load(Ordering::Relaxed))
}

/// Held by a translation: dropped when it is over (made or failed).
pub(crate) struct Over;

impl Drop for Over {
    fn drop(&mut self) {
        TOTAL.store(0, Ordering::Relaxed);
    }
}
