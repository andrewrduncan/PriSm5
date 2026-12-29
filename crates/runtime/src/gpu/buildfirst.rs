//! Build programs handed over by the title before its clock goes on.
//!
//! The inventory and guesses belong to `precompile`; this module only owns scheduling. A real
//! dispatch still chooses its actual spec. The setting does not disable `shaderpause`'s guard.
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const SPARE: u64 = 4 << 30;
const POLL: Duration = Duration::from_millis(50);
const QUIET: Duration = Duration::from_millis(250);
static STARTED: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
static SKIPPED: AtomicBool = AtomicBool::new(false);

fn setting(env: Option<&str>, chosen: Option<&str>) -> bool {
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => chosen.unwrap_or("on") == "on",
    }
}

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let chosen = crate::hdr::advanced_file().and_then(|f| dsconfig::advanced::BUILD_SHADERS_FIRST.chosen_in(&f).map(str::to_string));
        setting(std::env::var("DS_BUILD_SHADERS_FIRST").ok().as_deref(), chosen.as_deref())
    })
}

pub fn held() -> bool { HELD.load(Ordering::Acquire) }

/// A reservation includes translation and the driver's expansion; native SPIR-V permits still
/// apply. Code words are only a conservative scheduling estimate, never part of a shader key.
fn reservation(words: usize) -> u64 {
    (512u64 << 20).saturating_add((words as u64).saturating_mul(32 << 10))
}

fn admits(active: usize, reserved: u64, need: u64, free: Option<u64>, threads: usize) -> bool {
    active < threads && free.is_some_and(|f| SPARE.checked_add(reserved).and_then(|n| n.checked_add(need)).is_some_and(|n| f >= n))
}

/// State under the admission lock. Skip and dequeue share it: once skipped, no new whole-machine
/// admission is possible. Already-admitted compiler calls finish safely.
struct Batch<T> {
    jobs: VecDeque<(T, u64)>,
    active: usize,
    reserved: u64,
    done: usize,
    total: usize,
    failed: usize,
    skipped: bool,
}

impl<T> Batch<T> {
    fn new(jobs: impl IntoIterator<Item = (T, u64)>) -> Self {
        let jobs: VecDeque<_> = jobs.into_iter().collect();
        Self { total: jobs.len(), jobs, active: 0, reserved: 0, done: 0, failed: 0, skipped: false }
    }
    fn take(&mut self, free: Option<u64>, threads: usize, demanded: bool) -> Option<(T, u64)> {
        if self.skipped && demanded { return None; }
        let need = self.jobs.front()?.1;
        if !admits(self.active, self.reserved, need, free, if self.skipped { 1 } else { threads }) { return None; }
        let item = self.jobs.pop_front()?;
        self.active += 1;
        self.reserved += need;
        Some(item)
    }
    fn finish(&mut self, need: u64, failed: bool) {
        self.active -= 1;
        self.reserved -= need;
        self.done += 1;
        self.failed += usize::from(failed);
    }
    fn drained(&self) -> bool { self.jobs.is_empty() && self.active == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_on_and_environment_wins() {
        assert!(setting(None, None));
        assert!(setting(None, Some("on")));
        assert!(!setting(None, Some("off")));
        assert!(!setting(Some("0"), Some("on")));
        assert!(setting(Some("1"), Some("off")));
    }
    #[test]
    fn admission_keeps_four_gib_and_accounts_in_flight_reservations() {
        let need = reservation(1000);
        let mut b = Batch::new([(1, need), (2, need)]);
        assert!(b.take(None, 16, false).is_none());
        assert!(b.take(Some(SPARE + need - 1), 16, false).is_none());
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((1, need)));
        assert!(b.take(Some(SPARE + need), 16, false).is_none());
        assert!(b.take(Some(u64::MAX), 1, false).is_none());
        b.finish(need, false);
        assert_eq!(b.take(Some(SPARE + need), 16, false), Some((2, need)));
        b.finish(need, true);
        assert!(b.drained());
        assert_eq!((b.done, b.total, b.failed), (2, 2, 1));
    }
    #[test]
    fn skip_stops_new_parallel_admission_and_foreground_demand_stops_background() {
        let mut b = Batch::new([(1, 100), (2, 100), (3, 100)]);
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 1);
        b.skipped = true;
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "in-flight finishes first");
        b.finish(100, false);
        assert!(b.take(Some(u64::MAX), 16, true).is_none());
        assert_eq!(b.take(Some(u64::MAX), 16, false).unwrap().0, 2);
        assert!(b.take(Some(u64::MAX), 16, false).is_none(), "only one background job");
    }
    #[test]
    fn empty_or_kept_list_needs_no_hold_and_overflow_cannot_admit() {
        assert!(Batch::<u8>::new([]).drained());
        assert!(!admits(0, u64::MAX, 1, Some(u64::MAX), 16));
        assert!(!admits(0, 0, reservation(usize::MAX), Some(u64::MAX), 16));
    }
}
