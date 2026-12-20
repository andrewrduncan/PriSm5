//! The memory table's lock (`mem::MEM`) and, with `DS_MEM_HOLDS=1` (diagnosis), who holds it how
//! long and who waits for it.
//!
//! GTA VI remaps memory ~900 times a second while it streams. A recording thread's lookups were
//! then seen to take whole multiples of 1.35 ms (v159a, 2026-12-19): turns behind another holder.

use parking_lot::{Mutex, MutexGuard};
use std::collections::HashMap;
use std::panic::Location;
use std::time::{Duration, Instant};

type Site = &'static Location<'static>;

/// Optional diagnostic callbacks, used only for a contended lock when the hold census is off.
struct WaitTrace {
    on: fn() -> bool,
    note: fn(u64, Site),
}

pub struct Lock<T>(Mutex<T>, Option<WaitTrace>);

pub struct Guard<'a, T> {
    g: MutexGuard<'a, T>,
    since: Option<(Instant, Site)>,
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_MEM_HOLDS").is_ok_and(|v| v == "1"))
}

impl<T> Lock<T> {
    pub const fn new(t: T) -> Lock<T> {
        Lock(Mutex::new(t), None)
    }

    pub const fn with_wait_trace(t: T, on: fn() -> bool, note: fn(u64, &'static Location<'static>)) -> Lock<T> {
        Lock(Mutex::new(t), Some(WaitTrace { on, note }))
    }

    #[track_caller]
    #[inline]
    pub fn lock(&self) -> Guard<'_, T> {
        if !on() {
            if let Some(g) = self.0.try_lock() {
                return Guard { g, since: None };
            }
            // (A wait, named on the GPU timeline with its caller when that is on: the compute
            // queues' dispatches blocked 5-20 ms with nothing named while GTA VI's streaming held
            // this lock, 2026-12-20.)
            let trace = self.1.as_ref().filter(|trace| (trace.on)()).map(|trace| (Instant::now(), trace.note));
            let g = self.0.lock();
            if let Some((t, note_wait)) = trace {
                let us = t.elapsed().as_micros() as u64;
                if us >= 20 {
                    note_wait(us, Location::caller());
                }
            }
            return Guard { g, since: None };
        }
        let site = Location::caller();
        let g = self.0.try_lock().unwrap_or_else(|| {
            let t = Instant::now();
            let g = self.0.lock();
            note(&WAITS, site, t.elapsed());
            g
        });
        Guard { g, since: Some((Instant::now(), site)) }
    }

    #[track_caller]
    #[inline]
    pub fn try_lock(&self) -> Option<Guard<'_, T>> {
        let site = Location::caller();
        self.0.try_lock().map(|g| Guard { g, since: on().then(|| (Instant::now(), site)) })
    }

    #[track_caller]
    #[inline]
    pub fn try_lock_for(&self, d: Duration) -> Option<Guard<'_, T>> {
        let site = Location::caller();
        self.0.try_lock_for(d).map(|g| Guard { g, since: on().then(|| (Instant::now(), site)) })
    }
}

impl<T> std::ops::Deref for Guard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.g
    }
}

impl<T> std::ops::DerefMut for Guard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.g
    }
}

impl<T> Drop for Guard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        if let Some((t, site)) = self.since {
            note(&HOLDS, site, t.elapsed());
        }
    }
}

/// By caller: [times, ns in all, the longest, those of 1 ms or more].
type Census = Mutex<Option<HashMap<(&'static str, u32), [u64; 4]>>>;
static HOLDS: Census = Mutex::new(None);
static WAITS: Census = Mutex::new(None);
/// Steps of the mapping changes made under the lock, by name (line 0).
static STEPS: Census = Mutex::new(None);

/// The start of a step (`step`); None without `DS_MEM_HOLDS=1`.
#[inline]
pub fn begin() -> Option<Instant> {
    on().then(Instant::now)
}

/// Counts the step `name`, begun at `t`, and begins the next.
#[inline]
pub fn step(t: &mut Option<Instant>, name: &'static str) {
    if let Some(s) = t {
        add(&STEPS, (name, 0), s.elapsed());
        *s = Instant::now();
    }
}

fn note(c: &Census, site: Site, d: Duration) {
    add(c, (site.file(), site.line()), d);
}

fn add(c: &Census, key: (&'static str, u32), d: Duration) {
    let ns = d.as_nanos() as u64;
    let mut g = c.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(key).or_default();
    *e = [e[0] + 1, e[1] + ns, e[2].max(ns), e[3] + (ns >= 1_000_000) as u64];
}

fn part(c: &Census) -> String {
    let mut v: Vec<((&str, u32), [u64; 4])> = c.lock().as_ref().map(|m| m.iter().map(|(k, x)| (*k, *x)).collect()).unwrap_or_default();
    v.sort_by(|a, b| b.1[1].cmp(&a.1[1]).then(a.0.cmp(&b.0)));
    let all: u64 = v.iter().map(|x| x.1[1]).sum();
    let list: Vec<String> = v
        .iter()
        .take(12)
        .map(|((f, l), x)| format!("{}:{l} {} ms ({} times, longest {} us, {} of 1 ms or more)", f.rsplit(['/', '\\']).next().unwrap_or(f), x[1] / 1_000_000, x[0], x[2] / 1000, x[3]))
        .collect();
    format!("{} ms: {}", all / 1_000_000, list.join(", "))
}

/// Status line ("" without `DS_MEM_HOLDS=1`).
pub fn status() -> String {
    if !on() {
        return String::new();
    }
    format!("    the memory table's lock (`DS_MEM_HOLDS`): held {}; waited for {}; steps of mapping changes {}\n", part(&HOLDS), part(&WAITS), part(&STEPS))
}

/// Clears the counts (`profile reset`).
pub fn reset() {
    *HOLDS.lock() = None;
    *WAITS.lock() = None;
    *STEPS.lock() = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_census_lists_the_longest_first() {
        static C: Census = Mutex::new(None);
        let a = Location::caller();
        note(&C, a, Duration::from_micros(300));
        note(&C, a, Duration::from_millis(2));
        let b = Location::caller();
        note(&C, b, Duration::from_millis(5));
        let s = part(&C);
        assert!(s.starts_with("7 ms: "), "{s}");
        assert!(s.contains("5 ms (1 times, longest 5000 us, 1 of 1 ms or more), "), "{s}");
        assert!(s.ends_with("2 ms (2 times, longest 2000 us, 1 of 1 ms or more)"), "{s}");
    }

    #[test]
    fn the_lock_locks() {
        let l = Lock::new(1);
        {
            let mut g = l.lock();
            *g += 1;
            assert!(l.try_lock().is_none());
        }
        assert_eq!(*l.lock(), 2);
    }
}
