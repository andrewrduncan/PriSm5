//! How far the title's CPU may run ahead of our graphics command processor.
//!
//! On a PS5 the command processor reads a submission almost as soon as the title makes it: the
//! title's CPU and the GPU front end are never far apart, and titles are written for that. A title
//! that builds frame N+1 while the GPU draws frame N may reuse memory that frame N's command
//! buffers name (descriptor tables, constant blocks) once its own frame logic says frame N is
//! under way, because on the console the GPU has long since read what it needed.
//!
//! Our command processors run on threads of their own and can start a submission 30-50 ms after it
//! was made (they record and submit host GPU work, and wait on it, as they go). The title then
//! runs frames ahead of them and rewrites memory our CP has not read yet for an earlier frame.
//! Astro's tiled-lighting pass read a reused constant block's floats as a loop count that way, and
//! the GPU device was lost.
//!
//! The rule, a translation of the console's timing (not a fix for one title): at each frame
//! boundary on the title's CPU, the title waits until the graphics command processor has finished
//! the submissions made before the previous boundary. The title so stays at most about a frame
//! ahead of our command processor, as it is of a PS5's. The wait is bounded (`DS_PACE_MS`), so a
//! title whose GPU work waits on its CPU loses at most that much time and never deadlocks.
//!
//! The frame boundary is `sceAgcSuspendPoint` (a title calls it once a frame), or, for titles that
//! never call it, the flip the title submits (`sceAgcDcbSetFlip`, `sceAgcAcbSetFlip` when it
//! records the flip into a command buffer, `sceVideoOutSubmitFlip`). Once a title called
//! `sceAgcSuspendPoint`, flips are not boundaries.
//!
//! `DS_PACE_MS=<ms>` (also `DS_SUSPEND_THROTTLE=<ms>`): the bound, 1000 ms by default; `=0` turns it off.
//! The bound is a safety timeout, not a pacing window: a wait that times out lets the title past a
//! boundary while our CP still lags, which is the race the rule exists to stop. Astro (2026-12-12,
//! 150 s): with 50 ms, 34 of 6600 boundaries timed out (CP lag up to 129 ms) and the tiled-lighting
//! ray-march loops read a reused constant block's float (1.3) as their step count (loop watchdog
//! stops on 0x500a9c400, 0x500ac0c00); with 1000 ms none timed out, no stops, the same 20 ms mean
//! wait and the same progress. The summary
//! (every 600 boundaries, also when off) gives the waits and how long after a submission was made
//! the graphics CP starts it (its lag).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    SuspendPoint,
    Flip,
}

fn max_wait() -> Option<Duration> {
    static MAX: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let v = std::env::var("DS_PACE_MS").or_else(|_| std::env::var("DS_SUSPEND_THROTTLE")).ok();
        let ms = v.and_then(|v| v.parse::<u64>().ok()).unwrap_or(1000);
        (ms > 0).then(|| Duration::from_millis(ms))
    })
}

static SUSPEND_POINTS: AtomicBool = AtomicBool::new(false);
static PREV: AtomicU64 = AtomicU64::new(0);
/// [boundaries, of them waited, of them timed out, µs waited]
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Graphics submissions started, and the µs from submit to start (sum, max since the last
/// summary).
static LAG: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The graphics command processor starts a submission made `lag` ago.
pub fn started(lag: Duration) {
    let us = lag.as_micros() as u64;
    LAG[0].fetch_add(1, Ordering::Relaxed);
    LAG[1].fetch_add(us, Ordering::Relaxed);
    LAG[2].fetch_max(us, Ordering::Relaxed);
}

/// A frame boundary on the title's CPU (see the module notes).
pub fn boundary(kind: Boundary) {
    match kind {
        Boundary::SuspendPoint => SUSPEND_POINTS.store(true, Ordering::Relaxed),
        Boundary::Flip if SUSPEND_POINTS.load(Ordering::Relaxed) => return,
        Boundary::Flip => {}
    }
    let q = super::queue(super::GFX);
    let target = PREV.swap(q.submitted.load(Ordering::SeqCst), Ordering::SeqCst);
    let n = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    super::shaderpause::boundary(|| q.done.load(Ordering::SeqCst) < target);
    // (Off: the boundaries and the lag are still counted and logged.)
    if let Some(max) = max_wait().filter(|_| q.done.load(Ordering::SeqCst) < target) {
        let t0 = std::time::Instant::now();
        let mut g = q.pending.lock();
        while q.done.load(Ordering::SeqCst) < target && t0.elapsed() < max {
            q.done_cv.wait_for(&mut g, Duration::from_millis(1));
        }
        drop(g);
        STATS[1].fetch_add(1, Ordering::Relaxed);
        if q.done.load(Ordering::SeqCst) < target {
            STATS[2].fetch_add(1, Ordering::Relaxed);
        }
        STATS[3].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    if n % 600 == 0 {
        let s: Vec<u64> = STATS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
        let started = LAG[0].swap(0, Ordering::Relaxed);
        let sum = LAG[1].swap(0, Ordering::Relaxed);
        let lag_max = LAG[2].swap(0, Ordering::Relaxed);
        crate::info!(
            "pace: {} frame boundaries ({}), {} waited ({} timed out), {:.1} ms waited a boundary; graphics CP lag: {:.1} ms mean, {:.1} ms max over {started} submissions",
            s[0],
            if SUSPEND_POINTS.load(Ordering::Relaxed) { "suspend points" } else { "flips" },
            s[1],
            s[2],
            s[3] as f64 / 1000.0 / s[0].max(1) as f64,
            sum as f64 / 1000.0 / started.max(1) as f64,
            lag_max as f64 / 1000.0
        );
    }
}
