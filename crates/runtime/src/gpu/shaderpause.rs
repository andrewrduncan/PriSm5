//! `DS_SHADER_PAUSE=1` (off by default): the title's time stands still while a frame waits for
//! shaders.
//!
//! A scene that needs many new pipelines at once holds the picture up for seconds. Its clock and
//! its sound go on, the scene follows them, and what it showed meanwhile is never seen (GTA VI's
//! opening on a Mac, 2026-12-27: 17 s of it in one frame). So once a frame is `LATE` and shader
//! jobs wait, the title's clock stops (`time::stop_clock`: process time, clocks, the TSC,
//! translated `rdtsc` included) and the mixer is silent; both go on from where they stood at the
//! next frame, or once no shader has waited for `QUIET`. The shader box says so (`shaderprog`).
//! (Not for every late frame: GTA VI's loading screen waits for its clock before it shows the next
//! one, and stood still until the bound.)
//!
//! The title's threads are not stopped: the one that makes frames waits for the GPU by itself
//! then. (Stopping it at `sceAgcSuspendPoint` never happened: GTA VI waits for its last frame
//! before it gets there, so the command processor was never behind at any of 1,200 of them.) The
//! title is told nothing.
//!
//! Each pause is bounded (`LONGEST`), and one that hit the bound is not followed by another for
//! `REST`: a title that waits for its clock before the next frame does not wait for good.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A frame this late stops the clock: the most time the title sees one take.
const LATE: Duration = Duration::from_millis(100);
/// No shader waiting for this long, and the clock goes on though no frame came.
const QUIET: Duration = Duration::from_millis(250);
const LONGEST: Duration = Duration::from_secs(60);
const REST: Duration = Duration::from_secs(10);

static PAUSED: AtomicBool = AtomicBool::new(false);

/// Whether the title's time stands still now (the mixer is silent then).
pub fn paused() -> bool {
    PAUSED.load(Ordering::Acquire)
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SHADER_PAUSE").is_ok_and(|v| v == "1"))
}

/// Opt-in clock samples for comparing a shader wait with the time the title sees.
/// Sampling is independent of whether shader pauses are enabled.
fn trace_clock() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_CLOCK_TRACE").is_ok_and(|v| v == "1")) {
        return;
    }
    static LAST: parking_lot::Mutex<Option<(Instant, bool)>> = parking_lot::Mutex::new(None);
    let now = Instant::now();
    let stopped = paused();
    let mut last = LAST.lock();
    if last.is_some_and(|(at, was)| was == stopped && now.duration_since(at) < Duration::from_millis(250)) {
        return;
    }
    *last = Some((now, stopped));
    drop(last);
    crate::info!("guest clock: flip {} guest_us {} shader_paused {}", crate::gpu::FRAMES.load(Ordering::Relaxed), crate::hle::kernel::time::guest_time_us(), stopped);
}

#[derive(Default)]
struct Pause {
    since: Option<Instant>,
    /// When a reason to stand still was last seen.
    needed: Option<Instant>,
    rest_until: Option<Instant>,
}

#[derive(Debug, PartialEq)]
enum Turn {
    Stop,
    /// How long it stood still, and whether the bound ended it.
    Go(Duration, bool),
}

impl Pause {
    /// `late`: how long the title's last frame has been up; `reason`: whether shaders wait.
    fn step(&mut self, now: Instant, late: Duration, reason: bool) -> Option<Turn> {
        let Some(since) = self.since else {
            if late < LATE || !reason || self.rest_until.is_some_and(|t| now < t) {
                return None;
            }
            (self.since, self.needed) = (Some(now), Some(now));
            return Some(Turn::Stop);
        };
        if reason {
            self.needed = Some(now);
        }
        let hit = now - since >= LONGEST;
        if !hit && late >= LATE && self.needed.is_some_and(|t| now - t < QUIET) {
            return None;
        }
        if hit {
            self.rest_until = Some(now + REST);
        }
        self.since = None;
        Some(Turn::Go(now - since, hit))
    }
}

/// Asked by the vblank thread at every turn, with the time since the title's last frame (0: one
/// is shown now).
pub fn tick(since_frame: Duration) {
    static PAUSE: parking_lot::Mutex<Pause> = parking_lot::Mutex::new(Pause { since: None, needed: None, rest_until: None });
    static TOTAL: parking_lot::Mutex<(u32, Duration)> = parking_lot::Mutex::new((0, Duration::ZERO));
    if !on() || since_frame < LATE && !paused() {
        trace_clock();
        return;
    }
    match PAUSE.lock().step(Instant::now(), since_frame, crate::shaderprog::waiting() > 0) {
        Some(Turn::Stop) => {
            crate::hle::kernel::time::stop_clock(crate::hle::kernel::time::Stop::Shaders);
            PAUSED.store(true, Ordering::Release);
        }
        Some(Turn::Go(d, hit)) => {
            crate::hle::kernel::time::run_clock(crate::hle::kernel::time::Stop::Shaders);
            PAUSED.store(false, Ordering::Release);
            let mut t = TOTAL.lock();
            *t = (t.0 + 1, t.1 + d);
            if d >= Duration::from_secs(1) || hit || t.0 % 100 == 0 {
                crate::info!("shader pause: the title's time stood still for {:.2} s{}; {} pauses, {:.1} s in all", d.as_secs_f64(), if hit { ", its limit" } else { "" }, t.0, t.1.as_secs_f64());
            }
        }
        None => {}
    }
    trace_clock();
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;

    #[test]
    fn a_late_frame_stops_the_clock_only_when_shaders_wait() {
        let (t, mut p) = (Instant::now(), Pause::default());
        assert_eq!(p.step(t, MS(99), true), None);
        assert_eq!(p.step(t, MS(5000), false), None);
        assert_eq!(p.step(t, MS(100), true), Some(Turn::Stop));
    }

    #[test]
    fn the_next_frame_or_quiet_queues_let_it_go_on() {
        let (t, mut p) = (Instant::now(), Pause::default());
        p.step(t, MS(100), true);
        assert_eq!(p.step(t + MS(900), MS(1000), true), None);
        assert_eq!(p.step(t + MS(916), MS(0), true), Some(Turn::Go(MS(916), false)), "a frame came");
        let u = t + MS(2000);
        assert_eq!(p.step(u, MS(100), true), Some(Turn::Stop));
        assert_eq!(p.step(u + MS(249), MS(349), false), None);
        assert_eq!(p.step(u + MS(250), MS(350), false), Some(Turn::Go(MS(250), false)), "nothing waits");
    }

    #[test]
    fn the_bound_ends_it_and_it_rests() {
        let (t, mut p) = (Instant::now(), Pause::default());
        p.step(t, MS(100), true);
        assert_eq!(p.step(t + MS(59_999), MS(60_099), true), None);
        assert_eq!(p.step(t + LONGEST, MS(60_100), true), Some(Turn::Go(LONGEST, true)));
        assert_eq!(p.step(t + LONGEST + MS(9_999), MS(70_000), true), None);
        assert_eq!(p.step(t + LONGEST + REST, MS(70_100), true), Some(Turn::Stop));
    }
}
