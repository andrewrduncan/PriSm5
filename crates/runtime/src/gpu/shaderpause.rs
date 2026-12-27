//! `DS_SHADER_PAUSE=1` (off by default): the title stands still while its shaders are made.
//!
//! A scene that needs many new pipelines at once holds the graphics command processor up for
//! seconds. The title's CPU goes on (`pace`'s wait is bounded), its scenes follow its clock and
//! its sound, and what they showed meanwhile is never seen (GTA VI's opening on a Mac, 2026-12-27:
//! 17 s of it in one frame). A PS5 suspends a title at `sceAgcSuspendPoint`, once a frame: there
//! the title's thread waits here, its clock stopped (`time::stop_clock`: process time, clocks, the
//! TSC, translated `rdtsc` included) and the mixer silent, until the shader queues are empty; then
//! both go on from where they stood. The title is told nothing (no suspend or resume event). Its
//! other threads run on, at a clock that stands still.
//!
//! Each pause is bounded (`LONGEST`), and one that hit the bound is not followed by another for
//! `REST`: work that never ends does not stop the title for good.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The command processor may be this far behind at a boundary with shaders waiting before the
/// title is stopped.
const PATIENCE: Duration = Duration::from_millis(50);
/// This many jobs waiting stop the title though the command processor keeps up (draws are left
/// out while their pipelines are made).
const MANY: u64 = 16;
/// The queues must be empty this long: one frame's shaders lead to more.
const QUIET: Duration = Duration::from_millis(100);
const LONGEST: Duration = Duration::from_secs(60);
const REST: Duration = Duration::from_secs(10);

static PAUSED: AtomicBool = AtomicBool::new(false);

/// Whether the title stands still now (the mixer is silent then).
pub fn paused() -> bool {
    PAUSED.load(Ordering::Acquire)
}

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SHADER_PAUSE").is_ok_and(|v| v == "1"))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// The title goes on (`true`: the bound was hit).
    Go(bool),
    Wait,
    /// The title waits and its clock stands still.
    Stop,
}

/// One boundary's wait: since when, since when stopped, since when nothing is waiting.
struct Hold {
    came: Instant,
    stopped: Option<Instant>,
    quiet: Option<Instant>,
}

impl Hold {
    fn step(&mut self, now: Instant, work: u64, behind: bool) -> Step {
        let Some(stopped) = self.stopped else {
            if work == 0 || !behind && work < MANY {
                return Step::Go(false);
            }
            if work < MANY && now - self.came < PATIENCE {
                return Step::Wait;
            }
            self.stopped = Some(now);
            return Step::Stop;
        };
        if now - stopped >= LONGEST {
            return Step::Go(true);
        }
        if work > 0 {
            self.quiet = None;
            return Step::Stop;
        }
        if now - *self.quiet.get_or_insert(now) >= QUIET { Step::Go(false) } else { Step::Stop }
    }
}

/// A frame boundary on the title's thread; `behind`: whether the command processor still has the
/// frame before to do.
pub fn boundary(behind: impl Fn() -> bool) {
    static REST_UNTIL: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
    if !on() || REST_UNTIL.lock().is_some_and(|t| Instant::now() < t) {
        return;
    }
    let mut h = Hold { came: Instant::now(), stopped: None, quiet: None };
    let (mut most, mut mine) = (0, false);
    let hit = loop {
        let work = crate::shaderprog::waiting();
        most = most.max(work);
        match h.step(Instant::now(), work, behind()) {
            Step::Go(hit) => break hit,
            // (Another thread's boundary may have stopped the title already: that one ends it, and
            // this one stops it again if it still has to wait then.)
            Step::Stop if !mine && !PAUSED.swap(true, Ordering::AcqRel) => {
                mine = true;
                crate::hle::kernel::time::stop_clock();
            }
            _ => {}
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let Some(t) = h.stopped else { return };
    if mine {
        crate::hle::kernel::time::run_clock();
        PAUSED.store(false, Ordering::Release);
    }
    if hit {
        *REST_UNTIL.lock() = Some(Instant::now() + REST);
    }
    crate::info!("shader pause: the title stood still for {:.2} s, up to {most} shader jobs waiting{}", t.elapsed().as_secs_f64(), if hit { "; ended at its limit" } else { "" });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, ms: u64) -> Instant {
        t0 + Duration::from_millis(ms)
    }

    #[test]
    fn a_title_that_waits_for_no_shader_goes_on() {
        let t = Instant::now();
        let mut h = Hold { came: t, stopped: None, quiet: None };
        assert_eq!(h.step(t, 0, true), Step::Go(false), "behind, but not for shaders");
        assert_eq!(h.step(t, MANY - 1, false), Step::Go(false), "a few made beside a picture that keeps up");
    }

    #[test]
    fn it_stops_after_the_patience_and_goes_on_once_the_queues_stay_empty() {
        let t = Instant::now();
        let mut h = Hold { came: t, stopped: None, quiet: None };
        assert_eq!(h.step(t, 1, true), Step::Wait);
        assert_eq!(h.step(at(t, 50), 1, true), Step::Stop);
        assert_eq!(h.step(at(t, 500), 0, true), Step::Stop);
        assert_eq!(h.step(at(t, 550), 3, true), Step::Stop, "more came: the quiet starts again");
        assert_eq!(h.step(at(t, 620), 0, true), Step::Stop);
        assert_eq!(h.step(at(t, 719), 0, true), Step::Stop);
        assert_eq!(h.step(at(t, 720), 0, true), Step::Go(false), "though the command processor may wait for the title");
    }

    #[test]
    fn many_jobs_stop_it_at_once_and_the_bound_ends_it() {
        let t = Instant::now();
        let mut h = Hold { came: t, stopped: None, quiet: None };
        assert_eq!(h.step(t, MANY, false), Step::Stop);
        assert_eq!(h.step(at(t, 59_999), MANY, false), Step::Stop);
        assert_eq!(h.step(at(t, 60_000), MANY, false), Step::Go(true));
    }
}
