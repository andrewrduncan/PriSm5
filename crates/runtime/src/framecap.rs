//! The Automatic frame rate limit (PC setting Frame Rate Limit, option Automatic): 60 when the
//! machine holds it, else 30, for even pacing instead of an uneven rate between them.
//!
//! The vblank thread reports each flip shown (`shown`) and the time a finished frame waited for
//! its place on the limit's line (`ready_waited`). A frame's work is the time between flips less
//! that wait: what the frame took, whatever the limit.
//! - At 60: a 5 s window under 52 fps sets the cap to 30.
//! - At 30, held at least 10 s: a 10 s window whose frames' work has a median under 14.5 ms and
//!   a 90th percentile under 16.5 ms starts a trial of 60. The work is only a hint (frames queued
//!   ahead wait ready even when the machine is slower), so the trial decides: 3 s at 60, kept at
//!   57 fps or more, else back to 30 at once and the next trial only after twice as long (20 s,
//!   then up to 10 min; a kept trial resets it).
//! - A gap of 250 ms or more between flips (loading, a hitch) or a movie starts the window anew.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

static AUTO: AtomicBool = AtomicBool::new(false);
/// Nanoseconds a finished frame waited for the limit's line since the last flip.
static READY_WAIT_NS: AtomicU64 = AtomicU64::new(0);

const DOWN_WINDOW: Duration = Duration::from_secs(5);
const DOWN_FPS: f64 = 52.0;
const UP_WINDOW: Duration = Duration::from_secs(10);
const UP_MEDIAN_MS: f64 = 14.5;
const UP_P90_MS: f64 = 16.5;
const HOLD: Duration = Duration::from_secs(10);
const TRIAL: Duration = Duration::from_secs(3);
const TRIAL_FPS: f64 = 57.0;
const BACKOFF: Duration = Duration::from_secs(20);
const BACKOFF_MAX: Duration = Duration::from_secs(600);
const GAP: Duration = Duration::from_millis(250);

struct State {
    /// The cap chosen (30 or 60).
    cap: u32,
    since: Instant,
    hold: Duration,
    /// At 60 on trial (`TRIAL`), and the wait before the next trial.
    trial: bool,
    backoff: Duration,
    window_start: Option<Instant>,
    last_flip: Option<Instant>,
    flips: u32,
    /// Work per frame in the window (ms), at 30.
    work: Vec<f32>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Automatic on or off (`pcsettings::apply`). On, it starts at 60.
pub fn set_auto(on: bool) {
    let was = AUTO.swap(on, Ordering::Relaxed);
    if on && !was {
        *STATE.lock() = Some(State { cap: 60, since: Instant::now(), hold: HOLD, trial: false, backoff: BACKOFF, window_start: None, last_flip: None, flips: 0, work: Vec::new() });
        apply(60);
        crate::info!("frame rate limit: Automatic (60 fps while it is held, else 30)");
    } else if !on {
        *STATE.lock() = None;
    }
}

pub fn auto() -> bool {
    AUTO.load(Ordering::Relaxed)
}

/// The vblank thread slept `d` with a finished frame waiting for the limit's line.
#[inline]
pub fn ready_waited(d: Duration) {
    if auto() {
        READY_WAIT_NS.fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
    }
}

/// A flip was shown at `now`.
pub fn shown(now: Instant) {
    if !auto() {
        return;
    }
    let waited = Duration::from_nanos(READY_WAIT_NS.swap(0, Ordering::Relaxed));
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    let interval = s.last_flip.map(|t| now.saturating_duration_since(t));
    s.last_flip = Some(now);
    let restart = interval.is_none_or(|i| i >= GAP) || crate::thread::movie_playing();
    if restart || s.window_start.is_none() {
        s.window_start = Some(now);
        s.flips = 0;
        s.work.clear();
        return;
    }
    s.flips += 1;
    let work = interval.unwrap().saturating_sub(waited);
    s.work.push(work.as_secs_f32() * 1000.0);
    let start = s.window_start.unwrap();
    let span = now.saturating_duration_since(start);
    let held = now.saturating_duration_since(s.since) >= s.hold;
    let fps = s.flips as f64 / span.as_secs_f64().max(1e-3);
    let (next, windowed) = if s.trial {
        // The trial: kept, or back to 30 at once.
        if span >= TRIAL {
            s.trial = false;
            if fps >= TRIAL_FPS {
                s.backoff = BACKOFF;
                s.hold = HOLD;
                crate::info!("frame rate limit (Automatic): 60 fps kept ({fps:.1} fps on trial)");
                (None, true)
            } else {
                let b = s.backoff;
                s.hold = b;
                s.backoff = (b * 2).min(BACKOFF_MAX);
                (Some((30, format!("{fps:.1} fps on trial; the next trial in {} s at the earliest", b.as_secs()))), true)
            }
        } else {
            (None, false)
        }
    } else if s.cap == 60 {
        (span >= DOWN_WINDOW && held && fps < DOWN_FPS).then(|| (30, format!("{fps:.1} fps over {:.0} s", span.as_secs_f64()))).map_or((None, span >= DOWN_WINDOW), |n| (Some(n), true))
    } else if span >= UP_WINDOW {
        let mut w = s.work.clone();
        w.sort_by(|a, b| a.total_cmp(b));
        let (median, p90) = (w[w.len() / 2] as f64, w[(w.len() * 9 / 10).min(w.len() - 1)] as f64);
        if held && median < UP_MEDIAN_MS && p90 < UP_P90_MS {
            s.trial = true;
            (Some((60, format!("a trial: frames' work {median:.1} ms median, {p90:.1} ms at the 90th percentile"))), true)
        } else {
            (None, true)
        }
    } else {
        (None, false)
    };
    if windowed {
        s.window_start = Some(now);
        s.flips = 0;
        s.work.clear();
    }
    if let Some((cap, why)) = next {
        s.cap = cap;
        s.since = now;
        drop(g);
        apply(cap);
        crate::info!("frame rate limit (Automatic): {cap} fps ({why})");
    }
}

fn apply(cap: u32) {
    crate::gpu::tune::set_default("frame_cap", if cap == 30 { 30 } else { 0 });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(t: &mut Instant, until: Instant, every: Duration, wait: Duration) {
        while *t < until {
            *t += every;
            ready_waited(wait);
            shown(*t);
        }
    }

    #[test]
    fn automatic_drops_to_30_and_tries_60() {
        set_auto(true);
        let t0 = Instant::now();
        let mut t = t0;
        let s = Duration::from_secs;
        // 40 fps, frames shown as soon as they are ready: held 10 s, then 30.
        run(&mut t, t0 + s(16), Duration::from_millis(25), Duration::ZERO);
        assert_eq!(crate::gpu::tune::frame_cap(), 30);
        // At 30 with frames waiting ready, then 40 fps on the trial: back to 30.
        let thirty = Duration::from_micros(33_333);
        let ready = Duration::from_micros(25_333);
        while crate::gpu::tune::frame_cap() == 30 && t < t0 + s(60) {
            { let u = t + thirty; run(&mut t, u, thirty, ready); }
        }
        assert_eq!(crate::gpu::tune::frame_cap(), 0, "a trial of 60");
        { let u = t + s(4); run(&mut t, u, Duration::from_millis(25), Duration::ZERO); }
        assert_eq!(crate::gpu::tune::frame_cap(), 30, "the trial failed");
        // No trial before the backoff (20 s), then one that holds 60: kept.
        { let u = t + s(15); run(&mut t, u, thirty, ready); }
        assert_eq!(crate::gpu::tune::frame_cap(), 30);
        while crate::gpu::tune::frame_cap() == 30 && t < t0 + s(200) {
            { let u = t + thirty; run(&mut t, u, thirty, ready); }
        }
        assert_eq!(crate::gpu::tune::frame_cap(), 0);
        { let u = t + s(8); run(&mut t, u, Duration::from_micros(16_683), Duration::ZERO); }
        assert_eq!(crate::gpu::tune::frame_cap(), 0, "the trial kept");
        set_auto(false);
    }
}
