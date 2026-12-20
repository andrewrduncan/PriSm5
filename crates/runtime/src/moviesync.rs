//! The sound held back while a movie starts, so that it stays with the picture.
//!
//! A movie moves on by at most one of its frames at each flip; its sound, when the movie has no
//! sound track of its own, is played by the title's engine in real time. On the console every
//! flip comes in time. Here a title builds its renderer during its first movie and flips take up
//! to seconds: the sound then ran 3 s and more ahead for the rest of it. So from a movie's start until its flips come
//! steadily the mix stands still for what each flip took past that limit. Not for movies with a
//! sound track ("Bink Snd"): Bink keeps those together itself. Not for a movie that begins once
//! the title's flips have been steady (`SETTLED` of them in a row): the title has started up, and
//! a movie then is part of a scene whose clock may follow the sound (GTA VI's cutscenes stood
//! still for 12.6 of their first 20 s at 14 flips a second, then jumped). `DS_MOVIE_SYNC=0`: off.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The longest time one flip moves a movie on, seconds: one frame at 30 a second (2026-12-17,
/// 37 starts of one title: counted so, its 16.0 s movie took 15.91-16.08 s in every one, where
/// the clock took 19-29 s).
const LONGEST_STEP: f64 = 1.0 / 30.0;
/// A flip that much past it is still a steady one (a title at 30 frames a second wavers by it).
const WAVER: f64 = 0.004;
/// Flips within that step that end a movie's start.
const STEADY: u32 = 30;
/// The longest a start lasts.
const LONGEST: Duration = Duration::from_secs(20);
/// Steady flips in a row after which the title has started up (5 s at 30 a second).
const SETTLED: u32 = 150;

#[derive(Clone, Copy)]
struct Start {
    began: Instant,
    last: Instant,
    steady: u32,
    running: bool,
    /// Seconds the movie stood still, and seconds of sound held back for them.
    late: f64,
    held: f64,
}

impl Start {
    fn new(now: Instant) -> Self {
        Start { began: now, last: now, steady: 0, running: true, late: 0.0, held: 0.0 }
    }

    /// What the movie has stood still since the last flip.
    fn waiting(&self, now: Instant) -> f64 {
        (now.saturating_duration_since(self.last).as_secs_f64() - LONGEST_STEP).max(0.0)
    }

    fn flip(&mut self, now: Instant) {
        if !self.running {
            return;
        }
        let late = self.waiting(now);
        self.last = now;
        self.late += late;
        self.steady = if late > WAVER { 0 } else { self.steady + 1 };
        if self.steady >= STEADY || now.saturating_duration_since(self.began) > LONGEST {
            self.running = false;
        }
    }

    /// Whether the next `seconds` of the mix are held back.
    fn hold(&mut self, now: Instant, seconds: f64) -> bool {
        let mut late = self.late;
        if self.running && now.saturating_duration_since(self.began) <= LONGEST {
            late += self.waiting(now);
        }
        let hold = late - self.held >= seconds;
        if hold {
            self.held += seconds;
        }
        hold
    }
}

static START: Mutex<Option<Start>> = Mutex::new(None);
static ON: AtomicBool = AtomicBool::new(false);
/// The last flip and the steady flips in a row up to it, kept at every flip.
static RUN: Mutex<Option<(Instant, u32)>> = Mutex::new(None);
/// Whether the title's flips have been steady `SETTLED` times in a row.
static STARTED_UP: AtomicBool = AtomicBool::new(false);

/// Counts steady flips in a row; true once the title has started up.
fn settle(run: &mut Option<(Instant, u32)>, now: Instant) -> bool {
    let n = match *run {
        Some((last, n)) if now.saturating_duration_since(last).as_secs_f64() <= LONGEST_STEP + WAVER => n + 1,
        _ => 0,
    };
    *run = Some((now, n));
    n >= SETTLED
}

/// A movie began (its Bink I/O thread).
pub fn began() {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("DS_MOVIE_SYNC").ok().as_deref() == Some("0")) {
        return;
    }
    if STARTED_UP.load(Ordering::Acquire) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::info!("movie: began after the title's flips were steady; its sound is left alone (moviesync is for a title's start)"));
        return;
    }
    *START.lock() = Some(Start::new(Instant::now()));
    ON.store(true, Ordering::Release);
}

/// The movie has a sound track of its own, or ended.
pub fn ended() {
    if ON.swap(false, Ordering::AcqRel) {
        *START.lock() = None;
    }
}

/// A flip was shown.
pub fn flip(now: Instant) {
    if !STARTED_UP.load(Ordering::Relaxed) && settle(&mut RUN.lock(), now) {
        STARTED_UP.store(true, Ordering::Release);
    }
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = START.lock();
    let Some(s) = g.as_mut() else { return };
    let was = s.running;
    s.flip(now);
    if was && !s.running {
        crate::info!("movie: its flips are steady {:.1} s after it began; the movie stood still for {:.2} s of it, the sound held back {:.2} s", s.began.elapsed().as_secs_f64(), s.late, s.held);
    }
}

/// Whether the mixer holds the next `frames` sample frames back (silence instead).
pub fn hold(frames: usize) -> bool {
    ON.load(Ordering::Acquire) && START.lock().as_mut().is_some_and(|s| s.hold(Instant::now(), frames as f64 / 48000.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: f64 = 1.0 / 60.0;

    /// Flips at the given intervals, the mixer asked every 10 ms: the sound held back, seconds.
    fn held(intervals: &[f64]) -> f64 {
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        let mut s = Start::new(t0);
        let (mut t, mut mixed) = (0.0, 0.0);
        for d in intervals {
            t += d;
            while mixed < t {
                s.hold(at(mixed), 0.01);
                mixed += 0.01;
            }
            s.flip(at(t));
        }
        s.held
    }

    #[test]
    fn the_sound_waits_for_late_flips() {
        // The opening's flips on the rig: one of 3.1 s, some of 0.2-0.3 s, then steady.
        let mut v = vec![3.1, 0.3, 0.15, P, P, 0.25, 0.2, 0.03, 0.03];
        let late: f64 = v.iter().map(|d| (d - LONGEST_STEP).max(0.0)).sum();
        v.extend([P; 200]);
        let h = held(&v);
        assert!((h - late).abs() < 0.03, "held {h}, late {late}");
    }

    #[test]
    fn steady_flips_hold_nothing() {
        assert_eq!(held(&[P; 600]), 0.0);
    }

    #[test]
    fn stalls_after_the_start_are_left_alone() {
        let mut v = vec![P; 60];
        v.push(0.5);
        v.extend([P; 60]);
        assert_eq!(held(&v), 0.0);
    }

    #[test]
    fn steady_flips_mean_the_title_has_started_up() {
        let t0 = Instant::now();
        let mut run = None;
        let mut t = 0.0;
        // A start: slow flips never settle it.
        for _ in 0..400 {
            t += 0.07;
            assert!(!settle(&mut run, t0 + Duration::from_secs_f64(t)));
        }
        // Steady flips do, after SETTLED of them; a late one starts the count again.
        let mut settled = None;
        for i in 0..(2 * SETTLED) {
            t += if i == 100 { 0.2 } else { P };
            if settle(&mut run, t0 + Duration::from_secs_f64(t)) && settled.is_none() {
                settled = Some(i);
            }
        }
        assert_eq!(settled, Some(100 + SETTLED));
    }

    #[test]
    fn a_movie_at_every_second_refresh_is_not_late() {
        let h = held(&[2.0 * P; 300]);
        assert!(h < 0.02, "held {h}");
    }
}
