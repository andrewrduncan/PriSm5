//! The title's time stands still while a frame waits for shaders (`DS_SHADER_PAUSE`).
//!
//! A PS5 title comes with its shaders made, so a frame there never waits for one. Here the first
//! start of a scene that needs many new pipelines holds the picture up, for half a minute and more.
//! Titles that watch themselves take that for a hang: GTA VI ends itself after 30 s without a frame
//! (each first start as a player has it, 2026-12-29). So once a command processor or a thread
//! recording for it has made shaders, or waited for one, and no frame has come for `STUCK`, the
//! title's clock stops (`time::stop_clock`: process time, clocks, the TSC, translated `rdtsc`
//! included, and its long sleeps) and the mixer is silent, as when a PS5 suspends a title. All go
//! on from where they stood at the next frame, or once no recording has waited for `QUIET`.
//!
//! `DS_SHADER_PAUSE=1`: from a frame `LATE` on, and for shader jobs of any kind. The scene's clock
//! and its sound otherwise go on in a shorter wait, and what it showed meanwhile is never seen (GTA
//! VI's opening on a Mac, 2026-12-27: 17 s of it in one frame). `DS_SHADER_PAUSE=0`: never.
//! (Neither for every late frame: GTA VI's loading screen waits for its clock before it shows the
//! next one, and stood still until the bound.)
//!
//! The title's threads are not stopped: the one that makes frames waits for the GPU by itself
//! then. (Stopping it at `sceAgcSuspendPoint` never happened: GTA VI waits for its last frame
//! before it gets there, so the command processor was never behind at any of 1,200 of them.) The
//! title is told nothing.
//!
//! Each pause is bounded (`LONGEST`), and one that hit the bound is not followed by another for
//! a while (`Mode::rest`): a title that waits for its clock before the next frame does not wait for
//! good.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// `DS_SHADER_PAUSE=1`: a frame this late stops the clock: the most time the title sees one take.
const LATE: Duration = Duration::from_millis(100);
/// By itself: a frame this late, while recording waits for shaders.
const STUCK: Duration = Duration::from_secs(5);
/// No shader waiting for this long, and the clock goes on though no frame came.
const QUIET: Duration = Duration::from_millis(250);
const LONGEST: Duration = Duration::from_secs(60);

/// When the clock stops.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mode {
    late: Duration,
    /// For any shader job, those made ahead included; else only for what a recording waits for.
    any_job: bool,
    /// How long it runs on after a pause that hit its bound. (Short where only a recording that
    /// waits counts: that ends by itself, and a title's own limit goes on meanwhile.)
    rest: Duration,
}

/// `DS_SHADER_PAUSE`'s value: None: never.
fn mode_of(v: Option<&str>) -> Option<Mode> {
    match v.map(str::trim) {
        Some("0") => None,
        Some("1") => Some(Mode { late: LATE, any_job: true, rest: Duration::from_secs(10) }),
        _ => Some(Mode { late: STUCK, any_job: false, rest: Duration::from_secs(1) }),
    }
}

/// Threads that record the title's commands and make a shader now, or wait for one.
static RECORDING_WAITS: AtomicU64 = AtomicU64::new(0);

/// Counts the calling thread in `RECORDING_WAITS` while it lives.
pub struct RecordingWait(());

impl Drop for RecordingWait {
    fn drop(&mut self) {
        RECORDING_WAITS.fetch_sub(1, Ordering::Release);
    }
}

/// Whether a thread of this name records the title's commands (not one that makes them ahead, or
/// in the background).
fn records(thread: &str) -> bool {
    thread.starts_with("gpu-gfx") && !thread.starts_with("gpu-gfxasync") || thread.starts_with("gpu-acb")
}

/// Held by whoever makes a shader or waits for one: None on a thread that doesn't record.
pub fn recording_waits() -> Option<RecordingWait> {
    thread_local! {
        static RECORDS: bool = records(&crate::log::thread_name());
    }
    RECORDS.with(|r| *r).then(|| {
        RECORDING_WAITS.fetch_add(1, Ordering::Acquire);
        RecordingWait(())
    })
}

/// Read-only scheduler hint; creates no new wait and never changes a pipeline's key.
pub(super) fn recording_demand() -> bool { RECORDING_WAITS.load(Ordering::Acquire) > 0 }

static PAUSED: AtomicBool = AtomicBool::new(false);

/// Whether the title's time stands still now (the mixer is silent then).
pub fn paused() -> bool {
    PAUSED.load(Ordering::Acquire)
}

fn mode() -> Option<Mode> {
    static MODE: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("DS_SHADER_PAUSE").ok().as_deref()))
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
    /// `late`: how long the title's last frame has been up; `reason`: whether it waits for shaders.
    fn step(&mut self, mode: Mode, now: Instant, late: Duration, reason: bool) -> Option<Turn> {
        let Some(since) = self.since else {
            if late < mode.late || !reason || self.rest_until.is_some_and(|t| now < t) {
                return None;
            }
            (self.since, self.needed) = (Some(now), Some(now));
            return Some(Turn::Stop);
        };
        if reason {
            self.needed = Some(now);
        }
        let hit = now - since >= LONGEST;
        if !hit && late >= mode.late && self.needed.is_some_and(|t| now - t < QUIET) {
            return None;
        }
        if hit {
            self.rest_until = Some(now + mode.rest);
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
    let Some(mode) = mode() else { return };
    if since_frame < mode.late && !paused() {
        return;
    }
    let reason = RECORDING_WAITS.load(Ordering::Acquire) > 0 || mode.any_job && crate::shaderprog::waiting() > 0;
    match PAUSE.lock().step(mode, Instant::now(), since_frame, reason) {
        Some(Turn::Stop) => {
            crate::hle::kernel::time::stop_clock(crate::hle::kernel::time::Stop::Shaders);
            PAUSED.store(true, Ordering::Release);
            if super::buildtrace::enabled() { crate::info!("build trace: recording hold began"); }
            super::compile::pause_began();
        }
        Some(Turn::Go(d, hit)) => {
            if super::buildtrace::enabled() { crate::info!("build trace: recording hold ended wall_us={}", d.as_micros()); }
            super::compile::end_pause(|| PAUSED.store(false, Ordering::Release));
            crate::hle::kernel::time::run_clock(crate::hle::kernel::time::Stop::Shaders);
            let mut t = TOTAL.lock();
            *t = (t.0 + 1, t.1 + d);
            if d >= Duration::from_secs(1) || hit || t.0 % 100 == 0 {
                crate::info!("shader pause: the title's time stood still for {:.2} s{}; {} pauses, {:.1} s in all", d.as_secs_f64(), if hit { ", its limit" } else { "" }, t.0, t.1.as_secs_f64());
            }
        }
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: fn(u64) -> Duration = Duration::from_millis;
    const ANY: Mode = Mode { late: LATE, any_job: true, rest: Duration::from_secs(10) };

    #[test]
    fn by_itself_only_a_recording_that_waits_long_stops_it() {
        assert_eq!((mode_of(Some("0")), mode_of(Some("1"))), (None, Some(ANY)));
        let m = mode_of(None).unwrap();
        assert!(!m.any_job && mode_of(Some("")) == Some(m));
        let (t, mut p) = (Instant::now(), Pause::default());
        assert_eq!(p.step(m, t, MS(4999), true), None);
        assert_eq!(p.step(m, t, MS(5000), false), None);
        assert_eq!(p.step(m, t, MS(5000), true), Some(Turn::Stop));
        assert_eq!(p.step(m, t + MS(100), MS(0), true), Some(Turn::Go(MS(100), false)), "a frame came");
    }

    /// A title's limit of 30 s without a frame isn't reached however long the shaders take.
    #[test]
    fn five_minutes_of_shaders_are_few_seconds_to_the_title() {
        let (m, t, mut p) = (mode_of(None).unwrap(), Instant::now(), Pause::default());
        let (mut stood, mut ran) = (false, 0);
        for ms in (0..300_000).step_by(16) {
            match p.step(m, t + MS(ms), MS(ms), true) {
                Some(Turn::Stop) => stood = true,
                Some(Turn::Go(..)) => stood = false,
                None => {}
            }
            ran += if stood { 0 } else { 16 };
        }
        assert!((5_000..12_000).contains(&ran), "{ran} ms");
    }

    #[test]
    fn the_threads_that_record() {
        assert!(["gpu-gfx", "gpu-gfx-par3", "gpu-acb0x48", "gpu-acb0x40-par7"].iter().all(|t| records(t)));
        assert!(!["gpu-gfxasync2", "gpu-compile0", "gpu-precompile4", "gpu-fmt1", "vblank", "main"].iter().any(|t| records(t)));
    }

    #[test]
    fn a_late_frame_stops_the_clock_only_when_shaders_wait() {
        let (t, mut p) = (Instant::now(), Pause::default());
        assert_eq!(p.step(ANY, t, MS(99), true), None);
        assert_eq!(p.step(ANY, t, MS(5000), false), None);
        assert_eq!(p.step(ANY, t, MS(100), true), Some(Turn::Stop));
    }

    #[test]
    fn the_next_frame_or_quiet_queues_let_it_go_on() {
        let (t, mut p) = (Instant::now(), Pause::default());
        p.step(ANY, t, MS(100), true);
        assert_eq!(p.step(ANY, t + MS(900), MS(1000), true), None);
        assert_eq!(p.step(ANY, t + MS(916), MS(0), true), Some(Turn::Go(MS(916), false)), "a frame came");
        let u = t + MS(2000);
        assert_eq!(p.step(ANY, u, MS(100), true), Some(Turn::Stop));
        assert_eq!(p.step(ANY, u + MS(249), MS(349), false), None);
        assert_eq!(p.step(ANY, u + MS(250), MS(350), false), Some(Turn::Go(MS(250), false)), "nothing waits");
    }

    #[test]
    fn the_bound_ends_it_and_it_rests() {
        let (t, mut p) = (Instant::now(), Pause::default());
        p.step(ANY, t, MS(100), true);
        assert_eq!(p.step(ANY, t + MS(59_999), MS(60_099), true), None);
        assert_eq!(p.step(ANY, t + LONGEST, MS(60_100), true), Some(Turn::Go(LONGEST, true)));
        assert_eq!(p.step(ANY, t + LONGEST + MS(9_999), MS(70_000), true), None);
        assert_eq!(p.step(ANY, t + LONGEST + ANY.rest, MS(70_100), true), Some(Turn::Stop));
    }
}
