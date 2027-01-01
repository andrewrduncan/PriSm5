//! libSceVideoOut (PS5 API): display buffer sets, flip queue, vblank pacing,
//! output status and color settings.
//!
//! A vblank thread executes queued flips: at each of the display's own vblanks where a
//! window is on a fixed-refresh screen (the frame limit a whole number of them), as soon as
//! the limit allows on a variable-refresh one, at 59.94 Hz on its own timer otherwise
//! (`vblank_thread`, PACING.md).
//! Until the GPU renders into display buffers, presentation shows black: the
//! guest display memory is not produced by the title's GPU work yet, so
//! nothing else would be truthful. Color settings are recorded, not applied.
//!
//! Structures (PS5 layouts; see docs/PROVENANCE.md): BufferAttribute2 (0x50),
//! FlipStatus, VblankStatus, OutputStatus {u32 resolution, u32 dynamicRange,
//! u64 refreshRate, u64 flags, u64 reserved[3]}, ColorSettings {f32 gamma, ...}.

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const ERR_INVALID_VALUE: i32 = 0x8029_0001u32 as i32;
const ERR_INVALID_ADDRESS: i32 = 0x8029_0002u32 as i32;
const ERR_INVALID_INDEX: i32 = 0x8029_0004u32 as i32;
const ERR_RESOURCE_BUSY: i32 = 0x8029_0009u32 as i32;
const ERR_INVALID_HANDLE: i32 = 0x8029_000Bu32 as i32;
pub const ERR_FLIP_QUEUE_FULL: i32 = 0x8029_0012u32 as i32;

/// The output's resolution as the title is told it (1 = 1080p, 2 = 2160p), at 59.94 Hz: 2160p,
/// whatever the screen is; the window scales the picture to it, as a console's output does.
/// `DS_OUTPUT_LINES=1080` is the way back to 1080p (the answer until 31 December 2026), for a title
/// that has the output's resolution told at all (`attribute3` of param.json, bit 2): to the others
/// a console says 2160p whatever the screen is. (KytyPS5's reading, not measured on a console; GTA
/// VI, which fills a quarter of the screen when told 1080p, doesn't have the bit.)
/// A title told of a 1080p SDR output may make 1920x1080 display buffers and still lay its first
/// screens out for 3840x2160: they filled a quarter of the screen.
fn output_resolution() -> u32 {
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let (lines, attribute3) = (std::env::var("DS_OUTPUT_LINES").ok(), super::app::param_json().get("attribute3").and_then(|v| v.as_i64()));
        let r = resolution_for(lines.as_deref(), attribute3);
        if lines.is_some_and(|l| l.trim() == "1080") {
            crate::info!("videoout: output reported as {} (DS_OUTPUT_LINES=1080, attribute3 {attribute3:#x?})", if r == 1 { "1080p" } else { "2160p: the title doesn't ask to be told less" });
        }
        r
    })
}

/// `output_resolution` for a value of `DS_OUTPUT_LINES` and the title's `attribute3`.
fn resolution_for(lines: Option<&str>, attribute3: Option<i64>) -> u32 {
    match lines.map(str::trim) {
        Some("1080") => if attribute3.unwrap_or(0) & 4 != 0 { 1 } else { 2 },
        None | Some("" | "2160") => 2,
        Some(v) => {
            crate::warn!("DS_OUTPUT_LINES={v}: not 1080 or 2160; 2160 is reported");
            2
        }
    }
}
/// The vblank rate while the frame rate is uncapped (`tune uncapped`, the PC tab's Frame Rate
/// Limit): well above what the title renders at, so a frame is shown as soon as it is done.
pub const UNCAPPED_HZ: f64 = 240.0;
/// The variable-refresh status block (`videoout_vrr_status_get`): all zero (fixed rate) but word 1,
/// the dynamic range the output status reports.
fn write_vrr_status(block: &mut [u8], range: u32) {
    block.fill(0);
    block[4..8].copy_from_slice(&range.to_le_bytes());
}

/// Dynamic range values of the output status: SDR, and HDR (HDR10).
const RANGE_SDR: u32 = 1;
const RANGE_HDR: u32 = 2;

/// The dynamic range reported to the title: HDR while the window's monitor is in Windows' HDR
/// mode, or (Linux) while the compositor drives the screen in HDR (checked at most every 2 s), else SDR; `DS_HDR_STATUS=<n>` reports `n` (tests).
pub fn dynamic_range() -> u32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    static FORCED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if let Some(v) = *FORCED.get_or_init(|| std::env::var("DS_HDR_STATUS").ok().and_then(|v| v.trim().parse().ok())) {
        // (Tests: the PC tab's HDR Off still reports SDR.)
        return if crate::pcsettings::hdr_allowed() { v } else { RANGE_SDR };
    }
    static LAST: AtomicU32 = AtomicU32::new(RANGE_SDR);
    static CHECKED_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::log::elapsed_ms() as u64;
    let at = CHECKED_MS.load(Ordering::Relaxed);
    if at == 0 || now.saturating_sub(at) >= 2000 {
        CHECKED_MS.store(now.max(1), Ordering::Relaxed);
        let monitor = crate::gpu::window::current_monitor();
        // (Where no monitor query says, Linux: the compositor drives the screen in HDR and the
        // window's surface offers HDR10, `display::os_hdr_by_surface`.)
        let os_hdr = match monitor.as_ref() {
            Some((_, dev)) => crate::display::hdr_now(dev).is_some(),
            None => crate::display::os_hdr_by_surface(),
        };
        let hdr = crate::pcsettings::hdr_allowed() && os_hdr;
        let v = if hdr { RANGE_HDR } else { RANGE_SDR };
        // The monitor's signal as Windows drives it, logged when it changes (a washed-out
        // picture can be a YCbCr or limited signal the driver chose for a mode).
        if let Some((_, dev)) = monitor {
            static SIGNAL: parking_lot::Mutex<Option<(String, &'static str, u32)>> = parking_lot::Mutex::new(None);
            if let Some((enc, bits)) = dsconfig::display::signal(&dev) {
                let mut g = SIGNAL.lock();
                if g.as_ref() != Some(&(dev.clone(), enc, bits)) {
                    crate::info!("display: {dev} receives {enc} at {bits} bits per channel");
                    *g = Some((dev, enc, bits));
                }
            }
        }
        if LAST.swap(v, Ordering::Relaxed) != v || at == 0 {
            crate::info!("videoout: output reported as {}", if hdr { "HDR" } else { "SDR" });
        }
        return v;
    }
    LAST.load(Ordering::Relaxed)
}
const REFRESH_59_94HZ: u64 = 3;
const REFRESH_119_88HZ: u64 = 13;

/// The output mode the title has configured (`sceVideoOutConfigureOutput`): the default, or
/// 119.88 Hz where that is offered (`high_refresh_offered`).
static OUTPUT_MODE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(OUTPUT_MODE_DEFAULT);

/// Whether the 119.88 Hz output is offered to the title: `DS_OUTPUT_HZ=120` (default 60: never),
/// and only to a title that declares it, as on the console. What the title is told only: the
/// vblanks keep their rate (`DS_VBLANK_HZ` changes that, for diagnosis), so a title that counts
/// them runs at half its speed or frame rate in this mode until they follow it.
fn high_refresh_offered() -> bool {
    static O: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *O.get_or_init(|| {
        let on = high_refresh_for(std::env::var("DS_OUTPUT_HZ").ok().as_deref(), super::app::param_json().get("attribute3").and_then(|v| v.as_i64()));
        if on {
            crate::info!("videoout: a 119.88 Hz output is offered to the title (DS_OUTPUT_HZ)");
        }
        on
    })
}

/// `high_refresh_offered` for a value of `DS_OUTPUT_HZ` and the title's `attribute3`
/// (param.json), whose bit 6 declares high frame rate output.
fn high_refresh_for(hz: Option<&str>, attribute3: Option<i64>) -> bool {
    match hz.map(str::trim) {
        Some("120") => attribute3.unwrap_or(0) & 0x40 != 0,
        None | Some("" | "60") => false,
        Some(v) => {
            crate::warn!("DS_OUTPUT_HZ={v}: not 60 or 120; 60 is reported");
            false
        }
    }
}

/// The output status's refresh rate in output mode `mode`.
fn refresh_of(mode: u64) -> u64 {
    if mode == OUTPUT_MODE_120HZ { REFRESH_119_88HZ } else { REFRESH_59_94HZ }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferAttr {
    pub pixel_format: u64,
    pub tiling: u32,
    pub aspect: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub option: u64,
    pub dcc_control: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DisplayBuffer {
    pub addr: u64,
    pub metadata: u64,
    pub set: i32,
}

struct Flip {
    index: i32,
    arg: i64,
    submit_tsc: u64,
    /// The GPU work before it completed (`reserve_flip` queues it before,
    /// `commit_flip` marks it): only a ready flip at the front is shown.
    ready: bool,
    /// Unique per reserved flip (0: submitted ready).
    ticket: u64,
}

pub struct Port {
    pub buffers: [Option<DisplayBuffer>; 16],
    pub sets: [Option<BufferAttr>; 16],
    flip_rate: u32,
    pending: VecDeque<Flip>,
    count: u64,
    /// The flips of the ports closed before this one: with `count`, the process's flips, which
    /// never go back (`gpu::FRAMES` and everything stamped with it).
    before: u64,
    process_time: u64,
    tsc: u64,
    flip_arg: i64,
    submit_tsc: u64,
    current: i32,
    last_flip_vblank: u64,
    vblanks: u64,
    vblank_time: u64,
    vblank_tsc: u64,
    gamma: f32,
}

static PORT: Mutex<Option<Port>> = Mutex::new(None);
/// The flips of the closed ports (`Port::before` of the next).
static CLOSED_FLIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Port {
    fn flips(&self) -> u64 {
        self.before + self.count
    }
}

/// The flips shown lately, for the game's step (`gamestep`): each one's number and the
/// instant of the vblank it was shown at (the tick's own time on a grid: the display's
/// vblank or the timer's; the moment itself off the grid).
static FLIP_TIMES: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
/// Wakes the vblank thread when a flip is queued ready or becomes ready (off the grid it
/// shows a ready frame without waiting for a tick).
static FLIP_READY: std::sync::LazyLock<crate::thread::Waker> = std::sync::LazyLock::new(crate::thread::Waker::new);
/// The time between flips the frame limit asks for now (ns; 0: none, the frame rate uncapped).
pub static PACE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last flip shown: its number and instant, and the time since the flip before it.
pub fn latest_flip() -> Option<(u64, Instant, Duration)> {
    let g = FLIP_TIMES.lock();
    let &(n, at) = g.back()?;
    let before = g.iter().rev().nth(1).map_or(Duration::ZERO, |&(_, b)| at.saturating_duration_since(b));
    Some((n, at, before))
}

/// When flip `n` was shown (the last 256 flips are kept).
pub fn flip_time(n: u64) -> Option<Instant> {
    let g = FLIP_TIMES.lock();
    let &(last, _) = g.back()?;
    let back = last.checked_sub(n)? as usize;
    g.iter().rev().nth(back).filter(|e| e.0 == n).map(|e| e.1)
}
static FLIP_CV: Condvar = Condvar::new();
static VBLANK_CV: Condvar = Condvar::new();

/// The title's Bink movies' frame rate: all four (the PlayStation Studios logo, the attract
/// movie, the title logo and the main menu's background) are 3840x2160 at 30/1 by their
/// headers.
const MOVIE_FPS: u64 = 30;

/// Flips the title makes for each movie frame: it flips at every vblank (`sceVideoOutSetFlipRate(0)`)
/// and Bink, timing playback by the clock, shows each 30 fps frame twice (burst shots of the
/// attract movie: every frame on two flips in a row, whatever the flip rate).
const MOVIE_FLIPS_PER_FRAME: u64 = 2;

/// `tune frame_cap`, except while a movie plays: then two flips a movie frame (60 a second)
/// whatever the frame rate limit (uncapped is left the same way, `period_now`), so on the
/// display's grid each movie frame stays a whole number of refreshes instead of one or two as
/// frames landed (the attract movie at ~44 uncapped, the logo at ~85). (The cap was the movie's
/// own 30 until 2026-12-08: with each frame on two flips the movies played at half speed, their
/// sound running ahead; the time of a flip's work was 3 ms of the 33 it waited.)
fn movie_cap() -> u64 {
    // `DS_MOVIE_CAP=<flips a second>` (diagnosis): another cap while a movie plays; 0 = none
    // (the frame rate limit applies).
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let cap = OVERRIDE.get_or_init(|| std::env::var("DS_MOVIE_CAP").ok().and_then(|v| v.parse().ok())).unwrap_or(MOVIE_FPS * MOVIE_FLIPS_PER_FRAME);
    if cap > 0 && crate::thread::movie_playing() { cap } else { crate::gpu::tune::frame_cap() }
}

/// Where the vblank thread is (freeze reports): the stage and since when (ms of process time).
static VBLANK_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const STAGES: [&str; 5] = ["not started", "pacing (sleeping to the next vblank or the limit's line)", "flip bookkeeping (display lock)", "presenting (present_buffer: the presenter, readback, overlays)", "per-vblank work (settings ticks)"];

fn stage(s: u64) {
    let ms = crate::hle::kernel::time::process_time_us() / 1000;
    VBLANK_STAGE.store(s << 56 | (ms & ((1 << 56) - 1)), std::sync::atomic::Ordering::Relaxed);
}

/// The vblank thread's stage and how long it has been in it (freeze reports).
pub fn vblank_state() -> String {
    let v = VBLANK_STAGE.load(std::sync::atomic::Ordering::Relaxed);
    let (s, at) = ((v >> 56) as usize, v & ((1 << 56) - 1));
    let now = crate::hle::kernel::time::process_time_us() / 1000;
    format!("vblank thread: {} for {} ms; flips pending: {}", STAGES.get(s).copied().unwrap_or("?"), now.saturating_sub(at),
        PORT.try_lock().map(|g| g.as_ref().map_or("no port".into(), |p| format!("{} (front ready: {})", p.pending.len(), p.pending.front().is_some_and(|f| f.ready)))).unwrap_or_else(|| "display lock busy".into()))
}

fn vblank_thread() {
    crate::log::set_thread_name("vblank");
    // (`DS_SIM_HANG_AT=<s>`, a test: this thread stops that long after it began, no flip from
    // then on: a hung session for the hang watches.)
    let hang_at = std::env::var("DS_SIM_HANG_AT").ok().and_then(|v| v.parse::<u64>().ok()).map(|s| Instant::now() + Duration::from_secs(s));
    // DS_VBLANK_HZ=<hz> (diagnosis, 30-1000): vblanks at another rate, so
    // flips are not quantized to 16.7 ms steps and A/Bs see frame cost below
    // a vblank (the title flips at every vblank, `sceVideoOutSetFlipRate(0)`;
    // it may pace or time its frames by them: not for behavior checks).
    let explicit = std::env::var("DS_VBLANK_HZ").ok().and_then(|v| v.parse::<f64>().ok()).filter(|h| (30.0..=1000.0).contains(h));
    // (The title's clock slowed, `time::clock_div`, at boot or live with `tune guest_clock_div`:
    // its 59.94 vblanks a second of its own time, on the thread's own timer, the period following
    // the divisor as it changes.)
    let div_now = || crate::hle::kernel::time::clock_div();
    let base_of = |div: u32| match explicit {
        Some(h) => Duration::from_nanos((1e9 / h) as u64),
        None => Duration::from_nanos(16_683_333) * div.max(1), // 59.94 Hz of the title's time
    };
    // A rate of our own (explicit, or the title's clock slowed): the thread's own timer, no grid.
    let own_rate = || explicit.is_some() || div_now() > 1;
    let mut base = base_of(div_now());
    if own_rate() {
        crate::info!("vblank at {:.3} Hz ({})", 1.0 / base.as_secs_f64(), if explicit.is_none() { "the title's clock slowed, DS_GUEST_CLOCK_DIV" } else { "DS_VBLANK_HZ, diagnosis" });
    }
    // The uncapped frame rate (`tune uncapped`): on the thread's own timer the vblanks come at
    // UNCAPPED_HZ while it is on (an explicit DS_VBLANK_HZ stays the rate).
    let uncapped_period = Duration::from_nanos((1e9 / UNCAPPED_HZ) as u64);
    // (While a movie plays, the display's refresh whatever the limit: `movie_cap`.)
    let period_now = |base: Duration| if !own_rate() && crate::gpu::tune::uncapped() && !crate::thread::movie_playing() { uncapped_period } else { base };
    let mut period = period_now(base);
    if period != base {
        crate::info!("vblank at {:.2} Hz (the frame rate uncapped)", 1.0 / period.as_secs_f64());
    }
    // How the flips are paced (PACING.md):
    // - On the display's grid (a window on a fixed-refresh screen, `displayclock::lock`): the
    //   title's vblank ticks just after each of the display's (the frame flipped then is
    //   presented at once and shown at the next refresh), and flips stay a whole number of
    //   them apart (`displayclock::refreshes_for` the frame limit; uncapped: one). A frame
    //   done late shows at the next refresh after its due one.
    // - Off the grid (variable refresh, `vrr::active`; or `tune flip_grid` 0): a ready flip is
    //   shown as soon as the frame limit's time has passed since the last one, on a line of
    //   exact multiples of it while frames are on time; the title's vblanks keep the thread's
    //   own timer.
    // - On the thread's own timer (no window, or no steady second of the display's vblanks
    //   yet; a diagnosis rate): at its ticks, as the title's flip rate and `tune frame_cap` ask.
    const LOCK_DELAY: Duration = Duration::from_micros(300);
    let mut next = Instant::now() + period;
    // The last flip's own time: its tick's on a grid, its place on the limit's line off it.
    let mut last_flip = Instant::now();
    // When the last frame was shown again (`shaderprog::standstill`).
    let mut last_again = last_flip;
    let mut last_cap = u64::MAX;
    // On the display's grid: the display's vblank the thread ticks at next (0: at the start)
    // and the display's period as last measured (None: not on that grid).
    let mut lock_target: u64 = 0;
    let mut locked: Option<Duration> = None;
    // The pacing as last logged: (kind, refreshes or 0, the limit's time in microseconds).
    let mut logged: (u8, u32, u64) = (0, 0, 0);
    let mut ticked = true;
    crate::displayclock::start();
    crate::vrr::start();
    loop {
        if hang_at.is_some_and(|t| Instant::now() >= t) {
            crate::warn!("DS_SIM_HANG_AT: the vblank thread stops (a test)");
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        // Once a vblank: the PC settings' console variables (changed values, objects the title
        // builds later) and the other per-vblank work.
        if std::mem::take(&mut ticked) {
            stage(4);
            crate::pcsettings::mouse_blur_tick();
            crate::pcsettings::convar::tick();
            crate::dispmode::tick();
        }
        // The rate changed (`tune uncapped`, or the title's clock's divisor): the next vblank one
        // new period from now.
        base = base_of(div_now());
        let p_now = period_now(base);
        if p_now != period {
            period = p_now;
            next = Instant::now() + period;
            crate::info!("vblank timer at {:.2} Hz ({})", 1.0 / period.as_secs_f64(), if period == uncapped_period { "the frame rate uncapped" } else { "the frame rate limited" });
        }
        let uncapped = period == uncapped_period;
        let vrr = !own_rate() && crate::vrr::active();
        let lock = if !own_rate() && !vrr { crate::displayclock::lock() } else { None };
        match lock {
            Some(s) => {
                if locked.is_none() {
                    crate::displayclock::LOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    lock_target = 0;
                }
                locked = Some(s.period);
                // (At the start, or behind by two or more: the display's next vblank.)
                if lock_target == 0 || lock_target + 2 <= s.count {
                    lock_target = s.count + 1;
                }
                let due = s.last + s.period * lock_target.saturating_sub(s.count) as u32;
                // (`tune tick_lead`: that long before the vblank instead, so the flip made at
                // the tick can be shown at it; PACING.md "Open" 3.)
                let lead = crate::gpu::tune::tick_lead();
                next = if lead == 0 { due + LOCK_DELAY } else { due.checked_sub(Duration::from_micros(lead)).unwrap_or(due) };
            }
            None if locked.is_some() => {
                locked = None;
                next = Instant::now() + period;
            }
            None => {}
        }
        let grid = crate::gpu::tune::flip_grid() && !vrr;
        #[cfg(unix)]
        let grid = grid && crate::displayclock::timer_grid();
        // The frame limit off the grid: the least time between flips (the title's flip rate
        // and `tune frame_cap` count there as on the timer's grid).
        let limit_gap = |flip_rate: u32| -> Duration {
            if uncapped {
                return Duration::ZERO;
            }
            let cap = movie_cap();
            let own = base * (flip_rate + 1);
            if cap > 0 { own.max(Duration::from_secs_f64(1.0 / cap as f64)) } else { own }
        };
        stage(1);
        let now = Instant::now();
        let pace_mark = crate::gpu::timeline::mark();
        let ready_now = (pace_mark.is_some() || crate::framecap::auto()) && PORT.lock().as_ref().is_some_and(|p| p.pending.front().is_some_and(|f| f.ready));
        let ready_at_wait = pace_mark.is_some() && ready_now;
        if grid {
            if next > now {
                crate::thread::short_sleep(next - now);
            }
        } else {
            // Off the grid: a flip that waits ready is shown at its place on the limit's line
            // (now, when that has passed); with none ready the thread sleeps to its next
            // vblank or until one becomes ready (`FLIP_READY`).
            let (ready, gap) = PORT.lock().as_ref().map_or((false, Duration::ZERO), |p| (p.pending.front().is_some_and(|f| f.ready), limit_gap(p.flip_rate)));
            let line = last_flip + gap;
            if ready {
                let wake = next.min(line);
                if wake > now {
                    crate::thread::short_sleep(wake - now);
                }
            } else if next > now {
                crate::thread::sleep_or_wake(next - now, &FLIP_READY);
            }
        }
        crate::gpu::timeline::end("vblank", pace_mark, || if ready_at_wait { "wait: pacing (ready frame)".into() } else { "idle: no ready frame".into() });
        let slept_from = now;
        let now = Instant::now();
        if ready_now {
            crate::framecap::ready_waited(now - slept_from);
        }
        let tick = now >= next;
        // The tick's own time: the flip shown at it counts from there, not from this wake. A
        // thread woken a grid step or more late (held up by the presenter) is at a later
        // tick's time: on the display's grid the one whose next vblank shows what is
        // presented now.
        let tick_at = {
            let step = locked.unwrap_or(period);
            let late = now.saturating_duration_since(next) + if locked.is_some() { LOCK_DELAY } else { Duration::ZERO };
            next + step * (late.as_secs_f64() / step.as_secs_f64()) as u32
        };
        if tick {
            ticked = true;
            if locked.is_some() {
                lock_target += 1;
                // (Recomputed from the display's vblanks at the next pass.)
                next = now + period;
            } else {
                next += period;
                // Uncapped, a thread held up (the presenter waiting for the display) skips
                // the vblanks it missed instead of ticking them in a burst.
                if uncapped && next < now {
                    next = now + period;
                }
            }
        }
        let mut show: Option<DisplayBuffer> = None;
        let mut flipped = None;
        let current: Option<DisplayBuffer>;
        stage(2);
        {
            let mut g = PORT.lock();
            let Some(p) = g.as_mut() else { continue };
            if tick {
                p.vblanks += 1;
                p.vblank_time = crate::hle::kernel::time::guest_time_us();
                p.vblank_tsc = crate::hle::kernel::time::guest_tsc();
                super::missing::vblank_events(p.vblanks);
            }
            let cap = movie_cap();
            // The frame limit in frames a second (None: uncapped): the title's own flip rate
            // (every vblank of its 59.94 Hz, or every second or third), `tune frame_cap` under it.
            let limit_fps: Option<f64> = (!uncapped).then(|| {
                let own = 1.0 / (base * (p.flip_rate + 1)).as_secs_f64();
                if cap > 0 { own.min(cap as f64) } else { own }
            });
            // Flips apart in ticks on a grid, and the time between flips the limit asks for.
            let (interval, pace): (u64, Duration) = match locked {
                Some(display) if grid => {
                    let n = crate::displayclock::forced_refreshes().unwrap_or_else(|| limit_fps.map_or(1, |f| crate::displayclock::refreshes_for(1.0 / display.as_secs_f64(), f))) as u64;
                    (n, display * n as u32)
                }
                _ if !grid => (1, limit_gap(p.flip_rate)),
                _ => {
                    // The thread's own timer: the title's flip rate in its vblanks, and under
                    // a frame cap the whole number of them that keeps under it.
                    let mut interval = p.flip_rate as u64 + 1;
                    let min_gap = if cap > 0 { Duration::from_secs_f64(1.0 / cap as f64) } else { Duration::ZERO };
                    if cap > 0 {
                        interval = interval.max((min_gap.as_secs_f64() / period.as_secs_f64() - 0.01).ceil().max(1.0) as u64);
                    }
                    (interval, if uncapped || own_rate() { Duration::ZERO } else { period * interval as u32 })
                }
            };
            // (The limit's time to the tenth of a millisecond: a display's measured period wanders.)
            let kind = (if !grid { 3 } else if locked.is_some() { 2 } else { 1 }, if locked.is_some() && grid { interval as u32 } else { 0 }, (pace.as_micros() as u64 + 50) / 100);
            if kind != logged || cap != last_cap {
                logged = kind;
                last_cap = cap;
                crate::displayclock::FLIPS_APART.store(kind.1, std::sync::atomic::Ordering::Relaxed);
                let limit = limit_fps.map_or("uncapped".to_string(), |f| format!("a limit of {f:.2} frames a second"));
                match (kind.0, locked) {
                    (2, Some(display)) => {
                        let rhz = 1.0 / display.as_secs_f64();
                        crate::info!("pacing: the display's grid ({rhz:.3} Hz measured): the title's vblank at each of its vblanks, flips at least {interval} apart ({:.2} frames a second at most; {limit})", rhz / interval as f64);
                    }
                    (3, _) => crate::info!("pacing: off the grid ({}): a ready frame is shown {}; the title's vblank on its own {:.2} Hz timer", if vrr { "variable refresh" } else { "`tune flip_grid` 0" }, if pace.is_zero() { "at once".to_string() } else { format!("{:.3} ms after the last at the earliest ({limit})", pace.as_secs_f64() * 1e3) }, 1.0 / period.as_secs_f64()),
                    _ => crate::info!("pacing: the vblank thread's own {:.2} Hz timer: flips at least {interval} vblank(s) apart ({limit}{})", 1.0 / period.as_secs_f64(), if cap > 0 { format!(", `tune frame_cap` {cap}") } else { String::new() }),
                }
            }
            // On a grid: at a tick, `interval` ticks after the last flip. Off it: once the
            // limit's time has passed since the last flip's place on the line.
            let due = if grid { tick && p.vblanks - p.last_flip_vblank >= interval } else { now + Duration::from_micros(50) >= last_flip + pace };
            if p.pending.front().is_some_and(|f| f.ready) && due {
                let f = p.pending.pop_front().unwrap();
                p.current = f.index;
                p.count += 1;
                p.flip_arg = f.arg;
                p.submit_tsc = f.submit_tsc;
                if tick {
                    p.process_time = p.vblank_time;
                    p.tsc = p.vblank_tsc;
                } else {
                    p.process_time = crate::hle::kernel::time::guest_time_us();
                    p.tsc = crate::hle::kernel::time::guest_tsc();
                }
                p.last_flip_vblank = p.vblanks;
                // The flip's own time: the tick's on a grid; off it the next place on the
                // limit's line while the frame is on time (within a millisecond), else now.
                last_flip = if grid {
                    tick_at
                } else if !pace.is_zero() && now.saturating_duration_since(last_flip + pace) < Duration::from_millis(1) {
                    last_flip + pace
                } else {
                    now
                };
                {
                    let mut t = FLIP_TIMES.lock();
                    t.push_back((p.flips(), last_flip));
                    while t.len() > 256 {
                        t.pop_front();
                    }
                }
                PACE_NS.store(pace.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                crate::moviesync::flip(now);
                if p.flips() == 1 {
                    crate::input::rec::mark("first-frame");
                }
                crate::input::rec::frame();
                if p.count <= 3 || p.count % 600 == 0 {
                    crate::info!("flip #{} -> buffer {} (arg {:#x})", p.count, f.index, f.arg);
                }
                if f.index >= 0 {
                    show = p.buffers[f.index as usize];
                }
                crate::gpu::FRAMES.store(p.flips(), std::sync::atomic::Ordering::Relaxed);
                crate::gpu::pacing::note_flip(p.flips(), p.process_time);
                latency::shown();
                flipped = Some(p.flips());
                FLIP_CV.notify_all();
            }
            current = usize::try_from(p.current).ok().and_then(|i| p.buffers.get(i).copied().flatten());
            if tick {
                VBLANK_CV.notify_all();
            }
        }
        if let Some(n) = flipped {
            crate::framecap::shown(now);
            crate::gpu::timeline::flipped(n as u64);
            // (The upscalers' contexts of earlier sizes or of one no longer chosen, issue #26:
            // outside the display's lock, which the completion thread needs.)
            crate::gpu::upscale::free_retired();
        }
        // (And while the panel is open, or another app in front, as the settings say.)
        crate::userpause::tick();
        crate::gpu::buildfirst::tick();
        crate::userpause::poll_pad();
        // (The title's time stands still while a frame waits for shaders, `DS_SHADER_PAUSE`.)
        crate::gpu::shaderpause::tick(if flipped.is_some() || show.is_some() { Duration::ZERO } else { now.saturating_duration_since(last_flip) });
        // No new frame, because one waits for a shader: the last one again, a few times a second,
        // for the shader progress over it (`shaderprog::standstill`). (Not while another thread has
        // the images: this one must not wait for a compile. Not with frame generation, which would
        // take it for a new frame.)
        #[cfg(unix)]
        let generating = crate::gpu::framegen::enabled();
        #[cfg(windows)]
        let generating = crate::gpu::upscale::framegen::active();
        // (Paused, the panel over the last picture moves as the player does.)
        let paused = crate::userpause::held() || crate::gpu::buildfirst::held();
        if tick
            && show.is_none()
            && (crate::shaderprog::standstill(now.saturating_duration_since(last_flip)) || paused)
            && now.saturating_duration_since(last_again) >= Duration::from_millis(if paused { 30 } else { 250 })
            && (!generating || paused)
            && let Some(b) = current
            && crate::gpu::images::IMAGES.try_lock().is_some()
        {
            last_again = now;
            stage(3);
            present_buffer(&b);
        }
        // The preparation may precede the first title frame. Its progress and Go on now must
        // still be visible: use the presenter's ordinary pixel path on a tiny neutral backdrop.
        if tick && crate::gpu::buildfirst::held() && show.is_none() && current.is_none()
            && crate::gpu::present::ready() && crate::gpu::present::active()
            && now.saturating_duration_since(last_again) >= Duration::from_millis(250)
        {
            last_again = now;
            crate::gpu::present::pixels([0, 0, 0, 255].repeat(16 * 9), 16, 9);
        }
        if let Some(b) = show {
            let present_mark = crate::gpu::timeline::mark();
            let (n, attr) = PORT.lock().as_ref().map(|p| (p.flips(), p.sets.get(b.set as usize).copied().flatten())).unwrap_or((0, None));
            if let Some(a) = attr {
                crate::gpu::capture::note_display_size(a.width, a.height);
            }
            maybe_screenshot(&b, n);
            #[cfg(windows)]
            crate::gpu::present::shown_flip(n as u64);
            #[cfg(unix)]
            if !crate::gpu::framegen::adaptive_mode() {
                crate::gpu::present::shown_flip(n as u64);
            }
            crate::displayclock::note_present();
            stage(3);
            present_buffer(&b);
            crate::gpu::timeline::end("vblank", present_mark, || "present/readback/overlay".into());
        }
    }
}

/// `sceVideoOutClose`: the port is free again (0), or the handle names no open port.
fn close_port(handle: i32) -> i32 {
    if handle != 1 {
        return ERR_INVALID_HANDLE;
    }
    match PORT.lock().take() {
        Some(p) => {
            CLOSED_FLIPS.store(p.flips(), std::sync::atomic::Ordering::Relaxed);
            crate::info!("sceVideoOutClose(1)");
            0
        }
        None => ERR_INVALID_HANDLE,
    }
}

fn port<R>(handle: i32, f: impl FnOnce(&mut Port) -> R) -> Result<R, i32> {
    if handle != 1 {
        return Err(ERR_INVALID_HANDLE);
    }
    let mut g = PORT.lock();
    match g.as_mut() {
        Some(p) => Ok(f(p)),
        None => Err(ERR_INVALID_HANDLE),
    }
}

pub use guest_gpu::QUEUED_FLIP;

/// Queues a flip of `index` (-1 = blank). Used by sceVideoOutSubmitFlip and by
/// GPU flips (sceAgcDcbSetFlip) when the command processor reaches them.
pub fn submit_flip(handle: i32, index: i32, arg: i64) -> i32 {
    port(handle, |p| {
        if index >= 16 || (index >= 0 && p.buffers[index as usize].is_none()) {
            return ERR_INVALID_INDEX;
        }
        if p.pending.len() >= 16 {
            return ERR_FLIP_QUEUE_FULL;
        }
        p.pending.push_back(Flip { index, arg, submit_tsc: crate::hle::kernel::time::guest_tsc(), ready: true, ticket: 0 });
        QUEUED_FLIP.store(p.flips() + p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        FLIP_READY.wake();
        0
    })
    .unwrap_or_else(|e| e)
}

/// A flip queued now and shown only once `commit_flip` marks it ready (a
/// GPU queue's FLIP packet, `tune flip_async`: the GPU work before it is
/// still running). It counts towards the queue's limit and keeps its buffer
/// busy at once. Ok(ticket), or the error `submit_flip` would give.
pub fn reserve_flip(handle: i32, index: i32, arg: i64) -> Result<u64, i32> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    port(handle, |p| {
        if index >= 16 || (index >= 0 && p.buffers[index as usize].is_none()) {
            return Err(ERR_INVALID_INDEX);
        }
        if p.pending.len() >= 16 {
            return Err(ERR_FLIP_QUEUE_FULL);
        }
        let ticket = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.pending.push_back(Flip { index, arg, submit_tsc: crate::hle::kernel::time::guest_tsc(), ready: false, ticket });
        QUEUED_FLIP.store(p.flips() + p.pending.len() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(ticket)
    })
    .unwrap_or_else(Err)
}

/// The GPU work before a reserved flip completed: it may be shown.
pub fn commit_flip(ticket: u64) {
    latency::mark(1);
    let mut g = PORT.lock();
    if let Some(p) = g.as_mut() {
        if let Some(f) = p.pending.iter_mut().find(|f| f.ticket == ticket) {
            f.ready = true;
            FLIP_READY.wake();
        }
    }
}

/// Whether display buffer `index` is scanned out or waiting in the flip
/// queue (GPU `WaitUntilSafeForRendering` waits until it is neither).
pub fn buffer_busy(handle: i32, index: i32) -> bool {
    port(handle, |p| p.current == index || p.pending.iter().any(|f| f.index == index)).unwrap_or(false)
}

pub fn display_buffer(index: i32) -> Option<(DisplayBuffer, BufferAttr)> {
    let g = PORT.lock();
    let p = g.as_ref()?;
    let b = p.buffers.get(index as usize).copied().flatten()?;
    let a = p.sets.get(b.set as usize).copied().flatten()?;
    Some((b, a))
}

unsafe fn read_attr(attr: *const u8) -> BufferAttr {
    unsafe {
        let r32 = |o: usize| *(attr.add(o) as *const u32);
        let r64 = |o: usize| *(attr.add(o) as *const u64);
        BufferAttr {
            tiling: r32(0x04),
            aspect: r32(0x08),
            width: r32(0x0C),
            height: r32(0x10),
            pitch: r32(0x14),
            option: r64(0x18),
            pixel_format: r64(0x20),
            dcc_control: r32(0x30),
        }
    }
}

sysv! {
    fn sceVideoOutOpen(user: i32, bus: i32, index: i32, param: *const u8) -> i32 {
        if bus != 0 { return ERR_INVALID_VALUE; }
        let mut g = PORT.lock();
        if g.is_some() { return ERR_RESOURCE_BUSY; }
        *g = Some(Port {
            buffers: [None; 16],
            sets: [None; 16],
            flip_rate: 0,
            pending: VecDeque::new(),
            count: 0,
            before: CLOSED_FLIPS.load(std::sync::atomic::Ordering::Relaxed),
            process_time: 0,
            tsc: 0,
            // (No flip yet, as `current`: Jak and Daxter: The Lost Frontier waits for a flip event
            // while the last flip is number 0, its first command buffer's, and never drew.)
            flip_arg: -1,
            submit_tsc: 0,
            current: -1,
            last_flip_vblank: 0,
            vblanks: 0,
            vblank_time: 0,
            vblank_tsc: 0,
            gamma: 1.0,
        });
        drop(g);
        OUTPUT_MODE.store(OUTPUT_MODE_DEFAULT, std::sync::atomic::Ordering::Relaxed);
        // One vblank thread for the process: it idles while no port is open (a title may close
        // the port and open it again; a second thread would tick the vblanks twice as often).
        static VBLANK_THREAD: std::sync::Once = std::sync::Once::new();
        VBLANK_THREAD.call_once(|| {
            crate::thread::spawn_host("vblank", 1 << 20, Box::new(vblank_thread)).expect("vblank thread");
            crate::overdue::start();
        });
        crate::info!("sceVideoOutOpen -> 1");
        1
    }
    /// Closes the port, so the next `sceVideoOutOpen` gets it again (GTA 6 opens the port to
    /// read the output's status, closes it, and opens it for good later in its start-up).
    fn sceVideoOutClose(h: i32) -> i32 { close_port(h) }
    /// The colour space the display blends system overlays in (GTA 6 passes 0, the default).
    /// We draw no system overlays over the title's picture, so only the handle is checked.
    fn sceVideoOutSetGlobalBlendSpace(h: i32, space: i32) -> i32 {
        port(h, |_| {
            crate::info!("sceVideoOutSetGlobalBlendSpace({space})");
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSetFlipRate(h: i32, rate: i32) -> i32 {
        port(h, |p| {
            p.flip_rate = rate.clamp(0, 2) as u32;
            crate::info!("sceVideoOutSetFlipRate({rate})");
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutColorSettingsSetGamma_(settings: *mut f32, gamma: f32, size: u64) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0.1..=2.0).contains(&gamma) { return ERR_INVALID_VALUE; }
        *settings = gamma;
        0
    }
    fn sceVideoOutAdjustColor_(h: i32, settings: *const f32, size: u64) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        let gamma = *settings;
        port(h, |p| {
            p.gamma = gamma;
            crate::info!("sceVideoOutAdjustColor: gamma {gamma} (recorded; not applied to presentation yet)");
            0
        }).unwrap_or_else(|e| e)
    }
    /// Lets the output status name a 2560x1440 output as that resolution (without this call the
    /// console reports such a screen as 1080p to titles that do not know the value). The output
    /// reported here is 2160p or 1080p (`output_resolution`), so nothing changes for the title.
    fn sceVideoOutAllowOutputResolutionWqhdDetection(h: i32) -> i32 { port(h, |_| 0).unwrap_or_else(|e| e) }
    /// Output options: 16 reserved words, all zero.
    fn sceVideoOutInitializeOutputOptions(opt: *mut u8) -> i32 {
        if opt.is_null() { return ERR_INVALID_ADDRESS; }
        std::ptr::write_bytes(opt, 0, OUTPUT_OPTIONS_SIZE);
        0
    }
    /// 1 for the default output mode (the one we present in), and for 119.88 Hz where it is offered
    /// (`high_refresh_offered`); 0 for the others (the VR headset modes): the title keeps the default.
    fn sceVideoOutIsOutputSupported(h: i32, mode: u64, opt: *const u8, reserved_ptr: u64, reserved: u64) -> i32 {
        output_mode_check(h, mode, opt, reserved_ptr, reserved)
    }
    fn sceVideoOutConfigureOutput(h: i32, mode: u64, opt: *const u8, reserved_ptr: u64, reserved: u64) -> i32 {
        match output_mode_check(h, mode, opt, reserved_ptr, reserved) {
            1 => {
                if OUTPUT_MODE.swap(mode, std::sync::atomic::Ordering::Relaxed) != mode {
                    crate::info!("videoout: the title configures output mode {mode:#x}");
                }
                0
            }
            0 => ERR_UNAVAILABLE_OUTPUT_MODE,
            e => e,
        }
    }
    /// Variable refresh: presentation keeps its fixed rate, so pegging changes nothing.
    fn sceVideoOutVrrPegToFixedRate(h: i32, a: u64, b: u64) -> i32 { port(h, |_| 0).unwrap_or_else(|e| e) }
    fn sceVideoOutVrrUnpegFromFixedRate(h: i32) -> i32 { port(h, |_| 0).unwrap_or_else(|e| e) }
    /// libSceVideoOutVrrStatus export kP2L8t3j-aM (its name is not known): titles call it after
    /// opening the port, before registering buffers; presentation is at a fixed rate, so there
    /// is no variable-refresh state to set up.
    fn videoout_vrr_status_setup() -> i32 { 0 }
    /// libSceVideoOutVrrStatus export gWT7X8H0bYs (name not known): the port's output status into
    /// the title's 0x38-byte block. Word 1 (+4) is the output's dynamic range, as in
    /// sceVideoOutGetOutputStatus (2 = HDR): a title picks its display buffers' format (HDR10 or
    /// SDR) and the gamma it asks of sceVideoOutAdjustColor (1.0 in HDR) by "2 at 4", and with 0
    /// there stays in SDR on an HDR screen. Bit 4 of the word at 0x10 is variable refresh in use
    /// (then the words at 0x30-0x35 are read); presentation runs at a fixed rate, so it and the
    /// rest stay 0.
    /// libSceVideoOutVrrStatus export LibwuIonIBw (name not known): a setter, called as
    /// (object, value, 0) in a row of such calls on one object made by the title just after
    /// opening the port, its result not read. Presentation is at
    /// a fixed rate here, so there is nothing to set: 0 (what the console returns isn't known), and the first call is logged with its
    /// arguments so that a title that does read the result shows what it asked for.
    fn videoout_vrr_status_set(obj: u64, value: u64, extra: u64) -> i32 {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("videoout: VrrStatus LibwuIonIBw({obj:#x}, {value:#x}, {extra:#x}) accepted: fixed-rate presentation, nothing to set (logged once)");
        }
        0
    }
    fn videoout_vrr_status_get(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        port(h, |_| {
            write_vrr_status(std::slice::from_raw_parts_mut(st, 0x38), dynamic_range());
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutGetOutputStatus(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        port(h, |_| {
            std::ptr::write_bytes(st, 0, 0x30);
            *(::platform::guestspace::host(st as u64) as *mut u32) = output_resolution();
            *(st.add(4) as *mut u32) = dynamic_range();
            *(st.add(8) as *mut u64) = refresh_of(OUTPUT_MODE.load(std::sync::atomic::Ordering::Relaxed));
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSetBufferAttribute2(attr: *mut u8, pixel_format: u64, tiling: u32, width: u32, height: u32, option: u64, dcc_control: u32, dcc_clear: u64) {
        if attr.is_null() { return; }
        std::ptr::write_bytes(attr, 0, 0x50);
        *(attr.add(0x04) as *mut u32) = tiling;
        *(attr.add(0x08) as *mut u32) = 0; // aspect ratio 16:9
        *(attr.add(0x0C) as *mut u32) = width;
        *(attr.add(0x10) as *mut u32) = height;
        *(attr.add(0x14) as *mut u32) = width; // pitch in pixels
        *(attr.add(0x18) as *mut u64) = option;
        *(attr.add(0x20) as *mut u64) = pixel_format;
        *(attr.add(0x28) as *mut u64) = dcc_clear;
        *(attr.add(0x30) as *mut u32) = dcc_control;
    }
    fn sceVideoOutRegisterBuffers2(h: i32, set: i32, start: i32, bufs: *const u64, num: i32, attr: *const u8, category: i32, option: u64) -> i32 {
        if bufs.is_null() || attr.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0..16).contains(&set) || start < 0 || num <= 0 || start + num > 16 { return ERR_INVALID_INDEX; }
        let a = read_attr(attr);
        port(h, |p| {
            p.sets[set as usize] = Some(a);
            let mut addrs = Vec::new();
            for i in 0..num as usize {
                // SceVideoOutBuffers entries: {data, metadata, reserved[2]}
                // (32 bytes; the title fills them at eboot+0x90a99b/0x90a9c6).
                let data = *bufs.add(i * 4);
                let meta = *bufs.add(i * 4 + 1);
                p.buffers[start as usize + i] = Some(DisplayBuffer { addr: data, metadata: meta, set });
                addrs.push((data, meta));
            }
            crate::info!(
                "sceVideoOutRegisterBuffers2 set {set} [{start}..{}) {}x{} pitch {} format {:#x} tiling {} option {:#x} dcc {:#x} category {category} buffers {:x?}",
                start + num, a.width, a.height, a.pitch, a.pixel_format, a.tiling, a.option, a.dcc_control, addrs
            );
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSubmitChangeBufferAttribute2(h: i32, set: i32, attr: *const u8, option: u64) -> i32 {
        if attr.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0..16).contains(&set) { return ERR_INVALID_INDEX; }
        let a = read_attr(attr);
        port(h, |p| {
            p.sets[set as usize] = Some(a);
            crate::info!("sceVideoOutSubmitChangeBufferAttribute2 set {set}: {}x{} format {:#x}", a.width, a.height, a.pixel_format);
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutUnregisterBuffers(h: i32, set: i32) -> i32 {
        if !(0..16).contains(&set) { return ERR_INVALID_INDEX; }
        port(h, |p| {
            p.sets[set as usize] = None;
            for b in p.buffers.iter_mut() {
                if b.is_some_and(|x| x.set == set) { *b = None; }
            }
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSubmitFlip(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
        crate::gpu::pace::boundary(crate::gpu::pace::Boundary::Flip);
        let r = submit_flip(h, index, arg);
        // A title that flips from the CPU gives the frame capture no flip packet: its frame
        // boundaries are these calls (the GPU work submitted before each one).
        if r == 0 {
            let n = (crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed) + 1).max(crate::gpu::capture::flips() + 1);
            crate::gpu::capture::on_flip(n);
        }
        r
    }
    fn sceVideoOutIsFlipPending(h: i32) -> i32 {
        let _c = crate::hle::waitcensus::scope(|| "flip pending poll".into(), 0);
        port(h, |p| p.pending.len() as i32).unwrap_or_else(|e| e)
    }
    fn sceVideoOutWaitVblank(h: i32) -> i32 {
        if h != 1 { return ERR_INVALID_HANDLE; }
        let _c = crate::hle::waitcensus::scope(|| "wait vblank".into(), 0);
        let mut g = PORT.lock();
        let Some(start) = g.as_ref().map(|p| p.vblanks) else { return ERR_INVALID_HANDLE };
        while g.as_ref().is_some_and(|p| p.vblanks == start) {
            VBLANK_CV.wait_for(&mut g, Duration::from_millis(50));
        }
        0
    }
    fn sceVideoOutGetFlipStatus(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        let _c = crate::hle::waitcensus::scope(|| "flip status poll".into(), 0);
        port(h, |p| {
            // SceVideoOutFlipStatus is 0x80 bytes (seven reserved words end it): a byte more
            // overran Ratchet & Clank's stack buffer into its stack protector.
            std::ptr::write_bytes(st, 0, 0x80);
            *(::platform::guestspace::host(st as u64) as *mut u64) = p.count;
            *(st.add(0x08) as *mut u64) = p.process_time;
            *(st.add(0x18) as *mut i64) = p.flip_arg;
            *(st.add(0x28) as *mut u64) = p.tsc;
            *(st.add(0x30) as *mut i32) = 0; // gcQueueNum
            *(st.add(0x34) as *mut i32) = p.pending.len() as i32;
            *(st.add(0x38) as *mut i32) = p.current;
            *(st.add(0x40) as *mut u64) = p.submit_tsc;
            0
        }).unwrap_or_else(|e| e)
    }
    /// SceVideoOutVblankStatus (PS5: {u64 count, u64 processTime, u64 reserved, u64
    /// processTimeCounter, u8 flags, u8 phase, pad} = 0x28 bytes): the port's vblanks so far
    /// and the last one's times. Titles time their frame rate with it (Astro Bot divides by
    /// the count's change over 60 frames: a zero count faulted).
    fn sceVideoOutGetVblankStatus(h: i32, st: *mut u8) -> i32 {
        if st.is_null() { return ERR_INVALID_ADDRESS; }
        port(h, |p| {
            std::ptr::write_bytes(st, 0, 0x28);
            *(::platform::guestspace::host(st as u64) as *mut u64) = p.vblanks;
            *(st.add(0x08) as *mut u64) = p.vblank_time;
            *(st.add(0x18) as *mut u64) = p.vblank_tsc;
            0
        }).unwrap_or_else(|e| e)
    }
    fn sceVideoOutSetWindowModeMargins(h: i32, top: i32, bottom: i32) -> i32 {
        port(h, |_| {
            crate::info!("sceVideoOutSetWindowModeMargins(top {top}, bottom {bottom}) (recorded only)");
            0
        }).unwrap_or_else(|e| e)
    }
}

const OUTPUT_OPTIONS_SIZE: usize = 64;
const OUTPUT_MODE_DEFAULT: u64 = 1;
const OUTPUT_MODE_120HZ: u64 = 0xF;
const ERR_UNSUPPORTED_OUTPUT_MODE: i32 = 0x8029_0016u32 as i32;
const ERR_UNAVAILABLE_OUTPUT_MODE: i32 = 0x8029_0019u32 as i32;
const ERR_INVALID_OPTION: i32 = 0x8029_001Au32 as i32;
/// Output modes a title may ask for: default, 119.88 Hz and the VR headset's 89.91/119.88 Hz.
const OUTPUT_MODES: [u64; 4] = [OUTPUT_MODE_DEFAULT, OUTPUT_MODE_120HZ, 0x2000C, 0x2000F];

/// Whether output `mode` is available on port `h` (1/0), or the error for a bad request.
unsafe fn output_mode_check(h: i32, mode: u64, opt: *const u8, reserved_ptr: u64, reserved: u64) -> i32 {
    if let Err(e) = port(h, |_| 0) { return e; }
    if reserved_ptr != 0 || reserved != 0 { return ERR_INVALID_VALUE; }
    if !opt.is_null() && unsafe { std::slice::from_raw_parts(opt, OUTPUT_OPTIONS_SIZE) }.iter().any(|&b| b != 0) {
        return ERR_INVALID_OPTION;
    }
    if !OUTPUT_MODES.contains(&mode) { return ERR_UNSUPPORTED_OUTPUT_MODE; }
    output_mode_available(mode, high_refresh_offered()) as i32
}

/// Whether a known output mode is available, 119.88 Hz being `offered` or not.
fn output_mode_available(mode: u64, offered: bool) -> bool {
    mode == OUTPUT_MODE_DEFAULT || (mode == OUTPUT_MODE_120HZ && offered)
}

pub fn register(r: &mut Registry) {
    r.func_nid("libSceVideoOutVrrStatus", "kP2L8t3j-aM", "VideoOutVrrStatus kP2L8t3j-aM", videoout_vrr_status_setup as *const () as usize as u64);
    r.func_nid("libSceVideoOutVrrStatus", "gWT7X8H0bYs", "VideoOutVrrStatus gWT7X8H0bYs", videoout_vrr_status_get as *const () as usize as u64);
    r.func_nid("libSceVideoOutVrrStatus", "LibwuIonIBw", "VideoOutVrrStatus LibwuIonIBw", videoout_vrr_status_set as *const () as usize as u64);
    reg!(r, "libSceVideoOut", [
        sceVideoOutSetGlobalBlendSpace,
        sceVideoOutAllowOutputResolutionWqhdDetection,
        sceVideoOutInitializeOutputOptions, sceVideoOutIsOutputSupported, sceVideoOutConfigureOutput,
        sceVideoOutVrrPegToFixedRate, sceVideoOutVrrUnpegFromFixedRate,
        sceVideoOutOpen, sceVideoOutClose, sceVideoOutSetFlipRate, sceVideoOutColorSettingsSetGamma_,
        sceVideoOutAdjustColor_, sceVideoOutGetOutputStatus, sceVideoOutSetBufferAttribute2,
        sceVideoOutRegisterBuffers2, sceVideoOutSubmitChangeBufferAttribute2, sceVideoOutUnregisterBuffers,
        sceVideoOutSubmitFlip, sceVideoOutIsFlipPending, sceVideoOutWaitVblank, sceVideoOutGetFlipStatus,
        sceVideoOutGetVblankStatus, sceVideoOutSetWindowModeMargins,
    ]);
}

/// Whether a display buffer format holds HDR values (PQ-encoded BT.2020: color space bits set;
/// the title's SDR format 0x8100000022000000 has none, its HDR one 0x8100070422000000).
fn is_hdr_format(f: u64) -> bool {
    (f >> 32) & 0xFFFF != 0
}

/// The size display buffer `b` is registered with (its set's attribute).
fn registered_size(b: &DisplayBuffer) -> Option<(u32, u32)> {
    display_size(b.set)
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(crate) fn metal_attributes(set: i32) -> Option<BufferAttr> {
    PORT.lock().as_ref().and_then(|p| p.sets.get(set as usize).copied().flatten())
}

pub(crate) fn display_size(set: i32) -> Option<(u32, u32)> {
    PORT.lock().as_ref().and_then(|p| p.sets.get(set as usize).copied().flatten()).map(|a| (a.width, a.height))
}

/// The format the display buffers of `set` are registered with: byte 7 says 8 or 10 bits a
/// component, byte 3 the order: 0x22 ABGR (memory's first component is red), 0 ARGB (its last is:
/// Madden 27's 0x8100000000000000, Silent Hill's 0x8100070400000000; the 0x8100000022000000 others
/// use). None: a format this doesn't know.
pub(crate) fn display_format(set: i32) -> Option<crate::gpu::hal::Format> {
    use crate::gpu::hal::Format as F;
    let f = PORT.lock().as_ref().and_then(|p| p.sets.get(set as usize).copied().flatten())?.pixel_format;
    match (f >> 56, (f >> 24) & 0xFF) {
        (0x81, 0x22) => Some(F::A2B10G10R10_UNORM_PACK32),
        (0x81, 0x00) => Some(F::A2R10G10B10_UNORM_PACK32),
        (0x80, 0x22) => Some(F::R8G8B8A8_UNORM),
        (0x80, 0x00) => Some(F::B8G8R8A8_UNORM),
        _ => None,
    }
}

pub(crate) fn display_hdr(set: i32) -> bool {
    PORT.lock().as_ref().and_then(|p| p.sets.get(set as usize).copied().flatten()).is_some_and(|a| is_hdr_format(a.pixel_format))
}

/// Presents a flipped display buffer: the GPU image the title rendered at
/// the buffer's address (`DS_GPU=1`), else a black frame of the buffer's size
/// (never raw guest memory, which is tiled).
fn present_buffer(b: &DisplayBuffer) {
    // The vblank loop only takes a ready flip, after its completion item reached the front end.
    // All required GPU work is therefore already retired when we ask for presentation.
    let flip = gpu_backend::FlipItem { address: b.addr, attribute_set: b.set };
    crate::gpu::backend::active().present(&flip, gpu_backend::Ticket::global(0));
}

/// Screenshot requested through the control channel (file name stem).
pub static SHOT_REQUEST: Mutex<Option<String>> = Mutex::new(None);

/// A burst of shots of consecutive flips (`burst`: diagnosis of one-frame glitches): the name
/// stem, the shots left, the next index and a crop (x, y, width, height) of the frame.
pub struct Burst {
    pub name: String,
    pub left: u32,
    pub index: u32,
    pub crop: Option<(u32, u32, u32, u32)>,
    /// Saved at half the size (2x2 pixels averaged).
    pub half: bool,
}

/// F10 (the window): the next 60 presented frames saved at half size as `f10_<time>_NNN.png` in
/// the run directory, to show a glitch as it happens.
pub fn burst_hotkey() {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let name = format!("f10_{secs}");
    crate::info!("F10: the next 60 frames saved at half size as {name}_NNN.png in the run directory");
    *BURST.lock() = Some(Burst { name, left: 60, index: 0, crop: None, half: true });
}

/// An RGBA8 frame at half its size (each 2x2 block averaged; an odd last row or column dropped).
fn half_rgba(rgba: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity((hw * hh * 4) as usize);
    for y in 0..hh {
        let (r0, r1) = (((2 * y) * w * 4) as usize, ((2 * y + 1) * w * 4) as usize);
        for x in 0..hw as usize {
            for c in 0..4 {
                let s = rgba[r0 + 8 * x + c] as u32 + rgba[r0 + 8 * x + 4 + c] as u32 + rgba[r1 + 8 * x + c] as u32 + rgba[r1 + 8 * x + 4 + c] as u32;
                out.push(((s + 2) / 4) as u8);
            }
        }
    }
    (out, hw, hh)
}
pub static BURST: Mutex<Option<Burst>> = Mutex::new(None);

/// The benchmark's frames (`bench frames start|stop`): every presented frame saved, reduced by
/// a whole factor, as `bf_<flips since the start>.png` in the run directory (the replay is
/// indexed by game frames, so frame N of two runs shows the same view): the start flip and
/// the factor.
pub static BENCH_FRAMES: Mutex<Option<(u64, u32)>> = Mutex::new(None);

/// An RGBA8 frame reduced by a whole factor (each f x f block averaged).
fn reduce_rgba(rgba: &[u8], w: u32, h: u32, f: u32) -> (Vec<u8>, u32, u32) {
    let (rw, rh) = (w / f, h / f);
    let mut out = Vec::with_capacity((rw * rh * 4) as usize);
    for y in 0..rh {
        for x in 0..rw {
            let mut s = [0u32; 4];
            for dy in 0..f {
                let row = ((y * f + dy) * w + x * f) as usize * 4;
                for dx in 0..f as usize {
                    for c in 0..4 {
                        s[c] += rgba[row + dx * 4 + c] as u32;
                    }
                }
            }
            let n = f * f;
            out.extend(s.iter().map(|v| ((v + n / 2) / n) as u8));
        }
    }
    (out, rw, rh)
}

/// A crop of an RGBA8 frame (clamped to it).
fn crop_rgba(rgba: &[u8], w: u32, h: u32, c: (u32, u32, u32, u32)) -> (Vec<u8>, u32, u32) {
    let (x, y) = (c.0.min(w), c.1.min(h));
    let (cw, ch) = (c.2.min(w - x), c.3.min(h - y));
    let mut out = Vec::with_capacity((cw * ch * 4) as usize);
    for row in y..y + ch {
        let a = ((row * w + x) * 4) as usize;
        out.extend_from_slice(&rgba[a..a + (cw * 4) as usize]);
    }
    (out, cw, ch)
}

/// Screenshots being converted, encoded and written on the writers' threads (`ShotWriters`;
/// `maybe_screenshot`); `wait_shots` waits for them at shutdown.
static SHOTS_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Covers GPU readback as well as conversion/encoding. Transfer this guard to the
// writer; all error paths (including failure to spawn it) release the count.
struct PendingShot;
impl PendingShot {
    fn new() -> Self { SHOTS_PENDING.fetch_add(1, std::sync::atomic::Ordering::AcqRel); Self }
}
impl Drop for PendingShot {
    fn drop(&mut self) { SHOTS_PENDING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel); }
}

#[cfg(unix)]
pub fn shots_idle() -> bool {
    SHOT_REQUEST.lock().is_none() && SHOTS_PENDING.load(std::sync::atomic::Ordering::Acquire) == 0
}

type ShotJob = Box<dyn FnOnce() + Send>;

/// The threads that convert, encode and write screenshots: a few that stay, taking turns, made at
/// the first one. A thread for each picture left 11 to 16 MB of the process's memory behind every
/// time (its buffers of tens of MB, the heap's own once the thread was gone): 1,257 pictures of a
/// filmed stretch came to 20 GB of commit in Windows, 2026-12-23.
struct ShotWriters(std::sync::mpsc::SyncSender<ShotJob>);

impl ShotWriters {
    const THREADS: usize = 3;
    /// Pictures waiting for a writer; the next one waits with its flip, rather than memory filling
    /// up with frames of 32 MB.
    const WAITING: usize = 3;

    fn new() -> std::io::Result<ShotWriters> {
        let (to, from) = std::sync::mpsc::sync_channel::<ShotJob>(Self::WAITING);
        let from = std::sync::Arc::new(Mutex::new(from));
        for _ in 0..Self::THREADS {
            let from = from.clone();
            std::thread::Builder::new().name("shot-write".into()).spawn(move || loop {
                let job = from.lock().recv();
                let Ok(job) = job else { return };
                // (In a build that unwinds, a test: one picture's failure is not the next one's.)
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
            })?;
        }
        Ok(ShotWriters(to))
    }

    fn give(&self, job: ShotJob) -> Result<(), String> {
        self.0.send(job).map_err(|_| "its writers are gone".to_string())
    }
}

/// `job` on one of the writers' threads.
fn write_shot(job: ShotJob) -> Result<(), String> {
    static WRITERS: std::sync::OnceLock<Result<ShotWriters, String>> = std::sync::OnceLock::new();
    WRITERS.get_or_init(|| ShotWriters::new().map_err(|e| format!("no writer thread ({e})"))).as_ref().map_err(String::clone)?.give(job)
}

#[cfg(test)]
mod shot_writer_tests {
    use super::*;

    /// Many pictures run on the same few threads, all of them, one that panics between them too.
    #[test]
    fn pictures_share_a_few_threads() {
        let w = ShotWriters::new().unwrap();
        let seen = std::sync::Arc::new(Mutex::new((0, std::collections::HashSet::new())));
        for i in 0..60 {
            let seen = seen.clone();
            w.give(Box::new(move || {
                let mut g = seen.lock();
                g.0 += 1;
                g.1.insert(std::thread::current().id());
                drop(g);
                assert!(i != 7, "one picture fails");
            }))
            .unwrap();
        }
        let t = std::time::Instant::now();
        while seen.lock().0 < 60 && t.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let g = seen.lock();
        assert_eq!(g.0, 60);
        assert!(g.1.len() <= ShotWriters::THREADS);
    }
}

/// Waits (at most 10 s) for the screenshots still being written.
pub fn wait_shots() {
    let t = std::time::Instant::now();
    while SHOTS_PENDING.load(std::sync::atomic::Ordering::Acquire) > 0 && t.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// `imgprobe <flips> <u> <v>` (diagnosis): flips left, and where every GPU-written image is read
/// at each of them (`Images::probe_used`).
pub static PROBE: Mutex<Option<(u32, f32, f32)>> = Mutex::new(None);

#[cfg(unix)]
static RELATIVE_SHOTS: Mutex<Vec<(&'static str, u64, Vec<u64>)>> = Mutex::new(Vec::new());
#[cfg(unix)]
static RELATIVE_SHOTS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(unix)]
pub fn arm_relative_shots(kind: &'static str, variable: &str) {
    let mut offsets: Vec<u64> = std::env::var(variable).unwrap_or_default().split(',')
        .filter_map(|x| x.trim().parse().ok()).filter(|n| (1..=10000).contains(n)).take(8).collect();
    offsets.sort_unstable(); offsets.dedup();
    if offsets.is_empty() { return; }
    let base = crate::gpu::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    crate::info!("relay {kind} captures: base flip {base}, offsets {offsets:?}");
    let mut g = RELATIVE_SHOTS.lock(); g.retain(|(k,_,_)| *k != kind); g.push((kind, base, offsets));
    RELATIVE_SHOTS_ON.store(true, std::sync::atomic::Ordering::Release);
}
#[cfg(unix)]
fn load_offset(base: u64, flip: u64, offsets: &[u64]) -> Option<u64> {
    flip.checked_sub(base).filter(|n| offsets.contains(n))
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
fn maybe_screenshot(b: &DisplayBuffer, flip: u64) {
        let request = SHOT_REQUEST.lock().take();
        let listed = std::env::var("DS_SCREENSHOT").is_ok_and(|list| list.split(',').any(|s| s.trim().parse::<u64>().ok() == Some(flip)));
        if request.is_some() || listed {
            let name = request.map_or_else(|| format!("screenshot-{flip}.png"), |n| format!("{n}.png"));
            match crate::gpu::backend::metal::screenshot(&gpu_backend::FlipItem { address: b.addr, attribute_set: b.set }, &name) {
                Ok(()) => crate::info!("Metal screenshot {name}"),
                Err(e) => crate::warn!("Metal screenshot failed: {e}"),
            }
        }
}

#[cfg(not(all(target_os = "macos", feature = "metal-native")))]
fn maybe_screenshot(b: &DisplayBuffer, flip: u64) {
    let probe = {
        let mut g = PROBE.lock();
        let r = *g;
        if let Some(p) = g.as_mut() {
            p.0 = p.0.saturating_sub(1);
            if p.0 == 0 {
                *g = None;
            }
        }
        r
    };
    if let Some((_, u, v)) = probe {
        if crate::gpu::present::ready() && crate::gpu::exec::enabled() {
            let lines = crate::gpu::images::with(|im| im.probe_used(u, v));
            crate::info!("probe flip {flip}: {} image(s)\n    {}", lines.len(), lines.join("\n    "));
        }
    }
    // (A NaN census a shot's collapsed colour channel asked for: `images::picture_channel_check`.)
    if crate::gpu::images::take_nan_census_request() && crate::gpu::present::ready() && crate::gpu::exec::enabled() {
        let lines = crate::gpu::images::with(|im| im.nan_census());
        crate::warn!("flip {flip}: {}", lines.join("\n    "));
    }
    let (mut requested, pending) = {
        let mut request = SHOT_REQUEST.lock();
        let taken = request.take();
        let pending = taken.as_ref().map(|_| PendingShot::new());
        (taken, pending)
    };
    let mut crop = None;
    let mut half = false;
    let mut reduce = 1u32;
    if requested.is_none() {
        if let Some((start, f)) = *BENCH_FRAMES.lock() {
            requested = Some(format!("bf_{:05}", flip.saturating_sub(start)));
            reduce = f.max(1);
        }
    }
    if requested.is_none() {
        let mut g = BURST.lock();
        if let Some(b) = g.as_mut() {
            requested = Some(format!("{}_{:03}", b.name, b.index));
            crop = b.crop;
            half = b.half;
            b.index += 1;
            b.left = b.left.saturating_sub(1);
            if b.left == 0 {
                *g = None;
            }
        }
    }
    #[cfg(unix)]
    if RELATIVE_SHOTS_ON.load(std::sync::atomic::Ordering::Acquire) {
        let g = RELATIVE_SHOTS.lock();
        for (kind, base, offsets) in g.iter() {
            if let Some(offset) = load_offset(*base, flip, offsets) {
                crate::info!("relay {kind} checkpoint: +{offset} at flip {flip}");
                if requested.is_none() { requested = Some(format!("after-{kind}-{offset:04}")); }
                crate::gpu::framegen::request_dump();
                if *kind == "measure" && Some(&offset) == offsets.first()
                    && std::env::var("DS_CAPTURE_MEASURE").ok().as_deref() == Some("1") {
                    crate::gpu::capture::arm_next();
                }
            }
        }
    }
    let listed = std::env::var("DS_SCREENSHOT").is_ok_and(|list| list.split(',').any(|s| s.trim().parse::<u64>().ok() == Some(flip)));
    if requested.is_none() && !listed {
        return;
    }
    let pending = pending.unwrap_or_else(PendingShot::new);
    // (`shot <name> <address>`: the image rendered at that guest address instead of the display
    // buffer, for looking at a frame's intermediate targets.)
    let other = requested.as_mut().and_then(|n| {
        let (name, at) = n.split_once('@')?;
        let at = u64::from_str_radix(at.trim_start_matches("0x"), 16).ok()?;
        *n = name.to_string();
        Some(at)
    });
    // The buffer is read back here (as flipped); its conversion, PNG encoding
    // and write run on other threads (`ShotWriters`): on this thread they held the
    // flips ~0.5 s per 4K shot (the boss fights' worst frames, 2026-11-01
    // night).
    let read = || -> Result<(crate::gpu::present::DisplayReadback, std::path::PathBuf, bool), String> {
        let readback = match other {
            Some(at) => crate::gpu::present::read_guest_buffer(at, || None, None)?,
            None => crate::gpu::present::read_guest_buffer(b.addr, || registered_size(b), display_format(b.set))?,
        };
        let dir = crate::run_dir().ok_or("no run directory")?;
        let hdr = other.is_none() && PORT.lock().as_ref().and_then(|p| p.sets.get(b.set as usize).copied().flatten()).is_some_and(|a| is_hdr_format(a.pixel_format));
        let name = match &requested {
            Some(n) if !n.is_empty() => format!("{n}.png"),
            _ => format!("screenshot-{flip}.png"),
        };
        Ok((readback, dir.join(name), hdr))
    };
    let addr = b.addr;
    match read() {
        Ok((readback, path, hdr)) => {
            let write = move || {
                let _pending = pending;
                let r = readback.rgba8(hdr).and_then(|(rgba, w, h)| {
                    if let Some(n) = path.file_name().and_then(|n| n.to_str()).filter(|n| n.starts_with("elapsed-")) {
                        crate::gpu::images::picture_channel_check(n, &rgba, w, h);
                    }
                    let (rgba, w, h) = match crop {
                        Some(c) => crop_rgba(&rgba, w, h, c),
                        None => (rgba, w, h),
                    };
                    let (rgba, w, h) = if half { half_rgba(&rgba, w, h) } else { (rgba, w, h) };
                    let (rgba, w, h) = if reduce > 1 { reduce_rgba(&rgba, w, h, reduce) } else { (rgba, w, h) };
                    std::fs::write(&path, crate::gpu::png::encode(w, h, &rgba)).map_err(|e| e.to_string())
                });
                match r {
                    Ok(()) => crate::info!("screenshot of flip {flip} (buffer {addr:#x}): {}", path.display()),
                    Err(e) => crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}"),
                }
            };
            if let Err(e) = write_shot(Box::new(write)) {
                crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}");
            }
        }
        Err(e) => crate::warn!("screenshot of flip {flip} (buffer {addr:#x}) unavailable: {e}"),
    }
}


#[cfg(test)]
mod vrr_status_tests {
    /// Word 1 is the output status's dynamic range: 2 when HDR is reported, 1 for SDR; the rest
    /// (variable refresh) stays 0.
    #[test]
    fn the_status_block_carries_the_dynamic_range() {
        for range in [super::RANGE_HDR, super::RANGE_SDR] {
            let mut b = [0xAAu8; 0x38];
            super::write_vrr_status(&mut b, range);
            assert_eq!(u32::from_le_bytes([b[4], b[5], b[6], b[7]]), range);
            assert!(b[..4].iter().chain(&b[8..]).all(|&x| x == 0));
        }
        assert_eq!(super::RANGE_HDR, 2);
    }
}

#[cfg(all(test, unix))]
mod close_tests {
    #[test]
    fn a_closed_port_is_free_to_open_again() {
        assert_eq!(super::close_port(1), super::ERR_INVALID_HANDLE); // nothing open
        *super::PORT.lock() = Some(super::Port {
            buffers: [None; 16],
            sets: [None; 16],
            flip_rate: 0,
            pending: Default::default(),
            count: 0,
            before: 0,
            process_time: 0,
            tsc: 0,
            flip_arg: -1,
            submit_tsc: 0,
            current: -1,
            last_flip_vblank: 0,
            vblanks: 0,
            vblank_time: 0,
            vblank_tsc: 0,
            gamma: 1.0,
        });
        // Before any flip, neither the last flip nor the buffer shown is number 0.
        let mut status = [0u64; 16];
        assert_eq!(unsafe { super::sceVideoOutGetFlipStatus(1, status.as_mut_ptr().cast()) }, 0);
        assert_eq!((status[0], status[3] as i64, status[7] as i32), (0, -1, -1));
        assert_eq!(super::close_port(2), super::ERR_INVALID_HANDLE); // not our handle
        assert_eq!(super::close_port(1), 0);
        assert!(super::PORT.lock().is_none()); // the next open finds it free
        assert_eq!(super::close_port(1), super::ERR_INVALID_HANDLE);
    }
}

#[cfg(all(test, unix))]
mod shot_lifetime_tests {
    #[test]
    fn readback_and_failed_writer_remain_pending_until_drop() {
        let pending = super::PendingShot::new();
        assert!(!super::shots_idle()); // request already consumed, still reading GPU data
        let writer = move || { let _guard = pending; };
        assert!(!super::shots_idle()); // writer queued but has not started
        drop(writer); // spawn failure also drops its closure
        assert!(super::shots_idle());
    }
}

#[cfg(all(test, unix))]
mod load_shot_tests {
    #[test]
    fn checkpoints_are_relative_to_observed_gameplay_not_startup() {
        assert_eq!(super::load_offset(2400, 2700, &[300, 600]), Some(300));
        assert_eq!(super::load_offset(2400, 300, &[300, 600]), None);
        assert_eq!(super::load_offset(2400, 2701, &[300, 600]), None);
    }
}

/// `DS_FLIP_LATENCY=1` (diagnosis): where a frame's time goes with two display buffers: the
/// graphics queue's wait for a buffer to leave the screen passing (`mark(0)`), the frame's flip
/// committed (its GPU work done, `mark(1)`) and shown at a vblank (`shown`); every 120 flips the
/// spans' medians and 90th percentiles are logged.
pub mod latency {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static AT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static SPANS: parking_lot::Mutex<[Vec<u64>; 3]> = parking_lot::Mutex::new([Vec::new(), Vec::new(), Vec::new()]);
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DS_FLIP_LATENCY").ok().as_deref() == Some("1"))
    }
    pub fn mark(k: usize) {
        if on() {
            AT[k].store(crate::hle::kernel::time::process_time_us(), Relaxed);
        }
    }
    pub fn shown() {
        if !on() {
            return;
        }
        let now = crate::hle::kernel::time::process_time_us();
        let (safe, ready, last_shown) = (AT[0].load(Relaxed), AT[1].load(Relaxed), AT[2].swap(now, Relaxed));
        let mut g = SPANS.lock();
        // shown -> safe pass (the queue resuming), safe pass -> committed, committed -> shown.
        if last_shown > 0 && safe >= last_shown {
            g[0].push(safe - last_shown);
        }
        if ready >= safe && safe > 0 {
            g[1].push(ready - safe);
        }
        if now >= ready && ready > 0 {
            g[2].push(now - ready);
        }
        if g[2].len() >= 120 {
            let f = |v: &mut Vec<u64>| {
                v.sort_unstable();
                let r = if v.is_empty() { "-".into() } else { format!("p50 {:.1} p90 {:.1} ms (n {})", v[v.len() / 2] as f64 / 1e3, v[v.len() * 9 / 10] as f64 / 1e3, v.len()) };
                v.clear();
                r
            };
            let [a, b, c] = &mut *g;
            crate::info!("flip latency: shown->buffer free wait passed {}; ->frame committed {}; ->shown {}", f(a), f(b), f(c));
        }
    }
}

#[cfg(test)]
mod output_call_tests {
    #[test]
    fn the_output_is_reported_as_2160p_unless_1080_is_asked_for() {
        let told = Some(0x8440044);
        for lines in [None, Some(""), Some("2160"), Some("1440")] {
            assert_eq!(super::resolution_for(lines, told), 2, "{lines:?}");
        }
        assert_eq!(super::resolution_for(Some(" 1080 "), told), 1);
        // A title without the bit, or without a param.json, hears 2160p all the same.
        assert_eq!(super::resolution_for(Some("1080"), Some(0xa400050)), 2);
        assert_eq!(super::resolution_for(Some("1080"), None), 2);
    }

    #[test]
    fn a_120_hz_output_is_offered_only_when_asked_for_and_declared() {
        let declared = Some(0x8440044);
        assert!(super::high_refresh_for(Some(" 120 "), declared));
        for (hz, attribute3) in [(None, declared), (Some(""), declared), (Some("60"), declared), (Some("144"), declared), (Some("120"), Some(0x400004)), (Some("120"), None)] {
            assert!(!super::high_refresh_for(hz, attribute3), "{hz:?} {attribute3:?}");
        }
        // Offered: the mode is available and the status tells 119.88 Hz in it; the headset's never.
        assert!(super::output_mode_available(0xF, true) && !super::output_mode_available(0xF, false));
        assert!(super::output_mode_available(1, false) && !super::output_mode_available(0x2000F, true));
        assert_eq!((super::refresh_of(1), super::refresh_of(0xF)), (3, 13));
    }

    /// Marvel's Wolverine calls this before its first frame: the NID must be served.
    #[test]
    fn wqhd_detection_is_served() {
        let mut r = crate::hle::Registry::default();
        super::register(&mut r);
        assert!(r.lookup("libSceVideoOut", "w7Ipp9Xl7hg").is_some());
        assert!(r.lookup("libSceVideoOutVrrStatus", "gWT7X8H0bYs").is_some());
    }

    /// The variable-refresh setter is served (a title exits at its first frame without it) and
    /// accepts any value: presentation is at a fixed rate.
    #[test]
    fn vrr_status_setter_is_served_and_accepts() {
        let mut r = crate::hle::Registry::default();
        super::register(&mut r);
        assert!(r.lookup("libSceVideoOutVrrStatus", "LibwuIonIBw").is_some());
        assert_eq!(unsafe { super::videoout_vrr_status_set(0x1000, 1, 0) }, 0);
        assert_eq!(unsafe { super::videoout_vrr_status_set(0x1000, 0, 0) }, 0);
    }
}
