//! Time sources: process time, TSC, clocks and sleeping.

use super::errno::*;
use super::sce;
use crate::hle::Registry;
use crate::{reg, sysv};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct Clock {
    start: Instant,
    tsc_hz: u64,
    /// The host's counter at `start`.
    tsc0: u64,
    /// The wall clock at `start`: the title's wall clock runs from it at its own rate.
    wall: Duration,
}

/// `DS_GUEST_CLOCK_DIV=<n>` (diagnosis, at boot, 2 to 16; off by default), or live with
/// `tune guest_clock_div <n>` (`set_clock_div`): the title's time runs n times slower than real
/// time, every source from the one scale so that they agree: process time, the clocks
/// (monotonic, uptime, CPU time, wall clock), the library's TSC counter (`guest_tsc`: the title's
/// time in ticks of the host's frequency, which is what it is told; a TSC read with the
/// instruction itself stays the host's), sleeps (n times as long), the vblanks (their rate over
/// n, `videoout`) and the process times and counters stamped on vblanks, flips, pad states and
/// memory-command time writes. So a frame made in 70 ms at n = 4 steps the game by about 17 ms,
/// as at 60 frames a second: what is wrong only at a low frame rate (a step of the game's own
/// timing, temporal filters, motion blur) goes away. A change goes on from the title's time then
/// (never backwards). Not covered: relative timeouts of waits (semaphores, event flags,
/// condition variables: safety limits, not the game's clock). Audio output is paced to it
/// (`pace_audio`).
pub fn clock_div() -> u32 {
    boot_div();
    DIV.load(Ordering::Relaxed)
}

/// The divisor now (`clock_div`); 1 until the boot setting or `tune guest_clock_div` sets one.
static DIV: AtomicU32 = AtomicU32::new(1);
/// Whether the title's time has ever been scaled: from then on it is `Scale`'s, never the host's.
static SCALED: AtomicBool = AtomicBool::new(false);
/// The title's time and the real time (both since the start) at the last change of the divisor.
static SCALE: parking_lot::RwLock<Scale> = parking_lot::RwLock::new(Scale { guest: Duration::ZERO, real: Duration::ZERO, stood: Duration::ZERO, div: 1, stopped: false });

#[derive(Clone, Copy, Debug, PartialEq)]
struct Scale {
    guest: Duration,
    real: Duration,
    /// How long it had stood still by then, in real time.
    stood: Duration,
    div: u32,
    /// The title's time stands still at `guest` (`stop_clock`).
    stopped: bool,
}

impl Scale {
    /// The title's time at real time `real` (since the start): from the last change at 1/div.
    fn guest_at(&self, real: Duration) -> Duration {
        if self.stopped {
            return self.guest;
        }
        self.guest + real.saturating_sub(self.real) / self.div
    }

    /// The scale after a change to `div` at real time `real`: the title's time goes on from where
    /// it is (never backwards), at the new rate.
    fn rebased(&self, real: Duration, div: u32) -> Scale {
        Scale { guest: self.guest_at(real).max(self.guest), real: real.max(self.real), stood: self.stood_at(real), div: div.clamp(1, 16), stopped: self.stopped }
    }

    /// How long the title's time has stood still by real time `real`, in all.
    fn stood_at(&self, real: Duration) -> Duration {
        self.stood + if self.stopped { real.saturating_sub(self.real) } else { Duration::ZERO }
    }
}

/// `DS_GUEST_CLOCK_DIV` read once, at the first use: the divisor from the start.
fn boot_div() {
    static BOOT: OnceLock<()> = OnceLock::new();
    BOOT.get_or_init(|| {
        let n = div_of(std::env::var("DS_GUEST_CLOCK_DIV").ok().as_deref());
        if n > 1 {
            crate::info!("the title's clock runs {n} times slower than real time (DS_GUEST_CLOCK_DIV, diagnosis)");
            *SCALE.write() = Scale { guest: Duration::ZERO, real: Duration::ZERO, stood: Duration::ZERO, div: n, stopped: false };
            DIV.store(n, Ordering::Relaxed);
            SCALED.store(true, Ordering::Release);
        }
    });
}

/// `tune guest_clock_div <n>` (diagnosis, 1 to 16): from now on the title's time runs n times
/// slower than real time (1: at real time again), every source together (process time, clocks,
/// the library's TSC counter, sleeps, vblanks, audio pacing), going on from its value now.
/// A TSC read with the instruction itself (not through the library) stays the host's.
pub fn set_clock_div(n: u32) -> u32 {
    boot_div();
    let n = n.clamp(1, 16);
    let real = CLOCK.get().map_or(Duration::ZERO, |c| c.start.elapsed());
    let mut g = SCALE.write();
    *g = g.rebased(real, n);
    DIV.store(n, Ordering::Relaxed);
    SCALED.store(true, Ordering::Release);
    crate::info!("the title's clock runs {n} times slower than real time from its {:.3} s on (tune guest_clock_div)", g.guest.as_secs_f64());
    n
}

/// Who holds the title's time (`stop_clock`): it goes on once nobody does.
#[derive(Clone, Copy)]
pub enum Stop {
    /// A frame waits for shaders (`gpu::shaderpause`).
    Shaders = 1,
    /// Handed-over programs are built before playing (`gpu::buildfirst`).
    BuildFirst = 4,
    /// The panel is open, or another window in front (`userpause`).
    User = 2,
}

static STOPS: parking_lot::Mutex<u32> = parking_lot::Mutex::new(0);

/// The title's time stands still from now on, every source of it: process time, the clocks, the
/// library's TSC counter and translated `rdtsc`. Until `run_clock` for each `who` that asked.
pub fn stop_clock(who: Stop) {
    let mut g = STOPS.lock();
    if *g == 0 {
        set_stopped(true);
    }
    *g |= who as u32;
}

/// The title's time goes on from where it stood, unless someone else still holds it.
pub fn run_clock(who: Stop) {
    let mut g = STOPS.lock();
    let was = *g;
    *g &= !(who as u32);
    if was != 0 && *g == 0 {
        set_stopped(false);
    }
}

/// Whether the title's time stands still.
pub fn stands_still() -> bool {
    *STOPS.lock() != 0
}

fn set_stopped(stop: bool) {
    boot_div();
    let real = CLOCK.get().map_or(Duration::ZERO, |c| c.start.elapsed());
    let mut g = SCALE.write();
    *g = Scale { stopped: stop, ..g.rebased(real, g.div) };
    SCALED.store(true, Ordering::Release);
    // (Elsewhere the title's own `rdtsc` is the host's instruction: it runs on.)
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    recomp::interp::stop_tsc(stop);
}

/// `DS_GUEST_CLOCK_DIV`'s value as the divisor: 2 to 16, anything else 1 (off).
fn div_of(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| (2..=16).contains(n)).unwrap_or(1)
}

/// Real time `d` as the title's time.
pub fn guest_span(d: Duration) -> Duration {
    d / clock_div()
}

/// Audio output at the title's clock (`DS_GUEST_CLOCK_DIV`): a buffer of `d` of sound, pushed
/// on the output `key`, takes n times `d` of real time from the last one's end (the caller
/// sleeps until then), so that a scene that follows its sound runs n times slower too. Nothing
/// at n = 1. The sound itself then plays with gaps.
pub fn pace_audio(key: u64, d: Duration) {
    let n = clock_div();
    if n <= 1 {
        return;
    }
    std::thread::sleep(audio_wait(key, d * n, Instant::now()));
}

/// How long a push on `key` waits so that pushes are `span` apart (`pace_audio`).
fn audio_wait(key: u64, span: Duration, now: Instant) -> Duration {
    static NEXT: std::sync::Mutex<Option<std::collections::HashMap<u64, Instant>>> = std::sync::Mutex::new(None);
    let mut g = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    let next = g.get_or_insert_with(Default::default).entry(key).or_insert(now);
    // (Behind by more than a span, e.g. after a load: start afresh, no burst to catch up.)
    let start = if *next + span < now { now } else { (*next).max(now) };
    *next = start + span;
    start.saturating_duration_since(now)
}

/// The title's time `d` as real time (a sleep's length).
pub fn real_span(d: Duration) -> Duration {
    d * clock_div()
}

static CLOCK: OnceLock<Clock> = OnceLock::new();

/// Measures the TSC frequency against the monotonic clock (guest code may read
/// the TSC directly with rdtsc, so the reported frequency must be the host's).
pub fn init() {
    CLOCK.get_or_init(|| {
        let t0 = Instant::now();
        let c0 = crate::hostarch::cycles();
        std::thread::sleep(Duration::from_millis(100));
        let c1 = crate::hostarch::cycles();
        let dt = t0.elapsed().as_secs_f64();
        // (On ARM the counter is nanoseconds by definition, `hostarch::cycles`: exactly 1 GHz, which
        // a preempted calibration could get wrong for the whole run.)
        #[cfg(target_arch = "aarch64")]
        let hz = { let _ = (c0, c1, dt); 1_000_000_000 };
        #[cfg(not(target_arch = "aarch64"))]
        let hz = ((c1 - c0) as f64 / dt) as u64;
        crate::info!("TSC frequency calibrated at {:.3} MHz", hz as f64 / 1e6);
        Clock { start: Instant::now(), tsc0: crate::hostarch::cycles(), tsc_hz: hz, wall: realtime() }
    });
}

fn clock() -> &'static Clock {
    CLOCK.get().expect("time::init not called")
}

/// Real time since the start, in microseconds (the runtime's own time: logs, reports).
pub fn process_time_us() -> u64 {
    clock().start.elapsed().as_micros() as u64
}

/// The title's process time in microseconds (`clock_div`).
pub fn guest_time_us() -> u64 {
    guest_elapsed().as_micros() as u64
}

fn guest_elapsed() -> Duration {
    let real = clock().start.elapsed();
    boot_div();
    if !SCALED.load(Ordering::Acquire) {
        return real;
    }
    SCALE.read().guest_at(real)
}

/// How long the title's time has stood still so far (`stop_clock`), in real time.
fn stood() -> Duration {
    if !SCALED.load(Ordering::Acquire) {
        return Duration::ZERO;
    }
    let real = clock().start.elapsed();
    SCALE.read().stood_at(real)
}

/// A sleep of at least this long stands still with the title's clock. (Shorter ones are turns of a
/// loop that looks for something, maybe the very work the clock waits for.)
const HELD_SLEEP: Duration = Duration::from_millis(100);

/// What is left of a sleep of `span` (real time) that began `slept` ago, the title's time having
/// stood still for `stood` of it. At least 10 ms while anything is: a clock that still stands is
/// looked at again then.
fn sleep_left(span: Duration, slept: Duration, stood: Duration) -> Option<Duration> {
    let left = (span + stood).saturating_sub(slept);
    (!left.is_zero()).then(|| left.max(Duration::from_millis(10)))
}

/// A sleep of the title's, `d` of its own time: it doesn't end while the clock stands still. (A
/// PS5 that suspends a title stops its sleeps too. GTA VI ends itself once 30 sleeps of a second
/// pass without a frame: with only the clocks stopped it did so while its shaders were made.)
fn title_sleep(d: Duration, sleep: impl Fn(Duration)) {
    use crate::hle::kernel::guest_exception;
    let span = real_span(d);
    if d < HELD_SLEEP {
        return guest_exception::sleep(span, sleep);
    }
    let (t, before) = (Instant::now(), stood());
    guest_exception::sleep(span, &sleep);
    while let Some(left) = sleep_left(span, t.elapsed(), stood().saturating_sub(before)) {
        guest_exception::sleep(left, &sleep);
    }
}

/// The host's TSC frequency.
pub fn tsc_hz() -> u64 {
    clock().tsc_hz
}

/// The TSC frequency the title is told: the host's (the divisor can change while the title runs,
/// after it read the frequency: the library's counter is scaled instead, `guest_tsc`).
pub fn guest_tsc_hz() -> u64 {
    clock().tsc_hz
}

/// The TSC counter the library gives the title: the host's until the title's time is scaled, then
/// the counter at the start plus the title's time in ticks.
pub fn guest_tsc() -> u64 {
    boot_div();
    if !SCALED.load(Ordering::Acquire) {
        return crate::hostarch::cycles();
    }
    let c = clock();
    c.tsc0.wrapping_add(ticks_of(guest_elapsed(), c.tsc_hz))
}

/// `d` in ticks of `hz`.
fn ticks_of(d: Duration, hz: u64) -> u64 {
    (d.as_nanos() * hz as u128 / 1_000_000_000) as u64
}

#[cfg(unix)]
pub fn initialized_tsc_hz() -> Option<u64> {
    CLOCK.get().map(|c| c.tsc_hz)
}

fn realtime() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

/// The wall clock as the title sees it: real while its clock runs at real time, else from the
/// start's wall time at the title's rate.
pub(super) fn guest_realtime() -> Duration {
    boot_div();
    if !SCALED.load(Ordering::Acquire) {
        return realtime();
    }
    clock().wall + guest_elapsed()
}

const CLOCK_REALTIME: i32 = 0;
const CLOCK_VIRTUAL: i32 = 1;
const CLOCK_PROF: i32 = 2;
const CLOCK_MONOTONIC: i32 = 4;
const CLOCK_UPTIME: i32 = 5;
const CLOCK_UPTIME_PRECISE: i32 = 7;
const CLOCK_UPTIME_FAST: i32 = 8;
const CLOCK_REALTIME_PRECISE: i32 = 9;
const CLOCK_REALTIME_FAST: i32 = 10;
const CLOCK_MONOTONIC_PRECISE: i32 = 11;
const CLOCK_MONOTONIC_FAST: i32 = 12;
const CLOCK_SECOND: i32 = 13;
const CLOCK_THREAD_CPUTIME_ID: i32 = 14;
const CLOCK_PROCESS_CPUTIME_ID: i32 = 15;

pub(crate) fn clock_value(id: i32) -> Option<Duration> {
    Some(match id {
        CLOCK_REALTIME | CLOCK_REALTIME_PRECISE | CLOCK_REALTIME_FAST => guest_realtime(),
        CLOCK_SECOND => Duration::from_secs(guest_realtime().as_secs()),
        CLOCK_MONOTONIC | CLOCK_MONOTONIC_PRECISE | CLOCK_MONOTONIC_FAST | CLOCK_UPTIME | CLOCK_UPTIME_PRECISE
        | CLOCK_UPTIME_FAST => guest_elapsed() + Duration::from_secs(1),
        CLOCK_VIRTUAL | CLOCK_PROF | CLOCK_THREAD_CPUTIME_ID | CLOCK_PROCESS_CPUTIME_ID => guest_elapsed(),
        _ => return None,
    })
}

unsafe fn write_ts(ts: *mut i64, d: Duration) {
    unsafe {
        *ts = d.as_secs() as i64;
        *ts.add(1) = d.subsec_nanos() as i64;
    }
}

pub fn sleep_us(us: u64) {
    let _c = crate::hle::waitcensus::scope(|| "usleep".into(), us);
    if us == 0 {
        std::thread::yield_now();
    } else {
        title_sleep(Duration::from_micros(us), crate::thread::exact_sleep);
    }
}

use crate::platform::time::zone_at_utc;

sysv! {
    /// SceKernelTimesec {time_t t; u32 westsec; u32 dstsec} (layout confirmed by libc's use).
    fn sceKernelConvertUtcToLocaltime(t: i64, local: *mut i64, ts: *mut u8, dst: *mut i32) -> i32 {
        let Some((west, dstsec)) = zone_at_utc(t) else { return sce(EINVAL) };
        let l = t - west as i64 + dstsec as i64;
        if !local.is_null() { *local = l; }
        if !ts.is_null() {
            *(::platform::guestspace::host(ts as u64) as *mut i64) = t;
            *(ts.add(8) as *mut u32) = west as u32;
            *(ts.add(12) as *mut u32) = dstsec as u32;
        }
        if !dst.is_null() { *dst = dstsec; }
        0
    }
    fn sceKernelConvertLocaltimeToUtc(local: i64, isdst: i64, utc: *mut i64, ts: *mut u8, dst: *mut i32) -> i32 {
        // Find the UTC instant whose local time is `local` (DST at that instant).
        let Some((west, _)) = zone_at_utc(local) else { return sce(EINVAL) };
        let mut u = local + west as i64;
        if let Some((_, d)) = zone_at_utc(u) {
            u -= d as i64;
        }
        let (west, dstsec) = zone_at_utc(u).unwrap_or((west, 0));
        if !utc.is_null() { *utc = u; }
        if !ts.is_null() {
            *(::platform::guestspace::host(ts as u64) as *mut i64) = u;
            *(ts.add(8) as *mut u32) = west as u32;
            *(ts.add(12) as *mut u32) = dstsec as u32;
        }
        if !dst.is_null() { *dst = dstsec; }
        0
    }
    fn sceKernelGetProcessTime() -> u64 { guest_time_us() }
    fn sceKernelGetProcessTimeCounter() -> u64 { guest_tsc() }
    fn sceKernelGetProcessTimeCounterFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelReadTsc() -> u64 { guest_tsc() }
    fn sceKernelGetTscFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelUsleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sceKernelSleep(s: u32) -> i32 { title_sleep(Duration::from_secs(s as u64), std::thread::sleep); 0 }
    fn sceKernelNanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { return sce(EINVAL); }
        let _c = crate::hle::waitcensus::scope(|| "nanosleep".into(), (*req).max(0) as u64 * 1_000_000 + (*req.add(1)).clamp(0, 999_999_999) as u64 / 1000);
        title_sleep(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32), crate::thread::exact_sleep);
        if !rem.is_null() { *rem = 0; *rem.add(1) = 0; }
        0
    }
    fn sceKernelClockGettime(id: i32, ts: *mut i64) -> i32 {
        if ts.is_null() { return sce(EFAULT); }
        match clock_value(id) { Some(d) => { write_ts(ts, d); 0 } None => sce(EINVAL) }
    }
    fn sceKernelClockGetres(id: i32, ts: *mut i64) -> i32 {
        if ts.is_null() { return sce(EFAULT); }
        write_ts(ts, Duration::from_nanos(1));
        0
    }
    fn sceKernelGettimeofday(tv: *mut i64) -> i32 {
        if tv.is_null() { return sce(EFAULT); }
        let d = guest_realtime();
        *tv = d.as_secs() as i64;
        *tv.add(1) = d.subsec_micros() as i64;
        0
    }
    fn sceKernelGettimezone(tz: *mut i32) -> i32 {
        if !tz.is_null() { *tz = 0; *tz.add(1) = 0; }
        0
    }
    fn clock_gettime(id: i32, ts: *mut i64) -> i32 {
        match clock_value(id) { Some(d) if !ts.is_null() => { write_ts(ts, d); 0 } _ => { super::set_errno(EINVAL); -1 } }
    }
    fn clock_getres(id: i32, ts: *mut i64) -> i32 {
        if !ts.is_null() { write_ts(ts, Duration::from_nanos(1)); }
        0
    }
    fn gettimeofday(tv: *mut i64, tz: *mut i32) -> i32 {
        if !tv.is_null() {
            let d = guest_realtime();
            *tv = d.as_secs() as i64;
            *tv.add(1) = d.subsec_micros() as i64;
        }
        if !tz.is_null() { *tz = 0; *tz.add(1) = 0; }
        0
    }
    fn nanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { super::set_errno(EINVAL); return -1; }
        let _c = crate::hle::waitcensus::scope(|| "nanosleep".into(), (*req).max(0) as u64 * 1_000_000 + (*req.add(1)).clamp(0, 999_999_999) as u64 / 1000);
        title_sleep(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32), crate::thread::exact_sleep);
        if !rem.is_null() { *rem = 0; *rem.add(1) = 0; }
        0
    }
    fn usleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sleep(s: u32) -> u32 { title_sleep(Duration::from_secs(s as u64), std::thread::sleep); 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelConvertUtcToLocaltime, sceKernelConvertLocaltimeToUtc,
        sceKernelGetProcessTime, sceKernelGetProcessTimeCounter, sceKernelGetProcessTimeCounterFrequency,
        sceKernelReadTsc, sceKernelGetTscFrequency, sceKernelUsleep, sceKernelSleep, sceKernelNanosleep,
        sceKernelClockGettime, sceKernelClockGetres, sceKernelGettimeofday, sceKernelGettimezone,
    ]);
    reg!(r, "libScePosix", [clock_gettime, clock_getres, gettimeofday, nanosleep, usleep, sleep]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audio at the title's clock: pushes come a span apart from the first, a push early waits
    /// for its turn, and one far behind (after a load) starts afresh instead of bursting.
    #[test]
    fn audio_pushes_are_paced_a_span_apart() {
        let (t0, span) = (Instant::now(), Duration::from_millis(20));
        let key = 0xA0D1_0000;
        assert_eq!(audio_wait(key, span, t0), Duration::ZERO);
        assert_eq!(audio_wait(key, span, t0 + Duration::from_millis(5)), Duration::from_millis(15));
        assert_eq!(audio_wait(key, span, t0 + Duration::from_millis(10)), Duration::from_millis(30));
        assert_eq!(audio_wait(key, span, t0 + Duration::from_secs(5)), Duration::ZERO, "far behind: afresh");
        assert_eq!(audio_wait(key, span, t0 + Duration::from_secs(5)), span);
        assert_eq!(audio_wait(key + 1, span, t0 + Duration::from_secs(5)), Duration::ZERO, "outputs paced apart");
    }

    #[test]
    fn guest_clock_divisor_is_off_unless_in_range() {
        assert_eq!([div_of(None), div_of(Some("")), div_of(Some("1")), div_of(Some("0")), div_of(Some("17")), div_of(Some("x"))], [1; 6]);
        assert_eq!([div_of(Some("2")), div_of(Some(" 4 ")), div_of(Some("16"))], [2, 4, 16]);
    }

    #[test]
    fn one_scale_for_time_ticks_and_sleeps() {
        // Off (no DS_GUEST_CLOCK_DIV in tests): the title's time is real time.
        assert_eq!(clock_div(), 1);
        let d = Duration::from_millis(70);
        assert_eq!((guest_span(d), real_span(d)), (d, d));
        // With n: a span of real time is 1/n of the title's and its sleeps n times as long; the
        // library's TSC counter advances by the title's time in ticks of the host's frequency.
        let n = 4u32;
        let hz = 3_000_000_000u64;
        assert_eq!(d / n, Duration::from_micros(17_500));
        assert_eq!(ticks_of(d / n, hz), 52_500_000);
        assert_eq!(Duration::from_micros(17_500) * n, d);
    }

    /// `stop_clock`: the title's time stands still, and goes on from there at the same rate.
    #[test]
    fn a_stopped_clock_stands_still_and_goes_on_from_there() {
        let sec = Duration::from_secs;
        let s = Scale { guest: Duration::ZERO, real: Duration::ZERO, stood: Duration::ZERO, div: 2, stopped: false };
        let stopped = Scale { stopped: true, ..s.rebased(sec(10), 2) };
        assert_eq!((stopped.guest_at(sec(10)), stopped.guest_at(sec(70))), (sec(5), sec(5)));
        let again = Scale { stopped: false, ..stopped.rebased(sec(70), 2) };
        assert_eq!((again.guest_at(sec(70)), again.guest_at(sec(74))), (sec(5), sec(7)));
    }

    /// A long sleep takes as much longer as the clock stood still meanwhile, however often.
    #[test]
    fn a_sleep_stands_still_with_the_clock() {
        let sec = Duration::from_secs;
        let s = Scale { guest: Duration::ZERO, real: Duration::ZERO, stood: Duration::ZERO, div: 1, stopped: false };
        let stopped = Scale { stopped: true, ..s.rebased(sec(10), 1) };
        assert_eq!((s.stood_at(sec(10)), stopped.stood_at(sec(10)), stopped.stood_at(sec(40))), (sec(0), sec(0), sec(30)));
        let again = Scale { stopped: false, ..stopped.rebased(sec(40), 1) };
        assert_eq!(again.stood_at(sec(50)), sec(30));
        let twice = Scale { stopped: true, ..again.rebased(sec(50), 1) };
        assert_eq!(twice.stood_at(sec(55)), sec(35));
        // A sleep of a second, begun half a second before the clock stopped for 30 s.
        let ms = Duration::from_millis;
        assert_eq!(sleep_left(sec(1), ms(1000), ms(500)), Some(ms(500)));
        assert_eq!(sleep_left(sec(1), ms(30_900), sec(30)), Some(ms(100)));
        assert_eq!(sleep_left(sec(1), ms(31_000), sec(30)), None);
        assert_eq!(sleep_left(sec(1), ms(30_999), sec(30)), Some(ms(10)));
        assert_eq!(sleep_left(sec(1), ms(1000), Duration::ZERO), None, "the clock ran: as it was");
    }

    #[test]
    fn the_divisor_changes_live_and_time_never_goes_back() {
        let ms = Duration::from_millis;
        let s = Scale { guest: Duration::ZERO, real: Duration::ZERO, stood: Duration::ZERO, div: 1, stopped: false };
        // At real time first: the title's time is the real time.
        assert_eq!(s.guest_at(ms(10_000)), ms(10_000));
        // To 4 at 10 s: from 10 s of the title's time on, a quarter as fast.
        let s4 = s.rebased(ms(10_000), 4);
        assert_eq!((s4.guest_at(ms(10_000)), s4.guest_at(ms(10_400)), s4.guest_at(ms(14_000))), (ms(10_000), ms(10_100), ms(11_000)));
        // Back to 1 at 14 s: on from 11 s at real time, no jump.
        let s1 = s4.rebased(ms(14_000), 1);
        assert_eq!((s1.guest_at(ms(14_000)), s1.guest_at(ms(15_000))), (ms(11_000), ms(12_000)));
        // A change dated before the last one (a racing reader's clock) never moves time back.
        let back = s1.rebased(ms(13_000), 2);
        assert!(back.guest_at(ms(13_000)) >= ms(11_000) && back.real == ms(14_000));
        // The divisor is held to 1..16.
        assert_eq!((s.rebased(ms(1), 0).div, s.rebased(ms(1), 99).div), (1, 16));
    }
}
