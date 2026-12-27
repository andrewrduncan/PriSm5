//! Time sources: process time, TSC, clocks and sleeping.

use super::errno::*;
use super::sce;
use crate::hle::Registry;
use crate::{reg, sysv};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct Clock {
    start: Instant,
    tsc_hz: u64,
    /// The wall clock at `start`: the title's wall clock runs from it at its own rate.
    wall: Duration,
}

/// `DS_GUEST_CLOCK_DIV=<n>` (diagnosis, at boot, 2 to 16; off by default): the title's time runs n
/// times slower than real time, every source from the one scale so that they agree: process
/// time, the clocks (monotonic, uptime, CPU time, wall clock), the TSC (its counter stays the
/// host's, read with rdtsc or through the library; its reported frequency is n times the host's,
/// so a tick count converts to n times less time), sleeps (n times as long), the vblanks (their
/// rate over n, `videoout`) and the process times stamped on vblanks, flips and pad states.
/// So a frame made in 70 ms at n = 4 steps the game by about 17 ms, as at 60 frames a second:
/// what is wrong only at a low frame rate (a step of the game's own timing, temporal filters,
/// motion blur) goes away. Not covered: relative timeouts of waits (semaphores, event flags,
/// condition variables: safety limits, not the game's clock) and audio output, which consumes
/// its buffers in real time.
pub fn clock_div() -> u32 {
    static DIV: OnceLock<u32> = OnceLock::new();
    *DIV.get_or_init(|| {
        let n = div_of(std::env::var("DS_GUEST_CLOCK_DIV").ok().as_deref());
        if n > 1 {
            crate::info!("the title's clock runs {n} times slower than real time (DS_GUEST_CLOCK_DIV, diagnosis)");
        }
        n
    })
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
        Clock { start: Instant::now(), tsc_hz: hz, wall: realtime() }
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
    guest_span(clock().start.elapsed())
}

/// The host's TSC frequency.
pub fn tsc_hz() -> u64 {
    clock().tsc_hz
}

/// The TSC frequency the title is told (`clock_div` times the host's).
pub fn guest_tsc_hz() -> u64 {
    clock().tsc_hz * clock_div() as u64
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
fn guest_realtime() -> Duration {
    if clock_div() == 1 {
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
        crate::hle::kernel::guest_exception::sleep(real_span(Duration::from_micros(us)), crate::thread::short_sleep);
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
    fn sceKernelGetProcessTimeCounter() -> u64 { crate::hostarch::cycles() }
    fn sceKernelGetProcessTimeCounterFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelReadTsc() -> u64 { crate::hostarch::cycles() }
    fn sceKernelGetTscFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelUsleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sceKernelSleep(s: u32) -> i32 { crate::hle::kernel::guest_exception::sleep(real_span(Duration::from_secs(s as u64)), std::thread::sleep); 0 }
    fn sceKernelNanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { return sce(EINVAL); }
        let _c = crate::hle::waitcensus::scope(|| "nanosleep".into(), (*req).max(0) as u64 * 1_000_000 + (*req.add(1)).clamp(0, 999_999_999) as u64 / 1000);
        crate::hle::kernel::guest_exception::sleep(real_span(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32)), crate::thread::short_sleep);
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
        crate::hle::kernel::guest_exception::sleep(real_span(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32)), crate::thread::short_sleep);
        if !rem.is_null() { *rem = 0; *rem.add(1) = 0; }
        0
    }
    fn usleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sleep(s: u32) -> u32 { crate::hle::kernel::guest_exception::sleep(real_span(Duration::from_secs(s as u64)), std::thread::sleep); 0 }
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
        // With n: a span of real time is 1/n of the title's, its sleeps n times as long, and a TSC
        // tick count over the reported frequency (n times the host's) gives the same 1/n.
        let n = 4u32;
        let hz = 3_000_000_000u64;
        let ticks = (d.as_secs_f64() * hz as f64) as u64;
        assert_eq!(d / n, Duration::from_micros(17_500));
        assert_eq!(Duration::from_secs_f64(ticks as f64 / (hz * n as u64) as f64).as_micros(), (d / n).as_micros());
        assert_eq!(Duration::from_micros(17_500) * n, d);
    }
}
