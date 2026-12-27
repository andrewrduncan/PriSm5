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
    /// The title's clock against ours (`DS_GUEST_CLOCK`, diagnosis): 1 unless set.
    guest: f64,
}

/// `DS_GUEST_CLOCK=<x>` (diagnosis only, never for players; 0.1..1, default 1): every time the title
/// is given runs at x of real time: process time, the monotonic and process clocks, video-out's
/// flip and vblank times, and the counter frequencies (`sceKernelGetTscFrequency` and the process
/// time counter's) are reported 1/x times higher, so that the counter, which the title also reads
/// itself with rdtsc, converts to x of the real time too. The wall clock and sleeps stay real.
/// So at 15 frames a second with 0.5 the title sees 30: a test of whether a fault is one of speed.
fn guest_scale() -> f64 {
    scale_of(std::env::var("DS_GUEST_CLOCK").ok().as_deref())
}

fn scale_of(v: Option<&str>) -> f64 {
    v.and_then(|v| v.trim().parse::<f64>().ok()).filter(|x| x.is_finite()).map_or(1.0, |x| x.clamp(0.1, 1.0))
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
        let guest = guest_scale();
        if guest != 1.0 {
            crate::warn!("DS_GUEST_CLOCK: the title's clocks run at x{guest} of real time (diagnosis; reported counter frequency {:.3} MHz)", hz as f64 / guest / 1e6);
        }
        Clock { start: Instant::now(), tsc_hz: hz, guest }
    });
}

fn clock() -> &'static Clock {
    CLOCK.get().expect("time::init not called")
}

pub fn process_time_us() -> u64 {
    clock().start.elapsed().as_micros() as u64
}

pub fn tsc_hz() -> u64 {
    clock().tsc_hz
}

/// Our microseconds as the title's (`DS_GUEST_CLOCK`): the same unless that is set.
pub fn guest_us(us: u64) -> u64 {
    guest_of(us, clock().guest)
}

fn guest_of(us: u64, scale: f64) -> u64 {
    if scale == 1.0 { us } else { (us as f64 * scale) as u64 }
}

/// The counter frequency the title is told (`DS_GUEST_CLOCK`).
fn guest_tsc_hz() -> u64 {
    let c = clock();
    if c.guest == 1.0 { c.tsc_hz } else { (c.tsc_hz as f64 / c.guest) as u64 }
}

/// Elapsed time since the start as the title's (`DS_GUEST_CLOCK`).
fn guest_elapsed() -> Duration {
    Duration::from_micros(guest_us(clock().start.elapsed().as_micros() as u64))
}

#[cfg(unix)]
pub fn initialized_tsc_hz() -> Option<u64> {
    CLOCK.get().map(|c| c.tsc_hz)
}

fn realtime() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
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
        CLOCK_REALTIME | CLOCK_REALTIME_PRECISE | CLOCK_REALTIME_FAST => realtime(),
        CLOCK_SECOND => Duration::from_secs(realtime().as_secs()),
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
        crate::hle::kernel::guest_exception::sleep(Duration::from_micros(us), crate::thread::short_sleep);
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
    fn sceKernelGetProcessTime() -> u64 { guest_us(process_time_us()) }
    fn sceKernelGetProcessTimeCounter() -> u64 { crate::hostarch::cycles() }
    fn sceKernelGetProcessTimeCounterFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelReadTsc() -> u64 { crate::hostarch::cycles() }
    fn sceKernelGetTscFrequency() -> u64 { guest_tsc_hz() }
    fn sceKernelUsleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sceKernelSleep(s: u32) -> i32 { crate::hle::kernel::guest_exception::sleep(Duration::from_secs(s as u64), std::thread::sleep); 0 }
    fn sceKernelNanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { return sce(EINVAL); }
        let _c = crate::hle::waitcensus::scope(|| "nanosleep".into(), (*req).max(0) as u64 * 1_000_000 + (*req.add(1)).clamp(0, 999_999_999) as u64 / 1000);
        crate::hle::kernel::guest_exception::sleep(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32), crate::thread::short_sleep);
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
        let d = realtime();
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
            let d = realtime();
            *tv = d.as_secs() as i64;
            *tv.add(1) = d.subsec_micros() as i64;
        }
        if !tz.is_null() { *tz = 0; *tz.add(1) = 0; }
        0
    }
    fn nanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { super::set_errno(EINVAL); return -1; }
        let _c = crate::hle::waitcensus::scope(|| "nanosleep".into(), (*req).max(0) as u64 * 1_000_000 + (*req.add(1)).clamp(0, 999_999_999) as u64 / 1000);
        crate::hle::kernel::guest_exception::sleep(Duration::new((*req).max(0) as u64, (*req.add(1)).clamp(0, 999_999_999) as u32), crate::thread::short_sleep);
        if !rem.is_null() { *rem = 0; *rem.add(1) = 0; }
        0
    }
    fn usleep(us: u32) -> i32 { sleep_us(us as u64); 0 }
    fn sleep(s: u32) -> u32 { crate::hle::kernel::guest_exception::sleep(Duration::from_secs(s as u64), std::thread::sleep); 0 }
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
    /// `DS_GUEST_CLOCK`: unset or unreadable is real time; a value is held to 0.1..1; at 0.5 the
    /// title's microseconds are half of ours and its counter frequency twice the counter's, so a
    /// span of counter ticks converts to half its real time too.
    #[test]
    fn the_guest_clock_runs_at_its_scale() {
        assert_eq!([super::scale_of(None), super::scale_of(Some("x")), super::scale_of(Some("0.5")), super::scale_of(Some("4")), super::scale_of(Some("0"))], [1.0, 1.0, 0.5, 1.0, 0.1]);
        assert_eq!((super::guest_of(1_000_000, 1.0), super::guest_of(1_000_000, 0.5)), (1_000_000, 500_000));
        let (hz, ticks) = (3_000_000_000f64, 300_000_000f64);
        assert_eq!(ticks / (hz / 0.5), 0.05, "0.1 s of ticks read as 0.05 s");
    }
}
