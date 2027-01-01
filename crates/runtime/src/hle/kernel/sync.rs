//! Mutexes, condition variables, rwlocks, semaphores and event flags.
//!
//! Guest objects are pointer-sized handles; the guest variable holds a pointer to
//! a host object. Zero (and small constants) are static initializers that are
//! created lazily on first use.

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MUTEX_MAGIC: u64 = 0x4242_4D55_5445_5801;
const COND_MAGIC: u64 = 0x4242_434F_4E44_5601;
const RW_MAGIC: u64 = 0x4242_5257_4C4B_0001;
const SEMA_MAGIC: u64 = 0x4242_5345_4D41_0001;
const EF_MAGIC: u64 = 0x4242_4546_4C47_0001;
const MATTR_MAGIC: u64 = 0x4242_4D41_5454_0001;

pub const MUTEX_ERRORCHECK: i32 = 1;
pub const MUTEX_RECURSIVE: i32 = 2;
pub const MUTEX_NORMAL: i32 = 3;
pub const MUTEX_ADAPTIVE: i32 = 4;

static INIT_LOCK: Mutex<()> = Mutex::new(());

fn tid() -> u64 {
    crate::thread::current().map(|t| t.id).unwrap_or(u64::MAX)
}

/// Relative timeout in microseconds -> deadline.
fn deadline_us(us: u64) -> Instant {
    Instant::now() + Duration::from_micros(us)
}

/// Absolute CLOCK_REALTIME timespec -> deadline. The title made it from its own time of day, so what
/// is left of it counts from that one (`tune abs_wait_clock`, 0: from the host's). The two part for
/// good once the title's time has stood still (`time::stop_clock`: programs built before playing, a
/// frame waiting for shaders, the panel): against the host's clock every end less than that far away
/// lay in the past, and the thread came back at once, over and over.
unsafe fn deadline_abs(ts: *const i64) -> Option<Instant> {
    if ts.is_null() {
        return None;
    }
    let (sec, nsec) = unsafe { (*ts, *ts.add(1)) };
    let target = Duration::new(sec.max(0) as u64, nsec.clamp(0, 999_999_999) as u32);
    let title = super::time::guest_realtime();
    if crate::hle::waitcensus::on() {
        note_abs(target, title);
    }
    let left = if crate::gpu::tune::abs_wait_clock() {
        super::time::real_span(target.saturating_sub(title))
    } else {
        target.saturating_sub(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default())
    };
    Some(Instant::now() + left)
}

/// The census of absolute ends: how far away each lay by the title's own clock, and how far that
/// clock is behind the host's (`DS_WAIT_CENSUS=1`).
fn note_abs(target: Duration, title: Duration) {
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let host = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let left = target.saturating_sub(title);
    let kind = if target <= title { "absolute end, past by the title's clock" } else if target <= host { "absolute end, past by the host's clock only" } else { "absolute end, ahead by both" };
    crate::hle::waitcensus::note(kind, left.as_micros() as u64, 0);
    if SEEN.fetch_add(1, Ordering::Relaxed) < 40 {
        let mono = super::time::clock_value(4).unwrap_or_default();
        crate::info!("absolute wait: end {:.6}, title's time of day {:.6}, host's {:.6}, title's monotonic {:.6}", target.as_secs_f64(), title.as_secs_f64(), host.as_secs_f64(), mono.as_secs_f64());
    }
}

/// Waits of zero in a row that found nothing, each begun within `SPIN_GAP` of the last one's end,
/// before one is given time.
const SPINS: u32 = 1000;
const SPIN_GAP: Duration = Duration::from_micros(50);

/// A thread's row of waits of zero that found nothing: what it asked (object, pattern, mode), how
/// often, and when the last one ended.
#[derive(Clone, Copy)]
struct Spun {
    what: (u64, u64, u32),
    n: u32,
    end: Instant,
}
thread_local!(static SPUN: std::cell::Cell<Option<Spun>> = const { std::cell::Cell::new(None) });

/// A thread asks for `what` with a wait of zero: how many such waits in a row found nothing just
/// before. Whoever did something in between, or got what it asked for, starts afresh.
fn spun(what: (u64, u64, u32)) -> u32 {
    SPUN.get().filter(|l| l.what == what && l.end.elapsed() < SPIN_GAP).map_or(0, |l| l.n)
}

/// How long a wait of zero lasts all the same after `n` in a row, in microseconds. None for a look
/// now and then. A thread that does nothing but that, over and over, keeps a processor busy for
/// nothing; after `SPINS` of them it waits up to `tune spin_wait` us (0: never), and still wakes at
/// once when what it asks for comes. (Wwise's audio thread works its time out as a quarter second
/// times 512 samples / 48000 in whole numbers: always 0.)
fn spun_wait(n: u32) -> u64 {
    if n < SPINS { 0 } else { crate::gpu::tune::spin_wait().min(5_000) }
}

// ---------------------------------------------------------------------------
// Mutex

/// Bytes 0x08-0x40 of the objects behind the title's lock handles, left to the title: its libc
/// reaches into the console's own structures through them. Demon's Souls' does
/// `or dword ptr [mutex + 0x20], 0x100` after `scePthreadMutexInit` of its heaps' locks; with the
/// fields in the compiler's order that hit padding until 2026-12-19, then the magic, and every
/// lock failed (MB-21). Nothing here reads them.
#[derive(Default)]
struct TitleWords {
    _words: [std::sync::atomic::AtomicU32; 14],
}

#[repr(C)]
pub struct GMutex {
    magic: u64,
    title: TitleWords,
    /// (Atomic and locked: a destroyed mutex is handed out again, `retire_mutex`, and a stale
    /// handle of the title's may still read these.)
    kind: std::sync::atomic::AtomicI32,
    name: Mutex<String>,
    state: Mutex<(u64, u32)>, // (owner thread id, recursion count)
    cv: Condvar,
    /// Destroyed by the title and not handed out again yet.
    retired: std::sync::atomic::AtomicBool,
}

const _: () = {
    assert!(std::mem::offset_of!(GMutex, title) == 8 && std::mem::offset_of!(GMutex, kind) == 0x40);
    assert!(std::mem::offset_of!(GCond, title) == 8 && std::mem::offset_of!(GCond, seq) == 0x40);
    assert!(std::mem::offset_of!(GRwLock, title) == 8 && std::mem::offset_of!(GRwLock, state) == 0x40);
};

#[repr(C)]
struct MutexAttr {
    magic: u64,
    kind: i32,
    protocol: i32,
}

impl GMutex {
    fn new(kind: i32, name: &str) -> &'static GMutex {
        // (One the title destroyed `RETIRED_AGE` ago or more, if no thread holds it.)
        let old = {
            let mut r = RETIRED.lock();
            match r.front() {
                Some(&(t, p)) if t.elapsed() >= RETIRED_AGE => {
                    r.pop_front();
                    Some(p)
                }
                _ => None,
            }
        };
        if let Some(p) = old {
            let m: &'static GMutex = unsafe { &*(::platform::guestspace::host(p as u64) as *const GMutex) };
            let idle = m.state.try_lock().is_some_and(|s| s.0 == 0);
            // (One still held stays out of use for good, as every destroyed one did before.)
            if idle {
                m.reset_for_reuse(kind, name);
                MUTEXES_REUSED.fetch_add(1, Ordering::Relaxed);
                return m;
            }
        }
        Box::leak(Box::new(GMutex { magic: MUTEX_MAGIC, title: TitleWords::default(), kind: std::sync::atomic::AtomicI32::new(kind), name: Mutex::new(name.to_string()), state: Mutex::new((0, 0)), cv: Condvar::new(), retired: std::sync::atomic::AtomicBool::new(false) }))
    }

    /// Reinitialize the title-visible words just as for a new mutex.
    fn reset_for_reuse(&self, kind: i32, name: &str) {
        for word in &self.title._words {
            word.store(0, Ordering::Relaxed);
        }
        self.kind.store(kind, Ordering::Relaxed);
        let mut n = self.name.lock();
        n.clear();
        n.push_str(name);
        drop(n);
        self.retired.store(false, Ordering::Release);
    }

    pub fn lock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let me = tid();
        let mut s = self.state.lock();
        if s.0 == me {
            return match self.kind.load(Ordering::Relaxed) {
                MUTEX_RECURSIVE => {
                    s.1 += 1;
                    0
                }
                // (The console's thread library (FreeBSD's) fails an adaptive mutex's relock by
                // its owner as an error-checking one does: titles count on it (Star Wars Racer's
                // engine relocks them).)
                MUTEX_ERRORCHECK | MUTEX_ADAPTIVE => EDEADLK,
                _ => {
                    if try_only {
                        EBUSY
                    } else {
                        crate::error!("self-deadlock on non-recursive mutex '{}' {:#x} (type {}, thread {})", self.name.lock(), self as *const _ as u64, self.kind.load(Ordering::Relaxed), crate::thread::current().map(|t| t.name()).unwrap_or_default());
                        EDEADLK
                    }
                }
            };
        }
        let mut _w = None;
        while s.0 != 0 {
            if try_only {
                return EBUSY;
            }
            if _w.is_none() {
                _w = Some(crate::thread::waiting("mutex", self as *const _ as u64, Some(mutex_detail)));
            }
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&self.cv, &mut s, Some(d)) && s.0 != 0 {
                        super::note_timeout("mutex", self as *const _ as u64, &self.name.lock().clone(), 0);
                        return ETIMEDOUT;
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&self.cv, &mut s),
            }
        }
        *s = (me, 1);
        0
    }

    pub fn unlock(&self) -> i32 {
        let me = tid();
        let mut s = self.state.lock();
        if s.0 != me {
            return EPERM;
        }
        s.1 -= 1;
        if s.1 == 0 {
            s.0 = 0;
            drop(s);
            self.cv.notify_one();
        }
        0
    }

    /// Fully releases the mutex (for condvar waits); returns the recursion count.
    fn release_all(&self) -> Result<u32, i32> {
        let me = tid();
        let mut s = self.state.lock();
        if s.0 != me {
            return Err(EPERM);
        }
        let n = s.1;
        *s = (0, 0);
        drop(s);
        self.cv.notify_one();
        Ok(n)
    }

    fn reacquire(&self, count: u32) {
        let me = tid();
        let mut s = self.state.lock();
        let _w = if s.0 != 0 { Some(crate::thread::waiting("mutex (after cond wait)", self as *const _ as u64, Some(mutex_detail))) } else { None };
        while s.0 != 0 {
            crate::hle::kernel::guest_exception::wait(&self.cv, &mut s);
        }
        *s = (me, count);
    }
}

fn mutex_detail(p: u64) -> String {
    let m = unsafe { &*(::platform::guestspace::host(p as u64) as *const GMutex) };
    let name = m.name.try_lock().map_or("?".to_string(), |n| n.clone());
    match m.state.try_lock() {
        Some(s) if s.0 != 0 => format!("'{name}' owned by thread {} (depth {})", crate::thread::name_of(s.0), s.1),
        Some(_) => format!("'{name}' (free)"),
        None => format!("'{name}'"),
    }
}

/// Mutexes the title destroyed, with when: handed out again by `GMutex::new` after `RETIRED_AGE`
/// if no thread holds them then. Demon's Souls makes and destroys ~230 a second and none was
/// ever let go (leak1 2026-12-19). Never freed (MB-18): a stale copy of the title's handle then
/// names a valid mutex, as it always did, not freed memory; the live objects are bounded by the
/// most the title had at once plus `RETIRED_AGE` of destroys.
static RETIRED: Mutex<std::collections::VecDeque<(Instant, u64)>> = Mutex::new(std::collections::VecDeque::new());
const RETIRED_AGE: Duration = Duration::from_secs(60);
/// Destroyed mutexes handed out again.
pub static MUTEXES_REUSED: AtomicU64 = AtomicU64::new(0);

/// The title destroyed the mutex at `v` (a second destroy through a copy of the handle finds it
/// retired and does nothing).
fn retire_mutex(v: u64) {
    let m = unsafe { &*(::platform::guestspace::host(v as u64) as *const GMutex) };
    if !m.retired.swap(true, Ordering::AcqRel) {
        RETIRED.lock().push_back((Instant::now(), v));
    }
}

unsafe fn mutex_from(slot: *mut u64) -> Result<&'static GMutex, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let m = unsafe { &*(::platform::guestspace::host(v as u64) as *const GMutex) };
        return if m.magic == MUTEX_MAGIC { Ok(m) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(::platform::guestspace::host(v as u64) as *const GMutex) });
    }
    let kind = match v {
        0 => MUTEX_ERRORCHECK,
        1 => MUTEX_ADAPTIVE,
        2 => MUTEX_RECURSIVE,
        3 => MUTEX_NORMAL,
        _ => MUTEX_ERRORCHECK,
    };
    let m = GMutex::new(kind, "static");
    a.store(m as *const _ as u64, Ordering::Release);
    Ok(m)
}

unsafe fn mutex_init(slot: *mut u64, attr: *mut u64, name: &str) -> i32 {
    if slot.is_null() {
        return EINVAL;
    }
    let mut kind = MUTEX_ERRORCHECK;
    if !attr.is_null() {
        let p = unsafe { *attr } as *const MutexAttr;
        if !p.is_null() && unsafe { (*p).magic } == MATTR_MAGIC {
            kind = unsafe { (*p).kind };
        }
    }
    let m = GMutex::new(kind, name);
    unsafe { *slot = m as *const _ as u64 };
    0
}

unsafe fn mattr_init(slot: *mut u64) -> i32 {
    if slot.is_null() {
        return EINVAL;
    }
    let a = Box::into_raw(Box::new(MutexAttr { magic: MATTR_MAGIC, kind: MUTEX_ERRORCHECK, protocol: 0 }));
    unsafe { *slot = a as u64 };
    0
}

unsafe fn mattr_ref<'a>(slot: *mut u64) -> Option<&'a mut MutexAttr> {
    if slot.is_null() {
        return None;
    }
    let p = unsafe { *slot } as *mut MutexAttr;
    if p.is_null() || unsafe { (*p).magic } != MATTR_MAGIC {
        return None;
    }
    Some(unsafe { &mut *p })
}

// ---------------------------------------------------------------------------
// Condition variable

#[repr(C)]
pub struct GCond {
    magic: u64,
    title: TitleWords,
    seq: Mutex<u64>,
    cv: Condvar,
    /// Diagnostics (freeze reports, `cond_detail`): the guest's pthread_cond_t, the mutex of the
    /// latest wait, waiters now, signals and broadcasts so far, and the latest signaller (guest
    /// thread id, 0: none or not a guest thread) with when (process ms).
    slot: u64,
    mutex: AtomicU64,
    waiters: AtomicU64,
    signals: AtomicU64,
    broadcasts: AtomicU64,
    last_by: AtomicU64,
    last_ms: AtomicU64,
}

/// "condvar at <guest address>: mutex ..., N waiting, N signals and N broadcasts, the latest by
/// thread T at X s (Y s ago)": what a guest stuck in a condvar wait waits for (freeze reports).
fn cond_detail(p: u64) -> String {
    let c = unsafe { &*(::platform::guestspace::host(p as u64) as *const GCond) };
    let m = c.mutex.load(Ordering::Relaxed);
    let mutex = if m == 0 { "no mutex yet".to_string() } else { format!("mutex {m:#x} {}", mutex_detail(m)) };
    let (n, b) = (c.signals.load(Ordering::Relaxed), c.broadcasts.load(Ordering::Relaxed));
    let latest = if n + b == 0 {
        "never signalled".to_string()
    } else {
        let at = c.last_ms.load(Ordering::Relaxed) as f64 / 1000.0;
        let ago = crate::log::elapsed_ms() / 1000.0 - at;
        format!("the latest by thread {} at {at:.3} s ({ago:.2} s ago)", crate::thread::name_of(c.last_by.load(Ordering::Relaxed)))
    };
    let seq = c.seq.try_lock().map_or("?".to_string(), |g| g.to_string());
    format!(
        "(pthread_cond_t at {:#x}; {mutex}; {} waiting; sequence {seq}; {n} signals and {b} broadcasts, {latest})",
        c.slot,
        c.waiters.load(Ordering::Relaxed)
    )
}

unsafe fn cond_from(slot: *mut u64) -> Result<&'static GCond, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let c = unsafe { &*(::platform::guestspace::host(v as u64) as *const GCond) };
        return if c.magic == COND_MAGIC { Ok(c) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(::platform::guestspace::host(v as u64) as *const GCond) });
    }
    let c: &'static GCond = Box::leak(Box::new(GCond {
        magic: COND_MAGIC,
        title: TitleWords::default(),
        seq: Mutex::new(0),
        cv: Condvar::new(),
        slot: slot as u64,
        mutex: AtomicU64::new(0),
        waiters: AtomicU64::new(0),
        signals: AtomicU64::new(0),
        broadcasts: AtomicU64::new(0),
        last_by: AtomicU64::new(0),
        last_ms: AtomicU64::new(0),
    }));
    a.store(c as *const _ as u64, Ordering::Release);
    Ok(c)
}

impl GCond {
    fn wait(&self, m: &GMutex, deadline: Option<Instant>) -> i32 {
        let _c = crate::hle::waitcensus::scope(|| "cond".into(), deadline.map_or(0, |d| d.saturating_duration_since(Instant::now()).as_micros() as u64));
        let mut g = self.seq.lock();
        let start = *g;
        let count = match m.release_all() {
            Ok(n) => n,
            Err(e) => return e,
        };
        let mut timed_out = false;
        self.mutex.store(m as *const GMutex as u64, Ordering::Relaxed);
        self.waiters.fetch_add(1, Ordering::Relaxed);
        let _w = crate::thread::waiting(if deadline.is_some() { "cond (timed)" } else { "cond" }, self as *const _ as u64, Some(cond_detail));
        loop {
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&self.cv, &mut g, Some(d)) {
                        timed_out = *g == start;
                        break;
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&self.cv, &mut g),
            }
            if *g != start {
                break;
            }
        }
        drop(g);
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        m.reacquire(count);
        if timed_out {
            super::note_timeout("cond", self as *const _ as u64, "", 0);
            ETIMEDOUT
        } else {
            0
        }
    }
    /// The latest signaller (diagnostics: `cond_detail`).
    fn note_signal(&self, broadcast: bool) {
        (if broadcast { &self.broadcasts } else { &self.signals }).fetch_add(1, Ordering::Relaxed);
        self.last_by.store(crate::thread::current().map_or(0, |t| t.id), Ordering::Relaxed);
        self.last_ms.store(crate::log::elapsed_ms() as u64, Ordering::Relaxed);
    }
    fn signal(&self) {
        self.note_signal(false);
        let mut g = self.seq.lock();
        *g = g.wrapping_add(1);
        self.cv.notify_one();
    }
    fn broadcast(&self) {
        self.note_signal(true);
        let mut g = self.seq.lock();
        *g = g.wrapping_add(1);
        self.cv.notify_all();
    }
}

// ---------------------------------------------------------------------------
// Read/write lock

#[repr(C)]
pub struct GRwLock {
    magic: u64,
    title: TitleWords,
    state: Mutex<(u32, u64)>, // (readers, writer tid)
    cv: Condvar,
}

fn rw_detail(p: u64) -> String {
    let l = unsafe { &*(::platform::guestspace::host(p as u64) as *const GRwLock) };
    match l.state.try_lock() {
        Some(s) if s.1 != 0 => format!("write-locked by thread {}", crate::thread::name_of(s.1)),
        Some(s) => format!("{} reader(s)", s.0),
        None => String::new(),
    }
}

unsafe fn rw_from(slot: *mut u64) -> Result<&'static GRwLock, i32> {
    if slot.is_null() {
        return Err(EINVAL);
    }
    let a = unsafe { AtomicU64::from_ptr(slot) };
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        let c = unsafe { &*(::platform::guestspace::host(v as u64) as *const GRwLock) };
        return if c.magic == RW_MAGIC { Ok(c) } else { Err(EINVAL) };
    }
    let _g = INIT_LOCK.lock();
    let v = a.load(Ordering::Acquire);
    if v > 0x10 {
        return Ok(unsafe { &*(::platform::guestspace::host(v as u64) as *const GRwLock) });
    }
    let c: &'static GRwLock = Box::leak(Box::new(GRwLock { magic: RW_MAGIC, title: TitleWords::default(), state: Mutex::new((0, 0)), cv: Condvar::new() }));
    a.store(c as *const _ as u64, Ordering::Release);
    Ok(c)
}

impl GRwLock {
    fn rdlock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let mut s = self.state.lock();
        let mut _w = None;
        while s.1 != 0 {
            if s.1 == tid() {
                return EDEADLK;
            }
            if try_only {
                return EBUSY;
            }
            if _w.is_none() {
                _w = Some(crate::thread::waiting("rwlock (read)", self as *const _ as u64, Some(rw_detail)));
            }
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&self.cv, &mut s, Some(d)) && s.1 != 0 {
                        super::note_timeout("rwlock (read)", self as *const _ as u64, "", 0);
                        return ETIMEDOUT;
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&self.cv, &mut s),
            }
        }
        s.0 += 1;
        0
    }
    fn wrlock(&self, deadline: Option<Instant>, try_only: bool) -> i32 {
        let me = tid();
        let mut s = self.state.lock();
        if s.1 == me {
            return EDEADLK;
        }
        let mut _w = None;
        while s.0 != 0 || s.1 != 0 {
            if try_only {
                return EBUSY;
            }
            if _w.is_none() {
                _w = Some(crate::thread::waiting("rwlock (write)", self as *const _ as u64, Some(rw_detail)));
            }
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&self.cv, &mut s, Some(d)) && (s.0 != 0 || s.1 != 0) {
                        super::note_timeout("rwlock (write)", self as *const _ as u64, "", 0);
                        return ETIMEDOUT;
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&self.cv, &mut s),
            }
        }
        s.1 = me;
        0
    }
    fn unlock(&self) -> i32 {
        let mut s = self.state.lock();
        if s.1 != 0 {
            if s.1 != tid() {
                return EPERM;
            }
            s.1 = 0;
        } else if s.0 > 0 {
            s.0 -= 1;
        } else {
            return EPERM;
        }
        drop(s);
        self.cv.notify_all();
        0
    }
}

// ---------------------------------------------------------------------------
// Semaphore

pub struct GSema {
    magic: u64,
    name: String,
    count: Mutex<i32>,
    max: i32,
    cv: Condvar,
    /// The count it was created with (CancelSema with a negative count restores it).
    init: i32,
    /// Threads in WaitSema now.
    waiters: std::sync::atomic::AtomicI32,
    /// Bumped by CancelSema: the waiters of the time leave with ECANCELED.
    cancels: std::sync::atomic::AtomicU32,
    /// DeleteSema ran: waiters leave with EACCES.
    deleted: std::sync::atomic::AtomicBool,
    /// Waiting threads' tickets in arrival order (locked under `count`): signalled tokens go
    /// to the first waiter, so a later waiter or a poller cannot take them first.
    queue: Mutex<std::collections::VecDeque<u64>>,
    next_ticket: AtomicU64,
}

impl GSema {
    fn new(name: String, init: i32, max: i32) -> GSema {
        GSema { magic: SEMA_MAGIC, name, count: Mutex::new(init), max, cv: Condvar::new(), init, waiters: Default::default(), cancels: Default::default(), deleted: Default::default(), queue: Mutex::new(Default::default()), next_ticket: AtomicU64::new(0) }
    }
}

fn sema_detail(p: u64) -> String {
    let s = unsafe { &*(::platform::guestspace::host(p as u64) as *const GSema) };
    match s.count.try_lock() {
        Some(c) => format!("'{}' count {}/{}", s.name, *c, s.max),
        None => format!("'{}'", s.name),
    }
}

unsafe fn sema_from<'a>(h: u64) -> Option<&'a GSema> {
    if h == 0 {
        return None;
    }
    let s = unsafe { &*(::platform::guestspace::host(h as u64) as *const GSema) };
    if s.magic == SEMA_MAGIC { Some(s) } else { None }
}

/// POSIX semaphores (`sem_init` ... in libScePosix): kept by the guest address of their
/// `sem_t`, so its layout is the title's own business; each is a kernel semaphore with the
/// POSIX maximum (`SEM_VALUE_MAX`, INT_MAX).
static POSIX_SEMS: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);

fn posix_sem(addr: u64) -> Option<&'static GSema> {
    let h = *POSIX_SEMS.lock().as_ref()?.get(&addr)?;
    unsafe { sema_from(h) }
}

/// Sony's semaphores (`scePthreadSem...`): the title's variable is a handle, as a mutex's is, and
/// works wherever the title copies it. The handles given out and not destroyed.
static PTHREAD_SEMS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// The semaphore of the handle at `slot`.
fn pthread_sem(slot: *const u64) -> Option<&'static GSema> {
    if slot.is_null() {
        return None;
    }
    let h = unsafe { *(::platform::guestspace::host(slot as u64) as *const u64) };
    let s = if PTHREAD_SEMS.lock().as_ref().is_some_and(|m| m.contains(&h)) { unsafe { sema_from(h) } } else { None };
    if s.is_none() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::warn!("a pthread semaphore at {:#x} holds no handle ({h:#x})", slot as u64);
        }
    }
    s
}

/// A POSIX semaphore operation's result: 0, or -1 with `errno` set.
fn posix_ret(e: i32) -> i32 {
    if e == 0 {
        return 0;
    }
    super::set_errno(e);
    -1
}

// (The operations, each an errno or 0, for the POSIX names and Sony's (`scePthreadSem...`), which
// say the error in their result.)

fn psem_init(sem: u64, value: u32, name: String) -> i32 {
    if sem == 0 || value > i32::MAX as u32 {
        return EINVAL;
    }
    let g: &'static GSema = Box::leak(Box::new(GSema::new(name, value as i32, i32::MAX)));
    POSIX_SEMS.lock().get_or_insert_with(Default::default).insert(sem, g as *const GSema as u64);
    0
}

fn psem_destroy(sem: u64) -> i32 {
    if POSIX_SEMS.lock().as_mut().and_then(|m| m.remove(&sem)).is_some() { 0 } else { EINVAL }
}

/// Waits for one count until `deadline` (`None`: no limit).
fn psem_wait(s: Option<&'static GSema>, deadline: Option<Instant>) -> i32 {
    let Some(s) = s else { return EINVAL };
    let _c = crate::hle::waitcensus::scope(|| "posix sem".into(), 0);
    let mut c = s.count.lock();
    let _w = if *c < 1 { Some(crate::thread::waiting("posix sem", s as *const GSema as u64, Some(sema_detail))) } else { None };
    while *c < 1 {
        match deadline {
            Some(d) => {
                if crate::hle::kernel::guest_exception::wait_until(&s.cv, &mut c, Some(d)) && *c < 1 {
                    return ETIMEDOUT;
                }
            }
            None => crate::hle::kernel::guest_exception::wait(&s.cv, &mut c),
        }
    }
    *c -= 1;
    0
}

fn psem_trywait(s: Option<&'static GSema>) -> i32 {
    let Some(s) = s else { return EINVAL };
    let mut c = s.count.lock();
    if *c < 1 {
        return EAGAIN;
    }
    *c -= 1;
    0
}

fn psem_post(s: Option<&'static GSema>) -> i32 {
    let Some(s) = s else { return EINVAL };
    let mut c = s.count.lock();
    if *c == i32::MAX {
        return EOVERFLOW;
    }
    *c += 1;
    s.cv.notify_one();
    0
}

/// The count now.
fn psem_value(s: Option<&'static GSema>) -> Option<i32> {
    s.map(|s| *s.count.lock())
}

// ---------------------------------------------------------------------------
// Event flag

pub struct GEventFlag {
    magic: u64,
    name: String,
    bits: Mutex<u64>,
    cv: Condvar,
}

const EVF_WAITMODE_AND: u32 = 0x01;
const EVF_WAITMODE_OR: u32 = 0x02;
const EVF_WAITMODE_CLEAR_ALL: u32 = 0x10;
const EVF_WAITMODE_CLEAR_PAT: u32 = 0x20;

fn ef_detail(p: u64) -> String {
    let e = unsafe { &*(::platform::guestspace::host(p as u64) as *const GEventFlag) };
    match e.bits.try_lock() {
        Some(b) => format!("'{}' bits {:#x}", e.name, *b),
        None => format!("'{}'", e.name),
    }
}

unsafe fn ef_from<'a>(h: u64) -> Option<&'a GEventFlag> {
    if h == 0 {
        return None;
    }
    let s = unsafe { &*(::platform::guestspace::host(h as u64) as *const GEventFlag) };
    if s.magic == EF_MAGIC { Some(s) } else { None }
}

fn ef_satisfied(bits: u64, pat: u64, mode: u32) -> bool {
    if mode & EVF_WAITMODE_AND != 0 { bits & pat == pat } else { bits & pat != 0 }
}

fn sce_ret(e: i32) -> i32 {
    if e == 0 { 0 } else { sce(e) }
}

sysv! {
    fn scePthreadMutexattrInit(attr: *mut u64) -> i32 { sce_ret(mattr_init(attr)) }
    fn scePthreadMutexattrDestroy(attr: *mut u64) -> i32 {
        if let Some(a) = mattr_ref(attr) { a.magic = 0; drop(Box::from_raw(a as *mut MutexAttr)); *attr = 0; 0 } else { sce(EINVAL) }
    }
    // (The console's thread library refuses a type outside 1-4, the attribute keeping its type:
    // Madden sets 0 and then relocks its error-checking mutexes.)
    fn scePthreadMutexattrSettype(attr: *mut u64, kind: i32) -> i32 {
        match mattr_ref(attr) { Some(_) if !(MUTEX_ERRORCHECK..=MUTEX_ADAPTIVE).contains(&kind) => sce(EINVAL), Some(a) => { a.kind = kind; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrGettype(attr: *mut u64, kind: *mut i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { *kind = a.kind; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrSetprotocol(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.protocol = p; 0 } None => sce(EINVAL) }
    }
    fn scePthreadMutexattrSetpshared(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(_) => 0, None => sce(EINVAL) }
    }
    fn scePthreadMutexInit(m: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        sce_ret(mutex_init(m, attr, if name.is_null() { "mutex" } else { cstr(name) }))
    }
    fn scePthreadMutexDestroy(m: *mut u64) -> i32 {
        if m.is_null() { return sce(EINVAL); }
        let v = std::mem::replace(&mut *m, 0);
        if v > 0x10 && (*(::platform::guestspace::host(v as u64) as *const GMutex)).magic == MUTEX_MAGIC {
            retire_mutex(v);
        }
        0
    }
    fn scePthreadMutexLock(m: *mut u64) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(None, false)), Err(e) => sce(e) }
    }
    fn scePthreadMutexTrylock(m: *mut u64) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(None, true)), Err(e) => sce(e) }
    }
    fn scePthreadMutexTimedlock(m: *mut u64, usec: u32) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.lock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadMutexUnlock(m: *mut u64) -> i32 {
        match mutex_from(m) { Ok(m) => sce_ret(m.unlock()), Err(e) => sce(e) }
    }
    fn scePthreadCondattrInit(attr: *mut u64) -> i32 { if !attr.is_null() { *attr = 1; } 0 }
    fn scePthreadCondattrDestroy(attr: *mut u64) -> i32 { 0 }
    // (Rwlock attributes: the type (the writer preference) is the only one; every rwlock here
    // is fair, so the attribute holds nothing.)
    fn scePthreadRwlockattrInit(attr: *mut u64) -> i32 { if attr.is_null() { return sce(EINVAL); } *attr = 1; 0 }
    fn scePthreadRwlockattrDestroy(attr: *mut u64) -> i32 { 0 }
    fn scePthreadRwlockattrSettype(attr: *mut u64, kind: i32) -> i32 { 0 }
    fn scePthreadRwlockattrGettype(attr: *mut u64, kind: *mut i32) -> i32 { if !kind.is_null() { *kind = 0; } 0 }
    fn scePthreadCondInit(c: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        if c.is_null() { return sce(EINVAL); }
        *c = 0;
        match cond_from(c) { Ok(_) => 0, Err(e) => sce(e) }
    }
    fn scePthreadCondDestroy(c: *mut u64) -> i32 { if !c.is_null() { *c = 0; } 0 }
    fn scePthreadCondWait(c: *mut u64, m: *mut u64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => sce_ret(c.wait(m, None)), _ => sce(EINVAL) }
    }
    fn scePthreadCondTimedwait(c: *mut u64, m: *mut u64, usec: u32) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => sce_ret(c.wait(m, Some(deadline_us(usec as u64)))), _ => sce(EINVAL) }
    }
    fn scePthreadCondSignal(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.signal(); 0 } Err(e) => sce(e) } }
    fn scePthreadCondBroadcast(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.broadcast(); 0 } Err(e) => sce(e) } }
    fn scePthreadRwlockInit(rw: *mut u64, attr: *mut u64, name: *const u8) -> i32 {
        if rw.is_null() { return sce(EINVAL); }
        *rw = 0;
        match rw_from(rw) { Ok(_) => 0, Err(e) => sce(e) }
    }
    fn scePthreadRwlockDestroy(rw: *mut u64) -> i32 { if !rw.is_null() { *rw = 0; } 0 }
    fn scePthreadRwlockRdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(None, false)), Err(e) => sce(e) } }
    fn scePthreadRwlockWrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(None, false)), Err(e) => sce(e) } }
    fn scePthreadRwlockTryrdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(None, true)), Err(e) => sce(e) } }
    fn scePthreadRwlockTrywrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(None, true)), Err(e) => sce(e) } }
    fn scePthreadRwlockTimedrdlock(rw: *mut u64, usec: u32) -> i32 {
        match rw_from(rw) { Ok(l) => sce_ret(l.rdlock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadRwlockTimedwrlock(rw: *mut u64, usec: u32) -> i32 {
        match rw_from(rw) { Ok(l) => sce_ret(l.wrlock(Some(deadline_us(usec as u64)), false)), Err(e) => sce(e) }
    }
    fn scePthreadRwlockUnlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => sce_ret(l.unlock()), Err(e) => sce(e) } }

    // POSIX
    fn pthread_mutexattr_init(attr: *mut u64) -> i32 { mattr_init(attr) }
    fn pthread_mutexattr_destroy(attr: *mut u64) -> i32 {
        if let Some(a) = mattr_ref(attr) { a.magic = 0; drop(Box::from_raw(a as *mut MutexAttr)); *attr = 0; 0 } else { EINVAL }
    }
    fn pthread_mutexattr_settype(attr: *mut u64, kind: i32) -> i32 {
        match mattr_ref(attr) { Some(_) if !(MUTEX_ERRORCHECK..=MUTEX_ADAPTIVE).contains(&kind) => EINVAL, Some(a) => { a.kind = kind; 0 } None => EINVAL }
    }
    fn pthread_mutexattr_setprotocol(attr: *mut u64, p: i32) -> i32 {
        match mattr_ref(attr) { Some(a) => { a.protocol = p; 0 } None => EINVAL }
    }
    fn pthread_mutex_init(m: *mut u64, attr: *mut u64) -> i32 { mutex_init(m, attr, "pmutex") }
    fn pthread_mutex_destroy(m: *mut u64) -> i32 { if m.is_null() { EINVAL } else { *m = 0; 0 } }
    fn pthread_mutex_lock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.lock(None, false), Err(e) => e } }
    fn pthread_mutex_trylock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.lock(None, true), Err(e) => e } }
    fn pthread_mutex_timedlock(m: *mut u64, ts: *const i64) -> i32 {
        match mutex_from(m) { Ok(m) => m.lock(deadline_abs(ts), false), Err(e) => e }
    }
    fn pthread_mutex_unlock(m: *mut u64) -> i32 { match mutex_from(m) { Ok(m) => m.unlock(), Err(e) => e } }
    fn pthread_cond_init(c: *mut u64, attr: *mut u64) -> i32 {
        if c.is_null() { return EINVAL; }
        *c = 0;
        match cond_from(c) { Ok(_) => 0, Err(e) => e }
    }
    fn pthread_cond_destroy(c: *mut u64) -> i32 { if !c.is_null() { *c = 0; } 0 }
    fn pthread_cond_wait(c: *mut u64, m: *mut u64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => c.wait(m, None), _ => EINVAL }
    }
    fn pthread_cond_timedwait(c: *mut u64, m: *mut u64, ts: *const i64) -> i32 {
        match (cond_from(c), mutex_from(m)) { (Ok(c), Ok(m)) => c.wait(m, deadline_abs(ts)), _ => EINVAL }
    }
    fn pthread_cond_signal(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.signal(); 0 } Err(e) => e } }
    fn pthread_cond_broadcast(c: *mut u64) -> i32 { match cond_from(c) { Ok(c) => { c.broadcast(); 0 } Err(e) => e } }
    fn pthread_rwlock_init(rw: *mut u64, attr: *mut u64) -> i32 {
        if rw.is_null() { return EINVAL; }
        *rw = 0;
        match rw_from(rw) { Ok(_) => 0, Err(e) => e }
    }
    fn pthread_rwlock_destroy(rw: *mut u64) -> i32 { if !rw.is_null() { *rw = 0; } 0 }
    fn pthread_rwlock_rdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.rdlock(None, false), Err(e) => e } }
    fn pthread_rwlock_wrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.wrlock(None, false), Err(e) => e } }
    fn pthread_rwlock_tryrdlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.rdlock(None, true), Err(e) => e } }
    fn pthread_rwlock_trywrlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.wrlock(None, true), Err(e) => e } }
    fn pthread_rwlock_unlock(rw: *mut u64) -> i32 { match rw_from(rw) { Ok(l) => l.unlock(), Err(e) => e } }

    // Semaphores
    fn sceKernelCreateSema(out: *mut u64, name: *const u8, attr: u32, init: i32, max: i32, opt: u64) -> i32 {
        if out.is_null() || init < 0 || max <= 0 || init > max { return sce(EINVAL); }
        let s: &'static GSema = Box::leak(Box::new(GSema::new(cstr(name).to_string(), init, max)));
        *out = s as *const _ as u64;
        0
    }
    /// Waiters leave with EACCES (the object itself stays allocated: handles may still be read).
    fn sceKernelDeleteSema(h: u64) -> i32 {
        match sema_from(h) {
            Some(s) => {
                let _c = s.count.lock();
                s.deleted.store(true, Ordering::Relaxed);
                s.cv.notify_all();
                0
            }
            None => sce(ESRCH),
        }
    }
    fn sceKernelWaitSema(h: u64, need: i32, timeout: *mut u32) -> i32 {
        crate::gpu::labelhold::cpu_sync("semaphore", None);
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        if need < 1 || need > s.max { return sce(EINVAL); }
        let _c = crate::hle::waitcensus::scope(|| "sema".into(), if timeout.is_null() { 0 } else { *timeout as u64 });
        let start = Instant::now();
        let deadline = if timeout.is_null() { None } else { Some(deadline_us(*timeout as u64)) };
        let mut c = s.count.lock();
        if s.deleted.load(Ordering::Relaxed) { return sce(EACCES); }
        let _w = if *c < need { Some(crate::thread::waiting("sema", h, Some(sema_detail))) } else { None };
        let epoch = s.cancels.load(Ordering::Relaxed);
        s.waiters.fetch_add(1, Ordering::Relaxed);
        struct Leave<'a>(&'a std::sync::atomic::AtomicI32);
        impl Drop for Leave<'_> {
            fn drop(&mut self) { self.0.fetch_sub(1, Ordering::Relaxed); }
        }
        let _leave = Leave(&s.waiters);
        // FIFO handoff: wait for enough tokens and for this thread's turn.
        let ticket = s.next_ticket.fetch_add(1, Ordering::Relaxed);
        s.queue.lock().push_back(ticket);
        struct Dequeue<'a>(&'a GSema, u64);
        impl Drop for Dequeue<'_> {
            fn drop(&mut self) {
                self.0.queue.lock().retain(|&t| t != self.1);
                self.0.cv.notify_all();
            }
        }
        let _dq = Dequeue(s, ticket);
        let turn = |s: &GSema| s.queue.lock().front() == Some(&ticket);
        while *c < need || !turn(s) {
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&s.cv, &mut c, Some(d)) && (*c < need || !turn(s)) {
                        super::note_timeout("sema", h, &s.name, *timeout as u64);
                        *timeout = 0;
                        return sce(ETIMEDOUT);
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&s.cv, &mut c),
            }
            if s.deleted.load(Ordering::Relaxed) { return sce(EACCES); }
            if s.cancels.load(Ordering::Relaxed) != epoch { return sce(ECANCELED); }
        }
        *c -= need;
        if !timeout.is_null() {
            let el = start.elapsed().as_micros() as u32;
            *timeout = (*timeout).saturating_sub(el);
        }
        0
    }
    fn sceKernelPollSema(h: u64, need: i32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        let mut c = s.count.lock();
        // (Tokens are reserved for queued waiters.)
        if *c < need || !s.queue.lock().is_empty() { return sce(EBUSY); }
        *c -= need;
        0
    }
    fn sceKernelSignalSema(h: u64, n: i32) -> i32 {
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        let mut c = s.count.lock();
        if *c + n > s.max { return sce(EINVAL); }
        *c += n;
        s.cv.notify_all();
        0
    }
    fn sceKernelCancelSema(h: u64, count: i32, waiters: *mut i32) -> i32 {
        // The count becomes `count` (the initial count when negative); every current waiter
        // leaves with ECANCELED; `waiters` gets how many there were.
        let Some(s) = sema_from(h) else { return sce(ESRCH) };
        if count > s.max { return sce(EINVAL); }
        let mut c = s.count.lock();
        if !waiters.is_null() { *waiters = s.waiters.load(Ordering::Relaxed); }
        *c = if count >= 0 { count } else { s.init };
        s.cancels.fetch_add(1, Ordering::Relaxed);
        s.cv.notify_all();
        0
    }

    fn sem_init(sem: u64, pshared: i32, value: u32) -> i32 { posix_ret(psem_init(sem, value, format!("posix sem {sem:#x}"))) }
    fn sem_destroy(sem: u64) -> i32 { posix_ret(psem_destroy(sem)) }
    fn sem_wait(sem: u64) -> i32 { posix_ret(psem_wait(posix_sem(sem), None)) }
    fn sem_timedwait(sem: u64, ts: *const i64) -> i32 {
        if ts.is_null() { return posix_ret(EINVAL); }
        posix_ret(psem_wait(posix_sem(sem), deadline_abs(ts)))
    }
    fn sem_trywait(sem: u64) -> i32 { posix_ret(psem_trywait(posix_sem(sem))) }
    fn sem_post(sem: u64) -> i32 { posix_ret(psem_post(posix_sem(sem))) }
    fn sem_getvalue(sem: u64, out: *mut i32) -> i32 {
        match psem_value(posix_sem(sem)) { Some(n) if !out.is_null() => { *out = n; 0 } _ => posix_ret(EINVAL) }
    }

    /// {semaphore, flags (0 alone), count, name}
    fn scePthreadSemInit(sem: *mut u64, flag: i32, value: u32, name: *const u8) -> i32 {
        if sem.is_null() || flag != 0 || value > i32::MAX as u32 { return sce(EINVAL); }
        let name = if name.is_null() { format!("pthread sem {:#x}", sem as u64) } else { cstr(name).to_string() };
        let h = Box::leak(Box::new(GSema::new(name, value as i32, i32::MAX))) as *const GSema as u64;
        PTHREAD_SEMS.lock().get_or_insert_with(Default::default).insert(h);
        *sem = h;
        0
    }
    fn scePthreadSemDestroy(sem: *mut u64) -> i32 {
        if pthread_sem(sem).is_none() { return sce(EINVAL); }
        let h = std::mem::replace(&mut *sem, 0);
        if let Some(m) = PTHREAD_SEMS.lock().as_mut() { m.remove(&h); }
        0
    }
    fn scePthreadSemWait(sem: *mut u64) -> i32 { sce_ret(psem_wait(pthread_sem(sem), None)) }
    fn scePthreadSemTimedwait(sem: *mut u64, usec: u32) -> i32 { sce_ret(psem_wait(pthread_sem(sem), Some(deadline_us(usec as u64)))) }
    fn scePthreadSemTrywait(sem: *mut u64) -> i32 { sce_ret(psem_trywait(pthread_sem(sem))) }
    fn scePthreadSemPost(sem: *mut u64) -> i32 { sce_ret(psem_post(pthread_sem(sem))) }
    fn scePthreadSemGetvalue(sem: *mut u64, out: *mut i32) -> i32 {
        match psem_value(pthread_sem(sem)) { Some(n) if !out.is_null() => { *out = n; 0 } _ => sce(EINVAL) }
    }

    // Event flags
    fn sceKernelCreateEventFlag(out: *mut u64, name: *const u8, attr: u32, init: u64, opt: u64) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let e: &'static GEventFlag = Box::leak(Box::new(GEventFlag { magic: EF_MAGIC, name: cstr(name).to_string(), bits: Mutex::new(init), cv: Condvar::new() }));
        *out = e as *const _ as u64;
        0
    }
    fn sceKernelDeleteEventFlag(h: u64) -> i32 { match ef_from(h) { Some(_) => 0, None => sce(ESRCH) } }
    fn sceKernelSetEventFlag(h: u64, bits: u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        *e.bits.lock() |= bits;
        e.cv.notify_all();
        0
    }
    fn sceKernelClearEventFlag(h: u64, bits: u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        *e.bits.lock() &= bits;
        0
    }
    fn sceKernelPollEventFlag(h: u64, pat: u64, mode: u32, result: *mut u64) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        let mut b = e.bits.lock();
        if !result.is_null() { *result = *b; }
        if !ef_satisfied(*b, pat, mode) { return sce(EBUSY); }
        if mode & EVF_WAITMODE_CLEAR_ALL != 0 { *b = 0; } else if mode & EVF_WAITMODE_CLEAR_PAT != 0 { *b &= !pat; }
        0
    }
    fn sceKernelWaitEventFlag(h: u64, pat: u64, mode: u32, result: *mut u64, timeout: *mut u32) -> i32 {
        crate::gpu::labelhold::cpu_sync("event flag", None);
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        if mode & (EVF_WAITMODE_AND | EVF_WAITMODE_OR) == 0 { return sce(EINVAL); }
        let _c = crate::hle::waitcensus::scope(|| "event flag".into(), if timeout.is_null() { 0 } else { *timeout as u64 });
        let asked = if timeout.is_null() { None } else { Some(*timeout as u64) };
        // (Only waits of zero that find nothing go on with the row.)
        let row = if asked == Some(0) { spun((h, pat, mode)) } else { 0 };
        SPUN.set(None);
        let deadline = asked.map(|us| deadline_us(if us == 0 { spun_wait(row) } else { us }));
        let mut b = e.bits.lock();
        let _w = if !ef_satisfied(*b, pat, mode) { Some(crate::thread::waiting("event flag", h, Some(ef_detail))) } else { None };
        while !ef_satisfied(*b, pat, mode) {
            match deadline {
                Some(d) => {
                    if crate::hle::kernel::guest_exception::wait_until(&e.cv, &mut b, Some(d)) && !ef_satisfied(*b, pat, mode) {
                        super::note_timeout("event flag", h, &e.name, *timeout as u64);
                        if !result.is_null() { *result = *b; }
                        *timeout = 0;
                        if asked == Some(0) { SPUN.set(Some(Spun { what: (h, pat, mode), n: row.saturating_add(1), end: Instant::now() })); }
                        return sce(ETIMEDOUT);
                    }
                }
                None => crate::hle::kernel::guest_exception::wait(&e.cv, &mut b),
            }
        }
        if !result.is_null() { *result = *b; }
        if mode & EVF_WAITMODE_CLEAR_ALL != 0 { *b = 0; } else if mode & EVF_WAITMODE_CLEAR_PAT != 0 { *b &= !pat; }
        0
    }
    fn sceKernelCancelEventFlag(h: u64, set: u64, waiters: *mut i32) -> i32 {
        let Some(e) = ef_from(h) else { return sce(ESRCH) };
        *e.bits.lock() = set;
        if !waiters.is_null() { *waiters = 0; }
        e.cv.notify_all();
        0
    }
}

// ---------------------------------------------------------------------------
// _umtx_op: FreeBSD's user mutex system call, a futex. Unity's PS5Util waits and wakes with it
// (op WAIT with a relative timeout, op WAKE with a count); its callers spin on it if a wait
// returns at once.

/// Waiters of the umtx words that hash to a bucket: (word address, ticket, woken).
struct UmtxBucket {
    waiters: Mutex<Vec<(u64, u64, bool)>>,
    cv: Condvar,
}

const UMTX_BUCKETS: usize = 64;
static UMTX: [UmtxBucket; UMTX_BUCKETS] = [const { UmtxBucket { waiters: Mutex::new(Vec::new()), cv: Condvar::new() } }; UMTX_BUCKETS];
static UMTX_TICKET: AtomicU64 = AtomicU64::new(1);

fn umtx_bucket(addr: u64) -> &'static UmtxBucket {
    &UMTX[((addr >> 2) as usize ^ (addr >> 12) as usize) % UMTX_BUCKETS]
}

/// The timeout of a wait: `size` 0 or a timespec's size: `ts` is a relative timespec; larger:
/// a `struct _umtx_time {timespec timeout; u32 flags; u32 clockid}`, absolute on that clock
/// when flags has UMTX_ABSTIME (1). Err: a malformed timespec (EINVAL).
unsafe fn umtx_deadline(size: u64, ts: *const i64) -> Result<Option<Instant>, i32> {
    if ts.is_null() {
        return Ok(None);
    }
    let (sec, nsec) = unsafe { (*ts, *ts.add(1)) };
    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
        return Err(EINVAL);
    }
    let d = Duration::new(sec as u64, nsec as u32);
    if size > 16 {
        let (flags, clock) = unsafe { (*(ts.add(2) as *const u32), *(ts.add(2) as *const u32).add(1)) };
        if flags & 1 != 0 {
            // (The clock is the title's: the time left on it as real time, `time::clock_div`.)
            let now = super::time::clock_value(clock as i32).ok_or(EINVAL)?;
            return Ok(Some(Instant::now() + super::time::real_span(d.saturating_sub(now))));
        }
    }
    Ok(Some(Instant::now() + d))
}

/// Sleeps while the word at `addr` (64-bit when `wide`) holds `expected`, until woken or the
/// deadline: 0 (woken, or the word differed), or an errno.
fn umtx_wait(addr: u64, expected: u64, wide: bool, deadline: Option<Instant>) -> i32 {
    let b = umtx_bucket(addr);
    let mut w = b.waiters.lock();
    // (Read under the bucket's lock: a waker stores the word before it wakes, under that lock.)
    let now = unsafe { if wide { *(::platform::guestspace::host(addr as u64) as *const u64) } else { *(::platform::guestspace::host(addr as u64) as *const u32) as u64 } };
    if now != if wide { expected } else { expected as u32 as u64 } {
        return 0;
    }
    let ticket = UMTX_TICKET.fetch_add(1, Ordering::Relaxed);
    w.push((addr, ticket, false));
    let _wait = crate::thread::waiting("umtx", addr, None);
    loop {
        if let Some(i) = w.iter().position(|e| e.1 == ticket) && w[i].2 {
            w.swap_remove(i);
            return 0;
        }
        let timed_out = crate::hle::kernel::guest_exception::wait_until(&b.cv, &mut w, deadline);
        if timed_out && !w.iter().any(|e| e.1 == ticket && e.2) {
            w.retain(|e| e.1 != ticket);
            return ETIMEDOUT;
        }
    }
}

/// Wakes up to `n` waiters of the word at `addr`, the longest waiting first.
fn umtx_wake(addr: u64, n: u64) {
    let b = umtx_bucket(addr);
    let mut w = b.waiters.lock();
    let mut left = n;
    // (Tickets grow, so the lowest unwoken ones of this word waited longest.)
    let mut mine: Vec<usize> = (0..w.len()).filter(|&i| w[i].0 == addr && !w[i].2).collect();
    mine.sort_by_key(|&i| w[i].1);
    for i in mine {
        if left == 0 {
            break;
        }
        w[i].2 = true;
        left -= 1;
    }
    drop(w);
    if left != n {
        b.cv.notify_all();
    }
}

sysv! {
    /// `_umtx_op(obj, op, val, uaddr, uaddr2)`: the futex operations (FreeBSD numbering): WAIT
    /// (2, a long), WAIT_UINT (11) and WAIT_UINT_PRIVATE (15) (an int), with uaddr the timeout's
    /// size and uaddr2 the timeout; WAKE (3) and WAKE_PRIVATE (16) wake `val` waiters;
    /// NWAKE_PRIVATE (21) wakes every waiter of `val` words listed at `obj`. -1 with errno on
    /// failure, as the system call's libc stub.
    fn _umtx_op(obj: u64, op: i32, val: u64, uaddr: u64, uaddr2: *const i64) -> i32 {
        let fail = |e: i32| { super::set_errno(e); -1 };
        match op {
            2 | 11 | 15 => {
                if obj == 0 { return fail(EFAULT); }
                let deadline = match umtx_deadline(uaddr, uaddr2) { Ok(d) => d, Err(e) => return fail(e) };
                match umtx_wait(obj, val, op == 2, deadline) { 0 => 0, e => fail(e) }
            }
            3 | 16 => { umtx_wake(obj, val.min(i32::MAX as u64)); 0 }
            21 => {
                if obj == 0 { return fail(EFAULT); }
                for i in 0..val.min(128) { umtx_wake(*(::platform::guestspace::host(obj as u64) as *const u64).add(i as usize), i32::MAX as u64); }
                0
            }
            _ => {
                crate::warn!("_umtx_op: operation {op} is not implemented (obj {obj:#x} val {val:#x})");
                fail(EINVAL)
            }
        }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [_umtx_op]);
    reg!(r, "libkernel", [
        scePthreadMutexattrInit, scePthreadMutexattrDestroy, scePthreadMutexattrSettype, scePthreadMutexattrGettype,
        scePthreadMutexattrSetprotocol, scePthreadMutexattrSetpshared, scePthreadMutexInit, scePthreadMutexDestroy,
        scePthreadMutexLock, scePthreadMutexTrylock, scePthreadMutexTimedlock, scePthreadMutexUnlock,
        scePthreadCondattrInit, scePthreadCondattrDestroy, scePthreadCondInit, scePthreadCondDestroy,
        scePthreadCondWait, scePthreadCondTimedwait, scePthreadCondSignal, scePthreadCondBroadcast,
        scePthreadRwlockattrInit, scePthreadRwlockattrDestroy, scePthreadRwlockattrSettype,
        scePthreadRwlockattrGettype, scePthreadRwlockInit, scePthreadRwlockDestroy, scePthreadRwlockRdlock, scePthreadRwlockWrlock,
        scePthreadRwlockTryrdlock, scePthreadRwlockTrywrlock, scePthreadRwlockTimedrdlock,
        scePthreadRwlockTimedwrlock, scePthreadRwlockUnlock, sceKernelCreateSema, sceKernelDeleteSema,
        sceKernelWaitSema, sceKernelPollSema, sceKernelSignalSema, sceKernelCancelSema, sceKernelCreateEventFlag,
        sceKernelDeleteEventFlag, sceKernelSetEventFlag, sceKernelClearEventFlag, sceKernelPollEventFlag,
        sceKernelWaitEventFlag, sceKernelCancelEventFlag, scePthreadSemInit, scePthreadSemDestroy, scePthreadSemWait,
        scePthreadSemTimedwait, scePthreadSemTrywait, scePthreadSemPost, scePthreadSemGetvalue,
    ]);
    reg!(r, "libScePosix", [
        pthread_mutexattr_init, pthread_mutexattr_destroy, pthread_mutexattr_settype, pthread_mutexattr_setprotocol,
        pthread_mutex_init, pthread_mutex_destroy, pthread_mutex_lock, pthread_mutex_trylock, pthread_mutex_timedlock,
        pthread_mutex_unlock, pthread_cond_init, pthread_cond_destroy, pthread_cond_wait, pthread_cond_timedwait,
        pthread_cond_signal, pthread_cond_broadcast, pthread_rwlock_init, pthread_rwlock_destroy,
        pthread_rwlock_rdlock, pthread_rwlock_wrlock, pthread_rwlock_tryrdlock, pthread_rwlock_trywrlock,
        pthread_rwlock_unlock, sem_init, sem_destroy, sem_wait,
        sem_timedwait, sem_trywait, sem_post, sem_getvalue,
    ]);
}

/// scePthreadCondBroadcast for other modules (scePthreadCondSignalto).
pub fn cond_broadcast(c: *mut u64) -> i32 {
    match unsafe { cond_from(c) } {
        Ok(c) => {
            c.broadcast();
            0
        }
        Err(e) => sce(e),
    }
}

#[cfg(test)]
mod spin_wait_review_tests {
    use super::*;

    #[test]
    fn spin_wait_review_a_satisfied_zero_request_keeps_result_and_clear() {
        assert!(crate::gpu::tune::set("spin_wait", 200));
        let (mut h, mut result) = (0, 0);
        unsafe {
            assert_eq!(sceKernelCreateEventFlag(&mut h, c"review clear".as_ptr().cast(), 0, 3, 0), 0);
            let mut us = 0;
            assert_eq!(sceKernelWaitEventFlag(h, 1, EVF_WAITMODE_OR | EVF_WAITMODE_CLEAR_PAT, &mut result, &mut us), 0);
            assert_eq!(result, 3);
            assert_eq!(sceKernelPollEventFlag(h, 2, EVF_WAITMODE_OR, &mut result), 0);
            assert_eq!(result, 2, "only the requested bit was cleared");
        }
    }

    #[test]
    fn spin_wait_review_actual_work_gap_after_successful_requests_resets_the_row() {
        assert!(crate::gpu::tune::set("spin_wait", 200));
        let mut h = 0;
        unsafe {
            assert_eq!(sceKernelCreateEventFlag(&mut h, c"review successful polls".as_ptr().cast(), 0, 1, 0), 0);
            let mut us = 0;
            // Every request succeeds immediately; none actually sleeps for the extension.
            for _ in 0..12_000 {
                assert_eq!(sceKernelWaitEventFlag(h, 1, EVF_WAITMODE_OR, std::ptr::null_mut(), &mut us), 0);
            }
            let returned = Instant::now();
            while returned.elapsed() < Duration::from_micros(100) {
                std::hint::spin_loop();
            }
            let gap = returned.elapsed();
            let extension = spun_wait(spun((h, 1, EVF_WAITMODE_OR)));
            eprintln!("successful zero requests; actual work gap {} us (limit 50 us); next extension {} us", gap.as_micros(), extension);
            assert!(gap >= SPIN_GAP);
            assert_eq!(extension, 0, "a gap over 50 us after the actual return must end the row");
        }
    }
}

#[cfg(test)]
mod title_words_tests {
    use super::*;

    /// Sony's names give error codes for what the POSIX ones say with `errno`.
    #[test]
    fn pthread_semaphores_count() {
        let mut word = 0u64;
        let sem = &raw mut word;
        let mut n = -1;
        unsafe {
            assert_eq!(scePthreadSemWait(sem), sce(EINVAL), "not made yet");
            assert_eq!(scePthreadSemInit(sem, 1, 0, c"s".as_ptr().cast()), sce(EINVAL), "shared: refused");
            assert_eq!(scePthreadSemInit(sem, 0, 1, c"s".as_ptr().cast()), 0);
            assert_eq!(scePthreadSemWait(sem), 0);
            assert_eq!(scePthreadSemTrywait(sem), sce(EAGAIN));
            assert_eq!(scePthreadSemTimedwait(sem, 1000), sce(ETIMEDOUT));
            assert_eq!(scePthreadSemPost(sem), 0);
            assert_eq!(scePthreadSemGetvalue(sem, &mut n), 0);
            assert_eq!(n, 1);
            // (A handle: a copy is the same semaphore.)
            let mut copy = *sem;
            assert_eq!(scePthreadSemWait(&mut copy), 0);
            assert_eq!(scePthreadSemTrywait(sem), sce(EAGAIN));
            assert_eq!(scePthreadSemDestroy(sem), 0);
            assert_eq!(scePthreadSemPost(sem), sce(EINVAL));
            assert_eq!(scePthreadSemPost(&mut copy), sce(EINVAL), "destroyed");
        }
    }
    #[test]
    fn reused_mutex_clears_title_words() {
        let m = GMutex::new(MUTEX_RECURSIVE, "old");
        for word in &m.title._words {
            word.store(u32::MAX, Ordering::Relaxed);
        }
        m.retired.store(true, Ordering::Release);
        m.reset_for_reuse(MUTEX_ERRORCHECK, "new");
        assert!(m.title._words.iter().all(|word| word.load(Ordering::Relaxed) == 0));
        assert_eq!(m.kind.load(Ordering::Relaxed), MUTEX_ERRORCHECK);
        assert_eq!(*m.name.lock(), "new");
        assert!(!m.retired.load(Ordering::Acquire));
    }

    /// The title's libc sets a flag in what it takes for the console's mutex (`TitleWords`).
    #[test]
    fn a_title_may_write_behind_its_mutex_handle() {
        let mut slot = 0u64;
        unsafe {
            assert_eq!(mutex_init(&mut slot, std::ptr::null_mut(), "heap"), 0);
            *(::platform::guestspace::host(((slot + 0x20)) as u64) as *mut u32) |= 0x100;
            let m = mutex_from(&mut slot).expect("still a mutex");
            assert_eq!(m.lock(None, false), 0);
            assert_eq!(m.unlock(), 0);
        }
    }

    /// The title's time stood still for a while, so its time of day is behind the host's: a wait
    /// until 60 ms from now by ITS clock lasts 60 ms, and doesn't come back at once.
    #[test]
    fn an_absolute_end_counts_from_the_titles_own_time_of_day() {
        use crate::hle::kernel::time::{clock_value, run_clock, stop_clock, Stop};
        crate::hle::kernel::time::init(); // (alone, no other test has started the clock)
        stop_clock(Stop::User);
        std::thread::sleep(Duration::from_millis(250));
        run_clock(Stop::User);
        let (mut c, mut m) = (0u64, 0u64);
        unsafe {
            assert_eq!(pthread_mutex_lock(&mut m), 0);
            let end = clock_value(0).expect("time of day") + Duration::from_millis(60);
            let (ts, t) = ([end.as_secs() as i64, end.subsec_nanos() as i64], Instant::now());
            assert_eq!(pthread_cond_timedwait(&mut c, &mut m, ts.as_ptr()), ETIMEDOUT);
            assert!(t.elapsed() >= Duration::from_millis(55), "came back after {:?}", t.elapsed());
            // (An end that is past by the title's own clock still ends the wait at once.)
            let (past, t) = ([end.as_secs() as i64 - 5, 0i64], Instant::now());
            assert_eq!(pthread_cond_timedwait(&mut c, &mut m, past.as_ptr()), ETIMEDOUT);
            assert!(t.elapsed() < Duration::from_millis(50), "{:?}", t.elapsed());
            assert_eq!(pthread_mutex_unlock(&mut m), 0);
        }
    }

    /// A wait of zero comes back at once, a thousand times too; only who does nothing else waits.
    #[test]
    fn a_wait_of_zero_gets_time_only_in_a_long_row() {
        let mut h = 0u64;
        unsafe {
            assert_eq!(sceKernelCreateEventFlag(&mut h, c"spun".as_ptr() as *const u8, 0, 0, 0), 0);
            let ask = |pat: u64, mut us: u32| sceKernelWaitEventFlag(h, pat, EVF_WAITMODE_OR, std::ptr::null_mut(), &mut us);
            // `n` empty looks, straight into the row as if they had just been.
            let row = |n: u32| SPUN.set(Some(Spun { what: (h, 1, EVF_WAITMODE_OR), n, end: Instant::now() }));
            let now = || SPUN.get().map(|l| l.n);
            assert_eq!(ask(1, 0), sce(ETIMEDOUT));
            assert_eq!(now(), Some(1), "the first empty look");
            row(SPINS - 1);
            assert_eq!((spun((h, 1, EVF_WAITMODE_OR)), spun_wait(SPINS - 1)), (SPINS - 1, 0), "one short of the row");
            assert_eq!(spun_wait(SPINS), 200);
            // (Another thread's turn may come between the two lines: once in many is enough.)
            assert!((0..50).any(|_| { row(SPINS); let t = Instant::now(); assert_eq!(ask(1, 0), sce(ETIMEDOUT)); t.elapsed() >= Duration::from_micros(200) }), "the row is given time");
            row(SPINS);
            std::thread::sleep(Duration::from_millis(1));
            assert_eq!(spun((h, 1, EVF_WAITMODE_OR)), 0, "it did something else in between");
            row(SPINS);
            assert_eq!(ask(2, 0), sce(ETIMEDOUT));
            assert_eq!(now(), Some(1), "another question starts afresh");
            row(SPINS);
            assert_eq!(ask(1, 300), sce(ETIMEDOUT));
            assert_eq!(now(), None, "a wait with a time ends the row");
            sceKernelSetEventFlag(h, 1);
            row(SPINS);
            let t = Instant::now();
            assert_eq!(ask(1, 0), 0);
            assert_eq!(now(), None, "who got what it asked for starts afresh");
            assert!(t.elapsed() < Duration::from_millis(50), "what is set is taken at once");
        }
    }
}
