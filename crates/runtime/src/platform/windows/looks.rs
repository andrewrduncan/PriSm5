//! Looking at a title's thread on Windows (`searchers`): the watching thread stops it, reads where
//! it stands and lets it go on, at once or after its rest.
//!
//! While a thread is held the watching thread takes none of the runtime's locks (`searchers` lets
//! all go before its tick and its verdicts) and does not allocate (`Watch::note`, `arm`): a lock the
//! held thread owned would never be given back.

use crate::searchers::{AT, REST_NS, RESTING, SIZE, SLOT, SLOTS};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, CONTEXT_CONTROL_AMD64, GetThreadContext};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, GetProcessTimes, GetSystemTimes, GetThreadTimes, OpenThread, ResumeThread, SetThreadPriority, SuspendThread, THREAD_GET_CONTEXT, THREAD_PRIORITY_HIGHEST, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SUSPEND_RESUME, THREAD_SYNCHRONIZE,
    WaitForSingleObject,
};

/// (The next look or the end of a rest is waited for: `pause`.)
pub const NAP: Option<Duration> = None;

/// The system's timer ends a sleep up to half a millisecond late: what is shorter is waited out.
pub fn pause(d: Duration) {
    if d > Duration::from_micros(60) {
        return crate::thread::short_sleep(d);
    }
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

struct Hand {
    tid: i32,
    thread: HANDLE,
    /// It is stopped, until then.
    until: Option<Instant>,
}

thread_local! {
    /// (Only the watching thread looks.)
    static HANDS: RefCell<[Hand; SLOTS]> = const { RefCell::new([const { Hand { tid: 0, thread: std::ptr::null_mut(), until: None } }; SLOTS]) };
}

impl Hand {
    fn forget(&mut self) {
        if !self.thread.is_null() {
            unsafe { CloseHandle(self.thread) };
        }
        (self.tid, self.thread) = (0, std::ptr::null_mut());
    }

    fn release(&mut self, k: usize) {
        if self.until.take().is_some() {
            unsafe { ResumeThread(self.thread) };
            SLOT[k].busy.store(false, Ordering::Release);
        }
    }
}

/// Ends the rests that are over.
pub fn go_on(now: Instant) {
    HANDS.with_borrow_mut(|h| {
        for (k, h) in h.iter_mut().enumerate() {
            if h.until.is_some_and(|t| t <= now) {
                h.release(k);
            }
        }
    });
}

/// Ends all rests now.
pub fn let_go() {
    HANDS.with_borrow_mut(|h| h.iter_mut().enumerate().for_each(|(k, h)| h.release(k)));
}

pub fn next_end(now: Instant) -> Option<Duration> {
    HANDS.with_borrow(|h| h.iter().filter_map(|h| h.until).min()).map(|t| t.saturating_duration_since(now))
}

/// Once, on the watching thread, before the first look. (It must get a processor when a rest ends,
/// also where the title's threads want them all.)
pub fn arm() -> bool {
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    // (The first sleep makes the thread's timer and reads its switch: not while a thread is held. The
    // timer whatever the switch says now: it may be turned on later.)
    ::platform::thread::short_sleep(Duration::from_micros(1), || true);
    crate::thread::short_sleep(Duration::from_micros(1));
    true
}

#[repr(align(16))]
struct Aligned(CONTEXT);

/// Looks at slot `k`'s thread, and holds it if it is to rest; false when it is gone.
pub fn look(k: usize) -> bool {
    let s = &SLOT[k];
    let tid = s.tid.load(Ordering::Relaxed);
    s.sent.store(tid, Ordering::Relaxed);
    HANDS.with_borrow_mut(|h| {
        let h = &mut h[k];
        if h.tid != tid || h.thread.is_null() {
            h.forget();
            h.thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, tid as u32) };
            h.tid = tid;
        }
        if h.thread.is_null() {
            return false;
        }
        let mut c: Aligned = unsafe { std::mem::zeroed() };
        c.0.ContextFlags = CONTEXT_CONTROL_AMD64;
        // From here to its going on: no lock, no allocation.
        if unsafe { SuspendThread(h.thread) } == u32::MAX {
            // (It ended. A later thread may get its number: that one needs a handle of its own.)
            h.forget();
            return false;
        }
        let rip = if unsafe { GetThreadContext(h.thread, &mut c.0) } != 0 { c.0.Rip } else { 0 };
        s.at.store(rip, Ordering::Relaxed);
        let place = AT.load(Ordering::Acquire);
        if place != 0 && RESTING.load(Ordering::Acquire) && rip.wrapping_sub(place) < SIZE.load(Ordering::Relaxed) && s.rests.load(Ordering::Acquire) {
            s.rested.fetch_add(1, Ordering::Relaxed);
            s.busy.store(true, Ordering::Release);
            h.until = Some(Instant::now() + Duration::from_nanos(REST_NS.load(Ordering::Relaxed).min(5_000_000)));
        } else {
            unsafe { ResumeThread(h.thread) };
        }
        true
    })
}

#[cfg(test)]
pub fn cached(k: usize) -> bool {
    HANDS.with_borrow(|h| !h[k].thread.is_null())
}

#[cfg(test)]
pub fn own_tid() -> i32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() as i32 }
}

/// Runs `f` on a handle to the thread.
fn with<T>(tid: i32, access: u32, f: impl FnOnce(HANDLE) -> T) -> Option<T> {
    unsafe {
        let h = OpenThread(access, 0, tid as u32);
        (!h.is_null()).then(|| {
            let v = f(h);
            CloseHandle(h);
            v
        })
    }
}

pub fn alive(tid: i32) -> bool {
    with(tid, THREAD_SYNCHRONIZE, |h| unsafe { WaitForSingleObject(h, 0) } == WAIT_TIMEOUT).unwrap_or(false)
}

fn ns(t: FILETIME) -> u64 {
    (((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64) * 100
}

/// Nanoseconds of processor time the whole process has used so far.
pub fn process_ran() -> Option<u64> {
    unsafe {
        let mut t: [FILETIME; 4] = std::mem::zeroed();
        let [a, b, kernel, user] = &mut t;
        (GetProcessTimes(GetCurrentProcess(), a, b, kernel, user) != 0).then(|| ns(*kernel) + ns(*user))
    }
}

/// Nanoseconds a thread ran so far. (How long it stood ready Windows does not tell: `share`.)
pub fn wanted_to_run(tid: i32) -> Option<u64> {
    with(tid, THREAD_QUERY_LIMITED_INFORMATION, |h| unsafe {
        let mut t: [FILETIME; 4] = std::mem::zeroed();
        let [a, b, kernel, user] = &mut t;
        (GetThreadTimes(h, a, b, kernel, user) != 0).then(|| ns(*kernel) + ns(*user))
    })?
}

/// The share of the time, in tenths, a searching thread runs at the least: 8; 3 while no processor
/// is free, as nobody gets its own then. (Too many found do no harm: the place and the trial judge.)
pub fn share() -> u128 {
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    unsafe {
        let mut t: [FILETIME; 3] = std::mem::zeroed();
        let [idle, kernel, user] = &mut t;
        if GetSystemTimes(idle, kernel, user) == 0 {
            return 8;
        }
        // (The kernel's time holds the idle time.)
        let (idle, all) = (ns(*idle), ns(*kernel) + ns(*user));
        let (idle, all) = (idle - LAST[0].swap(idle, Ordering::Relaxed), all - LAST[1].swap(all, Ordering::Relaxed));
        if idle * 20 < all { 3 } else { 8 }
    }
}
