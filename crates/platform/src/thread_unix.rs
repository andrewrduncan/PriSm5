//! Host thread creation, sleep and wake primitives on Unix.
use parking_lot::{Mutex, Condvar};

pub fn short_sleep(d: std::time::Duration) {
    if d.is_zero() { std::thread::yield_now(); } else { std::thread::sleep(d); }
}

/// A sleep of a title's, as exact as the console's: hosts stretch sleeps to save power (macOS by
/// a quarter of their length, Linux by 50 us), and a title may count them as time. (Jak and
/// Daxter: The Lost Frontier, a PSP emulator, passes its idle time in sleeps of 100 us and takes
/// each for just that: at 130 a 60 Hz frame lasted 21 ms, on Linux 24.)
pub fn exact_sleep(d: std::time::Duration) {
    /// What a wake-up takes: this much of the end is waited out awake.
    const TAIL: std::time::Duration = std::time::Duration::from_micros(8);
    if d <= TAIL {
        return short_sleep(d);
    }
    let end = std::time::Instant::now() + d;
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left <= TAIL {
            break;
        }
        exact::wait(left - TAIL);
    }
    while std::time::Instant::now() < end {
        std::hint::spin_loop();
    }
}

#[cfg(target_os = "macos")]
mod exact {
    use std::time::Duration;

    /// A thread's own kernel queue, closed with it (-1: none to be had).
    struct Queue(i32);
    impl Drop for Queue {
        fn drop(&mut self) {
            if self.0 >= 0 {
                unsafe { libc::close(self.0) };
            }
        }
    }
    thread_local!(static QUEUE: Queue = Queue(unsafe { libc::kqueue() }));

    /// Waits on a timer marked critical, the one kind the system does not put off. May end early
    /// (a signal).
    pub fn wait(d: Duration) {
        let q = QUEUE.try_with(|q| q.0).unwrap_or(-1);
        let timer = libc::kevent64_s {
            ident: 1,
            filter: libc::EVFILT_TIMER,
            flags: libc::EV_ADD | libc::EV_ONESHOT,
            fflags: libc::NOTE_NSECONDS | libc::NOTE_CRITICAL,
            data: d.as_nanos().min(i64::MAX as u128) as i64,
            udata: 0,
            ext: [0; 2],
        };
        let mut fired = timer;
        // SAFETY: one change in, room for one event out.
        let n = if q < 0 { -1 } else { unsafe { libc::kevent64(q, &timer, 1, &mut fired, 1, 0, std::ptr::null()) } };
        let interrupted = n < 0 && q >= 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
        if (n < 1 && !interrupted) || (n == 1 && fired.flags & libc::EV_ERROR != 0) {
            std::thread::sleep(d);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod exact {
    /// A plain sleep, on a thread whose timers the kernel may put off by 1 us, not 50.
    pub fn wait(d: std::time::Duration) {
        #[cfg(target_os = "linux")]
        {
            thread_local!(static SLACK: () = {
                unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1000 as libc::c_ulong) };
            });
            let _ = SLACK.try_with(|_| ());
        }
        std::thread::sleep(d);
    }
}

pub struct Waker { signaled: Mutex<bool>, cv: Condvar }
impl Waker {
    pub fn new() -> Self { Self { signaled: Mutex::new(false), cv: Condvar::new() } }
    pub fn wake(&self) { *self.signaled.lock() = true; self.cv.notify_one(); }
}
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker) -> bool {
    let deadline = std::time::Instant::now() + d;
    let mut signaled = waker.signaled.lock();
    while !*signaled {
        if waker.cv.wait_until(&mut signaled, deadline).timed_out() && !*signaled { return false; }
    }
    *signaled = false;
    true
}

pub fn spawn_host(name: &str, stack_size: usize, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    std::thread::Builder::new().name(name.into()).stack_size(stack_size).spawn(f).map(|_| ())
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_exact_sleep_is_never_short() {
        for us in [0u64, 1, 8, 9, 100, 1000, 3000] {
            for _ in 0..20 {
                let d = std::time::Duration::from_micros(us);
                let t = std::time::Instant::now();
                super::exact_sleep(d);
                assert!(t.elapsed() >= d, "{us} us");
            }
        }
    }

    #[test]
    fn wake_before_sleep_is_retained_and_auto_reset() {
        let w = super::Waker::new();
        w.wake();
        assert!(super::sleep_or_wake(std::time::Duration::ZERO, &w));
        assert!(!super::sleep_or_wake(std::time::Duration::from_millis(1), &w));
    }
}
