//! Host thread creation, sleep and wake primitives on Unix.
use parking_lot::{Mutex, Condvar};

pub fn short_sleep(d: std::time::Duration) {
    if d.is_zero() { std::thread::yield_now(); } else { std::thread::sleep(d); }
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
    fn wake_before_sleep_is_retained_and_auto_reset() {
        let w = super::Waker::new();
        w.wake();
        assert!(super::sleep_or_wake(std::time::Duration::ZERO, &w));
        assert!(!super::sleep_or_wake(std::time::Duration::from_millis(1), &w));
    }
}
