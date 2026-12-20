//! Host thread creation, sleep and wake primitives on Unix.
use parking_lot::{Mutex, Condvar};

/// Must stay alive for every thread executing guest code (including guest-created threads).
pub struct SignalStack {
    previous: libc::stack_t,
    _memory: crate::reservation::Reservation,
}
impl SignalStack {
    pub fn new() -> std::io::Result<Self> {
        let size = 256 * 1024;
        let memory = crate::reservation::Reservation::new_at(0, size + 2 * crate::reservation::PAGE)?;
        memory.protect(crate::reservation::PAGE, size, crate::reservation::READ | crate::reservation::WRITE)?;
        let mut previous: libc::stack_t = unsafe { std::mem::zeroed() };
        let stack = libc::stack_t {
            ss_sp: (memory.base() + crate::reservation::PAGE) as *mut _,
            ss_flags: 0,
            ss_size: size,
        };
        if unsafe { libc::sigaltstack(&stack, &mut previous) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            previous,
            _memory: memory,
        })
    }
}
impl Drop for SignalStack {
    fn drop(&mut self) {
        if unsafe { libc::sigaltstack(&self.previous, std::ptr::null_mut()) } != 0 {
            unsafe { libc::_exit(127) };
        }
    }
}


pub fn short_sleep(d: std::time::Duration, _timer_sleep: impl FnOnce() -> bool) {
    if d.is_zero() { std::thread::yield_now(); } else { std::thread::sleep(d); }
}

pub struct Waker { signaled: Mutex<bool>, cv: Condvar }
impl Waker {
    pub fn new() -> Self { Self { signaled: Mutex::new(false), cv: Condvar::new() } }
    pub fn wake(&self) { *self.signaled.lock() = true; self.cv.notify_one(); }
}
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker, _timer_sleep: impl FnOnce() -> bool) -> bool {
    let deadline = std::time::Instant::now() + d;
    let mut signaled = waker.signaled.lock();
    while !*signaled {
        if waker.cv.wait_until(&mut signaled, deadline).timed_out() && !*signaled { return false; }
    }
    *signaled = false;
    true
}

pub fn spawn_host(name: &str, stack_size: usize, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    std::thread::Builder::new().name(name.into()).stack_size(stack_size).spawn(move || {
        let _signals = SignalStack::new().expect("guest signal stack");
        f();
    }).map(|_| ())
}

#[cfg(test)]
mod tests {
    #[test]
    fn spawned_host_thread_has_an_alternate_signal_stack() {
        let (send, receive) = std::sync::mpsc::channel();
        super::spawn_host("signal-stack-test", 1 << 20, move || {
            let mut stack: libc::stack_t = unsafe { std::mem::zeroed() };
            let result = unsafe { libc::sigaltstack(std::ptr::null(), &mut stack) };
            send.send(result == 0 && stack.ss_flags & libc::SS_DISABLE == 0 && stack.ss_size == 256 * 1024).unwrap();
        }).unwrap();
        assert!(receive.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
    }

    #[test]
    fn wake_before_sleep_is_retained_and_auto_reset() {
        let w = super::Waker::new();
        w.wake();
        assert!(super::sleep_or_wake(std::time::Duration::ZERO, &w, || false));
        assert!(!super::sleep_or_wake(std::time::Duration::from_millis(1), &w, || false));
    }
}

pub fn sampler_priority() {
    prism_util::warn!("Linux sampler priority elevation is not implemented");
}
