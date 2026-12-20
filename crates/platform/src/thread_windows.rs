//! Host thread creation, sleep and wake primitives on Windows.

/// Sleeps about `d` on a high-resolution waitable timer the calling thread
/// keeps (std's `thread::sleep` creates and closes one per call: in the
/// command processors' 100 us polling sleeps that was ~4.5% of the compute
/// queues' busy samples in `ZwClose` alone, run 20261014-161648). Falls back
/// to `thread::sleep` when the timer cannot be made.
pub fn short_sleep(d: std::time::Duration, timer_sleep: impl FnOnce() -> bool) {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{CreateWaitableTimerExW, SetWaitableTimer, WaitForSingleObject, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE, TIMER_ALL_ACCESS};
    struct Timer(HANDLE);
    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static TIMER: Timer = Timer(unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) });
    }
    // Zero: yield as std's sleep does (Sleep(0)).
    if d.is_zero() || !timer_sleep() {
        std::thread::sleep(d);
        return;
    }
    // Relative due time in 100 ns units (negative), at least one unit.
    let due = -((d.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64);
    let slept = TIMER
        .try_with(|t| !t.0.is_null() && unsafe { SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) } != 0 && unsafe { WaitForSingleObject(t.0, INFINITE) } == 0)
        .unwrap_or(false);
    if !slept {
        std::thread::sleep(d);
    }
}

/// An event a waiting thread can be woken with before its time (`sleep_or_wake`): auto-reset,
/// kept for the process's life.
pub struct Waker(isize);

impl Waker {
    pub fn new() -> Waker {
        use windows_sys::Win32::System::Threading::CreateEventW;
        Waker(unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) } as isize)
    }

    /// Ends the waiting thread's sleep (or its next one).
    pub fn wake(&self) {
        if self.0 != 0 {
            unsafe { windows_sys::Win32::System::Threading::SetEvent(self.0 as _) };
        }
    }
}

/// Sleeps about `d` on the calling thread's high-resolution timer as `short_sleep` does, or
/// until `waker` is woken; true when woken. (Without the timer or the event: `short_sleep`.)
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker, timer_sleep: impl FnOnce() -> bool) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{CancelWaitableTimer, CreateWaitableTimerExW, SetWaitableTimer, WaitForMultipleObjects, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE, TIMER_ALL_ACCESS};
    struct Timer(HANDLE);
    impl Drop for Timer {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static TIMER: Timer = Timer(unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS) });
    }
    if waker.0 == 0 || d.is_zero() {
        short_sleep(d, timer_sleep);
        return false;
    }
    let due = -((d.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64);
    let r = TIMER.try_with(|t| {
        if t.0.is_null() || unsafe { SetWaitableTimer(t.0, &due, 0, None, std::ptr::null(), 0) } == 0 {
            return None;
        }
        let handles = [waker.0 as HANDLE, t.0];
        let r = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
        if r == 0 {
            unsafe { CancelWaitableTimer(t.0) };
        }
        Some(r == 0)
    });
    match r {
        Ok(Some(woken)) => woken,
        _ => {
            short_sleep(d, timer_sleep);
            false
        }
    }
}

/// Creates a host thread whose whole stack is committed up front. PS4 code does
/// not probe the stack, so lazily grown (guard-page) Windows stacks would fault
/// when a large frame is touched below the guard page.
pub fn spawn_host(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    use windows_sys::Win32::System::Threading::{CreateThread, SetThreadDescription};
    unsafe extern "system" fn proc_(param: *mut std::ffi::c_void) -> u32 {
        let f = unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) };
        f();
        0
    }
    let stack = (stack_size + 0xFFFF) & !0xFFFF;
    let param = Box::into_raw(Box::new(f)) as *mut std::ffi::c_void;
    let mut tid = 0u32;
    let h = unsafe { CreateThread(std::ptr::null(), stack, Some(proc_), param, 0, &mut tid) };
    if h.is_null() {
        drop(unsafe { Box::from_raw(param as *mut Box<dyn FnOnce() + Send>) });
        return Err(std::io::Error::last_os_error());
    }
    let wname: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        SetThreadDescription(h, wname.as_ptr());
        windows_sys::Win32::Foundation::CloseHandle(h);
    }
    Ok(())
}

/// Raises the calling thread (a sampler) above every thread it samples: at a lower priority
/// than the front end's threads (above normal, `gpu::prio`) it ran only when one of them
/// blocked, so its samples found them idle far more often than they were (2026-11-15: the
/// graphics workers sampled 22% busy while their thread cycles were 98% in their runs).
pub fn sampler_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
}
