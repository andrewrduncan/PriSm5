use super::*;

/// Binds the calling host thread to a guest thread (TLS slot + current pointer).
pub fn enter(t: &'static GuestThread) {
    CURRENT.with(|c| c.set(Some(t)));
    crate::tls::set_current_tp(t.tp.load(Ordering::SeqCst));
    crate::log::set_thread_name(&t.name());
    t.host_tid.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64, Ordering::SeqCst);
    crate::exception::arm_watch_current_thread(true);
    let cpus = crate::gpu::tune::guest_cpus();
    if cpus != 0 {
        set_cpus(unsafe { windows_sys::Win32::System::Threading::GetCurrentThread() }, cpus);
    }
}

/// Restricts a host thread to the logical CPUs of `mask` (0: all of the
/// process's).
fn set_cpus(h: windows_sys::Win32::Foundation::HANDLE, mask: u64) {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask, SetThreadAffinityMask};
    let mut m = mask as usize;
    if m == 0 {
        let (mut process, mut system) = (0usize, 0usize);
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } == 0 {
            return;
        }
        m = process;
    }
    if unsafe { SetThreadAffinityMask(h, m) } == 0 {
        crate::warn!("thread affinity {m:#x} not set ({})", std::io::Error::last_os_error());
    }
}

/// `tune guest_cpus <mask>`: the title's threads, running and later ones,
/// on the logical CPUs of `mask` (0: all of the process's).
pub fn apply_guest_cpus(mask: u64) {
    use windows_sys::Win32::System::Threading::{OpenThread, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION};
    let tids: Vec<u32> = THREADS.lock().iter().filter(|t| t.exited.try_lock().is_some_and(|e| e.is_none())).map(|t| t.host_tid.load(Ordering::Relaxed) as u32).filter(|&tid| tid != 0).collect();
    for tid in &tids {
        let h = unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, 0, *tid) };
        if h.is_null() {
            continue;
        }
        set_cpus(h, mask);
        unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
    }
    crate::info!("guest threads ({}) restricted to CPU mask {mask:#x} (0: all)", tids.len());
}

/// Whether `apply_power_optout` holds a 1 ms timer resolution.
static TIMER_PERIOD_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `tune power_optout` (FINDINGS.md 2026-10-22): on, the process opts out of
/// Windows' power throttling (execution speed, and the rule that drops the
/// timer-resolution guarantee for a window that is hidden, occluded or
/// minimized) and asks for a 1 ms timer resolution (`timeBeginPeriod`: a
/// process keeps the 15.6 ms tick for timed waits otherwise; our sleeps use
/// high-resolution waitable timers, but timed waits on condition variables
/// and events round to the tick); off, the system's defaults.
pub fn apply_power_optout(on: bool) {
    use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE};
    let state = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        // Controlled with the state bits clear: throttling off. Not
        // controlled: the system decides.
        ControlMask: if on { PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION } else { 0 },
        StateMask: 0,
    };
    let set = unsafe { SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state as *const _ as *const core::ffi::c_void, std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32) } != 0;
    let held = TIMER_PERIOD_HELD.load(Ordering::Relaxed);
    let timer = if on && !held {
        let ok = unsafe { timeBeginPeriod(1) } == 0;
        TIMER_PERIOD_HELD.store(ok, Ordering::Relaxed);
        ok
    } else if !on && held {
        unsafe { timeEndPeriod(1) };
        TIMER_PERIOD_HELD.store(false, Ordering::Relaxed);
        true
    } else {
        true
    };
    crate::info!(
        "power throttling {} and timer resolution {} (`tune power_optout` {}){}",
        if on { "opted out" } else { "left to the system" },
        if on { "1 ms" } else { "the system's" },
        on as u8,
        if set && timer { "" } else { "; a call failed" }
    );
}

/// Raises the calling thread (a sampler) above every thread it samples: at a lower priority
/// than the front end's threads (above normal, `gpu::prio`) it ran only when one of them
/// blocked, so its samples found them idle far more often than they were (2026-11-15: the
/// graphics workers sampled 22% busy while their thread cycles were 98% in their runs).
pub fn sampler_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
}

pub use ::platform::thread::Waker;

#[inline]
pub fn short_sleep(d: std::time::Duration) {
    ::platform::thread::short_sleep(d, crate::gpu::tune::timer_sleep);
}

/// A title's sleep (`short_sleep` is on a high-resolution timer already).
pub fn exact_sleep(d: std::time::Duration) {
    short_sleep(d);
}

#[inline]
pub fn sleep_or_wake(d: std::time::Duration, waker: &Waker) -> bool {
    ::platform::thread::sleep_or_wake(d, waker, crate::gpu::tune::timer_sleep)
}

/// Whether the guest thread with end flag `done` ended in a panic (not tracked on Windows).
/// (Guest threads run on host stacks here: `on_guest_stack` knows the calling thread's.)
pub fn in_guest_stacks(_a: u64, _len: u64) -> bool {
    false
}

pub fn guest_thread_panicked(_done: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> bool {
    false
}

/// Starts a thread that runs guest code (on Windows on a host stack; see the Unix version).
pub fn spawn_guest(name: &str, stack_size: usize, f: Box<dyn FnOnce() + Send>) -> std::io::Result<std::sync::Arc<std::sync::atomic::AtomicBool>> {
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let d = done.clone();
    spawn_host(name, stack_size, Box::new(move || { f(); d.store(true, std::sync::atomic::Ordering::Release); }))?;
    Ok(done)
}

pub use ::platform::thread::spawn_host;
