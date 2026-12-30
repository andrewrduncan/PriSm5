//! Optional CPU and wall timing of building stages (`DS_BUILD_TRACE=1`). No shader, key, priority
//! or queue decision depends on it. CPU is that of the calling thread, not the driver's other
//! workers; the external process/thread sampler accounts for those separately.
use std::time::Instant;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_BUILD_TRACE").ok().as_deref() == Some("1"))
}

pub(super) fn cpu_ns() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        (unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) } == 0)
            .then(|| (t.tv_sec as u64).saturating_mul(1_000_000_000).saturating_add(t.tv_nsec as u64))
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let mut c = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut e, mut k, mut u) = (c, c, c);
        if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 { return None; }
        let ticks = |t: FILETIME| (t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64;
        Some(ticks(k).saturating_add(ticks(u)).saturating_mul(100))
    }
}

pub(super) struct Span {
    phase: &'static str,
    tid: u32,
    kind: char,
    key: u64,
    words: usize,
    began: Instant,
    cpu: Option<u64>,
    paused: bool,
}

/// Native keys join `.used` exactly; translation stages use a program/spec fingerprint and a
/// different phase. Nested spans are reported separately and MUST NOT be summed together.
pub(super) fn begin(phase: &'static str, kind: char, key: u64, words: usize) -> Option<Span> {
    enabled().then(|| Span { phase, tid: unsafe { crate::platform::os::Win32::System::Threading::GetCurrentThreadId() }, kind, key, words, began: Instant::now(), cpu: cpu_ns(), paused: super::buildfirst::held() || super::shaderpause::paused() })
}

impl Drop for Span {
    fn drop(&mut self) {
        let cpu = self.cpu.zip(cpu_ns()).map(|(a, b)| b.saturating_sub(a).to_string()).unwrap_or_else(|| "unknown".into());
        crate::info!("build trace: phase={} tid={} kind={} key={:016x} words={} wall_us={} cpu_ns={} paused={}", self.phase, self.tid, self.kind, self.key, self.words, self.began.elapsed().as_micros(), cpu, self.paused);
    }
}

/// Explicit guest membership lets the external CPU sampler distinguish spinning title threads
/// from native driver threads. Never wait for the registry while the scheduler owns its lock.
pub(super) fn guests() {
    if !enabled() { return; }
    let Some(threads) = crate::thread::THREADS.try_lock() else {
        crate::info!("build trace: guest_tids=unknown (registry busy)");
        return;
    };
    let tids: Vec<_> = threads.iter().map(|t| t.host_tid.load(std::sync::atomic::Ordering::Relaxed)).filter(|&tid| tid != 0).collect();
    crate::info!("build trace: guest_tids={tids:?}");
}

#[cfg(test)]
mod tests {
    #[test]
    fn thread_cpu_clock_is_monotonic_and_does_not_charge_sleep() {
        let before = super::cpu_ns().expect("thread CPU clock");
        let wall = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let used = super::cpu_ns().unwrap() - before;
        assert!(used < wall.elapsed().as_nanos() as u64, "sleep must not be reported as processor time");
    }
}
