//! On-demand stack samples of recording workers. Each worker keeps its signal
//! mailbox for its lifetime, including while a signal is pending delivery.
use super::Sample;
use parking_lot::Mutex;
use std::ffi::CStr;
use std::os::fd::RawFd;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

// The parallel pool caps worker counts, but allow other queues and pool growth.
const LIMIT: usize = 256;
static WORKERS: [OnceLock<Worker>; LIMIT] = [const { OnceLock::new() }; LIMIT];
static MONITOR: OnceLock<Option<i32>> = OnceLock::new();

#[derive(Clone, Copy)]
struct Chunk {
    serial: u64,
    run: u64,
    index: usize,
    start: Instant,
    cpu: Duration,
}

pub struct Worker {
    name: String,
    tid: i32,
    clock: libc::clockid_t,
    memory: Option<RawFd>,
    chunk: Mutex<Chunk>,
    active: AtomicU64,
    requested: AtomicU64,
    captured: AtomicU64,
    sample: Sample,
}

fn cpu_time(clock: libc::clockid_t) -> Option<Duration> {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    (unsafe { libc::clock_gettime(clock, &mut t) } == 0)
        .then(|| Duration::new(t.tv_sec as u64, t.tv_nsec as u32))
}

pub struct Recording<'a>(&'a Worker);

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        self.0.active.store(0, Release);
    }
}

impl Worker {
    pub fn enter(&self, run: u64, index: usize) -> Recording<'_> {
        if let Some(cpu) = cpu_time(libc::CLOCK_THREAD_CPUTIME_ID) {
            let mut chunk = self.chunk.lock();
            *chunk = Chunk {
                serial: chunk.serial + 1,
                run,
                index,
                start: Instant::now(),
                cpu,
            };
            self.active.store(chunk.serial, Release);
        }
        Recording(self)
    }
}

unsafe extern "C" fn handler(_: i32, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
    let errno = unsafe { crate::platform::sys::errno() };
    let saved = unsafe { *errno };
    let tid = unsafe { (crate::platform::sys::gettid() as i64) } as i32;
    for w in WORKERS.iter().filter_map(OnceLock::get) {
        if w.tid != tid
            || w.sample
                .state
                .compare_exchange(1, 2, AcqRel, Acquire)
                .is_err()
        {
            continue;
        }
        let serial = w.active.load(Acquire);
        if !context.is_null() && serial == w.requested.load(Relaxed) {
            unsafe {
                super::capture(&w.sample, context, true, |at, words| {
                    if let Some(fd) = w.memory {
                        let n = libc::pread(
                            fd,
                            words.as_mut_ptr().cast(),
                            std::mem::size_of_val(words),
                            at as libc::off_t,
                        );
                        n.max(0) as usize / 8
                    } else {
                        super::read(at, words)
                    }
                })
            };
            w.captured.store(serial, Relaxed);
        }
        w.sample.state.store(3, Release);
        break;
    }
    unsafe { *errno = saved };
}

fn start(ms: u64) -> std::io::Result<i32> {
    let signal = super::install(crate::platform::sys::rt_signal(7), handler)?;
    std::thread::Builder::new()
        .name("chunk-sampler".into())
        .spawn(move || {
            let threshold = Duration::from_millis(ms);
            let interval = Duration::from_millis((ms / 4).clamp(1, 5));
            let mut observers = [Observer::default(); LIMIT];
            loop {
                std::thread::sleep(interval);
                for (slot, observer) in WORKERS.iter().zip(&mut observers) {
                    if let Some(w) = slot.get() {
                        observer.poll(w, threshold, signal);
                    }
                }
            }
        })?;
    crate::info!("slow chunk sampler enabled: threshold {ms} ms");
    Ok(signal)
}

pub fn register(name: &str) -> Option<&'static Worker> {
    let signal = (*MONITOR.get_or_init(|| {
        let ms = std::env::var("DS_SLOW_CHUNK_MS")
            .ok()?
            .parse::<u64>()
            .ok()?;
        if ms == 0 {
            return None;
        }
        start(ms)
            .inspect_err(|e| crate::warn!("slow chunk sampler unavailable: {e}"))
            .ok()
    }))?;
    let mut clock = 0;
    #[cfg(target_os = "linux")]
    let err = unsafe { libc::pthread_getcpuclockid(libc::pthread_self(), &mut clock) };
    // (macOS: no per-thread CPU clock to arm a timer on; the sampler stays off.)
    #[cfg(target_os = "macos")]
    let err = libc::ENOTSUP;
    if err != 0 {
        crate::warn!("slow chunk sampler: {name} CPU clock unavailable ({err})");
        return None;
    }
    let mut mask = unsafe { std::mem::zeroed() };
    unsafe {
        libc::sigemptyset(&mut mask);
        libc::sigaddset(&mut mask, signal);
        if libc::pthread_sigmask(libc::SIG_UNBLOCK, &mask, std::ptr::null_mut()) != 0 {
            crate::warn!("slow chunk sampler: {name} could not unblock sample signal");
            return None;
        }
    }
    let tid = unsafe { (crate::platform::sys::gettid() as i64) } as i32;
    let mut worker = Worker {
        name: name.into(),
        tid,
        clock,
        // (Stacks are read with process_vm_readv, as the hang report does; /proc/self/mem is
        // not used.)
        memory: None,
        chunk: Mutex::new(Chunk {
            serial: 0,
            run: 0,
            index: 0,
            start: Instant::now(),
            cpu: Duration::ZERO,
        }),
        active: AtomicU64::new(0),
        requested: AtomicU64::new(0),
        captured: AtomicU64::new(0),
        sample: Sample::new(),
    };
    for slot in &WORKERS {
        match slot.set(worker) {
            Ok(()) => return slot.get(),
            Err(w) => worker = w,
        }
    }
    crate::warn!("slow chunk sampler: worker capacity reached for {name}");
    None
}

#[derive(Default, Clone, Copy)]
struct Observer {
    last: u64,
    pending: Option<(Chunk, Duration, Duration)>,
}

fn qualifies(wall: Duration, cpu: Duration, threshold: Duration) -> bool {
    wall > threshold && cpu.as_nanos() * 2 < wall.as_nanos()
}

impl Observer {
    fn poll(&mut self, w: &Worker, threshold: Duration, signal: i32) {
        if let Some((chunk, wall, cpu)) = self.pending {
            if w.sample.state.load(Acquire) != 3 {
                return;
            }
            if w.captured.load(Relaxed) == chunk.serial {
                log_sample(w, chunk, wall, cpu);
            }
            self.pending = None;
        }
        let active = w.active.load(Acquire);
        if active == 0 || active == self.last {
            return;
        }
        let Some(chunk) = w.chunk.try_lock().map(|c| *c) else {
            return;
        };
        let wall = chunk.start.elapsed();
        if chunk.serial != active || wall <= threshold {
            return;
        }
        let Some(cpu) = cpu_time(w.clock).and_then(|now| now.checked_sub(chunk.cpu)) else {
            return;
        };
        if !qualifies(wall, cpu, threshold) || w.active.load(Acquire) != active {
            return;
        }

        self.last = active;
        w.requested.store(active, Relaxed);
        for word in w.sample.returns.iter().chain(&w.sample.stack) {
            word.store(0, Relaxed);
        }
        w.sample.state.store(1, Release);
        if unsafe { crate::platform::sys::signal_thread( w.tid, signal) } == 0 {
            self.pending = Some((chunk, wall, cpu));
        } else {
            w.sample.state.store(0, Release);
            crate::warn!(
                "slow chunk sampler: tgkill {}: {}",
                w.tid,
                std::io::Error::last_os_error()
            );
        }
    }
}

// dladdr/formatting happens only on the monitor, after the target resumed.
fn location(pc: u64, is_return: bool) -> Option<String> {
    let lookup = pc.checked_sub(u64::from(is_return))?;
    let mut info = unsafe { std::mem::zeroed::<libc::Dl_info>() };
    if unsafe { libc::dladdr(lookup as _, &mut info) } == 0 || info.dli_fname.is_null() {
        return None;
    }
    let file = unsafe { CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    let base = info.dli_fbase as u64;
    Some(format!(
        "{pc:#x}({file} base={base:#x} elf={:#x})",
        lookup.checked_sub(base)?
    ))
}

fn log_sample(w: &Worker, c: Chunk, wall: Duration, cpu: Duration) {
    let pc = w.sample.registers[0].load(Relaxed);
    let ip = location(pc, false).unwrap_or_else(|| format!("{pc:#x}"));
    let returns = w
        .sample
        .returns
        .iter()
        .map(|v| v.load(Relaxed))
        .take_while(|p| *p != 0)
        .map(|p| location(p, true).unwrap_or_else(|| format!("{p:#x}")))
        .collect::<Vec<_>>();
    let candidates = w
        .sample
        .stack
        .iter()
        .filter_map(|v| location(v.load(Relaxed), true))
        .collect::<Vec<_>>();
    crate::info!(
        "slow chunk stack: {} tid={} run={} chunk={} wall={:.2}ms cpu={:.2}ms ip={} fp_returns=[{}] raw_candidates=[{}]",
        w.name,
        w.tid,
        c.run,
        c.index,
        wall.as_secs_f64() * 1000.,
        cpu.as_secs_f64() * 1000.,
        ip,
        returns.join(", "),
        candidates.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_chunk_requires_elapsed_and_low_cpu() {
        let ms = Duration::from_millis;
        assert!(!qualifies(ms(15), ms(0), ms(15)));
        assert!(!qualifies(ms(20), ms(10), ms(15)));
        assert!(qualifies(ms(20), ms(9), ms(15)));
    }

    #[test]
    #[cfg_attr(target_os = "macos", ignore = "the sampler needs another thread's CPU clock and a signal sent to one thread by id; macOS has neither (register() declines there)")]
    fn slow_chunk_samples_live_wait_once_and_discards_late_signal() {
        const TEST: &str = "platform::hang::slow_chunk::tests::slow_chunk_samples_live_wait_once_and_discards_late_signal";
        if std::env::var_os("PRISM5_CHUNK_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env("PRISM5_CHUNK_TEST", "1")
                .env("DS_SLOW_CHUNK_MS", "15")
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{log}");
            let samples: Vec<_> = log
                .lines()
                .filter(|l| l.contains("slow chunk stack:"))
                .collect();
            assert_eq!(samples.len(), 1, "{log}");
            assert!(
                samples[0].contains("run=42 chunk=2") && samples[0].contains(" elf=0x"),
                "{log}"
            );
            assert!(!samples[0].ends_with("raw_candidates=[]"), "{log}");
            return;
        }

        let w = register("gpu-acb0x50-par3").unwrap();
        let poll_until = |ready: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while !ready() {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        let mut mask = unsafe { std::mem::zeroed() };
        unsafe {
            libc::sigemptyset(&mut mask);
            libc::sigaddset(&mut mask, crate::platform::sys::rt_signal(7));
            assert_eq!(
                libc::pthread_sigmask(libc::SIG_BLOCK, &mask, std::ptr::null_mut()),
                0
            );
        }
        let late = w.enter(42, 1);
        poll_until(&|| w.sample.state.load(Acquire) == 1);
        drop(late);
        // A genuinely parked worker. Release it only once the sampler logged it.
        let (tx, rx) = std::sync::mpsc::channel();
        crate::log::tap_on();
        let observer = std::thread::spawn(move || {
            poll_until(&|| {
                crate::log::tap_read(0)
                    .0
                    .iter()
                    .any(|l| l.contains("slow chunk stack:"))
            });
            std::thread::sleep(Duration::from_millis(60));
            tx.send(()).unwrap();
        });
        let live = w.enter(42, 2);
        unsafe {
            assert_eq!(
                libc::pthread_sigmask(libc::SIG_UNBLOCK, &mask, std::ptr::null_mut()),
                0
            )
        };
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(live);
        observer.join().unwrap();
    }
}
