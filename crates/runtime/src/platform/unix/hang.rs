//! Bounded, on-demand hang evidence. Never suspend a target while taking host locks.
//! The signal handler only uses atomics and process_vm_readv; formatting is on the watchdog.
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::*};
use std::io::Write;

const LIMIT: usize = 512;
struct Sample {
    tid: AtomicI32,
    state: AtomicUsize, // 0 unused, 1 requested, 2 handler, 3 ready
    registers: [AtomicU64; 3], // RIP, RSP, RBP
    stack: [AtomicU64; 64],
    returns: [AtomicU64; 32],
}
impl Sample {
    const fn new() -> Self {
        Self {
            tid: AtomicI32::new(0), state: AtomicUsize::new(0),
            registers: [const { AtomicU64::new(0) }; 3],
            stack: [const { AtomicU64::new(0) }; 64],
            returns: [const { AtomicU64::new(0) }; 32],
        }
    }
}
static SAMPLES: [Sample; LIMIT] = [const { Sample::new() }; LIMIT];
static REPORT: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

unsafe fn read(at: u64, words: &mut [u64]) -> usize {
    let len = std::mem::size_of_val(words);
    let n = unsafe { crate::platform::sys::read_memory(at, words.as_mut_ptr().cast(), len) };
    n.max(0) as usize / 8
}
// Called only with the kernel-supplied machine context on the interrupted thread.
unsafe fn capture(s: &Sample, context: *mut libc::c_void, stack_only: bool, read_words: impl Fn(u64, &mut [u64]) -> usize) {
    let g = unsafe { crate::platform::sys::gregs(::platform::guestspace::host(context as u64) as *const libc::ucontext_t) };
    for (v, r) in s.registers.iter().zip([crate::platform::sys::REG_RIP, crate::platform::sys::REG_RSP, crate::platform::sys::REG_RBP]) {
        v.store(g[r as usize] as u64, Relaxed);
    }
    let mut words = [0; 64];
    let sp = g[crate::platform::sys::REG_RSP as usize] as u64;
    let n = read_words(sp, &mut words);
    for (v, w) in s.stack.iter().zip(&words[..n]) { v.store(*w, Relaxed); }
    let mut bp = g[crate::platform::sys::REG_RBP as usize] as u64;
    for v in &s.returns {
        let mut pair = [0; 2];
        if stack_only && (bp < sp || bp - sp > 16 * 1024 * 1024 || bp % 8 != 0) { break; }
        if read_words(bp, &mut pair) != 2 { break; }
        v.store(pair[1], Relaxed);
        if pair[0] <= bp || pair[0] - bp > 16 * 1024 * 1024 { break; }
        bp = pair[0];
    }
}
unsafe extern "C" fn handler(_: i32, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
    let errno = unsafe { crate::platform::sys::errno() };
    let saved = unsafe { *errno };
    let tid = unsafe { (crate::platform::sys::gettid() as i64) } as i32;
    if let Some(s) = SAMPLES.iter().find(|s| s.tid.load(Acquire) == tid) {
        if !context.is_null() && s.state.compare_exchange(1, 2, AcqRel, Acquire).is_ok() {
            unsafe { capture(s, context, false, |at, words| read(at, words)) };
            s.state.store(3, Release);
        }
    }
    unsafe { *errno = saved };
}

fn arm() -> std::io::Result<i32> {
    install(crate::platform::sys::rt_signal(6), handler)
}

type Handler = unsafe extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void);

fn install(signal: i32, handler: Handler) -> std::io::Result<i32> {
    let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
    if unsafe { libc::sigaction(signal, std::ptr::null(), &mut old) } != 0 { return Err(std::io::Error::last_os_error()); }
    if old.sa_sigaction == handler as *const () as usize { return Ok(signal); }
    if old.sa_sigaction != libc::SIG_DFL { return Err(std::io::Error::other("sampling signal already owned; left unchanged")); }
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = handler as *const () as usize;
    action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_RESTART;
    unsafe { libc::sigemptyset(&mut action.sa_mask) };
    if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 { return Err(std::io::Error::last_os_error()); }
    Ok(signal)
}

/// Snapshots include all threads (not only guest or CP threads). An unanswered prior
/// request prevents slot reuse, but kernel/HLE wait records can still be taken again.
/// Missing/blocked signals are explicit. Raw stack words are candidates, not an unwind.
/// Maps allow offline symbolization without dladdr/loader locks in a deadlocked process.
pub fn dump(dir: &std::path::Path, why: &str) -> std::io::Result<()> {
    let _report = REPORT.try_lock().ok_or_else(|| std::io::Error::other("another thread report is in progress"))?;
    let mut f = std::fs::File::create(dir.join("hang-threads.txt"))?;
    writeln!(f, "{why}\nNon-atomic snapshot; raw stack words are not a backtrace.")?;
    let mut m = std::fs::File::create(dir.join("hang-maps.txt"))?;
    #[cfg(target_os = "macos")]
    macos::maps(&mut m)?;
    #[cfg(not(target_os = "macos"))]
    m.write_all(&std::fs::read("/proc/self/maps")?)?;
    m.sync_all()?;
    threads(&mut f)?;
    writeln!(f, "{}", crate::gpu::cp::hang_waits())?;
    f.sync_all()
}

/// What the guest threads on host thread `tid` wait for in the HLE.
fn hle_waits(f: &mut dyn Write, guests: &[&'static crate::thread::GuestThread], tid: u64) -> std::io::Result<()> {
    for t in guests.iter().filter(|t| t.host_tid.load(Relaxed) == tid) {
        // Do not call detail callbacks which may need an object's lock or lifetime.
        if let Some(w) = t.wait.try_lock() {
            if let Some(w) = w.as_ref() { writeln!(f, "HLE: {} object={:#x} elapsed={:.3}s", w.what, w.obj, w.since.elapsed().as_secs_f64())?; }
            else { writeln!(f, "HLE: no registered wait; guest id={}", t.id)?; }
        } else { writeln!(f, "HLE: wait registry busy")?; }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[path = "hang_macos.rs"]
pub mod macos;

#[cfg(target_os = "macos")]
fn threads(f: &mut std::fs::File) -> std::io::Result<()> {
    let guests = crate::thread::THREADS.try_lock().map(|g| g.clone()).unwrap_or_default();
    macos::threads(f, |out, tid| hle_waits(out, &guests, tid))
}

/// Whether the thread of this `/proc` status blocks `signal`. The graphics driver's own threads block
/// all of them for good: their requests stayed pending, and every report after a session's first came
/// without a sample (Ghost of Yotei, 2026-12-30: the first at loading, the freeze itself went unseen).
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn blocks(status: &str, signal: i32) -> bool {
    let mask = status.lines().find_map(|l| l.strip_prefix("SigBlk:")).and_then(|m| u64::from_str_radix(m.trim(), 16).ok());
    mask.is_some_and(|m| m >> (signal - 1) & 1 != 0)
}

/// Whether a sample of this state stays unanswered for good: asked for or begun on a thread not `alive`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn unanswered(state: usize, alive: bool) -> bool {
    matches!(state, 1 | 2) && !alive
}

#[cfg(not(target_os = "macos"))]
fn threads(f: &mut std::fs::File) -> std::io::Result<()> {
    let mut tasks: Vec<_> = std::fs::read_dir("/proc/self/task")?.flatten().filter_map(|t| {
        Some((t.file_name().to_string_lossy().parse::<i32>().ok()?, t.path()))
    }).collect();
    tasks.sort_by_key(|t| t.0);
    // A request to a thread that ended since goes with the thread: no answer comes.
    for s in &SAMPLES {
        let tid = s.tid.load(Acquire);
        if unanswered(s.state.load(Acquire), tasks.iter().any(|t| t.0 == tid)) { s.state.store(3, Release); }
    }
    let signal = if SAMPLES.iter().any(|s| matches!(s.state.load(Acquire), 1 | 2)) {
        Err(std::io::Error::other("previous stack sample still pending; new wait records only"))
    } else {
        // All previous handlers have published completion. Never recycle a slot that a
        // delayed signal could still write. Pending requests remain valid for their owner.
        for s in &SAMPLES {
            s.state.store(0, Release);
            s.tid.store(0, Release);
            for word in s.registers.iter().chain(&s.stack).chain(&s.returns) { word.store(0, Relaxed); }
        }
        arm()
    };
    writeln!(f, "sampler: {signal:?}; threads={} capacity={LIMIT}", tasks.len())?;
    let guests = crate::thread::THREADS.try_lock().map(|g| g.clone()).unwrap_or_default();
    for (i, (tid, path)) in tasks.iter().enumerate() {
        writeln!(f, "\ntid {tid}")?;
        let mut blocked = false;
        for name in ["comm", "stat", "wchan", "syscall", "stack", "status"] {
            match std::fs::read_to_string(path.join(name)) {
                Ok(v) => {
                    blocked |= name == "status" && signal.as_ref().is_ok_and(|s| blocks(&v, *s));
                    writeln!(f, "{name}: {}", v.trim_end())?
                }
                Err(e) => writeln!(f, "{name}: unavailable ({e})")?,
            }
        }
        hle_waits(f, &guests, *tid as u64)?;
        if blocked {
            writeln!(f, "no sample: the thread blocks the signal")?;
        } else if i < LIMIT {
            if let Ok(signal) = signal {
                let s = &SAMPLES[i];
                s.tid.store(*tid, Release); s.state.store(1, Release);
                let r = unsafe { crate::platform::sys::signal_thread(*tid, signal) };
                if r != 0 { writeln!(f, "sample request failed: {}", std::io::Error::last_os_error())?; }
            }
        }
    }
    f.sync_all()?;
    // All requests sent together: one bounded deadline, not N per-thread timeouts.
    std::thread::sleep(std::time::Duration::from_millis(200));
    for s in SAMPLES.iter().take(if signal.is_ok() { tasks.len().min(LIMIT) } else { 0 }) {
        let tid = s.tid.load(Acquire);
        if tid == 0 { continue; }
        if s.state.load(Acquire) != 3 { writeln!(f, "tid {tid}: sample unavailable (exited, signal blocked or not scheduled)")?; continue; }
        let regs = s.registers.each_ref().map(|a| a.load(Relaxed));
        writeln!(f, "tid {tid}: rip={:#x} rsp={:#x} rbp={:#x}", regs[0], regs[1], regs[2])?;
        for (name, words) in [("frame-pointer returns", s.returns.as_slice()), ("raw stack", s.stack.as_slice())] {
            write!(f, "{name}:")?;
            for w in words { write!(f, " {:#x}", w.load(Relaxed))?; }
            writeln!(f)?;
        }
    }
    Ok(())
}

#[path = "slow_chunk.rs"]
pub mod slow_chunk;

#[cfg(test)]
mod tests {
    #[test]
    fn a_driver_thread_that_blocks_signals_is_not_asked() {
        let of = |mask: &str| format!("Name:\tx\nSigPnd:\t0\nSigBlk:\t{mask}\nSigIgn:\t0\n");
        assert!(super::blocks(&of("fffffffe3ffbfaff"), 40));
        assert!(!super::blocks(&of("0000000000000000"), 40) && !super::blocks(&of("0000004000000000"), 40));
        assert!(super::blocks(&of("0000008000000000"), 40) && !super::blocks("Name:\tx\n", 40));
    }

    #[test]
    fn only_an_ended_threads_request_is_given_up() {
        assert!(super::unanswered(1, false) && super::unanswered(2, false));
        assert!(!super::unanswered(1, true) && !super::unanswered(2, true));
        assert!(!super::unanswered(0, false) && !super::unanswered(3, false));
    }

    #[test]
    fn hang_report_samples_waiting_host_threads() {
        const NAME: &str = "platform::hang::tests::hang_report_samples_waiting_host_threads";
        if std::env::var_os("PRISM5_HANG_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
                .env("PRISM5_HANG_TEST", "1").output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr)); return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (ready, started) = std::sync::mpsc::channel();
        let worker = std::thread::Builder::new().name("hang-test-sleeper".into()).spawn(move || {
            ready.send(unsafe { (crate::platform::sys::gettid() as i64) } as i32).unwrap();
            rx.recv().unwrap();
        }).unwrap();
        let tid = started.recv().unwrap();
        // (Each system's names for a thread's program counter and for what it is blocked in.)
        let (pc, blocked) = if cfg!(target_os = "macos") { ("pc", "state: waiting") } else { ("rip", "wchan:") };
        let sampled = format!("tid {tid}: {pc}=0x");
        let dir = std::env::temp_dir().join(format!("prism5-hang-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        super::dump(&dir, "test hang").unwrap();
        let text = std::fs::read_to_string(dir.join("hang-threads.txt")).unwrap();
        assert!(text.contains("hang-test-sleep")); assert!(text.contains(&sampled));
        assert!(text.contains("raw stack:")); assert!(text.contains(blocked));
        let maps = std::fs::read_to_string(dir.join("hang-maps.txt")).unwrap();
        let exe = std::env::current_exe().unwrap();
        assert!(maps.contains(exe.file_name().unwrap().to_str().unwrap()), "the program's own code is in the maps");
        // Ctrl+F10 may precede a later watchdog: it must not consume the only report.
        super::dump(&dir, "second report").unwrap();
        let text = std::fs::read_to_string(dir.join("hang-threads.txt")).unwrap();
        assert!(text.contains("second report"));
        assert!(text.contains(&sampled));
        tx.send(()).unwrap(); worker.join().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
