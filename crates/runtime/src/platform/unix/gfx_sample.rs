//! Diagnosis (#21): a sampled CPU profile of one host thread by name (default `gpu-gfx`), for
//! where perf can't be used. Written as the run folder's `gfx-sample-now` file appears (its
//! text: seconds, optionally followed by a thread name); every millisecond the thread is
//! signalled, its handler copies the interrupted instruction pointer and the top of its stack
//! (process_vm_readv, as the hang report does), and the sampler thread counts instruction
//! pointers and, per sample, the words on the stack that point into this program's code
//! (candidate return addresses: raw words, not an unwind). Result: `gfx-sample-N.txt` with
//! addresses relative to the program's load base (`addr2line -f -i -e prism5 ADDR`).
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::*};

const WORDS: usize = 1024;
static TID: AtomicI32 = AtomicI32::new(0);
// 0 idle, 1 requested, 2 in the handler, 3 ready.
static STATE: AtomicUsize = AtomicUsize::new(0);
static RIP: AtomicU64 = AtomicU64::new(0);
static STACK: [AtomicU64; WORDS] = [const { AtomicU64::new(0) }; WORDS];
static FILLED: AtomicUsize = AtomicUsize::new(0);
static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "C" fn handler(_: i32, _: *mut libc::siginfo_t, context: *mut libc::c_void) {
    let errno = unsafe { crate::platform::sys::errno() };
    let saved = unsafe { *errno };
    let tid = unsafe { (crate::platform::sys::gettid() as i64) } as i32;
    if tid == TID.load(Acquire) && !context.is_null() && STATE.compare_exchange(1, 2, AcqRel, Acquire).is_ok() {
        let g = unsafe { crate::platform::sys::gregs(context as *const libc::ucontext_t) };
        RIP.store(g[crate::platform::sys::REG_RIP as usize] as u64, Relaxed);
        let sp = g[crate::platform::sys::REG_RSP as usize] as u64;
        let mut words = [0u64; WORDS];
        let n = unsafe { super::read(sp, &mut words) };
        for (v, w) in STACK.iter().zip(&words[..n]) {
            v.store(*w, Relaxed);
        }
        FILLED.store(n, Relaxed);
        STATE.store(3, Release);
    }
    unsafe { *errno = saved };
}

fn thread_tid(name: &str) -> Option<i32> {
    std::fs::read_dir("/proc/self/task").ok()?.flatten().find_map(|t| {
        let comm = std::fs::read_to_string(t.path().join("comm")).ok()?;
        (comm.trim_end() == name).then(|| t.file_name().to_string_lossy().parse().ok()).flatten()
    })
}

/// This program's code mappings: (start, end) and the load base (the start of its mapping at
/// file offset 0).
fn code() -> (Vec<(u64, u64)>, u64) {
    let exe = std::fs::read_link("/proc/self/exe").map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let (mut spans, mut base) = (Vec::new(), u64::MAX);
    for l in maps.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.len() < 6 || f[5] != exe {
            continue;
        }
        let Some((a, b)) = f[0].split_once('-') else { continue };
        let (Ok(a), Ok(b), Ok(off)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16), u64::from_str_radix(f[2], 16)) else { continue };
        if off == 0 {
            base = base.min(a);
        }
        if f[1].contains('x') {
            spans.push((a, b));
        }
    }
    (spans, if base == u64::MAX { 0 } else { base })
}

/// Starts a window of `secs` seconds on the thread named `name` (none while one runs).
pub fn start(dir: std::path::PathBuf, secs: u64, name: String, n: u32) {
    if RUNNING.swap(true, AcqRel) {
        crate::warn!("gfx sample: a window is still running");
        return;
    }
    let signal = match super::install(crate::platform::sys::rt_signal(10), handler) {
        Ok(s) => s,
        Err(e) => {
            crate::warn!("gfx sample: no signal ({e})");
            RUNNING.store(false, Release);
            return;
        }
    };
    let Some(tid) = thread_tid(&name) else {
        crate::warn!("gfx sample: no thread named {name}");
        RUNNING.store(false, Release);
        return;
    };
    let _ = std::thread::Builder::new().name("gfx-sampler".into()).spawn(move || {
        TID.store(tid, Release);
        let (spans, base) = code();
        let inside = |w: u64| spans.iter().any(|&(a, b)| w >= a && w < b);
        let (mut rips, mut stacks): (HashMap<u64, u64>, HashMap<Vec<u64>, u64>) = Default::default();
        let (mut taken, mut lost) = (0u64, 0u64);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(secs);
        crate::info!("gfx sample window {n}: {secs} s of {name} (tid {tid}) from flip {}", crate::gpu::FRAMES.load(Relaxed));
        while std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(1));
            STATE.store(1, Release);
            if unsafe { crate::platform::sys::signal_thread(tid, signal) } != 0 {
                lost += 1;
                STATE.store(0, Release);
                break;
            }
            let asked = std::time::Instant::now();
            while STATE.load(Acquire) != 3 && asked.elapsed() < std::time::Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            // (A late handler finds state 0 and writes nothing.)
            if STATE.compare_exchange(3, 0, AcqRel, Acquire).is_err() {
                STATE.store(0, Release);
                lost += 1;
                continue;
            }
            taken += 1;
            let rip = RIP.load(Relaxed);
            *rips.entry(rip.wrapping_sub(base)).or_default() += 1;
            let filled = FILLED.load(Relaxed);
            let mut chain = vec![rip.wrapping_sub(base)];
            chain.extend(STACK[..filled].iter().map(|w| w.load(Relaxed)).filter(|&w| inside(w)).map(|w| w - base).take(24));
            *stacks.entry(chain).or_default() += 1;
        }
        TID.store(0, Release);
        let path = dir.join(format!("gfx-sample-{n}.txt"));
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&path)?;
            writeln!(f, "thread {name} tid {tid}: {taken} samples, {lost} unanswered, {secs} s; addresses from load base {base:#x}")?;
            let mut r: Vec<_> = rips.into_iter().collect();
            r.sort_by(|a, b| b.1.cmp(&a.1));
            writeln!(f, "== instruction pointers")?;
            for (a, c) in r {
                writeln!(f, "{c} {a:#x}")?;
            }
            let mut s: Vec<_> = stacks.into_iter().collect();
            s.sort_by(|a, b| b.1.cmp(&a.1));
            writeln!(f, "== stacks (ip, then code words on the stack from the top)")?;
            for (k, c) in s {
                writeln!(f, "{c} {}", k.iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(" "))?;
            }
            Ok(())
        };
        match write() {
            Ok(()) => crate::info!("gfx sample window {n}: {taken} samples ({lost} unanswered) in {}", path.display()),
            Err(e) => crate::warn!("gfx sample window {n}: {e}"),
        }
        RUNNING.store(false, Release);
    });
}
