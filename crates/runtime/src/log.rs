//! Minimal process-wide logger: buffered file sink plus stderr for warnings/errors.

use parking_lot::Mutex;
use std::cell::RefCell;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Level {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

pub static LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);
/// When set, every HLE call is logged with its arguments and result.
pub static TRACE_HLE: AtomicBool = AtomicBool::new(false);

/// Lines not yet in the file (None before `init`). Held only to add a line or to take them all,
/// never while the file is written: a disk that makes its writer wait must not hold up every
/// thread that logs (one title's play stood still for 13.6 s, 2026-12-25; its cause not seen, a
/// writer stuck under this lock is one that fits).
static PENDING: Mutex<Option<Vec<u8>>> = Mutex::new(None);
/// The file, and the empty buffer the lines are swapped with. Taken before `PENDING`: the lines
/// reach the file in the order they were added.
static SINK: Mutex<Option<(File, Vec<u8>)>> = Mutex::new(None);
/// Bytes waiting for the file at which a thread that logs writes them itself, so a disk that
/// never answers can't fill the memory.
const PENDING_MAX: usize = 64 << 20;
static START: OnceLock<Instant> = OnceLock::new();
/// The log file (`init`): the port's host adds a line there when the game ends at an exception
/// nothing handled (`hosted`).
static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();

pub fn path() -> Option<&'static Path> {
    PATH.get().map(|p| p.as_path())
}

/// A tap of the lines written (`prepplay`'s self-play reads the log as the development drivers
/// do): while on, each line is kept, the last `TAP_KEEP`, with a running count.
static TAP_ON: AtomicBool = AtomicBool::new(false);
static TAP: Mutex<(u64, std::collections::VecDeque<String>)> = Mutex::new((0, std::collections::VecDeque::new()));
const TAP_KEEP: usize = 16_384;

/// Starts keeping the lines written from now on (`tap_read`).
pub fn tap_on() {
    TAP_ON.store(true, Ordering::Release);
}

/// The lines written since line `cursor` (a count of lines since the tap began; lines older
/// than the last `TAP_KEEP` are gone) and the cursor after them.
pub fn tap_read(cursor: u64) -> (Vec<String>, u64) {
    let g = TAP.lock();
    let (total, lines) = (&g.0, &g.1);
    let first = total - lines.len() as u64;
    let from = cursor.max(first);
    let out = lines.iter().skip((from - first) as usize).cloned().collect();
    (out, *total)
}

thread_local! {
    static THREAD_NAME: RefCell<String> = RefCell::new(String::new());
    /// The lines this thread logs inside `capture`.
    static CAPTURED: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Runs `f`, returning with its result the messages it logged on this thread (without the
/// time/thread prefix; they are logged as usual too): a control command's report.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    let outer = CAPTURED.with(|c| c.borrow_mut().replace(Vec::new()));
    let r = f();
    let lines = CAPTURED.with(|c| std::mem::replace(&mut *c.borrow_mut(), outer)).unwrap_or_default();
    (r, lines)
}

pub fn init(path: &Path) -> std::io::Result<()> {
    START.get_or_init(Instant::now);
    let _ = PATH.set(path.to_path_buf());
    let f = File::create(path)?;
    *SINK.lock() = Some((f, Vec::with_capacity(1 << 20)));
    *PENDING.lock() = Some(Vec::with_capacity(1 << 20));
    // Buffered lines reach the file within a quarter second (warnings are not flushed where they
    // are logged: one arrivals boot logs ~9,000 of them, many on the command processors).
    let _ = std::thread::Builder::new().name("log-flush".into()).spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_millis(250));
        try_flush();
    });
    Ok(())
}

/// Warnings copied to stderr: the first ones only (each copy is a write on the thread that logs).
const STDERR_WARNINGS: u32 = 100;
static WARNINGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_thread_name(name: &str) {
    THREAD_NAME.with(|n| *n.borrow_mut() = name.to_string());
}

pub fn thread_name() -> String {
    THREAD_NAME.with(|n| {
        let n = n.borrow();
        if n.is_empty() {
            std::thread::current().name().unwrap_or("?").to_string()
        } else {
            n.clone()
        }
    })
}

#[inline]
pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

pub fn elapsed_ms() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// Personal data kept out of logs and crash reports (players attach them to public issues): the
/// user profile's path, the user and computer names (whole words). (pattern in lowercase,
/// replacement, whole words only.)
fn redactions() -> &'static [(String, &'static str, bool)] {
    static R: OnceLock<Vec<(String, &'static str, bool)>> = OnceLock::new();
    R.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| v.len() >= 2);
        let mut v = Vec::new();
        if let Some(p) = var("USERPROFILE").filter(|p| p.len() >= 4) {
            let p = p.replace('/', "\\");
            // (Debug formatting prints paths with their backslashes doubled.)
            v.push((p.replace('\\', "\\\\"), "%USERPROFILE%", false));
            v.push((p.replace('\\', "/"), "%USERPROFILE%", false));
            v.push((p, "%USERPROFILE%", false));
        }
        if let Some(u) = var("USERNAME") {
            v.push((u, "<user>", true));
        }
        if let Some(c) = var("COMPUTERNAME") {
            v.push((c, "<computer>", true));
        }
        v
    })
}

/// `s` with personal data replaced (ASCII case-insensitive).
pub fn redact(s: &str) -> std::borrow::Cow<'_, str> {
    let r = redactions();
    if r.is_empty() {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut hay = s.to_ascii_lowercase();
    if !r.iter().any(|(p, _, _)| hay.contains(p.as_str())) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = s.to_string();
    for (pat, rep, words) in r {
        if !hay.contains(pat.as_str()) {
            continue;
        }
        let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let mut res = String::with_capacity(out.len());
        let mut i = 0usize;
        while let Some(off) = hay[i..].find(pat.as_str()) {
            let at = i + off;
            let end = at + pat.len();
            let bounded = !*words || (!word(out[..at].chars().next_back()) && !word(out[end..].chars().next()));
            res.push_str(&out[i..at]);
            res.push_str(if bounded { rep } else { &out[at..end] });
            i = end;
        }
        res.push_str(&out[i..]);
        out = res;
        hay = out.to_ascii_lowercase();
    }
    std::borrow::Cow::Owned(out)
}

pub fn write(level: Level, args: fmt::Arguments) {
    let tag = match level {
        Level::Error => "E",
        Level::Warn => "W",
        Level::Info => "I",
        Level::Debug => "D",
        Level::Trace => "T",
    };
    let line = format!("[{:>10.3}][{}] {}: {}\n", elapsed_ms(), thread_name(), tag, args);
    let _ = CAPTURED.try_with(|c| {
        if let Ok(mut c) = c.try_borrow_mut() {
            if let Some(v) = c.as_mut() {
                v.push(format!("{tag}: {args}"));
            }
        }
    });
    let line = redact(&line);
    if TAP_ON.load(Ordering::Relaxed) {
        let mut t = TAP.lock();
        t.0 += 1;
        t.1.push_back(line.trim_end().to_string());
        if t.1.len() > TAP_KEEP {
            t.1.pop_front();
        }
    }
    // Errors go to stderr and the file at once; warnings to stderr only the first ones, and to
    // the file through its buffer (flushed every 250 ms, and by the crash handlers).
    let echo = level == Level::Error || (level == Level::Warn && WARNINGS.fetch_add(1, Ordering::Relaxed) < STDERR_WARNINGS);
    if echo {
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    let waiting = PENDING.lock().as_mut().map(|p| {
        p.extend_from_slice(line.as_bytes());
        p.len()
    });
    match waiting {
        Some(n) if level == Level::Error || n >= PENDING_MAX => flush(),
        Some(_) => {}
        None if !echo => {
            let _ = std::io::stderr().write_all(line.as_bytes());
        }
        None => {}
    }
}

/// Writes the waiting lines to the file; waits for a thread that is writing.
pub fn flush() {
    if let Some((f, spare)) = SINK.lock().as_mut() {
        if let Some(p) = PENDING.lock().as_mut() {
            std::mem::swap(p, spare);
        }
        put(f, spare);
    }
}

/// `flush` without blocking if another thread writes the file or adds a line (used from crash
/// handlers, whose thread may hold either lock).
pub fn try_flush() {
    let Some(mut g) = SINK.try_lock() else { return };
    let Some((f, spare)) = g.as_mut() else { return };
    match PENDING.try_lock() {
        Some(mut p) => {
            if let Some(p) = p.as_mut() {
                std::mem::swap(p, spare);
            }
        }
        None => return,
    }
    put(f, spare);
}

/// The waiting lines to the file from a signal handler that ends the process: takes and frees no
/// memory (the thread may have been in the allocator), and gives up after 50 ms on a lock that is
/// held (it may be this thread's). Without it the last quarter second is lost, which is what led to
/// the crash.
#[cfg(unix)]
pub fn flush_at_crash() {
    for _ in 0..50 {
        if let Some(mut sink) = SINK.try_lock()
            && let Some(mut waiting) = PENDING.try_lock()
        {
            if let (Some((f, _)), Some(lines)) = (sink.as_mut(), waiting.as_mut()) {
                let _ = f.write_all(lines);
                lines.clear();
            }
            return;
        }
        let t = libc::timespec { tv_sec: 0, tv_nsec: 1_000_000 };
        unsafe { libc::nanosleep(&t, std::ptr::null_mut()) };
    }
}

/// `lines` to `f`, emptied for its next use (one that grew far is given back).
fn put(f: &mut impl Write, lines: &mut Vec<u8>) {
    if !lines.is_empty() {
        let _ = f.write_all(lines);
        lines.clear();
        lines.shrink_to(4 << 20);
    }
}

#[macro_export]
macro_rules! error { ($($t:tt)*) => { $crate::log::write($crate::log::Level::Error, format_args!($($t)*)) } }
#[macro_export]
macro_rules! warn { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Warn) { $crate::log::write($crate::log::Level::Warn, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! info { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Info) { $crate::log::write($crate::log::Level::Info, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! debug { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Debug) { $crate::log::write($crate::log::Level::Debug, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! trace { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Trace) { $crate::log::write($crate::log::Level::Trace, format_args!($($t)*)) } } }

#[cfg(test)]
mod tests {
    /// Lines are taken and logged on while the file's writer is held up, and reach the file whole
    /// and in order.
    #[test]
    fn a_stuck_file_holds_up_no_one_who_logs() {
        let path = std::env::temp_dir().join(format!("prism5-log-{}.txt", std::process::id()));
        super::init(&path).unwrap();
        let ours = |t: String| -> Vec<u32> { t.lines().filter_map(|l| l.split("stuck file test ").nth(1)?.parse().ok()).collect() };
        let held = super::SINK.lock();
        // (As the disk would: the file's lock taken, for as long as the lines need.)
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for i in 0..100 {
                super::write(super::Level::Info, format_args!("stuck file test {i}"));
            }
            let _ = tx.send(());
        });
        let went_on = rx.recv_timeout(std::time::Duration::from_secs(20)).is_ok();
        let before = ours(std::fs::read_to_string(&path).unwrap());
        drop(held);
        super::flush();
        let after = ours(std::fs::read_to_string(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        assert!(went_on, "a thread that logs waited for the file");
        assert!(before.is_empty());
        assert_eq!(after, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn redaction() {
        let user = std::env::var("USERNAME").unwrap_or_default();
        let profile = std::env::var("USERPROFILE").unwrap_or_default();
        if user.len() < 2 || profile.len() < 4 {
            return;
        }
        let s = format!("save {}\\AppData\\Roaming\\X and {} (by {user}) {user}x", profile.to_ascii_uppercase(), profile.replace('\\', "/"));
        assert_eq!(super::redact(&s), format!("save %USERPROFILE%\\AppData\\Roaming\\X and %USERPROFILE% (by <user>) {user}x"));
        let dbg = format!("{:?}", vec![std::path::PathBuf::from(format!("{profile}\\AppData"))]);
        assert_eq!(super::redact(&dbg), "[\"%USERPROFILE%\\\\AppData\"]");
        assert!(matches!(super::redact("nothing personal"), std::borrow::Cow::Borrowed(_)));
    }
}
