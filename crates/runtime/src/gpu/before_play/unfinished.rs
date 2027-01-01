//! Entries under way when the process ends of its own accord.
//!
//! The preparation guard notes an entry's beginning and its end. One that only began had killed the
//! process, or so the next start read it, and left it out for good: but it had begun as well when
//! the player quit during the preparation, and the longest programs, under way the longest, were
//! caught first. Two of GTA VI's were then translated in the middle of its film, 0.85 s each, in
//! every start from the same store (2027-01-01).
//!
//! An end that is no entry's doing (`end`: the player's quit, a SIGTERM, a fatal error found
//! elsewhere) says so of each. Called by a signal handler: no lock, no allocation. A crash or a
//! kill says nothing, and the beginning stands against the entry as before.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering::SeqCst};

/// Orderly ends one entry may meet in a row: one that never returns would hold up every start.
pub(super) const MOST: u32 = 3;

struct Slot {
    /// 0: free.
    tid: AtomicI32,
    id: AtomicU64,
    /// Orderly ends it met before this attempt; u32::MAX: not filled in yet.
    ends: AtomicU32,
}
/// (An entry beyond them counts as interrupted however the process ends.)
static SLOTS: [Slot; 128] = [const { Slot { tid: AtomicI32::new(0), id: AtomicU64::new(0), ends: AtomicU32::new(u32::MAX) } }; 128];
static ENDED: AtomicBool = AtomicBool::new(false);

/// The journal the rows go to, open for appending. Replaced with a new one (never freed: a handler
/// may be using it) when the journal is another file: at the first entry and after a compaction.
struct Target {
    path: PathBuf,
    scope: String,
    file: std::fs::File,
}
static TARGET: AtomicPtr<Target> = AtomicPtr::new(std::ptr::null_mut());

fn this_thread() -> i32 {
    #[cfg(unix)]
    #[allow(unused_unsafe)]
    return (unsafe { crate::platform::sys::gettid() }) as i32;
    #[cfg(windows)]
    return unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as i32;
}

/// The journal at `path` was written anew: the next beginning opens it again.
pub(super) fn rewritten() {
    TARGET.store(std::ptr::null_mut(), SeqCst);
}

/// An entry under way on this thread.
pub(super) struct Begun(Option<usize>);

/// Before the beginning of `id` is noted in the journal at `path`.
pub(super) fn begins(path: &Path, scope: &str, id: u64, ends: u32) -> Begun {
    let t = TARGET.load(SeqCst);
    if t.is_null() || unsafe { (*t).path != path || (*t).scope != scope } {
        let Ok(file) = std::fs::OpenOptions::new().append(true).open(path) else { return Begun(None) };
        TARGET.store(Box::into_raw(Box::new(Target { path: path.to_owned(), scope: scope.to_owned(), file })), SeqCst);
    }
    for (i, s) in SLOTS.iter().enumerate() {
        if s.tid.compare_exchange(0, this_thread(), SeqCst, SeqCst).is_ok() {
            s.id.store(id, SeqCst);
            s.ends.store(ends, SeqCst);
            return Begun(Some(i));
        }
    }
    Begun(None)
}

impl Begun {
    /// Its beginning is noted. True: the process is ending, the entry marked unfinished (again:
    /// `end` may have come before the beginning's row), and its work must not be entered.
    pub(super) fn too_late(&self) -> bool {
        let late = ENDED.load(SeqCst);
        if late && let Some(i) = self.0 {
            unfinished(&SLOTS[i]);
        }
        late
    }
}
/// The entry `id` has ended and says how itself.
pub(super) fn over(id: u64) {
    let me = this_thread();
    if let Some(s) = SLOTS.iter().find(|s| s.tid.load(SeqCst) == me && s.id.load(SeqCst) == id) {
        s.ends.store(u32::MAX, SeqCst);
        s.id.store(0, SeqCst);
        s.tid.store(0, SeqCst);
    }
}

fn unfinished(s: &Slot) {
    let (t, ends) = (TARGET.load(SeqCst), s.ends.load(SeqCst));
    if t.is_null() || ends == u32::MAX {
        return;
    }
    let t = unsafe { &*t };
    let mut row = [0u8; 128];
    let mut left = &mut row[..];
    if write!(left, "E1 {} {:016x} U{} .\n", t.scope, s.id.load(SeqCst), (ends + 1).min(MOST)).is_ok() {
        let n = 128 - left.len();
        let _ = (&t.file).write_all(&row[..n]);
    }
}

/// The process ends, and no entry's work is why: each under way is left to the next start, except
/// those of this thread and of `except` (0: none). Signal safe; the work may still run, and one
/// that comes to its end yet says so itself.
pub(crate) fn end(except: i32) {
    ENDED.store(true, SeqCst);
    let me = this_thread();
    for s in &SLOTS {
        let tid = s.tid.load(SeqCst);
        if tid != 0 && tid != me && tid != except {
            unfinished(s);
        }
    }
}
