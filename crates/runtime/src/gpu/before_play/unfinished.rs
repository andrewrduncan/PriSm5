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
//! kill says nothing, and the beginning stands against the entry as before. Where a fault comes
//! after the orderly end, while the process is still going down, the entry it speaks against is
//! written as begun once more (`failed`): what was seen to fail outweighs the end before it.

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
    /// Its work failed the process: no end leaves it to the next start.
    guilty: AtomicBool,
}
/// (An entry beyond them counts as interrupted however the process ends.)
static SLOTS: [Slot; 128] = [const { Slot { tid: AtomicI32::new(0), id: AtomicU64::new(0), ends: AtomicU32::new(u32::MAX), guilty: AtomicBool::new(false) } }; 128];
static ENDED: AtomicBool = AtomicBool::new(false);

/// The journal the rows go to, open for appending. Replaced with a new one (never freed: a handler
/// may be using it) when the journal is another file: for another store, and at a compaction.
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

fn open(path: &Path, scope: &str) -> std::io::Result<()> {
    let file = std::fs::OpenOptions::new().append(true).open(path)?;
    TARGET.store(Box::into_raw(Box::new(Target { path: path.to_owned(), scope: scope.to_owned(), file })), SeqCst);
    Ok(())
}

/// The journal at `path` is another file now (compacted): the entries under way end in that one.
pub(super) fn rewritten(path: &Path) {
    let t = TARGET.load(SeqCst);
    if !t.is_null() && let t = unsafe { &*t } && t.path == path && open(path, &t.scope).is_err() {
        // (The old file is nobody's any more.)
        TARGET.store(std::ptr::null_mut(), SeqCst);
    }
}

/// An entry under way on this thread.
pub(super) struct Begun(Option<usize>);

/// Whether an entry is under way.
pub(super) fn any() -> bool {
    SLOTS.iter().any(|s| s.tid.load(SeqCst) != 0)
}

/// Before the beginning of `id` is noted in the journal at `path`; under the lock of the journal's
/// writers (`journal::registering`), so that the file opened here is the one at `path`.
pub(super) fn begins(path: &Path, scope: &str, id: u64, ends: u32) -> Begun {
    let t = TARGET.load(SeqCst);
    if t.is_null() || unsafe { (*t).path != path || (*t).scope != scope } {
        if open(path, scope).is_err() {
            return Begun(None);
        }
    }
    for (i, s) in SLOTS.iter().enumerate() {
        if s.tid.compare_exchange(0, this_thread(), SeqCst, SeqCst).is_ok() {
            s.guilty.store(false, SeqCst);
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

/// The entry's last word so far: left unfinished by an orderly end, or (`begun`) begun as it was.
fn write(s: &Slot, begun: bool) {
    let (t, ends) = (TARGET.load(SeqCst), s.ends.load(SeqCst));
    if t.is_null() || ends == u32::MAX {
        return;
    }
    let t = unsafe { &*t };
    let (mut row, id) = ([0u8; 128], s.id.load(SeqCst));
    let mut left = &mut row[..];
    let made = if begun { write!(left, "E1 {} {id:016x} S .\n", t.scope) } else { write!(left, "E1 {} {id:016x} U{} .\n", t.scope, (ends + 1).min(MOST)) };
    if made.is_ok() {
        let n = 128 - left.len();
        let _ = (&t.file).write_all(&row[..n]);
    }
}

fn unfinished(s: &Slot) {
    if !s.guilty.load(SeqCst) {
        write(s, false);
        // (Found guilty by another thread meanwhile: its word is the last.)
        if s.guilty.load(SeqCst) {
            write(s, true);
        }
    }
}

fn failed_in(s: &Slot) {
    s.guilty.store(true, SeqCst);
    // (Before any end its beginning is the last row as it is.)
    if ENDED.load(SeqCst) {
        write(s, true);
    }
}

/// A fault on thread `tid` ended the process: the entries under way there are to blame, with none
/// there and `elsewhere` (a driver's own thread may work for any of them) all. Signal safe.
pub(crate) fn failed(tid: i32, elsewhere: bool) {
    let of = |one: bool| SLOTS.iter().filter(move |s| { let t = s.tid.load(SeqCst); t != 0 && (!one || t == tid) });
    let there = of(true).count() > 0;
    if there || elsewhere {
        of(there).for_each(failed_in);
    }
}

/// The process ends itself: each entry under way is left to the next start, except those of this
/// thread and of `except` (0: none), whose work is why. Signal safe; the work may still run, and
/// one that comes to its end yet says so itself.
pub(crate) fn end(except: i32) {
    let me = this_thread();
    let mine = |s: &&Slot| { let t = s.tid.load(SeqCst); t != 0 && (t == me || t == except) };
    // (Also where an orderly end came before.)
    SLOTS.iter().filter(mine).for_each(failed_in);
    asked_to_end();
}

/// The process is asked to end from outside: no entry is why, whatever thread the signal came to.
pub(crate) fn asked_to_end() {
    ENDED.store(true, SeqCst);
    SLOTS.iter().filter(|s| s.tid.load(SeqCst) != 0).for_each(unfinished);
}
