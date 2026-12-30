//! Source-compile intent. A compiler abort or SIGKILL cannot erase the identity of the call it
//! interrupted: the marker is in the file system before the call. Successful returns alone remove
//! it. A thread aside puts markers on the disk (`make_durable`), for a machine that goes down
//! during a long compile; one lost with the power costs one more try of that call.
//!
//! No compile waits for the disk: until 2026-12-22 each made its marker durable first, three
//! waits and one more after it. With other programs writing to the disk each took seconds, of
//! small pipelines too, the GPU thread stood for 30 s on an empty cache and STAR WARS Galactic
//! Racer's own watchdog ended the game. Its pipelines then counted as interrupted.
use crate::platform::signals::CompileMarker;
use std::{fs::{File, OpenOptions}, io::Write, path::{Path, PathBuf}};

/// Interrupted compiles of one call allowed before it is quarantined.
const MAX_INTERRUPTED: usize = 3;

#[derive(Debug)]
pub struct Pending(PathBuf, CompileMarker);
impl Pending {
    pub fn begin(root: &Path, identity: &str, kind: char, key: u64, fingerprint: u64) -> Result<Self, String> {
        // identity is hashed to keep arbitrary driver names out of paths. Full identity is
        // retained in the record. Include SPIR-V/layout fingerprint: fixed code may retry.
        let hash = identity.bytes().fold(0xcbf29ce484222325u64, |h,b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        let dir = root.join("compile-pending");
        std::fs::create_dir_all(&dir).map_err(|e| format!("compile journal directory: {e}"))?;
        let path = dir.join(format!("{hash:016x}-{kind}{key:016x}-{fingerprint:016x}.pending"));
        let me = std::process::id();
        let mut f = match OpenOptions::new().create_new(true).write(true).open(&path) {
            Ok(mut f) => { writeln!(f, "{kind}{key:016x} {fingerprint:016x} {identity}").map_err(|e| format!("compile journal: {e}"))?; f }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // A marker outlives its call when the process ends inside the compile: a driver
                // crash, but also a killed test run or a quit mid-compile. Interrupted calls get
                // MAX_INTERRUPTED tries in all; a call the driver failed, or one under way in this
                // process, is not tried again.
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                // (Tries a process ended by itself, the player's quit or the game's own fault, say
                // so: `end_compiles`. Until 2026-12-22 a first loading quit three times left its
                // pipelines out for good.)
                let lines = |what: &str| text.lines().filter(|l| l.starts_with(what)).count();
                let tries = lines("try ").max(1).saturating_sub(lines("ended "));
                let mine = |what: &str| text.lines().filter(|l| *l == format!("{what} {me}")).count();
                let why = if text.lines().any(|l| l == "failed") { Some("its compile failed before".to_string()) }
                    else if mine("try") > mine("ended") { Some("it is being compiled now".to_string()) }
                    else if tries >= MAX_INTERRUPTED { Some(format!("{tries} compiles of it were interrupted")) }
                    else { None };
                if let Some(why) = why {
                    say_once(kind, key, &why);
                    return Err(format!("{kind}{key:016x}: source compile not attempted: {} ({why}); an unfinished prior compile is quarantined", path.display()));
                }
                OpenOptions::new().append(true).open(&path).map_err(|e| format!("compile journal: {e}"))?
            }
            Err(e) => return Err(format!("{kind}{key:016x}: source compile not attempted: {} ({e})", path.display())),
        };
        writeln!(f, "try {me}").map_err(|e| format!("compile journal: {e}"))?;
        make_durable(&path);
        Ok(Self(path, CompileMarker::new(f)))
    }
    pub fn finish(mut self, success: bool) -> Result<(), String> {
        if success {
            // (Back after a power loss: one try counted that ended well.)
            std::fs::remove_file(&self.0)
                .map_err(|e| format!("successful compile's journal could not be cleared: {e}"))?;
        } else if let Some(mut f) = self.1.take() {
            writeln!(f, "failed")
                .map_err(|e| format!("failed compile's journal could not be marked: {e}"))?;
            make_durable(&self.0);
        }
        Ok(())
    }
}

/// A pipeline left out is said once a session, with how to have it tried again.
fn say_once(kind: char, key: u64, why: &str) {
    static SAID: std::sync::Mutex<std::collections::BTreeSet<(char, u64)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.insert((kind, key)) {
        crate::warn!("pipeline cache: {kind}{key:016x} quarantined, not compiled: {why}; {} left out this session (DS_CLEAR_QUARANTINE=1 tries all again)", said.len());
    }
}

/// Has the marker at `path` put on the disk by the thread for it, without waiting for it.
fn make_durable(path: &Path) {
    use std::sync::{OnceLock, mpsc};
    static TO: OnceLock<Option<mpsc::Sender<PathBuf>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<PathBuf>();
        std::thread::Builder::new().name("compile-journal".into()).spawn(move || {
            while let Ok(path) = rx.recv() {
                if let Err(e) = sync_marker(&path) {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| crate::warn!("pipeline cache: a compile's marker could not be made durable: {} ({e})", path.display()));
                }
            }
        }).ok().map(|_| tx)
    });
    if let Some(to) = to {
        let _ = to.send(path.to_path_buf());
    }
}

/// Puts the marker at `path` and the names leading to it on the disk; false when its compile has
/// ended meanwhile (nothing to keep).
fn sync_marker(path: &Path) -> std::io::Result<bool> {
    #[cfg(test)]
    tests::SYNCED_HERE.with(|n| n.set(n.get() + 1));
    let f = match OpenOptions::new().append(true).open(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        f => f?,
    };
    f.sync_all()?;
    for dir in path.ancestors().skip(1).take(2) {
        File::open(dir)?.sync_all()?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    thread_local! {
        /// Markers this thread put on the disk itself.
        pub(super) static SYNCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    /// A process that ends by itself during its compiles, and one a compile ended.
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn only_a_crash_in_a_compile_or_a_kill_counts_against_it() {
        const NAME: &str = "gpu::pcache::compile_journal::tests::only_a_crash_in_a_compile_or_a_kill_counts_against_it";
        const CHILD: &str = "PRISM5_JOURNAL_END_TEST";
        let begin = |root: &std::path::Path, key| super::Pending::begin(root, "driver/source", 'c', key, 9);
        if let Ok(how) = std::env::var(CHILD) {
            let root = std::path::PathBuf::from(std::env::var_os("PRISM5_JOURNAL_ROOT").unwrap());
            crate::platform::signals::ensure_installed().unwrap();
            let _stack = crate::platform::signals::SignalStack::new().unwrap();
            // Another thread's compile (1), under way for as long as the process lives.
            let (tx, rx) = std::sync::mpsc::channel();
            let r = root.clone();
            std::thread::spawn(move || {
                let _p = super::Pending::begin(&r, "driver/source", 'c', 1, 9).unwrap();
                tx.send(()).unwrap();
                loop { std::thread::park(); }
            });
            rx.recv().unwrap();
            // This thread's own (2).
            let _mine = (how == "compile").then(|| begin(&root, 2).unwrap());
            match how.as_str() {
                "quit" => {
                    let ends_late = begin(&root, 4).unwrap();
                    crate::platform::signals::end_compiles(0);
                    let _late = begin(&root, 3).unwrap();
                    // A compile that ends well while the process does: its marker goes.
                    let path = ends_late.0.clone();
                    ends_late.finish(true).unwrap();
                    let code = i32::from(path.exists());
                    unsafe { libc::_exit(code) }
                }
                // Asked to end before the main loop runs, and with it running: twice there, as
                // the first is a quit the loop takes up.
                "asked" | "asked-twice" | "asked-stuck" => unsafe {
                    crate::platform::signals::install(2).unwrap();
                    if how != "asked" {
                        crate::platform::signals::main_loop_runs();
                        libc::raise(libc::SIGTERM);
                        if !crate::quit::REQUESTED.load(std::sync::atomic::Ordering::SeqCst) { libc::_exit(3); }
                    }
                    // A main thread that never looks: the deadline ends it.
                    if how == "asked-stuck" {
                        std::thread::sleep(std::time::Duration::from_secs(20));
                        libc::_exit(5);
                    }
                    libc::raise(libc::SIGTERM);
                    libc::_exit(4);
                },
                "kill" => unsafe { libc::kill(libc::getpid(), libc::SIGKILL); },
                "game" => unsafe {
                    let at = crate::mem::MODULE_BASE as *mut libc::c_void;
                    let p = libc::mmap(at, 4096, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
                    assert_eq!(p, at);
                    p.cast::<[u8; 2]>().write([0x0f, 0x0b]);
                    std::mem::transmute::<*mut libc::c_void, extern "C" fn()>(p)();
                },
                _ => unsafe { std::arch::asm!("ud2") },
            }
            unreachable!();
        }
        // How the process ends; whether the other thread's compile, and its own, are held to blame.
        for (how, other, own) in [("quit", false, false), ("asked", false, false), ("asked-twice", false, false), ("asked-stuck", false, false), ("game", false, false), ("compile", false, true), ("elsewhere", true, false), ("kill", true, false)] {
            let root = std::env::temp_dir().join(format!("prism5-journal-end-{how}-{}", std::process::id()));
            std::fs::create_dir(&root).unwrap();
            for _ in 0..super::MAX_INTERRUPTED {
                let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
                    .env(CHILD, how).env("PRISM5_JOURNAL_ROOT", &root).output().unwrap();
                if how.starts_with("asked") {
                    use std::os::unix::process::ExitStatusExt;
                    assert_eq!(out.status.signal(), Some(if how == "asked-stuck" { libc::SIGALRM } else { libc::SIGTERM }), "{how}: {:?}", out.status);
                }
                assert_eq!(out.status.success(), how == "quit", "{how}: {}", String::from_utf8_lossy(&out.stderr));
                assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"), "{how}: {}", String::from_utf8_lossy(&out.stderr));
            }
            let left_out = |key| begin(&root, key).is_err_and(|e| e.contains("3 compiles of it were interrupted"));
            assert_eq!((left_out(1), left_out(2), left_out(3)), (other, own, false), "{how}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn no_compile_waits_for_the_disk_and_its_marker_is_there_at_once() {
        let root = std::env::temp_dir().join(format!("prism5-compile-journal-aside-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let p = super::Pending::begin(&root, "driver/source", 'c', 1, 2).unwrap();
        let path = p.0.clone();
        // (What another process, or this one after a crash, finds.)
        assert!(std::fs::read_to_string(&path).unwrap().ends_with(&format!("try {}\n", std::process::id())));
        p.finish(true).unwrap();
        assert!(!path.exists());
        super::Pending::begin(&root, "driver/source", 'c', 1, 2).unwrap().finish(false).unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().ends_with("failed\n"));
        assert_eq!(SYNCED_HERE.with(|n| n.get()), 0, "the compiling thread waited for the disk");
        // The thread's own work: a marker there, and one whose compile ended.
        assert!(super::sync_marker(&path).unwrap());
        assert!(!super::sync_marker(&root.join("compile-pending/gone.pending")).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_memory_deferral_clears_intent_and_the_same_key_can_retry() {
        let root = std::env::temp_dir().join(format!("prism5-journal-memory-retry-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let pending = super::Pending::begin(&root, "driver/source", 'c', 71, 3).unwrap();
        let path = pending.0.clone();
        let deferred: Result<(), String> = Err(crate::gpu::admission::DEFERRED.into());
        pending.finish(super::super::source_attempt_completed(&deferred)).unwrap();
        assert!(!path.exists(), "a skipped call is not a failed or interrupted compiler");
        super::Pending::begin(&root, "driver/source", 'c', 71, 3).expect("same version must retry immediately").finish(true).unwrap();
        let failed: Result<(), String> = Err("driver rejected source".into());
        assert!(!super::super::source_attempt_completed(&failed));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_or_interrupted_call_is_skipped_but_new_code_and_driver_can_retry() {
        let root = std::env::temp_dir().join(format!("prism5-compile-journal-{}",std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let first = super::Pending::begin(&root,"driver/source",'c',123,456).unwrap();
        drop(first); // No unwinding cleanup; a terminated compiler leaves exactly this state.
        assert!(super::Pending::begin(&root,"driver/source",'c',123,456).is_err());
        super::Pending::begin(&root,"driver/source",'c',123,457).unwrap().finish(true).unwrap();
        super::Pending::begin(&root,"driver/source",'c',123,457).unwrap().finish(false).unwrap();
        assert!(super::Pending::begin(&root,"driver/source",'c',123,457).is_err());
        super::Pending::begin(&root,"new-driver/source",'c',123,456).unwrap().finish(true).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn compiles_interrupted_in_other_processes_retry_twice_then_quarantine() {
        let root = std::env::temp_dir().join(format!("prism5-compile-journal-retry-{}",std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let first = super::Pending::begin(&root,"driver/source",'g',7,8).unwrap();
        let path = first.0.clone();
        drop(first);
        // As left by a killed run in another process (old markers have no try lines at all).
        std::fs::write(&path, "g0000000000000007 0000000000000008 driver/source\ntry 1\n").unwrap();
        drop(super::Pending::begin(&root,"driver/source",'g',7,8).unwrap()); // second try, this process
        for n in [2, 3] {
            let text = std::fs::read_to_string(&path).unwrap().replace(&format!("try {}", std::process::id()), &format!("try {n}"));
            std::fs::write(&path, text).unwrap();
            if n == 2 { drop(super::Pending::begin(&root,"driver/source",'g',7,8).unwrap()); } // third try
        }
        assert!(super::Pending::begin(&root,"driver/source",'g',7,8).unwrap_err().contains("3 compiles of it were interrupted"));
        std::fs::write(&path, "g0000000000000007 0000000000000008 driver/source\n").unwrap();
        super::Pending::begin(&root,"driver/source",'g',7,8).unwrap().finish(true).unwrap();
        assert!(!path.exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}
