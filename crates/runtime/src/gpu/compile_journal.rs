//! Source-compile intent. A compiler abort or SIGKILL cannot erase the identity of the call it
//! interrupted: the marker is in the file system before the call. Successful returns alone remove
//! it. A thread aside puts markers on the disk (`make_durable`), for a machine that goes down
//! during a long compile; one lost with the power costs one more try of that call.
//!
//! No compile waits for the disk: until 2026-12-22 each made its marker durable first, three
//! waits and one more after it. With other programs writing to the disk each took seconds, of
//! small pipelines too, the GPU thread stood for 30 s on an empty cache and STAR WARS Galactic
//! Racer's own watchdog ended the game. Its pipelines then counted as interrupted.
use std::{fs::{File, OpenOptions}, io::Write, path::{Path, PathBuf}};

/// Interrupted compiles of one call allowed before it is quarantined.
const MAX_INTERRUPTED: usize = 3;

#[derive(Debug)]
pub struct Pending(PathBuf);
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
                let tries = text.lines().filter(|l| l.starts_with("try ")).count().max(1);
                let why = if text.lines().any(|l| l == "failed") { Some("its compile failed before".to_string()) }
                    else if text.lines().any(|l| l == format!("try {me}")) { Some("it is being compiled now".to_string()) }
                    else if tries >= MAX_INTERRUPTED { Some(format!("{tries} compiles of it were interrupted")) }
                    else { None };
                if let Some(why) = why {
                    return Err(format!("{kind}{key:016x}: source compile not attempted: {} ({why}); an unfinished prior compile is quarantined", path.display()));
                }
                OpenOptions::new().append(true).open(&path).map_err(|e| format!("compile journal: {e}"))?
            }
            Err(e) => return Err(format!("{kind}{key:016x}: source compile not attempted: {} ({e})", path.display())),
        };
        writeln!(f, "try {me}").map_err(|e| format!("compile journal: {e}"))?;
        make_durable(&path);
        Ok(Self(path))
    }
    pub fn finish(self, success: bool) -> Result<(), String> {
        if success {
            // (Back after a power loss: one try counted that ended well.)
            std::fs::remove_file(&self.0)
                .map_err(|e| format!("successful compile's journal could not be cleared: {e}"))?;
        } else {
            OpenOptions::new().append(true).open(&self.0).and_then(|mut f| writeln!(f, "failed"))
                .map_err(|e| format!("failed compile's journal could not be marked: {e}"))?;
            make_durable(&self.0);
        }
        Ok(())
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
