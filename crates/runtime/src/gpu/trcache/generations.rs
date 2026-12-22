//! Keep the current store and the two most recently used alternatives.
//! A lease lives outside the directory so pruning works on Windows too.
//! No file in another generation is ever a translation lookup target.
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

static ACTIVE: OnceLock<File> = OnceLock::new();

fn lease(dir: &Path, exclusive: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Open handles must all allow each other's reads and writes.
        options.share_mode(if exclusive { 0 } else { 3 });
    }
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW);
    let file = options.open(dir.with_extension("lease"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mode = if exclusive { libc::LOCK_EX } else { libc::LOCK_SH };
        // SAFETY: file owns the descriptor throughout the call.
        if unsafe { libc::flock(file.as_raw_fd(), mode | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(file)
}

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

fn contended(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::WouldBlock
        || (cfg!(windows) && error.raw_os_error() == Some(32)) // ERROR_SHARING_VIOLATION
}

fn reader(dir: &Path) -> io::Result<File> {
    // Another process may be finishing a prune. Do not race its deletion.
    for _ in 0..20 {
        match lease(dir, false) {
            Err(e) if contended(&e) => std::thread::sleep(Duration::from_millis(10)),
            result => return result,
        }
    }
    lease(dir, false)
}

pub(super) fn enter(dir: &Path) -> io::Result<bool> {
    fs::create_dir_all(dir.parent().unwrap())?;
    sweep(dir);
    let guard = match reader(dir) {
        Ok(file) => Some(file),
        Err(e) if contended(&e) => return Err(e),
        Err(e) => {
            crate::warn!("translation store: no lease ({e}), skipping pruning");
            None
        }
    };
    fs::create_dir_all(dir)?;
    let Some(guard) = guard else { return Ok(false) };
    ACTIVE.set(guard).map_err(|_| io::Error::other("translation store already open"))?;
    if let Err(e) = mark(dir) {
        crate::warn!("translation store: no timestamp ({e}), skipping pruning");
        return Ok(false);
    }
    Ok(true)
}

fn mark(dir: &Path) -> io::Result<()> {
    // Mark use independently of the lock file. Probing an older, unmarked
    // directory for pruning must not make it the most recently used store.
    let mut marker = OpenOptions::new();
    marker.write(true).create(true).truncate(false);
    #[cfg(unix)]
    marker.custom_flags(libc::O_NOFOLLOW);
    marker.open(dir.join(".used"))?.set_modified(SystemTime::now())
}

// The existing background census requests a sweep on the next open.
// Avoid a second directory scan on ordinary starts. Never guess whether
// a writer is dead from its pid (namespaces) or from a file's age.
pub(super) fn request_sweep(dir: &Path) {
    let _ = File::create_new(dir.join(".sweep"));
}

pub(super) fn writer_temp(path: &Path) -> bool {
    if path.extension().is_none_or(|e| e != "tmp") {
        return false;
    }
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
    let Some((key, pid)) = stem.rsplit_once('.') else { return false };
    let mut parts = key.split('-');
    let hex = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    pid.parse::<u32>().is_ok() && parts.next().is_some_and(hex) && parts.next().is_some_and(hex)
        && parts.all(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric()))
}

fn sweep(dir: &Path) {
    let hint = dir.join(".sweep");
    if !hint.is_file() {
        return;
    }
    let Ok(_guard) = lease(dir, true) else { return };
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if writer_temp(&path) && entry.file_type().is_ok_and(|ty| ty.is_file()) {
            let _ = fs::remove_file(path);
        }
    }
    let _ = fs::remove_file(hint);
}

fn last_use(dir: &Path) -> io::Result<SystemTime> {
    match fs::symlink_metadata(dir.join(".used")) {
        Ok(m) if m.is_file() => m.modified(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => fs::metadata(dir)?.modified(),
        _ => Err(io::Error::other("invalid translation timestamp")),
    }
}

pub(super) fn prune(current: &Path) -> usize {
    let Ok(entries) = fs::read_dir(current.parent().unwrap()) else { return 0 };
    let mut older = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path == current || !entry.file_type().is_ok_and(|ty| ty.is_dir()) {
            continue;
        }
        let name = entry.file_name();
        if !name.to_str().is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit())) {
            continue;
        }
        if let Ok(when) = last_use(&path) {
            older.push((when, path));
        }
    }
    older.sort_unstable_by(|a, b| b.cmp(a));
    let mut removed = 0;
    for (when, path) in older.into_iter().skip(2) {
        let Ok(_guard) = lease(&path, true) else { continue };
        // A reader may have started and finished since the scan.
        if last_use(&path).is_ok_and(|t| t == when) && fs::remove_dir_all(path).is_ok() {
            removed += 1;
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_writes_wait_for_exclusive_access() {
        let root = std::env::temp_dir().join(format!("prism5-sweep-{}-{}", std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()));
        let dir = root.join("0000000000000001");
        fs::create_dir_all(&dir).unwrap();
        let tmp = dir.join("0000000000000001-0000000000000002-i64.123.tmp");
        let unrelated = dir.join("notes.tmp");
        File::create(&tmp).unwrap();
        File::create(&unrelated).unwrap();
        let active = reader(&dir).unwrap();
        request_sweep(&dir);
        sweep(&dir);
        assert!(tmp.exists());
        drop(active);
        sweep(&dir);
        assert!(!tmp.exists() && unrelated.exists() && !dir.join(".sweep").exists());
        // A lease that cannot be opened must not disable ordinary store access.
        fs::remove_file(dir.with_extension("lease")).unwrap();
        fs::create_dir(dir.with_extension("lease")).unwrap();
        assert!(!enter(&dir).unwrap());
        fs::write(dir.join("test.tr"), b"ok").unwrap();
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn keep_last_three_and_never_prune_an_active_store() {
        const CHILD: &str = "PRISM5_TEST_PRUNE_CURRENT";
        if let Some(path) = std::env::var_os(CHILD) {
            assert_eq!(prune(Path::new(&path)), 1);
            return;
        }
        let root = std::env::temp_dir().join(format!("prism5-generations-{}-{}", std::process::id(),
            SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&root).unwrap();
        let [current, latest, previous, active, stale] = [1, 9, 2, 8, 5].map(|n| root.join(format!("{n:016x}")));
        for (i, dir) in [&active, &previous, &latest, &current].into_iter().enumerate() {
            fs::create_dir(dir).unwrap();
            let time = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000 + 60 * i as u64);
            File::create(dir.join(".used")).unwrap().set_modified(time).unwrap();
        }
        fs::create_dir(&stale).unwrap();
        File::create(stale.join(".used")).unwrap().set_modified(SystemTime::UNIX_EPOCH).unwrap();
        fs::create_dir(root.join("unrelated")).unwrap();
        let reader = lease(&active, false).unwrap();
        let other = lease(&active, false).unwrap();
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("keep_last_three_and_never_prune_an_active_store").env(CHILD, &current).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
        assert!(!stale.exists() && active.exists());
        drop(reader);
        assert_eq!(prune(&current), 0);
        drop(other);
        assert_eq!(prune(&current), 1);
        assert!(!active.exists());
        assert!(current.exists() && previous.exists() && latest.exists() && root.join("unrelated").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
