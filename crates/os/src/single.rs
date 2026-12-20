//! One PriSm5 OS at a time. The first one listens on a port of this machine's own (127.0.0.1, a
//! port the system picks) and writes it to `prism5-os.port` in PriSm5's settings folder. A second
//! start asks the first to come to the front and ends; when no running copy answers (the file is
//! left from a copy that crashed, or names a port another program took since), it becomes the one.
//!
//! The question and the answer are fixed lines (`ASK`, `ANSWER`), so only a running PriSm5 OS is
//! taken for one. Anyone on this machine may ask; all a question can do is bring the window up.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const ASK: &str = "prism5-os: come to the front";
const ANSWER: &str = "prism5-os: here";

/// The file naming the running copy's port.
pub fn port_file(user: &Path) -> PathBuf {
    user.join("prism5-os.port")
}

/// What this start is.
pub enum Claim {
    /// The running copy: it listens for later starts.
    First(TcpListener, File),
    /// Another copy is running and was asked to come to the front.
    Running,
    /// The first copy owns the lock but did not answer yet.
    Busy,
}

/// Asks the copy named in `file`, if any, to come to the front; true when one answered.
pub fn ask(file: &Path) -> bool {
    let Some(port) = std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse::<u16>().ok()) else { return false };
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else { return false };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    if writeln!(s, "{ASK}").is_err() {
        return false;
    }
    let mut line = String::new();
    BufReader::new(s).read_line(&mut line).is_ok() && line.trim_end() == ANSWER
}

/// This start's place: the running copy brought forward, or this one made the running copy
/// (its port written to `file`). An error (no port, the file not written) lets this one run on
/// its own, as before.
pub fn claim(file: &Path) -> Result<Claim, String> {
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    // Keep this file in place: removing a locked file lets another process lock its replacement.
    let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(file.with_extension("lock")).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match lock.try_lock() {
            Ok(()) => break,
            Err(TryLockError::WouldBlock) => {
                if ask(file) {
                    return Ok(Claim::Running);
                }
                if Instant::now() >= deadline {
                    return Ok(Claim::Busy);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(TryLockError::Error(e)) => return Err(e.to_string()),
        }
    }
    // An older version may still be listening without the lock.
    if ask(file) {
        return Ok(Claim::Running);
    }
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| format!("no port for single-instance: {e}"))?;
    let port = l.local_addr().map_err(|e| e.to_string())?.port();
    std::fs::write(file, format!("{port}\n")).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(Claim::First(l, lock))
}

/// Answers later starts on a thread of its own: each sets `wanted` and calls `wake`.
pub fn listen(l: TcpListener, wanted: Arc<AtomicBool>, wake: impl Fn() + Send + 'static) {
    let _ = std::thread::Builder::new().name("single-instance".into()).spawn(move || {
        for s in l.incoming().flatten() {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut line = String::new();
            let Ok(mut w) = s.try_clone() else { continue };
            if BufReader::new(s).read_line(&mut line).is_ok() && line.trim_end() == ASK {
                wanted.store(true, Ordering::SeqCst);
                wake();
                let _ = writeln!(w, "{ANSWER}");
            }
        }
    });
}

/// At the end: the port file removed when it still names this copy's port.
pub fn release(file: &Path, port: u16) {
    if std::fs::read_to_string(file).ok().and_then(|s| s.trim().parse::<u16>().ok()) == Some(port) {
        let _ = std::fs::remove_file(file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_starts_claim_only_one_listener() {
        let dir = std::env::temp_dir().join(format!("prism5-os-race-{}", std::process::id()));
        let file = port_file(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let start = || {
            let (file, barrier) = (file.clone(), barrier.clone());
            std::thread::spawn(move || {
                barrier.wait();
                match claim(&file).unwrap() {
                    Claim::First(listener, lock) => {
                        listen(listener, Arc::new(AtomicBool::new(false)), || {});
                        Some(lock)
                    }
                    Claim::Running => None,
                    Claim::Busy => panic!("the first listener did not answer"),
                }
            })
        };
        let (a, b) = (start(), start());
        let (a, b) = (a.join().unwrap(), b.join().unwrap());
        assert_ne!(a.is_some(), b.is_some());
        drop((a, b));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_second_start_finds_the_first_and_a_stale_file_is_taken_over() {
        let dir = std::env::temp_dir().join(format!("prism5-os-single-{}", std::process::id()));
        let file = port_file(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(Claim::First(l, lock)) = claim(&file) else { panic!("the first start runs") };
        let port = l.local_addr().unwrap().port();
        let wanted = Arc::new(AtomicBool::new(false));
        let second_file = file.clone();
        let second = std::thread::spawn(move || claim(&second_file));
        // Let the second start arrive while the first is still initializing its window.
        std::thread::sleep(Duration::from_millis(100));
        listen(l, wanted.clone(), || {});
        assert!(matches!(second.join().unwrap(), Ok(Claim::Running)), "the second start finds the first");
        assert!(wanted.load(Ordering::SeqCst), "and asked it to come to the front");
        // A file naming a port nobody answers on (a crashed copy's): this start runs.
        drop(lock);
        let dead = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let dead_port = dead.local_addr().unwrap().port();
        drop(dead);
        std::fs::write(&file, format!("{dead_port}\n")).unwrap();
        let Ok(Claim::First(l2, _lock2)) = claim(&file) else { panic!("a stale file is taken over") };
        assert_ne!(l2.local_addr().unwrap().port(), port);
        release(&file, port);
        assert!(file.exists(), "release keeps a file naming another copy");
        release(&file, l2.local_addr().unwrap().port());
        assert!(!file.exists());
        drop(_lock2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
