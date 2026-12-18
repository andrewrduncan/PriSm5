//! One PriSm5 OS at a time. The first one listens on a port of this machine's own (127.0.0.1, a
//! port the system picks) and writes it to `prism5-os.port` in PriSm5's cache folder. A second
//! start asks the first to come to the front and ends; when no running copy answers (the file is
//! left from a copy that crashed, or names a port another program took since), it becomes the one.
//!
//! The question and the answer are fixed lines (`ASK`, `ANSWER`), so only a running PriSm5 OS is
//! taken for one. Anyone on this machine may ask; all a question can do is bring the window up.

use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const ASK: &str = "prism5-os: come to the front";
const ANSWER: &str = "prism5-os: here";

/// The file naming the running copy's port.
pub fn port_file(cache: &Path) -> PathBuf {
    cache.join("prism5-os.port")
}

/// What this start is.
pub enum Claim {
    /// The running copy: it listens for later starts.
    First(TcpListener),
    /// Another copy is running and was asked to come to the front.
    Running,
}

/// Asks the copy named in `file`, if any, to come to the front; true when one answered.
fn ask(file: &Path) -> bool {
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
    if ask(file) {
        return Ok(Claim::Running);
    }
    let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| format!("no port for single-instance: {e}"))?;
    let port = l.local_addr().map_err(|e| e.to_string())?.port();
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    std::fs::write(file, format!("{port}\n")).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(Claim::First(l))
}

/// Answers later starts on a thread of its own: each sets `wanted` and calls `wake`.
pub fn listen(l: TcpListener, wanted: Arc<AtomicBool>, wake: impl Fn() + Send + 'static) {
    let _ = std::thread::Builder::new().name("single-instance".into()).spawn(move || {
        for s in l.incoming().flatten() {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let mut line = String::new();
            let Ok(mut w) = s.try_clone() else { continue };
            if BufReader::new(s).read_line(&mut line).is_ok() && line.trim_end() == ASK {
                let _ = writeln!(w, "{ANSWER}");
                wanted.store(true, Ordering::SeqCst);
                wake();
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
    fn a_second_start_finds_the_first_and_a_stale_file_is_taken_over() {
        let dir = std::env::temp_dir().join(format!("prism5-os-single-{}", std::process::id()));
        let file = port_file(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        let Ok(Claim::First(l)) = claim(&file) else { panic!("the first start runs") };
        let port = l.local_addr().unwrap().port();
        let wanted = Arc::new(AtomicBool::new(false));
        listen(l, wanted.clone(), || {});
        assert!(matches!(claim(&file), Ok(Claim::Running)), "the second start finds the first");
        assert!(wanted.load(Ordering::SeqCst), "and asked it to come to the front");
        // A file naming a port nobody answers on (a crashed copy's): this start runs.
        let dead = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let dead_port = dead.local_addr().unwrap().port();
        drop(dead);
        std::fs::write(&file, format!("{dead_port}\n")).unwrap();
        let Ok(Claim::First(l2)) = claim(&file) else { panic!("a stale file is taken over") };
        assert_ne!(l2.local_addr().unwrap().port(), port);
        release(&file, port);
        assert!(file.exists(), "release keeps a file naming another copy");
        release(&file, l2.local_addr().unwrap().port());
        assert!(!file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
