//! The game's logs: one folder per session in `Paths::logs`, named by its time.

use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};

/// The newest session's folder (the launcher's quick checks log in `checks`, `Paths::check_logs`,
/// whose name is not a time).
pub fn newest(paths: &Paths) -> Option<PathBuf> {
    let dated = |p: &PathBuf| p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
    let mut v: Vec<PathBuf> = std::fs::read_dir(paths.logs()).ok()?.flatten().map(|e| e.path()).filter(dated).collect();
    v.sort();
    v.pop()
}

/// The last error lines of a session's log, the time stamps left out (at most 5, 300 characters
/// each).
pub fn last_errors(dir: &Path) -> Vec<String> {
    let Ok(b) = std::fs::read(dir.join("dsport.log")) else { return Vec::new() };
    let t = String::from_utf8_lossy(&b);
    let errs: Vec<String> = t.lines().filter_map(|l| l.split_once("] E: ").map(|(_, m)| m.chars().take(300).collect())).collect();
    errs[errs.len().saturating_sub(5)..].to_vec()
}
