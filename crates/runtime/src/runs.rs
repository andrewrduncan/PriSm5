//! The run directories (`<logs>/<time>-<pid>`, one per session: its log, crash notes, and on
//! Linux and macOS its screenshots): how many are kept and how much their screenshots may take.

use std::path::{Path, PathBuf};

/// The run directories under `runs` (named by their time; other folders, like the quick checks'
/// `checks`, are not runs), oldest first.
fn dated(runs: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(runs) else { return Vec::new() };
    let is_run = |p: &Path| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && is_run(p)).collect();
    dirs.sort();
    dirs
}

/// Keeps the newest `keep` run directories without a KEEP marker (`DS_KEEP_RUNS=<n>` sets the
/// number); those with one are never removed and take no place among them (until 2026-11-05 they
/// did, and with ~170 marked the unmarked ones lasted ~30 boots). A run marks itself when its
/// GPU device is lost or it crashes (`keep_run`).
pub fn prune(runs: &Path, keep: usize) {
    let keep = std::env::var("DS_KEEP_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(keep);
    let dirs: Vec<PathBuf> = dated(runs).into_iter().filter(|p| !p.join("KEEP").exists()).collect();
    for d in dirs.iter().take(dirs.len().saturating_sub(keep)) {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The interval screenshots (`elapsed-*.png`) of all runs take at most `budget` bytes: the
/// oldest go first (logs and other screenshots are kept). At 4K a shot is ~18 MB and one is taken
/// every 5 s: with no bound, 123 GB of them filled a Mac's disk in three days of testing
/// (2026-12-10).
pub fn prune_shots(runs: &Path, budget: u64) {
    let mut shots: Vec<(PathBuf, u64)> = Vec::new();
    for d in dated(runs) {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut these: Vec<(PathBuf, u64)> = rd
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(is_interval_shot))
            .map(|e| (e.path(), e.metadata().map_or(0, |m| m.len())))
            .collect();
        these.sort();
        shots.extend(these);
    }
    let mut total: u64 = shots.iter().map(|s| s.1).sum();
    for (p, size) in shots {
        if total <= budget {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= size;
        }
    }
}

/// The seconds between two interval screenshots, or none: they are taken only where they are asked
/// for, with `DS_LINUX_INTERVAL_SHOTS=1` (every 5 s) or `DS_LINUX_SHOT_SECONDS=<n>`; `=0` of the first
/// keeps them off whatever the second says. They were on by default until 2026-12-25: each is a 4K
/// picture read back, packed and written, and in play the thread that does it used 40 to 100 % of a core.
pub fn interval_seconds(shots: Option<&str>, seconds: Option<&str>) -> Option<u64> {
    if shots == Some("0") {
        return None;
    }
    let every = seconds.and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0);
    every.or(shots.filter(|v| !v.is_empty()).map(|_| 5))
}

/// Whether `name` is an interval screenshot's file name (`elapsed-0315s.png`).
pub fn is_interval_shot(name: &str) -> bool {
    name.strip_prefix("elapsed-").and_then(|n| n.strip_suffix("s.png")).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The interval shots of all runs at most (`DS_SHOTS_MIB` sets it in MiB).
pub fn shot_budget() -> u64 {
    std::env::var("DS_SHOTS_MIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(4 << 30, |m| m << 20)
}

/// How many of a run's own interval shots are kept (the newest; 60: five minutes at the default
/// interval), so one long session stays bounded too.
pub const SHOTS_PER_RUN: u64 = 60;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_shots_are_taken_only_where_asked_for() {
        assert_eq!(interval_seconds(None, None), None);
        assert_eq!(interval_seconds(Some("1"), None), Some(5));
        assert_eq!(interval_seconds(None, Some("2")), Some(2));
        assert_eq!(interval_seconds(Some("1"), Some("30")), Some(30));
        assert_eq!(interval_seconds(Some("0"), Some("2")), None);
        assert_eq!(interval_seconds(Some("1"), Some("0")), Some(5));
        assert_eq!(interval_seconds(Some(""), Some("no")), None);
    }

    #[test]
    fn interval_shot_names() {
        assert!(is_interval_shot("elapsed-0315s.png"));
        assert!(!is_interval_shot("elapsed-s.png") && !is_interval_shot("elapsed-x1s.png"));
        assert!(!is_interval_shot("b1_2.png") && !is_interval_shot("elapsed-0315s.png.tmp"));
    }

    #[test]
    fn oldest_shots_go_first_and_runs_are_pruned() {
        let root = std::env::temp_dir().join(format!("rx-runs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (run, n) in [("20261201-000000-1", 3), ("20261202-000000-2", 3), ("20261203-000000-3", 3)] {
            let d = root.join(run);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("prism5.log"), b"log").unwrap();
            for i in 0..n {
                std::fs::write(d.join(format!("elapsed-{:04}s.png", i * 5)), vec![0u8; 100]).unwrap();
            }
        }
        std::fs::create_dir_all(root.join("checks")).unwrap();
        prune_shots(&root, 450);
        let left = |run: &str| std::fs::read_dir(root.join(run)).unwrap().flatten().filter(|e| is_interval_shot(e.file_name().to_str().unwrap())).count();
        assert_eq!((left("20261201-000000-1"), left("20261202-000000-2"), left("20261203-000000-3")), (0, 1, 3));
        assert!(root.join("20261201-000000-1/prism5.log").exists(), "logs kept");
        std::fs::write(root.join("20261202-000000-2/KEEP"), b"crash").unwrap();
        prune(&root, 1);
        assert!(!root.join("20261201-000000-1").exists() && root.join("20261202-000000-2").exists() && root.join("20261203-000000-3").exists());
        assert!(root.join("checks").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
