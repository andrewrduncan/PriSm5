//! Moves the folder of prepared shaders, logs and the game's working folders (the cache folder) to
//! another drive or folder (issues #41 and #19, a full C: drive). Windows' installed layout only:
//! a portable copy keeps its files beside it, and the other systems keep theirs in XDG's folders.
//!
//! Within one drive the folder is renamed. To another drive its files are copied, each checked by
//! its size, and only then does the settings folder's `cache-folder.txt` name the new folder
//! (removed when the default is chosen again), and the old folder goes. A failed or stopped copy
//! removes what it made and leaves the files where they were. A chosen folder that already holds
//! PriSm5's files can be used as it is (Windows reinstalled, a drive moved by hand).
//!
//! The folder in use is handed to the programs PriSm5 starts (`hand_over`: `DSPORT_CACHE`), one
//! answer for all of them. A recorded folder that is not there (a drive unplugged or renamed) is
//! said at the start (`problem`), never replaced in silence: the player waits for it or takes the
//! default from then on (`use_default`).

use dsconfig::paths::{self, Layout, Paths};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Room left on the new drive beyond the files (logs grow while the game runs).
pub const MARGIN: u64 = 512 << 20;
/// What prepared shaders can grow to.
pub const STORE_MAX: u64 = 5 << 30;

/// Whether the folder can be moved in this layout on this system.
pub fn offered(p: &Paths) -> bool {
    cfg!(windows) && p.layout == Layout::Installed
}

/// The cache folder handed to a program PriSm5 starts (`DSPORT_CACHE`), as `p` resolved it:
/// Windows' installed layout only (elsewhere the program finds the same folder itself).
pub fn hand_over(cmd: &mut std::process::Command, p: &Paths) {
    if offered(p) {
        cmd.env(paths::CACHE_ENV, &p.cache);
    }
}

/// Why the recorded folder cannot be used now (at the start: shown, with Try again and Use the
/// default folder), if it cannot.
pub fn problem(p: &Paths) -> Option<String> {
    if !offered(p) {
        return None;
    }
    p.cache_problem()
}

/// The default folder from now on (the record removed): the folders as they then are.
pub fn use_default(p: &Paths) -> Result<Paths, String> {
    paths::clear_cache_pointer(&p.user).map_err(|e| format!("Could not change {}: {e}", p.user.join(paths::CACHE_POINTER).display()))?;
    Ok(Paths::current())
}

/// Whether the folder in use is not the default one.
pub fn moved(p: &Paths) -> bool {
    offered(p) && norm(&p.cache) != norm(&Paths::default_cache())
}

/// The folder PriSm5's files go to for a picked folder, and the folder the record names: a
/// picked folder named PriSm5 is taken as that folder itself (not a PriSm5 folder in it).
pub fn target(picked: &Path) -> (PathBuf, PathBuf) {
    match (picked.file_name(), picked.parent()) {
        (Some(n), Some(parent)) if n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER) => (parent.to_path_buf(), picked.to_path_buf()),
        _ => (picked.to_path_buf(), picked.join(paths::APP_FOLDER)),
    }
}

/// `p` spelled one way for comparisons: its nearest existing folder resolved (drive letters,
/// links, `..`), the rest appended, no trailing separator; lower case on Windows.
fn norm(p: &Path) -> String {
    let sep = std::path::MAIN_SEPARATOR;
    let spell = |s: String| {
        let s = if cfg!(windows) { s.to_lowercase() } else { s };
        let t = s.trim_end_matches(sep);
        if t.is_empty() { s } else { t.to_string() }
    };
    let mut base = p.to_path_buf();
    let mut rest = Vec::new();
    loop {
        if let Ok(mut c) = std::fs::canonicalize(&base) {
            for r in rest.iter().rev() {
                c.push(r);
            }
            return spell(c.to_string_lossy().into_owned());
        }
        match (base.file_name().map(|n| n.to_os_string()), base.parent()) {
            (Some(n), Some(parent)) => {
                rest.push(n);
                base = parent.to_path_buf();
            }
            _ => return spell(p.to_string_lossy().into_owned()),
        }
    }
}

/// Whether `a` is `b` or inside it.
pub(crate) fn inside(a: &Path, b: &Path) -> bool {
    let (a, b) = (norm(a), norm(b));
    a == b || a.strip_prefix(&b).is_some_and(|r| r.starts_with(std::path::MAIN_SEPARATOR))
}

/// Why PriSm5's files cannot go to `to` (from `from`), if they cannot.
/// `games`: the games folder, the games installed as apps and the per-game saves folder.
pub fn refuse(from: &Path, to: &Path, games: &[PathBuf], user: &Path) -> Option<String> {
    if norm(to) == norm(from) {
        return Some(format!("Prepared shaders and logs are already kept in {}.", from.display()));
    }
    if inside(to, from) || inside(from, to) {
        return Some(format!("{} and the current folder {} lie inside one another. Choose another folder.", to.display(), from.display()));
    }
    if inside(to, user) || inside(user, to) {
        return Some(format!("{} is the settings folder or lies around it. Choose another folder.", to.display()));
    }
    for g in games {
        if inside(to, g) {
            return Some(format!("{} is inside {}, where your games or their saves are. Choose a folder outside it.", to.display(), g.display()));
        }
        if inside(g, from) {
            return Some(format!("Your games or their saves in {} are inside {}, so that folder cannot be moved.", g.display(), from.display()));
        }
    }
    None
}

/// Whether `p` is a folder with something in it.
fn non_empty(p: &Path) -> bool {
    std::fs::read_dir(p).is_ok_and(|mut r| r.next().is_some())
}

/// Whether `p` holds PriSm5's files (its prepared shaders, logs or working folders).
fn is_prism5(p: &Path) -> bool {
    ["shaders", "logs", "runtime"].iter().any(|d| p.join(d).is_dir())
}

/// The bytes of the files in `p` (a folder's; a file's own).
pub fn tree_size(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else { return std::fs::metadata(p).map_or(0, |m| m.len()) };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => tree_size(&e.path()),
            Ok(_) => e.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

/// What a picked folder would do.
#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    /// It already holds PriSm5's files: used as it is (the files in `from` stay where they are).
    UseAsIs { from: PathBuf, chosen: PathBuf, to: PathBuf },
    /// The files (`total` bytes) moved there; `free`: the bytes free on that drive, when known.
    Move { from: PathBuf, chosen: PathBuf, to: PathBuf, total: u64, free: Option<u64> },
}

impl Plan {
    /// The folder the files would be in.
    pub fn to(&self) -> &Path {
        match self {
            Plan::UseAsIs { to, .. } | Plan::Move { to, .. } => to,
        }
    }

    /// The question asked before it is done.
    pub fn question(&self) -> String {
        match self {
            Plan::UseAsIs { from, to, .. } => format!("{} already holds PriSm5's prepared shaders or logs. Use that folder as it is? The files in {} stay where they are.", to.display(), from.display()),
            Plan::Move { from, to, total, free, .. } => {
                let mut t = format!("Move the prepared shaders and logs ({}) from {} to {}?", crate::gb(*total), from.display(), to.display());
                if let Some(f) = free.filter(|&f| f < STORE_MAX + MARGIN) {
                    t.push_str(&format!(" That drive has {} free, and prepared shaders can take up to 5 GB.", crate::gb(f)));
                }
                t
            }
        }
    }
}

/// What picking `picked` would do with the folders of `p`, or why it cannot be done (`games` as
/// for `refuse`).
pub fn plan(p: &Paths, picked: &Path, games: &[PathBuf]) -> Result<Plan, String> {
    if !offered(p) {
        return Err("The folder for prepared shaders and logs moves only in an installed copy on Windows.".into());
    }
    if crate::launch::game_running() {
        return Err(crate::launch::GAME_RUNS.into());
    }
    let from = p.cache.clone();
    let (chosen, to) = target(picked);
    if let Some(why) = refuse(&from, &to, games, &p.user) {
        return Err(why);
    }
    if non_empty(&to) {
        if !is_prism5(&to) {
            return Err(format!("{} already holds other files. Choose another folder.", to.display()));
        }
        return Ok(Plan::UseAsIs { from, chosen, to });
    }
    let free = crate::install::free_space(&chosen);
    Ok(Plan::Move { total: tree_size(&from), from, chosen, to, free })
}

/// Copies the folder `from` into `to` (not there, or empty): every file, each checked by its
/// size, `copied` counting the bytes, `cancel` stopping before the next file. A link is refused
/// (its target would not move with it). Errors name the file.
fn copy_tree(from: &Path, to: &Path, copied: &AtomicU64, cancel: &AtomicBool) -> Result<(), String> {
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        let (src, dst) = (from.join(&rel), to.join(&rel));
        std::fs::create_dir_all(&dst).map_err(|e| format!("{}: {e}", dst.display()))?;
        for e in std::fs::read_dir(&src).map_err(|e| format!("{}: {e}", src.display()))? {
            if cancel.load(Relaxed) {
                return Err("stopped".into());
            }
            let e = e.map_err(|e| format!("{}: {e}", src.display()))?;
            let s = e.path();
            let t = e.file_type().map_err(|e| format!("{}: {e}", s.display()))?;
            if t.is_symlink() {
                return Err(format!("{} is a link, which is not moved", s.display()));
            }
            if t.is_dir() {
                stack.push(rel.join(e.file_name()));
                continue;
            }
            let d = dst.join(e.file_name());
            let n = std::fs::copy(&s, &d).map_err(|e| format!("{}: {e}", s.display()))?;
            let m = std::fs::metadata(&d).map_err(|e| format!("{}: {e}", d.display()))?.len();
            if m != n {
                return Err(format!("{}: {m} bytes written of {n}", d.display()));
            }
            copied.fetch_add(n, Relaxed);
        }
    }
    Ok(())
}

/// Records `to` as the folder (`chosen` is the folder the record names; the default folder is
/// recorded by removing the record).
fn record(user: &Path, chosen: &Path, to: &Path) -> Result<(), String> {
    let r = if norm(to) == norm(&Paths::default_cache()) { paths::clear_cache_pointer(user) } else { paths::write_cache_pointer(user, chosen) };
    r.map_err(|e| format!("{}: {e}", user.join(paths::CACHE_POINTER).display()))
}

/// Removes the old folder (only a folder named PriSm5): what could not be removed.
fn remove_old(from: &Path) -> Vec<String> {
    if !from.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER)) {
        return vec![format!("{} was left in place", from.display())];
    }
    match std::fs::remove_dir_all(from) {
        Err(e) if from.exists() => vec![format!("{}: {e}", from.display())],
        _ => Vec::new(),
    }
}

/// Within one drive: the folder renamed to `to` (an empty `to` taken out first). False when
/// that cannot be done (another drive, files in use): the copy does it then.
fn rename(from: &Path, to: &Path) -> bool {
    if !from.is_dir() {
        return false;
    }
    if to.is_dir() && !non_empty(to) {
        let _ = std::fs::remove_dir(to);
    }
    std::fs::rename(from, to).is_ok()
}

/// Where a move is (for its progress).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Copying,
    /// Copied, checked and recorded: the old folder is being removed (no longer stopped).
    Removing,
}

/// A move's outcome.
#[derive(Debug, PartialEq)]
pub struct Moved {
    pub to: PathBuf,
    /// Renamed within one drive (no copy).
    pub renamed: bool,
    /// What of the old folder could not be removed.
    pub left: Vec<String>,
}

/// Carries out `plan` with the settings folder `user`: the record changed only once the files
/// are in place. `progress(phase, copied, total)` is called as the copy goes; `cancel` stops the
/// copy before its next file (what it made is removed; the files stay where they were). "stopped"
/// is the error of a stopped move.
pub fn carry_out(plan: &Plan, user: &Path, progress: &(dyn Fn(Phase, u64, u64) + Sync), cancel: &AtomicBool) -> Result<Moved, String> {
    // (A game started since the question, from Steam or its own icon, has the files open.)
    if crate::launch::game_running() {
        return Err(crate::launch::GAME_RUNS.into());
    }
    let (from, chosen, to, total, free) = match plan {
        Plan::UseAsIs { chosen, to, .. } => {
            record(user, chosen, to)?;
            return Ok(Moved { to: to.clone(), renamed: false, left: Vec::new() });
        }
        Plan::Move { from, chosen, to, total, free } => (from, chosen, to, *total, *free),
    };
    // Within one drive: at once.
    if rename(from, to) {
        if let Err(e) = record(user, chosen, to) {
            let back = std::fs::rename(to, from).is_ok();
            return Err(format!("could not record the new folder: {e}. The prepared shaders and logs are in {}", if back { from.display() } else { to.display() }));
        }
        return Ok(Moved { to: to.clone(), renamed: true, left: Vec::new() });
    }
    if let Some(f) = free.filter(|&f| f < total + MARGIN) {
        return Err(format!("that drive has {} free, and the files need {}. Free some space there or choose another drive", crate::gb(f), crate::gb(total + MARGIN)));
    }
    // To another drive: copied, checked and recorded, then the old folder goes.
    let copied = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let r = std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Relaxed) {
                progress(Phase::Copying, copied.load(Relaxed), total);
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
        let r = copy_tree(from, to, &copied, cancel).and_then(|_| if cancel.load(Relaxed) { Err("stopped".into()) } else { record(user, chosen, to) });
        done.store(true, Relaxed);
        r
    });
    if let Err(e) = r {
        // (What it made goes: `to` was not there or empty.)
        let _ = std::fs::remove_dir_all(to);
        return Err(e);
    }
    progress(Phase::Removing, total, total);
    Ok(Moved { to: to.clone(), renamed: false, left: remove_old(from) })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("setup-core-cachemove-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn targets_and_refusals() {
        #[cfg(windows)]
        {
            assert_eq!(target(Path::new("E:\\Games")), (PathBuf::from("E:\\Games"), PathBuf::from("E:\\Games\\PriSm5")));
            assert_eq!(target(Path::new("E:\\prism5")), (PathBuf::from("E:\\"), PathBuf::from("E:\\prism5")));
            assert_eq!(target(Path::new("E:\\")), (PathBuf::from("E:\\"), PathBuf::from("E:\\PriSm5")));
        }
        assert_eq!(target(Path::new("/mnt/games")), (PathBuf::from("/mnt/games"), PathBuf::from("/mnt/games/PriSm5")));
        assert_eq!(target(Path::new("/mnt/prism5")), (PathBuf::from("/mnt"), PathBuf::from("/mnt/prism5")));
        let d = tmp("refuse");
        let from = d.join("Local").join("PriSm5");
        let user = d.join("Roaming").join("PriSm5");
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        let game = d.join("Game");
        std::fs::create_dir_all(&game).unwrap();
        // (One spelling: case on Windows, a trailing separator, `..`.)
        #[cfg(windows)]
        assert!(refuse(&from, &d.join("LOCAL").join("prism5\\"), &[], &user).is_some());
        assert!(refuse(&from, &d.join("Game").join("..").join("Local").join("PriSm5"), &[], &user).is_some());
        assert!(refuse(&from, &from.join("PriSm5"), &[], &user).is_some());
        assert!(refuse(&from, &d.join("Roaming").join("PriSm5"), &[], &user).is_some());
        assert!(refuse(&from, &game.join("PriSm5"), std::slice::from_ref(&game), &user).is_some());
        assert!(refuse(&from, &d.join("Other").join("PriSm5"), std::slice::from_ref(&game), &user).is_none());
        assert!(inside(&d.join("a").join("b"), &d.join("a")));
        #[cfg(windows)]
        assert!(inside(&d.join("a").join("b"), &d.join("A")));
        assert!(!inside(&d.join("ab"), &d.join("a")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn copies_every_file_and_stops() {
        let d = tmp("copy");
        let from = d.join("from");
        for (f, n) in [("a.txt", 10usize), ("logs/20261201-1/prism5.log", 5000), ("shaders/pipelines/x.bin", 70_000), ("empty/.keep", 0)] {
            let p = from.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![7u8; n]).unwrap();
        }
        std::fs::create_dir_all(from.join("bare")).unwrap();
        let to = d.join("to").join("PriSm5");
        let copied = AtomicU64::new(0);
        copy_tree(&from, &to, &copied, &AtomicBool::new(false)).unwrap();
        assert_eq!(copied.load(Relaxed), 75_010);
        assert_eq!(tree_size(&to), tree_size(&from));
        assert!(to.join("bare").is_dir() && to.join("empty").join(".keep").is_file());
        assert_eq!(std::fs::read(to.join("shaders/pipelines/x.bin")).unwrap(), vec![7u8; 70_000]);
        assert!(is_prism5(&to) && !is_prism5(&from.join("logs")));
        let stopped = d.join("stopped");
        assert_eq!(copy_tree(&from, &stopped, &AtomicU64::new(0), &AtomicBool::new(true)), Err("stopped".into()));
        assert_eq!(remove_old(&d.join("from")), vec![format!("{} was left in place", d.join("from").display())]);
        assert!(remove_old(&to).is_empty() && !to.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The whole move within one drive (a rename) and a plan's use-as-is, with a settings folder
    /// of the test's own: the record names the chosen folder.
    #[test]
    fn carries_out_a_rename_and_records_it() {
        let d = tmp("carry");
        let from = d.join("Local").join("PriSm5");
        let user = d.join("Roaming").join("PriSm5");
        std::fs::create_dir_all(from.join("shaders")).unwrap();
        std::fs::write(from.join("shaders").join("x.bin"), b"abc").unwrap();
        std::fs::create_dir_all(&user).unwrap();
        // (A picked folder is there: the folder picker chose it.)
        std::fs::create_dir_all(d.join("Other")).unwrap();
        let (chosen, to) = target(&d.join("Other"));
        let plan = Plan::Move { from: from.clone(), chosen: chosen.clone(), to: to.clone(), total: 3, free: None };
        assert!(plan.question().contains("Move the prepared shaders"));
        let m = carry_out(&plan, &user, &|_, _, _| {}, &AtomicBool::new(false)).unwrap();
        assert!(m.renamed && m.left.is_empty() && !from.exists());
        assert_eq!(std::fs::read(to.join("shaders").join("x.bin")).unwrap(), b"abc");
        assert_eq!(paths::read_cache_pointer(&user).unwrap(), Some(to.clone()));
        // A folder holding PriSm5's files already: used as it is.
        let back = Plan::UseAsIs { from: to.clone(), chosen: d.join("Local"), to: from.clone() };
        std::fs::create_dir_all(from.join("logs")).unwrap();
        carry_out(&back, &user, &|_, _, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(paths::read_cache_pointer(&user).unwrap(), Some(from.clone()));
        let _ = std::fs::remove_dir_all(&d);
    }
}
