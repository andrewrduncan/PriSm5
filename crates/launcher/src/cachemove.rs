//! Moves the folder of prepared shaders, logs and the game's working folders to another drive or
//! folder (issues #41 and #19, a full C: drive): the Shaders page's "Move to another folder...".
//! Within one drive the folder is renamed. To another drive its files are copied on a thread of
//! their own, each checked by its size, and only then does the settings folder's
//! `cache-folder.txt` name the new folder (removed when the default is chosen again), the
//! processes the launcher starts are handed it (`DSPORT_CACHE`) and the old folder goes. A failed
//! or stopped copy removes what it made and leaves the files where they were. A chosen folder
//! that already holds Regaliant's files can be used as it is (Windows reinstalled, a drive moved
//! by hand). Only the installed layout: a portable copy keeps its files beside it.

use crate::{App, TITLE, sys, ui};
use dsconfig::paths::{self, Layout, Paths};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::thread::JoinHandle;
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

/// The Shaders page's button.
pub const ID_MOVE: i32 = 205;
/// The move's progress, every 250 ms while it runs.
pub const TIMER: usize = 31;
/// Room left on the new drive beyond the files (logs grow while the game runs).
const MARGIN: u64 = 512 << 20;
/// What prepared shaders can grow to (the Shaders page says so).
const STORE_MAX: u64 = 5 << 30;

/// A move under way.
pub struct Job {
    from: PathBuf,
    to: PathBuf,
    total: u64,
    copied: Arc<AtomicU64>,
    cancel: Arc<AtomicBool>,
    /// The copy and the new folder's record, then (`removing`) the old folder's removal: the
    /// lines of what could not be removed.
    thread: Option<JoinHandle<Result<Vec<String>, String>>>,
    removing: bool,
}

/// Whether a move runs (Play, the preparation, the game folder's choice, updates and Uninstall
/// wait for it).
pub fn moving(app: &App) -> bool {
    app.cachemove.is_some()
}

/// The folder the processes the launcher starts use (they inherit its environment): one answer
/// for all of them, also when the record changes while they run.
pub fn hand_over(dir: &Path) {
    // SAFETY: Windows guards the process's environment block with its own lock (the std
    // functions call SetEnvironmentVariableW and GetEnvironmentVariableW and take std's lock as
    // well), and nothing in the launcher reads the environment through the C runtime.
    unsafe { std::env::set_var(paths::CACHE_ENV, dir) };
}

/// At the launcher's start (installed layout): a chosen folder that is not there (a drive
/// unplugged or renamed) or a record that names none is said, with Retry once it is back or
/// Cancel for the default folder from now on, then the folder is handed over (`hand_over`).
/// `ask` false (layout shots): no question, the default stands in.
pub fn startup(mut p: Paths, ask: bool) -> Paths {
    if p.layout != Layout::Installed {
        return p;
    }
    while let Some(why) = p.cache_problem() {
        let text = format!(
            "{why}\n\nPress Retry once it is back, or Cancel to keep prepared shaders and logs in {} from now on.",
            Paths::default_cache().display()
        );
        if ask && unsafe { ui::message(std::ptr::null_mut(), &text, TITLE, MB_ICONWARNING | MB_RETRYCANCEL) } == IDRETRY {
            p = Paths::current();
            continue;
        }
        if ask {
            if let Err(e) = paths::clear_cache_pointer(&p.user) {
                unsafe { ui::message(std::ptr::null_mut(), &format!("Could not change {}: {e}", p.user.join(paths::CACHE_POINTER).display()), TITLE, MB_ICONERROR | MB_OK) };
            }
        }
        // (`Paths::installed` takes the default for a named folder that is not there.)
        p = Paths::current();
        break;
    }
    if ask {
        hand_over(&p.cache);
    }
    p
}

/// Why the folder cannot be moved now, if it cannot.
fn busy(app: &App) -> Option<&'static str> {
    let own = sys::job_processes();
    if app.running.is_some() || sys::processes_in(&app.paths.exe_dir).iter().any(|(pid, n)| n.eq_ignore_ascii_case(paths::GAME_EXE) && !own.contains(pid)) {
        return Some("Close the game first.");
    }
    if crate::shaders::running(app) {
        return Some("The shaders are being prepared. Stop preparing them first.");
    }
    if crate::shaders::checking(app) {
        return Some("The launcher is still checking the game. Try again in a minute.");
    }
    if crate::game::compressing(app) {
        return Some("The game folder is being compressed. Wait until it is done.");
    }
    if crate::update::downloading(app) {
        return Some("An update is being downloaded. Wait until it is done.");
    }
    None
}

/// The folder Regaliant's files go to for a picked folder, and the folder the record names: a
/// picked folder named Regaliant is taken as that folder itself (not a Regaliant folder in it).
fn target(picked: &Path) -> (PathBuf, PathBuf) {
    match (picked.file_name(), picked.parent()) {
        (Some(n), Some(parent)) if n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER) => (parent.to_path_buf(), picked.to_path_buf()),
        _ => (picked.to_path_buf(), picked.join(paths::APP_FOLDER)),
    }
}

/// `p` spelled one way for comparisons: its nearest existing folder resolved (drive letters,
/// links, `..`), the rest appended, lower case, no trailing separator.
fn norm(p: &Path) -> String {
    let mut base = p.to_path_buf();
    let mut rest = Vec::new();
    loop {
        if let Ok(mut c) = std::fs::canonicalize(&base) {
            for r in rest.iter().rev() {
                c.push(r);
            }
            return c.to_string_lossy().to_lowercase().trim_end_matches('\\').to_string();
        }
        match (base.file_name().map(|n| n.to_os_string()), base.parent()) {
            (Some(n), Some(parent)) => {
                rest.push(n);
                base = parent.to_path_buf();
            }
            _ => return p.to_string_lossy().to_lowercase().trim_end_matches('\\').to_string(),
        }
    }
}

/// Whether `a` is `b` or inside it.
fn inside(a: &Path, b: &Path) -> bool {
    let (a, b) = (norm(a), norm(b));
    a == b || a.strip_prefix(&b).is_some_and(|r| r.starts_with('\\'))
}

/// Why Regaliant's files cannot go to `to` (from `from`), if they cannot.
fn refuse(from: &Path, to: &Path, game: Option<&Path>, user: &Path) -> Option<String> {
    if norm(to) == norm(from) {
        return Some(format!("Prepared shaders and logs are already kept in {}.", from.display()));
    }
    if inside(to, from) || inside(from, to) {
        return Some(format!("{} and the current folder {} lie inside one another. Choose another folder.", to.display(), from.display()));
    }
    if inside(to, user) || inside(user, to) {
        return Some(format!("{} is the settings folder or lies around it. Choose another folder.", to.display()));
    }
    if let Some(g) = game {
        if inside(to, g) {
            return Some(format!("{} is inside the game folder. Choose a folder outside it.", to.display()));
        }
        if inside(g, from) {
            return Some(format!("The game folder is inside {}, so that folder cannot be moved.", from.display()));
        }
    }
    None
}

/// Whether `p` is a folder with something in it.
fn non_empty(p: &Path) -> bool {
    std::fs::read_dir(p).is_ok_and(|mut r| r.next().is_some())
}

/// Whether `p` holds Regaliant's files (its prepared shaders, logs or working folders).
fn is_regaliant(p: &Path) -> bool {
    ["shaders", "logs", "runtime"].iter().any(|d| p.join(d).is_dir())
}

/// The bytes of the files in `p`.
fn tree_size(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else { return 0 };
    rd.flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => tree_size(&e.path()),
            Ok(_) => e.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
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

/// Removes the old folder (only a folder named Regaliant): what could not be removed.
fn remove_old(from: &Path) -> Vec<String> {
    if !from.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(paths::APP_FOLDER)) {
        return vec![format!("{} was left in place", from.display())];
    }
    match std::fs::remove_dir_all(from) {
        Err(e) if from.exists() => vec![format!("{}: {e}", from.display())],
        _ => Vec::new(),
    }
}

/// The launcher's folders after a change of the record.
fn switched(app: &mut App, to: &Path) {
    hand_over(to);
    app.paths = Paths::current();
    crate::shaders::show_folder(app);
}

/// The move's whole sequence without a window (`--test-move-cache <folder>`, a test of the
/// launcher's package with its own APPDATA and LOCALAPPDATA): what the button does after its
/// questions, the answers yes. The outcome as text.
pub fn test_move(picked: &Path) -> Result<String, String> {
    let p = Paths::current();
    if p.layout != Layout::Installed {
        return Err("not the installed layout".into());
    }
    let (chosen, to) = target(picked);
    if let Some(why) = refuse(&p.cache, &to, p.chosen_game().as_deref(), &p.user) {
        return Err(why);
    }
    if non_empty(&to) {
        if !is_regaliant(&to) {
            return Err(format!("{} holds other files", to.display()));
        }
        record(&p.user, &chosen, &to)?;
        return Ok(format!("used as it is: {}", to.display()));
    }
    let renamed = rename(&p.cache, &to);
    if !renamed {
        copy_tree(&p.cache, &to, &AtomicU64::new(0), &AtomicBool::new(false)).inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&to);
        })?;
    }
    if let Err(e) = record(&p.user, &chosen, &to) {
        if renamed {
            let _ = std::fs::rename(&to, &p.cache);
        } else {
            let _ = std::fs::remove_dir_all(&to);
        }
        return Err(e);
    }
    let left = if renamed { Vec::new() } else { remove_old(&p.cache) };
    Ok(format!("{} to {}{}", if renamed { "renamed" } else { "copied" }, to.display(), if left.is_empty() { String::new() } else { format!(", left: {}", left.join("; ")) }))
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

/// The Shaders page's "Move to another folder...".
pub fn start(app: &mut App) {
    if moving(app) || app.paths.layout != Layout::Installed {
        return;
    }
    let say = |hwnd: HWND, t: &str, icon: MESSAGEBOX_STYLE| unsafe { ui::message(hwnd, t, TITLE, icon | MB_OK) };
    if let Some(why) = busy(app) {
        say(app.hwnd, why, MB_ICONINFORMATION);
        return;
    }
    let Some(picked) = ui::pick_folder(app.hwnd, "Choose where to keep prepared shaders and logs") else { return };
    let from = app.paths.cache.clone();
    let (chosen, to) = target(&picked);
    if let Some(why) = refuse(&from, &to, app.paths.chosen_game().as_deref(), &app.paths.user) {
        say(app.hwnd, &why, MB_ICONWARNING);
        return;
    }
    // (A Regaliant folder with files there already: used as it is, or left alone.)
    if non_empty(&to) {
        if !is_regaliant(&to) {
            say(app.hwnd, &format!("{} already holds other files. Choose another folder.", to.display()), MB_ICONWARNING);
            return;
        }
        let t = format!("{} already holds Regaliant's prepared shaders or logs.\n\nUse that folder as it is? The files in {} stay where they are.", to.display(), from.display());
        if unsafe { ui::message(app.hwnd, &t, TITLE, MB_ICONQUESTION | MB_YESNO) } != IDYES {
            return;
        }
        match record(&app.paths.user, &chosen, &to) {
            Ok(()) => {
                switched(app, &to);
                crate::shaders::log(app, &format!("the folder for prepared shaders and logs is now {} (used as it was)", to.display()));
                app.set_status(&format!("Prepared shaders and logs are now kept in {}.", to.display()));
                crate::shaders::refresh(app);
            }
            Err(e) => {
                say(app.hwnd, &format!("Could not record the folder: {e}"), MB_ICONERROR);
            }
        }
        return;
    }
    let total = tree_size(&from);
    let free = sys::free_space(&chosen);
    let mut t = format!("Move the prepared shaders and logs ({}) from {} to {}?", sys::gb(total), from.display(), to.display());
    if let Some(f) = free.filter(|&f| f < STORE_MAX + MARGIN) {
        t.push_str(&format!("\n\nThat drive has {} free, and prepared shaders can take up to 5 GB.", sys::gb(f)));
    }
    if unsafe { ui::message(app.hwnd, &t, TITLE, MB_ICONQUESTION | MB_OKCANCEL) } != IDOK {
        return;
    }
    // Within one drive: at once.
    if rename(&from, &to) {
        if let Err(e) = record(&app.paths.user, &chosen, &to) {
            let back = std::fs::rename(&to, &from).is_ok();
            let where_ = if back { from.display().to_string() } else { to.display().to_string() };
            say(app.hwnd, &format!("Could not record the new folder: {e}\n\nThe prepared shaders and logs are in {where_}."), MB_ICONERROR);
            return;
        }
        switched(app, &to);
        crate::shaders::log(app, &format!("the folder for prepared shaders and logs moved from {} to {} (renamed)", from.display(), to.display()));
        app.set_status(&format!("Prepared shaders and logs are now kept in {}.", to.display()));
        crate::shaders::refresh(app);
        return;
    }
    if free.is_some_and(|f| f < total + MARGIN) {
        say(app.hwnd, &format!("That drive has {} free, and the files need {}. Free some space there or choose another drive.", sys::gb(free.unwrap_or(0)), sys::gb(total + MARGIN)), MB_ICONWARNING);
        return;
    }
    // To another drive: copied, checked and recorded on a thread, then the old folder goes.
    let copied = Arc::new(AtomicU64::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let (f, t2, c, x, user, ch) = (from.clone(), to.clone(), copied.clone(), cancel.clone(), app.paths.user.clone(), chosen.clone());
    let thread = std::thread::spawn(move || {
        let r = copy_tree(&f, &t2, &c, &x).and_then(|_| if x.load(Relaxed) { Err("stopped".into()) } else { record(&user, &ch, &t2) });
        if r.is_err() {
            // (What it made goes: `to` was not there or empty.)
            let _ = std::fs::remove_dir_all(&t2);
        }
        r.map(|_| Vec::new())
    });
    crate::shaders::log(app, &format!("moving the folder for prepared shaders and logs from {} to {} ({})", from.display(), to.display(), sys::gb(total)));
    app.cachemove = Some(Job { from, to, total, copied, cancel, thread: Some(thread), removing: false });
    unsafe { SetTimer(app.hwnd, TIMER, 250, None) };
    app.update_play();
    tick(app);
}

/// Stop (the Shaders page's button): the copy stops before its next file and removes what it
/// made. The old folder's removal, once begun, goes to its end.
pub fn stop(app: &mut App) {
    if let Some(job) = app.cachemove.as_ref().filter(|j| !j.removing) {
        job.cancel.store(true, Relaxed);
        app.set_status("Stopping the move...");
    }
}

/// Closing the launcher during a move: asked, then the move stopped and waited for. False when
/// the player keeps the launcher open.
pub fn end_for_close(app: &mut App) -> bool {
    let Some(job) = app.cachemove.as_mut() else { return true };
    if !job.removing {
        let t = "Prepared shaders and logs are being moved. Stop and close?\n\nThey stay where they were.";
        if unsafe { ui::message(app.hwnd, t, TITLE, MB_ICONQUESTION | MB_YESNO) } != IDYES {
            return false;
        }
        job.cancel.store(true, Relaxed);
    }
    if let Some(t) = job.thread.take() {
        let _ = t.join();
    }
    app.cachemove = None;
    true
}

/// The move's progress, and its end (`TIMER`).
pub fn tick(app: &mut App) {
    let Some(job) = app.cachemove.as_mut() else {
        unsafe { KillTimer(app.hwnd, TIMER) };
        return;
    };
    if !job.thread.as_ref().is_some_and(|t| t.is_finished()) {
        let (text, permille) = if job.removing {
            (format!("Removing the old folder {}...", job.from.display()), 1000)
        } else if job.cancel.load(Relaxed) {
            ("Stopping the move...".to_string(), 0)
        } else {
            let c = job.copied.load(Relaxed);
            (format!("Moving the prepared shaders and logs to {}: {} of {} copied...", job.to.display(), sys::gb(c), sys::gb(job.total)), (c.saturating_mul(1000) / job.total.max(1)) as u32)
        };
        crate::shaders::show_move(app, &text, permille);
        return;
    }
    let r = job.thread.take().and_then(|t| t.join().ok()).unwrap_or_else(|| Err("the copy ended unexpectedly".into()));
    let (from, to, stopped) = (job.from.clone(), job.to.clone(), job.cancel.load(Relaxed));
    if !job.removing {
        match r {
            Ok(_) => {
                // Copied, checked and recorded: the new folder from now on, then the old one goes.
                switched(app, &to);
                crate::shaders::log(app, &format!("the folder for prepared shaders and logs moved from {} to {} (copied)", from.display(), to.display()));
                if let Some(job) = app.cachemove.as_mut() {
                    let f = from.clone();
                    job.removing = true;
                    job.thread = Some(std::thread::spawn(move || Ok(remove_old(&f))));
                }
                tick(app);
            }
            Err(e) => {
                finish(app);
                if stopped {
                    app.set_status(&format!("The move was stopped. Prepared shaders and logs stay in {}.", from.display()));
                } else {
                    crate::shaders::log(app, &format!("moving the folder for prepared shaders and logs to {} failed: {e}", to.display()));
                    app.set_status("The move did not finish.");
                    unsafe { ui::message(app.hwnd, &format!("The move did not finish: {e}\n\nPrepared shaders and logs stay in {}.", from.display()), TITLE, MB_ICONERROR | MB_OK) };
                }
            }
        }
        return;
    }
    let left = r.unwrap_or_default();
    finish(app);
    app.set_status(&format!("Prepared shaders and logs are now kept in {}.", to.display()));
    if !left.is_empty() {
        crate::shaders::log(app, &format!("the old folder could not be removed completely: {}", left.join("; ")));
        let t = format!("Prepared shaders and logs are now kept in {}.\n\nSome files of the old folder could not be removed. You can delete {} yourself.", to.display(), from.display());
        unsafe { ui::message(app.hwnd, &t, TITLE, MB_ICONWARNING | MB_OK) };
    }
}

/// The move's end: the page as it was.
fn finish(app: &mut App) {
    unsafe { KillTimer(app.hwnd, TIMER) };
    app.cachemove = None;
    crate::shaders::refresh(app);
    app.update_play();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("launcher-cachemove-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn targets_and_refusals() {
        assert_eq!(target(Path::new("E:\\Games")), (PathBuf::from("E:\\Games"), PathBuf::from("E:\\Games\\Regaliant")));
        assert_eq!(target(Path::new("E:\\regaliant")), (PathBuf::from("E:\\"), PathBuf::from("E:\\regaliant")));
        assert_eq!(target(Path::new("E:\\")), (PathBuf::from("E:\\"), PathBuf::from("E:\\Regaliant")));
        let d = tmp("refuse");
        let from = d.join("Local").join("Regaliant");
        let user = d.join("Roaming").join("Regaliant");
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        let game = d.join("Game");
        std::fs::create_dir_all(&game).unwrap();
        // (One spelling: case, a trailing separator, `..`.)
        assert!(refuse(&from, &d.join("LOCAL").join("regaliant\\"), None, &user).is_some());
        assert!(refuse(&from, &d.join("Game").join("..").join("Local").join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &from.join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &d.join("Roaming").join("Regaliant"), None, &user).is_some());
        assert!(refuse(&from, &game.join("Regaliant"), Some(&game), &user).is_some());
        assert!(refuse(&from, &d.join("Other").join("Regaliant"), Some(&game), &user).is_none());
        assert!(inside(&d.join("a").join("b"), &d.join("A")));
        assert!(!inside(&d.join("ab"), &d.join("a")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn copies_every_file_and_stops() {
        let d = tmp("copy");
        let from = d.join("from");
        for (f, n) in [("a.txt", 10usize), ("logs/20261201-1/dsport.log", 5000), ("shaders/pipelines/x.bin", 70_000), ("empty/.keep", 0)] {
            let p = from.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![7u8; n]).unwrap();
        }
        std::fs::create_dir_all(from.join("bare")).unwrap();
        let to = d.join("to").join("Regaliant");
        let copied = AtomicU64::new(0);
        copy_tree(&from, &to, &copied, &AtomicBool::new(false)).unwrap();
        assert_eq!(copied.load(Relaxed), 75_010);
        assert_eq!(tree_size(&to), tree_size(&from));
        assert!(to.join("bare").is_dir() && to.join("empty").join(".keep").is_file());
        assert_eq!(std::fs::read(to.join("shaders/pipelines/x.bin")).unwrap(), vec![7u8; 70_000]);
        assert!(is_regaliant(&to) && !is_regaliant(&from.join("logs")));
        let stopped = d.join("stopped");
        assert_eq!(copy_tree(&from, &stopped, &AtomicU64::new(0), &AtomicBool::new(true)), Err("stopped".into()));
        assert_eq!(remove_old(&d.join("from")), vec![format!("{} was left in place", d.join("from").display())]);
        assert!(remove_old(&to).is_empty() && !to.exists());
        let _ = std::fs::remove_dir_all(&d);
    }
}
