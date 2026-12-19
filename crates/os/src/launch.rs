//! A game's start from PriSm5 OS: PriSm5 with `--app <archive or folder>`, the games folder
//! read-only, fullscreen when chosen, its own saves folder when there is one (PriSm5's portable
//! layout, `DSPORT_HOME`), and its output kept in `<cache>/os-logs/<game>.log`.

use crate::config::{saves_in_games, Config};
use crate::library::Entry;
use dsconfig::paths::Paths;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

/// The log of the game's last start from here.
pub fn log_file(paths: &Paths, e: &Entry) -> PathBuf {
    paths.cache.join("os-logs").join(format!("{}.log", e.stem()))
}

pub fn start(cfg: &Config, paths: &Paths, e: &Entry) -> Result<Child, String> {
    if cfg!(windows) {
        return Err("PriSm5 OS starts games on Linux and macOS for now. On Windows, use the launcher.".into());
    }
    let program = cfg.program_for(paths);
    if !program.is_file() {
        return Err(format!("PriSm5 was not found at {}. Choose it in Settings.", program.display()));
    }
    let mut cmd = Command::new(&program);
    cmd.arg("--app").arg(&e.path);
    if let Some(dir) = e.path.parent() {
        // (Whatever way the folders came: an older settings file, `--games`.)
        if cfg.saves.as_ref().is_some_and(|s| saves_in_games(s, dir)) {
            return Err("The saves folder is inside the games folder, which games cannot write to. Choose another saves folder in Settings.".into());
        }
        cmd.env("DS_READONLY_ROOTS", dir).current_dir(program.parent().unwrap_or(dir));
    }
    // Start games fullscreen chooses only the mode the game opens in; the game's Window Mode
    // setting (and F11, Cmd+F) still changes it. (DS_FULLSCREEN, given until 2026-12-18, held
    // the mode for the whole run: Window Mode did nothing.)
    cmd.env("PRISM5_START_FULLSCREEN", if cfg.fullscreen { "1" } else { "0" });
    // (The game's panel then offers Quit to PriSm5 OS: `panel::launched_by_os`.)
    cmd.env("PRISM5_LAUNCHED_BY", "prism5-os");
    if let Some(home) = cfg.saves_for(e.stem()) {
        std::fs::create_dir_all(&home).map_err(|err| format!("{}: {err}", home.display()))?;
        cmd.env("DSPORT_HOME", home);
    }
    if cfg!(target_os = "macos") {
        cmd.env("ROSETTA_ADVERTISE_AVX", "1");
    }
    // (Steam's overlay library, when Steam started this app, is kept out of the game's Vulkan.)
    if let Some(pre) = std::env::var_os("LD_PRELOAD") {
        let kept: Vec<String> = pre.to_string_lossy().split([':', ' ']).filter(|l| !l.is_empty() && !l.contains("gameoverlayrenderer")).map(String::from).collect();
        if kept.is_empty() { cmd.env_remove("LD_PRELOAD") } else { cmd.env("LD_PRELOAD", kept.join(":")) };
    }
    let log = log_file(paths, e);
    if let Some(d) = log.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    match std::fs::File::create(&log) {
        Ok(f) => {
            let f2 = f.try_clone().map_err(|err| err.to_string())?;
            cmd.stdout(Stdio::from(f)).stderr(Stdio::from(f2));
        }
        Err(_) => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    cmd.stdin(Stdio::null());
    setup_core::launch::raise_open_files();
    cmd.spawn().map_err(|err| format!("Could not start {}: {err}", program.display()))
}
