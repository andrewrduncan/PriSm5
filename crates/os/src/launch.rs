//! A game's start from PriSm5 OS: PriSm5 with `--app <archive or folder>` (on every system), the
//! games folder read-only, fullscreen when chosen, its own saves folder when os.txt still names
//! per-game folders (PriSm5's portable layout, `DSPORT_HOME`), and its output kept in
//! `<cache>/os-logs/<game>.log`.

use crate::config::Config;
use crate::library::Entry;
use dsconfig::address_range;
use dsconfig::paths::Paths;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

/// The log of the game's last start from here.
pub fn log_file(paths: &Paths, e: &Entry) -> PathBuf {
    paths.cache.join("os-logs").join(format!("{}.log", e.stem()))
}

/// Where the game tells how far its start has got (`PRISM5_PROGRESS`, the runtime's
/// `startprogress`): `<fraction>\t<text>` (fraction -1: not known) or `ready`.
pub fn progress_file(paths: &Paths, e: &Entry) -> PathBuf {
    log_file(paths, e).with_extension("progress")
}

/// The game's start as its progress file has it: `None` once it is ready (or says nothing).
pub fn read_progress(file: &std::path::Path) -> Option<(Option<f32>, String)> {
    let s = std::fs::read_to_string(file).ok()?;
    let (f, text) = s.trim_end().split_once('\t')?;
    let f: f32 = f.parse().ok()?;
    Some(((0.0..=1.0).contains(&f).then_some(f), text.to_string()))
}

/// Starts the game `e`. `home_screen`: started from PriSm5 OS's home screen, which it goes back
/// to (the game's panel offers Quit to PriSm5 OS); else from a shortcut (`prism5-os --play`, a
/// Steam entry), where quitting ends it. `safe_mode`: one start in the game's safe mode (a window,
/// the default settings, no upscaler; Windows only, `setup_core::launch::HAS_SAFE_MODE`).
pub fn start(cfg: &Config, paths: &Paths, e: &Entry, home_screen: bool, safe_mode: bool) -> Result<Child, String> {
    let program = cfg.program_for(paths);
    if !program.is_file() {
        return Err(format!("PriSm5 was not found at {}. Choose it in Settings.", program.display()));
    }
    let mut cmd = Command::new(&program);
    cmd.arg("--app").arg(&e.path);
    if safe_mode && setup_core::launch::HAS_SAFE_MODE {
        cmd.arg("--safe-mode");
    }
    cfg.validate_saves_location(paths, &e.path)?;
    if let Some(dir) = e.path.parent() {
        cmd.env("DS_READONLY_ROOTS", dir).current_dir(program.parent().unwrap_or(dir));
    }
    // Start games fullscreen chooses only the mode the game opens in; the game's Window Mode
    // setting (and F11, Cmd+F) still changes it. (DS_FULLSCREEN, given until 2026-12-18, held
    // the mode for the whole run: Window Mode did nothing.)
    cmd.env("PRISM5_START_FULLSCREEN", if cfg.fullscreen { "1" } else { "0" });
    // (Which controller buttons open the game's panel: Settings' choice, `panel::buttons`.)
    cmd.env(dsconfig::panel_button::ENV, cfg.panel_button.key());
    // (The game's panel then offers Quit to PriSm5 OS: `panel::launched_by_os`.)
    if home_screen {
        cmd.env("PRISM5_LAUNCHED_BY", "prism5-os");
    }
    if let Some(home) = cfg.saves_for(e.stem()) {
        std::fs::create_dir_all(&home).map_err(|err| format!("{}: {err}", home.display()))?;
        cmd.env("DSPORT_HOME", home);
    } else {
        // (Windows' installed layout: the shader cache folder PriSm5 OS uses, as the launcher
        // handed it over.)
        setup_core::cachemove::hand_over(&mut cmd, paths);
    }
    // (The player's graphics address range: a game with folders of its own, or another PriSm5 program, reads its settings elsewhere.)
    let game = cfg.game_paths(paths, e.stem());
    let range = address_range::read(paths);
    if address_range::read(&game) != range {
        address_range::write(&game, range).map_err(|err| format!("{}: {err}", game.address_range_file().display()))?;
    }
    let progress = progress_file(paths, e);
    let _ = std::fs::remove_file(&progress);
    cmd.env("PRISM5_PROGRESS", &progress);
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
