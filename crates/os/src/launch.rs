//! A game's start from PriSm5 OS: PriSm5 with `--app <archive or folder>` (on every system), the
//! games folder and the add-ons folders read-only (the add-ons folders handed over), fullscreen when chosen, its own saves folder when os.txt still names
//! per-game folders (PriSm5's portable layout, `DSPORT_HOME`), and its output kept in
//! `<cache>/os-logs/<game>.log`.

use crate::config::Config;
use crate::library::Entry;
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

/// The folders the game at `entry` only reads (its own folder, the add-ons folders there) and the
/// add-ons folders there, as `DS_READONLY_ROOTS` and `DS_ADDONS_DIR` give them.
pub fn read_only_and_addons(cfg: &Config, entry: &std::path::Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let addons: Vec<PathBuf> = cfg.addons_dirs().into_iter().filter(|d| d.is_dir()).collect();
    let mut readonly: Vec<PathBuf> = entry.parent().map(std::path::Path::to_path_buf).into_iter().collect();
    readonly.extend(addons.iter().filter(|d| !readonly.contains(d)).cloned().collect::<Vec<_>>());
    (readonly, addons)
}

/// What Console settings tell the game `e` at its start (`console::Console::env`): the TV
/// resolution only to a game that asks (`Entry::asks_tv_size`). A variable the player set in the
/// environment stays theirs.
pub fn console_env(paths: &Paths, e: &Entry) -> Vec<(&'static str, String)> {
    crate::console::Console::load(paths).env(e.asks_tv_size).into_iter().filter(|(k, _)| std::env::var_os(k).is_none()).collect()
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
        cmd.current_dir(program.parent().unwrap_or(dir));
    }
    // The game's folder and the add-ons folders are read-only to it; the add-ons folders there
    // are where it looks first (`dsconfig::addons`). One not there (a drive not plugged in) is
    // left out: the game starts without what it holds. A folder the player gave in the
    // environment stays theirs.
    let (readonly, addons) = read_only_and_addons(cfg, &e.path);
    if let Ok(v) = std::env::join_paths(&readonly) {
        cmd.env("DS_READONLY_ROOTS", v);
    }
    if std::env::var_os(dsconfig::addons::ENV).is_none() && !addons.is_empty() {
        if let Ok(v) = std::env::join_paths(&addons) {
            cmd.env(dsconfig::addons::ENV, v);
        }
    }
    // What the game is told about the console and TV (Settings > Console settings).
    for (k, v) in console_env(paths, e) {
        cmd.env(k, v);
    }
    // Start games fullscreen chooses only the mode the game opens in; the game's Window Mode
    // setting (and F11, Cmd+F) still changes it. (DS_FULLSCREEN, given until 2026-12-18, held
    // the mode for the whole run: Window Mode did nothing.)
    cmd.env("PRISM5_START_FULLSCREEN", if cfg.fullscreen { "1" } else { "0" });
    // (Which controller buttons open the game's panel: Settings' choice, `panel::buttons`.)
    cmd.env(dsconfig::panel_button::ENV, cfg.panel_button.key());
    for role in dsconfig::combo::Role::BOTH {
        cmd.env(role.env(), cfg.combo(role).key());
    }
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
    // (The advanced settings, where this game reads them: `config::share_advanced`.)
    let game = cfg.game_paths(paths, e.stem());
    crate::config::share_advanced(paths, &game).map_err(|err| format!("{}: {err}", game.advanced_file().display()))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Both read-only folders reach the game as path lists, spaces kept; a missing add-ons
    /// folder is left out.
    #[test]
    fn read_only_folders_and_addons() {
        let root = std::env::temp_dir().join(format!("prism5-os-launch {}", std::process::id()));
        let (games, dlc) = (root.join("my games"), root.join("other drive/Add-ons"));
        std::fs::create_dir_all(&games).unwrap();
        std::fs::create_dir_all(&dlc).unwrap();
        let entry = games.join("Game.zar");
        let cfg = Config { games: vec![games.clone()], addons: vec![dlc.clone(), root.join("unplugged")], ..Config::default() };
        let (ro, addons) = read_only_and_addons(&cfg, &entry);
        assert_eq!(ro, [games.clone(), dlc.clone()]);
        assert_eq!(addons, [dlc.clone()]);
        let joined = std::env::join_paths(&ro).unwrap();
        assert_eq!(std::env::split_paths(&joined).collect::<Vec<_>>(), ro);
        // (The default: the games folder's own Add-ons folder, when there is one.)
        let by_default = Config { games: vec![games.clone()], ..Config::default() };
        assert_eq!(read_only_and_addons(&by_default, &entry), (vec![games.clone()], vec![]));
        std::fs::create_dir_all(games.join("Add-ons")).unwrap();
        assert_eq!(read_only_and_addons(&by_default, &entry), (vec![games.clone(), games.join("Add-ons")], vec![games.join("Add-ons")]));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The TV resolution reaches a game whose param.json asks for it (`attribute3` bit 4), as
    /// chosen; a game without the bit, or without `attribute3`, gets no variable (it hears 4K).
    #[test]
    fn tv_resolution_only_to_games_that_ask() {
        let root = std::env::temp_dir().join(format!("prism5-os-tv {}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let game = |name: &str, attribute3: Option<u64>| {
            let dir = root.join(name);
            std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
            std::fs::write(dir.join("eboot.bin"), b"").unwrap();
            let mut v = serde_json::json!({"titleId": "PPSA00001", "contentVersion": "01.000.000", "applicationCategoryType": 0});
            if let Some(a) = attribute3 {
                v["attribute3"] = a.into();
            }
            std::fs::write(dir.join("sce_sys/param.json"), v.to_string()).unwrap();
            crate::library::read(&dir)
        };
        let (asks, other, none) = (game("asks", Some(0x404)), game("other", Some(3)), game("none", None));
        assert!(asks.asks_tv_size && !other.asks_tv_size && !none.asks_tv_size);
        let paths = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: root.clone(), user: root.join("settings"), cache: root.clone(), root: None };
        if std::env::var_os("DS_OUTPUT_LINES").is_none() && std::env::var_os("DS_GAME_PRIORITY").is_none() {
            assert_eq!(console_env(&paths, &asks), [("DS_OUTPUT_LINES", "2160".to_string())]);
            crate::console::Console { tv_lines: 1080, ..Default::default() }.save(&paths).unwrap();
            assert_eq!(console_env(&paths, &asks), [("DS_OUTPUT_LINES", "1080".to_string())]);
            assert!(console_env(&paths, &other).is_empty());
            assert!(console_env(&paths, &none).is_empty());
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
