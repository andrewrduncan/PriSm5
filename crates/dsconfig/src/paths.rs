//! Where the port keeps its files.
//!
//! - Development checkout (the executable in the build output `<root>\target\...` of a folder
//!   holding `local-data\`, the workspace's `Cargo.toml` and `crates\`): everything in
//!   `<root>\local-data` (not in Git), logs in `local-data\runs`, the game in `<root>\Game\...`
//!   unless another folder is chosen. A package elsewhere in the checkout (its `dist\`) is an
//!   install: 2026-11-15, one run from there took the development layout, whose GPU work is off
//!   unless the run sets DS_GPU=1, and showed a black screen.
//! - Portable (`portable.txt` beside the executable, or `DSPORT_HOME=<folder>`): everything in
//!   `<exe folder>\user` (or that folder).
//! - Installed (anything else): settings, key bindings, saves and their backups in
//!   `%APPDATA%\PriSm5`; logs, prepared shaders and the game's own runtime folders in
//!   `%LOCALAPPDATA%\PriSm5`, or in `<folder>\PriSm5` when `cache-folder.txt` in the
//!   settings folder names another folder (the launcher's Move, issue #41: `folder = <path>`).
//!   The launcher hands the folder it resolved to the processes it starts (`DSPORT_CACHE`); a
//!   named folder that is not there is reported (`cache_problem`), never replaced in silence.

use std::path::{Path, PathBuf};

/// The folder name under `%APPDATA%` and `%LOCALAPPDATA%` (and the XDG folders).
pub const APP_FOLDER: &str = "PriSm5";
/// The folder's name before the project was renamed PriSm5 (2026-12-10): `app_dir` moves it.
pub const LEGACY_APP_FOLDER: &str = "Regaliant";

static MIGRATIONS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// What `app_dir` moved or could not move this run, for the program's log.
pub fn migrations() -> Vec<String> {
    MIGRATIONS.lock().map(|m| m.clone()).unwrap_or_default()
}

/// `base`'s PriSm5 folder. When it is not there and the folder of the project's former name
/// (`LEGACY_APP_FOLDER`: settings, saves, prepared shaders, logs) is, that folder is renamed to it
/// first, in one step on the same drive, so no file is left half-copied; if the rename fails the
/// former folder is used as it is.
pub fn app_dir(base: &Path) -> PathBuf {
    let new = base.join(APP_FOLDER);
    let old = base.join(LEGACY_APP_FOLDER);
    if new.exists() || !old.is_dir() {
        return new;
    }
    // (Tests move only folders of their own under the temp folder, never a real one: the tests'
    // resolution of the real HOME's folders moved them on 2026-12-10.)
    if cfg!(test) && !base.starts_with(std::env::temp_dir()) {
        return new;
    }
    let note = match std::fs::rename(&old, &new) {
        Ok(()) => format!("moved {} to {} (the project's new name)", old.display(), new.display()),
        // (Another of our programs moved it a moment before.)
        Err(_) if new.is_dir() => return new,
        Err(e) => {
            let note = format!("could not move {} to {} ({e}); using it where it is", old.display(), new.display());
            if let Ok(mut m) = MIGRATIONS.lock() { m.push(note); }
            return old;
        }
    };
    if let Ok(mut m) = MIGRATIONS.lock() { m.push(note); }
    new
}
pub const PORTABLE_MARKER: &str = "portable.txt";
/// The file in the installed layout's settings folder naming another folder for prepared shaders,
/// logs and the game's runtime folders (issue #41): a line `folder = <absolute path>`, `#` lines
/// comments; PriSm5 keeps its files in its own `PriSm5` folder there.
pub const CACHE_POINTER: &str = "cache-folder.txt";
/// The folder the launcher resolved for prepared shaders and logs, handed to the processes it
/// starts (one answer for all of them, read before `CACHE_POINTER`).
pub const CACHE_ENV: &str = "DSPORT_CACHE";

/// The folder `CACHE_POINTER` in `user` names, with PriSm5's own folder in it: Ok(None) without
/// the file, Err(why) when the file names no usable folder (no `folder =` line, a relative path).
pub fn read_cache_pointer(user: &Path) -> Result<Option<PathBuf>, String> {
    let file = user.join(CACHE_POINTER);
    let Ok(bytes) = std::fs::read(&file) else { return Ok(None) };
    let text = String::from_utf8_lossy(&bytes);
    let text = text.trim_start_matches('\u{feff}');
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        if !key.trim().eq_ignore_ascii_case("folder") {
            continue;
        }
        let value = value.trim().trim_matches('"').trim();
        let p = PathBuf::from(value);
        // (Absolute with a root: `D:data` follows the current directory, the review of
        // 2026-11-25.)
        if value.is_empty() || !p.is_absolute() {
            return Err(format!("{} names the folder \"{value}\", which is not a full path such as D:\\Games.", file.display()));
        }
        return Ok(Some(app_dir(&p)));
    }
    Err(format!("{} names no folder. It needs a line such as \"folder = D:\\Games\".", file.display()))
}

/// Records `folder` (the chosen one, PriSm5's own folder inside it) as the folder for prepared
/// shaders and logs.
pub fn write_cache_pointer(user: &Path, folder: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(user)?;
    let text = format!(
        "# Where PriSm5 keeps its prepared shaders, logs and the game's runtime folders\r\n# (the launcher's Move on the Shaders page; its files are in a PriSm5 folder there).\r\nfolder = {}\r\n",
        folder.display()
    );
    std::fs::write(user.join(CACHE_POINTER), text)
}

/// Back to the default folder.
pub fn clear_cache_pointer(user: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(user.join(CACHE_POINTER)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}
/// The runtime's and PriSm5 OS's (the app that starts it; `LAUNCHER_EXE` from the launcher it
/// replaced) file names as shipped (the package names the development
/// build's runtime, `GAME_EXE_DEV`, `GAME_EXE`).
#[cfg(windows)]
pub const GAME_EXE: &str = "prism5.exe";
#[cfg(unix)]
pub const GAME_EXE: &str = "prism5";
#[cfg(windows)]
pub const GAME_EXE_DEV: &str = "prism5.exe";
#[cfg(unix)]
pub const GAME_EXE_DEV: &str = "prism5";
#[cfg(windows)]
pub const LAUNCHER_EXE: &str = "prism5-os.exe";
#[cfg(unix)]
pub const LAUNCHER_EXE: &str = "prism5-os";

/// The runtime in the folder `dir` (the launcher's): `GAME_EXE`, or in a development build's
/// output folder `GAME_EXE_DEV`.
pub fn game_exe_in(dir: &Path) -> PathBuf {
    let shipped = dir.join(GAME_EXE);
    if !shipped.exists() && dir.join(GAME_EXE_DEV).exists() {
        return dir.join(GAME_EXE_DEV);
    }
    shipped
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Dev,
    Portable,
    Installed,
}

#[derive(Clone, Debug)]
pub struct Paths {
    pub layout: Layout,
    /// The executable's folder.
    pub exe_dir: PathBuf,
    /// Settings, key bindings, saves and their backups.
    pub user: PathBuf,
    /// Logs, prepared shaders, the game's runtime folders.
    pub cache: PathBuf,
    /// The development checkout (`Layout::Dev` only).
    pub root: Option<PathBuf>,
}

/// The checkout whose build holds `dir`: a folder holding `local-data\`, `Cargo.toml` and
/// `crates\` together (a stray folder of one name above a player's folder is not one), `dir`
/// under its `target\` (cargo's output) or `local-data\` (the run scripts' copy of the build,
/// `local-data\bin`): a package copied into the checkout's `dist\` is an install. (On
/// 2026-11-15 a rule of `target\` alone ran the scripts' copy as an install, in the user's
/// folders.)
fn dev_root(dir: &Path) -> Option<PathBuf> {
    let mut p = Some(dir);
    while let Some(d) = p {
        if d.join("local-data").is_dir() && d.join("Cargo.toml").is_file() && d.join("crates").is_dir() {
            return (dir.starts_with(d.join("target")) || dir.starts_with(d.join("local-data"))).then(|| d.to_path_buf());
        }
        p = d.parent();
    }
    None
}

impl Paths {
    pub fn for_exe(exe: &Path) -> Paths {
        let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        let portable = |dir: PathBuf| Paths { layout: Layout::Portable, exe_dir: exe_dir.clone(), user: dir.clone(), cache: dir, root: None };
        if let Some(home) = std::env::var_os("DSPORT_HOME").filter(|h| !h.is_empty()) {
            return portable(PathBuf::from(home));
        }
        if exe_dir.join(PORTABLE_MARKER).is_file() {
            return portable(exe_dir.join("user"));
        }
        if let Some(root) = dev_root(&exe_dir) {
            let data = root.join("local-data");
            return Paths { layout: Layout::Dev, exe_dir, user: data.clone(), cache: data, root: Some(root) };
        }
        Paths::installed(&exe_dir)
    }

    /// The installed layout's folders for a program in `exe_dir`: the cache folder the launcher
    /// handed over (`CACHE_ENV`), else the one `CACHE_POINTER` names when it is there, else the
    /// default (`cache_problem` says when a named one is not usable).
    #[cfg(windows)]
    pub fn installed(exe_dir: &Path) -> Paths {
        let env_dir = |name: &str| std::env::var_os(name).map(PathBuf::from).unwrap_or_else(|| exe_dir.to_path_buf());
        let user = app_dir(&env_dir("APPDATA"));
        let cache = match std::env::var_os(CACHE_ENV).filter(|v| !v.is_empty()) {
            Some(d) => PathBuf::from(d),
            None => match read_cache_pointer(&user) {
                Ok(Some(d)) if d.is_dir() => d,
                _ => Paths::default_cache(),
            },
        };
        Paths { layout: Layout::Installed, exe_dir: exe_dir.to_path_buf(), user, cache, root: None }
    }

    /// The installed layout's default cache folder.
    #[cfg(windows)]
    pub fn default_cache() -> PathBuf {
        app_dir(&std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_default())
    }

    /// The installed layout's default cache folder (XDG).
    #[cfg(unix)]
    pub fn default_cache() -> PathBuf {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        app_dir(&std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(".cache")))
    }

    /// Why the folder `CACHE_POINTER` names cannot be used (installed layout, not handed over by the
    /// launcher): the default would otherwise take its place without a word.
    pub fn cache_problem(&self) -> Option<String> {
        if self.layout != Layout::Installed || std::env::var_os(CACHE_ENV).is_some_and(|v| !v.is_empty()) {
            return None;
        }
        match read_cache_pointer(&self.user) {
            Ok(Some(d)) if !d.is_dir() => Some(format!("The folder for prepared shaders and logs, {}, is not there. Its drive may be unplugged or renamed.", d.display())),
            Err(e) => Some(e),
            _ => None,
        }
    }

    #[cfg(unix)]
    pub fn installed(exe_dir: &Path) -> Paths {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| exe_dir.to_path_buf());
        let xdg = |name: &str, fallback: &str| std::env::var_os(name).map(PathBuf::from)
            .filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(fallback));
        Paths {
            layout: Layout::Installed,
            exe_dir: exe_dir.to_path_buf(),
            user: app_dir(&xdg("XDG_DATA_HOME", ".local/share")),
            // A cache folder the launcher handed over (`CACHE_ENV`), as on Windows.
            cache: std::env::var_os(CACHE_ENV).filter(|v| !v.is_empty()).map(PathBuf::from)
                .unwrap_or_else(|| app_dir(&xdg("XDG_CACHE_HOME", ".cache"))),
            root: None,
        }
    }

    pub fn current() -> Paths {
        let paths = Paths::for_exe(&std::env::current_exe().unwrap_or_default());
        // Linux player runs use XDG even from target/release. Development wrappers opt into
        // checkout-local output explicitly with DSPORT_HOME; Windows layout detection stays.
        #[cfg(unix)]
        if paths.layout == Layout::Dev { return Paths::installed(&paths.exe_dir); }
        paths
    }

    /// A player's diagnostic switches (`DS_NAME=value` lines the game sets in its environment at
    /// its start; not read in a checkout, whose runs set their own).
    pub fn diagnostics_file(&self) -> Option<PathBuf> {
        (self.layout != Layout::Dev).then(|| self.user.join("diagnostics.txt"))
    }

    /// The PC settings (the game's PC tab), `audio-device.txt` beside it.
    pub fn settings_file(&self) -> PathBuf {
        self.user.join("pcsettings.txt")
    }

    /// Window mode's monitor, resolution and refresh rate.
    pub fn display_file(&self) -> PathBuf {
        self.user.join("display.txt")
    }

    /// The keyboard and mouse layout.
    pub fn controls_file(&self) -> PathBuf {
        self.user.join("controls.txt")
    }

    pub fn achievements_file(&self) -> PathBuf {
        self.user.join("achievements.txt")
    }

    /// The game folder the player chose (one line).
    pub fn game_file(&self) -> PathBuf {
        self.user.join("game.txt")
    }

    /// The launcher's options for the next start (`key = value` lines).
    pub fn launch_file(&self) -> PathBuf {
        self.user.join("launch.txt")
    }

    /// The saves when the PC tab's Save Folder is the port's own.
    pub fn saves(&self) -> PathBuf {
        self.user.join("saves")
    }

    /// Copies of earlier saves, newest last by name.
    pub fn save_backups(&self) -> PathBuf {
        self.user.join("save-backups")
    }

    /// The save folder in use (one line; the PC tab's Save Folder).
    pub fn save_folder_record(&self) -> PathBuf {
        self.user.join("save-folder.txt")
    }

    /// The folder the player chose for the saves in the setup app (one line; absent: the
    /// runtime's own choice). The saves are kept in its `saves`, their backups beside them.
    pub fn save_location_record(&self) -> PathBuf {
        self.user.join("save-location.txt")
    }

    /// The saves folder of the player's chosen location (`save_location_record`), if any.
    pub fn chosen_saves(&self) -> Option<PathBuf> {
        let s = std::fs::read_to_string(self.save_location_record()).ok()?;
        let p = PathBuf::from(s.trim());
        (p.is_absolute()).then(|| p.join("saves"))
    }

    /// One folder per run (log, crash report, screenshots).
    pub fn logs(&self) -> PathBuf {
        match self.layout {
            Layout::Dev => self.cache.join("runs"),
            _ => self.cache.join("logs"),
        }
    }

    /// The run folders of the launcher's quick checks (the pipeline store's probe at its start,
    /// the translation check): a `checks` folder in the logs, so that the newest folder there is
    /// the newest session's (a player who reopened the launcher to fetch the logs sent the
    /// probe's half-second log instead, 2026-11-24). In a checkout: the runs, as before.
    pub fn check_logs(&self) -> PathBuf {
        match self.layout {
            Layout::Dev => self.logs(),
            _ => self.logs().join("checks"),
        }
    }

    /// How many run folders are kept (a development run's KEEP mark keeps one apart).
    pub fn logs_kept(&self) -> usize {
        match self.layout {
            Layout::Dev => 100,
            // (One shader preparation alone makes 8-10 sessions' folders, retries more: with 10
            // a player's report lost its first steps, the review of 2026-11-20.)
            _ => 40,
        }
    }

    /// The game's own writable folders (temp0, data, download0, devlog).
    pub fn runtime(&self) -> PathBuf {
        self.cache.join("runtime")
    }

    /// Compiled pipelines, translated shaders and learned shader specs.
    pub fn shaders(&self) -> PathBuf {
        match self.layout {
            Layout::Dev => self.cache.clone(),
            _ => self.cache.join("shaders"),
        }
    }

    /// The upscalers' libraries (DLSS needs the player's own `nvngx_dlss.dll` there).
    pub fn upscalers(&self) -> PathBuf {
        match &self.root {
            Some(r) => r.join("local-data").join("upscalers"),
            None => self.exe_dir.join("upscalers"),
        }
    }

    /// Marks a running game: one left behind means the last session did not end normally.
    pub fn running_marker(&self) -> PathBuf {
        self.cache.join("running.txt")
    }

    /// The game folder: the chosen one (`game.txt`), else the checkout's own copy.
    pub fn chosen_game(&self) -> Option<PathBuf> {
        if let Ok(t) = std::fs::read_to_string(self.game_file()) {
            let t = t.trim().trim_matches('"');
            if !t.is_empty() {
                return Some(PathBuf::from(t));
            }
        }
        self.root.as_ref().map(|r| r.join("Game").join("Demon-Souls-Remake-PPSA01341-1.07").join(crate::game::APP_DIR))
    }

    /// Keeps `dir` as the game folder (`game.txt`).
    pub fn set_game(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.user)?;
        std::fs::write(self.game_file(), format!("{}\n", dir.display()))
    }
}

/// Reads `key = value` lines (`#` comments, blank lines skipped).
pub fn read_kv(path: &Path) -> Vec<(String, String)> {
    let Ok(t) = std::fs::read_to_string(path) else { return Vec::new() };
    t.lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .filter(|(k, _)| !k.is_empty())
        .collect()
}

/// The launcher's options for the next start.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    /// Safe mode for the next start only: a window, the default PC settings, no upscaler.
    pub safe_mode: bool,
    /// Prepare the game's shaders before the first start (the launcher's job).
    pub prepare_shaders: bool,
    /// Ask GitHub for a newer release at every start (the launcher's updates, docs/UPDATES.md).
    pub check_updates: bool,
}

impl Launch {
    pub fn load(p: &Paths) -> Launch {
        let kv = read_kv(&p.launch_file());
        let get = |k: &str| kv.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str());
        Launch { safe_mode: get("safe_mode") == Some("1"), prepare_shaders: get("prepare_shaders") != Some("0"), check_updates: get("check_updates") != Some("0") }
    }

    pub fn save(&self, p: &Paths) -> std::io::Result<()> {
        std::fs::create_dir_all(&p.user)?;
        let t = format!(
            "# The launcher's options for the next start; written by the launcher\nsafe_mode = {}\nprepare_shaders = {}\ncheck_updates = {}\n",
            self.safe_mode as u8, self.prepare_shaders as u8, self.check_updates as u8
        );
        std::fs::write(p.launch_file(), t)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn app_dir_moves_the_former_folder_once() {
        let base = std::env::temp_dir().join(format!("prism5-appdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join(super::LEGACY_APP_FOLDER).join("saves")).unwrap();
        std::fs::write(base.join(super::LEGACY_APP_FOLDER).join("pcsettings.txt"), "x").unwrap();
        let d = super::app_dir(&base);
        assert_eq!(d, base.join(super::APP_FOLDER));
        assert_eq!(std::fs::read_to_string(d.join("pcsettings.txt")).unwrap(), "x");
        assert!(d.join("saves").is_dir() && !base.join(super::LEGACY_APP_FOLDER).exists());
        // A former folder made again later is left alone: the new one wins.
        std::fs::create_dir_all(base.join(super::LEGACY_APP_FOLDER)).unwrap();
        assert_eq!(super::app_dir(&base), base.join(super::APP_FOLDER));
        assert!(base.join(super::LEGACY_APP_FOLDER).is_dir());
        let _ = std::fs::remove_dir_all(&base);
    }

    use super::*;

    #[test]
    fn layouts() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-paths-{}", std::process::id()));
        let dev = tmp.join("checkout");
        std::fs::create_dir_all(dev.join("local-data")).unwrap();
        std::fs::create_dir_all(dev.join("crates")).unwrap();
        std::fs::create_dir_all(dev.join("target").join("release")).unwrap();
        std::fs::write(dev.join("Cargo.toml"), "").unwrap();
        // (DSPORT_HOME would override every layout.)
        if std::env::var_os("DSPORT_HOME").is_none() {
            let p = Paths::for_exe(&dev.join("target").join("release").join(GAME_EXE));
            assert_eq!(p.layout, Layout::Dev);
            assert_eq!(p.user, dev.join("local-data"));
            assert_eq!(p.logs(), dev.join("local-data").join("runs"));
            assert_eq!(p.shaders(), dev.join("local-data"));
            assert_eq!(p.upscalers(), dev.join("local-data").join("upscalers"));

            // (The run scripts' copy of the build in local-data\bin: the development layout.)
            let bin = dev.join("local-data").join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            let p = Paths::for_exe(&bin.join(GAME_EXE_DEV));
            assert_eq!(p.layout, Layout::Dev);
            // (A package in the checkout's dist\: an install, not the development layout.)
            let pkg = dev.join("dist").join("PriSm5-0.1.0");
            std::fs::create_dir_all(&pkg).unwrap();
            let p = Paths::for_exe(&pkg.join(GAME_EXE));
            assert_eq!(p.layout, Layout::Installed);

            let rel = tmp.join("Games").join("PriSm5");
            std::fs::create_dir_all(&rel).unwrap();
            // (A stray local-data folder above a player's folder.)
            std::fs::create_dir_all(tmp.join("local-data")).unwrap();
            let p = Paths::for_exe(&rel.join(GAME_EXE));
            assert_eq!(p.layout, Layout::Installed);
            assert!(p.user.ends_with(APP_FOLDER) && p.cache.ends_with(APP_FOLDER));
            assert_eq!(p.upscalers(), rel.join("upscalers"));

            std::fs::write(rel.join(PORTABLE_MARKER), "").unwrap();
            let p = Paths::for_exe(&rel.join(GAME_EXE));
            assert_eq!(p.layout, Layout::Portable);
            assert_eq!(p.user, rel.join("user"));
            assert_eq!(p.logs(), rel.join("user").join("logs"));
            assert_eq!(p.shaders(), rel.join("user").join("shaders"));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    // (Windows paths: `D:\\Games` is a full path only there; Linux reads no cache pointer.)
    #[cfg(windows)]
    fn cache_pointer() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-cachefolder-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        assert_eq!(read_cache_pointer(&tmp), Ok(None));
        let f = tmp.join(CACHE_POINTER);
        std::fs::write(&f, "\u{feff}# a comment\r\n\r\nFolder = \"D:\\Games\"\r\n").unwrap();
        assert_eq!(read_cache_pointer(&tmp), Ok(Some(PathBuf::from("D:\\Games").join(APP_FOLDER))));
        // (An older portable.txt's habits: a word alone, a relative or drive-relative path.)
        for bad in ["portable\r\n", "ECHO is on.\r\n", "folder = Games\r\n", "folder = D:Games\r\n", "folder =\r\n"] {
            std::fs::write(&f, bad).unwrap();
            assert!(read_cache_pointer(&tmp).is_err(), "{bad:?}");
        }
        write_cache_pointer(&tmp, Path::new("E:\\Data")).unwrap();
        assert_eq!(read_cache_pointer(&tmp), Ok(Some(PathBuf::from("E:\\Data").join(APP_FOLDER))));
        // (A named folder that is not there is said, the default standing in meanwhile; the test
        // runs without the launcher's hand-over.)
        if std::env::var_os(CACHE_ENV).is_none() {
            let p = Paths { layout: Layout::Installed, exe_dir: tmp.clone(), user: tmp.clone(), cache: Paths::default_cache(), root: None };
            assert!(p.cache_problem().is_some_and(|w| w.contains("E:\\Data\\PriSm5") && w.ends_with('.')));
            write_cache_pointer(&tmp, &tmp).unwrap();
            assert_eq!(p.cache_problem(), Some(format!("The folder for prepared shaders and logs, {}, is not there. Its drive may be unplugged or renamed.", tmp.join(APP_FOLDER).display())));
            std::fs::create_dir_all(tmp.join(APP_FOLDER)).unwrap();
            assert_eq!(p.cache_problem(), None);
            std::fs::write(&f, "folder = Games\r\n").unwrap();
            assert!(p.cache_problem().is_some_and(|w| w.contains("not a full path")));
        }
        clear_cache_pointer(&tmp).unwrap();
        clear_cache_pointer(&tmp).unwrap();
        assert_eq!(read_cache_pointer(&tmp), Ok(None));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn launch_options() {
        let tmp = std::env::temp_dir().join(format!("dsconfig-launch-{}", std::process::id()));
        let p = Paths { layout: Layout::Portable, exe_dir: tmp.clone(), user: tmp.clone(), cache: tmp.clone(), root: None };
        assert_eq!(Launch::load(&p), Launch { safe_mode: false, prepare_shaders: true, check_updates: true });
        let l = Launch { safe_mode: true, prepare_shaders: false, check_updates: false };
        l.save(&p).unwrap();
        assert_eq!(Launch::load(&p), l);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
