//! Install: the checked game made an app of this system, at a place recommended per system (per
//! user, no administrator) that the player can change. The player's dump is only read.
//!
//! - macOS: `~/Applications/<Game name>.app`, a real bundle: `Contents/MacOS/launch` (a script
//!   that starts the bundled `prism5` with the game, `ROSETTA_ADVERTISE_AVX=1` set, also in
//!   Info.plist's `LSEnvironment`), `Contents/MacOS/prism5`, `Contents/Resources/` with the game
//!   (`game.zar` or the folder `game`) and `icon.icns`. Everything is in the bundle, so dragging
//!   the app to the Trash removes it, as with other Mac games.
//! - Linux: `~/.local/share/PriSm5/Games/<TITLE ID>/` (the game, `prism5`, its `lib/`,
//!   `icon.png`), a `.desktop` entry in `~/.local/share/applications/` and the icon in
//!   `~/.local/share/icons/hicolor/<size>/apps/`: the desktop's app menu lists it (and Steam can
//!   add it as a non-Steam game).
//! - Windows: `%LOCALAPPDATA%\Programs\PriSm5\<Game name>\` (the game, `prism5.exe`, its
//!   `upscalers\`, `icon.ico`), a Start menu shortcut in `PriSm5\` with the icon.
//!
//! The game goes in as a `.zar` archive (Compact, the default: about two thirds of the folder's
//! size) or as a copy of the folder. A `.zar` game is copied as it is; a `.pkg` package always goes
//! in as a `.zar` made from its files (`dsconfig::zar::write_source`), as `dsconfig::convert`
//! makes one, so the install reads as fast as any other. The install is made in a folder of its own beside the
//! target (`.<name>.installing`) and moved into place when complete; a cancel or a failure
//! removes it, so nothing half-made stays. The installed copy is checked with the game's check
//! before its menu entry is made. Settings and saves stay in PriSm5's shared data folders. Each
//! install is recorded in the settings folder (`installed/<TITLE ID>.txt`) for the Game page and
//! Uninstall, which removes the install and its menu entry, never saves.

use dsconfig::game::Game;
use dsconfig::paths::Paths;
use std::io;
use std::path::{Path, PathBuf};

/// How the game is kept in the install.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// A `.zar` archive (read in place by the game).
    Compact,
    /// A copy of the game's folder.
    Folder,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Format::Compact => "Compact (.zar archive, about two thirds the size)",
            Format::Folder => "Folder copy",
        }
    }
    fn word(self) -> &'static str {
        match self {
            Format::Compact => "compact",
            Format::Folder => "folder",
        }
    }
}

/// The share of a folder's size its `.zar` takes, for the room asked for (the game's data
/// compress to about two thirds; a little more is asked so a less compressible game fits too).
pub const COMPACT_SHARE: f64 = 0.72;
/// Room left over on the drive beyond the install.
pub const MARGIN: u64 = 1 << 30;

/// The game's name for the player: its profile's, else param.json's title, else its title id.
pub fn game_name(g: &Game) -> String {
    g.profile.map(|p| p.name.to_string()).or_else(|| g.name.clone()).unwrap_or_else(|| g.id.clone())
}

/// A name made safe as a file name on every system: the characters Windows, macOS or Linux
/// refuse (and control characters) become spaces, runs of spaces one, no leading or trailing
/// dots or spaces, at most 80 characters, none of Windows' reserved names; `fallback` when
/// nothing is left.
pub fn file_name(name: &str, fallback: &str) -> String {
    let mapped: String = name.chars().map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { ' ' } else { c }).collect();
    let mut s = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() > 80 {
        s = s.chars().take(80).collect();
    }
    let s = s.trim_matches(|c: char| c == '.' || c == ' ').to_string();
    let stem = s.split('.').next().unwrap_or("").to_ascii_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str()) || ((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit());
    if s.is_empty() || reserved { fallback.to_string() } else { s }
}

/// A title id fit for a file name (letters and digits only).
fn id_name(id: &str) -> String {
    let s: String = id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    if s.is_empty() { "GAME".into() } else { s }
}

/// The places outside the install an install touches: the menu entries' folders, the folder of
/// the install records. Each system's own (`Places::here`); tests give temporary ones.
#[derive(Clone, Debug)]
pub struct Places {
    /// The recommended folder installs go in.
    pub recommended: PathBuf,
    /// Linux: `~/.local/share/applications`; Windows: the Start menu's `Programs\PriSm5`;
    /// macOS: none (the bundle is the app).
    pub menu: Option<PathBuf>,
    /// Linux: `~/.local/share/icons/hicolor`.
    pub icons: Option<PathBuf>,
    /// The install records (`installed/` in the settings folder).
    pub records: PathBuf,
}

impl Places {
    /// This system's places for the data folders `paths`.
    pub fn here(paths: &Paths) -> Places {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        let records = paths.user.join("installed");
        if cfg!(target_os = "macos") {
            Places { recommended: home.join("Applications"), menu: None, icons: None, records }
        } else if cfg!(windows) {
            let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_default();
            let roaming = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_default();
            Places {
                recommended: local.join("Programs").join("PriSm5"),
                menu: Some(roaming.join("Microsoft").join("Windows").join("Start Menu").join("Programs").join("PriSm5")),
                icons: None,
                records,
            }
        } else {
            let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(".local").join("share"));
            Places { recommended: paths.user.join("Games"), menu: Some(data.join("applications")), icons: Some(data.join("icons").join("hicolor")), records }
        }
    }
}

/// The install's folder (macOS: the bundle) for a game in `parent`.
pub fn target_in(parent: &Path, name: &str, id: &str) -> PathBuf {
    if cfg!(target_os = "macos") {
        parent.join(format!("{}.app", file_name(name, &id_name(id))))
    } else if cfg!(windows) {
        parent.join(file_name(name, &id_name(id)))
    } else {
        parent.join(id_name(id))
    }
}

/// Where the program and the game go inside an install (macOS: the bundle's `Contents/MacOS`
/// and `Contents/Resources`; elsewhere the install's folder).
fn bin_dir(target: &Path) -> PathBuf {
    if cfg!(target_os = "macos") { target.join("Contents").join("MacOS") } else { target.to_path_buf() }
}
fn res_dir(target: &Path) -> PathBuf {
    if cfg!(target_os = "macos") { target.join("Contents").join("Resources") } else { target.to_path_buf() }
}

/// The game's place in an install.
pub fn data_in(target: &Path, format: Format) -> PathBuf {
    res_dir(target).join(match format {
        Format::Compact => "game.zar",
        Format::Folder => "game",
    })
}

/// The file in every install that marks it as one (Uninstall removes only a folder that has it).
pub const MARKER: &str = "prism5-install.txt";

/// The free bytes for this user on the drive of `p` (its nearest existing folder).
pub fn free_space(p: &Path) -> Option<u64> {
    let mut d = p;
    while !d.exists() {
        d = d.parent()?;
    }
    os_free(d)
}

#[cfg(unix)]
fn os_free(d: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(d.as_os_str().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
}

#[cfg(windows)]
fn os_free(d: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let w: Vec<u16> = d.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free = 0u64;
    let ok = unsafe { windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(w.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(free)
}

/// The program files an install takes from beside the app: the game's program, and on Windows
/// its `upscalers` folder, on Linux its `lib` folder (SDL), when there.
pub fn runtime_files(paths: &Paths) -> Result<Vec<PathBuf>, String> {
    runtime_files_for(&crate::launch::game_program(paths))
}

/// The program files an install takes with the game program `exe` (the files beside it, as
/// `runtime_files`).
pub fn runtime_files_for(exe: &Path) -> Result<Vec<PathBuf>, String> {
    if !exe.is_file() {
        return Err(format!("PriSm5's game program was not found at {}.", exe.display()));
    }
    let mut v = vec![exe.to_path_buf()];
    let extra = if cfg!(windows) { Some("upscalers") } else if cfg!(target_os = "macos") { None } else { Some("lib") };
    if let Some(d) = extra.zip(exe.parent()).map(|(e, dir)| dir.join(e)).filter(|d| d.is_dir()) {
        v.push(d);
    }
    Ok(v)
}

/// What an install will be.
#[derive(Clone, Debug)]
pub struct Plan {
    pub name: String,
    pub id: String,
    /// The checked game's folder or archive (only read).
    pub source: PathBuf,
    /// The game is an archive, a `.zar` or a `.pkg` (always installed Compact).
    pub source_is_archive: bool,
    /// The game is a `.pkg` package (its files written into a `.zar`, not copied).
    pub source_is_pkg: bool,
    pub format: Format,
    /// The install (macOS: the bundle).
    pub target: PathBuf,
    /// The game's place in it.
    pub data: PathBuf,
    /// The game's bytes (the folder's, the archive's, or a package's files' expanded).
    pub source_bytes: u64,
    /// The bytes the install needs (an estimate for Compact from a folder), the program's included.
    pub needed: u64,
    /// The free bytes at the target's drive.
    pub free: Option<u64>,
}

impl Plan {
    /// Why the install cannot go ahead, if so (no room, already there, the source inside it).
    pub fn problem(&self) -> Option<String> {
        if self.target.exists() {
            return Some(format!("{} is there already. Uninstall it first, or choose another place.", self.target.display()));
        }
        if self.target.starts_with(&self.source) {
            return Some("The install cannot go inside the game's own folder.".into());
        }
        match self.free {
            Some(f) if f < self.needed + MARGIN => Some(format!("Not enough room: the install needs {} and {} is free there (with 1 GB kept free).", crate::gb(self.needed), crate::gb(f))),
            _ => None,
        }
    }
}

/// The game's bytes (folder or archive; reads the whole folder tree: off the UI thread). A
/// package's are its files' sizes, as they are written into the install's `.zar`: its own size
/// says little, its blocks being compressed differently.
pub fn source_bytes(g: &Game) -> io::Result<u64> {
    if g.source.is_pkg() {
        g.source.files_under("").iter().map(|f| g.source.len(f)).sum()
    } else if g.source.is_archive() {
        Ok(std::fs::metadata(g.source.path())?.len())
    } else {
        dsconfig::zar::folder_size(&g.app).map(|(_, b)| b)
    }
}

/// The plan for installing `g` in `parent` as `format` (a game from an archive is always
/// Compact: a `.zar` is copied, a `.pkg`'s files written into one). `source_bytes` and
/// `runtime_bytes` as measured.
pub fn plan(g: &Game, parent: &Path, format: Format, source_bytes: u64, runtime_bytes: u64) -> Plan {
    let name = game_name(g);
    let archive = g.source.is_archive();
    let pkg = g.source.is_pkg();
    let format = if archive { Format::Compact } else { format };
    let target = target_in(parent, &name, &g.id);
    let data_bytes = match (format, archive && !pkg) {
        (Format::Compact, false) => (source_bytes as f64 * COMPACT_SHARE) as u64,
        _ => source_bytes,
    };
    Plan {
        data: data_in(&target, format),
        name,
        id: g.id.clone(),
        source: g.source.path().to_path_buf(),
        source_is_archive: archive,
        source_is_pkg: pkg,
        format,
        free: free_space(&target),
        target,
        source_bytes,
        needed: data_bytes + runtime_bytes,
    }
}

/// The bytes of files and folders (the program files).
pub fn bytes_of(files: &[PathBuf]) -> u64 {
    files.iter().map(|f| if f.is_dir() { dsconfig::zar::folder_size(f).map_or(0, |s| s.1) } else { std::fs::metadata(f).map_or(0, |m| m.len()) }).sum()
}

/// An install's steps, for its progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Program,
    Game,
    Check,
    Menu,
}

impl Step {
    pub fn text(self) -> &'static str {
        match self {
            Step::Program => "Copying PriSm5's program",
            Step::Game => "Copying the game",
            Step::Check => "Checking the installed game",
            Step::Menu => "Making the menu entry",
        }
    }
}

/// An install as recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installed {
    pub name: String,
    pub id: String,
    pub target: PathBuf,
    pub data: PathBuf,
    pub format: Format,
    /// The game's program in the install.
    pub program: PathBuf,
    /// The menu entry's files outside the install (the .desktop file and icon, the shortcut).
    pub menu: Vec<PathBuf>,
}

impl Installed {
    fn record_text(&self) -> String {
        let mut t = format!(
            "# A game installed by PriSm5's setup app; written by it\nname = {}\nid = {}\ntarget = {}\ndata = {}\nformat = {}\nprogram = {}\n",
            self.name,
            self.id,
            self.target.display(),
            self.data.display(),
            self.format.word(),
            self.program.display()
        );
        for m in &self.menu {
            t.push_str(&format!("menu = {}\n", m.display()));
        }
        t
    }

    fn from_record(path: &Path) -> Option<Installed> {
        let kv = dsconfig::paths::read_kv(path);
        let get = |k: &str| kv.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone());
        Some(Installed {
            name: get("name")?,
            id: get("id")?,
            target: PathBuf::from(get("target")?),
            data: PathBuf::from(get("data")?),
            format: if get("format").as_deref() == Some("folder") { Format::Folder } else { Format::Compact },
            program: PathBuf::from(get("program")?),
            menu: kv.iter().filter(|(k, _)| k == "menu").map(|(_, v)| PathBuf::from(v)).collect(),
        })
    }

    /// The install's size on disk.
    pub fn size(&self) -> u64 {
        dsconfig::zar::folder_size(&self.target).map_or(0, |s| s.1)
    }

    /// The command that plays it: its own program with its game.
    pub fn command(&self) -> std::process::Command {
        let mut c = std::process::Command::new(&self.program);
        c.arg("--app").arg(&self.data);
        if let Some(d) = self.program.parent() {
            c.current_dir(d);
        }
        if cfg!(target_os = "macos") {
            c.env("ROSETTA_ADVERTISE_AVX", "1");
        }
        c
    }
}

/// The installs recorded (those whose folder is still there), by name.
pub fn installed(places: &Places) -> Vec<Installed> {
    let mut v: Vec<Installed> = std::fs::read_dir(&places.records)
        .map(|rd| rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "txt")).filter_map(|e| Installed::from_record(&e.path())).filter(|i| i.target.exists()).collect())
        .unwrap_or_default();
    v.sort_by(|a, b| a.name.cmp(&b.name));
    v
}

/// The install of title `id`, if any.
pub fn installed_game(places: &Places, id: &str) -> Option<Installed> {
    installed(places).into_iter().find(|i| i.id == id)
}

fn record_path(places: &Places, id: &str) -> PathBuf {
    places.records.join(format!("{}.txt", id_name(id)))
}

/// Copies the folder `from` into `to`, regular files and folders only (a link is refused),
/// `progress(bytes)` told after each piece; false from it stops with `Interrupted`.
fn copy_tree(from: &Path, to: &Path, done: &mut u64, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<()> {
    std::fs::create_dir_all(to)?;
    let mut entries: Vec<_> = std::fs::read_dir(from)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let ty = e.file_type()?;
        let dst = to.join(e.file_name());
        if ty.is_symlink() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{} is a link; the install copies files only", e.path().display())));
        } else if ty.is_dir() {
            copy_tree(&e.path(), &dst, done, progress)?;
        } else {
            copy_file(&e.path(), &dst, done, progress)?;
        }
    }
    Ok(())
}

/// Copies a file in 8 MiB pieces (progress and cancel between them), its permissions kept.
fn copy_file(from: &Path, to: &Path, done: &mut u64, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<()> {
    use std::io::{Read, Write};
    let mut src = std::fs::File::open(from)?;
    let mut dst = std::fs::File::create(to)?;
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
        *done += n as u64;
        if !progress(*done) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
        }
    }
    dst.flush()?;
    std::fs::set_permissions(to, std::fs::metadata(from)?.permissions())?;
    Ok(())
}

#[cfg(unix)]
fn make_executable(p: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755))
}
#[cfg(not(unix))]
fn make_executable(_: &Path) -> io::Result<()> {
    Ok(())
}

/// Text for XML (Info.plist).
fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// The bundle's Info.plist.
fn info_plist(name: &str, id: &str, version: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleName</key><string>{n}</string>
	<key>CFBundleDisplayName</key><string>{n}</string>
	<key>CFBundleIdentifier</key><string>io.github.andrewrduncan.prism5.game.{id}</string>
	<key>CFBundleExecutable</key><string>launch</string>
	<key>CFBundleIconFile</key><string>icon</string>
	<key>CFBundlePackageType</key><string>APPL</string>
	<key>CFBundleShortVersionString</key><string>{v}</string>
	<key>CFBundleVersion</key><string>{v}</string>
	<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
	<key>LSApplicationCategoryType</key><string>public.app-category.games</string>
	<key>LSMinimumSystemVersion</key><string>13.0</string>
	<key>NSHighResolutionCapable</key><true/>
	<key>LSEnvironment</key>
	<dict>
		<key>ROSETTA_ADVERTISE_AVX</key><string>1</string>
	</dict>
</dict>
</plist>
"#,
        n = xml(name),
        id = id_name(id).to_ascii_lowercase(),
        v = xml(version)
    )
}

/// The bundle's executable: the bundled program with the bundled game.
fn mac_launcher(data_name: &str) -> String {
    format!("#!/bin/sh\n# Starts the game with PriSm5 (written by PriSm5's setup app).\nhere=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\nexport ROSETTA_ADVERTISE_AVX=1\nexec \"$here/prism5\" --app \"$here/../Resources/{data_name}\" \"$@\"\n")
}

/// A value of a .desktop file's Exec key, quoted (the spec's rules).
fn desktop_arg(p: &Path) -> String {
    let s = p.display().to_string();
    let escaped: String = s.chars().flat_map(|c| match c {
        '"' | '`' | '$' | '\\' => vec!['\\', c],
        c => vec![c],
    }).collect();
    format!("\"{}\"", escaped.replace('%', "%%"))
}

fn desktop_entry(name: &str, program: &Path, data: &Path, icon: &str) -> String {
    let name = name.replace(['\n', '\r'], " ");
    format!(
        "[Desktop Entry]\nType=Application\nName={name}\nComment=Played with PriSm5\nExec={} --app {}\nPath={}\nIcon={icon}\nTerminal=false\nCategories=Game;\n",
        desktop_arg(program),
        desktop_arg(data),
        program.parent().map(|d| d.display().to_string()).unwrap_or_default()
    )
}

/// A Start menu shortcut, made by Windows' own shell object through PowerShell.
#[cfg(windows)]
fn make_shortcut(lnk: &Path, program: &Path, args: &str, dir: &Path, icon: Option<&Path>, desc: &str) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    let q = |s: &str| format!("'{}'", s.replace('\'', "''"));
    let mut script = format!(
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut({}); $s.TargetPath = {}; $s.Arguments = {}; $s.WorkingDirectory = {}; $s.Description = {};",
        q(&lnk.display().to_string()),
        q(&program.display().to_string()),
        q(args),
        q(&dir.display().to_string()),
        q(desc)
    );
    if let Some(i) = icon {
        script.push_str(&format!(" $s.IconLocation = {};", q(&format!("{},0", i.display()))));
    }
    script.push_str(" $s.Save()");
    // (CREATE_NO_WINDOW: no console flashes up.)
    let out = std::process::Command::new("powershell.exe").args(["-NoProfile", "-NonInteractive", "-Command", &script]).creation_flags(0x0800_0000).output()?;
    if out.status.success() && lnk.is_file() {
        Ok(())
    } else {
        Err(io::Error::other(format!("the shortcut could not be made: {}", String::from_utf8_lossy(&out.stderr).trim())))
    }
}

/// Installs per `plan`, with this system's program files and places. `progress(step, done,
/// total)` returns false to cancel. `check(data)` checks the installed game (the game's check;
/// tests stand in). On Err nothing of the install is left.
pub fn install(plan: &Plan, runtime: &[PathBuf], places: &Places, progress: &dyn Fn(Step, u64, u64) -> bool, check: &dyn Fn(&Path) -> Result<(), String>) -> Result<Installed, String> {
    if let Some(p) = plan.problem() {
        return Err(p);
    }
    let parent = plan.target.parent().ok_or("The install's place has no parent folder.")?;
    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let leaf = plan.target.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let staging = parent.join(format!(".{leaf}.installing"));
    let _ = std::fs::remove_dir_all(&staging);
    let mut made_menu: Vec<PathBuf> = Vec::new();
    let r = (|| -> Result<Installed, String> {
        let io = |what: &Path, e: io::Error| if e.kind() == io::ErrorKind::Interrupted { "The install was cancelled.".to_string() } else { format!("{}: {e}", what.display()) };
        // The program.
        let bin = bin_dir(&staging);
        std::fs::create_dir_all(&bin).map_err(|e| io(&bin, e))?;
        std::fs::create_dir_all(res_dir(&staging)).map_err(|e| io(&staging, e))?;
        let total = bytes_of(runtime);
        let mut done = 0u64;
        for f in runtime {
            let dst = bin.join(f.file_name().unwrap_or_default());
            let mut p = |d: u64| progress(Step::Program, d, total);
            if f.is_dir() { copy_tree(f, &dst, &mut done, &mut p) } else { copy_file(f, &dst, &mut done, &mut p) }.map_err(|e| io(f, e))?;
        }
        let program_name = runtime.first().and_then(|f| f.file_name()).ok_or("No program to install.")?.to_owned();
        // The game.
        let data_rel = plan.data.strip_prefix(&plan.target).map_err(|_| "The game's place is not in the install.")?.to_path_buf();
        let data = staging.join(&data_rel);
        let mut done = 0u64;
        match (plan.format, plan.source_is_archive && !plan.source_is_pkg) {
            (Format::Compact, false) => {
                let threads = dsconfig::convert::default_threads();
                let src = dsconfig::zar::Source::open(&plan.source).map_err(|e| io(&plan.source, e))?;
                dsconfig::zar::write_source(&src, &data, dsconfig::zar::LEVEL, threads, &|d, t| progress(Step::Game, d, t)).map_err(|e| io(&plan.source, e))?;
            }
            (_, true) => copy_file(&plan.source, &data, &mut done, &mut |d| progress(Step::Game, d, plan.source_bytes)).map_err(|e| io(&plan.source, e))?,
            (Format::Folder, false) => copy_tree(&plan.source, &data, &mut done, &mut |d| progress(Step::Game, d, plan.source_bytes)).map_err(|e| io(&plan.source, e))?,
        }
        // The icon, the bundle's files, the marker.
        let icon = dsconfig::zar::Source::open(&plan.source).ok().and_then(|s| s.read("sce_sys/icon0.png").ok()).filter(|p| crate::icon::png_size(p).is_some());
        let res = res_dir(&staging);
        let icon_file = if cfg!(target_os = "macos") {
            icon.as_deref().and_then(crate::icon::icns).map(|b| (res.join("icon.icns"), b))
        } else if cfg!(windows) {
            icon.as_deref().and_then(crate::icon::ico).map(|b| (res.join("icon.ico"), b))
        } else {
            icon.clone().map(|b| (res.join("icon.png"), b))
        };
        if let Some((p, b)) = &icon_file {
            std::fs::write(p, b).map_err(|e| io(p, e))?;
        }
        if cfg!(target_os = "macos") {
            let version = env!("CARGO_PKG_VERSION");
            let plist = staging.join("Contents").join("Info.plist");
            std::fs::write(&plist, info_plist(&plan.name, &plan.id, version)).map_err(|e| io(&plist, e))?;
            let launch = bin.join("launch");
            std::fs::write(&launch, mac_launcher(&data_rel.file_name().unwrap_or_default().to_string_lossy())).map_err(|e| io(&launch, e))?;
            make_executable(&launch).map_err(|e| io(&launch, e))?;
            let _ = std::fs::write(staging.join("Contents").join("PkgInfo"), "APPL????");
        }
        let marker = res.join(MARKER);
        std::fs::write(&marker, format!("# Installed by PriSm5's setup app\nid = {}\nsource = {}\n", plan.id, plan.source.display())).map_err(|e| io(&marker, e))?;
        if !progress(Step::Check, 0, 1) {
            return Err("The install was cancelled.".into());
        }
        // In place, then checked there.
        std::fs::rename(&staging, &plan.target).map_err(|e| io(&plan.target, e))?;
        check(&plan.data).map_err(|e| format!("The installed game did not pass its check: {e}"))?;
        // The menu entry.
        progress(Step::Menu, 0, 1);
        let program = bin_dir(&plan.target).join(&program_name);
        let installed_icon = icon_file.as_ref().map(|(p, _)| res_dir(&plan.target).join(p.file_name().unwrap_or_default()));
        if let (Some(menu), false) = (&places.menu, cfg!(target_os = "macos")) {
            std::fs::create_dir_all(menu).map_err(|e| io(menu, e))?;
            if cfg!(windows) {
                let lnk = menu.join(format!("{}.lnk", file_name(&plan.name, &id_name(&plan.id))));
                #[cfg(windows)]
                {
                    let args = format!("--app \"{}\"", plan.data.display());
                    made_menu.push(lnk.clone());
                    make_shortcut(&lnk, &program, &args, &plan.target, installed_icon.as_deref(), &format!("{} (PriSm5)", plan.name)).map_err(|e| io(&lnk, e))?;
                }
                #[cfg(not(windows))]
                let _ = lnk;
            } else {
                let icon_name = format!("prism5-{}", id_name(&plan.id).to_ascii_lowercase());
                let mut icon_ref = installed_icon.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                if let (Some(icons), Some(png)) = (&places.icons, &icon) {
                    if let Some((w, h)) = crate::icon::png_size(png) {
                        let dir = icons.join(format!("{w}x{h}")).join("apps");
                        let f = dir.join(format!("{icon_name}.png"));
                        std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&f, png)).map_err(|e| io(&f, e))?;
                        made_menu.push(f);
                        icon_ref = icon_name.clone();
                    }
                }
                let desktop = menu.join(format!("{icon_name}.desktop"));
                made_menu.push(desktop.clone());
                std::fs::write(&desktop, desktop_entry(&plan.name, &program, &plan.data, &icon_ref)).map_err(|e| io(&desktop, e))?;
                make_executable(&desktop).map_err(|e| io(&desktop, e))?;
            }
        }
        #[cfg(target_os = "macos")]
        {
            // (Finder and Launchpad learn of the new app now rather than at their next scan.)
            let _ = std::process::Command::new("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister").arg("-f").arg(&plan.target).output();
        }
        let inst = Installed { name: plan.name.clone(), id: plan.id.clone(), target: plan.target.clone(), data: plan.data.clone(), format: plan.format, program, menu: made_menu.clone() };
        let rec = record_path(places, &plan.id);
        std::fs::create_dir_all(&places.records).and_then(|_| std::fs::write(&rec, inst.record_text())).map_err(|e| io(&rec, e))?;
        Ok(inst)
    })();
    if r.is_err() {
        // Nothing half-made: the staging folder, the install moved into place, its menu files.
        let _ = std::fs::remove_dir_all(&staging);
        if res_dir(&plan.target).join(MARKER).is_file() {
            let _ = std::fs::remove_dir_all(&plan.target);
        }
        for m in &made_menu {
            let _ = std::fs::remove_file(m);
        }
    }
    r
}

/// Uninstall: the install's folder (only with its marker) and its menu entry's files, and its
/// record. Saves and settings stay: refused while one of `saves`
/// (`uninstall::chosen_save_folders`) is the install's folder or inside it.
pub fn uninstall(i: &Installed, places: &Places, saves: &[PathBuf]) -> Result<(), String> {
    if i.target.exists() {
        if let Some(s) = saves.iter().find(|s| s.is_dir() && crate::cachemove::inside(s, &i.target)) {
            return Err(format!("your saves are in {}, inside the game's folder. Move them out or choose another saves folder first.", s.display()));
        }
        if !res_dir(&i.target).join(MARKER).is_file() {
            return Err(format!("{} does not look like an install made by PriSm5 ({MARKER} is missing); it was left alone.", i.target.display()));
        }
        std::fs::remove_dir_all(&i.target).map_err(|e| format!("{}: {e}", i.target.display()))?;
    }
    for m in &i.menu {
        if m.exists() {
            std::fs::remove_file(m).map_err(|e| format!("{}: {e}", m.display()))?;
        }
    }
    let rec = record_path(places, &i.id);
    if rec.exists() {
        std::fs::remove_file(&rec).map_err(|e| format!("{}: {e}", rec.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("setup-core-install-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A small game folder that passes the game's check (no profile: param.json, a plain ELF
    /// executable), with an icon and some data.
    fn fake_game(dir: &Path) -> Game {
        let app = dir.join("PPSA77777-app0");
        std::fs::create_dir_all(app.join("sce_sys")).unwrap();
        std::fs::create_dir_all(app.join("sce_module")).unwrap();
        std::fs::create_dir_all(app.join("data")).unwrap();
        std::fs::write(app.join("sce_sys/param.json"), r#"{"titleId":"PPSA77777","contentVersion":"01.000.000","localizedParameters":{"defaultLanguage":"en-US","en-US":{"titleName":"Test: Game/One"}}}"#).unwrap();
        let mut elf = b"\x7fELF\x02\x01\x01".to_vec();
        elf.resize(4096, 0);
        std::fs::write(app.join("eboot.bin"), elf).unwrap();
        let mut rgb = Vec::new();
        for i in 0..64 * 64 {
            rgb.extend_from_slice(&[(i % 256) as u8, 40, 90]);
        }
        std::fs::write(app.join("sce_sys/icon0.png"), crate::png::rgb(64, 64, &rgb)).unwrap();
        std::fs::write(app.join("data/level.bin"), b"some level data ".repeat(100_000)).unwrap();
        dsconfig::game::check(&app).expect("the fake game passes the check")
    }

    fn places(dir: &Path) -> Places {
        Places { recommended: dir.join("Installs"), menu: Some(dir.join("menu")), icons: Some(dir.join("icons")), records: dir.join("records") }
    }

    fn program(dir: &Path) -> Vec<PathBuf> {
        let p = dir.join("bin").join(dsconfig::paths::GAME_EXE);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, "#!/bin/sh\n").unwrap();
        vec![p]
    }

    fn check(data: &Path) -> Result<(), String> {
        dsconfig::game::check(data).map(|_| ()).map_err(|e| e.to_string())
    }

    #[test]
    fn names() {
        assert_eq!(file_name("Demon's Souls", "X"), "Demon's Souls");
        assert_eq!(file_name("Test: Game/One?", "X"), "Test Game One");
        assert_eq!(file_name("  ..con..  ", "PPSA1"), "PPSA1");
        assert_eq!(file_name("COM1", "PPSA1"), "PPSA1");
        assert_eq!(file_name("\u{1}\u{2}", "PPSA1"), "PPSA1");
        assert_eq!(file_name(&"a".repeat(200), "X").len(), 80);
        assert_eq!(id_name("PPSA/0134 1"), "PPSA01341");
    }

    #[test]
    fn compact_install_and_uninstall() {
        let d = tmp("compact");
        let g = fake_game(&d.join("dump"));
        let pl = places(&d);
        let rt = program(&d);
        let src_before = dsconfig::zar::folder_size(&g.app).unwrap();
        let plan = plan(&g, &pl.recommended, Format::Compact, source_bytes(&g).unwrap(), bytes_of(&rt));
        assert_eq!(plan.name, "Test: Game/One");
        assert!(plan.problem().is_none(), "{:?}", plan.problem());
        assert!(plan.needed < plan.source_bytes + 4096 + 100);
        let steps = std::sync::Mutex::new(Vec::new());
        let i = install(&plan, &rt, &pl, &|s, _, _| { steps.lock().unwrap().push(s); true }, &check).unwrap();
        assert!(i.data.is_file() && i.data.extension().unwrap() == "zar");
        assert!(dsconfig::game::check(&i.data).is_ok());
        assert!(i.program.is_file());
        assert!(steps.lock().unwrap().contains(&Step::Game));
        // (The dump is left as it was.)
        assert_eq!(dsconfig::zar::folder_size(&g.app).unwrap(), src_before);
        assert_eq!(installed(&pl), vec![i.clone()]);
        assert_eq!(installed_game(&pl, "PPSA77777").as_ref(), Some(&i));
        if cfg!(target_os = "macos") {
            assert!(i.target.ends_with("Test Game One.app"));
            let c = i.target.join("Contents");
            assert!(std::fs::read_to_string(c.join("Info.plist")).unwrap().contains("<string>Test: Game/One</string>"));
            assert!(std::fs::read_to_string(c.join("MacOS/launch")).unwrap().contains("--app \"$here/../Resources/game.zar\""));
            assert_eq!(&std::fs::read(c.join("Resources/icon.icns")).unwrap()[8..12], b"icp6");
            assert!(i.menu.is_empty());
        } else if cfg!(windows) {
            assert!(i.target.ends_with("Test Game One") && i.target.join("icon.ico").is_file());
        } else {
            assert!(i.target.ends_with("PPSA77777"));
            let desktop = std::fs::read_to_string(d.join("menu/prism5-ppsa77777.desktop")).unwrap();
            assert!(desktop.contains("Name=Test: Game/One") && desktop.contains("Icon=prism5-ppsa77777") && desktop.contains("--app \""));
            assert!(d.join("icons/64x64/apps/prism5-ppsa77777.png").is_file());
            assert_eq!(i.menu.len(), 2);
        }
        // Installing again over it is refused.
        let again = super::plan(&g, &pl.recommended, Format::Compact, plan.source_bytes, 0);
        assert!(again.problem().unwrap().contains("there already"));
        uninstall(&i, &pl, &[]).unwrap();
        assert!(!i.target.exists() && i.menu.iter().all(|m| !m.exists()) && installed(&pl).is_empty());
        assert!(g.app.join("eboot.bin").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn package_installs_as_zar() {
        // A `.pkg` game goes in Compact, its files written into the install's `.zar` (not the
        // package copied under that name); the package is left as it was.
        let d = tmp("pkg");
        std::fs::create_dir_all(&d).unwrap();
        let pkg = d.join("Game.pkg");
        let files = ps5pkg::testpkg::write(&pkg).unwrap();
        let before = std::fs::read(&pkg).unwrap();
        let source = dsconfig::zar::Source::open(&pkg).unwrap();
        let g = Game { id: "TEST00001".into(), name: Some("Synthetic".into()), profile: None, modules: Vec::new(), app: pkg.clone(), code: pkg.clone(), source, code_dir: String::new(), version: "01.000.000".into() };
        let pl = places(&d);
        let rt = program(&d);
        let bytes = source_bytes(&g).unwrap();
        assert_eq!(bytes, g.source.files_under("").iter().map(|f| g.source.len(f).unwrap()).sum::<u64>());
        let plan = plan(&g, &pl.recommended, Format::Folder, bytes, 0);
        assert!(plan.format == Format::Compact && plan.source_is_archive && plan.source_is_pkg);
        let i = install(&plan, &rt, &pl, &|_, _, _| true, &|_| Ok(())).unwrap();
        let z = dsconfig::zar::Source::open(&i.data).unwrap();
        assert!(z.is_archive() && !z.is_pkg());
        for (p, data) in &files {
            assert_eq!(&z.read(p).unwrap(), data, "{p}");
        }
        assert!(z.is_file("sce_sys/param.json"));
        assert_eq!(std::fs::read(&pkg).unwrap(), before);
        uninstall(&i, &pl, &[]).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn folder_install() {
        let d = tmp("folder");
        let g = fake_game(&d.join("dump"));
        let pl = places(&d);
        let rt = program(&d);
        let plan = plan(&g, &d.join("Elsewhere"), Format::Folder, source_bytes(&g).unwrap(), bytes_of(&rt));
        let i = install(&plan, &rt, &pl, &|_, _, _| true, &check).unwrap();
        assert!(i.data.join("eboot.bin").is_file() && i.data.join("data/level.bin").is_file());
        assert!(i.size() > plan.source_bytes);
        uninstall(&i, &pl, &[]).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Saves the player keeps in an install's folder stop its uninstall.
    #[test]
    fn saves_in_an_install_stop_its_uninstall() {
        let d = tmp("saves-inside");
        let g = fake_game(&d.join("dump"));
        let pl = places(&d);
        let rt = program(&d);
        let plan = plan(&g, &d.join("Elsewhere"), Format::Folder, source_bytes(&g).unwrap(), bytes_of(&rt));
        let i = install(&plan, &rt, &pl, &|_, _, _| true, &check).unwrap();
        let save = i.target.join("saves/u/T/S/DATA");
        std::fs::create_dir_all(save.parent().unwrap()).unwrap();
        std::fs::write(&save, b"x").unwrap();
        // The per-game root is the folder the games are installed to.
        let user = d.join("user");
        let paths = dsconfig::paths::Paths { layout: dsconfig::paths::Layout::Installed, exe_dir: d.join("bin"), user: user.clone(), cache: user, root: None };
        let saves = crate::uninstall::chosen_save_folders(&paths, &[i.target.parent().unwrap().to_path_buf()]);
        let e = uninstall(&i, &pl, &saves).unwrap_err();
        assert!(e.contains("your saves are in"), "{e}");
        assert!(save.is_file() && i.data.join("eboot.bin").is_file());
        // Saves elsewhere do not.
        uninstall(&i, &pl, &[d.join("user")]).unwrap();
        assert!(!i.target.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cancel_and_failure_leave_nothing() {
        let d = tmp("cancel");
        let g = fake_game(&d.join("dump"));
        let pl = places(&d);
        let rt = program(&d);
        let plan = plan(&g, &pl.recommended, Format::Folder, source_bytes(&g).unwrap(), 0);
        let e = install(&plan, &rt, &pl, &|s, _, _| s != Step::Game, &check).unwrap_err();
        assert!(e.contains("cancelled"), "{e}");
        let left = |p: &Path| std::fs::read_dir(p).map_or(0, |r| r.count());
        assert_eq!(left(&pl.recommended), 0);
        // A check that fails after the copy: the install and its menu entry are removed.
        let e = install(&plan, &rt, &pl, &|_, _, _| true, &|_| Err("no".into())).unwrap_err();
        assert!(e.contains("did not pass its check"), "{e}");
        assert_eq!(left(&pl.recommended), 0);
        assert_eq!(left(&d.join("menu")), 0);
        assert!(installed(&pl).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn no_room_is_refused() {
        let d = tmp("room");
        let g = fake_game(&d.join("dump"));
        let mut plan = plan(&g, &d.join("I"), Format::Compact, 50 << 30, 0);
        plan.free = Some(10 << 30);
        assert!(plan.problem().unwrap().starts_with("Not enough room"));
        assert!(free_space(&d.join("not/yet/there")).is_some());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn uninstall_leaves_a_folder_without_the_marker() {
        let d = tmp("marker");
        let pl = places(&d);
        let target = d.join("Someone's folder");
        std::fs::create_dir_all(&target).unwrap();
        let i = Installed { name: "X".into(), id: "PPSA1".into(), target: target.clone(), data: target.join("game.zar"), format: Format::Compact, program: target.join("prism5"), menu: Vec::new() };
        assert!(uninstall(&i, &pl, &[]).is_err());
        assert!(target.is_dir());
        let _ = std::fs::remove_dir_all(&d);
    }
}
