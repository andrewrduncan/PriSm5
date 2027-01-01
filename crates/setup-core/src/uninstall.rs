//! Uninstall PriSm5 from a Windows PC: what PriSm5 added goes, the saves only when the player says
//! so (issue #19).
//!
//! - Removed: the program files the package holds, by name only (`PACKAGE_FILES`: a player may
//!   have put the package in a folder with other files, even the game's), the prepared shaders,
//!   logs and the game's runtime folders (the cache folder), the settings (the settings folder),
//!   and what the former launcher's updates left beside the programs.
//! - Kept always: the game's folder, its .zar archive or .pkg package (PriSm5 only reads them),
//!   add-on packages ("Add-ons" folders: the player's own), the player's own `nvngx_dlss.dll`
//!   and `nvngx_dlssg.dll`, and the games installed as apps with their records.
//! - Saves (each save folder's saves, the save backups, the PS5 Saves import folder, the trophy
//!   progress): kept unless the player chooses to delete them.
//!
//! The running program's own file cannot be deleted while it runs: it is left, and the player is
//! shown its folder to delete. (A hidden command deleting it after the program closed, as the
//! launcher did until 0.1.9, is the pattern antivirus programs flag as self-deleting malware.)

use crate::cachemove::tree_size;
use dsconfig::paths::{Layout, Paths};
use std::path::{Path, PathBuf};

/// The files a package holds (`scripts\package.ps1`'s allowlist) and those of earlier packages,
/// and the portable layout's marker.
pub const PACKAGE_FILES: &[&str] = &[
    "prism5.exe",
    "prism5-os.exe",
    "README.txt",
    "portable.txt",
    // (The Windows launcher PriSm5 OS replaced, and the program and launcher before the project
    // was renamed PriSm5.)
    "prism5-launcher.exe",
    "regaliant.exe",
    "regaliant-launcher.exe",
    "upscalers/libxess.dll",
    "upscalers/libxess.license.txt",
    "upscalers/libxess.third-party-programs.txt",
    "upscalers/sl.interposer.dll",
    "upscalers/sl.common.dll",
    "upscalers/sl.dlss.dll",
    "upscalers/sl.dlss_g.dll",
    "upscalers/sl.reflex.dll",
    "upscalers/sl.pcl.dll",
    "upscalers/streamline.license.txt",
    "upscalers/streamline.3rd-party-licenses.md",
    "upscalers/amd_fidelityfx_loader_vk.dll",
    "upscalers/amd_fidelityfx_upscaler_vk.dll",
    "upscalers/fidelityfx.license.md",
];

/// Names in the settings folder kept with the saves (unless the player deletes them), as name
/// prefixes: the PS5 import folder is renamed "PS5 Saves (imported <time>)" after an import and
/// holds the player's own decrypted PS5 saves.
const SAVE_ENTRIES: &[&str] = &["saves", "save-backups", "PS5 Saves", "achievements.txt", "save-folder.txt", "save-location.txt"];
/// Of those, the ones that hold saves.
const SAVE_HOLDERS: &[&str] = &["saves", "save-backups", "PS5 Saves"];
/// Add-on packages: the player's own, always kept.
const ADDONS: &str = "Add-ons";
/// The records of the games installed as apps (`install::Places::records`): kept, as the
/// installs are.
const INSTALL_RECORDS: &str = "installed";
/// The former launcher's update folders beside the programs (a name prefix and its marker file
/// inside), and its journal.
const UPDATE_PREFIXES: &[&str] = &[".prism5-update-", ".prism5-backup-", ".prism5-rolled-back-"];
const UPDATE_MARKER: &str = ".prism5-folder";
const UPDATE_JOURNAL: &str = ".prism5-update-journal.txt";

/// Whether this copy can be uninstalled here: an installed or portable copy on Windows (a
/// development checkout is not; the other systems' packages are removed as their system does).
pub fn offered(paths: &Paths) -> bool {
    cfg!(windows) && paths.layout != Layout::Dev
}

#[cfg(windows)]
fn known_folder(id: &windows_sys::core::GUID) -> Option<PathBuf> {
    use windows_sys::Win32::System::Com::CoTaskMemFree;
    use windows_sys::Win32::UI::Shell::{KF_FLAG_DEFAULT, SHGetKnownFolderPath};
    unsafe {
        let mut p: windows_sys::core::PWSTR = std::ptr::null_mut();
        if SHGetKnownFolderPath(id, KF_FLAG_DEFAULT as _, std::ptr::null_mut(), &mut p) != 0 || p.is_null() {
            if !p.is_null() {
                CoTaskMemFree(p as *const _);
            }
            return None;
        }
        let mut n = 0;
        while *p.add(n) != 0 {
            n += 1;
        }
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
        CoTaskMemFree(p as *const _);
        Some(PathBuf::from(s))
    }
}

/// The saves folders of the save folder's other two choices (Documents, Saved Games) that this
/// install used: the one its save-folder.txt names. Another install may keep its saves in the
/// other one, and a folder this install never used is never touched.
pub fn other_save_folders(paths: &Paths) -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::Shell::{FOLDERID_Documents, FOLDERID_SavedGames};
        let used = std::fs::read_to_string(paths.save_folder_record()).unwrap_or_default();
        let used = used.trim().trim_end_matches(['\\', '/']).to_lowercase();
        let mut v = Vec::new();
        if let Some(d) = known_folder(&FOLDERID_Documents) {
            v.push(d.join("My Games").join("Demon's Souls").join("saves"));
        }
        if let Some(d) = known_folder(&FOLDERID_SavedGames) {
            v.push(d.join("Demon's Souls").join("saves"));
        }
        v.retain(|f| !used.is_empty() && f.to_string_lossy().trim_end_matches(['\\', '/']).to_lowercase() == used);
        v
    }
    #[cfg(not(windows))]
    {
        let _ = paths;
        Vec::new()
    }
}

/// The bytes of what Uninstall removes besides the programs: the cache and settings folders.
pub fn data_size(paths: &Paths) -> u64 {
    tree_size(&paths.cache) + if paths.user != paths.cache { tree_size(&paths.user) } else { 0 }
}

/// Removes `p` (a file or a folder with all it holds); failures are collected.
fn remove(p: &Path, failed: &mut Vec<String>) {
    let r = if p.is_dir() { std::fs::remove_dir_all(p) } else { std::fs::remove_file(p) };
    if let Err(e) = r
        && p.exists()
    {
        failed.push(format!("{}: {e}", p.display()));
    }
}

/// Whether entry `name` starts with one of `keep` (case-insensitive).
fn kept_name(name: &str, keep: &[&str]) -> bool {
    keep.iter().any(|k| name.len() >= k.len() && name.is_char_boundary(k.len()) && name[..k.len()].eq_ignore_ascii_case(k))
}

/// Whether `p` must stay whatever folder it is in: a game archive (.zar or .pkg), or one of
/// `games` (the games folder, the games installed as apps) or a folder holding it (a player may
/// have put the games inside PriSm5's own folders).
fn protected(p: &Path, games: &[PathBuf]) -> bool {
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zar") || e.eq_ignore_ascii_case("pkg")) {
        return true;
    }
    // (Game files by what they hold, wherever the games folder is.)
    if p.is_dir() && holds_game(p, 4) {
        return true;
    }
    // (Compared lowercase with one separator: paths may mix / and \.)
    let norm = |q: &Path| q.to_string_lossy().to_lowercase().replace('\\', "/").trim_end_matches('/').to_string();
    games.iter().any(|g| {
        let (g, p) = (norm(g), norm(p));
        g == p || g.starts_with(&format!("{p}/"))
    })
}

/// Whether folder `dir` holds a game's files within `depth` levels: an `eboot.bin`, an `sce_sys`
/// folder or a game archive (.zar or .pkg).
fn holds_game(dir: &Path, depth: u32) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_lowercase();
        let is_dir = e.file_type().is_ok_and(|t| t.is_dir());
        if (!is_dir && (name == "eboot.bin" || name.ends_with(".zar") || name.ends_with(".pkg"))) || (is_dir && name == "sce_sys") {
            return true;
        }
        if is_dir && depth > 1 && holds_game(&e.path(), depth - 1) {
            return true;
        }
    }
    false
}

/// Removes the entries of `dir` except those `keep` names (prefixes) and the protected ones, then
/// `dir` itself when that left it empty.
fn clear_folder(dir: &Path, keep: &[&str], games: &[PathBuf], failed: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if kept_name(&name, keep) || protected(&e.path(), games) {
            continue;
        }
        remove(&e.path(), failed);
    }
    let _ = std::fs::remove_dir(dir);
}

/// Whether any of `places` (folders) holds anything.
fn any_found(places: &[PathBuf]) -> bool {
    places.iter().any(|p| std::fs::read_dir(p).is_ok_and(|mut rd| rd.next().is_some()))
}

/// Whether `p` is one of this layout's own folders: in the installed layout a folder named after
/// the app, in the portable one the `user` folder beside the programs. Nothing else is cleared.
fn ours(paths: &Paths, p: &Path) -> bool {
    match paths.layout {
        Layout::Installed => p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(dsconfig::paths::APP_FOLDER)),
        Layout::Portable => p.parent() == Some(paths.exe_dir.as_path()) && p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("user")),
        Layout::Dev => false,
    }
}

/// The folders that hold saves: the settings folder's (the PS5 import folder by its prefix) and
/// `others` (`other_save_folders`).
fn save_places(paths: &Paths, others: &[PathBuf]) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&paths.user) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if kept_name(&name, SAVE_HOLDERS) && e.file_type().is_ok_and(|t| t.is_dir()) {
                v.push(e.path());
            }
        }
    }
    v.extend(others.iter().cloned());
    v
}

/// Whether this copy has saves (the question about them matters only then).
pub fn saves_found(paths: &Paths) -> bool {
    any_found(&save_places(paths, &other_save_folders(paths)))
}

/// The former launcher's update folders in `install` and its journal, when there.
fn update_leftovers(install: &Path) -> Vec<PathBuf> {
    let ours = |p: &Path| {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        UPDATE_PREFIXES.iter().any(|pre| name.starts_with(pre)) && p.join(UPDATE_MARKER).is_file()
    };
    let mut v: Vec<PathBuf> = std::fs::read_dir(install).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| ours(p)).collect();
    let j = install.join(UPDATE_JOURNAL);
    if j.is_file() {
        v.push(j);
    }
    v
}

/// The folders of saves the player chose a place for, which are never removed nor moved along,
/// wherever they lie: the saves folder picked in Settings with its backups, and the per-game
/// folders in `per_game` (os.txt's), also where that is PriSm5's own folder.
pub fn chosen_save_folders(paths: &Paths, per_game: &[PathBuf]) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(s) = paths.chosen_saves() {
        v.extend(s.parent().map(|p| p.join("save-backups")));
        v.push(s);
    }
    for root in per_game {
        v.push(root.clone());
        v.extend(std::fs::read_dir(root).into_iter().flatten().flatten().map(|e| e.path()).filter(|d| d.join("saves").is_dir()));
    }
    v
}

/// What Uninstall did.
#[derive(Debug, Default)]
pub struct Outcome {
    /// What could not be removed (lines for the player).
    pub failed: Vec<String>,
    /// What was kept on purpose (the saves, the player's DLSS file), as lines for the player.
    pub kept: Vec<String>,
    /// The running program's own file, left for the player to delete once it has closed.
    pub left: Option<PathBuf>,
    /// The folder the programs were in (shown to the player).
    pub folder: PathBuf,
}

/// Uninstalls this copy (`offered`): the saves too when `delete_saves`. The running program's
/// file is left (`Outcome::left`). `games` (the games folder, the games installed as apps,
/// `chosen_save_folders`) are never touched. Refused while a game runs, however it was started: it has these files open.
pub fn uninstall(paths: &Paths, delete_saves: bool, games: &[PathBuf]) -> Result<Outcome, String> {
    if crate::launch::game_running() {
        return Err(crate::launch::GAME_RUNS.into());
    }
    let own = std::env::current_exe().ok();
    let mut o = perform(paths, &other_save_folders(paths), delete_saves, own.as_deref(), games);
    // (Steam entries that start PriSm5 OS would point at a program that is gone.)
    use crate::steam;
    let configs: Vec<PathBuf> = steam::installs().iter().flat_map(|i| steam::users(&i.root)).map(|u| u.config).collect();
    if steam::is_running() {
        if steam::any_under(&configs, &paths.exe_dir) {
            o.kept.push("Games added to Steam are still in its library, because Steam is open: remove them there.".into());
        }
    } else if let Err(e) = steam::remove_under(&configs, &paths.exe_dir) {
        o.failed.push(e);
    }
    Ok(o)
}

/// The removal itself (`others`: `other_save_folders`; `own`: the running program, left).
fn perform(paths: &Paths, others: &[PathBuf], delete_saves: bool, own: Option<&Path>, games: &[PathBuf]) -> Outcome {
    let (user, cache) = (&paths.user, &paths.cache);
    let mut failed = Vec::new();
    // Prepared shaders, logs, the runtime folders (add-ons kept).
    if ours(paths, cache) && cache != user {
        clear_folder(cache, &[ADDONS], games, &mut failed);
    }
    // (Games installed as apps stay where they are, with their records, so that PriSm5 installed
    // again knows them: `install::Places`.)
    let installs = any_found(&[user.join(INSTALL_RECORDS)]);
    // Settings, and the saves when asked (add-ons and the install records kept).
    if ours(paths, user) {
        let mut keep = vec![ADDONS, INSTALL_RECORDS];
        if !delete_saves {
            keep.extend_from_slice(SAVE_ENTRIES);
        }
        clear_folder(user, &keep, games, &mut failed);
    }
    if delete_saves {
        for f in others {
            if f.is_dir() && !protected(f, games) {
                remove(f, &mut failed);
                // (The backups the game keeps beside them, then their "Demon's Souls" folder
                // when nothing else is in it.)
                if let Some(parent) = f.parent() {
                    let backups = parent.join("save-backups");
                    if backups.is_dir() && !protected(&backups, games) {
                        remove(&backups, &mut failed);
                    }
                    let _ = std::fs::remove_dir(parent);
                }
            }
        }
    }
    // The program files, by name (the running one left).
    let own_name = own.filter(|o| o.parent().is_some_and(|d| same_folder(d, &paths.exe_dir))).and_then(|o| o.file_name()).map(|n| n.to_string_lossy().to_lowercase());
    let mut left = None;
    for f in PACKAGE_FILES {
        let p = paths.exe_dir.join(f);
        if !p.is_file() {
            continue;
        }
        if own_name.as_deref() == Some(f.to_lowercase().as_str()) {
            left = Some(p);
            continue;
        }
        remove(&p, &mut failed);
    }
    for p in update_leftovers(&paths.exe_dir) {
        remove(&p, &mut failed);
    }
    let up = paths.exe_dir.join("upscalers");
    // (A download of NVIDIA's files that never finished.)
    for f in [DLSS_FILE, DLSS_FG_FILE] {
        let part = up.join(format!("{f}.part"));
        if part.is_file() {
            remove(&part, &mut failed);
        }
    }
    let _ = std::fs::remove_dir(&up);
    let mut kept = Vec::new();
    if !delete_saves {
        let places: Vec<PathBuf> = save_places(paths, others).into_iter().filter(|p| any_found(std::slice::from_ref(p))).collect();
        if let Some(p) = places.iter().find(|p| others.contains(p)).or(places.first()) {
            kept.push(format!("Your saves are kept in {}.", p.display()));
        }
    }
    if installs {
        kept.push("Games installed as apps stay, with their menu entries.".to_string());
    }
    if up.join(DLSS_FILE).is_file() || up.join(DLSS_FG_FILE).is_file() {
        kept.push(format!("Your own DLSS files are kept in {}.", up.display()));
    }
    Outcome { failed, kept, left, folder: paths.exe_dir.clone() }
}

/// NVIDIA's DLSS files a player may have put in the upscalers folder (PriSm5 no longer fetches
/// them): theirs, never deleted.
const DLSS_FILE: &str = "nvngx_dlss.dll";
const DLSS_FG_FILE: &str = "nvngx_dlssg.dll";

fn same_folder(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A portable install in a temporary folder: everything PriSm5 adds goes, the saves only
    /// when asked, while add-ons, the player's DLSS file, a game folder, an archive, another
    /// file beside the programs and the running program stay.
    #[test]
    fn removes_only_its_own() {
        let root = std::env::temp_dir().join(format!("prism5-uninstall-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let put = |p: &str| {
            let f = root.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"x").unwrap();
        };
        let programs = ["prism5.exe", "prism5-os.exe", "prism5-launcher.exe", "README.txt", "portable.txt", "upscalers/libxess.dll", "upscalers/nvngx_dlss.dll", "upscalers/nvngx_dlss.dll.part", "upscalers/sl.dlss.dll"];
        // (Inside the settings folder too: the renamed PS5 import folder, an archive and the game
        // folder PriSm5 uses, which a player may have put there.)
        let data = [
            "user/pcsettings.txt",
            "user/shaders/a.bin",
            "user/logs/x/prism5.log",
            "user/saves/u/SAVEDATA0PlayerProfile0/USR-DATA",
            "user/save-backups/b",
            "user/Add-ons/pkg",
            "user/PS5 Saves (imported 20261125-120000)/SAVEDATA0PlayerProfile0/USR-DATA",
            "user/mygame.zar",
            "user/library/readme.txt",
            "user/games/PPSA01341-app0/eboot.bin",
            "user/installed/PPSA01341.txt",
        ];
        let others = ["PPSA01341-app0/eboot.bin", "game.zar", "notes.txt", ".prism5-backup-0.1.9/.prism5-folder", ".prism5-update-journal.txt", ".prism5-update-x/keep.txt"];
        for f in programs.iter().chain(&data).chain(&others) {
            put(f);
        }
        std::fs::write(root.join("user/game.txt"), b"x").unwrap();
        let games = vec![root.join("user/library")];
        let own = root.join("prism5-os.exe");
        let paths = Paths::for_exe(&own);
        assert_eq!(paths.layout, Layout::Portable);
        // (A save folder choice stands in for Documents' inside the test's own folder: the PC's
        // own folders are never touched by a test. Its backups beside it go with it.)
        put("docs/My Games/Demon's Souls/saves/u/SAVEDATA0PlayerProfile0/USR-DATA");
        put("docs/My Games/Demon's Souls/save-backups/b");
        let others = vec![root.join("docs/My Games/Demon's Souls/saves")];
        assert!(any_found(&save_places(&paths, &others)));
        let o = perform(&paths, &others, false, Some(&own), &games);
        assert!(o.failed.is_empty(), "{:?}", o.failed);
        assert_eq!(o.left.as_deref(), Some(own.as_path()));
        let gone = [
            "prism5.exe",
            "prism5-launcher.exe",
            "README.txt",
            "portable.txt",
            "upscalers/libxess.dll",
            "upscalers/sl.dlss.dll",
            "upscalers/nvngx_dlss.dll.part",
            "user/pcsettings.txt",
            "user/shaders",
            "user/logs",
            "user/game.txt",
            ".prism5-backup-0.1.9",
            ".prism5-update-journal.txt",
        ];
        for g in gone {
            assert!(!root.join(g).exists(), "{g} left");
        }
        // (A folder of an update's name without its marker is not the update's.)
        let always = ["upscalers/nvngx_dlss.dll", "user/Add-ons/pkg", "user/installed/PPSA01341.txt", "user/mygame.zar", "user/library/readme.txt", "user/games/PPSA01341-app0/eboot.bin", "PPSA01341-app0/eboot.bin", "game.zar", "notes.txt", "prism5-os.exe", ".prism5-update-x/keep.txt"];
        for stays in always.iter().chain(&["user/saves/u/SAVEDATA0PlayerProfile0/USR-DATA", "user/save-backups/b", "user/PS5 Saves (imported 20261125-120000)/SAVEDATA0PlayerProfile0/USR-DATA"]) {
            assert!(root.join(stays).exists(), "{stays} removed");
        }
        assert_eq!(o.kept.len(), 3, "{:?}", o.kept);
        assert!(o.kept[0].contains("docs"), "the note names the save folder in use: {:?}", o.kept);
        // Then the saves too; add-ons, archives and the game's files still stay.
        assert!(root.join("docs/My Games/Demon's Souls/saves/u/SAVEDATA0PlayerProfile0/USR-DATA").exists());
        let o = perform(&paths, &others, true, Some(&own), &games);
        assert!(o.failed.is_empty(), "{:?}", o.failed);
        for gone in ["user/saves", "user/save-backups", "user/PS5 Saves (imported 20261125-120000)", "docs/My Games/Demon's Souls"] {
            assert!(!root.join(gone).exists(), "{gone} left");
        }
        for stays in always {
            assert!(root.join(stays).exists(), "{stays} removed");
        }
        // A settings folder with only its record of the save folder has no saves.
        std::fs::create_dir_all(root.join("user")).unwrap();
        std::fs::write(root.join("user/save-folder.txt"), b"x").unwrap();
        assert!(!any_found(&save_places(&paths, &[])));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Saves the player keeps in PriSm5's own folders by their own choice stay: the folder picked
    /// in Settings in the cache folder, and per-game folders directly in the settings folder.
    #[test]
    fn chosen_saves_stay_wherever_they_are() {
        let root = std::env::temp_dir().join(format!("prism5-uninstall-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let app = dsconfig::paths::APP_FOLDER;
        let paths = Paths { layout: Layout::Installed, exe_dir: root.join("bin"), user: root.join("roaming").join(app), cache: root.join("local").join(app), root: None };
        let put = |f: PathBuf| {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"x").unwrap();
        };
        let (save, backup, game) = (paths.cache.join("saves/u/T/S/DATA"), paths.cache.join("save-backups/u/T/S/1/DATA"), paths.user.join("A Game/saves/u/T/S/DATA"));
        for f in [&save, &backup, &game, &paths.cache.join("shaders/a.bin"), &paths.user.join("pcsettings.txt")] {
            put(f.clone());
        }
        std::fs::write(paths.save_location_record(), format!("{}\n", paths.cache.display())).unwrap();
        let keep = chosen_save_folders(&paths, std::slice::from_ref(&paths.user));
        for delete_saves in [false, true] {
            let o = perform(&paths, &[], delete_saves, None, &keep);
            assert!(o.failed.is_empty(), "{:?}", o.failed);
            assert!(save.is_file() && backup.is_file() && game.is_file(), "saves removed ({delete_saves})");
        }
        assert!(!paths.cache.join("shaders").exists() && !paths.user.join("pcsettings.txt").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_package_lists_both_programs() {
        assert!(PACKAGE_FILES.contains(&"prism5-os.exe") && PACKAGE_FILES.contains(&"prism5.exe"));
        assert!(!PACKAGE_FILES.iter().any(|f| f.ends_with(DLSS_FILE) || f.ends_with(DLSS_FG_FILE)));
    }
}
