//! The save folder (Game & Controls: Save Folder) and the import of saves made elsewhere, both
//! applied when the port starts: the title keeps its saves open while it runs.
//!
//! A changed folder that holds no saves of this game gets a copy of its saves in the folder used
//! before (save-folder.txt in the settings' folder names it), so the progress moves along; the
//! old folder is left as it was. Then the saves a player copied into the save folder in another
//! layout (another program's `_SaveData`, a title's folder without the user folder above it:
//! `dsconfig::saves::misplaced`) are imported and their folder renamed "<name> (imported
//! <time>)". Import PS5 Saves takes the saves in the folder "PS5 Saves" (`import_dir`): a
//! decrypted PS5 save or another program's save folder (`dsconfig::saves`), keeps the saves it
//! replaces in save-backups, and renames the folder when done.

use std::path::{Path, PathBuf};

/// The Save Folder choice's options.
pub const FOLDERS: [&str; 3] = ["Game Folder", "Documents", "Saved Games"];
/// The folder the import reads (`import_dir`).
pub const IMPORT_DIR: &str = "PS5 Saves";

/// Where the import looks: the settings folder (Windows development uses the checkout root).
pub fn import_dir(paths: &dsconfig::paths::Paths) -> PathBuf {
    import_root(paths).join(IMPORT_DIR)
}
#[cfg(windows)]
fn import_root(paths: &dsconfig::paths::Paths) -> &Path {
    paths.root.as_deref().unwrap_or(&paths.user)
}
#[cfg(unix)]
fn import_root(paths: &dsconfig::paths::Paths) -> &Path { &paths.user }

/// The login user's directory (`savedata`: saves/<user>/<title>/).
fn user() -> String {
    crate::hle::libs::app::USER_ID.to_string()
}

#[cfg(windows)]
fn known_folder(id: &windows::core::GUID) -> Option<PathBuf> {
    use windows::Win32::UI::Shell::{KF_FLAG_DEFAULT, SHGetKnownFolderPath};
    unsafe {
        let p = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None).ok()?;
        let s = p.to_string().ok();
        windows::Win32::System::Com::CoTaskMemFree(Some(p.0 as *const _));
        s.map(PathBuf::from)
    }
}

/// The saves' folder of a Save Folder option (0, or a known folder Windows does not give: the
/// port's own, `port`).
#[cfg(windows)]
pub fn folder(option: u32, port: &Path) -> PathBuf {
    use windows::Win32::UI::Shell::{FOLDERID_Documents, FOLDERID_SavedGames};
    let port = port.to_path_buf();
    match option {
        1 => known_folder(&FOLDERID_Documents).map(|d| d.join("My Games").join("Demon's Souls").join("saves")).unwrap_or(port),
        2 => known_folder(&FOLDERID_SavedGames).map(|d| d.join("Demon's Souls").join("saves")).unwrap_or(port),
        _ => port,
    }
}

/// Whether a game's folder (`<saves>/<user>/<title>`) holds a save.
fn has_game_saves(game: &Path) -> bool {
    std::fs::read_dir(game).is_ok_and(|mut d| d.any(|e| e.is_ok_and(|e| e.file_type().is_ok_and(|t| t.is_dir()) && !e.file_name().to_string_lossy().starts_with('.'))))
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<u64> {
    if !crate::platform::files::import_file_type(from).is_some_and(|t| t.is_dir()) {
        return Err(std::io::Error::other("save source is not a plain directory"));
    }
    crate::platform::files::save_output(to)?;
    std::fs::create_dir_all(to)?;
    let mut n = 0;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let Some(ty) = crate::platform::files::import_file_type(&e.path()) else { continue };
        let target = to.join(e.file_name());
        crate::platform::files::save_output(&target)?;
        if ty.is_dir() {
            n += copy_dir(&e.path(), &target)?;
        } else if ty.is_file() {
            std::fs::copy(e.path(), &target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// The saves' folder for this start (after `super::init`): the Save Folder setting's, with
/// the saves of the folder used before copied in when it has none; then a pending import.
pub fn start(paths: &dsconfig::paths::Paths, title: &str) -> PathBuf {
    // The folder chosen in the setup app comes first; else the Save Folder setting's.
    let option = super::store::value("Setting_PC_SaveFolder").unwrap_or(0);
    let dir = crate::platform::file_hooks::save_root(paths.chosen_saves().unwrap_or_else(|| folder(option, &paths.saves())));
    let record = paths.save_folder_record();
    let before = std::fs::read_to_string(&record).ok().map(|s| PathBuf::from(s.trim())).filter(|p| !p.as_os_str().is_empty());
    if let Some(prev) = before.filter(|p| *p != dir) {
        // This game's saves only (`<user>/<title>`), and only when the new folder has none of
        // its own: another game's saves there say nothing about this one's, and nothing is
        // copied over saves already there.
        let rel = Path::new(&user()).join(title);
        let (from, to) = (prev.join(&rel), dir.join(&rel));
        if !has_game_saves(&to) && has_game_saves(&from) {
            let bk = |s: &Path| s.parent().unwrap_or(s).join("save-backups").join(&rel);
            let r = copy_dir(&from, &to).and_then(|n| if bk(&prev).is_dir() && !bk(&dir).exists() { Ok(n + copy_dir(&bk(&prev), &bk(&dir))?) } else { Ok(n) });
            match r {
                Ok(n) => crate::info!("saves: the save folder is now {}: {n} files of this game's saves and backups copied from {}", dir.display(), prev.display()),
                Err(e) => crate::warn!("saves: copying the saves from {} to {} failed: {e}", from.display(), to.display()),
            }
        } else {
            crate::info!("saves: the save folder is now {} (was {})", dir.display(), prev.display());
        }
    }
    if let Err(e) = std::fs::create_dir_all(&dir) {
        crate::warn!("saves: cannot make the save folder {}: {e}", dir.display());
    }
    let _ = crate::platform::files::save_output(&record).and_then(|_| std::fs::write(&record, format!("{}\n", dir.display())));
    // Old versions mistook another title's user-folder directory for a stray import.
    // Recovery copies only into a title with no game data, without changing its archive.
    match crate::platform::files::save_output(&dir.join(dsconfig::saves::USER)) {
        Ok(()) => {
            let recovered = dsconfig::saves::recover_title(&dir, title);
            for (name, src, n) in &recovered.imported {
                crate::info!("saves: recovery: {name} copied back from {} ({n} files); original archive kept", src.display());
            }
            for note in &recovered.notes {
                crate::warn!("saves: recovery: {note}");
            }
        }
        Err(e) => crate::warn!("saves: recovery refused: {e}"),
    }
    // Saves a player copied into the save folder in another layout (2026-11-26 evening: saves
    // from another program put there by hand were not seen: the port reads
    // `<saves>\<user>\<title>\<save>`).
    for m in dsconfig::saves::misplaced(&dir, title) {
        if import(&m, &dir, title, "saves copied into the save folder") > 0 {
            let stamp = crate::utc_stamp();
            let to = m.with_file_name(format!("{} (imported {stamp})", m.file_name().unwrap_or_default().to_string_lossy()));
            match std::fs::rename(&m, &to) {
                Ok(()) => crate::info!("saves: {} renamed to {}", m.display(), to.display()),
                Err(e) => {
                    // (Else it is imported again at every start, over the progress made since:
                    // the review of 2026-11-27.)
                    let marked = std::fs::write(m.join(dsconfig::saves::IMPORTED_MARK), format!("imported {stamp}\n")).is_ok();
                    crate::warn!("saves: renaming {} failed: {e}; {}", m.display(), if marked { "marked as imported instead" } else { "it could not be marked either: it is imported again at the next start" });
                }
            }
        }
    }
    if super::store::value("Setting_PC_ImportSaves") == Some(1) {
        let from = import_dir(paths);
        if import(&from, &dir, title, "Import PS5 Saves") > 0 {
            let stamp = crate::utc_stamp();
            let to = from.with_file_name(format!("{} (imported {stamp})", from.file_name().unwrap_or_default().to_string_lossy()));
            match std::fs::rename(&from, &to) {
                Ok(()) => crate::info!("saves: {} renamed to {}", from.display(), to.display()),
                Err(e) => crate::warn!("saves: renaming {} failed: {e}", from.display()),
            }
        }
        super::store::set_value("Setting_PC_ImportSaves", 0);
    }
    dir
}

/// Imports the saves found in `from` into `saves` (`dsconfig::saves::import`: the current ones
/// kept in save-backups first) and logs what it did (`why`: what asked for it). Returns how many.
pub fn import(from: &Path, saves: &Path, title: &str, why: &str) -> usize {
    // Nothing is written into a protected tree (`DS_READONLY_ROOTS`): the saves, their backups
    // beside them, and the source (renamed after an import).
    for path in [from, saves, saves.parent().unwrap_or(saves)] {
        if let Err(e) = crate::platform::files::save_output(path) {
            crate::warn!("saves: import ({why}): {} refused: {e}", path.display());
            return 0;
        }
    }
    let r = dsconfig::saves::import(from, saves, title, &crate::utc_stamp());
    for k in &r.kept {
        crate::info!("saves: import ({why}): the current save kept in {}", k.display());
    }
    for (name, src, n) in &r.imported {
        crate::info!("saves: import ({why}): {name} imported from {} ({n} files)", src.display());
    }
    for note in &r.notes {
        crate::warn!("saves: import ({why}): {note}");
    }
    r.imported.len()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_import_writes_where_the_game_reads() {
        // (The save-data module's paths are `<saves>\<user id>\<title>`: the import's user folder
        // is that id's.)
        assert_eq!(crate::hle::libs::app::USER_ID.to_string(), dsconfig::saves::USER);
    }
}

#[cfg(unix)]
pub fn folder(_option: u32, port: &Path) -> PathBuf { port.to_path_buf() }
