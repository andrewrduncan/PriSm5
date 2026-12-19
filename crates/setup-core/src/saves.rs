//! The game's saves and their backups, as the runtime keeps them: the save folder in use (the
//! one the game last recorded in save-folder.txt, else PriSm5's own), its saves
//! (`<saves>/<user>/<title>/<save>`), the backups beside it (`save-backups/<user>/<title>/
//! <save>/<UTC time>[-before-...]`, made before a session first changes a save, an import or a
//! restore), a backup's restore, and the folder the game's own Import PS5 Saves reads. The
//! import of saves made elsewhere is `dsconfig::saves::import`. Shared by the setup app's
//! Saves page and the Win32 launcher's.

use dsconfig::paths::Paths;
use std::path::{Path, PathBuf};

/// The save folder in use (the one the game last recorded, else the port's own).
pub fn save_folder(paths: &Paths) -> PathBuf {
    std::fs::read_to_string(paths.save_folder_record()).ok().map(|s| PathBuf::from(s.trim())).filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| paths.saves())
}

/// The backups' folder beside a save folder.
pub fn backups_root(saves: &Path) -> PathBuf {
    saves.parent().unwrap_or(saves).join("save-backups")
}

/// The folder the game's Import PS5 Saves reads at its next start (the runtime's
/// `pcsettings::saves::import_dir`).
pub fn import_dir(paths: &Paths) -> PathBuf {
    #[cfg(windows)]
    let root = paths.root.as_ref().unwrap_or(&paths.user);
    #[cfg(not(windows))]
    let root = &paths.user;
    root.join("PS5 Saves")
}

/// A save's name for the player (Demon's Souls' two saves by what they hold, others as named).
pub fn label(save: &str) -> String {
    match save {
        "SAVEDATA0PlayerProfile0" => "Characters".into(),
        "SAVEDATA0OptionsProfile0" => "Options".into(),
        s => s.to_string(),
    }
}

fn subdirs(p: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(p).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()).unwrap_or_default();
    v.sort();
    v
}

fn name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A save in the save folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Save {
    /// The game's title id (its folder).
    pub title: String,
    /// The save's folder name.
    pub name: String,
    pub dir: PathBuf,
    /// Last changed, as a `YYYYMMDD-HHMMSS` UTC stamp (its newest file's time).
    pub changed: Option<String>,
}

fn newest_time(p: &Path, depth: u32) -> Option<std::time::SystemTime> {
    let mut best = None;
    for e in std::fs::read_dir(p).ok()?.flatten() {
        let Ok(t) = e.file_type() else { continue };
        let m = if t.is_dir() && depth > 0 { newest_time(&e.path(), depth - 1) } else if t.is_file() { e.metadata().ok().and_then(|m| m.modified().ok()) } else { None };
        if m > best {
            best = m;
        }
    }
    best
}

/// The saves in the save folder `saves`, by title and name.
pub fn list(saves: &Path) -> Vec<Save> {
    let mut v = Vec::new();
    for user in subdirs(saves) {
        // (Only the user folders: other things a player put there are not the game's saves.)
        if !name(&user).bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        for title in subdirs(&user) {
            // (Hidden folders, such as the game's `.staging` for a save being written, are not saves.)
            for save in subdirs(&title).into_iter().filter(|d| !name(d).starts_with('.')) {
                let changed = newest_time(&save, 4).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| dsconfig::stamp_of(d.as_secs() as i64));
                v.push(Save { title: name(&title), name: name(&save), dir: save, changed });
            }
        }
    }
    v
}

/// Why a backup was made, from its name.
pub fn why(backup: &str) -> &'static str {
    if backup.contains("-before-import") {
        "Before saves were imported"
    } else if backup.contains("-before-restore") {
        "Before a backup was restored"
    } else {
        "Before a session changed it"
    }
}

/// A backup of a save.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Backup {
    pub title: String,
    /// The save's folder name.
    pub save: String,
    /// The backup's folder name (`YYYYMMDD-HHMMSS[-before-...]`).
    pub name: String,
    /// The save it restores (in the save folder).
    pub save_dir: PathBuf,
    /// The backup's folder.
    pub dir: PathBuf,
}

/// The backups of the save folder `saves`' saves, newest first.
pub fn backups(saves: &Path) -> Vec<Backup> {
    let mut rows = Vec::new();
    for user in subdirs(&backups_root(saves)) {
        for title in subdirs(&user) {
            for save in subdirs(&title) {
                for b in subdirs(&save) {
                    let (u, t, s) = (name(&user), name(&title), name(&save));
                    rows.push(Backup { save_dir: saves.join(&u).join(&t).join(&s), title: t, save: s, name: name(&b), dir: b });
                }
            }
        }
    }
    rows.sort_by(|a, b| b.name.cmp(&a.name).then_with(|| a.save.cmp(&b.save)));
    rows
}

/// What `choose_location` did.
#[derive(Debug, PartialEq)]
pub struct Moved {
    /// The save folder in use now.
    pub saves: PathBuf,
    /// The games (title ids) whose saves were copied from the folder used before, with their
    /// backups.
    pub copied: Vec<String>,
    /// The games the new folder already held saves of: theirs are kept, nothing copied over them.
    pub kept: Vec<String>,
    /// Files copied.
    pub files: u64,
}

/// Makes `to` the folder that keeps the saves (`<to>/saves`, the backups in
/// `<to>/save-backups`); `None`: PriSm5's own. Game by game (`<user>/<title id>`), the saves of
/// the folder used before are copied in with their backups, so the progress moves along, unless
/// the new folder already holds saves of that game: those are kept and nothing is copied over
/// them. The old folder is left as it was. The game reads the choice at its next start
/// (`Paths::chosen_saves`). Not while the game runs: it keeps its saves open.
pub fn choose_location(paths: &Paths, to: Option<&Path>) -> std::io::Result<Moved> {
    let old = save_folder(paths);
    let new = to.map(|p| p.join("saves")).unwrap_or_else(|| paths.saves());
    if !new.is_absolute() {
        return Err(std::io::Error::other("the folder is not a full path"));
    }
    if new != old && (new.starts_with(&old) || old.starts_with(&new)) {
        return Err(std::io::Error::other("the new folder is inside the save folder in use, or holds it"));
    }
    // (Prepared shaders and logs: moved to another drive, and removed by Uninstall.)
    if to.is_some() && paths.cache != paths.user && new.starts_with(&paths.cache) {
        return Err(std::io::Error::other("the folder is the one for prepared shaders and logs, or inside it"));
    }
    let mut moved = Moved { saves: new.clone(), copied: Vec::new(), kept: Vec::new(), files: 0 };
    if new != old {
        // The games of the old folder: `<user>/<title>` once each.
        let mut games: Vec<PathBuf> = list(&old).iter().filter_map(|s| s.dir.parent()?.strip_prefix(&old).ok().map(Path::to_path_buf)).collect();
        games.sort();
        games.dedup();
        let (ob, nb) = (backups_root(&old), backups_root(&new));
        for rel in games {
            let title = name(&rel);
            if !subdirs(&new.join(&rel)).is_empty() {
                moved.kept.push(title);
                continue;
            }
            moved.files += copy_dir(&old.join(&rel), &new.join(&rel))?;
            if ob.join(&rel).is_dir() && !nb.join(&rel).exists() {
                moved.files += copy_dir(&ob.join(&rel), &nb.join(&rel))?;
            }
            moved.copied.push(title);
        }
    }
    std::fs::create_dir_all(&new)?;
    // PriSm5's own folder is no choice: the record goes, and the runtime's own choice applies.
    match to.filter(|_| new != paths.saves()) {
        Some(p) => std::fs::write(paths.save_location_record(), format!("{}\n", p.display()))?,
        None => match std::fs::remove_file(paths.save_location_record()) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        },
    }
    std::fs::write(paths.save_folder_record(), format!("{}\n", new.display()))?;
    Ok(moved)
}

/// Copies the folder `from` into `to` (made when missing); the files copied.
pub fn copy_dir(from: &Path, to: &Path) -> std::io::Result<u64> {
    std::fs::create_dir_all(to)?;
    let mut n = 0;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            n += copy_dir(&e.path(), &target)?;
        } else {
            std::fs::copy(e.path(), &target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Restores a backup over its save; the save as it is now is kept first as a backup
/// (`<stamp>-before-restore`). Not while the game runs: it keeps its saves open.
pub fn restore(b: &Backup, stamp: &str) -> std::io::Result<()> {
    if !b.dir.is_dir() {
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound, format!("the backup {} is gone", b.dir.display())));
    }
    if b.save_dir.is_dir() {
        let parent = b.dir.parent().unwrap_or(&b.dir);
        let mut keep = parent.join(format!("{stamp}-before-restore"));
        let mut k = 2;
        while keep.exists() {
            keep = parent.join(format!("{stamp}-before-restore-{k}"));
            k += 1;
        }
        copy_dir(&b.save_dir, &keep)?;
        // (The save replaced whole: no file of the later state stays beside the restored ones.)
        std::fs::remove_dir_all(&b.save_dir)?;
    }
    copy_dir(&b.dir, &b.save_dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_and_restores() {
        let tmp = std::env::temp_dir().join(format!("setup-core-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let saves = tmp.join("saves");
        let save = saves.join("1").join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        std::fs::create_dir_all(&save).unwrap();
        std::fs::write(save.join("USR-DATA"), "now").unwrap();
        std::fs::write(save.join("later.bin"), "x").unwrap();
        std::fs::create_dir_all(saves.join("notes")).unwrap();
        std::fs::create_dir_all(saves.join("1").join("PPSA01341").join(".staging")).unwrap();
        let bk = backups_root(&saves).join("1").join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        std::fs::create_dir_all(bk.join("20261101-100000")).unwrap();
        std::fs::write(bk.join("20261101-100000").join("USR-DATA"), "old").unwrap();
        std::fs::create_dir_all(bk.join("20261102-100000-before-import")).unwrap();

        let l = list(&saves);
        assert_eq!(l.len(), 1);
        assert_eq!((l[0].title.as_str(), l[0].name.as_str()), ("PPSA01341", "SAVEDATA0PlayerProfile0"));
        assert!(l[0].changed.is_some());

        let b = backups(&saves);
        assert_eq!(b.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["20261102-100000-before-import", "20261101-100000"]);
        assert_eq!(why(&b[0].name), "Before saves were imported");
        assert_eq!(b[1].save_dir, save);

        restore(&b[1], "20261103-100000").unwrap();
        assert_eq!(std::fs::read_to_string(save.join("USR-DATA")).unwrap(), "old");
        assert!(!save.join("later.bin").exists());
        assert_eq!(std::fs::read_to_string(bk.join("20261103-100000-before-restore").join("USR-DATA")).unwrap(), "now");
        // (A second restore in the same second keeps its own backup.)
        restore(&b[1], "20261103-100000").unwrap();
        assert!(bk.join("20261103-100000-before-restore-2").is_dir());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn save_folder_record() {
        let tmp = std::env::temp_dir().join(format!("setup-core-savefolder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let p = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: tmp.clone(), user: tmp.clone(), cache: tmp.clone(), root: None };
        assert_eq!(save_folder(&p), p.saves());
        std::fs::write(p.save_folder_record(), format!("{}\n", tmp.join("elsewhere").display())).unwrap();
        assert_eq!(save_folder(&p), tmp.join("elsewhere"));
        assert_eq!(import_dir(&p), tmp.join("PS5 Saves"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn choose_location_moves_the_saves_along_game_by_game() {
        let tmp = std::env::temp_dir().join(format!("setup-core-location-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let user = tmp.join("user");
        std::fs::create_dir_all(&user).unwrap();
        let p = Paths { layout: dsconfig::paths::Layout::Portable, exe_dir: tmp.clone(), user: user.clone(), cache: user.clone(), root: None };
        let put = |dir: &Path, text: &str| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("USR-DATA"), text).unwrap();
        };
        // Two games here, with a backup of the first.
        put(&p.saves().join("1000/PPSA00001/SAVEDATA00"), "a here");
        put(&p.saves().join("1000/PPSA00002/SAVEDATA00"), "b here");
        put(&p.save_backups().join("1000/PPSA00001/SAVEDATA00/20261101-000000"), "a backup");
        // The new folder already holds saves of the second game.
        let ext = tmp.join("external");
        put(&ext.join("saves/1000/PPSA00002/SAVEDATA00"), "b there");

        let m = choose_location(&p, Some(&ext)).unwrap();
        assert_eq!(m.saves, ext.join("saves"));
        assert_eq!((m.copied.clone(), m.kept.clone(), m.files), (vec!["PPSA00001".to_string()], vec!["PPSA00002".to_string()], 2));
        let read = |f: PathBuf| std::fs::read_to_string(f.join("USR-DATA")).unwrap();
        assert_eq!(read(ext.join("saves/1000/PPSA00001/SAVEDATA00")), "a here");
        assert_eq!(read(ext.join("saves/1000/PPSA00002/SAVEDATA00")), "b there", "never copied over");
        assert_eq!(read(ext.join("save-backups/1000/PPSA00001/SAVEDATA00/20261101-000000")), "a backup");
        assert_eq!(read(p.saves().join("1000/PPSA00001/SAVEDATA00")), "a here", "the old folder is left as it was");
        assert_eq!(p.chosen_saves(), Some(ext.join("saves")));
        assert_eq!(save_folder(&p), ext.join("saves"));

        // Back to PriSm5's own: it holds saves of both games, so nothing is copied over them.
        let m = choose_location(&p, None).unwrap();
        assert_eq!((m.saves.clone(), m.copied.len(), m.kept.len()), (p.saves(), 0, 2));
        assert_eq!(read(p.saves().join("1000/PPSA00002/SAVEDATA00")), "b here");
        assert_eq!(p.chosen_saves(), None);
        assert_eq!(save_folder(&p), p.saves());

        // A folder inside the one in use is refused.
        assert!(choose_location(&p, Some(&p.saves().join("u"))).is_err());
        // So is the folder of prepared shaders, and one in it.
        let q = Paths { cache: tmp.join("cache"), ..p.clone() };
        assert!(choose_location(&q, Some(&q.cache)).is_err() && choose_location(&q, Some(&q.cache.join("mine"))).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
