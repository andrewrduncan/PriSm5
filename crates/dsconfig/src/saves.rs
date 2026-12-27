//! Saves made elsewhere brought into the port's save folder: decrypted PS5 saves and the save
//! folders other programs keep. The game uses it at its start (Import PS5 Saves, and save folders a
//! player put straight into the save folder in another layout), the launcher from any folder the
//! player picks (Saves: Import saves...).
//!
//! The port keeps a save as `<saves>\<user>\<title>\<save>\`: the game's own files (this title
//! writes `USR-DATA`) and the port's metadata in `sce_sys\` (`param.bin`, `blocks`, `icon0.png`).
//! Elsewhere a save is a folder named `SAVEDATA...` holding a `USR-DATA` file, or
//! `sdimg_SAVEDATA...` (the name decrypting tools keep for the PS5's save images), at most `DEPTH`
//! folders down: a PS5 export (`PPSA0134x\...`) or another program's save folder
//! (`_SaveData\<title>\<save>`, a guest user's `_SaveData\[users]\<id>\<title>\<save>`, or that
//! program's own folder above it). Left out: the PS5's own backups beside its saves (`sdimg_sce_bu_...`) and files still being written (`*.tmp`).

use std::path::{Path, PathBuf};

/// The login user's folder in the save folder (the runtime's user id 1).
pub const USER: &str = "1";
/// How many folders down a save is looked for.
pub const DEPTH: u32 = 6;
/// The save parameters' size (title, subtitle, detail, user value, time: the port's
/// `sce_sys\param.bin`, and such a program's).
pub const PARAM_SIZE: u64 = 1328;

/// The game's name of a save folder: `SAVEDATA...` as it is, `sdimg_SAVEDATA...` without its
/// prefix; the PS5's backups (`sdimg_sce_bu_SAVEDATA...`) and anything else: None.
pub fn save_name(folder: &str) -> Option<&str> {
    if folder.ends_with(RECOVERING_SUFFIX) { return None; }
    let name = folder.strip_prefix("sdimg_").unwrap_or(folder);
    name.starts_with("SAVEDATA").then_some(name)
}

fn walk(dir: &Path, depth: u32, out: &mut Vec<PathBuf>, title: Option<&str>) {
    if !real_dir(dir) { return; }
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    if title.is_some_and(|t| title_id(&name) && !name.eq_ignore_ascii_case(t)) { return; }
    if dir.file_name().is_some_and(|n| n.to_string_lossy().ends_with(RECOVERING_SUFFIX)) { return; }
    if save_name(&name).is_some() && real_file(&dir.join("USR-DATA")) {
        out.push(dir.to_path_buf());
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if !real_dir(&p) {
            continue;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if save_name(&name).is_some() && real_file(&p.join("USR-DATA")) {
            out.push(p);
        } else if depth > 0 && !name.starts_with('.') && !name.starts_with("sdimg_sce_bu_") && !name.starts_with("sce_") && !name.ends_with(RECOVERING_SUFFIX) {
            walk(&p, depth - 1, out, title);
        }
    }
}

/// The save folders under `dir`, in name order.
pub fn find(dir: &Path) -> Vec<PathBuf> {
    let mut v = Vec::new();
    walk(dir, DEPTH, &mut v, None);
    v.sort();
    v
}

/// Saves eligible for an automatic import of this title. A title folder at any level owns
/// everything below it; manual imports use `find` instead so a player can choose another region.
pub fn find_for_title(dir: &Path, title: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    walk(dir, DEPTH, &mut v, Some(title));
    v.sort();
    v
}

/// One import's outcome.
#[derive(Default, Debug)]
pub struct Report {
    /// (the game's save name, the folder it came from, files copied).
    pub imported: Vec<(String, PathBuf, u64)>,
    /// The current saves kept before they were replaced.
    pub kept: Vec<PathBuf>,
    /// What was left out or failed, as lines for the log.
    pub notes: Vec<String>,
}

/// A directory or regular file itself, not through a symbolic link: an import never follows links
/// (a link in a save folder could otherwise pull files from elsewhere into the saves).
fn plain_metadata(p: &Path) -> Option<std::fs::Metadata> {
    let m = std::fs::symlink_metadata(p).ok()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if m.file_attributes() & 0x400 != 0 {
            return None;
        }
    }
    (!m.file_type().is_symlink()).then_some(m)
}
fn real_dir(p: &Path) -> bool {
    plain_metadata(p).is_some_and(|m| m.is_dir())
}
fn real_file(p: &Path) -> bool {
    plain_metadata(p).is_some_and(|m| m.is_file())
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<u64> {
    copy_tree_for_title(from, to, None)
}

fn copy_tree_for_title(from: &Path, to: &Path, title: Option<&str>) -> std::io::Result<u64> {
    std::fs::create_dir_all(to)?;
    let mut n = 0;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let name = e.file_name();
        if name.to_string_lossy().ends_with(".tmp") {
            continue;
        }
        let target = to.join(&name);
        let Some(ty) = plain_metadata(&e.path()).map(|m| m.file_type()) else { continue; };
        if ty.is_dir() && title.is_some_and(|t| title_id(&name.to_string_lossy()) && !name.to_string_lossy().eq_ignore_ascii_case(t)) { continue; }
        if ty.is_dir() {
            n += copy_tree_for_title(&e.path(), &target, title)?;
        } else if ty.is_file() {
            std::fs::copy(e.path(), &target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// The metadata of a save that is new here: the port's own files of `src\sce_sys` (a parameter
/// file of the shared size, the icon, the block count, from `blocks` or another program's
/// `blocks.bin`); the PS5's `param.sfo` and the like are kept beside them.
fn copy_meta(src: &Path, dst: &Path) -> std::io::Result<u64> {
    let (s, d) = (src.join("sce_sys"), dst.join("sce_sys"));
    if !real_dir(&s) {
        return Ok(0);
    }
    std::fs::create_dir_all(&d)?;
    let mut n = 0;
    for e in std::fs::read_dir(&s)?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let p = e.path();
        if name.ends_with(".tmp") || !real_file(&p) {
            continue;
        }
        match name.as_str() {
            "param.bin" if std::fs::metadata(&p)?.len() != PARAM_SIZE => continue,
            "blocks" | "blocks.bin" => {
                let b = std::fs::read(&p)?;
                let Some(v) = b.get(..8).map(|x| u64::from_le_bytes(x.try_into().unwrap())) else { continue };
                if !(1..=1 << 24).contains(&v) {
                    continue;
                }
                std::fs::write(d.join("blocks"), v.to_le_bytes())?;
            }
            _ => {
                std::fs::copy(&p, d.join(&name))?;
            }
        }
        n += 1;
    }
    Ok(n)
}

/// Copies the saves found in `from` into `saves` (`<saves>\<USER>\<title>\<save>`). A save that is
/// there already is kept first in `save-backups` beside the save folder (`<stamp>-before-import`)
/// and keeps its own metadata; its game files are replaced. `from` is left as it is.
pub fn import(from: &Path, saves: &Path, title: &str, stamp: &str) -> Report {
    import_found(from, saves, title, stamp, find(from), false)
}

/// Startup imports honour title folders, unlike a folder the player explicitly picked.
pub fn import_automatic(from: &Path, saves: &Path, title: &str, stamp: &str) -> Report {
    import_found(from, saves, title, stamp, find_for_title(from, title), true)
}

fn import_found(from: &Path, saves: &Path, title: &str, stamp: &str, found: Vec<PathBuf>, automatic: bool) -> Report {
    let mut r = Report::default();
    if found.is_empty() {
        r.notes.push(format!("no save folder (SAVEDATA... or sdimg_SAVEDATA... with USR-DATA, at most {DEPTH} folders down) in {}", from.display()));
        return r;
    }
    let base = saves.join(USER).join(title);
    let mut names = std::collections::HashSet::new();
    for src in &found {
        let folder = src.file_name().unwrap_or_default().to_string_lossy().to_string();
        let Some(name) = save_name(&folder).map(str::to_string) else { continue };
        // (A name found twice, as SAVEDATA... and sdimg_SAVEDATA... or in two folders: the first
        // in name order.)
        if !names.insert(name.clone()) {
            r.notes.push(format!("{} left out: {name} was imported already", src.display()));
            continue;
        }
        let dst = base.join(&name);
        let had = dst.is_dir();
        if had {
            // (A folder of its own: two imports within the same second, two misplaced folders
            // holding the same save at one start, wrote the second backup over the first, the
            // player's own save then nowhere: the review of 2026-11-27.)
            let dir = saves.parent().unwrap_or(saves).join("save-backups").join(USER).join(title).join(&name);
            let mut keep = dir.join(format!("{stamp}-before-import"));
            let mut k = 2;
            while keep.exists() {
                keep = dir.join(format!("{stamp}-before-import-{k}"));
                k += 1;
            }
            if let Err(e) = copy_tree(&dst, &keep) {
                r.notes.push(format!("keeping {} failed ({e}): {name} not imported", dst.display()));
                continue;
            }
            r.kept.push(keep);
        }
        let mut n = 0u64;
        let mut failed = None;
        let rd = match std::fs::read_dir(src) {
            Ok(rd) => rd,
            Err(e) => {
                r.notes.push(format!("{}: {e}", src.display()));
                continue;
            }
        };
        if let Err(e) = std::fs::create_dir_all(&dst) {
            r.notes.push(format!("{}: {e}", dst.display()));
            continue;
        }
        for e in rd.flatten() {
            let p = e.path();
            let fname = e.file_name();
            if fname.to_string_lossy().ends_with(".tmp") {
                continue;
            }
            if automatic && real_dir(&p) && title_id(&fname.to_string_lossy()) && !fname.to_string_lossy().eq_ignore_ascii_case(title) { continue; }
            let res = if !real_dir(&p) && !real_file(&p) {
                continue;
            } else if real_dir(&p) {
                if fname == "sce_sys" {
                    if had { Ok(0) } else { copy_meta(src, &dst) }
                } else {
                    copy_tree_for_title(&p, &dst.join(&fname), automatic.then_some(title))
                }
            } else {
                std::fs::copy(&p, dst.join(&fname)).map(|_| 1)
            };
            match res {
                Ok(k) => n += k,
                Err(e) => failed = Some(format!("{} -> {}: {e}", p.display(), dst.display())),
            }
        }
        match failed {
            None => r.imported.push((name, src.clone(), n)),
            Some(f) => r.notes.push(f),
        }
    }
    r
}

/// Folders straight in the save folder, or in its user folder, that hold saves in another layout
/// (another program's `_SaveData`, a title's folder without the user folder above it, save
/// folders themselves): what a player copied there by hand. The port's own (`<USER>\<title>`), other
/// users' folders and folders an import renamed are left alone.
/// The file a misplaced folder gets when it was imported but could not be renamed
/// (`misplaced` passes it over).
pub const IMPORTED_MARK: &str = "imported-by-prism5.txt";
/// The mark's name before the project was renamed PriSm5 (still honoured).
pub const LEGACY_IMPORTED_MARK: &str = "imported-by-regaliant.txt";

/// Standard title folders belong to that title even while a different title starts.
fn title_id(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() == 9
        && b[..4].iter().all(u8::is_ascii_alphabetic)
        && b[4..].iter().all(u8::is_ascii_digit)
}

pub fn misplaced(saves: &Path, title: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let is_user = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
    let skip = |n: &str| n.starts_with('.') || n.contains(" (imported ");
    // (Marked when it could not be renamed after its import: not again at every start.)
    let marked = |p: &Path| p.join(IMPORTED_MARK).is_file() || p.join(LEGACY_IMPORTED_MARK).is_file() || title_import_mark(title).is_some_and(|m| p.join(m).is_file());
    let holds = |p: &Path| {
        !find_for_title(p, title).is_empty()
    };
    let Ok(rd) = std::fs::read_dir(saves) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        let n = e.file_name().to_string_lossy().to_string();
        if !real_dir(&p) || skip(&n) || (title_id(&n) && !n.eq_ignore_ascii_case(title)) {
            continue;
        }
        if n == USER {
            for u in std::fs::read_dir(&p).into_iter().flatten().flatten() {
                let un = u.file_name().to_string_lossy().to_string();
                if real_dir(&u.path()) && un != title && !title_id(&un) && !skip(&un) && !marked(&u.path()) && holds(&u.path()) {
                    out.push(u.path());
                }
            }
        } else if !is_user(&n) && !marked(&p) && holds(&p) {
            out.push(p);
        }
    }
    out.sort();
    out
}

fn title_import_mark(title: &str) -> Option<String> {
    title_id(title).then(|| format!("imported-by-prism5-{}.txt", title.to_ascii_uppercase()))
}

// Be conservative about renaming: a foreign title, a link, or an unreadable subtree keeps
// the container available. This walks beyond the save discovery limit as well.
fn contains_other_titles(from: &Path, title: &str) -> bool {
    let mut pending = vec![from.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let name = dir.file_name().unwrap_or_default().to_string_lossy();
        if title_id(&name) && !name.eq_ignore_ascii_case(title) { return true; }
        let Ok(rd) = std::fs::read_dir(&dir) else { return true; };
        for e in rd {
            let Ok(e) = e else { return true; };
            let Some(m) = plain_metadata(&e.path()) else { return true; };
            if m.is_dir() { pending.push(e.path()); }
        }
    }
    false
}

/// Finishes an automatic import. Mixed containers stay in place with a per-title mark;
/// a container with no other title can be renamed as before. No source save is deleted.
/// Returns the new name, or None when the source was marked in place instead.
pub fn finish_automatic_import(from: &Path, title: &str, stamp: &str) -> std::io::Result<Option<PathBuf>> {
    use std::io::Write;
    let mark = title_import_mark(title).ok_or_else(|| std::io::Error::other("invalid title ID"))?;
    if !contains_other_titles(from, title) {
        let to = from.with_file_name(format!("{} (imported {stamp})", from.file_name().unwrap_or_default().to_string_lossy()));
        if std::fs::rename(from, &to).is_ok() { return Ok(Some(to)); }
    }
    // Never mark the whole container: another title still needs to find its own saves.
    let mut f = match std::fs::OpenOptions::new().write(true).create_new(true).open(from.join(&mark)) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && real_file(&from.join(&mark)) => return Ok(None),
        Err(e) => return Err(e),
    };
    writeln!(f, "{title} imported {stamp}; source container kept")?;
    f.sync_all()?;
    Ok(None)
}

/// Whether any game data already exists, including save layouts with another data filename.
/// Empty placeholders and sce_sys metadata alone are not progress; uncertain entries are kept.
fn has_game_files(dir: &Path) -> std::io::Result<bool> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    for e in rd {
        let e = e?;
        let name = e.file_name();
        if name == "sce_sys"
            || name.to_string_lossy().starts_with('.')
            || name.to_string_lossy().ends_with(".tmp")
        {
            continue;
        }
        match plain_metadata(&e.path()) {
            Some(m) if m.is_dir() => {
                if has_game_files(&e.path())? {
                    return Ok(true);
                }
            }
            // A file, link or unfamiliar entry is never replaced by automatic recovery.
            _ => return Ok(true),
        }
    }
    Ok(false)
}

fn recovery_dir(dir: &Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && real_dir(dir) => Ok(()),
        Err(e) => Err(e),
    }
}

const RECOVERING_SUFFIX: &str = ".recovering.tmp";
#[cfg(test)]
thread_local! { static COPY_FAIL_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) }; }

fn remove_recovery_stages(own: &Path) -> std::io::Result<()> {
    if !own.exists() { return Ok(()); }
    for e in std::fs::read_dir(own)? {
        let e = e?;
        let name = e.file_name().to_string_lossy().to_string();
        if name.strip_suffix(RECOVERING_SUFFIX).is_some_and(|n| save_name(n).is_some()) {
            if !real_dir(&e.path()) { return Err(std::io::Error::other("recovery stage is not a plain directory")); }
            std::fs::remove_dir_all(e.path())?;
        }
    }
    Ok(())
}

fn copy_missing_tree(from: &Path, to: &Path, title: &str) -> std::io::Result<u64> {
    use std::io::ErrorKind;
    if !real_dir(from) {
        return Err(std::io::Error::other(
            "recovery source is not a plain directory",
        ));
    }
    recovery_dir(to)?;
    let mut n = 0;
    let mut entries = std::fs::read_dir(from)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name();
        if name.to_string_lossy().ends_with(".tmp") { continue; }
        let src = e.path();
        let dst = to.join(name);
        if real_dir(&src) {
            if title_id(&src.file_name().unwrap_or_default().to_string_lossy()) && !src.file_name().unwrap_or_default().to_string_lossy().eq_ignore_ascii_case(title) { continue; }
            n += copy_missing_tree(&src, &dst, title)?;
        } else if real_file(&src) {
            if real_file(&dst) {
                continue;
            }
            // Check readability before creating a destination that could look like a save.
            let mut input = std::fs::File::open(&src)?;
            #[cfg(test)]
            COPY_FAIL_AFTER.with(|v| match v.get() {
                Some(0) => Err(std::io::Error::other("simulated copy interruption")),
                Some(n) => { v.set(Some(n - 1)); Ok(()) },
                None => Ok(()),
            })?;
            let mut output = match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&dst)
            {
                Ok(f) => f,
                Err(e) if e.kind() == ErrorKind::AlreadyExists && real_file(&dst) => continue,
                Err(e) => return Err(e),
            };
            std::io::copy(&mut input, &mut output)?;
            output.sync_all()?;
            n += 1;
        }
    }
    #[cfg(unix)]
    std::fs::File::open(to)?.sync_all()?;
    Ok(n)
}

fn imported_stamp<'a>(name: &'a str, title: &str) -> Option<&'a str> {
    let (owner, tail) = name.split_once(" (imported ")?;
    if !owner.eq_ignore_ascii_case(title) {
        return None;
    }
    let stamp = tail.strip_suffix(')')?;
    (stamp.len() == 15
        && stamp.bytes().enumerate().all(|(i, b)| {
            if i == 8 {
                b == b'-'
            } else {
                b.is_ascii_digit()
            }
        }))
    .then_some(stamp)
}

/// Copies back this title's newest folder renamed by the old cross-title import bug.
/// Existing game data, other titles and archives are untouched. A per-archive mark outside the
/// title folder prevents repeating a completed recovery after an intentional save reset.
/// The caller logs the report and checks its normal save-output policy before calling.
pub fn recover_title(saves: &Path, title: &str) -> Report {
    let mut r = Report::default();
    if !title_id(title) {
        return r;
    }
    let user = saves.join(USER);
    if !real_dir(&user) {
        return r;
    }
    let own = user.join(title);
    if std::fs::symlink_metadata(&own).is_ok() && !real_dir(&own) {
        r.notes.push(format!(
            "recovery left {} alone: not a plain directory",
            own.display()
        ));
        return r;
    }
    match has_game_files(&own) {
        Ok(true) => return r,
        Ok(false) => {}
        Err(e) => {
            r.notes.push(format!(
                "checking {} before recovery failed: {e}",
                own.display()
            ));
            return r;
        }
    }
    let Ok(rd) = std::fs::read_dir(&user) else {
        return r;
    };
    let mut archives: Vec<_> = rd
        .flatten()
        .filter_map(|e| {
            if !real_dir(&e.path()) {
                return None;
            }
            let name = e.file_name().to_string_lossy().to_string();
            imported_stamp(&name, title).map(|stamp| (stamp.to_string(), e.path()))
        })
        .collect();
    archives.sort();
    let Some((stamp, archive)) = archives.pop() else {
        return r;
    };
    let mark = user.join(format!(".{title}-recovered-{stamp}.txt"));
    if std::fs::symlink_metadata(&mark).is_ok() {
        return r;
    }
    let found = find_for_title(&archive, title);
    if found.is_empty() {
        r.notes.push(format!(
            "recovery found no complete saves in {}",
            archive.display()
        ));
        return r;
    }
    if let Err(e) = recovery_dir(&own) {
        r.notes
            .push(format!("making {} for recovery failed: {e}", own.display()));
        return r;
    }
    if let Err(e) = remove_recovery_stages(&own) {
        r.notes.push(format!("removing interrupted recovery stages failed: {e}"));
        return r;
    }
    let mut names = std::collections::HashSet::new();
    let mut staged = Vec::new();
    // Finish all copies before publishing any save. A failure in a later file or save leaves
    // no newly visible save that could suppress the next recovery attempt.
    for src in found {
        let folder = src.file_name().unwrap_or_default().to_string_lossy().to_string();
        let Some(name) = save_name(&folder).map(str::to_string) else { continue; };
        if !names.insert(name.clone()) { continue; }
        let dst = own.join(&name);
        if std::fs::symlink_metadata(&dst).is_ok() {
            r.notes.push(format!("recovery kept existing save folder {}", dst.display()));
            let _ = remove_recovery_stages(&own);
            return r;
        }
        let stage = own.join(format!("{name}{RECOVERING_SUFFIX}"));
        match copy_missing_tree(&src, &stage, title) {
            Ok(n) => staged.push((name, src, dst, stage, n)),
            Err(e) => {
                r.notes.push(format!("recovering {} failed: {e}; original archive kept", src.display()));
                if let Err(e) = remove_recovery_stages(&own) { r.notes.push(format!("recovery stage cleanup failed: {e}")); }
                return r;
            }
        }
    }
    for (name, src, dst, stage, n) in staged {
        if std::fs::symlink_metadata(&dst).is_ok() {
            r.notes.push(format!("recovery kept newly existing save folder {}", dst.display()));
            let _ = remove_recovery_stages(&own);
            return r;
        }
        if let Err(e) = std::fs::rename(&stage, &dst) {
            r.notes.push(format!("publishing recovery {} failed: {e}", dst.display()));
            let _ = remove_recovery_stages(&own);
            return r;
        }
        r.imported.push((name, src, n));
    }
    #[cfg(unix)]
    if let Err(e) = std::fs::File::open(&own).and_then(|f| f.sync_all()) {
        r.notes.push(format!("syncing recovered saves failed: {e}"));
        return r;
    }
    if !r.imported.is_empty() {
        use std::io::Write;
        let marked = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&mark)
            .and_then(|mut f| {
                writeln!(
                    f,
                    "Saves copied from {}; original archive kept",
                    archive.display()
                )?;
                f.sync_all()
            });
        if let Err(e) = marked {
            r.notes.push(format!(
                "writing recovery mark {} failed: {e}",
                mark.display()
            ));
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("dsconfig-saves-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    fn save(dir: &Path, data: &str) {
        std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
        std::fs::write(dir.join("USR-DATA"), data).unwrap();
    }

    #[test]
    fn automatic_recovery_also_leaves_foreign_title_subtrees_alone() {
        let base = tmp("recover-foreign-subtree"); let saves = base.join("saves");
        let source = saves.join(USER).join("ABCD12345 (imported 20261222-100000)");
        save(&source.join("WXYZ67890/SAVEDATA0Foreign"), "foreign");
        save(&source.join("SAVEDATA0Slot"), "own");
        save(&source.join("SAVEDATA0Slot/nested/WXYZ67890/SAVEDATA0Foreign"), "foreign");
        let r = recover_title(&saves, "ABCD12345"); assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        let own = saves.join(USER).join("ABCD12345");
        assert_eq!(std::fs::read_to_string(own.join("SAVEDATA0Slot/USR-DATA")).unwrap(), "own");
        assert!(!own.join("SAVEDATA0Foreign").exists());
        assert!(!own.join("SAVEDATA0Slot/nested/WXYZ67890").exists());
        assert_eq!(std::fs::read_to_string(source.join("WXYZ67890/SAVEDATA0Foreign/USR-DATA")).unwrap(), "foreign");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn automatic_discovery_skips_a_container_with_only_another_title() {
        let base = tmp("container-foreign"); let saves = base.join("saves");
        save(&saves.join("_SaveData/ABCD12345/SAVEDATA0Slot"), "foreign");
        assert!(misplaced(&saves, "WXYZ67890").is_empty());
        assert_eq!(misplaced(&saves, "ABCD12345"), vec![saves.join("_SaveData")]);
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn mixed_containers_import_each_title_once_without_renaming_the_others() {
        let base = tmp("container-mixed"); let saves = base.join("saves");
        let source = saves.join("_SaveData");
        save(&source.join("ABCD12345/SAVEDATA0Slot"), "first original");
        save(&source.join("[users]/2/WXYZ67890/SAVEDATA0Slot"), "second original");
        for (title, original) in [("ABCD12345", "first original"), ("WXYZ67890", "second original")] {
            assert_eq!(misplaced(&saves, title), vec![source.clone()]);
            let r = import_automatic(&source, &saves, title, "s");
            assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
            let own = saves.join(USER).join(title).join("SAVEDATA0Slot/USR-DATA");
            assert_eq!(std::fs::read_to_string(&own).unwrap(), original);
            assert_eq!(finish_automatic_import(&source, title, "s").unwrap(), None);
            assert!(source.is_dir());
            assert!(!source.join(IMPORTED_MARK).exists());
            std::fs::write(&own, "new progress").unwrap();
            assert!(misplaced(&saves, title).is_empty());
        }
        for title in ["ABCD12345", "WXYZ67890"] {
            assert!(misplaced(&saves, title).is_empty());
            assert_eq!(std::fs::read_to_string(saves.join(USER).join(title).join("SAVEDATA0Slot/USR-DATA")).unwrap(), "new progress");
        }
        assert_eq!(std::fs::read_to_string(source.join("ABCD12345/SAVEDATA0Slot/USR-DATA")).unwrap(), "first original");
        assert_eq!(std::fs::read_to_string(source.join("[users]/2/WXYZ67890/SAVEDATA0Slot/USR-DATA")).unwrap(), "second original");
        // Marks use the same spelling for differently cased title IDs.
        assert!(misplaced(&saves, "abcd12345").is_empty());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn automatic_import_filters_foreign_subtrees_but_manual_import_can_use_them() {
        let base = tmp("container-nested"); let saves = base.join("saves"); let from = base.join("export");
        save(&from.join("WXYZ67890/ABCD12345/SAVEDATA0Foreign"), "foreign ancestor");
        let own = from.join("ABCD12345/SAVEDATA0Slot"); save(&own, "own");
        save(&own.join("nested/WXYZ67890/SAVEDATA0Foreign"), "nested foreign");
        std::fs::write(own.join("WXYZ67890"), "a game file, not a title directory").unwrap();
        let r = import_automatic(&from, &saves, "ABCD12345", "s");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(find_for_title(&from, "ABCD12345"), vec![own]);
        assert!(!saves.join(USER).join("ABCD12345/SAVEDATA0Foreign").exists());
        assert!(!saves.join(USER).join("ABCD12345/SAVEDATA0Slot/nested/WXYZ67890").exists());
        assert_eq!(std::fs::read_to_string(saves.join(USER).join("ABCD12345/SAVEDATA0Slot/WXYZ67890")).unwrap(), "a game file, not a title directory");
        assert!(contains_other_titles(&from, "ABCD12345"));
        let r = import(&from.join("WXYZ67890"), &saves, "ABCD12345", "manual");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(std::fs::read_to_string(saves.join(USER).join("ABCD12345/SAVEDATA0Foreign/USR-DATA")).unwrap(), "foreign ancestor");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn a_direct_stray_save_is_imported_and_a_single_title_container_can_be_renamed() {
        let base = tmp("container-single"); let saves = base.join("saves"); let source = saves.join("SAVEDATA0Slot");
        save(&source, "stray");
        assert_eq!(misplaced(&saves, "ABCD12345"), vec![source.clone()]);
        let r = import_automatic(&source, &saves, "ABCD12345", "s");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        let renamed = finish_automatic_import(&source, "ABCD12345", "s").unwrap().unwrap();
        assert!(!source.exists()); assert!(renamed.join("USR-DATA").is_file());
        assert!(misplaced(&saves, "ABCD12345").is_empty());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    #[cfg(unix)]
    fn an_import_follows_no_links() {
        let base = tmp("links");
        let outside = base.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret"), "x").unwrap();
        let from = base.join("PS5 Saves");
        let player = from.join("SAVEDATA0PlayerProfile0");
        save(&player, "ps5");
        std::os::unix::fs::symlink(outside.join("secret"), player.join("linked-file")).unwrap();
        std::os::unix::fs::symlink(&outside, player.join("linked-dir")).unwrap();
        // A save folder that is itself a link is not one.
        std::os::unix::fs::symlink(&outside, from.join("SAVEDATA0OptionsProfile0")).unwrap();
        let saves = base.join("saves");
        let r = import(&from, &saves, "PPSA01341", "20261204-120000");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        let cur = saves.join(USER).join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        assert_eq!(std::fs::read_to_string(cur.join("USR-DATA")).unwrap(), "ps5");
        assert!(!cur.join("linked-file").exists());
        assert!(!cur.join("linked-dir").exists());
        assert!(!saves.join(USER).join("PPSA01341").join("SAVEDATA0OptionsProfile0").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn imports_a_ps5_export_and_keeps_the_current() {
        let base = tmp("ps5");
        let from = base.join("PS5 Saves");
        let player = from.join("export").join("PPSA01342").join("SAVEDATA0PlayerProfile0");
        save(&player, "ps5");
        std::fs::write(player.join("sce_sys").join("param.sfo"), "meta").unwrap();
        let saves = base.join("saves");
        let cur = saves.join(USER).join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        save(&cur, "pc");
        std::fs::write(cur.join("sce_sys").join("param.bin"), "ours").unwrap();
        let r = import(&from, &saves, "PPSA01341", "20261126-200000");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(std::fs::read_to_string(cur.join("USR-DATA")).unwrap(), "ps5");
        // (Our metadata kept, the import's not copied over it.)
        assert!(cur.join("sce_sys").join("param.bin").is_file());
        assert!(!cur.join("sce_sys").join("param.sfo").exists());
        assert_eq!(r.kept.len(), 1);
        assert_eq!(std::fs::read_to_string(r.kept[0].join("USR-DATA")).unwrap(), "pc");
        // (The source as it was.)
        assert!(player.join("USR-DATA").is_file());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn takes_sdimg_folders_without_the_ps5_backups() {
        let base = tmp("sdimg");
        let from = base.join("PS5 Saves");
        for (dir, data) in [("sdimg_SAVEDATA0PlayerProfile0", "player0"), ("sdimg_SAVEDATA0OptionsProfile0", "options0"), ("sdimg_sce_bu_SAVEDATA0PlayerProfile0", "backup")] {
            save(&from.join("PPSA01341").join(dir), data);
        }
        let saves = base.join("saves");
        let r = import(&from, &saves, "PPSA01341", "s");
        assert_eq!(r.imported.len(), 2);
        let got = saves.join(USER).join("PPSA01341");
        assert_eq!(std::fs::read_to_string(got.join("SAVEDATA0PlayerProfile0").join("USR-DATA")).unwrap(), "player0");
        assert_eq!(std::fs::read_to_string(got.join("SAVEDATA0OptionsProfile0").join("USR-DATA")).unwrap(), "options0");
        assert!(!got.join("sdimg_sce_bu_SAVEDATA0PlayerProfile0").exists());
        assert_eq!(save_name("sdimg_sce_bu_SAVEDATA0PlayerProfile0"), None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn imports_another_programs_folder() {
        // Its whole folder, a guest user's saves six folders down, its own metadata and a file it
        // was still writing.
        let base = tmp("emu");
        let emu = base.join("other program 0.9");
        let player = emu.join("_SaveData").join("[users]").join("2").join("PPSA01342").join("SAVEDATA0PlayerProfile0");
        save(&player, "emu player");
        std::fs::write(player.join("sce_sys").join("param.bin"), vec![0u8; PARAM_SIZE as usize]).unwrap();
        std::fs::write(player.join("sce_sys").join("blocks.bin"), 96u64.to_le_bytes()).unwrap();
        std::fs::write(player.join("sce_sys").join("param.bin.tmp"), "partial").unwrap();
        std::fs::write(player.join("USR-DATA.tmp"), "partial").unwrap();
        let options = emu.join("_SaveData").join("PPSA01341").join("SAVEDATA0OptionsProfile0");
        save(&options, "emu options");
        std::fs::write(options.join("sce_sys").join("param.bin"), "a size that is not the struct's").unwrap();
        let memory = emu.join("_SaveData").join("PPSA01341").join("sce_sdmemory").join("1");
        std::fs::create_dir_all(&memory).unwrap();
        std::fs::write(memory.join("memory.dat"), "memory").unwrap();
        let saves = base.join("saves");
        let r = import(&emu, &saves, "PPSA01341", "s");
        assert_eq!(r.imported.len(), 2, "{:?}", r.notes);
        let got = saves.join(USER).join("PPSA01341");
        let p = got.join("SAVEDATA0PlayerProfile0");
        assert_eq!(std::fs::read_to_string(p.join("USR-DATA")).unwrap(), "emu player");
        assert_eq!(std::fs::metadata(p.join("sce_sys").join("param.bin")).unwrap().len(), PARAM_SIZE);
        assert_eq!(std::fs::read(p.join("sce_sys").join("blocks")).unwrap(), 96u64.to_le_bytes());
        assert!(!p.join("sce_sys").join("blocks.bin").exists());
        assert!(!p.join("sce_sys").join("param.bin.tmp").exists());
        assert!(!p.join("USR-DATA.tmp").exists());
        let o = got.join("SAVEDATA0OptionsProfile0");
        assert_eq!(std::fs::read_to_string(o.join("USR-DATA")).unwrap(), "emu options");
        // (A parameter file of another size is not taken: the port writes its own.)
        assert!(!o.join("sce_sys").join("param.bin").exists());
        assert!(!got.join("sce_sdmemory").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn finds_saves_copied_into_the_save_folder_by_hand() {
        let base = tmp("misplaced");
        let saves = base.join("saves");
        // Ours, left alone; another user's, left alone.
        save(&saves.join(USER).join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "ours");
        save(&saves.join("2").join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "other user");
        // Another program's folder, a title folder without the user folder, another region's
        // title under our user, and an import done before.
        save(&saves.join("_SaveData").join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "emu");
        save(&saves.join("PPSA01341").join("SAVEDATA0OptionsProfile0"), "title only");
        save(&saves.join(USER).join("PPSA01342").join("SAVEDATA0PlayerProfile0"), "other region");
        save(&saves.join("_SaveData (imported 20261126-100000)").join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "done");
        let m = misplaced(&saves, "PPSA01341");
        let names: Vec<String> = m.iter().map(|p| p.strip_prefix(&saves).unwrap().display().to_string()).collect();
        assert_eq!(names, vec!["PPSA01341".to_string(), "_SaveData".to_string()]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn starting_two_titles_in_turn_keeps_both_save_folders() {
        let base = tmp("two-titles");
        let saves = base.join("saves");
        for (title, data) in [
            ("ABCD12345", "first progress"),
            ("WXYZ67890", "second progress"),
        ] {
            save(&saves.join(USER).join(title).join("SAVEDATA0Slot"), data);
        }
        for title in ["ABCD12345", "WXYZ67890", "ABCD12345", "WXYZ67890"] {
            for source in misplaced(&saves, title) {
                let report = import(&source, &saves, title, "20261227-120000");
                if !report.imported.is_empty() {
                    std::fs::rename(
                        &source,
                        source.with_file_name(format!(
                            "{} (imported 20261227-120000)",
                            source.file_name().unwrap().to_string_lossy()
                        )),
                    )
                    .unwrap();
                }
            }
        }
        for (title, data) in [
            ("ABCD12345", "first progress"),
            ("WXYZ67890", "second progress"),
        ] {
            let original = saves
                .join(USER)
                .join(title)
                .join("SAVEDATA0Slot")
                .join("USR-DATA");
            assert!(
                original.is_file(),
                "another title's start moved {}",
                original.display()
            );
            assert_eq!(std::fs::read_to_string(original).unwrap(), data);
        }
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn title_ids_under_the_user_are_never_stray_imports() {
        let base = tmp("ids");
        let saves = base.join("saves");
        for title in ["ABCD12345", "abcd12345", "CUSA00001", "PPSA99999"] {
            save(&saves.join(USER).join(title).join("SAVEDATA0Slot"), title);
        }
        save(
            &saves.join(USER).join("_SaveData").join("SAVEDATA0Slot"),
            "real stray",
        );
        assert_eq!(
            misplaced(&saves, "WXYZ67890"),
            vec![saves.join(USER).join("_SaveData")]
        );
        for invalid in [
            "ABC12345",
            "ABCDE12345",
            "ABCD1234x",
            "ABCD123456",
            "ABCD１２３４５",
        ] {
            assert!(!title_id(invalid));
        }
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn recovery_copies_the_newest_archive_once_and_keeps_every_source() {
        let base = tmp("recover-newest");
        let saves = base.join("saves");
        let user = saves.join(USER);
        let older = user.join("ABCD12345 (imported 20261212-100000)");
        let newer = user.join("ABCD12345 (imported 20261222-100000)");
        save(&older.join("SAVEDATA0Slot"), "older progress");
        save(&newer.join("SAVEDATA0Slot"), "newest progress");
        std::fs::write(newer.join("SAVEDATA0Slot/sce_sys/param.bin"), "metadata").unwrap();
        save(&user.join("WXYZ67890/SAVEDATA0Slot"), "another title");
        std::fs::create_dir_all(user.join("ABCD12345")).unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert!(r.notes.is_empty());
        assert!(r.kept.is_empty());
        assert_eq!(r.imported[0].1, newer.join("SAVEDATA0Slot"));
        assert_eq!(
            std::fs::read_to_string(user.join("ABCD12345/SAVEDATA0Slot/USR-DATA")).unwrap(),
            "newest progress"
        );
        assert_eq!(
            std::fs::read_to_string(user.join("ABCD12345/SAVEDATA0Slot/sce_sys/param.bin")).unwrap(),
            "metadata"
        );
        assert_eq!(
            std::fs::read_to_string(older.join("SAVEDATA0Slot/USR-DATA")).unwrap(),
            "older progress"
        );
        assert_eq!(
            std::fs::read_to_string(newer.join("SAVEDATA0Slot/USR-DATA")).unwrap(),
            "newest progress"
        );
        assert_eq!(
            std::fs::read_to_string(user.join("WXYZ67890/SAVEDATA0Slot/USR-DATA")).unwrap(),
            "another title"
        );
        assert!(!base.join("save-backups").exists());
        assert!(recover_title(&saves, "ABCD12345").imported.is_empty());
        // Deliberately removing recovered progress must not repeat the same recovery.
        std::fs::remove_dir_all(user.join("ABCD12345")).unwrap();
        assert!(recover_title(&saves, "ABCD12345").imported.is_empty());
        assert!(!user.join("ABCD12345").exists());
        assert!(newer.is_dir() && older.is_dir());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn recovery_preserves_current_progress_in_any_data_filename() {
        let base = tmp("recover-current");
        let saves = base.join("saves");
        let user = saves.join(USER);
        save(
            &user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot"),
            "old",
        );
        let own = user.join("ABCD12345/SAVEDATA0Slot");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("different-save.bin"), "current progress").unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert!(r.imported.is_empty() && r.notes.is_empty());
        assert_eq!(
            std::fs::read_to_string(own.join("different-save.bin")).unwrap(),
            "current progress"
        );
        assert!(!own.join("USR-DATA").exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn recovery_keeps_existing_metadata_folders_in_place() {
        let base = tmp("recover-metadata");
        let saves = base.join("saves");
        let user = saves.join(USER);
        let archive = user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot");
        save(&archive, "restored");
        std::fs::write(archive.join("sce_sys/param.bin"), "archived metadata").unwrap();
        let own = user.join("ABCD12345/SAVEDATA0Slot");
        std::fs::create_dir_all(own.join("sce_sys")).unwrap();
        std::fs::write(own.join("sce_sys/param.bin"), "existing metadata").unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert!(r.imported.is_empty());
        assert!(!own.join("USR-DATA").exists());
        assert_eq!(
            std::fs::read_to_string(own.join("sce_sys/param.bin")).unwrap(),
            "existing metadata"
        );
        assert_eq!(
            std::fs::read_to_string(archive.join("sce_sys/param.bin")).unwrap(),
            "archived metadata"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn recovery_does_not_take_foreign_or_malformed_archive_names() {
        let base = tmp("recover-names");
        let saves = base.join("saves");
        let user = saves.join(USER);
        for name in [
            "WXYZ67890 (imported 20261222-100000)",
            "ABCD123450 (imported 20261222-100000)",
            "ABCD12345 (imported yesterday)",
            "ABCD12345 (imported 20261222-100000) extra",
        ] {
            save(&user.join(name).join("SAVEDATA0Slot"), "not this title");
        }
        assert!(recover_title(&saves, "ABCD12345").imported.is_empty());
        assert!(!user.join("ABCD12345").exists());
        assert!(recover_title(&saves, "../ABCD12345").imported.is_empty());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    #[cfg(unix)]
    fn recovery_follows_no_source_links_and_writes_through_no_destination_links() {
        let base = tmp("recover-links");
        let saves = base.join("saves");
        let user = saves.join(USER);
        let archive = user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot");
        save(&archive, "safe progress");
        let outside = base.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("untouched"), "keep").unwrap();
        std::os::unix::fs::symlink(&outside, archive.join("linked-directory")).unwrap();
        std::os::unix::fs::symlink(outside.join("untouched"), archive.join("linked-file")).unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        let own = user.join("ABCD12345/SAVEDATA0Slot");
        assert!(!own.join("linked-directory").exists());
        assert!(!own.join("linked-file").exists());
        std::fs::remove_dir_all(user.join("ABCD12345")).unwrap();
        std::fs::create_dir_all(&user).unwrap();
        std::os::unix::fs::symlink(&outside, user.join("WXYZ67890")).unwrap();
        save(
            &user.join("WXYZ67890 (imported 20261222-100000)/SAVEDATA0Slot"),
            "must not escape",
        );
        let r = recover_title(&saves, "WXYZ67890");
        assert!(r.imported.is_empty());
        assert!(!outside.join("SAVEDATA0Slot").exists());
        assert_eq!(
            std::fs::read_to_string(outside.join("untouched")).unwrap(),
            "keep"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    #[cfg(unix)]
    fn unreadable_recovery_data_leaves_no_fake_save_and_can_be_retried() {
        use std::os::unix::fs::PermissionsExt;
        let base = tmp("recover-unreadable");
        let saves = base.join("saves");
        let user = saves.join(USER);
        let source = user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot");
        save(&source, "original progress");
        std::fs::set_permissions(source.join("USR-DATA"), std::fs::Permissions::from_mode(0)).unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert!(r.imported.is_empty() && !r.notes.is_empty());
        assert!(!user.join("ABCD12345/SAVEDATA0Slot/USR-DATA").exists());
        std::fs::set_permissions(
            source.join("USR-DATA"),
            std::fs::Permissions::from_mode(0o600),
        )
        .unwrap();
        let r = recover_title(&saves, "ABCD12345");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(
            std::fs::read_to_string(user.join("ABCD12345/SAVEDATA0Slot/USR-DATA")).unwrap(),
            "original progress"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn automatic_import_leaves_other_titles_and_manual_import_accepts_them() {
        let base = tmp("top-title"); let saves = base.join("saves");
        let source = saves.join("ABCD12345"); save(&source.join("SAVEDATA0Slot"), "first progress");
        assert!(misplaced(&saves, "WXYZ67890").is_empty());
        assert_eq!(misplaced(&saves, "ABCD12345"), vec![source.clone()]);
        let r = import(&source, &saves, "WXYZ67890", "s");
        assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(std::fs::read_to_string(saves.join(USER).join("WXYZ67890/SAVEDATA0Slot/USR-DATA")).unwrap(), "first progress");
        assert!(misplaced(&saves, "WXYZ67890").is_empty());
        assert_eq!(std::fs::read_to_string(source.join("SAVEDATA0Slot/USR-DATA")).unwrap(), "first progress");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn interrupted_second_file_publishes_no_save_and_next_start_recovers() {
        let base = tmp("recover-interruption"); let saves = base.join("saves"); let user = saves.join(USER);
        let source = user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot");
        save(&source, "complete progress"); std::fs::write(source.join("ZZ-second-file"), "second").unwrap();
        COPY_FAIL_AFTER.with(|v| v.set(Some(1)));
        let r = recover_title(&saves, "ABCD12345");
        COPY_FAIL_AFTER.with(|v| v.set(None));
        assert!(r.imported.is_empty() && !r.notes.is_empty());
        assert!(!user.join("ABCD12345/SAVEDATA0Slot").exists());
        assert!(!user.join("ABCD12345/SAVEDATA0Slot.recovering.tmp").exists());
        let r = recover_title(&saves, "ABCD12345"); assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert_eq!(std::fs::read_to_string(user.join("ABCD12345/SAVEDATA0Slot/USR-DATA")).unwrap(), "complete progress");
        assert_eq!(std::fs::read_to_string(source.join("USR-DATA")).unwrap(), "complete progress");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn a_crashed_recovery_stage_is_not_a_save_and_is_replaced_on_retry() {
        let base = tmp("recover-crash"); let saves = base.join("saves"); let user = saves.join(USER);
        save(&user.join("ABCD12345 (imported 20261222-100000)/SAVEDATA0Slot"), "complete");
        let stage = user.join("ABCD12345/SAVEDATA0Slot.recovering.tmp"); save(&stage, "cut off");
        assert!(find(&user.join("ABCD12345")).is_empty());
        let r = recover_title(&saves, "ABCD12345"); assert_eq!(r.imported.len(), 1, "{:?}", r.notes);
        assert!(!stage.exists());
        assert_eq!(std::fs::read_to_string(user.join("ABCD12345/SAVEDATA0Slot/USR-DATA")).unwrap(), "complete");
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn two_imports_in_one_second_keep_both_backups() {
        // (The review of 2026-11-27: the second backup wrote over the first, the player's own save
        // then nowhere.)
        let base = tmp("twice");
        let saves = base.join("saves");
        let cur = saves.join(USER).join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        save(&cur, "the player's own");
        let a = base.join("a");
        save(&a.join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "first import");
        let b = base.join("b");
        save(&b.join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "second import");
        let r1 = import(&a, &saves, "PPSA01341", "20261127-080000");
        let r2 = import(&b, &saves, "PPSA01341", "20261127-080000");
        assert_eq!((r1.kept.len(), r2.kept.len()), (1, 1));
        assert_ne!(r1.kept[0], r2.kept[0]);
        assert_eq!(std::fs::read_to_string(r1.kept[0].join("USR-DATA")).unwrap(), "the player's own");
        assert_eq!(std::fs::read_to_string(r2.kept[0].join("USR-DATA")).unwrap(), "first import");
        assert_eq!(std::fs::read_to_string(cur.join("USR-DATA")).unwrap(), "second import");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_marked_folder_is_not_found_again() {
        let base = tmp("marked");
        let saves = base.join("saves");
        save(&saves.join("_SaveData").join("PPSA01341").join("SAVEDATA0PlayerProfile0"), "emu");
        assert_eq!(misplaced(&saves, "PPSA01341").len(), 1);
        std::fs::write(saves.join("_SaveData").join(IMPORTED_MARK), "imported").unwrap();
        assert!(misplaced(&saves, "PPSA01341").is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn nothing_to_import_changes_nothing() {
        let base = tmp("empty");
        let from = base.join("PS5 Saves");
        std::fs::create_dir_all(from.join("SAVEDATA0PlayerProfile0")).unwrap();
        let r = import(&from, &base.join("saves"), "PPSA01341", "s");
        assert!(r.imported.is_empty() && r.notes.len() == 1);
        assert!(!base.join("saves").exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
