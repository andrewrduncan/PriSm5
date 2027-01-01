//! The player's add-on packages (DLC): where they are looked for, how each one is identified, and
//! what it is. The game (`prism5`, which mounts them) and PriSm5 OS (which lists them on a game's
//! page) both use this, so the two never disagree.
//!
//! - **Where** (`dirs`): the folders PriSm5 OS hands over in `DS_ADDONS_DIR` (a path list: the
//!   folders chosen in Settings, else an `Add-ons` folder in each games folder), the ones os.txt
//!   names (a game installed as an app or started some other way), then an `Add-ons` folder in
//!   the settings folder, in the data folder and beside the program. A folder that is not there
//!   (a drive not plugged in) is passed over.
//! - **Which** (`walk`): every `.pkg` package, `.zar` archive and unpacked folder (one holding
//!   `sce_sys/param.json`, or named with a content ID), at most three levels down, whatever its
//!   name. `._name` and `.DS_Store` files are passed over, and so are links.
//! - **What** (`identify`), by its contents first: its own `sce_sys/param.json` (`titleId`, the
//!   label at the end of `contentId`, the name in `titleName`); for a package without a usable
//!   one, the package's header; only when neither can be read, its file or folder name
//!   (`EP0102-PPSA02633_00-SF6DLC0000000001.pkg`, or the label alone). When the name and the
//!   contents disagree the contents win (`Found::notes` says so). A base game is never an add-on,
//!   even in the add-ons folder (the games folder chosen as the add-ons folder): a DLC and its
//!   game share the title ID, but only a game has `eboot.bin` and an `applicationCategoryType`
//!   (`is_addon`).
//!
//! What each package is, is kept by its path, size and time (`Seen`, a file), so a package is
//! opened again only when it changed (opening one costs about 0.03 s and 55 MB).
//!
//! A title's add-ons are matched on its title ID but for the last digit, which tells one region's
//! edition from another's (PPSA02632 and PPSA02633): an add-on of either is the game's.

use crate::paths::{read_kv, Paths};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The add-ons folder's name: in a games folder (the default), PriSm5's folders and beside the
/// program.
pub const FOLDER: &str = "Add-ons";
/// The folders PriSm5 OS hands to the game, searched first: a path list (`std::env::join_paths`).
pub const ENV: &str = "DS_ADDONS_DIR";
/// The file that keeps what each package was found to be (`Seen`), in the cache folder.
pub const SEEN_FILE: &str = "add-ons-seen.txt";

const MAX_PARAM_BYTES: u64 = 1 << 20;

/// The add-ons folders of settings that name `games` folders and, maybe, `chosen` add-ons
/// folders: the chosen ones, else an `Add-ons` folder in each games folder.
pub fn chosen_dirs(games: &[PathBuf], chosen: &[PathBuf]) -> Vec<PathBuf> {
    if chosen.is_empty() { games.iter().map(|g| g.join(FOLDER)).collect() } else { chosen.to_vec() }
}

/// The add-ons folders PriSm5 OS's settings (`os.txt` in `user`) name, as `chosen_dirs` gives
/// them.
pub fn from_os_settings(user: &Path) -> Vec<PathBuf> {
    let kv = read_kv(&user.join("os.txt"));
    let list = |k: &str| kv.iter().filter(|(x, v)| x == k && !v.is_empty()).map(|(_, v)| expand(v)).collect::<Vec<_>>();
    chosen_dirs(&list("games"), &list("addons"))
}

/// `~/x` as the home folder's `x` (as os.txt may have it).
pub fn expand(v: &str) -> PathBuf {
    match (v.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => PathBuf::from(v),
    }
}

/// Every folder a game looks in, in order, each once: `DS_ADDONS_DIR`'s, os.txt's, then an
/// `Add-ons` folder in the settings folder (%APPDATA%\PriSm5 on Windows), in the data folder
/// (%LOCALAPPDATA%\PriSm5: a player put packages there on 2026-11-24, unsure which the notes
/// meant) and beside the program. (Whether each is there is the walk's business.)
pub fn dirs(paths: &Paths) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::env::var_os(ENV).map(|l| std::env::split_paths(&l).filter(|p| !p.as_os_str().is_empty()).collect()).unwrap_or_default();
    v.extend(from_os_settings(&paths.user));
    v.extend([paths.user.join(FOLDER), paths.cache.join(FOLDER), paths.exe_dir.join(FOLDER)]);
    let mut out: Vec<PathBuf> = Vec::new();
    for d in v {
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out
}

/// A title ID without its last digit (the region's).
pub fn family(title_id: &str) -> String {
    title_id.trim().chars().take(8).collect()
}

/// Whether a package whose `param.json` is `param` (and which holds `eboot.bin` or not) is an
/// add-on rather than a game. Of the packages seen (seven games, two DLC, 2027-01-01) every game
/// had both, each DLC neither; one of the two alone is taken for a game.
pub fn is_addon(param: &serde_json::Value, has_eboot: bool) -> bool {
    !has_eboot && param.get("applicationCategoryType").is_none()
}

/// A content ID's title ID and label: `EP0102-PPSA02633_00-SF6DLC0000000001` gives
/// (`PPSA02633`, `SF6DLC0000000001`); a name that is the 16-character label alone gives no title.
/// The ID may be followed by anything (`.pkg`).
pub fn content_id(s: &str) -> Option<(Option<String>, String)> {
    let b = s.as_bytes();
    let mut from = 0;
    while let Some(k) = s[from..].find("_00-") {
        let at = from + k;
        if let Some(found) = content_id_at(b, at) {
            return Some(found);
        }
        from = at + 1;
    }
    let stem = s.split('.').next()?;
    (stem.len() == 16).then(|| label_at(stem.as_bytes())).flatten().map(|l| (None, l))
}

/// The content ID whose `_00-` is at `at` in `b`: 4 letters and 5 digits before it, 16 capital
/// letters and digits after.
fn content_id_at(b: &[u8], at: usize) -> Option<(Option<String>, String)> {
    let title = b.get(at.checked_sub(9)?..at)?;
    let ok = title[..4].iter().all(u8::is_ascii_uppercase) && title[4..].iter().all(u8::is_ascii_digit);
    let label = label_at(b.get(at + 4..)?)?;
    ok.then(|| (Some(String::from_utf8_lossy(title).into_owned()), label))
}

fn label_at(b: &[u8]) -> Option<String> {
    let l = b.get(..16)?;
    l.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()).then(|| String::from_utf8_lossy(l).into_owned())
}

/// What a package, archive or folder is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Addon,
    Game,
    /// It could not be read (`Identity::problem` says why); its name may still say what it is.
    Unreadable,
}

/// What `identify` found one package, archive or folder to be.
#[derive(Clone, Debug, PartialEq)]
pub struct Identity {
    pub kind: Kind,
    /// Its game's title ID and its label, by its contents or (unreadable) its name.
    pub title_id: Option<String>,
    pub label: Option<String>,
    /// Its name in its default language, else English (param.json's `titleName`).
    pub name: Option<String>,
    /// The package header's content type (0x21 for both SF6 DLC packages; not relied on yet).
    pub content_type: Option<u32>,
    /// Why it cannot be read.
    pub problem: Option<String>,
    /// Its name said another title or label than its contents.
    pub misnamed: Option<String>,
}

/// One add-on found.
#[derive(Clone, Debug, PartialEq)]
pub struct Addon {
    /// Its entitlement label (`SF6DLC0000000001`).
    pub label: String,
    /// Its game's title ID; None: not known (unreadable, named with the label alone).
    pub title_id: Option<String>,
    /// Its content: the package or archive, or the folder (`content_root`).
    pub path: PathBuf,
    /// Its name (`titleName`).
    pub name: Option<String>,
    /// The package's or archive's size; None for a folder.
    pub size: Option<u64>,
    /// Why it cannot be read (it is kept: the game tries it, the game's page shows why).
    pub problem: Option<String>,
}

impl Addon {
    /// Whether it is an add-on of the title `title_id` (or may be: its title is not known).
    pub fn of(&self, title_id: &str) -> bool {
        self.title_id.as_deref().is_none_or(|t| family(t) == family(title_id))
    }
}

/// A walk's result: the add-ons found (each label once, the first found kept) and, for logs,
/// what each folder held and what was odd (names that disagree with their contents, a label
/// found twice, content types).
#[derive(Clone, Debug, Default)]
pub struct Found {
    pub addons: Vec<Addon>,
    pub places: Vec<String>,
    pub notes: Vec<String>,
}

impl Found {
    /// The add-ons of the title `title_id`.
    pub fn of<'a>(&'a self, title_id: &'a str) -> impl Iterator<Item = &'a Addon> + 'a {
        self.addons.iter().filter(move |a| a.of(title_id))
    }
}

/// Walks `dirs` for add-ons, of the title `title_id` only or (None) of any: each package,
/// archive and unpacked folder identified by its contents (`identify`), base games left out.
/// `seen`: the file that keeps what each one was found to be (`SEEN_FILE`), read and updated.
/// Folders that are not there are passed over (their place says so).
pub fn walk(dirs: &[PathBuf], title_id: Option<&str>, seen: Option<&Path>) -> Found {
    let mut found = Found::default();
    let mut memo = seen.map(Seen::load).unwrap_or_default();
    for dir in dirs {
        if !kind(dir).is_some_and(|t| t.is_dir()) {
            found.places.push(format!("{} (not there)", dir.display()));
            continue;
        }
        let mut w = Walk::default();
        walk_dir(dir, dir, 3, &mut w);
        let (mut kept, mut games): (Vec<(Addon, String)>, Vec<String>) = (Vec::new(), Vec::new());
        for (path, rel) in w.items {
            let id = memo.identify(&path);
            let Some(label) = id.label.clone() else {
                if id.kind != Kind::Game {
                    found.notes.push(format!("{} (what it is for is not known): {}", path.display(), id.problem.as_deref().unwrap_or("it names no label")));
                }
                continue;
            };
            if id.kind == Kind::Game {
                games.push(rel);
                continue;
            }
            let a = Addon { label, title_id: id.title_id.clone(), size: path.is_file().then(|| path.metadata().map(|m| m.len()).ok()).flatten(), path, name: id.name.clone(), problem: id.problem.clone() };
            if title_id.is_some_and(|t| !a.of(t)) {
                continue;
            }
            if let Some(m) = &id.misnamed {
                found.notes.push(format!("{rel}: {m}"));
            }
            if let Some(t) = id.content_type {
                found.notes.push(format!("{} ({rel}): content type {t:#x}", a.label));
            }
            if let Some(first) = found.addons.iter().chain(kept.iter().map(|(k, _)| k)).find(|k| k.label == a.label && k.title_id == a.title_id) {
                found.notes.push(format!("{} is also in {}: the first found, {}, is used", a.label, a.path.display(), first.path.display()));
                continue;
            }
            kept.push((a, rel));
        }
        found.places.push(if kept.is_empty() {
            let some = if w.others.is_empty() { String::new() } else { format!(": {}", w.others.join(", ")) };
            format!("{} ({} files and folders, no add-on among them{some})", dir.display(), w.entries)
        } else {
            format!("{} ({})", dir.display(), kept.iter().map(|(a, rel)| format!("{} from {rel}", a.label)).collect::<Vec<_>>().join(", "))
        });
        if !games.is_empty() {
            found.places.last_mut().unwrap().push_str(&format!("; games passed over: {}", games.join(", ")));
        }
        found.addons.extend(kept.into_iter().map(|(a, _)| a));
    }
    if let Some(f) = seen {
        memo.save(f);
    }
    found
}

#[derive(Default)]
struct Walk {
    /// Each package, archive and folder to identify, with its path from the top folder.
    items: Vec<(PathBuf, String)>,
    entries: usize,
    /// The first files that are none of these.
    others: Vec<String>,
}

fn walk_dir(top: &Path, dir: &Path, depth: u32, w: &mut Walk) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<std::fs::DirEntry> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        // (Not into links or junctions, not a host system's own files.)
        let k = kind(&path);
        if !k.is_some_and(|t| t.is_file() || t.is_dir()) || hidden(&path) {
            continue;
        }
        w.entries += 1;
        let rel = path.strip_prefix(top).unwrap_or(&path).display().to_string();
        if k.is_some_and(|t| t.is_file()) {
            if crate::zar::is_archive_path(&path) {
                w.items.push((path, rel));
            } else if w.others.len() < 8 {
                w.others.push(rel);
            }
            continue;
        }
        let root = content_root(&path);
        if root.join("sce_sys/param.json").is_file() || content_id(&e.file_name().to_string_lossy()).is_some() {
            // (What the folder holds is that package's own.)
            w.items.push((root, rel));
        } else if depth > 0 {
            walk_dir(top, &path, depth - 1, w);
        }
    }
}

/// Where a package's content starts, for the folder `dir`: `dir`, or the folder inside it when
/// an unpacking program put everything in one (at most two deep).
pub fn content_root(dir: &Path) -> PathBuf {
    let mut at = dir.to_path_buf();
    for _ in 0..2 {
        if at.join("sce_sys").is_dir() {
            break;
        }
        let Ok(rd) = std::fs::read_dir(&at) else { break };
        let inside: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| !hidden(p)).collect();
        match inside.as_slice() {
            [one] if kind(one).is_some_and(|t| t.is_dir()) => at = one.clone(),
            _ => break,
        }
    }
    at
}

/// A host system's own file (`.DS_Store`, `._name`), no part of an add-on.
fn hidden(p: &Path) -> bool {
    p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

/// A file's or folder's kind, without following links (None for a link, or a Windows junction).
fn kind(p: &Path) -> Option<std::fs::FileType> {
    let meta = std::fs::symlink_metadata(p).ok()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return None;
        }
    }
    (!meta.file_type().is_symlink()).then_some(meta.file_type())
}

/// What a package, archive or folder is, by its contents first (the module's notes).
pub fn identify(path: &Path) -> Identity {
    let mut id = Identity { kind: Kind::Unreadable, title_id: None, label: None, name: None, content_type: None, problem: None, misnamed: None };
    let named = path.file_name().and_then(|n| content_id(&n.to_string_lossy())).or_else(|| path.parent().and_then(|p| p.file_name()).and_then(|n| content_id(&n.to_string_lossy())));
    match crate::zar::Source::open(path) {
        Err(e) => id.problem = Some(format!("It cannot be opened: {e}")),
        Ok(src) => {
            let pkg = match &src {
                crate::zar::Source::Zar { archive, .. } => match &**archive {
                    crate::zar::Archive::Pkg(p) => Some(p),
                    _ => None,
                },
                _ => None,
            };
            id.content_type = pkg.map(|p| p.content_type());
            let eboot = src.is_file("eboot.bin");
            match read_file(&src, "sce_sys/param.json").and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
                Some(v) => {
                    id.kind = if is_addon(&v, eboot) { Kind::Addon } else { Kind::Game };
                    id.title_id = v.get("titleId").and_then(|t| t.as_str()).map(str::trim).filter(|t| !t.is_empty()).map(String::from);
                    let cid = v.get("contentId").and_then(|c| c.as_str()).map(str::trim).unwrap_or("");
                    if let Some((t, l)) = content_id(cid).filter(|_| cid.len() >= 16) {
                        id.label = Some(l);
                        id.title_id = id.title_id.or(t);
                    } else if cid.len() >= 16 {
                        id.label = label_at(&cid.as_bytes()[cid.len() - 16..]);
                    }
                    id.name = title_name(&v);
                }
                None => match pkg.map(|p| (p.content_id().to_string(), p.title_id().to_string())) {
                    Some((cid, title)) if cid.len() >= 16 => {
                        id.kind = if eboot { Kind::Game } else { Kind::Addon };
                        id.label = label_at(&cid.as_bytes()[cid.len() - 16..]);
                        id.title_id = Some(title).filter(|t| !t.is_empty());
                    }
                    _ => id.problem = Some("Its sce_sys/param.json cannot be read.".into()),
                },
            }
        }
    }
    match (&id.label, named) {
        (None, Some((t, l))) => {
            id.label = Some(l);
            id.title_id = id.title_id.take().or(t);
        }
        (Some(label), Some((t, l))) if *label != l || t.as_ref().is_some_and(|t| id.title_id.as_ref().is_some_and(|x| x != t)) => {
            id.misnamed = Some(format!("named {}{l}, its contents say {}{label}: the contents are used", t.map(|t| format!("{t} ")).unwrap_or_default(), id.title_id.as_ref().map(|t| format!("{t} ")).unwrap_or_default()));
        }
        _ => {}
    }
    id
}

/// A small file of `src`, whole.
fn read_file(src: &crate::zar::Source, name: &str) -> Option<Vec<u8>> {
    if !src.is_file(name) {
        return None;
    }
    let f = src.open_file(name).ok()?;
    let len = f.len().ok()?;
    if len > MAX_PARAM_BYTES {
        return None;
    }
    let mut b = vec![0; len as usize];
    let mut o = 0;
    while o < b.len() {
        match f.read_at(o as u64, &mut b[o..]) {
            Ok(0) | Err(_) => return None,
            Ok(n) => o += n,
        }
    }
    Some(b)
}

/// The name in param.json's default language, else in English, else the first one there.
pub fn title_name(v: &serde_json::Value) -> Option<String> {
    let lp = v.get("localizedParameters")?;
    let name = |lang: &str| lp.get(lang).and_then(|l| l.get("titleName")).and_then(|t| t.as_str()).map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    let default = lp.get("defaultLanguage").and_then(|d| d.as_str()).unwrap_or("en-US");
    name(default).or_else(|| name("en-US")).or_else(|| lp.as_object()?.values().find_map(|l| l.get("titleName")?.as_str().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())))
}

/// What each package was found to be, by its path, size and time (a folder: its param.json's),
/// kept in a file between starts: one line each, tab-separated.
#[derive(Default)]
struct Seen {
    known: HashMap<PathBuf, (String, Identity)>,
    changed: bool,
}

impl Seen {
    fn load(file: &Path) -> Seen {
        let mut s = Seen::default();
        for line in std::fs::read_to_string(file).unwrap_or_default().lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let [path, stamp, kind, title, label, name, ctype, problem, misnamed] = f[..] else { continue };
            let kind = match kind {
                "addon" => Kind::Addon,
                "game" => Kind::Game,
                _ => Kind::Unreadable,
            };
            let o = |v: &str| (!v.is_empty()).then(|| v.to_string());
            let id = Identity { kind, title_id: o(title), label: o(label), name: o(name), content_type: u32::from_str_radix(ctype, 16).ok(), problem: o(problem), misnamed: o(misnamed) };
            s.known.insert(PathBuf::from(path), (stamp.to_string(), id));
        }
        s
    }

    /// `identify`'s answer, kept while the file is unchanged.
    fn identify(&mut self, path: &Path) -> Identity {
        let stamp = stamp(path);
        if let Some((s, id)) = self.known.get(path)
            && *s == stamp
        {
            return id.clone();
        }
        let id = identify(path);
        self.known.insert(path.to_path_buf(), (stamp, id.clone()));
        self.changed = true;
        id
    }

    fn save(&self, file: &Path) {
        if !self.changed {
            return;
        }
        let clean = |v: &Option<String>| v.as_deref().unwrap_or("").replace(['\t', '\n', '\r'], " ");
        let mut lines: Vec<String> = self
            .known
            .iter()
            .filter(|(p, _)| p.exists())
            .map(|(p, (stamp, id))| {
                let kind = match id.kind {
                    Kind::Addon => "addon",
                    Kind::Game => "game",
                    Kind::Unreadable => "unreadable",
                };
                let ctype = id.content_type.map(|t| format!("{t:x}")).unwrap_or_default();
                format!("{}\t{stamp}\t{kind}\t{}\t{}\t{}\t{ctype}\t{}\t{}", p.display(), clean(&id.title_id), clean(&id.label), clean(&id.name), clean(&id.problem), clean(&id.misnamed))
            })
            .filter(|l| l.split('\t').count() == 9)
            .collect();
        lines.sort();
        if let Some(d) = file.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let tmp = file.with_extension(format!("tmp-{}", std::process::id()));
        if std::fs::write(&tmp, lines.join("\n") + "\n").is_ok() {
            let _ = std::fs::rename(&tmp, file);
        }
    }
}

/// A file's size and time; a folder's param.json's (what `identify` reads of it).
fn stamp(path: &Path) -> String {
    let m = if path.is_dir() { std::fs::metadata(path.join("sce_sys/param.json")) } else { std::fs::metadata(path) };
    match m {
        Ok(m) => {
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            format!("{}:{t}", m.len())
        }
        Err(_) => "-".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("prism5-addons-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// An unpacked package: an add-on (no eboot.bin, no category) or its game.
    fn unpacked(dir: &Path, cid: &str, name: &str, game: bool) {
        std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
        let title = &cid[7..16];
        let cat = if game { r#""applicationCategoryType":0,"# } else { "" };
        let p = format!(r#"{{{cat}"contentId":"{cid}","titleId":"{title}","localizedParameters":{{"defaultLanguage":"en-US","en-US":{{"titleName":"{name}"}}}}}}"#);
        std::fs::write(dir.join("sce_sys/param.json"), p).unwrap();
        std::fs::write(dir.join("data.pak"), b"content").unwrap();
        if game {
            std::fs::write(dir.join("eboot.bin"), b"code").unwrap();
        }
    }

    fn zar_of(folder: &Path, out: &Path) {
        crate::convert::convert(&crate::zar::Source::open(folder).unwrap(), out, 1, &|_, _, _| true).unwrap();
    }

    fn labels(f: &Found) -> Vec<(&str, Option<&str>)> {
        f.addons.iter().map(|x| (x.label.as_str(), x.name.as_deref())).collect()
    }

    #[test]
    fn content_ids_in_names() {
        assert_eq!(content_id("EP0102-PPSA02633_00-SF6DLC0000000001.pkg"), Some((Some("PPSA02633".into()), "SF6DLC0000000001".into())));
        assert_eq!(content_id("EP9000-PPSA01341_00-DEMONSSOULSGIFT2"), Some((Some("PPSA01341".into()), "DEMONSSOULSGIFT2".into())));
        assert_eq!(content_id("SF6DLC0000000001.pkg"), Some((None, "SF6DLC0000000001".into())));
        for none in ["Street-Fighter-VI-PPSA02633.zar", "EP0102-PPSA02633_00-short.pkg", "EP9000-PPSA01341_00-demonssoulsgift1", "EP9000-PPSA01341-DEMONSSOULSGIFT1", "PS5 SAVES BACKUP.pkg", "DEMONSSOULSGIFT12.pkg", "common"] {
            assert_eq!(content_id(none), None, "{none}");
        }
        assert_eq!(family("PPSA02633"), "PPSA0263");
    }

    #[test]
    fn addons_and_games_tell_apart() {
        let v = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        assert!(is_addon(&v(r#"{"titleId":"PPSA02633"}"#), false));
        assert!(!is_addon(&v(r#"{"titleId":"PPSA02633"}"#), true));
        assert!(!is_addon(&v(r#"{"applicationCategoryType":0}"#), false));
    }

    #[test]
    fn settings_name_the_folders() {
        let g = [PathBuf::from("/a/games"), PathBuf::from("/b/more games")];
        assert_eq!(chosen_dirs(&g, &[]), [PathBuf::from("/a/games/Add-ons"), PathBuf::from("/b/more games/Add-ons")]);
        assert_eq!(chosen_dirs(&g, &[PathBuf::from("/c")]), [PathBuf::from("/c")]);
        let d = tmp("settings");
        std::fs::write(d.join("os.txt"), "games = /a/games\ngames = /b/more games\naddons =\n").unwrap();
        assert_eq!(from_os_settings(&d), chosen_dirs(&g, &[]));
        std::fs::write(d.join("os.txt"), "games = /a/games\naddons = /x/dlc\naddons = /y/dlc\n").unwrap();
        assert_eq!(from_os_settings(&d), [PathBuf::from("/x/dlc"), PathBuf::from("/y/dlc")]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Packages, archives and folders, renamed or misnamed; hidden files, missing folders and
    /// base games passed over; another region's add-on kept, another title's left out.
    #[test]
    fn identified_by_their_contents() {
        let d = tmp("walk");
        let a = d.join("with space/Add-ons");
        std::fs::create_dir_all(a.join("deeper")).unwrap();
        // A package renamed, one without a usable param.json (its header names it).
        ps5pkg::testpkg::write_addon(&a.join("fighting ground.pkg"), "EP0102-PPSA02633_00-SF6DLC0000000001", "Fighting Ground", true).unwrap();
        ps5pkg::testpkg::write_addon(&a.join("deeper/dlc.pkg"), "EP0102-PPSA02633_00-SF6DLC0000000004", "", false).unwrap();
        // An unpacked folder of any name, of another region's edition.
        unpacked(&a.join("some folder"), "EP0102-PPSA02632_00-SF6DLC0000000002", "World Tour", false);
        // A .zar renamed, and one whose name says another label.
        unpacked(&d.join("src3"), "EP0102-PPSA02633_00-SF6DLC0000000003", "Outfits", false);
        zar_of(&d.join("src3"), &a.join("deeper/outfits.zar"));
        unpacked(&d.join("src5"), "EP0102-PPSA02633_00-SF6DLC0000000005", "Stages", false);
        zar_of(&d.join("src5"), &a.join("EP0102-PPSA02633_00-SF6DLC0000000009.zar"));
        // The game itself, as a folder and a package, and another game's add-on.
        unpacked(&a.join("Street-Fighter-VI-PPSA02633"), "EP0102-PPSA02633_00-STREETFIGHTER006", "Street Fighter 6", true);
        ps5pkg::testpkg::write(&a.join("EP0000-PPSA02633_00-STREETFIGHTER007.pkg")).unwrap();
        unpacked(&a.join("EP0001-PPSA28183_00-OTHERGAMEDLC0001"), "EP0001-PPSA28183_00-OTHERGAMEDLC0001", "Other", false);
        std::fs::write(a.join("._fighting ground.pkg"), b"resource fork").unwrap();
        std::fs::write(a.join(".DS_Store"), b"x").unwrap();
        let dirs = [d.join("not plugged in"), a.clone()];
        let seen = d.join("cache").join(SEEN_FILE);
        let f = walk(&dirs, Some("PPSA02633"), Some(&seen));
        assert_eq!(labels(&f), [("SF6DLC0000000005", Some("Stages")), ("SF6DLC0000000004", None), ("SF6DLC0000000003", Some("Outfits")), ("SF6DLC0000000001", Some("Fighting Ground")), ("SF6DLC0000000002", Some("World Tour"))]);
        assert!(f.addons.iter().all(|x| x.problem.is_none() && x.title_id.is_some()), "{:?}", f.addons);
        assert_eq!(f.addons[2].size, Some(std::fs::metadata(a.join("deeper/outfits.zar")).unwrap().len()));
        assert!(f.places[0].ends_with("(not there)"), "{:?}", f.places);
        assert!(f.places[1].contains("games passed over: EP0000-PPSA02633_00-STREETFIGHTER007.pkg, Street-Fighter-VI-PPSA02633"), "{:?}", f.places);
        assert!(f.notes.iter().any(|n| n.contains("named PPSA02633 SF6DLC0000000009, its contents say PPSA02633 SF6DLC0000000005")), "{:?}", f.notes);
        assert!(f.notes.iter().any(|n| n == "SF6DLC0000000001 (fighting ground.pkg): content type 0x21"), "{:?}", f.notes);
        // (Kept: the second walk reads the kept answers, the same.)
        assert!(std::fs::read_to_string(&seen).unwrap().lines().count() >= 8);
        let again = walk(&dirs, Some("PPSA02633"), Some(&seen));
        assert_eq!(labels(&again), labels(&f));
        // (Any title's: the other game's add-on too.)
        let all = walk(&dirs, None, Some(&seen));
        assert_eq!(all.addons.len(), 6);
        assert_eq!(all.of("PPSA28183").map(|x| x.name.clone().unwrap()).collect::<Vec<_>>(), ["Other"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A package changed in place is read again.
    #[test]
    fn a_changed_package_is_read_again() {
        let d = tmp("changed");
        let p = d.join("dlc.pkg");
        let seen = d.join(SEEN_FILE);
        ps5pkg::testpkg::write_addon(&p, "EP0102-PPSA02633_00-SF6DLC0000000001", "One", true).unwrap();
        assert_eq!(labels(&walk(std::slice::from_ref(&d), None, Some(&seen))), [("SF6DLC0000000001", Some("One"))]);
        std::thread::sleep(std::time::Duration::from_millis(20));
        ps5pkg::testpkg::write_addon(&p, "EP0102-PPSA02633_00-SF6DLC0000000002", "Two", true).unwrap();
        assert_eq!(labels(&walk(std::slice::from_ref(&d), None, Some(&seen))), [("SF6DLC0000000002", Some("Two"))]);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The games folder chosen as the add-ons folder: its games are not add-ons.
    #[test]
    fn games_folder_as_the_addons_folder() {
        let d = tmp("games-as-addons");
        ps5pkg::testpkg::write(&d.join("EP0000-TEST00001_00-SYNTHETICPACKAGE.pkg")).unwrap();
        ps5pkg::testpkg::write(&d.join("Synthetic-Game-TEST00001.pkg")).unwrap();
        let f = walk(std::slice::from_ref(&d), Some("TEST00001"), None);
        assert!(f.addons.is_empty(), "{:?}", f.addons);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A package that cannot be read is kept by its name, with why; the same label twice: the
    /// first one found.
    #[test]
    fn unreadable_and_twice() {
        let d = tmp("unreadable");
        std::fs::write(d.join("EP0102-PPSA02633_00-SF6DLC0000000001.pkg"), b"not a package").unwrap();
        std::fs::write(d.join("broken.pkg"), b"not a package").unwrap();
        ps5pkg::testpkg::write_addon(&d.join("a.pkg"), "EP0102-PPSA02633_00-SF6DLC0000000002", "Two", true).unwrap();
        ps5pkg::testpkg::write_addon(&d.join("b.pkg"), "EP0102-PPSA02633_00-SF6DLC0000000002", "Two", true).unwrap();
        let f = walk(std::slice::from_ref(&d), Some("PPSA02633"), None);
        assert_eq!(labels(&f), [("SF6DLC0000000001", None), ("SF6DLC0000000002", Some("Two"))]);
        assert!(f.addons[0].problem.as_deref().is_some_and(|p| p.starts_with("It cannot be opened")), "{:?}", f.addons[0].problem);
        assert_eq!(f.addons[1].path, d.join("a.pkg"));
        assert!(f.notes.iter().any(|n| n.contains("SF6DLC0000000002 is also in") && n.contains("b.pkg")), "{:?}", f.notes);
        assert!(f.notes.iter().any(|n| n.contains("broken.pkg (what it is for is not known): It cannot be opened")), "{:?}", f.notes);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// More add-ons than the old walk read (32), all found.
    #[test]
    fn many_addons() {
        let d = tmp("many");
        for i in 0..40 {
            unpacked(&d.join(format!("Costume {i:02}")), &format!("EP0001-TEST00001_00-GAMEADDON{i:07}"), &format!("Costume {i}"), false);
        }
        assert_eq!(walk(std::slice::from_ref(&d), Some("TEST00001"), None).addons.len(), 40);
        let _ = std::fs::remove_dir_all(&d);
    }
}
