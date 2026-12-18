//! The games folder: each `.zar` archive or game folder in it, with its title from
//! `sce_sys/param.json` and its own art from `sce_sys` (the icon and the background picture the
//! PS5 shows for it), read from the player's copy in the background.

use dsconfig::zar::Source;
use setup_core::icon::{self, Rgba};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// The icon's candidates in `sce_sys`, first found used.
const ICONS: [&str; 2] = ["sce_sys/icon0.png", "sce_sys/icon0_00.png"];
/// The background's candidates in `sce_sys`.
const BACKGROUNDS: [&str; 3] = ["sce_sys/pic0.png", "sce_sys/pic1.png", "sce_sys/pic2.png"];
/// Pictures are halved until neither side is over this (a 4K background shown on a 1080p
/// screen would only cost memory and upload time).
const MAX_SIDE: u32 = 1920;

/// A game in the games folder.
pub struct Entry {
    /// Its archive or folder.
    pub path: PathBuf,
    /// Its file name in the games folder (the key for recent games and its saves' folder).
    pub file: String,
    pub title: String,
    pub id: String,
    pub version: String,
    /// The file's size (an archive) or None (a folder: not measured).
    pub size: Option<u64>,
    /// PriSm5's own name for the game when it has fixes and checks of its own for it.
    pub profile: Option<&'static str>,
    pub icon: Option<Rgba>,
    pub background: Option<Rgba>,
    /// The game cannot be read: why (it is listed, greyed).
    pub problem: Option<String>,
}

impl Entry {
    /// The folder name for its own saves: the file name without `.zar`.
    pub fn stem(&self) -> &str {
        self.file.strip_suffix(".zar").unwrap_or(&self.file)
    }
}

/// The games' archives and folders in `dir` (archives, and folders that hold `sce_sys` or a
/// folder that does), by name.
pub fn candidates(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
        .filter(|p| dsconfig::zar::is_archive_path(p) || (p.is_dir() && dsconfig::game::locate(p).is_some()))
        .collect();
    v.sort();
    v
}

/// Reads the game at `path` (its title, version and art).
pub fn read(path: &Path) -> Entry {
    let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let size = path.is_file().then(|| path.metadata().map(|m| m.len()).ok()).flatten();
    let mut e = Entry { path: path.to_path_buf(), file: file.clone(), title: file.trim_end_matches(".zar").replace(['-', '_'], " "), id: String::new(), version: String::new(), size, profile: None, icon: None, background: None, problem: None };
    let app = if path.is_dir() { dsconfig::game::locate(path).unwrap_or_else(|| path.to_path_buf()) } else { path.to_path_buf() };
    let src = match Source::open(&app) {
        Ok(s) => s,
        Err(err) => {
            e.problem = Some(err.to_string());
            return e;
        }
    };
    match src.read("sce_sys/param.json").ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        Some(v) => {
            let s = |x: Option<&serde_json::Value>| x.and_then(|x| x.as_str()).map(|x| x.trim().to_string());
            e.id = s(v.get("titleId")).unwrap_or_default();
            e.version = s(v.get("contentVersion")).unwrap_or_default();
            if let Some(t) = title(&v) {
                e.title = t;
            }
        }
        None => e.problem = Some("Its sce_sys/param.json could not be read.".into()),
    }
    e.profile = dsconfig::game::profile_for(&e.id).map(|p| p.name);
    e.icon = picture(&src, &ICONS);
    e.background = picture(&src, &BACKGROUNDS);
    e
}

/// The title in the game's default language, else in English, else the first one there.
fn title(v: &serde_json::Value) -> Option<String> {
    let lp = v.get("localizedParameters")?;
    let name = |lang: &str| lp.get(lang).and_then(|l| l.get("titleName")).and_then(|t| t.as_str()).map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    let default = lp.get("defaultLanguage").and_then(|d| d.as_str()).unwrap_or("en-US");
    name(default).or_else(|| name("en-US")).or_else(|| lp.as_object()?.values().find_map(|l| l.get("titleName")?.as_str().map(|t| t.trim().to_string())))
}

fn picture(src: &Source, names: &[&str]) -> Option<Rgba> {
    let mut img = names.iter().filter(|n| src.is_file(n)).find_map(|n| icon::decode(&src.read(n).ok()?))?;
    while img.w > MAX_SIDE || img.h > MAX_SIDE {
        img = icon::halve(&img);
    }
    Some(img)
}

/// Reads every game in `dir` on a thread of its own: each one sent when read, then None.
pub fn scan(dir: PathBuf, wake: impl Fn() + Send + 'static) -> mpsc::Receiver<Option<Entry>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for p in candidates(&dir) {
            if tx.send(Some(read(&p))).is_err() {
                return;
            }
            wake();
        }
        let _ = tx.send(None);
        wake();
    });
    rx
}

/// "12.3 GB".
pub fn size_text(b: u64) -> String {
    setup_core::gb(b)
}
