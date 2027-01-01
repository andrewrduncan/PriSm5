//! The games folder: each `.zar` archive, `.pkg` package or game folder in it, with its title from
//! `sce_sys/param.json` and its own art from `sce_sys` (the icon and the background picture the
//! PS5 shows for it), read from the player's copy in the background.
//!
//! A package is opened only while it is read here (about 0.03 s and 55 MB while open, for the
//! headers and the file tree): its few `sce_sys` files are read and it is dropped again, so a
//! folder of packages costs no memory once listed. The game's start opens it again.

use dsconfig::zar::Source;
use setup_core::icon::{self, Rgba};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

/// The icon's candidates in `sce_sys`, first found used.
pub const ICONS: [&str; 2] = ["sce_sys/icon0.png", "sce_sys/icon0_00.png"];
/// The background's candidates in `sce_sys`.
pub const BACKGROUNDS: [&str; 3] = ["sce_sys/pic0.png", "sce_sys/pic1.png", "sce_sys/pic2.png"];
/// Pictures are halved until neither side is over this (a 4K background shown on a 1080p
/// screen would only cost memory and upload time).
const MAX_SIDE: u32 = 1920;
const MAX_ICON_SIDE: u32 = 512;
const MAX_ART_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PARAM_BYTES: u64 = 1024 * 1024;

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
    /// It is an add-on (DLC: no `eboot.bin`, no `applicationCategoryType`,
    /// `dsconfig::addons::is_addon`), not a game: not listed.
    pub addon: bool,
    /// Its `sce_sys/param.json` has bit 4 of `attribute3`: it asks for the TV's resolution
    /// (`console::asks_tv_size`), which Console settings' TV resolution answers.
    pub asks_tv_size: bool,
}

impl Entry {
    /// The folder name for its own saves: the file name without `.zar` or `.pkg` (so a package
    /// converted into a `.zar` keeps its saves).
    pub fn stem(&self) -> &str {
        stem_of(&self.file)
    }

    /// Whether it can be converted into a `.zar` (a folder or a `.pkg` package).
    pub fn convertible(&self) -> bool {
        self.path.is_dir() || self.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pkg"))
    }
}

/// A game's file name without its archive extension, `.zar` or `.pkg` (letters' case ignored).
pub fn stem_of(file: &str) -> &str {
    let n = file.len();
    if n > 4 && file.is_char_boundary(n - 4) && [".zar", ".pkg"].iter().any(|x| file[n - 4..].eq_ignore_ascii_case(x)) {
        &file[..n - 4]
    } else {
        file
    }
}

/// The games' archives and folders in `dir` (`.zar` archives, `.pkg` packages, and folders that
/// hold `sce_sys` or a folder that does), by name.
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

/// The game's files at `path`: an archive as it is, a folder at its application folder.
pub fn source(path: &Path) -> std::io::Result<Source> {
    let app = if path.is_dir() { dsconfig::game::locate(path).unwrap_or_else(|| path.to_path_buf()) } else { path.to_path_buf() };
    Source::open(&app)
}

/// Reads the game at `path` (its title, version and art). A package is open only while this
/// runs (`src` is dropped at its end).
pub fn read(path: &Path) -> Entry {
    read_entry(path, None, true, true)
}

/// Direct starts need the game metadata only.
pub fn read_metadata(path: &Path) -> Entry {
    read_entry(path, None, false, false)
}

fn read_entry(path: &Path, cache: Option<&Path>, with_icon: bool, with_background: bool) -> Entry {
    let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let size = path.is_file().then(|| path.metadata().map(|m| m.len()).ok()).flatten();
    let mut e = Entry { path: path.to_path_buf(), file: file.clone(), title: stem_of(&file).replace(['-', '_'], " "), id: String::new(), version: String::new(), size, profile: None, icon: None, background: None, problem: None, addon: false, asks_tv_size: false };
    let mut reader = LibraryReader::new(path, cache);
    match reader.read("sce_sys/param.json", MAX_PARAM_BYTES).and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        Some(v) => {
            let s = |x: Option<&serde_json::Value>| x.and_then(|x| x.as_str()).map(|x| x.trim().to_string());
            e.id = s(v.get("titleId")).unwrap_or_default();
            e.version = s(v.get("contentVersion")).unwrap_or_default();
            if e.id.is_empty() {
                e.problem = Some("Its sce_sys/param.json has no title ID.".into());
            }
            if let Some(t) = dsconfig::addons::title_name(&v) {
                e.title = t;
            }
            // (Only what has no category is looked into further: games have one.)
            e.addon = v.get("applicationCategoryType").is_none() && dsconfig::addons::is_addon(&v, reader.has("eboot.bin"));
            e.asks_tv_size = crate::console::asks_tv_size(&v);
        }
        None => e.problem = Some(reader.opened.as_ref().and_then(|s| s.as_ref().err()).cloned().unwrap_or_else(|| "Its sce_sys/param.json could not be read.".into())),
    }
    e.profile = dsconfig::game::profile_for(&e.id).map(|p| p.name);
    if with_icon {
        e.icon = picture(&mut reader, &ICONS, MAX_ICON_SIDE);
    }
    if with_background {
        e.background = picture(&mut reader, &BACKGROUNDS, MAX_SIDE);
    }
    e
}

/// The cache contains only the small metadata and original PNG files read from archives. A
/// changed archive invalidates its entries; folders are read directly since their files can
/// change independently. Cached bytes are optional and every PNG is validated on decoding.
struct ArchiveCache {
    dir: PathBuf,
    stamp: u64,
}

impl ArchiveCache {
    fn new(path: &Path, cache: &Path) -> Option<Self> {
        let metadata = path.metadata().ok()?;
        if !metadata.is_file() {
            return None;
        }
        let mut stamp = DefaultHasher::new();
        metadata.len().hash(&mut stamp);
        metadata.modified().ok()?.hash(&mut stamp);
        metadata.created().ok().hash(&mut stamp);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            metadata.dev().hash(&mut stamp);
            metadata.ino().hash(&mut stamp);
            metadata.ctime().hash(&mut stamp);
            metadata.ctime_nsec().hash(&mut stamp);
        }
        Some(Self { dir: cache.join(cache_key(path)), stamp: stamp.finish() })
    }

    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(Path::new(name).file_name().unwrap())
    }

    /// None means a cache miss; an empty cached payload represents a missing optional file.
    fn get(&self, name: &str, max: u64) -> Option<Vec<u8>> {
        let mut file = std::fs::File::open(self.file(name)).ok()?;
        let mut stamp = [0; 8];
        file.read_exact(&mut stamp).ok()?;
        if u64::from_le_bytes(stamp) != self.stamp {
            return None;
        }
        let mut bytes = Vec::new();
        file.take(max + 1).read_to_end(&mut bytes).ok()?;
        (bytes.len() as u64 <= max).then_some(bytes)
    }

    fn put(&self, name: &str, bytes: &[u8]) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = self.file(name);
        let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(&self.dir)?;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&self.stamp.to_le_bytes())?;
            file.write_all(bytes)?;
            drop(file);
            std::fs::rename(&tmp, &path)
        };
        if write().is_err() {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

/// The cache folder name of the archive at `path`.
fn cache_key(path: &Path) -> String {
    let mut key = DefaultHasher::new();
    path.hash(&mut key);
    format!("{:016x}", key.finish())
}

/// Removes cached artwork of archives no longer in the games folder (moved, renamed or deleted).
/// Only folders named like the cache's own are touched.
fn prune(cache: &Path, games: &[PathBuf]) {
    let Ok(rd) = std::fs::read_dir(cache) else { return };
    let keep: std::collections::HashSet<String> = games.iter().map(|p| cache_key(p)).collect();
    for d in rd.flatten() {
        let name = d.file_name().to_string_lossy().into_owned();
        if name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit()) && !keep.contains(&name) {
            let _ = std::fs::remove_dir_all(d.path());
        }
    }
}

/// Opens the package tree only if a small file was not cached.
struct LibraryReader<'a> {
    path: &'a Path,
    cache: Option<ArchiveCache>,
    opened: Option<Result<Source, String>>,
}

impl<'a> LibraryReader<'a> {
    fn new(path: &'a Path, cache: Option<&Path>) -> Self {
        Self { path, cache: cache.and_then(|c| ArchiveCache::new(path, c)), opened: None }
    }

    fn read(&mut self, name: &str, max: u64) -> Option<Vec<u8>> {
        if let Some(bytes) = self.cache.as_ref().and_then(|c| c.get(name, max)) {
            return (!bytes.is_empty()).then_some(bytes);
        }
        let src = self.opened.get_or_insert_with(|| source(self.path).map_err(|e| e.to_string())).as_ref().ok()?;
        if !src.is_file(name) {
            if let Some(cache) = &self.cache {
                cache.put(name, &[]);
            }
            return None;
        }
        let file = src.open_file(name).ok()?;
        let len = file.len().ok()?;
        if len > max {
            return None;
        }
        let mut bytes = vec![0; len as usize];
        let mut offset = 0;
        while offset < bytes.len() {
            let n = file.read_at(offset as u64, &mut bytes[offset..]).ok()?;
            if n == 0 {
                return None;
            }
            offset += n;
        }
        if let Some(cache) = &self.cache {
            cache.put(name, &bytes);
        }
        Some(bytes)
    }

    /// Whether the game holds the file `name` (kept in the cache as `<name>.present`).
    fn has(&mut self, name: &str) -> bool {
        let key = format!("{name}.present");
        if let Some(b) = self.cache.as_ref().and_then(|c| c.get(&key, 1)) {
            return b == b"1";
        }
        let Some(src) = self.opened.get_or_insert_with(|| source(self.path).map_err(|e| e.to_string())).as_ref().ok() else { return false };
        let has = src.is_file(name);
        if let Some(cache) = &self.cache {
            cache.put(&key, if has { b"1" } else { b"0" });
        }
        has
    }
}

fn picture(reader: &mut LibraryReader<'_>, names: &[&str], max_side: u32) -> Option<Rgba> {
    let mut img = names.iter().find_map(|n| icon::decode(&reader.read(n, MAX_ART_BYTES)?))?;
    while img.w > max_side || img.h > max_side {
        img = icon::halve(&img);
    }
    Some(img)
}

/// Reads the chosen background only when the home screen needs it.
pub fn background(path: &Path, cache: &Path) -> Option<Rgba> {
    picture(&mut LibraryReader::new(path, Some(cache)), &BACKGROUNDS, MAX_SIDE)
}

/// Reads every game in the folders `dirs` on a thread of its own: each one sent when read, then
/// None. A folder that is not there (a drive not plugged in) gives none; add-ons are left out.
pub fn scan(dirs: Vec<PathBuf>, cache: PathBuf, wake: impl Fn() + Send + 'static) -> mpsc::Receiver<Option<Entry>> {
    let (tx, rx) = mpsc::sync_channel(4);
    std::thread::spawn(move || {
        let games: Vec<PathBuf> = dirs.iter().flat_map(|d| candidates(d)).collect();
        for p in &games {
            let e = read_entry(p, Some(&cache), true, false);
            if e.addon {
                continue;
            }
            if tx.send(Some(e)).is_err() {
                return;
            }
            wake();
        }
        prune(&cache, &games);
        let _ = tx.send(None);
        wake();
    });
    rx
}

/// The add-ons in `dirs`, of every game (`dsconfig::addons::walk`), read once on a thread of its
/// own; `seen`: what each package was found to be, kept between scans.
pub fn scan_addons(dirs: Vec<PathBuf>, seen: PathBuf, wake: impl Fn() + Send + 'static) -> mpsc::Receiver<dsconfig::addons::Found> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(dsconfig::addons::walk(&dirs, None, Some(&seen)));
        wake();
    });
    rx
}

/// "12.3 GB".
pub fn size_text(b: u64) -> String {
    setup_core::gb(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("prism5-os-library-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn stems() {
        assert_eq!(stem_of("GTA6-PPSA38500.pkg"), "GTA6-PPSA38500");
        assert_eq!(stem_of("Demons-Souls.ZAR"), "Demons-Souls");
        assert_eq!(stem_of("My Game v1.0"), "My Game v1.0");
        assert_eq!(stem_of(".pkg"), ".pkg");
    }

    #[test]
    fn direct_launch_reads_metadata_without_artwork() {
        let d = tmp("metadata");
        let sys = d.join("sce_sys");
        std::fs::create_dir_all(&sys).unwrap();
        std::fs::write(sys.join("param.json"), br#"{"titleId":"TEST00001"}"#).unwrap();
        let png = setup_core::png::rgba(1, 1, &[255, 255, 255, 255]);
        std::fs::write(sys.join("icon0.png"), &png).unwrap();
        std::fs::write(sys.join("pic0.png"), &png).unwrap();
        let metadata = read_metadata(&d);
        assert_eq!(metadata.id, "TEST00001");
        assert!(metadata.icon.is_none() && metadata.background.is_none());
        let listed = read(&d);
        assert!(listed.icon.is_some() && listed.background.is_some());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn archive_cache_reuses_metadata_and_invalidates_changed_files() {
        let d = tmp("cache");
        let path = d.join("Game.pkg");
        let cache = d.join("cache");
        ps5pkg::testpkg::write(&path).unwrap();
        let mut reader = LibraryReader::new(&path, Some(&cache));
        let param = reader.read("sce_sys/param.json", MAX_PARAM_BYTES).unwrap();
        assert!(reader.opened.is_some());
        drop(reader);
        let mut reader = LibraryReader::new(&path, Some(&cache));
        assert_eq!(reader.read("sce_sys/param.json", MAX_PARAM_BYTES), Some(param));
        assert!(reader.opened.is_none(), "cached metadata did not reopen the package");
        let stale = cache.join("0123456789abcdef");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::create_dir_all(cache.join("not-ours")).unwrap();
        prune(&cache, std::slice::from_ref(&path));
        assert!(!stale.exists() && cache.join("not-ours").exists() && cache.join(cache_key(&path)).exists());
        std::fs::write(&path, b"changed package").unwrap();
        let mut reader = LibraryReader::new(&path, Some(&cache));
        assert!(reader.read("sce_sys/param.json", MAX_PARAM_BYTES).is_none());
        assert!(reader.opened.is_some());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn packages_are_listed_and_read() {
        let d = tmp("pkg");
        ps5pkg::testpkg::write(&d.join("Synthetic-Game.pkg")).unwrap();
        std::fs::write(d.join("notes.txt"), b"x").unwrap();
        std::fs::write(d.join("Half.zar.partial"), b"x").unwrap();
        let found = candidates(&d);
        assert_eq!(found, [d.join("Synthetic-Game.pkg")]);
        let e = read(&found[0]);
        assert!(e.problem.is_none(), "{:?}", e.problem);
        assert_eq!((e.file.as_str(), e.stem(), e.id.as_str()), ("Synthetic-Game.pkg", "Synthetic-Game", "TEST00001"));
        // (No titles in its param.json: the file's name.)
        assert_eq!(e.title, "Synthetic Game");
        assert_eq!(e.size, Some(std::fs::metadata(&found[0]).unwrap().len()));
        assert!(e.convertible());
        // Converted, it is listed beside the package under the same stem (the same saves).
        let src = source(&found[0]).unwrap();
        let out = dsconfig::convert::zar_beside(&found[0]);
        dsconfig::convert::convert(&src, &out, 2, &|_, _, _| true).unwrap();
        let both = candidates(&d);
        assert_eq!(both, [d.join("Synthetic-Game.pkg"), d.join("Synthetic-Game.zar")]);
        let z = read(&both[1]);
        assert!(z.problem.is_none() && !z.convertible() && z.stem() == e.stem() && z.id == e.id);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// DLC in a games folder is not listed as a game; games in two folders, one of them not
    /// there, are.
    #[test]
    fn addons_are_not_games() {
        let (a, b) = (tmp("two-a"), tmp("two-b"));
        ps5pkg::testpkg::write(&a.join("Game.pkg")).unwrap();
        ps5pkg::testpkg::write_addon(&a.join("EP0000-TEST00001_00-SOMEADDON0000001.pkg"), "EP0000-TEST00001_00-SOMEADDON0000001", "Costume", true).unwrap();
        ps5pkg::testpkg::write(&b.join("Other.pkg")).unwrap();
        let cache = a.join("cache");
        let rx = scan(vec![a.clone(), a.join("unplugged"), b.clone()], cache.clone(), || {});
        let mut files = Vec::new();
        while let Ok(Some(e)) = rx.recv() {
            files.push(e.file);
        }
        assert_eq!(files, ["Game.pkg", "Other.pkg"]);
        // (Again, from the cache.)
        let rx = scan(vec![a.clone()], cache, || {});
        assert_eq!(rx.recv().unwrap().unwrap().file, "Game.pkg");
        assert!(rx.recv().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}
