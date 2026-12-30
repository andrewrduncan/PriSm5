//! Guest file system: mount table, path resolution and file descriptors.
//!
//! `/app0` layers the update tree over the base tree and is read-only. Writable
//! mounts live under the project's local-data runtime directory. Paths are
//! normalized component by component and can never escape a mount root. The
//! game can also be an archive, a `.zar` or a PS5 package (`.pkg`), mounted the
//! same way (`mount_game`, `dsconfig::zar::Archive`): its files are read from it
//! in place, decompressed into the title's buffers (`Kind::Zar`), read-only.

use super::errno::*;
use super::{posix_ret, sce};
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use dsconfig::zar::{Archive, Source};
use parking_lot::{Mutex, RwLock};
use std::fs::{File, OpenOptions};
use crate::platform::files::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const O_WRONLY: i32 = 0x1;
pub const O_RDWR: i32 = 0x2;
pub const O_ACCMODE: i32 = 0x3;
pub const O_APPEND: i32 = 0x8;
pub const O_CREAT: i32 = 0x200;
pub const O_TRUNC: i32 = 0x400;
pub const O_EXCL: i32 = 0x800;
pub const O_DIRECTORY: i32 = 0x20000;

#[derive(Clone)]
pub struct Mount {
    pub prefix: String,
    pub layers: Vec<PathBuf>,
    /// The game's archive (`.zar` or `.pkg`) and its folder in it ("" for its root): read-only,
    /// no host layers.
    pub zar: Option<(Arc<Archive>, String)>,
    pub writable: bool,
}

static MOUNTS: RwLock<Vec<Mount>> = RwLock::new(Vec::new());

pub fn mount(prefix: &str, layers: Vec<PathBuf>, writable: bool) {
    crate::info!("mount {prefix} -> {:?} writable={writable}", layers);
    add_mount(Mount { prefix: prefix.to_string(), layers, zar: None, writable });
}

/// Mounts the game's files read-only: its folder, or its archive.
pub fn mount_game(prefix: &str, src: &Source) {
    match src {
        Source::Dir(p) => mount(prefix, vec![p.clone()], false),
        Source::Zar { archive, base } => {
            crate::info!("mount {prefix} -> the {} {} (its folder '{base}') writable=false", archive.kind(), archive.path().display());
            add_mount(Mount { prefix: prefix.to_string(), layers: Vec::new(), zar: Some((archive.clone(), base.clone())), writable: false });
        }
    }
}

fn add_mount(mount: Mount) {
    let mut m = MOUNTS.write();
    m.retain(|x| x.prefix != mount.prefix);
    m.push(mount);
    m.sort_by(|a, b| b.prefix.len().cmp(&a.prefix.len()));
}

pub fn unmount(prefix: &str) {
    MOUNTS.write().retain(|x| x.prefix != prefix);
}

fn normalize(path: &str) -> Option<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    for c in path.split('/') {
        match c {
            "" | "." => {}
            ".." => {
                out.pop()?;
            }
            c => {
                if c.chars().any(|ch| matches!(ch, ':' | '\\' | '*' | '?' | '"' | '<' | '>' | '|') || (ch as u32) < 0x20) {
                    return None;
                }
                out.push(c.to_string());
            }
        }
    }
    Some(out)
}

pub struct Resolved {
    pub candidates: Vec<PathBuf>,
    pub writable: bool,
    /// On the game's archive: the archive and the path in it (`candidates` is empty).
    pub zar: Option<(Arc<Archive>, String)>,
}

/// Where a title's path leads; None if nowhere. The empty path leads nowhere (POSIX: ENOENT), not
/// to the folder the title runs in: Jak and Daxter: The Lost Frontier reads the file whose name it
/// has, none before its first save, and took the size of the error it got for reading a folder
/// (2026-12-30).
pub fn resolve(guest: &str) -> Option<Resolved> {
    if guest.is_empty() {
        return None;
    }
    let abs = if guest.starts_with('/') { guest.to_string() } else { format!("/app0/{guest}") };
    let comps = normalize(&abs)?;
    let mounts = MOUNTS.read();
    for m in mounts.iter() {
        let pre = normalize(&m.prefix)?;
        if comps.len() >= pre.len() && comps[..pre.len()] == pre[..] {
            if let Some((a, base)) = &m.zar {
                let rel = crate::game::join(base, &comps[pre.len()..].join("/"));
                return Some(Resolved { candidates: Vec::new(), writable: false, zar: Some((a.clone(), rel)) });
            }
            let rel: PathBuf = comps[pre.len()..].iter().collect();
            return Some(Resolved { candidates: crate::platform::files::candidates(&m.layers, &rel, m.writable)?, writable: m.writable, zar: None });
        }
    }
    None
}

/// Metadata of a path on a read-only mount.
#[derive(Clone, Copy, Debug)]
pub struct CachedMeta {
    pub is_dir: bool,
    pub size: u64,
    pub mtime: [i64; 2],
}

/// Directory listings of read-only mounts (the protected game tree does not
/// change during a run): each directory is enumerated once, and existence,
/// size and stat queries become lookups. On Windows the listing carries
/// sizes and times, so no file is opened. Names are case-insensitive, as on
/// the host file system.
static RO_DIRS: Mutex<Option<std::collections::HashMap<PathBuf, Arc<std::collections::HashMap<String, CachedMeta>>>>> = Mutex::new(None);

fn ro_dir(dir: &Path) -> Option<Arc<std::collections::HashMap<String, CachedMeta>>> {
    if let Some(d) = RO_DIRS.lock().as_ref().and_then(|m| m.get(dir).cloned()) {
        return Some(d);
    }
    let mut listing = std::collections::HashMap::new();
    match std::fs::read_dir(dir) {
        Ok(rd) => {
            for e in rd.flatten() {
                let Ok(md) = e.metadata() else { continue };
                let mtime = md
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| [d.as_secs() as i64, d.subsec_nanos() as i64])
                    .unwrap_or([0, 0]);
                listing.insert(e.file_name().to_string_lossy().to_lowercase(), CachedMeta { is_dir: md.is_dir(), size: md.len(), mtime });
            }
        }
        Err(_) => {
            // Missing directory: cache the empty listing too.
        }
    }
    let d = Arc::new(listing);
    RO_DIRS.lock().get_or_insert_with(Default::default).insert(dir.to_path_buf(), d.clone());
    Some(d)
}

/// Cached metadata of a host path on a read-only mount (mount roots included).
pub fn ro_meta(host: &Path) -> Option<CachedMeta> {
    match (host.parent(), host.file_name()) {
        (Some(parent), Some(name)) => ro_dir(parent)?.get(&name.to_string_lossy().to_lowercase()).copied(),
        _ => std::fs::metadata(host).ok().map(|md| CachedMeta { is_dir: md.is_dir(), size: md.len(), mtime: [0, 0] }),
    }
}

/// Where a guest path's file is: a host path, or a node of the game's archive.
#[derive(Clone)]
pub enum Found {
    Host(PathBuf),
    Zar(Arc<Archive>, u32),
}

fn time_pair(t: Option<std::time::SystemTime>) -> [i64; 2] {
    t.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| [d.as_secs() as i64, d.subsec_nanos() as i64]).unwrap_or([0, 0])
}

/// An archive node's metadata (the archive file's write time as its own).
fn zar_meta(a: &Archive, n: u32) -> CachedMeta {
    CachedMeta { is_dir: a.is_dir(n), size: a.file_size(n), mtime: time_pair(a.modified()) }
}

/// The resolved path's file (first existing layer) as the game tree has it, the port's extended
/// copies aside (`guest_meta`).
fn locate_in(r: &Resolved) -> Option<(Found, CachedMeta)> {
    if let Some((a, p)) = &r.zar {
        let n = a.lookup(p)?;
        return Some((Found::Zar(a.clone(), n), zar_meta(a, n)));
    }
    if !r.writable {
        return r.candidates.iter().find_map(|p| ro_meta(p).map(|m| (Found::Host(p.clone()), m)));
    }
    let p = r.candidates.iter().find(|p| p.exists())?;
    let md = std::fs::metadata(p).ok()?;
    Some((Found::Host(p.clone()), CachedMeta { is_dir: md.is_dir(), size: md.len(), mtime: time_pair(md.modified().ok()) }))
}

/// Whether a guest path exists (the game tree's own files).
pub fn exists(guest: &str) -> bool {
    resolve(guest).is_some_and(|r| locate_in(&r).is_some())
}

/// A game file's bytes as the game tree has them (its folder or its archive; the port's
/// extended copies aside).
pub fn read_file(guest: &str) -> std::io::Result<Vec<u8>> {
    let not_found = || std::io::Error::new(std::io::ErrorKind::NotFound, format!("{guest}: not found"));
    let r = resolve(guest).ok_or_else(not_found)?;
    match locate_in(&r) {
        Some((Found::Host(p), m)) if !m.is_dir => std::fs::read(p),
        Some((Found::Zar(a, n), m)) if !m.is_dir => a.read_all(n),
        _ => Err(not_found()),
    }
}

/// Where a guest path's file is and its metadata (first existing layer).
pub fn guest_meta(guest: &str) -> Option<(Found, CachedMeta)> {
    let r = resolve(guest)?;
    let found = locate_in(&r);
    if r.writable {
        return found;
    }
    match (found, crate::platform::file_hooks::generated(guest)) {
        // A title file the port extends: its extended size.
        (Some((p, m)), Some(d)) => Some((p, CachedMeta { size: d.len() as u64, ..m })),
        // A file the port adds (served from memory; its host path is never opened).
        (None, Some(d)) => Some((Found::Host(r.candidates.first().cloned().unwrap_or_default()), CachedMeta { is_dir: false, size: d.len() as u64, mtime: [0, 0] })),
        (found, _) => found,
    }
}

// ---------------------------------------------------------------------------
// File descriptors

pub enum Kind {
    File { file: File, writable: bool },
    /// Content the port serves from memory (`crate::pcsettings`: title files it extends).
    Mem(Arc<Vec<u8>>),
    /// A file of the game's archive (read-only).
    Zar { archive: Arc<Archive>, node: u32 },
    Dir { entries: Vec<(String, bool)> },
    Console(i32),
}

pub struct Fd {
    pub kind: Kind,
    pub pos: Mutex<u64>,
    pub path: String,
}

static FDS: Mutex<Vec<Option<Arc<Fd>>>> = Mutex::new(Vec::new());

fn alloc_fd(fd: Fd) -> i32 {
    let mut t = FDS.lock();
    if t.is_empty() {
        t.push(Some(Arc::new(Fd { kind: Kind::Console(0), pos: Mutex::new(0), path: "stdin".into() })));
        t.push(Some(Arc::new(Fd { kind: Kind::Console(1), pos: Mutex::new(0), path: "stdout".into() })));
        t.push(Some(Arc::new(Fd { kind: Kind::Console(2), pos: Mutex::new(0), path: "stderr".into() })));
    }
    let a = Arc::new(fd);
    for (i, s) in t.iter_mut().enumerate().skip(3) {
        if s.is_none() {
            *s = Some(a);
            return i as i32;
        }
    }
    t.push(Some(a));
    (t.len() - 1) as i32
}

/// The guest's open descriptors: all, and those holding a host file (`fds` control command).
pub fn open_counts() -> (usize, usize) {
    let t = FDS.lock();
    let open = t.iter().skip(3).flatten();
    let all = open.clone().count();
    let host = open.filter(|f| matches!(f.kind, Kind::File { .. })).count();
    (all, host)
}

fn get_fd(fd: i32) -> Option<Arc<Fd>> {
    if (0..=2).contains(&fd) {
        return Some(Arc::new(Fd { kind: Kind::Console(fd), pos: Mutex::new(0), path: "console".into() }));
    }
    FDS.lock().get(fd as usize).and_then(|s| s.clone())
}

/// The folders directly in guest folder `dir` (names), from the host or the game's archive.
pub fn guest_subdirs(dir: &str) -> Vec<String> {
    let Some(r) = resolve(dir) else { return Vec::new() };
    let entries: Vec<(String, bool)> = match &r.zar {
        Some((a, rel)) => a.lookup(rel).filter(|&n| a.is_dir(n)).map(|n| a.list(n).into_iter().map(|e| (e.name, e.dir)).collect()).unwrap_or_default(),
        None => list_dir(&r.candidates),
    };
    entries.into_iter().filter(|(n, d)| *d && n != "." && n != "..").map(|(n, _)| n).collect()
}

fn list_dir(cands: &[PathBuf]) -> Vec<(String, bool)> {
    let mut seen = std::collections::BTreeMap::new();
    for c in cands {
        if let Ok(rd) = std::fs::read_dir(c) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                seen.entry(name).or_insert(is_dir);
            }
        }
    }
    let mut v = vec![(".".to_string(), true), ("..".to_string(), true)];
    v.extend(seen);
    hide_companions(&mut v);
    v
}

/// Leaves out of a folder's listing the `._name` beside each `name`: macOS keeps a file's extended
/// attributes in such a companion on drives that have none (exFAT), and a game packed there has one
/// for every file. A title that goes through a folder takes them for its own files (Jak and Daxter:
/// The Lost Frontier read `._Modern.json` as a preset, 2026-12-30).
fn hide_companions(entries: &mut Vec<(String, bool)>) {
    if entries.iter().any(|e| e.0.starts_with("._")) {
        let names: std::collections::HashSet<String> = entries.iter().map(|e| e.0.clone()).collect();
        entries.retain(|e| !e.0.strip_prefix("._").is_some_and(|of| names.contains(of)));
    }
}

#[test]
fn the_empty_path_is_no_file() {
    assert!(resolve("").is_none());
    assert_eq!(vfs_open("", 0, 0), sce(ENOENT));
    let mut st = Stat::default();
    assert_eq!(stat_path("", &mut st), sce(ENOENT));
}

#[test]
fn a_listing_leaves_out_macos_companions() {
    let mut v: Vec<(String, bool)> = [".", "..", "._Modern.json", "._alone", "Modern.json", "._sub", "sub"].iter().map(|n| (n.to_string(), false)).collect();
    hide_companions(&mut v);
    let names: Vec<&str> = v.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(names, [".", "..", "._alone", "Modern.json", "sub"]);
}

fn io_errno(e: &std::io::Error) -> i32 {
    use std::io::ErrorKind::*;
    match e.kind() {
        NotFound => ENOENT,
        PermissionDenied => EACCES,
        AlreadyExists => EEXIST,
        InvalidInput => EINVAL,
        DirectoryNotEmpty => ENOTEMPTY,
        NotADirectory => ENOTDIR,
        IsADirectory => EISDIR,
        _ => EIO,
    }
}

/// Opens a guest path. Returns fd or SCE error.
/// The developer command line the title reads at boot after its own
/// (/app0/misc/gamecommandlineargs.txt): `+convar=value` settings and
/// commands. The runtime adds its title settings to it (`title_args`).
const DEVLOG_ARGS: &str = "/devlog/app/commandlineargs.txt";

/// Title settings the runtime passes on the developer command line unless
/// `DS_GAME_ARGS` replaces them (`none`: nothing). Physics takes fixed
/// 1/59.94 s steps, at most `physicsMaxUpdateStepsPerFrame` per frame
/// (title default 1: below 60 fps physics ran at frame rate / 60, ~0.35x
/// real time at 21 fps); 6 covers the title's 0.1 s frame-step cap
/// (`gameMaxDeltaTime`) with the same step (FINDINGS.md 2026-10-15). The
/// texture streaming pool fills the title's memory up to
/// `texturePoolLowMemoryLimitMiBs` (title default 300) of free pages; our
/// stalls hold back what the title frees, and a first session ran out of
/// memory (its own stop, free pages 1 MiB): 600 keeps ~300 MiB more free
/// (FINDINGS.md 2026-10-25).
const TITLE_ARGS: &str = "+physicsMaxUpdateStepsPerFrame=6 +texturePoolLowMemoryLimitMiBs=600";

fn title_args() -> Option<String> {
    // (`;` separates settings too: run drivers pass variables without spaces.)
    let v = std::env::var("DS_GAME_ARGS").unwrap_or_else(|_| TITLE_ARGS.to_string()).replace(';', " ");
    let mut v = v.trim().to_string();
    if v == "none" {
        v.clear();
    }
    // The PC settings the title takes at boot (the SETTINGS screen's PC tab): the logos.
    if crate::platform::file_hooks::setting("Setting_PC_SkipIntro") == Some(1) {
        v.push_str(" +cp11_debug_skipSplashScreens=1");
    }
    // `DS_BENCH_PLAN`: the benchmark's automation plan from boot (`bench`).
    if let Some(b) = crate::bench::title_args() {
        v.push(' ');
        v.push_str(&b);
    }
    let v = v.trim();
    (!v.is_empty()).then(|| v.to_string())
}

/// Opens the developer command line with the runtime's title settings
/// added: the file's own content (if any) and then `extra`, served from a
/// merged copy in the run directory (`title-commandline.txt`).
fn open_merged_args(r: &Resolved, path: &str, extra: &str) -> Option<i32> {
    let own = r.candidates.iter().find(|p| p.is_file()).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let own = own.trim_end();
    let merged = if own.is_empty() { format!("{extra}\n") } else { format!("{own} {extra}\n") };
    #[cfg(all(target_os = "macos", feature = "metal-native"))]
    {
        crate::info!("title command line {path}: added runtime settings after {} byte(s) of title settings", own.len());
        Some(alloc_fd(Fd { kind: Kind::Mem(Arc::new(merged.into_bytes())), pos: Mutex::new(0), path: path.to_string() }))
    }
    #[cfg(not(all(target_os = "macos", feature = "metal-native")))]
    {
        let host = crate::run_dir()?.join("title-commandline.txt");
        std::fs::write(&host, merged.as_bytes()).ok()?;
        let file = File::open(&host).ok()?;
        crate::info!("title command line {path}: runtime settings '{extra}' added after {} byte(s) of its own (DS_GAME_ARGS; copy in {})", own.len(), host.display());
        Some(alloc_fd(Fd { kind: Kind::File { file, writable: false }, pos: Mutex::new(0), path: path.to_string() }))
    }
}

/// Whether `DS_SKIP_MOVIES` names this movie (its file name without `.bk2`, or `all`; the main
/// menu's movie is never skipped).
fn skipped_movie(path: &str) -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| std::env::var("DS_SKIP_MOVIES").map(|v| v.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect()).unwrap_or_default());
    if list.is_empty() {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    let Some(name) = lower.strip_prefix("/app0/movies/").and_then(|n| n.strip_suffix(".bk2")) else { return false };
    !name.starts_with("main_menu") && list.iter().any(|s| s == "all" || s == name)
}

/// The streamed soundtracks of the movies `DS_SKIP_MOVIES` can skip (`/app0/sound/streams/...`
/// file names without `.at9`). The title plays a movie's audio as separate ATRAC9 streams that
/// run their full length even when the movie's one-frame copy has ended (the attract movie's
/// is the opening cinematic's: ~2 minutes of voice, effects and music).
const MOVIE_AUDIO: &[(&str, &[&str])] = &[
    ("attract_movie", &["pr_demons_souls_intro_vo", "pr_demons_souls_intro_sfx", "pr_demons_souls_intro_music"]),
    ("logo_intro", &["cp11_logo_sur_20200428_rvb"]),
];

/// A skipped movie's soundtrack stream (`MOVIE_AUDIO`) as a silent-length copy: the RIFF/WAVE
/// ATRAC9 header kept, its data chunk cut to one block and its `fact` sample count to that
/// block's samples, the rest of the file kept as it is (the title's stream reader and the APR
/// reads see the same size as before; the decoder may read ahead past the cut into valid
/// frames, which zeros there would turn into decode errors; ~20 ms play). Served to both the
/// kernel open and the APR path (`file_hooks::generated`). None for any other file.
pub fn skipped_movie_audio(path: &str) -> Option<std::sync::Arc<Vec<u8>>> {
    static CACHE: Mutex<Vec<(String, std::sync::Arc<Vec<u8>>)>> = Mutex::new(Vec::new());
    let lower = path.to_ascii_lowercase();
    let name = lower.strip_prefix("/app0/sound/streams/")?.rsplit('/').next()?.strip_suffix(".at9")?.to_string();
    let movie = MOVIE_AUDIO.iter().find(|(_, stems)| stems.contains(&name.as_str()))?.0;
    if !skipped_movie(&format!("/app0/movies/{movie}.bk2")) {
        return None;
    }
    if let Some((_, d)) = CACHE.lock().iter().find(|(p, _)| *p == lower) {
        return Some(d.clone());
    }
    let r = resolve(path)?;
    let host = r.candidates.iter().find(|p| p.is_file())?;
    let mut d = std::fs::read(host).ok()?;
    let len = d.len();
    if len < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return None;
    }
    let u16_at = |d: &[u8], o: usize| u16::from_le_bytes([d[o], d[o + 1]]) as usize;
    let u32_at = |d: &[u8], o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize;
    let (mut block, mut samples, mut fact, mut data) = (0usize, 0usize, None, None);
    let mut o = 12;
    while o + 8 <= len {
        let size = u32_at(&d, o + 4);
        match &d[o..o + 4] {
            b"fmt " if size >= 20 && o + 8 + 20 <= len => {
                block = u16_at(&d, o + 8 + 12);
                samples = u16_at(&d, o + 8 + 18);
            }
            b"fact" if size >= 4 => fact = Some(o + 8),
            b"data" => {
                data = Some(o);
                break;
            }
            _ => {}
        }
        o += 8 + size + (size & 1);
    }
    let (Some(fact), Some(data)) = (fact, data) else { return None };
    if block == 0 || samples == 0 || data + 8 + block > len {
        return None;
    }
    let end = data + 8 + block;
    d[fact..fact + 4].copy_from_slice(&(samples as u32).to_le_bytes());
    d[data + 4..data + 8].copy_from_slice(&(block as u32).to_le_bytes());
    d[4..8].copy_from_slice(&((end - 8) as u32).to_le_bytes());
    crate::info!("'{path}': the skipped {movie} movie's soundtrack cut to one block ({block} bytes, {samples} samples; DS_SKIP_MOVIES)");
    let d = std::sync::Arc::new(d);
    CACHE.lock().push((lower, d.clone()));
    Some(d)
}

/// A Bink 2 movie cut to its first frame: the header's frame counts (+8, +16) set to 1 and the
/// file ended where its second frame starts (the frame index at +48 holds absolute offsets, the
/// low bit a key frame mark; the movie's audio is a separate stream). None if the header is not
/// one this understands.
fn one_frame_movie(p: &std::path::Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut f = File::open(p).ok()?;
    let mut head = vec![0u8; 64];
    f.read_exact(&mut head).ok()?;
    if &head[..3] != b"KB2" {
        return None;
    }
    let u = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let frames = u(&head, 8);
    if frames < 2 || u(&head, 16) != frames {
        return None;
    }
    let second = (u(&head, 52) & !1) as usize;
    let first = (u(&head, 48) & !1) as usize;
    if first < 48 + 4 * (frames as usize + 1) || second <= first || second > 64 << 20 {
        return None;
    }
    let mut d = head;
    d.resize(second, 0);
    f.read_exact(&mut d[64..]).ok()?;
    d[4..8].copy_from_slice(&((second - 8) as u32).to_le_bytes());
    d[8..12].copy_from_slice(&1u32.to_le_bytes());
    d[16..20].copy_from_slice(&1u32.to_le_bytes());
    Some(d)
}

pub fn vfs_open(path: &str, flags: i32, _mode: u32) -> i32 {
    // The system's random devices (cohtml seeds from /dev/urandom): the host's.
    #[cfg(unix)]
    if matches!(path, "/dev/urandom" | "/dev/random") && flags & O_ACCMODE == 0 {
        return match File::open("/dev/urandom") {
            Ok(file) => alloc_fd(Fd { kind: Kind::File { file, writable: false }, pos: Mutex::new(0), path: path.to_string() }),
            Err(e) => sce(io_errno(&e)),
        };
    }
    let Some(r) = resolve(path) else {
        crate::warn!("open '{path}': no mount");
        return sce(ENOENT);
    };
    let wants_write = flags & O_ACCMODE != 0 || flags & (O_CREAT | O_TRUNC | O_APPEND) != 0;
    if path == DEVLOG_ARGS && !wants_write {
        if let Some(fd) = title_args().and_then(|extra| open_merged_args(&r, path, &extra)) {
            return fd;
        }
    }
    if !wants_write && !r.writable {
        if let Some(d) = crate::platform::file_hooks::generated(path) {
            crate::info!("open '{path}': the port's extended copy ({} bytes)", d.len());
            return alloc_fd(Fd { kind: Kind::Mem(d), pos: Mutex::new(0), path: path.to_string() });
        }
    }
    // `DS_SKIP_MOVIES=<name>,...` (e.g. `attract_movie,logo_intro`; `all` for every movie but
    // the main menu's): those movies under /app0/movies are served as a one-frame copy of
    // themselves (`one_frame_movie`), so the title plays them out at once and goes on. (A movie
    // that is not found is asked for again every frame: the front end waits for it.)
    if !wants_write && skipped_movie(path) {
        if let Some(d) = r.candidates.iter().find(|p| p.is_file()).and_then(|p| one_frame_movie(p)) {
            crate::info!("open '{path}': a one-frame copy ({} bytes; DS_SKIP_MOVIES)", d.len());
            return alloc_fd(Fd { kind: Kind::Mem(std::sync::Arc::new(d)), pos: Mutex::new(0), path: path.to_string() });
        }
    }
    if wants_write && !r.writable {
        crate::warn!("open '{path}' for writing on read-only mount");
        return sce(EROFS);
    }
    if let Some((a, p)) = &r.zar {
        return open_in_archive(path, flags, a, p);
    }
    let existing = r.candidates.iter().find(|p| p.exists()).cloned();
    if let Some(p) = &existing {
        if p.is_dir() {
            if flags & O_ACCMODE != 0 {
                return sce(EISDIR);
            }
            let entries = list_dir(&r.candidates);
            crate::debug!("opendir '{path}' ({} entries)", entries.len());
            return alloc_fd(Fd { kind: Kind::Dir { entries }, pos: Mutex::new(0), path: path.to_string() });
        }
        if flags & O_CREAT != 0 && flags & O_EXCL != 0 {
            return sce(EEXIST);
        }
    } else if flags & O_DIRECTORY != 0 || flags & O_CREAT == 0 {
        if crate::hle::iostat::note("kernel", path, crate::hle::iostat::What::Fail, 0) {
            crate::info!("open '{path}': not found");
        } else {
            crate::debug!("open '{path}': not found");
        }
        return sce(ENOENT);
    }
    let host = existing.unwrap_or_else(|| r.candidates[0].clone());
    let mut oo = OpenOptions::new();
    oo.read(true);
    if wants_write {
        oo.write(true);
    }
    if flags & O_CREAT != 0 {
        oo.create(true);
    }
    if flags & O_TRUNC != 0 {
        oo.truncate(true);
    }
    match oo.open(&host) {
        Ok(f) => {
            let pos = if flags & O_APPEND != 0 { f.metadata().map(|m| m.len()).unwrap_or(0) } else { 0 };
            let fd = alloc_fd(Fd { kind: Kind::File { file: f, writable: wants_write }, pos: Mutex::new(pos), path: path.to_string() });
            if crate::hle::iostat::note("kernel", path, crate::hle::iostat::What::Open, 0) {
                crate::info!("open '{path}' flags={flags:#x} -> fd {fd}");
            } else {
                crate::debug!("open '{path}' flags={flags:#x} -> fd {fd}");
            }
            fd
        }
        Err(e) => {
            crate::warn!("open '{path}' -> {}: {e}", host.display());
            if wants_write {
                failed_change(path, &e);
            }
            sce(io_errno(&e))
        }
    }
}

/// A change to guest file or directory `path` failed: a real failure (not 'not found', 'exists'
/// or 'not empty', which titles meet in normal use: a probe, O_EXCL, unlink if there) inside a save
/// data transaction's staging copy keeps that transaction from being published
/// (`savedata::note_failed_write`).
fn failed_change(path: &str, e: &std::io::Error) {
    use std::io::ErrorKind::{AlreadyExists, DirectoryNotEmpty, NotFound};
    if !matches!(e.kind(), NotFound | AlreadyExists | DirectoryNotEmpty) {
        crate::hle::libs::savedata::note_failed_write(path);
    }
}

/// `vfs_open` in the game's archive (`p` the path in it; never for writing).
fn open_in_archive(path: &str, flags: i32, a: &Arc<Archive>, p: &str) -> i32 {
    let Some(n) = a.lookup(p) else {
        if crate::hle::iostat::note("kernel", path, crate::hle::iostat::What::Fail, 0) {
            crate::info!("open '{path}': not found");
        } else {
            crate::debug!("open '{path}': not found");
        }
        return sce(ENOENT);
    };
    if a.is_dir(n) {
        if flags & O_ACCMODE != 0 {
            return sce(EISDIR);
        }
        // (In the order `list_dir` gives a folder's: by name.)
        let mut names: Vec<(String, bool)> = a.list(n).into_iter().map(|e| (e.name, e.dir)).collect();
        names.sort();
        let mut entries = vec![(".".to_string(), true), ("..".to_string(), true)];
        entries.extend(names);
        hide_companions(&mut entries);
        crate::debug!("opendir '{path}' ({} entries, archive)", entries.len());
        return alloc_fd(Fd { kind: Kind::Dir { entries }, pos: Mutex::new(0), path: path.to_string() });
    }
    if flags & O_CREAT != 0 && flags & O_EXCL != 0 {
        return sce(EEXIST);
    }
    let fd = alloc_fd(Fd { kind: Kind::Zar { archive: a.clone(), node: n }, pos: Mutex::new(0), path: path.to_string() });
    if crate::hle::iostat::note("kernel", path, crate::hle::iostat::What::Open, 0) {
        crate::info!("open '{path}' flags={flags:#x} -> fd {fd} (archive)");
    } else {
        crate::debug!("open '{path}' flags={flags:#x} -> fd {fd} (archive)");
    }
    fd
}

/// Reads an archive file into guest memory (`buf`), as the kernel would a host file: the
/// decompression writes the title's pages, made writable first (`track::host_write`).
pub fn read_archive_into(path: &str, a: &Archive, node: u32, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    read_archive_into_apr(path, a, node, buf, off, false)
}

/// The GPU decoder is only eligible for whole GDeflate blocks in large
/// APR reads. Plain reads and v1/zstd-only ranges use the original CPU path.
fn archive_gpu_eligible(a: &Archive, node: u32, off: u64, len: usize) -> bool {
    #[cfg(gpu_vulkan)]
    if len >= 2 * 1024 * 1024 && crate::gpu::vk::gdeflate::enabled() {
        if let Archive::Zar(zar) = a {
            return zar.has_gdeflate_blocks(node, off, len);
        }
    }
    let _ = (a, node, off, len);
    false
}

/// APR read into private, initialized host storage. Both read-ahead and
/// direct GPU reads use this choice. The guest pages are untouched here.
pub fn read_archive_apr_host(a: &Archive, node: u32, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    #[cfg(gpu_vulkan)]
    if archive_gpu_eligible(a, node, off, buf.len()) {
        if let Archive::Zar(zar) = a {
            return zar.read_at_with_gdeflate(node, off, buf, Some(&crate::gpu::vk::gdeflate::decode));
        }
    }
    a.read_at(node, off, buf)
}

/// APR alone opts into GPU tile decoding. Read private chunks before
/// acquiring guest write guards: kernel-I/O retries must only retry the copy,
/// never submit a second GPU batch. Limit scratch to one archive run.
pub fn read_archive_into_apr(path: &str, a: &Archive, node: u32, buf: &mut [u8], off: u64, apr: bool) -> std::io::Result<usize> {
    if apr && archive_gpu_eligible(a, node, off, buf.len()) {
        let size = buf.len().min(16 << 20);
        let mut staged = Vec::new();
        if staged.try_reserve_exact(size).is_ok() {
            staged.resize(size, 0);
            let mut done = 0;
            for dest in buf.chunks_mut(size) {
                let at = off.checked_add(done as u64).ok_or_else(|| std::io::Error::other("archive offset overflow"))?;
                let n = read_archive_apr_host(a, node, &mut staged[..dest.len()], at)?;
                if n == 0 { break; }
                archive_guest_io(path, &mut dest[..n], at, |out| {
                    out.copy_from_slice(&staged[..n]);
                    Ok(n)
                })?;
                done += n;
                if n < dest.len() { break; }
            }
            return Ok(done);
        }
    }
    // Allocation failure or ineligible range keeps the original CPU path.
    // (On Linux the archive is read before guest memory is held: `file_read_at`.)
    #[cfg(target_os = "linux")]
    {
        let base = buf.as_ptr() as u64;
        let _w = crate::platform::file_hooks::host_write(base, buf.len() as u64);
        crate::platform::file_hooks::trace_writes(|| format!("archive read of '{path}' [{off:#x}]"), base, buf.len() as u64);
        let what = |done| format!("read of '{path}' [{:#x}] into {:#x} (archive)", off + done, base + done);
        crate::mem::file_read_at(&what, buf, off, |out, at| a.read_at(node, at, out))
    }
    #[cfg(not(target_os = "linux"))]
    archive_guest_io(path, buf, off, |out| a.read_at(node, off, out))
}

fn archive_guest_io(path: &str, buf: &mut [u8], off: u64, mut read: impl FnMut(&mut [u8]) -> std::io::Result<usize>) -> std::io::Result<usize> {
    let base = buf.as_ptr() as u64;
    let len = buf.len() as u64;
    let _w = crate::platform::file_hooks::host_write(base, len);
    crate::platform::file_hooks::trace_writes(|| format!("archive read of '{path}' [{off:#x}]"), base, len);
    let what = || format!("read of '{path}' [{off:#x}] into {base:#x} (archive)");
    let r = crate::mem::kernel_io(&what, base, len, true, || read(buf));
    crate::platform::file_hooks::note_kernel_read(base, len, off, &r, &what);
    if let Err(e) = &r {
        crate::warn!("read of '{path}' [{off:#x}+{len:#x}] from the archive failed: {e}");
    }
    r
}

pub fn vfs_close(fd: i32) -> i32 {
    let mut t = FDS.lock();
    match t.get_mut(fd as usize) {
        Some(s @ Some(_)) if fd > 2 => {
            *s = None;
            0
        }
        _ => sce(EBADF),
    }
}

fn console_write(fd: i32, data: &[u8]) {
    let s = String::from_utf8_lossy(data);
    for line in s.trim_end_matches('\n').split('\n') {
        crate::info!("[guest fd{fd}] {line}");
        crate::platform::file_hooks::console_line(line);
    }
}

pub fn pread_fd(fd: i32, buf: &mut [u8], off: u64) -> Result<usize, i32> {
    let f = get_fd(fd).ok_or(EBADF)?;
    match &f.kind {
        Kind::File { file, .. } => {
            let t0 = std::time::Instant::now();
            // The kernel writes the buffer: write-tracked pages cannot fault.
            let _w = crate::platform::file_hooks::host_write(buf.as_ptr() as u64, buf.len() as u64);
            crate::platform::file_hooks::trace_writes(|| format!("file read (fd {fd}) [{off:#x}]"), buf.as_ptr() as u64, buf.len() as u64);
            let setup_us = t0.elapsed().as_micros();
            let base = buf.as_ptr() as u64;
            let what = |done| format!("read of '{}' [{:#x}] into {:#x}", f.path, off + done, base + done);
            let done = crate::mem::file_read_at(&what, buf, off, |buf, at| file.seek_read(buf, at))
                .map_err(|e| {
                    crate::platform::file_hooks::note_since(t0, || format!("pread '{}' offset {off:#x}, requested {} bytes, failed: {e}", f.path, buf.len()));
                    io_errno(&e)
                })?;
            if crate::hle::iostat::note("kernel", &f.path, crate::hle::iostat::What::Read, done as u64) {
                crate::info!("read '{}' [{off:#x}+{:#x}] -> {done:#x} bytes", f.path, buf.len());
            }
            crate::platform::file_hooks::note_since(t0, || format!("pread '{}' offset {off:#x}, requested {} bytes, read {done}; setup {setup_us} us, kernel/retry {} us", f.path, buf.len(), t0.elapsed().as_micros().saturating_sub(setup_us)));
            Ok(done)
        }
        Kind::Mem(d) => {
            let start = (off as usize).min(d.len());
            let n = buf.len().min(d.len() - start);
            let what = || format!("read of '{}' [{off:#x}] (memory)", f.path);
            let _w = crate::platform::file_hooks::host_write(buf.as_ptr() as u64, n as u64);
            let result = crate::mem::kernel_io(&what, buf.as_ptr() as u64, n as u64, true, || {
                buf[..n].copy_from_slice(&d[start..start + n]);
                Ok(n)
            });
            crate::platform::file_hooks::note_kernel_read(buf.as_ptr() as u64, n as u64, off, &result, &what);
            result.map_err(|e| io_errno(&e))
        }
        Kind::Zar { archive, node } => {
            let t0 = std::time::Instant::now();
            let want = buf.len();
            let done = read_archive_into(&f.path, archive, *node, buf, off).map_err(|e| io_errno(&e))?;
            if crate::hle::iostat::note("kernel", &f.path, crate::hle::iostat::What::Read, done as u64) {
                crate::info!("read '{}' [{off:#x}+{want:#x}] -> {done:#x} bytes (archive)", f.path);
            }
            crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::File, t0, || format!("read '{}' {} KiB (archive)", f.path, done >> 10));
            Ok(done)
        }
        Kind::Dir { .. } => Err(EISDIR),
        Kind::Console(_) => Ok(0),
    }
}

pub fn vfs_read(fd: i32, buf: &mut [u8]) -> Result<usize, i32> {
    let f = get_fd(fd).ok_or(EBADF)?;
    match &f.kind {
        Kind::File { .. } | Kind::Mem(_) | Kind::Zar { .. } => {
            let mut pos = f.pos.lock();
            let n = pread_fd(fd, buf, *pos)?;
            *pos += n as u64;
            Ok(n)
        }
        Kind::Dir { .. } => {
            crate::info!("read of '{}': a folder", f.path);
            Err(EISDIR)
        }
        Kind::Console(_) => Ok(0),
    }
}

pub fn pwrite_fd(fd: i32, data: &[u8], off: Option<u64>) -> Result<usize, i32> {
    let f = get_fd(fd).ok_or(EBADF)?;
    match &f.kind {
        Kind::File { file, writable } => {
            if !writable {
                return Err(EBADF);
            }
            let t0 = std::time::Instant::now();
            let mut pos = f.pos.lock();
            let at = off.unwrap_or(*pos);
            let mut done = 0;
            while done < data.len() {
                let what = || format!("write of '{}' [{:#x}] from {:#x}", f.path, at + done as u64, data.as_ptr() as u64 + done as u64);
                match crate::mem::kernel_io(&what, data.as_ptr() as u64 + done as u64, (data.len() - done) as u64, false, || file.seek_write(&data[done..], at + done as u64)) {
                    Ok(n) => done += n,
                    Err(e) => {
                        crate::hle::libs::savedata::note_failed_write(&f.path);
                        return Err(io_errno(&e));
                    }
                }
            }
            if off.is_none() {
                *pos = at + done as u64;
            }
            crate::platform::file_hooks::note_since(t0, || format!("write '{}' {} KiB", f.path, done >> 10));
            Ok(done)
        }
        Kind::Mem(_) | Kind::Zar { .. } => Err(EBADF),
        Kind::Dir { .. } => Err(EISDIR),
        Kind::Console(c) => {
            console_write(*c, data);
            Ok(data.len())
        }
    }
}

pub fn vfs_lseek(fd: i32, off: i64, whence: i32) -> i64 {
    let Some(f) = get_fd(fd) else { return sce(EBADF) as i64 };
    let size = match &f.kind {
        Kind::File { file, .. } => file.metadata().map(|m| m.len()).unwrap_or(0),
        Kind::Mem(d) => d.len() as u64,
        Kind::Zar { archive, node } => archive.file_size(*node),
        Kind::Dir { entries } => entries.len() as u64,
        Kind::Console(_) => return sce(ESPIPE) as i64,
    };
    let mut pos = f.pos.lock();
    let base = match whence {
        0 => 0i64,
        1 => *pos as i64,
        2 => size as i64,
        _ => return sce(EINVAL) as i64,
    };
    let n = base + off;
    if n < 0 {
        return sce(EINVAL) as i64;
    }
    *pos = n as u64;
    n
}

/// FreeBSD `struct stat` (120 bytes).
#[repr(C)]
#[derive(Default)]
pub struct Stat {
    pub dev: u32,
    pub ino: u32,
    pub mode: u16,
    pub nlink: u16,
    pub uid: u32,
    pub gid: u32,
    pub rdev: u32,
    pub atime: [i64; 2],
    pub mtime: [i64; 2],
    pub ctime: [i64; 2],
    pub size: i64,
    pub blocks: i64,
    pub blksize: u32,
    pub flags: u32,
    pub gen_: u32,
    pub lspare: i32,
    pub birthtime: [i64; 2],
}

const S_IFDIR: u16 = 0o040000;
const S_IFREG: u16 = 0o100000;

pub fn fill_stat(md: &std::fs::Metadata) -> Stat {
    let mut st = Stat::default();
    let t = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| [d.as_secs() as i64, d.subsec_nanos() as i64])
        .unwrap_or([0, 0]);
    st.atime = t;
    st.mtime = t;
    st.ctime = t;
    st.birthtime = t;
    if md.is_dir() {
        st.mode = S_IFDIR | 0o777;
        st.size = 0x10000;
        st.nlink = 2;
    } else {
        st.mode = S_IFREG | 0o777;
        st.size = md.len() as i64;
        st.nlink = 1;
    }
    st.blksize = 0x10000;
    st.blocks = (st.size + 511) / 512;
    st
}

/// An archive file's stat as the folder's file would give it (the port's extended copies aside).
pub fn archive_stat(a: &Archive, n: u32) -> Stat {
    stat_from_meta(&zar_meta(a, n))
}

fn stat_from_meta(m: &CachedMeta) -> Stat {
    let mut st = Stat { atime: m.mtime, mtime: m.mtime, ctime: m.mtime, birthtime: m.mtime, blksize: 0x10000, ..Default::default() };
    if m.is_dir {
        st.mode = S_IFDIR | 0o777;
        st.size = 0x10000;
        st.nlink = 2;
    } else {
        st.mode = S_IFREG | 0o777;
        st.size = m.size as i64;
        st.nlink = 1;
    }
    st.blocks = (st.size + 511) / 512;
    st
}

pub fn stat_path(path: &str, out: *mut Stat) -> i32 {
    match guest_meta(path) {
        Some((_, m)) => {
            unsafe { std::ptr::write_unaligned(out, stat_from_meta(&m)) };
            0
        }
        None => {
            crate::debug!("stat '{path}': not found");
            sce(ENOENT)
        }
    }
}

/// The guest path open as `fd` (None: not open).
pub fn fd_path(fd: i32) -> Option<String> {
    get_fd(fd).map(|f| f.path.clone())
}

/// Whether `fd` is an open file, folder or console stream.
pub fn is_open(fd: i32) -> bool {
    get_fd(fd).is_some()
}

pub fn fstat_fd(fd: i32, out: *mut Stat) -> i32 {
    let Some(f) = get_fd(fd) else { return sce(EBADF) };
    let st = match &f.kind {
        Kind::File { file, .. } => match file.metadata() {
            Ok(md) => fill_stat(&md),
            Err(e) => return sce(io_errno(&e)),
        },
        Kind::Mem(d) => Stat { mode: S_IFREG | 0o777, nlink: 1, blksize: 0x10000, size: d.len() as i64, blocks: (d.len() as i64 + 511) / 512, ..Default::default() },
        Kind::Zar { archive, node } => stat_from_meta(&zar_meta(archive, *node)),
        Kind::Dir { .. } => Stat { mode: S_IFDIR | 0o777, nlink: 2, blksize: 0x10000, size: 0x10000, ..Default::default() },
        Kind::Console(_) => Stat { mode: 0o020000 | 0o666, ..Default::default() },
    };
    unsafe { std::ptr::write_unaligned(out, st) };
    0
}

/// FreeBSD getdirentries: packs `struct dirent` records.
pub fn getdirentries(fd: i32, buf: *mut u8, nbytes: usize, basep: *mut i64) -> i64 {
    let Some(f) = get_fd(fd) else { return sce(EBADF) as i64 };
    let Kind::Dir { entries } = &f.kind else { return sce(ENOTDIR) as i64 };
    let mut pos = f.pos.lock();
    if !basep.is_null() {
        unsafe { *basep = *pos as i64 };
    }
    let mut off = 0usize;
    while (*pos as usize) < entries.len() {
        let (name, is_dir) = &entries[*pos as usize];
        let nb = name.as_bytes();
        let namlen = nb.len().min(255);
        let reclen = 8 + ((namlen + 1 + 3) & !3);
        if off + reclen > nbytes {
            break;
        }
        unsafe {
            let p = buf.add(off);
            std::ptr::write_bytes(p, 0, reclen);
            std::ptr::write_unaligned(::platform::guestspace::host(p as u64) as *mut u32, (*pos as u32) + 1);
            std::ptr::write_unaligned(p.add(4) as *mut u16, reclen as u16);
            *p.add(6) = if *is_dir { 4 } else { 8 };
            *p.add(7) = namlen as u8;
            std::ptr::copy_nonoverlapping(nb.as_ptr(), p.add(8), namlen);
        }
        off += reclen;
        *pos += 1;
    }
    off as i64
}

fn writable_target(path: &str) -> Result<PathBuf, i32> {
    let r = resolve(path).ok_or(ENOENT)?;
    if !r.writable {
        return Err(EROFS);
    }
    Ok(r.candidates[0].clone())
}

pub fn vfs_mkdir(path: &str) -> i32 {
    let p = match writable_target(path) {
        Ok(p) => p,
        Err(e) => return sce(e),
    };
    if p.exists() {
        return sce(EEXIST);
    }
    match std::fs::create_dir(&p) {
        Ok(()) => 0,
        Err(e) => {
            failed_change(path, &e);
            sce(io_errno(&e))
        }
    }
}

pub fn vfs_rmdir(path: &str) -> i32 {
    match writable_target(path) {
        Ok(p) => match std::fs::remove_dir(&p) {
            Ok(()) => 0,
            Err(e) => {
                failed_change(path, &e);
                sce(io_errno(&e))
            }
        },
        Err(e) => sce(e),
    }
}

pub fn vfs_unlink(path: &str) -> i32 {
    match writable_target(path) {
        Ok(p) => match std::fs::remove_file(&p) {
            Ok(()) => 0,
            Err(e) => {
                failed_change(path, &e);
                sce(io_errno(&e))
            }
        },
        Err(e) => sce(e),
    }
}

pub fn vfs_rename(from: &str, to: &str) -> i32 {
    match (writable_target(from), writable_target(to)) {
        (Ok(a), Ok(b)) => match std::fs::rename(&a, &b) {
            Ok(()) => 0,
            Err(e) => {
                failed_change(from, &e);
                failed_change(to, &e);
                sce(io_errno(&e))
            }
        },
        (Err(e), _) | (_, Err(e)) => sce(e),
    }
}

pub fn ftruncate(fd: i32, len: u64) -> i32 {
    let Some(f) = get_fd(fd) else { return sce(EBADF) };
    match &f.kind {
        Kind::File { file, writable: true } => match file.set_len(len) {
            Ok(()) => 0,
            Err(e) => {
                crate::hle::libs::savedata::note_failed_write(&f.path);
                sce(io_errno(&e))
            }
        },
        _ => sce(EINVAL),
    }
}

pub fn truncate(path: &str, len: u64) -> i32 {
    match writable_target(path) {
        Ok(p) => match OpenOptions::new().write(true).open(&p).and_then(|f| f.set_len(len)) {
            Ok(()) => 0,
            Err(e) => {
                crate::hle::libs::savedata::note_failed_write(path);
                sce(io_errno(&e))
            }
        },
        Err(e) => sce(e),
    }
}

/// `writev`/`pwritev`: each buffer of the `iovec` array written in turn (a short write ends it);
/// the bytes written, or the kernel error.
unsafe fn writev_fd(fd: i32, iov: *const [u64; 2], n: i32, off: Option<u64>) -> i64 {
    let mut done = 0usize;
    for i in 0..n.max(0) as usize {
        let [base, len] = unsafe { *iov.add(i) };
        if len == 0 {
            continue;
        }
        let data = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base as u64) as *const u8, len as usize) };
        match pwrite_fd(fd, data, off.map(|o| o + done as u64)) {
            Ok(w) => {
                done += w;
                if w < len as usize {
                    break;
                }
            }
            Err(e) if done == 0 => return ret_len(Err(e)),
            Err(_) => break,
        }
    }
    done as i64
}
fn ret_len(r: Result<usize, i32>) -> i64 {
    match r {
        Ok(n) => n as i64,
        Err(e) => sce(e) as i64,
    }
}

fn posix_len(r: Result<usize, i32>) -> i64 {
    match r {
        Ok(n) => n as i64,
        Err(e) => {
            super::set_errno(e);
            -1
        }
    }
}

sysv! {
    fn sceKernelOpen(path: *const u8, flags: i32, mode: u32) -> i32 { vfs_open(cstr(path), flags, mode) }
    fn sceKernelClose(fd: i32) -> i32 { vfs_close(fd) }
    fn sceKernelRead(fd: i32, buf: *mut u8, n: u64) -> i64 {
        ret_len(vfs_read(fd, std::slice::from_raw_parts_mut(buf, n as usize)))
    }
    fn sceKernelWrite(fd: i32, buf: *const u8, n: u64) -> i64 {
        ret_len(pwrite_fd(fd, std::slice::from_raw_parts(buf, n as usize), None))
    }
    fn sceKernelPread(fd: i32, buf: *mut u8, n: u64, off: i64) -> i64 {
        ret_len(pread_fd(fd, std::slice::from_raw_parts_mut(buf, n as usize), off as u64))
    }
    fn sceKernelPwrite(fd: i32, buf: *const u8, n: u64, off: i64) -> i64 {
        ret_len(pwrite_fd(fd, std::slice::from_raw_parts(buf, n as usize), Some(off as u64)))
    }
    fn sceKernelWritev(fd: i32, iov: *const [u64; 2], n: i32) -> i64 { writev_fd(fd, iov, n, None) }
    fn sceKernelPwritev(fd: i32, iov: *const [u64; 2], n: i32, off: i64) -> i64 { writev_fd(fd, iov, n, Some(off as u64)) }
    fn sceKernelLseek(fd: i32, off: i64, whence: i32) -> i64 { vfs_lseek(fd, off, whence) }
    fn sceKernelStat(path: *const u8, st: *mut Stat) -> i32 { stat_path(cstr(path), st) }
    fn sceKernelFstat(fd: i32, st: *mut Stat) -> i32 { fstat_fd(fd, st) }
    fn sceKernelMkdir(path: *const u8, mode: u32) -> i32 { vfs_mkdir(cstr(path)) }
    fn sceKernelRmdir(path: *const u8) -> i32 { vfs_rmdir(cstr(path)) }
    fn sceKernelUnlink(path: *const u8) -> i32 { vfs_unlink(cstr(path)) }
    fn sceKernelRename(from: *const u8, to: *const u8) -> i32 { vfs_rename(cstr(from), cstr(to)) }
    fn sceKernelGetdirentries(fd: i32, buf: *mut u8, n: i32, basep: *mut i64) -> i32 { getdirentries(fd, buf, n as usize, basep) as i32 }
    fn sceKernelGetdents(fd: i32, buf: *mut u8, n: i32) -> i32 { getdirentries(fd, buf, n as usize, std::ptr::null_mut()) as i32 }
    fn sceKernelFtruncate(fd: i32, len: i64) -> i32 { ftruncate(fd, len as u64) }
    fn sceKernelTruncate(path: *const u8, len: i64) -> i32 { truncate(cstr(path), len as u64) }
    fn sceKernelFsync(fd: i32) -> i32 { if get_fd(fd).is_some() { 0 } else { sce(EBADF) } }
    fn sceKernelFdatasync(fd: i32) -> i32 { if get_fd(fd).is_some() { 0 } else { sce(EBADF) } }
    /// Files here have no guest mode bits to change.
    fn sceKernelFchmod(fd: i32, mode: u32) -> i32 { if get_fd(fd).is_some() { 0 } else { sce(EBADF) } }
    fn sceKernelCheckReachability(path: *const u8) -> i32 {
        if exists(cstr(path)) { 0 } else { sce(ENOENT) }
    }

    // POSIX
    fn open(path: *const u8, flags: i32, mode: u32) -> i32 { posix_ret(vfs_open(cstr(path), flags, mode)) }
    fn close(fd: i32) -> i32 { posix_ret(vfs_close(fd)) }
    fn read(fd: i32, buf: *mut u8, n: u64) -> i64 { posix_len(vfs_read(fd, std::slice::from_raw_parts_mut(buf, n as usize))) }
    fn _open(path: *const u8, flags: i32, mode: u32) -> i32 { posix_ret(vfs_open(cstr(path), flags, mode)) }
    fn _close(fd: i32) -> i32 { posix_ret(vfs_close(fd)) }
    fn _read(fd: i32, buf: *mut u8, n: u64) -> i64 { posix_len(vfs_read(fd, std::slice::from_raw_parts_mut(buf, n as usize))) }
    fn write(fd: i32, buf: *const u8, n: u64) -> i64 { posix_len(pwrite_fd(fd, std::slice::from_raw_parts(buf, n as usize), None)) }
    fn _write(fd: i32, buf: *const u8, n: u64) -> i64 { posix_len(pwrite_fd(fd, std::slice::from_raw_parts(buf, n as usize), None)) }
    fn pread(fd: i32, buf: *mut u8, n: u64, off: i64) -> i64 {
        posix_len(pread_fd(fd, std::slice::from_raw_parts_mut(buf, n as usize), off as u64))
    }
    fn pwrite(fd: i32, buf: *const u8, n: u64, off: i64) -> i64 {
        posix_len(pwrite_fd(fd, std::slice::from_raw_parts(buf, n as usize), Some(off as u64)))
    }
    fn lseek(fd: i32, off: i64, whence: i32) -> i64 {
        let r = vfs_lseek(fd, off, whence);
        if r < 0 { super::set_errno((r as i32) & 0xFFFF); -1 } else { r }
    }
    fn stat(path: *const u8, st: *mut Stat) -> i32 { posix_ret(stat_path(cstr(path), st)) }
    fn fstat(fd: i32, st: *mut Stat) -> i32 { posix_ret(fstat_fd(fd, st)) }
    /// An advisory lock on an open file: granted (this process is the only one using the
    /// runtime's files; STAR WARS Galactic Racer's crash reporter takes LOCK_EX | LOCK_NB).
    fn flock(fd: i32, op: i32) -> i32 {
        if get_fd(fd).is_none() { super::set_errno(9); return -1; } // EBADF
        0
    }
    fn mkdir(path: *const u8, mode: u32) -> i32 { posix_ret(vfs_mkdir(cstr(path))) }
    fn rmdir(path: *const u8) -> i32 { posix_ret(vfs_rmdir(cstr(path))) }
    fn unlink(path: *const u8) -> i32 { posix_ret(vfs_unlink(cstr(path))) }
    fn rename(from: *const u8, to: *const u8) -> i32 { posix_ret(vfs_rename(cstr(from), cstr(to))) }
    fn getdents(fd: i32, buf: *mut u8, n: i32) -> i32 {
        let r = getdirentries(fd, buf, n as usize, std::ptr::null_mut());
        if r < 0 { super::set_errno((r as i32) & 0xFFFF); -1 } else { r as i32 }
    }
    fn fsync(fd: i32) -> i32 { 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelOpen, sceKernelClose, sceKernelRead, sceKernelWrite, sceKernelPread, sceKernelPwrite, sceKernelWritev, sceKernelPwritev, sceKernelLseek,
        sceKernelStat, sceKernelFstat, sceKernelMkdir, sceKernelRmdir, sceKernelUnlink, sceKernelRename,
        sceKernelGetdirentries, sceKernelGetdents, sceKernelFtruncate, sceKernelTruncate, sceKernelFsync, sceKernelFdatasync, sceKernelFchmod,
        sceKernelCheckReachability, _open, _close, _read, _write,
    ]);
    reg!(r, "libScePosix", [open, close, read, write, pread, pwrite, lseek, stat, fstat, flock, mkdir, rmdir, unlink, rename, getdents, fsync]);
}

pub fn ensure_dir(p: &Path) {
    let _ = std::fs::create_dir_all(p);
}

#[cfg(all(test, unix))]
mod linux_tests {
    use super::*;
    #[test]
    fn read_only_mount_blocks_all_mutations_and_resolves_case() {
        let dir = std::env::temp_dir().join(format!("prism5-vfs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Asset.BIN"), b"untouched").unwrap();
        mount("/test-read-only", vec![dir.clone()], false);
        let path = "/test-read-only/asset.bin";
        assert_eq!(vfs_open(path, O_WRONLY, 0), sce(EROFS));
        assert_eq!(vfs_open(path, O_CREAT | O_TRUNC, 0), sce(EROFS));
        assert_eq!(vfs_unlink(path), sce(EROFS));
        assert_eq!(vfs_rename(path, "/test-read-only/other"), sce(EROFS));
        let fd = vfs_open(path, 0, 0);
        assert!(fd >= 3);
        let mut data = [0u8; 9];
        assert_eq!(pread_fd(fd, &mut data, 0), Ok(9));
        assert_eq!(&data, b"untouched");
        assert_eq!(vfs_close(fd), 0);
        assert_eq!(std::fs::read(dir.join("Asset.BIN")).unwrap(), b"untouched");
        unmount("/test-read-only");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(all(test, unix))]
mod archive_tests {
    #[test]
    fn mounted_archive_reads_and_refuses_writes() {
        // The VFS and tracking tables are process-wide; exercise them in an isolated test child.
        if std::env::var_os("PRISM5_ARCHIVE_VFS_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::kernel::fs::archive_tests::mounted_archive_reads_and_refuses_writes", "--nocapture"])
                .env("PRISM5_ARCHIVE_VFS_TEST", "1").output().unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        use super::*;
        const O_RDONLY: i32 = 0;
        crate::hle::kernel::time::init();
        let root = std::env::temp_dir().join(format!("prism5-vfs-zar-{}", std::process::id()));
        let source = root.join("source");
        std::fs::create_dir_all(source.join("Textures")).unwrap();
        let bytes: Vec<u8> = (0..160_000).map(|i| (i * 31) as u8).collect();
        std::fs::write(source.join("Textures/Stone.bin"), &bytes).unwrap();
        let archive = root.join("game.zar");
        dsconfig::zar::write_folder(&source, &archive, 3, 2, &|_, _| true).unwrap();
        mount_game("/archive-test", &Source::open(&archive).unwrap());
        let path = "/archive-test/textures/stone.BIN";
        assert_eq!(read_file(path).unwrap(), bytes);
        assert_eq!(vfs_open(path, O_WRONLY, 0), sce(EROFS));
        assert_eq!(vfs_open(path, O_RDONLY | O_TRUNC, 0), sce(EROFS));
        assert_eq!(vfs_open("/archive-test/new", O_CREAT | O_RDWR, 0), sce(EROFS));
        let fd = vfs_open(path, O_RDONLY, 0);
        assert!(fd >= 0);
        let mut data = vec![0u8; 70_000];
        assert_eq!(pread_fd(fd, &mut data, 65_530).unwrap(), data.len());
        assert_eq!(data, bytes[65_530..135_530]);
        assert!(matches!(guest_meta(path), Some((Found::Zar(_, _), CachedMeta { size: 160_000, .. }))));
        assert_eq!(vfs_close(fd), 0);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn mounted_package_reads_and_refuses_writes() {
        // A game started from a `.pkg` is mounted as a `.zar` is: the same archive mount, read-only.
        if std::env::var_os("PRISM5_PACKAGE_VFS_TEST").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::kernel::fs::archive_tests::mounted_package_reads_and_refuses_writes", "--nocapture"])
                .env("PRISM5_PACKAGE_VFS_TEST", "1").output().unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        use super::*;
        const O_RDONLY: i32 = 0;
        crate::hle::kernel::time::init();
        let root = std::env::temp_dir().join(format!("prism5-vfs-pkg-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let pkg = root.join("Game.pkg");
        let files = ps5pkg::testpkg::write(&pkg).unwrap();
        let eboot = &files.iter().find(|f| f.0 == "eboot.bin").unwrap().1;
        let src = Source::open(&pkg).unwrap();
        assert!(src.is_pkg());
        mount_game("/app0", &src);
        // The executable, as the loader and the guest read it, whole and at an offset.
        assert_eq!(&read_file("/app0/eboot.bin").unwrap(), eboot);
        assert_eq!(&read_file("/app0/EBOOT.BIN").unwrap(), eboot);
        let fd = vfs_open("/app0/eboot.bin", O_RDONLY, 0);
        assert!(fd >= 0);
        let mut data = vec![0u8; 100_000];
        assert_eq!(pread_fd(fd, &mut data, 200_000).unwrap(), 100_000);
        assert_eq!(&data[..], &eboot[200_000..300_000]);
        assert!(matches!(guest_meta("/app0/eboot.bin"), Some((Found::Zar(_, _), CachedMeta { size: 300_000, .. }))));
        assert_eq!(vfs_close(fd), 0);
        // The metadata's title files under sce_sys, beside the inner image's own.
        assert!(read_file("/app0/sce_sys/param.json").unwrap().starts_with(b"{"));
        assert_eq!(read_file("/app0/sce_sys/about.txt").unwrap(), b"about this");
        // Read-only, as every game mount.
        assert_eq!(vfs_open("/app0/eboot.bin", O_WRONLY, 0), sce(EROFS));
        assert_eq!(vfs_open("/app0/new", O_CREAT | O_RDWR, 0), sce(EROFS));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn real_package_mount() {
        // A real package mounted as /app0, as `--app <file.pkg>` mounts it, without starting the
        // game: `PRISM5_PKG_MOUNT_TEST=<file.pkg>` (skipped without it). Its executable is read
        // through the mount, whole and at an offset, and matches the package's own reads.
        let Some(pkg) = std::env::var_os("PRISM5_PKG_MOUNT_TEST") else { return };
        if std::env::var_os("PRISM5_PKG_MOUNT_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::kernel::fs::archive_tests::real_package_mount", "--nocapture"])
                .env("PRISM5_PKG_MOUNT_CHILD", "1").output().unwrap();
            assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            print!("{}", String::from_utf8_lossy(&out.stdout));
            return;
        }
        use super::*;
        const O_RDONLY: i32 = 0;
        crate::hle::kernel::time::init();
        let src = Source::open(std::path::Path::new(&pkg)).unwrap();
        assert!(src.is_pkg());
        mount_game("/app0", &src);
        let t = std::time::Instant::now();
        let eboot = read_file("/app0/eboot.bin").unwrap();
        let took = t.elapsed();
        assert_eq!(eboot, src.read("eboot.bin").unwrap());
        assert!(eboot.starts_with(b"\x7fELF") || dsconfig::self_file::is_self(&eboot[..4]), "{:02x?}", &eboot[..4]);
        let fd = vfs_open("/app0/eboot.bin", O_RDONLY, 0);
        assert!(fd >= 0);
        let mut b = vec![0u8; 1 << 20];
        let off = eboot.len() as u64 / 2;
        let n = pread_fd(fd, &mut b, off).unwrap();
        assert_eq!(&b[..n], &eboot[off as usize..off as usize + n]);
        assert_eq!(vfs_close(fd), 0);
        assert!(read_file("/app0/sce_sys/param.json").unwrap().starts_with(b"{"));
        assert_eq!(vfs_open("/app0/eboot.bin", O_WRONLY, 0), sce(EROFS));
        println!("mounted {} as /app0: eboot.bin {} bytes ({:02x?}...) read in {:.2} s", src.display(), eboot.len(), &eboot[..4], took.as_secs_f64());
    }
}
