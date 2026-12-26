//! libSceSaveData: save directories and save-data memory backed by host
//! directories under local-data/saves/<user>/<title>/<dir>/ (metadata in
//! `sce_sys/`: param.bin, blocks, icon0.png).
//!
//! PS5 API (Mount3/Umount2/Prepare/Commit with transaction resources):
//! structure layouts and error codes per public sources (docs/PROVENANCE.md).
//! Transactions: a title mounts read-only (mode 1), calls Prepare, writes,
//! and calls Commit. Prepare gives the mount point a writable staging copy
//! (`<title>/.staging/<dir>`); Commit swaps it in by two renames (a crash
//! leaves the old or the new directory; `recover` completes it at the next
//! mount); unmounting without a commit discards it. Mounts without mode 1
//! are written directly. The save-data dialog (system UI) is answered
//! automatically and logged; prompts of the delete type are declined.

use crate::hle::{Registry, cstr};
use crate::{fixed, reg, sysv};
use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const ERR_PARAMETER: i32 = 0x809F_0000u32 as i32;
const ERR_BUSY: i32 = 0x809F_0003u32 as i32;
const ERR_INVALID_LOGIN_USER: i32 = 0x809F_0011u32 as i32;
/// Block count reported for saves created without one (32 KiB blocks).
const DEFAULT_BLOCKS: u64 = 1024;
const ERR_NOT_MOUNTED: i32 = 0x809F_0004u32 as i32;
const ERR_EXISTS: i32 = 0x809F_0007u32 as i32;
const ERR_NOT_FOUND: i32 = 0x809F_0008u32 as i32;
const ERR_INTERNAL: i32 = 0x809F_000Bu32 as i32;
const ERR_MOUNT_FULL: i32 = 0x809F_000Cu32 as i32;

const MOUNT_RDONLY: u32 = 1;
const MOUNT_CREATE: u32 = 4;
const MOUNT_CREATE2: u32 = 32;

static ROOT: OnceLock<PathBuf> = OnceLock::new();
/// A mounted save directory and, between Prepare and Commit, its staging
/// copy (with the transaction resource that prepared it).
#[derive(Clone)]
struct Mounted {
    dir: PathBuf,
    writable: bool,
    staging: Option<(PathBuf, i32)>,
}

static MOUNTS: Mutex<[Option<Mounted>; 16]> = Mutex::new([const { None }; 16]);

/// How many saves the game has mounted now (`quit` waits for them before the session ends at the
/// player's word). Each save is one transaction: mounted read-only at /savedata0, a staging copy
/// prepared, written, committed and unmounted, so a mounted save is a save in progress, a read-only
/// one included (its Prepare may come next: the review of 2026-11-26 night). The lock is waited for
/// at most 50 ms: Prepare and Commit hold it across their file copies, and a save thread stuck in
/// its file I/O then counts as a save in progress (the caller's cap ends the wait).
pub fn saves_open() -> usize {
    match MOUNTS.try_lock_for(std::time::Duration::from_millis(50)) {
        Some(m) => m.iter().flatten().count(),
        None => 1,
    }
}

pub fn init(root: PathBuf) {
    ROOT.set(root).ok();
}

/// Persist files the title has already written. Do not commit unfinished transactions:
/// recovery at the next mount preserves the previous committed save. This cannot make
/// the guest create a new checkpoint; players should quit through the game's menu first.
#[cfg(unix)]
pub fn flush_on_exit() {
    fn sync_tree(path: &Path) -> std::io::Result<u64> {
        let mut files = 0;
        for e in std::fs::read_dir(path)? {
            let e = e?;
            let kind = e.file_type()?;
            if kind.is_dir() { files += sync_tree(&e.path())?; }
            else if kind.is_file() { std::fs::File::open(e.path())?.sync_all()?; files += 1; }
            // Never follow a symlink out of the save tree.
        }
        std::fs::File::open(path)?.sync_all()?;
        Ok(files)
    }
    if let Some(root) = ROOT.get().filter(|r| r.exists()) {
        match sync_tree(root) {
            Ok(n) => crate::info!("savedata shutdown: synced {n} existing files; unfinished transactions retained for recovery"),
            Err(e) => crate::warn!("savedata shutdown flush: {e}"),
        }
    }
}

pub fn title_id() -> String {
    if let Some(t) = super::app::param_json().get("titleId").and_then(|v| v.as_str()) {
        return t.to_string();
    }
    match super::app::param_sfo().get("TITLE_ID") {
        Some(super::app::SfoValue::Str(s)) => s.clone(),
        _ => "PPSA01341".into(),
    }
}

/// SQL-LIKE match used by dir-name searches: `%` any run, `_` one character
/// (case-insensitive).
fn dir_name_match(name: &[u8], pat: &[u8]) -> bool {
    match pat.split_first() {
        None => name.is_empty(),
        Some((b'%', rest)) => (0..=name.len()).any(|i| dir_name_match(&name[i..], rest)),
        Some((&c, rest)) => match name.split_first() {
            Some((&n, nrest)) => (c == b'_' || n.eq_ignore_ascii_case(&c)) && dir_name_match(nrest, rest),
            None => false,
        },
    }
}

/// Mounts `path` at the first free /savedataN point.
fn mount_at_free_slot(path: PathBuf, writable: bool) -> Result<String, i32> {
    let mut mounts = MOUNTS.lock();
    if is_mounted(&mounts, &path) {
        return Err(ERR_BUSY);
    }
    let Some(slot) = mounts.iter().position(|s| s.is_none()) else { return Err(ERR_MOUNT_FULL) };
    mounts[slot] = Some(Mounted { dir: path.clone(), writable, staging: None });
    let mp = format!("/savedata{slot}");
    crate::hle::kernel::fs::mount(&mp, vec![path], writable);
    Ok(mp)
}

fn is_mounted(mounts: &[Option<Mounted>; 16], path: &Path) -> bool {
    mounts.iter().flatten().any(|m| m.dir == path)
}

/// Staging copies (`sceSaveDataPrepare`) a write into failed: never published.
static FAILED_STAGING: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// A write or truncation of guest file `path` failed: where it lies in a mount's staging copy, that
/// transaction keeps its old save (`unmount_slot`).
pub fn note_failed_write(path: &str) {
    let Some(rest) = path.strip_prefix("/savedata") else { return };
    let Some(i) = rest.split('/').next().and_then(|n| n.parse::<usize>().ok()) else { return };
    let mounts = MOUNTS.lock();
    if let Some(Some(Mounted { staging: Some((staging, resource)), dir, .. })) = mounts.get(i) {
        crate::warn!("savedata: a write to '{path}' failed: the transaction of '{}' (resource {resource}) will not be published", dir_label(dir));
        FAILED_STAGING.lock().push(staging.clone());
    }
}

/// sceSaveDataUmount2's modes: the save backed up as it is unmounted (BACKUP, BACKUP_FORCE), or a
/// prepared transaction's writes dropped (INVALIDATE).
const UMOUNT_BACKUP: u32 = 1 << 16;
const UMOUNT_BACKUP_FORCE: u32 = 1;
const UMOUNT_INVALIDATE: u32 = 2;

/// Unmounts slot `i`. A prepared transaction (`sceSaveDataPrepare`) still open there is published
/// as a commit would (`publish`: an unmount without INVALIDATE: titles finish a transaction so,
/// Mount3 + Prepare + writes + Umount2 with no Commit call), else its writes are dropped. One never
/// unmounted (a crash, a quit mid-write) never lands (`recover`). None: nothing mounted there;
/// else what the unmount returns to the title: ERR_INTERNAL when publishing failed (the old save
/// stays, `commit_dir`, and the staging copy is removed: nothing of it lands later), 0 otherwise
/// (a transaction dropped for a failed write returns 0: that write returned its error).
fn unmount_slot(mounts: &mut [Option<Mounted>; 16], i: usize, mp: &str, publish: bool) -> Option<i32> {
    let Some(m) = mounts[i].take() else { return None };
    crate::hle::kernel::fs::unmount(mp);
    if let Some((staging, resource)) = m.staging {
        let failed = {
            let mut f = FAILED_STAGING.lock();
            let had = f.contains(&staging);
            f.retain(|p| p != &staging);
            had
        };
        if failed {
            let _ = std::fs::remove_dir_all(&staging);
            crate::warn!("savedata: {mp} unmounted: staged writes of '{}' (resource {resource}) dropped, one of them failed; the old save stays", dir_label(&m.dir));
        } else if !publish {
            let _ = std::fs::remove_dir_all(&staging);
            crate::info!("savedata: {mp} unmounted with INVALIDATE: staged writes of '{}' (resource {resource}) dropped", dir_label(&m.dir));
        } else if let Err(e) = commit_dir(&staging, &m.dir) {
            let _ = std::fs::remove_dir_all(&staging);
            crate::error!("savedata: {mp} unmounted: publishing the staged writes of '{}' (resource {resource}) failed: {e}; the old save stays, the title gets ERR_INTERNAL", dir_label(&m.dir));
            return Some(ERR_INTERNAL);
        } else {
            crate::info!("savedata: {mp} unmounted: staged writes of '{}' (resource {resource}) published", dir_label(&m.dir));
        }
    }
    Some(0)
}

fn dir_label(dir: &Path) -> String {
    dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `<title root>/.staging/<dir>`: hidden from directory searches (not a
/// valid directory name).
fn staging_path(dir: &Path) -> PathBuf {
    dir.parent().unwrap_or(dir).join(".staging").join(dir.file_name().unwrap_or_default())
}

fn old_path(dir: &Path) -> PathBuf {
    let mut p = staging_path(dir).into_os_string();
    p.push(".old");
    PathBuf::from(p)
}

/// Copies a directory tree; returns the number of files.
fn copy_dir(from: &Path, to: &Path) -> std::io::Result<u64> {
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

/// Makes `to` hold exactly `from`'s tree: what `to` has and `from` lacks removed first (files a
/// title deleted, or added in a staging copy being undone), then `from` copied over it. For the
/// copies of a commit by copying (`commit_by_copy`, `recover`). A `from` that can't be read is an
/// error before anything in `to` is touched.
fn mirror_dir(from: &Path, to: &Path) -> std::io::Result<u64> {
    std::fs::read_dir(from)?;
    if to.is_dir() {
        for e in std::fs::read_dir(to)? {
            let e = e?;
            let src = from.join(e.file_name());
            let is_dir = e.file_type()?.is_dir();
            if is_dir && src.is_dir() {
                continue;
            }
            if !src.exists() || is_dir != src.is_dir() {
                if is_dir { std::fs::remove_dir_all(e.path())? } else { std::fs::remove_file(e.path())? }
            }
        }
    }
    std::fs::create_dir_all(to)?;
    let mut n = 0;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            n += mirror_dir(&e.path(), &target)?;
        } else {
            std::fs::copy(e.path(), &target)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Makes `staging` the content of `dir`: dir -> old, staging -> dir, old
/// removed. Renaming a directory fails on Windows while a file in it is
/// open; then the files are copied over instead (not atomic, logged).
fn commit_dir(staging: &Path, dir: &Path) -> std::io::Result<()> {
    let old = old_path(dir);
    if copying_path(dir).exists() {
        // An earlier commit by copying stopped part way: `old` is the only whole save. It goes
        // back first; if it cannot, nothing is committed over it. (No `old`: that commit had
        // finished and only its marker stayed; `dir` is whole.)
        if old.exists() {
            mirror_dir(&old, dir)?;
            crate::warn!("savedata: '{}': an interrupted commit by copying was undone before this commit", dir_label(dir));
        }
        std::fs::remove_file(copying_path(dir))?;
    }
    let _ = std::fs::remove_dir_all(&old);
    let had_dir = dir.exists();
    if had_dir {
        if let Err(e) = std::fs::rename(dir, &old) {
            crate::warn!("savedata: commit of '{}' could not rename ({e}); copying the files instead (not atomic: a copy of the old save first, `copying_path`)", dir_label(dir));
            return commit_by_copy(staging, dir, &old);
        }
    }
    if let Err(e) = std::fs::rename(staging, dir) {
        if had_dir {
            let _ = std::fs::rename(&old, dir);
        }
        return Err(e);
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

/// The marker of a commit by copying (`commit_by_copy`): while it exists, `dir` may be part old,
/// part new, and `old_path` holds the whole old save.
fn copying_path(dir: &Path) -> PathBuf {
    let mut p = staging_path(dir).into_os_string();
    p.push(".copying");
    PathBuf::from(p)
}

/// `commit_dir` where `dir` cannot be renamed: the old save copied to `old`, a marker made, `dir`
/// made a mirror of the staging copy (`mirror_dir`: files the title deleted go too), then marker,
/// `old` and `staging` removed. A failure before the
/// marker changes nothing in `dir`; one after it copies `old` back (and a crash leaves the marker:
/// `recover` copies `old` back). Errors return with the old save in place.
fn commit_by_copy(staging: &Path, dir: &Path, old: &Path) -> std::io::Result<()> {
    let marker = copying_path(dir);
    copy_dir(dir, old)?;
    std::fs::write(&marker, b"")?;
    if let Err(e) = mirror_dir(staging, dir) {
        let back = mirror_dir(old, dir);
        if back.is_ok() {
            let _ = std::fs::remove_file(&marker);
            let _ = std::fs::remove_dir_all(old);
        }
        crate::error!("savedata: commit of '{}' by copying failed ({e}); old save copied back: {}", dir_label(dir), back.as_ref().map_or_else(|b| format!("no ({b}; marker kept for the next mount)"), |_| "yes".into()));
        return Err(e);
    }
    // (While the marker stays, `old` counts as the whole save: without its removal the commit is
    // not done, and the next one or the next mount puts `old` back.)
    std::fs::remove_file(&marker)?;
    let _ = std::fs::remove_dir_all(old);
    let _ = std::fs::remove_dir_all(staging);
    Ok(())
}

/// Finishes or rolls back a commit a crash interrupted (see `commit_dir`)
/// and drops staged writes that were never committed. Not for mounted
/// directories.
fn recover(dir: &Path) {
    let (staging, old) = (staging_path(dir), old_path(dir));
    let marker = copying_path(dir);
    if marker.exists() && !old.exists() {
        // (That commit had finished; only its marker stayed. `dir` is whole.)
        let _ = std::fs::remove_file(&marker);
    } else if marker.exists() {
        // A commit by copying stopped part way: the old save, copied before, goes back whole.
        let back = mirror_dir(&old, dir).is_ok();
        if back {
            let _ = std::fs::remove_file(&marker);
            let _ = std::fs::remove_dir_all(&old);
        }
        crate::warn!("savedata: a commit of '{}' by copying was interrupted: old save copied back: {}", dir_label(dir), if back { "yes" } else { "NO (marker and copy kept)" });
        if !back {
            return;
        }
    }
    if !dir.exists() && old.exists() {
        // Between the two renames: the staging copy was complete.
        let new = staging.exists() && std::fs::rename(&staging, dir).is_ok();
        if !new {
            let _ = std::fs::rename(&old, dir);
        }
        crate::warn!("savedata: completed an interrupted commit of '{}' ({} data)", dir_label(dir), if new { "new" } else { "previous" });
    }
    let _ = std::fs::remove_dir_all(&old);
    if staging.exists() {
        crate::info!("savedata: removing uncommitted staged writes of '{}'", dir_label(dir));
        let _ = std::fs::remove_dir_all(&staging);
    }
}

/// Backups kept per save directory (`backup_once`).
const BACKUPS: usize = 8;
/// The save directories backed up this session.
static BACKED_UP: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// The system's backup of a save (`sceSaveDataBackup`, `sceSaveDataUmount2` with
/// UMOUNT_MODE_BACKUP): a copy beside the save root, out of the game's listing, replaced by the
/// next one.
fn system_backup(dir: &Path) -> i32 {
    let Some(root) = ROOT.get() else { return ERR_INTERNAL };
    let Ok(rel) = dir.strip_prefix(root) else { return ERR_PARAMETER };
    if !dir.is_dir() { return ERR_NOT_FOUND; }
    let to = root.parent().unwrap_or(root).join("save-system-backups").join(rel);
    let _ = std::fs::remove_dir_all(&to);
    match copy_dir(dir, &to) {
        Ok(_) => 0,
        Err(e) => {
            crate::warn!("savedata: backup of {} failed: {e}", dir.display());
            ERR_INTERNAL
        }
    }
}

/// Events of finished background work (`sceSaveDataGetEventResult`): SaveDataEvent {u32 type,
/// i32 error, i32 user @8, pad, title id [16] @16, dir name [32] @32, reserved [40]}, 104 bytes;
/// at most 20 kept.
const EVENT_UMOUNT_BACKUP_END: u32 = 1;
const EVENT_BACKUP_END: u32 = 2;
static EVENTS: Mutex<std::collections::VecDeque<[u8; 104]>> = Mutex::new(std::collections::VecDeque::new());

unsafe fn queue_event(kind: u32, error: i32, user: i32, title: *const u8, dir: *const u8) {
    let mut e = [0u8; 104];
    e[0..4].copy_from_slice(&kind.to_le_bytes());
    e[4..8].copy_from_slice(&error.to_le_bytes());
    e[8..12].copy_from_slice(&user.to_le_bytes());
    if !title.is_null() { std::ptr::copy_nonoverlapping(title, e[16..].as_mut_ptr(), 16); }
    if !dir.is_null() { std::ptr::copy_nonoverlapping(dir, e[32..].as_mut_ptr(), 32); }
    let mut q = EVENTS.lock();
    q.push_back(e);
    if q.len() > 20 { q.pop_front(); }
}

/// Copies `dir` as it is before this session's first change to it (a
/// writable mount, a transaction, a deletion, a save-data memory write) to
/// local-data/save-backups/<user>/<title>/<dir>/<UTC time>/, the newest
/// BACKUPS kept: a session that damages or deletes a save leaves the state
/// before it, restored by copying that folder back over the save's.
fn backup_once(dir: &Path) {
    let Some(root) = ROOT.get() else { return };
    let Ok(rel) = dir.strip_prefix(root) else { return };
    if !dir.is_dir() {
        return;
    }
    {
        let mut done = BACKED_UP.lock();
        if done.iter().any(|d| d == dir) {
            return;
        }
        done.push(dir.to_path_buf());
    }
    let base = root.parent().unwrap_or(root).join("save-backups").join(rel);
    let to = base.join(crate::utc_stamp());
    match copy_dir(dir, &to) {
        Ok(n) => crate::info!("savedata: '{}' backed up before this session's first change ({n} files): {}", dir_label(dir), to.display()),
        Err(e) => {
            crate::warn!("savedata: backup of '{}' to {} failed: {e}", dir_label(dir), to.display());
            let _ = std::fs::remove_dir_all(&to);
            return;
        }
    }
    // (Folder names are UTC times: oldest first.)
    if let Ok(rd) = std::fs::read_dir(&base) {
        let mut old: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        old.sort();
        let n = old.len().saturating_sub(BACKUPS);
        for p in &old[..n] {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}

fn read_blocks(dir: &std::path::Path) -> u64 {
    std::fs::read(dir.join("sce_sys").join("blocks"))
        .ok()
        .and_then(|b| b.get(..8).map(|x| u64::from_le_bytes(x.try_into().unwrap())))
        .unwrap_or(DEFAULT_BLOCKS)
}

fn user_root(user: i32, title: *const u8) -> PathBuf {
    let t = if title.is_null() { title_id() } else { unsafe { cstr(title) }.to_string() };
    let t = if t.is_empty() { title_id() } else { t };
    crate::platform::file_hooks::save_root(ROOT.get().expect("savedata root").join(format!("{user}")).join(t))
}

/// A save directory name: letters, digits, '-', '_', '.' and '@' (STAR WARS Galactic Racer's
/// "GriffinSave.6"; Kyty's rule), under 32 bytes, not starting with '.': this port's own folders
/// beside the saves (".staging", a transaction's copies) start so, and the directory search
/// must not offer them as saves.
fn valid_dir_name(s: &str) -> bool {
    !s.is_empty() && s.len() < 32 && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '@'))
}

unsafe fn mount_point_index(mp: *const u8) -> Option<usize> {
    let s = unsafe { cstr(mp) };
    s.strip_prefix("/savedata").and_then(|n| n.parse::<usize>().ok()).filter(|&n| n < 16)
}

/// The directory a mount point shows (the staging copy during a transaction).
fn mounted_dir(mp: *const u8) -> Option<PathBuf> {
    let i = unsafe { mount_point_index(mp) }?;
    MOUNTS.lock()[i].as_ref().map(|m| m.staging.as_ref().map_or_else(|| m.dir.clone(), |s| s.0.clone()))
}

#[repr(C)]
struct SaveParam {
    title: [u8; 128],
    sub_title: [u8; 128],
    detail: [u8; 1024],
    user_param: u32,
    pad: i32,
    mtime: i64,
    reserved: [u8; 32],
}

/// The bytes `sceSaveDataGetParam` gives for a parameter type: 0 all, 1 title, 2 subtitle,
/// 3 detail (strings with their NUL), 4 the title's own number, 5 the time of the last change.
fn param_bytes(p: &SaveParam, kind: u32) -> Option<Vec<u8>> {
    let string = |s: &[u8]| {
        let n = s.iter().position(|&c| c == 0).unwrap_or(s.len() - 1);
        let mut v = s[..n].to_vec();
        v.push(0);
        v
    };
    Some(match kind {
        0 => unsafe { std::slice::from_raw_parts(p as *const SaveParam as *const u8, std::mem::size_of::<SaveParam>()) }.to_vec(),
        1 => string(&p.title),
        2 => string(&p.sub_title),
        3 => string(&p.detail),
        4 => p.user_param.to_le_bytes().to_vec(),
        5 => p.mtime.to_le_bytes().to_vec(),
        _ => return None,
    })
}

fn memory_file(user: i32) -> PathBuf {
    memory_slot_file(user, 0)
}

/// Save data memory slot `slot`'s file (slot 0: the one of the first API, `memory.dat`).
fn memory_slot_file(user: i32, slot: u32) -> PathBuf {
    let name = if slot == 0 { "memory.dat".to_string() } else { format!("memory{slot}.dat") };
    user_root(user, std::ptr::null()).join("sdmemory").join(name)
}

/// Sizes save data memory slot `slot` to at least `size` bytes; returns the size it had (0: new).
fn memory_setup(user: i32, slot: u32, size: u64) -> Result<u64, i32> {
    let f = memory_slot_file(user, slot);
    let cur = memory_file_setup(&f, size).map_err(|e| {
        crate::warn!("save data memory: user {user} slot {slot}: {} not set up at {size:#x} bytes: {e}", f.display());
        ERR_INTERNAL
    })?;
    crate::info!("save data memory: user {user} slot {slot} size {size:#x} (had {cur:#x})");
    Ok(cur)
}

/// The file of a save data memory slot made at least `size` bytes, keeping its contents; the
/// size it had (0: new).
fn memory_file_setup(f: &Path, size: u64) -> std::io::Result<u64> {
    if let Some(d) = f.parent() {
        std::fs::create_dir_all(d)?;
    }
    let cur = std::fs::metadata(f).map(|m| m.len()).unwrap_or(0);
    if cur < size {
        std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(f)?.set_len(size)?;
    }
    Ok(cur)
}

/// Why a read of `size` bytes at `offset` into a buffer at `buf` is refused before the buffer
/// becomes a slice: no buffer, a negative offset, or a range no buffer or file could have
/// (overflowing, or ending past a file's last offset, i64::MAX). A read past the slot's end is not refused: the part past it reads zeros, as it
/// always did (a slot file set up shorter by an older version, or a title reading past the size
/// it set up, keeps working).
fn read_refused(buf: u64, size: u64, offset: i64) -> Option<String> {
    if buf == 0 {
        return Some("no buffer".into());
    }
    if offset < 0 {
        return Some(format!("negative offset {offset:#x}"));
    }
    // (A file's offsets end at i64::MAX: a range ending past it is none.)
    if size > isize::MAX as u64 || buf.checked_add(size).is_none() || (offset as u64).checked_add(size).is_none_or(|end| end > i64::MAX as u64) {
        return Some(format!("{size:#x} bytes at {offset:#x} into {buf:#x} overflow"));
    }
    None
}

/// Reads `size` bytes at `offset` of the slot file `path` into `buf`, once the raw values are
/// checked (`read_refused`): a bad range is refused before the buffer becomes a slice, and the
/// buffer is left as it was (R3, 2026-12-23). `announce` comes before the buffer is first written
/// (the host write's notice, `file_hooks::host_write`, held until the read is done); `read` fills
/// the slice from the file (`kernel_read_at` for guest buffers). Past the slot's end: zeros, and
/// a warning.
///
/// Safety: `buf` must be writable for `size` bytes.
unsafe fn memory_read_from<G>(path: &Path, buf: *mut u8, size: u64, offset: i64, announce: impl FnOnce() -> G, read: impl FnOnce(&mut [u8], &std::fs::File) -> std::io::Result<usize>) -> Result<(), MemoryWriteError> {
    let f = std::fs::File::open(path).map_err(MemoryWriteError::NotOpened)?;
    if let Some(why) = read_refused(buf as u64, size, offset) {
        return Err(MemoryWriteError::Refused(0, why));
    }
    let slot_size = f.metadata().map_err(MemoryWriteError::NotOpened)?.len();
    if offset as u64 + size > slot_size {
        crate::warn!("save data memory read of {size:#x} bytes at {offset:#x} passes the slot's {slot_size:#x}: the part past it reads zeros");
    }
    let _host = announce();
    // (Checked above: no overflow; writable for `size` by the caller's word.)
    let out = unsafe { std::slice::from_raw_parts_mut(buf, size as usize) };
    out.fill(0);
    read(out, &f).map_err(|e| MemoryWriteError::Failed(0, e))?;
    Ok(())
}

/// Reads `size` bytes at `offset` of save data memory slot `slot` into guest `buf`
/// (`memory_read_from`).
unsafe fn memory_read(user: i32, slot: u32, buf: *mut u8, size: u64, offset: i64) -> i32 {
    use crate::platform::files::FileExt;
    let path = memory_slot_file(user, slot);
    let announce = || crate::platform::file_hooks::host_write(buf as u64, size);
    let read = |out: &mut [u8], f: &std::fs::File| {
        let what = |done| format!("save data memory read [{:#x}+{size:#x}] into {:#x}", offset as u64 + done, buf as u64 + done);
        crate::mem::file_read_at(&what, out, offset as u64, |b, at| f.seek_read(b, at))
    };
    match unsafe { memory_read_from(&path, buf, size, offset, announce, read) } {
        Ok(()) => 0,
        Err(MemoryWriteError::NotOpened(e)) => {
            crate::warn!("save data memory read (user {user} slot {slot}, {size:#x} at {offset:#x}): {} not opened: {e} -> not found", path.display());
            ERR_NOT_FOUND
        }
        Err(MemoryWriteError::Refused(_, why)) => {
            crate::warn!("save data memory read (user {user} slot {slot}): {why}: parameter error, nothing read");
            ERR_PARAMETER
        }
        Err(MemoryWriteError::Failed(_, e)) => {
            crate::warn!("save data memory read (user {user} slot {slot}, {size:#x} at {offset:#x}) failed: {e}");
            ERR_INTERNAL
        }
    }
}

/// Writes all of `bytes` at `offset` through `write` (a positioned write that may take fewer
/// bytes than it is given), going on from where each write stopped; a write that takes nothing
/// is an error, naming how much was written (a short write taken as a full one lost the rest of
/// a save without a word: review of 2026-12-22).
fn write_fully(bytes: &[u8], offset: u64, mut write: impl FnMut(&[u8], u64) -> std::io::Result<usize>) -> std::io::Result<usize> {
    let mut done = 0;
    while done < bytes.len() {
        match write(&bytes[done..], offset + done as u64) {
            Ok(0) => return Err(std::io::Error::new(std::io::ErrorKind::WriteZero, format!("{done:#x} of {:#x} bytes written, then none", bytes.len()))),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(std::io::Error::new(e.kind(), format!("{done:#x} of {:#x} bytes written: {e}", bytes.len()))),
        }
    }
    Ok(done)
}

/// Why a Set2 descriptor is refused: no buffer, or a range not within the slot's `slot_size`
/// bytes (a negative offset, or an end past the slot: that would grow the file past what Setup2
/// made it).
fn descriptor_error(has_buf: bool, size: u64, offset: i64, slot_size: u64) -> Option<String> {
    if !has_buf {
        return Some("no buffer".into());
    }
    match u64::try_from(offset).ok().and_then(|o| o.checked_add(size)) {
        Some(end) if end <= slot_size => None,
        _ => Some(format!("{size:#x} bytes at {offset:#x} not within the slot's {slot_size:#x}")),
    }
}

/// Writes save data memory descriptors (`(buffer, size, offset)` as the title gave them) into
/// the slot file `path`, all or none: every descriptor's raw values are checked against the
/// file's size before the first write, so a bad one leaves the save as it was (R3, 2026-12-23: a
/// bad second descriptor failed the call after the first was written, a half-updated save), and
/// no buffer is taken as a slice before its size is known to be within the slot. `io` does each
/// positioned write (`kernel_io` for guest buffers).
///
/// Safety: a descriptor's buffer within the slot's size must be readable for its size.
unsafe fn memory_write_all(path: &Path, descs: &[(*const u8, u64, i64)], mut io: impl FnMut(&[u8], &mut dyn FnMut() -> std::io::Result<usize>) -> std::io::Result<usize>) -> Result<(), MemoryWriteError> {
    use crate::platform::files::FileExt;
    let f = std::fs::OpenOptions::new().write(true).open(path).map_err(MemoryWriteError::NotOpened)?;
    let slot_size = f.metadata().map_err(MemoryWriteError::NotOpened)?.len();
    for (i, &(buf, size, offset)) in descs.iter().enumerate() {
        if let Some(why) = descriptor_error(!buf.is_null(), size, offset, slot_size) {
            return Err(MemoryWriteError::Refused(i, why));
        }
    }
    for (i, &(buf, size, offset)) in descs.iter().enumerate() {
        // (Within the slot's size: checked above.)
        let bytes = unsafe { std::slice::from_raw_parts(buf, size as usize) };
        io(bytes, &mut || write_fully(bytes, offset as u64, |b, at| f.seek_write(b, at))).map_err(|e| MemoryWriteError::Failed(i, e))?;
    }
    Ok(())
}

#[derive(Debug)]
enum MemoryWriteError {
    /// The slot's file (not set up).
    NotOpened(std::io::Error),
    /// A descriptor refused before anything was written.
    Refused(usize, String),
    /// A descriptor's write failed (those before it were written).
    Failed(usize, std::io::Error),
}

/// Writes Set2's descriptors (`(buffer, size, offset)` in guest memory) to save data memory slot
/// `slot`, all or none (`memory_write_all`).
unsafe fn memory_write(user: i32, slot: u32, descs: &[(*const u8, u64, i64)]) -> i32 {
    let path = memory_slot_file(user, slot);
    if let Some(d) = path.parent() { backup_once(d); }
    let io = |b: &[u8], w: &mut dyn FnMut() -> std::io::Result<usize>| {
        let what = || format!("save data memory write [{:#x} bytes] from {:#x}", b.len(), b.as_ptr() as u64);
        crate::mem::kernel_io(&what, b.as_ptr() as u64, b.len() as u64, false, w)
    };
    match unsafe { memory_write_all(&path, descs, io) } {
        Ok(()) => {
            for &(_, size, offset) in descs {
                note_memory_write(user, slot, size, offset);
            }
            0
        }
        Err(MemoryWriteError::NotOpened(e)) => {
            crate::warn!("save data memory write (user {user} slot {slot}): {} not opened: {e} -> not found", path.display());
            ERR_NOT_FOUND
        }
        Err(MemoryWriteError::Refused(i, why)) => {
            crate::warn!("save data memory write (user {user} slot {slot}): descriptor {i} of {}: {why}: parameter error, nothing written", descs.len());
            ERR_PARAMETER
        }
        Err(MemoryWriteError::Failed(i, e)) => {
            crate::warn!("save data memory write (user {user} slot {slot}) to {}: descriptor {i} of {} failed: {e}", path.display(), descs.len());
            ERR_INTERNAL
        }
    }
}

/// How many memory descriptors a Set2 request writes: `data_num` of them, or one when it gives a
/// descriptor with a count of 0 (Astro Bot saves so: the console takes the descriptor; read as
/// zero descriptors nothing was ever written, and the call answered success). A count without
/// descriptors, or over 5, is a parameter error.
fn set2_count(has_data: bool, data_num: u32) -> Result<u32, &'static str> {
    match (has_data, data_num) {
        (false, 0) => Ok(0),
        (false, _) => Err("a count without descriptors"),
        (true, 0) => Ok(1),
        (true, n) if n <= 5 => Ok(n),
        (true, _) => Err("more than 5 descriptors"),
    }
}

/// Save data memory writes so far: (user, slot) -> (writes, bytes). The first of each slot and
/// every 64th are logged, so a save that never reaches the file shows (`note_memory_write`).
static MEMORY_WRITES: Mutex<Option<std::collections::HashMap<(i32, u32), (u64, u64)>>> = Mutex::new(None);

fn note_memory_write(user: i32, slot: u32, size: u64, offset: i64) {
    let (n, b) = {
        let mut g = MEMORY_WRITES.lock();
        let e = g.get_or_insert_with(Default::default).entry((user, slot)).or_insert((0, 0));
        e.0 += 1;
        e.1 += size;
        *e
    };
    if n == 1 || n % 64 == 0 {
        crate::info!("save data memory: user {user} slot {slot} written {size:#x} at {offset:#x} ({n} writes, {b:#x} bytes this session)");
    }
}

sysv! {
    fn sceSaveDataMount(m: *const u8, result: *mut u8) -> i32 {
        if m.is_null() || result.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(m as u64) as *const i32);
        let title = *(m.add(8) as *const u64) as *const u8;
        let dir = *(m.add(16) as *const u64) as *const u8;
        let blocks = *(m.add(32) as *const u64);
        let mode = *(m.add(40) as *const u32);
        if dir.is_null() { return ERR_PARAMETER; }
        let name = cstr(dir).to_string();
        if !valid_dir_name(&name) { return ERR_PARAMETER; }
        let path = user_root(user, title).join(&name);
        if is_mounted(&MOUNTS.lock(), &path) { return ERR_BUSY; }
        recover(&path);
        let exists = path.join("sce_sys").exists() || path.exists();
        let mut created = false;
        if !exists {
            if mode & (MOUNT_CREATE | MOUNT_CREATE2) == 0 {
                crate::info!("sceSaveDataMount '{name}' mode {mode:#x}: not found");
                return ERR_NOT_FOUND;
            }
            if std::fs::create_dir_all(path.join("sce_sys")).is_err() { return ERR_INTERNAL; }
            created = true;
        } else if mode & MOUNT_CREATE != 0 && mode & MOUNT_CREATE2 == 0 {
            return ERR_EXISTS;
        }
        if mode & MOUNT_RDONLY == 0 && !created { backup_once(&path); }
        let mp = match mount_at_free_slot(path, mode & MOUNT_RDONLY == 0) { Ok(x) => x, Err(e) => return e };
        std::ptr::write_bytes(result, 0, 64);
        crate::hle::write_cstr(result, 16, &mp);
        *(result.add(16) as *mut u64) = blocks;
        *(result.add(28) as *mut u32) = if created { 1 } else { 0 };
        crate::info!("sceSaveDataMount '{name}' mode {mode:#x} blocks {blocks} -> {mp}{}", if created { " (created)" } else { "" });
        0
    }
    fn sceSaveDataUmount(mp: *const u8) -> i32 {
        let Some(i) = mount_point_index(mp) else { return ERR_PARAMETER };
        unmount_slot(&mut MOUNTS.lock(), i, cstr(mp), true).unwrap_or(ERR_NOT_MOUNTED)
    }
    fn sceSaveDataDirNameSearch(cond: *const u8, result: *mut u8) -> i32 {
        if cond.is_null() || result.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(cond as u64) as *const i32);
        let title = *(cond.add(8) as *const u64) as *const u8;
        let pattern = *(cond.add(16) as *const u64) as *const u8;
        let pat = if pattern.is_null() { String::new() } else { cstr(pattern).to_string() };
        let root = user_root(user, title);
        let mut names: Vec<String> = std::fs::read_dir(&root)
            .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        names.retain(|n| n != "sdmemory");
        names.retain(|n| !n.starts_with("sce_") && valid_dir_name(n));
        if !pat.is_empty() {
            names.retain(|n| dir_name_match(n.as_bytes(), pat.as_bytes()));
        }
        names.sort();
        if *(cond.add(28) as *const u32) == 1 {
            names.reverse(); // descending order
        }
        let dir_names = *(result.add(8) as *const u64) as *mut u8;
        let cap = *(result.add(16) as *const u32) as usize;
        let params = *(result.add(24) as *const u64) as *mut SaveParam;
        let set = names.len().min(cap);
        for (i, n) in names.iter().take(set).enumerate() {
            if !dir_names.is_null() { crate::hle::write_cstr(dir_names.add(i * 32), 32, n); }
            if !params.is_null() {
                let mut p: SaveParam = std::mem::zeroed();
                if let Ok(b) = std::fs::read(root.join(n).join("sce_sys").join("param.bin")) {
                    if b.len() == std::mem::size_of::<SaveParam>() { std::ptr::copy_nonoverlapping(b.as_ptr(), &mut p as *mut _ as *mut u8, b.len()); }
                }
                std::ptr::write_unaligned(params.add(i), p);
            }
        }
        // SaveDataSearchInfo {u64 blocks, u64 free_blocks, reserved[32]} per hit.
        let infos = *(result.add(32) as *const u64) as *mut u64;
        if !infos.is_null() {
            for (i, n) in names.iter().take(set).enumerate() {
                let b = read_blocks(&root.join(n));
                std::ptr::write_bytes(infos.add(i * 6) as *mut u8, 0, 48);
                *infos.add(i * 6) = b;
                *infos.add(i * 6 + 1) = b;
            }
        }
        *(::platform::guestspace::host(result as u64) as *mut u32) = names.len() as u32;
        *(result.add(20) as *mut u32) = set as u32;
        crate::info!("sceSaveDataDirNameSearch '{pat}': {} hit(s)", names.len());
        0
    }
    fn sceSaveDataSetParam(mp: *const u8, kind: u32, buf: *const u8, size: u64) -> i32 {
        let Some(dir) = mounted_dir(mp) else { return ERR_NOT_MOUNTED };
        let file = dir.join("sce_sys").join("param.bin");
        let mut p: SaveParam = std::mem::zeroed();
        if let Ok(b) = std::fs::read(&file) {
            if b.len() == std::mem::size_of::<SaveParam>() { std::ptr::copy_nonoverlapping(b.as_ptr(), &mut p as *mut _ as *mut u8, b.len()); }
        }
        match kind {
            0 if size as usize >= std::mem::size_of::<SaveParam>() => std::ptr::copy_nonoverlapping(buf, &mut p as *mut _ as *mut u8, std::mem::size_of::<SaveParam>()),
            1 => crate::hle::write_cstr(p.title.as_mut_ptr(), 128, cstr(buf)),
            2 => crate::hle::write_cstr(p.sub_title.as_mut_ptr(), 128, cstr(buf)),
            3 => crate::hle::write_cstr(p.detail.as_mut_ptr(), 1024, cstr(buf)),
            4 => p.user_param = *(::platform::guestspace::host(buf as u64) as *const u32),
            _ => return ERR_PARAMETER,
        }
        p.mtime = (super::rtc::now_tick() / 1_000_000) as i64 - 62_135_596_800;
        let bytes = std::slice::from_raw_parts(&p as *const _ as *const u8, std::mem::size_of::<SaveParam>());
        let _ = std::fs::create_dir_all(dir.join("sce_sys"));
        if std::fs::write(&file, bytes).is_err() { return ERR_INTERNAL; }
        0
    }
    /// A mounted save's parameters (`param_bytes`), cut to the buffer; `got` (if any) the bytes
    /// given. Marvel's Wolverine shows each save's date in its slot list by it.
    fn sceSaveDataGetParam(mp: *const u8, kind: u32, buf: *mut u8, size: u64, got: *mut u64) -> i32 {
        if mp.is_null() || buf.is_null() { return ERR_PARAMETER; }
        let Some(dir) = mounted_dir(mp) else { return ERR_NOT_MOUNTED };
        let p = read_param(&dir).unwrap_or_else(|| std::mem::zeroed());
        let Some(b) = param_bytes(&p, kind) else { return ERR_PARAMETER };
        // (All, a number and the time are whole or nothing.)
        if !matches!(kind, 1..=3) && size < b.len() as u64 { return ERR_PARAMETER; }
        let n = b.len().min(size as usize);
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf, n);
        if matches!(kind, 1..=3) && n > 0 { *buf.add(n - 1) = 0; }
        if !got.is_null() { *got = n as u64; }
        0
    }
    fn sceSaveDataSaveIcon(mp: *const u8, icon: *const u64) -> i32 {
        let Some(dir) = mounted_dir(mp) else { return ERR_NOT_MOUNTED };
        if icon.is_null() { return ERR_PARAMETER; }
        let buf = *icon as *const u8;
        let size = *icon.add(2) as usize;
        if buf.is_null() || size == 0 { return ERR_PARAMETER; }
        let _ = std::fs::create_dir_all(dir.join("sce_sys"));
        if std::fs::write(dir.join("sce_sys").join("icon0.png"), std::slice::from_raw_parts(buf, size)).is_err() { return ERR_INTERNAL; }
        0
    }
    /// The icon from an image file the title names (a guest path, often in its package):
    /// its bytes stored as the save's icon, as `sceSaveDataSaveIcon`'s.
    fn sceSaveDataSaveIconByPath(mp: *const u8, path: *const u8) -> i32 {
        if mp.is_null() || path.is_null() { return ERR_PARAMETER; }
        let Some(dir) = mounted_dir(mp) else { return ERR_NOT_MOUNTED };
        let guest = cstr(path).to_string();
        let Ok(bytes) = crate::hle::kernel::fs::read_file(&guest) else {
            crate::warn!("sceSaveDataSaveIconByPath: '{guest}' not readable");
            return ERR_NOT_FOUND;
        };
        let _ = std::fs::create_dir_all(dir.join("sce_sys"));
        if std::fs::write(dir.join("sce_sys").join("icon0.png"), bytes).is_err() { return ERR_INTERNAL; }
        0
    }
    fn sceSaveDataDelete(del: *const u8) -> i32 {
        if del.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(del as u64) as *const i32);
        let title = *(del.add(8) as *const u64) as *const u8;
        let dir = *(del.add(16) as *const u64) as *const u8;
        if dir.is_null() { return ERR_PARAMETER; }
        let name = cstr(dir).to_string();
        if !valid_dir_name(&name) { return ERR_PARAMETER; }
        let path = user_root(user, title).join(&name);
        if !path.exists() { return ERR_NOT_FOUND; }
        crate::info!("sceSaveDataDelete '{name}'");
        backup_once(&path);
        if std::fs::remove_dir_all(&path).is_err() { return ERR_INTERNAL; }
        0
    }
    fn sceSaveDataSetupSaveDataMemory(user: i32, size: u64, param: *const u8) -> i32 {
        match memory_setup(user, 0, size) { Ok(_) => 0, Err(e) => e }
    }
    fn sceSaveDataGetSaveDataMemory(user: i32, buf: *mut u8, size: u64, offset: i64) -> i32 {
        memory_read(user, 0, buf, size, offset)
    }
    // ---- The second save data memory API: slots, its arguments in structures.
    // Setup2 {u32 option, i32 user @4, u64 memory_size @8, u64 icon_memory_size @16,
    // param* @24, icon* @32, u32 slot @40, reserved} -> SetupResult {u64 existed_size, reserved};
    // Get2 {i32 user, pad, MemoryData* @8, param* @16, icon* @24, u32 slot @32, reserved};
    // Set2 {i32 user, pad, MemoryData* @8 (data_num of them), param* @16, icon* @24,
    // u32 data_num @32, u32 slot @36, reserved}; MemoryData {buf*, u64 size @8, i64 offset @16,
    // reserved} (64 bytes); Sync {i32 user, u32 slot @4, u32 option @8, reserved}. (The
    // parameter and icon blocks are not kept: the files are the memory itself.)
    fn sceSaveDataSetupSaveDataMemory2(setup: *const u8, result: *mut u8) -> i32 {
        if setup.is_null() { return ERR_PARAMETER; }
        let user = *(setup.add(4) as *const i32);
        let size = *(setup.add(8) as *const u64);
        let slot = *(setup.add(40) as *const u32);
        match memory_setup(user, slot, size) {
            Ok(had) => {
                if !result.is_null() { *(::platform::guestspace::host(result as u64) as *mut u64) = had; }
                0
            }
            Err(e) => {
                crate::warn!("sceSaveDataSetupSaveDataMemory2 user {user} slot {slot} size {size:#x} -> {e:#x}");
                e
            }
        }
    }
    fn sceSaveDataGetSaveDataMemory2(get: *const u8) -> i32 {
        if get.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(get as u64) as *const i32);
        let data = *(get.add(8) as *const u64) as *const u8;
        let slot = *(get.add(32) as *const u32);
        if data.is_null() { return 0; }
        let (buf, size, offset) = (*(data as *const u64) as *mut u8, *(data.add(8) as *const u64), *(data.add(16) as *const i64));
        if buf.is_null() {
            crate::warn!("sceSaveDataGetSaveDataMemory2 (user {user} slot {slot}): a descriptor without a buffer: parameter error");
            return ERR_PARAMETER;
        }
        let r = memory_read(user, slot, buf, size, offset);
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if r != 0 || LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::info!("sceSaveDataGetSaveDataMemory2 user {user} slot {slot}: {size:#x} at {offset:#x} -> {r:#x}");
        }
        r
    }
    fn sceSaveDataSetSaveDataMemory2(set: *const u8) -> i32 {
        if set.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(set as u64) as *const i32);
        let data = *(set.add(8) as *const u64) as *const u8;
        let data_num = *(set.add(32) as *const u32);
        let slot = *(set.add(36) as *const u32);
        let count = match set2_count(!data.is_null(), data_num) {
            Ok(n) => n,
            Err(why) => {
                crate::warn!("sceSaveDataSetSaveDataMemory2 (user {user} slot {slot}, data_num {data_num}): {why}: parameter error");
                return ERR_PARAMETER;
            }
        };
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::info!("sceSaveDataSetSaveDataMemory2 user {user} slot {slot}: data_num {data_num} -> {count} descriptor(s)");
        }
        // (All read first: none is written unless all are good, `memory_write_all`.)
        let descs: Vec<(*const u8, u64, i64)> = (0..count as usize).map(|i| {
            let d = data.add(i * 64);
            (*(d as *const u64) as *const u8, *(d.add(8) as *const u64), *(d.add(16) as *const i64))
        }).collect();
        memory_write(user, slot, &descs)
    }
    // ---- Conversion of a save from an older format (PS5; names hash-verified 2026-12-14). Saves
    // made here are in the current format from the start: there is never one to convert, which
    // the title learns from NOT_FOUND (STAR WARS Galactic Racer, after its directory search,
    // skips its "Conversion of saved data in progress" dialog on that code and on 0x809f001e).
    // Convert's parameter: {i32 user, pad, a pointer @8, ...} in 0x38 zeroed bytes.
    fn sceSaveDataConvert(param: *const u8) -> i32 {
        if param.is_null() { return ERR_PARAMETER; }
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("sceSaveDataConvert (user {}): no save in an older format -> not found", *(::platform::guestspace::host(param as u64) as *const i32));
        }
        ERR_NOT_FOUND
    }
    fn sceSaveDataGetConvertProgress(progress: *mut u8) -> i32 {
        // (No conversion is ever started: `sceSaveDataConvert`.)
        ERR_NOT_FOUND
    }
    fn sceSaveDataSyncSaveDataMemory(sync: *const u8) -> i32 {
        // (Writes go to the file at once; the OS flushes it.)
        0
    }
    // ---- PS5: Mount3 {i32 user, pad, dir_name* @8, u64 blocks @16,
    // u64 system_blocks @24, u32 mode @32, pad, i32 resource @40, reserved}
    // -> MountResult {mount_point[16], u64 required_blocks @16, u32 @24,
    // u32 mount_status @28 (1 = created), reserved} (64 bytes).
    fn sceSaveDataMount3(m: *const u8, result: *mut u8) -> i32 {
        if m.is_null() || result.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(m as u64) as *const i32);
        let dir = *(m.add(8) as *const u64) as *const u8;
        let blocks = *(m.add(16) as *const u64);
        let mode = *(m.add(32) as *const u32);
        let resource = *(m.add(40) as *const i32);
        if dir.is_null() {
            crate::warn!("sceSaveDataMount3: no directory name (user {user}, mode {mode:#x}): parameter error");
            return ERR_PARAMETER;
        }
        if user < 0 { return ERR_INVALID_LOGIN_USER; }
        let name = cstr(dir).to_string();
        if !valid_dir_name(&name) {
            crate::warn!("sceSaveDataMount3: directory name {name:?} not valid (user {user}, mode {mode:#x}): parameter error");
            return ERR_PARAMETER;
        }
        let path = user_root(user, std::ptr::null()).join(&name);
        if is_mounted(&MOUNTS.lock(), &path) {
            crate::warn!("sceSaveDataMount3 '{name}': already mounted");
            return ERR_BUSY;
        }
        recover(&path);
        let exists = path.join("sce_sys").exists();
        let mut created = false;
        if !exists {
            if mode & (MOUNT_CREATE | MOUNT_CREATE2) == 0 {
                crate::info!("sceSaveDataMount3 '{name}' mode {mode:#x}: not found");
                return ERR_NOT_FOUND;
            }
            if std::fs::create_dir_all(path.join("sce_sys")).is_err() { return ERR_INTERNAL; }
            let b = if blocks == 0 { DEFAULT_BLOCKS } else { blocks };
            if std::fs::write(path.join("sce_sys").join("blocks"), b.to_le_bytes()).is_err() { return ERR_INTERNAL; }
            created = true;
        } else if mode & MOUNT_CREATE != 0 && mode & MOUNT_CREATE2 == 0 {
            return ERR_EXISTS;
        }
        if mode & MOUNT_RDONLY == 0 && !created { backup_once(&path); }
        let mp = match mount_at_free_slot(path, mode & MOUNT_RDONLY == 0) { Ok(x) => x, Err(e) => return e };
        std::ptr::write_bytes(result, 0, 64);
        crate::hle::write_cstr(result, 16, &mp);
        *(result.add(28) as *mut u32) = if created { 1 } else { 0 };
        crate::info!("sceSaveDataMount3 '{name}' mode {mode:#x} blocks {blocks} resource {resource} -> {mp}{}", if created { " (created)" } else { "" });
        // (Loads only: when a title saves by itself varies.)
        if mode & MOUNT_RDONLY != 0 {
            crate::input::rec::mark("save-load");
        }
        0
    }
    fn sceSaveDataUmount2(mode: u32, mp: *const u8) -> i32 {
        if mp.is_null() { return ERR_PARAMETER; }
        let Some(i) = mount_point_index(mp) else { return ERR_NOT_FOUND };
        let dir = MOUNTS.lock()[i].as_ref().map(|m| m.dir.clone());
        if mode & !(UMOUNT_BACKUP | UMOUNT_BACKUP_FORCE | UMOUNT_INVALIDATE) != 0 {
            crate::warn!("sceSaveDataUmount2 {}: unknown mode bits {mode:#x} (unmounted as without them)", cstr(mp));
        }
        let Some(r) = unmount_slot(&mut MOUNTS.lock(), i, cstr(mp), mode & UMOUNT_INVALIDATE == 0) else { return ERR_NOT_FOUND };
        crate::debug!("sceSaveDataUmount2 {} mode {mode:#x}", cstr(mp));
        // BACKUP / BACKUP_FORCE: the save backed up as it is unmounted, an event at the end.
        if mode & (UMOUNT_BACKUP | UMOUNT_BACKUP_FORCE) != 0 {
            let r = dir.map_or(ERR_INTERNAL, |d| system_backup(&d));
            queue_event(EVENT_UMOUNT_BACKUP_END, r, 0, std::ptr::null(), std::ptr::null());
        }
        r
    }
    /// SaveDataBackup {i32 user, pad, title id* @8, dir name* @16, fingerprint* @24, reserved}:
    /// the save copied as the system's backup, an event at the end.
    fn sceSaveDataBackup(b: *const u8) -> i32 {
        if b.is_null() { return ERR_PARAMETER; }
        let user = *(::platform::guestspace::host(b as u64) as *const i32);
        let title = *(b.add(8) as *const u64) as *const u8;
        let dir = *(b.add(16) as *const u64) as *const u8;
        if dir.is_null() { return ERR_PARAMETER; }
        let name = cstr(dir).to_string();
        if !valid_dir_name(&name) { return ERR_PARAMETER; }
        let r = system_backup(&user_root(user, title).join(&name));
        crate::info!("sceSaveDataBackup '{name}': {r:#x}");
        queue_event(EVENT_BACKUP_END, r, user, title, dir);
        0
    }
    fn sceSaveDataGetEventResult(_param: *const u8, event: *mut u8) -> i32 {
        if event.is_null() { return ERR_PARAMETER; }
        let Some(e) = EVENTS.lock().pop_front() else { return ERR_NOT_FOUND };
        std::ptr::copy_nonoverlapping(e.as_ptr(), event, e.len());
        0
    }
    /// Mounting a PS4 title's save to transfer it to this one: there are no PS4 saves here, so
    /// there is none to find.
    fn sceSaveDataTransferringMount(m: *const u8, result: *mut u8) -> i32 {
        crate::debug!("sceSaveDataTransferringMount: no PS4 saves");
        ERR_NOT_FOUND
    }
    fn sceSaveDataCreateTransactionResource(size: u32) -> i32 {
        static NEXT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
    fn sceSaveDataDeleteTransactionResource(resource: i32) -> i32 { 0 }
    /// (mount point, {i32 resource, u32 prepare_mode, reserved}): starts a
    /// transaction; the mount point shows a writable staging copy.
    fn sceSaveDataPrepare(mp: *const u8, param: *const u8) -> i32 {
        if mp.is_null() || param.is_null() { return ERR_PARAMETER; }
        let Some(i) = mount_point_index(mp) else { return ERR_NOT_MOUNTED };
        let resource = *(::platform::guestspace::host(param as u64) as *const i32);
        let mode = *(param.add(4) as *const u32);
        let mut mounts = MOUNTS.lock();
        let Some(m) = mounts[i].as_mut() else { return ERR_NOT_MOUNTED };
        if m.staging.is_none() {
            backup_once(&m.dir);
            let staging = staging_path(&m.dir);
            let _ = std::fs::remove_dir_all(&staging);
            match copy_dir(&m.dir, &staging) {
                Ok(n) => crate::info!("sceSaveDataPrepare {} resource {resource} mode {mode:#x}: staging copy of '{}' ({n} files)", cstr(mp), dir_label(&m.dir)),
                Err(e) => {
                    crate::error!("sceSaveDataPrepare {}: staging copy of '{}' failed: {e}", cstr(mp), dir_label(&m.dir));
                    let _ = std::fs::remove_dir_all(&staging);
                    return ERR_INTERNAL;
                }
            }
            crate::hle::kernel::fs::mount(cstr(mp), vec![staging.clone()], true);
            m.staging = Some((staging, resource));
        }
        0
    }
    /// ({i32 resource, u32 commit_mode, reserved}): the staged writes of the
    /// mounts the resource prepared become the save data.
    fn sceSaveDataCommit(param: *const u8) -> i32 {
        if param.is_null() { return ERR_PARAMETER; }
        let resource = *(::platform::guestspace::host(param as u64) as *const i32);
        let mode = *(param.add(4) as *const u32);
        let mut mounts = MOUNTS.lock();
        let mut done = Vec::new();
        for (i, slot) in mounts.iter_mut().enumerate() {
            let Some(m) = slot.as_mut() else { continue };
            let Some((staging, r)) = m.staging.clone() else { continue };
            if r != resource { continue; }
            // (A write into it failed: not published; it stays open, and its unmount drops it.)
            if FAILED_STAGING.lock().contains(&staging) {
                crate::warn!("sceSaveDataCommit: '{}': one of its writes failed: not committed, the old save stays", dir_label(&m.dir));
                return ERR_INTERNAL;
            }
            if let Err(e) = commit_dir(&staging, &m.dir) {
                crate::error!("sceSaveDataCommit: '{}': {e}", dir_label(&m.dir));
                return ERR_INTERNAL;
            }
            m.staging = None;
            crate::hle::kernel::fs::mount(&format!("/savedata{i}"), vec![m.dir.clone()], m.writable);
            done.push(dir_label(&m.dir));
        }
        if done.is_empty() {
            crate::warn!("sceSaveDataCommit resource {resource} mode {mode:#x}: no prepared save directory");
        } else {
            crate::info!("sceSaveDataCommit resource {resource} mode {mode:#x}: committed {done:?}");
        }
        0
    }
    /// (mount point, {u64 blocks, u64 free_blocks, reserved[32]})
    fn sceSaveDataGetMountInfo(mp: *const u8, info: *mut u64) -> i32 {
        if mp.is_null() || info.is_null() { return ERR_PARAMETER; }
        let Some(dir) = mounted_dir(mp) else { return ERR_NOT_MOUNTED };
        let b = read_blocks(&dir);
        std::ptr::write_bytes(::platform::guestspace::host(info as u64) as *mut u8, 0, 48);
        *info = b;
        *info.add(1) = b;
        0
    }

    fn sceSaveDataSetSaveDataMemory(user: i32, buf: *const u8, size: u64, offset: i64) -> i32 {
        memory_write(user, 0, &[(buf, size, offset)])
    }
}

fixed! {
    sceSaveDataInitialize => 0,
    sceSaveDataInitialize3 => 0,
    sceSaveDataTerminate => 0,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceSaveData", [
        sceSaveDataMount, sceSaveDataUmount, sceSaveDataDirNameSearch, sceSaveDataSetParam, sceSaveDataGetParam, sceSaveDataSaveIcon, sceSaveDataSaveIconByPath, sceSaveDataBackup, sceSaveDataGetEventResult,
        sceSaveDataDelete, sceSaveDataSetupSaveDataMemory, sceSaveDataGetSaveDataMemory, sceSaveDataSetSaveDataMemory,
        sceSaveDataInitialize, sceSaveDataInitialize3, sceSaveDataTerminate, sceSaveDataMount3, sceSaveDataUmount2,
        sceSaveDataCreateTransactionResource, sceSaveDataDeleteTransactionResource, sceSaveDataPrepare, sceSaveDataCommit,
        sceSaveDataGetMountInfo, sceSaveDataSetupSaveDataMemory2, sceSaveDataGetSaveDataMemory2,
        sceSaveDataSetSaveDataMemory2, sceSaveDataSyncSaveDataMemory, sceSaveDataTransferringMount,
        sceSaveDataConvert, sceSaveDataGetConvertProgress,
    ]);
    reg!(r, "libSceSaveDataDialog", [
        sceSaveDataDialogInitialize, sceSaveDataDialogTerminate, sceSaveDataDialogOpen, sceSaveDataDialogClose,
        sceSaveDataDialogGetStatus, sceSaveDataDialogUpdateStatus, sceSaveDataDialogGetResult,
        sceSaveDataDialogIsReadyToDisplay, sceSaveDataDialogProgressBarSetValue, sceSaveDataDialogProgressBarInc,
    ]);
}

// ---------------------------------------------------------------------------
// Save-data dialog (system UI). No overlay is drawn yet: each dialog is
// logged and answered. Dialogs with buttons finish after one status update
// (titles expect to observe RUNNING first); progress dialogs stay open until
// the title closes them. Delete-type prompts are declined so no save is
// removed without the user's decision.

const DLG_NONE: i32 = 0;
const DLG_INITIALIZED: i32 = 1;
const DLG_RUNNING: i32 = 2;
const DLG_FINISHED: i32 = 3;

const MODE_USER_MSG: i32 = 2;
const MODE_SYSTEM_MSG: i32 = 3;
const MODE_ERROR_CODE: i32 = 4;
const MODE_PROGRESS_BAR: i32 = 5;
const DISP_DELETE: i32 = 3;
const SYSMSG_PROGRESS: i32 = 5;
const USER_BUTTONS_NONE: i32 = 2;

const BUTTON_OK_YES: i32 = 1;
const BUTTON_NO: i32 = 2;
const RESULT_OK: i32 = 0;
const RESULT_CANCELED: i32 = 1;
const ERR_DIALOG_NOT_FINISHED: i32 = 0x80B8_0006u32 as i32;

struct Dialog {
    status: i32,
    polled: bool,
    holds: bool,
    mode: i32,
    result: i32,
    button: i32,
    user_data: u64,
    dir_name: String,
    /// The saves' folder of a list (the chosen save's parameters are read from it).
    root: Option<PathBuf>,
}

static DIALOG: Mutex<Dialog> =
    Mutex::new(Dialog { status: DLG_NONE, polled: false, holds: false, mode: 0, result: 0, button: 0, user_data: 0, dir_name: String::new(), root: None });

/// Whether the save-data dialog is on screen (common dialog in use).
pub fn dialog_running() -> bool {
    DIALOG.lock().status == DLG_RUNNING
}

// ---------------------------------------------------------------------------
// The save list (the dialog's list mode). The title's Load Game asks the system to show its
// saves and returns the one the player picks; until 2026-11-24 the first was taken without
// asking, so a player's other characters could not be loaded (issue #13). The port draws the
// list over the game (`crate::textbox`, as the text entry's box) and takes the pad and the keys
// while it is open: up and down choose, A (Cross) or Enter loads, B (Circle) or Escape goes
// back. A list of one is taken without asking, as before.

const MODE_LIST: i32 = 1;
const DISP_LOAD: i32 = 2;
/// SceSaveDataDialogFocusPos: the list's end, the newest and oldest save, a named one.
const FOCUS_LIST_TAIL: u32 = 1;
const FOCUS_DATA_TAIL: u32 = 3;
const FOCUS_LATEST: u32 = 4;
const FOCUS_OLDEST: u32 = 5;
const FOCUS_DIRNAME: u32 = 6;
/// Rows the list shows at once.
const LIST_ROWS: usize = 6;
const LIST_REPEAT_FIRST: std::time::Duration = std::time::Duration::from_millis(400);
const LIST_REPEAT_NEXT: std::time::Duration = std::time::Duration::from_millis(120);

struct ListItem {
    dir: String,
    title: String,
    sub: String,
    detail: String,
    mtime: i64,
}

struct SaveList {
    items: Vec<ListItem>,
    sel: usize,
    /// The first row in view.
    top: usize,
    /// A held direction (-1 up, 1 down) and when it repeats.
    repeat: Option<(i32, std::time::Instant)>,
    /// When it opened (`list_click`: the second click of a double-click on Load Game is no choice).
    opened: std::time::Instant,
}

/// When the game's window last became active (`note_activation`): the click that brings the
/// window back is no choice in the list either.
static ACTIVATED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
/// Clicks this soon after the list opens or the window becomes active are not taken.
const LIST_CLICK_GRACE: std::time::Duration = std::time::Duration::from_millis(500);
/// The wheel's turn short of a notch (touchpads scroll in small steps), carried to the next.
static WHEEL_REST: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// The game's window became active (`gpu::window`'s WM_ACTIVATE).
pub fn note_activation() {
    *ACTIVATED.lock() = Some(std::time::Instant::now());
}

static LIST: Mutex<Option<SaveList>> = Mutex::new(None);
/// Changes to the list's view (the box is drawn again when they change).
static LIST_EDITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A save's parameters (`sce_sys/param.bin`).
fn read_param(dir: &Path) -> Option<SaveParam> {
    let b = std::fs::read(dir.join("sce_sys").join("param.bin")).ok()?;
    if b.len() != std::mem::size_of::<SaveParam>() {
        return None;
    }
    let mut p: SaveParam = unsafe { std::mem::zeroed() };
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), &mut p as *mut _ as *mut u8, b.len()) };
    Some(p)
}

/// A NUL-terminated UTF-8 field as text.
fn field_text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).trim().to_string()
}

/// A save's time (seconds since 1970, UTC) as the local date and time.
use crate::platform::time::local_time;

/// The list's first selection: the title's focus (`FOCUS_*`; `named` its directory name for a
/// named one), else the first save.
fn list_focus(items: &[ListItem], focus: u32, named: &str) -> usize {
    let last = items.len().saturating_sub(1);
    match focus {
        FOCUS_LIST_TAIL | FOCUS_DATA_TAIL => last,
        FOCUS_LATEST => items.iter().enumerate().max_by_key(|(_, it)| it.mtime).map_or(0, |(i, _)| i),
        FOCUS_OLDEST => items.iter().enumerate().min_by_key(|(_, it)| it.mtime).map_or(0, |(i, _)| i),
        FOCUS_DIRNAME => items.iter().position(|it| it.dir == named).unwrap_or(0),
        _ => 0,
    }
}

/// Whether the save list is open (the pad and the keys are its alone).
pub fn list_active() -> bool {
    LIST.lock().is_some()
}

/// Moves the selection by `by` rows (wrapping at the ends) and keeps it in view.
fn list_move(l: &mut SaveList, by: i32) {
    let n = l.items.len();
    if n == 0 {
        return;
    }
    l.sel = (l.sel as i64 + by as i64).rem_euclid(n as i64) as usize;
    if l.sel < l.top {
        l.top = l.sel;
    }
    if l.sel >= l.top + LIST_ROWS {
        l.top = l.sel + 1 - LIST_ROWS;
    }
    LIST_EDITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Ends the list with the save at `chosen` loaded, or with none (the player went back).
fn list_finish(g: &mut Option<SaveList>, chosen: Option<usize>) {
    let Some(l) = g.take() else { return };
    let mut d = DIALOG.lock();
    match chosen.and_then(|i| l.items.get(i).map(|it| (i, it))) {
        Some((i, it)) => {
            crate::info!("save-data dialog: the player chose '{}' ({} of {})", it.dir, i + 1, l.items.len());
            d.dir_name = it.dir.clone();
            (d.result, d.button) = (RESULT_OK, BUTTON_OK_YES);
        }
        None => {
            crate::info!("save-data dialog: the player went back from the list of {}", l.items.len());
            d.dir_name.clear();
            (d.result, d.button) = (RESULT_CANCELED, BUTTON_NO);
        }
    }
    if d.status == DLG_RUNNING {
        d.status = DLG_FINISHED;
    }
    d.holds = false;
    LIST_EDITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    WHEEL_REST.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// The pad's buttons held (bit i: `input::PAD_BUTTONS[i]`) and its left stick (XInput's range,
/// y up), each poll: true while the list is open. The button that ends it is kept from the game
/// until it is released.
pub fn list_pad_input(phys: u32, lx: i16, ly: i16) -> bool {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static LAST: AtomicU32 = AtomicU32::new(0);
    const A: u32 = 1 << 0;
    const B: u32 = 1 << 1;
    const UP: u32 = 1 << 12;
    const DOWN: u32 = 1 << 13;
    const HALF: i16 = 16384;
    let _ = lx;
    let mut held = phys;
    if ly > HALF {
        held |= UP;
    }
    if ly < -HALF {
        held |= DOWN;
    }
    // (Every poll, so that a button held when the list opens is no press.)
    let was = LAST.swap(held, Relaxed);
    let mut g = LIST.lock();
    let Some(l) = g.as_mut() else { return false };
    let pressed = held & !was;
    if pressed & A != 0 {
        let sel = l.sel;
        list_finish(&mut g, Some(sel));
        crate::input::swallow_pad(A);
        return true;
    }
    if pressed & B != 0 {
        list_finish(&mut g, None);
        crate::input::swallow_pad(B);
        return true;
    }
    let dir = if held & UP != 0 {
        -1
    } else if held & DOWN != 0 {
        1
    } else {
        0
    };
    let now = std::time::Instant::now();
    if dir == 0 {
        l.repeat = None;
    } else if pressed & (UP | DOWN) != 0 || l.repeat.is_none_or(|(d, _)| d != dir) {
        list_move(l, dir);
        l.repeat = Some((dir, now + LIST_REPEAT_FIRST));
    } else if l.repeat.is_some_and(|(_, next)| now >= next) {
        list_move(l, dir);
        l.repeat = Some((dir, now + LIST_REPEAT_NEXT));
    }
    true
}

/// A key pressed while the list is open (true: the list's): Up and Down (W, S) choose, Page Up
/// and Page Down move a view, Enter (Space, E) loads, Escape (Backspace) goes back.
pub fn list_key_down(vk: u8, repeat: bool) -> bool {
    let mut g = LIST.lock();
    let Some(l) = g.as_mut() else { return false };
    match vk {
        0x26 | 0x57 => list_move(l, -1),
        0x28 | 0x53 => list_move(l, 1),
        0x21 => list_move(l, -(LIST_ROWS as i32).min(l.sel as i32).max(1)),
        0x22 => list_move(l, (LIST_ROWS as i32).min((l.items.len() - 1 - l.sel) as i32).max(1)),
        0x0D | 0x20 | 0x45 if !repeat => {
            let sel = l.sel;
            list_finish(&mut g, Some(sel));
        }
        0x1B | 0x08 if !repeat => list_finish(&mut g, None),
        _ => {}
    }
    true
}

/// The mouse over the list: a left click loads the selected save, a right click goes back; not
/// a click that came just as the list opened or the window became active (`LIST_CLICK_GRACE`).
pub fn list_click(left: bool) {
    let recent = |t: Option<std::time::Instant>| t.is_some_and(|t| t.elapsed() < LIST_CLICK_GRACE);
    let mut g = LIST.lock();
    let Some(l) = g.as_ref() else { return };
    if recent(Some(l.opened)) || recent(*ACTIVATED.lock()) {
        return;
    }
    let sel = l.sel;
    list_finish(&mut g, left.then_some(sel));
}

/// The mouse wheel over the list: `delta` in WM_MOUSEWHEEL's units (120 a notch, up positive),
/// the rest short of a notch carried.
pub fn list_wheel(delta: i32) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(l) = LIST.lock().as_mut() {
        let total = WHEEL_REST.load(Relaxed) + delta;
        let notches = total / 120;
        WHEEL_REST.store(total - notches * 120, Relaxed);
        if notches != 0 {
            list_move(l, -notches.signum() * notches.abs().min(LIST_ROWS as i32));
        }
    }
}

/// The list's buttons and keys, named as the prompts show them.
fn list_hint() -> String {
    // (PlayStation buttons, as the game itself shows.)
    let pad = "Up/Down Choose    Cross Load    Circle Back";
    format!("{pad}\nUp/Down or wheel Choose    Enter or left click Load    Esc or right click Back")
}

/// What the list's box shows now and a generation that changes with it (None: no list).
pub fn overlay() -> Option<(u64, crate::textbox::Content)> {
    let g = LIST.lock();
    let l = g.as_ref()?;
    let rows = l
        .items
        .iter()
        .skip(l.top)
        .take(LIST_ROWS)
        .map(|it| {
            let head = match (it.title.is_empty(), it.sub.is_empty()) {
                (false, false) => format!("{}  \u{2014}  {}", it.title, it.sub),
                (false, true) => it.title.clone(),
                (true, false) => it.sub.clone(),
                (true, true) => it.dir.clone(),
            };
            let detail = it.detail.lines().map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("  \u{00B7}  ");
            (head, local_time(it.mtime), detail)
        })
        .collect();
    let content = crate::textbox::Content {
        title: "Load Game".into(),
        text: String::new(),
        placeholder: String::new(),
        max_len: 0,
        caret: false,
        hint: list_hint(),
        keys: None,
        list: Some(crate::textbox::List {
            rows,
            selected: l.sel - l.top,
            above: l.top > 0,
            below: l.top + LIST_ROWS < l.items.len(),
            position: format!("{} / {}", l.sel + 1, l.items.len()),
        }),
    };
    // (Apart from the text entry's generations; bit 0 the PlayStation hint, as when prompt sets
    // changed it.)
    let set = 1u64;
    Some((1 << 63 | LIST_EDITS.load(std::sync::atomic::Ordering::Relaxed) << 2 | set, content))
}

sysv! {
    fn sceSaveDataDialogInitialize() -> i32 {
        let mut d = DIALOG.lock();
        d.status = DLG_INITIALIZED;
        d.polled = false;
        0
    }
    fn sceSaveDataDialogTerminate() -> i32 {
        LIST.lock().take();
        DIALOG.lock().status = DLG_NONE;
        0
    }
    /// SceSaveDataDialogParam: base[48], i32 size @48, i32 mode @52,
    /// i32 dispType @56, anim* @64, items* @72, userMsg* @80, sysMsg* @88,
    /// errorCode* @96, progBar* @104, userData @112.
    fn sceSaveDataDialogOpen(p: *const u8) -> i32 {
        if p.is_null() { return ERR_PARAMETER; }
        let mode = *(p.add(52) as *const i32);
        let disp = *(p.add(56) as *const i32);
        let items = *(p.add(72) as *const u64) as *const u8;
        let user_msg = *(p.add(80) as *const u64) as *const u8;
        let sys_msg = *(p.add(88) as *const u64) as *const u8;
        let prog = *(p.add(104) as *const u64) as *const u8;
        let user_data = *(p.add(112) as *const u64);
        let mut desc = format!("mode {mode} type {disp}");
        let mut has_buttons = true;
        if mode == MODE_USER_MSG && !user_msg.is_null() {
            let buttons = *(::platform::guestspace::host(user_msg as u64) as *const i32);
            let msg = *(user_msg.add(8) as *const u64) as *const u8;
            desc.push_str(&format!(" user message (buttons {buttons}) {:?}", if msg.is_null() { "" } else { cstr(msg) }));
            has_buttons = buttons != USER_BUTTONS_NONE;
        }
        if mode == MODE_SYSTEM_MSG && !sys_msg.is_null() {
            let t = *(::platform::guestspace::host(sys_msg as u64) as *const i32);
            desc.push_str(&format!(" system message {t}"));
            has_buttons = t != SYSMSG_PROGRESS;
        }
        if mode == MODE_ERROR_CODE {
            let err = *(p.add(96) as *const u64) as *const i32;
            if !err.is_null() {
                desc.push_str(&format!(" error {:#x}", *err as u32));
            }
        }
        if mode == MODE_PROGRESS_BAR {
            if !prog.is_null() {
                let msg = *(prog.add(8) as *const u64) as *const u8;
                if !msg.is_null() {
                    desc.push_str(&format!(" progress {:?}", cstr(msg)));
                }
            }
            has_buttons = false;
        }
        // SceSaveDataDialogItems: userId @0, titleId* @8, dirName* @16 (32 bytes each),
        // dirNameNum @24, newItem* @32, focusPos @40, focusPosDirName* @48 (public sources).
        let mut dir_name = String::new();
        let mut list = None;
        let mut root = None;
        if !items.is_null() {
            let names = *(items.add(16) as *const u64) as *const u8;
            let n = *(items.add(24) as *const u32);
            if !names.is_null() && n > 0 { dir_name = cstr(names).to_string(); }
            if mode == MODE_LIST && disp == DISP_LOAD && !names.is_null() && n >= 2 {
                let r = user_root(*(items as *const i32), *(items.add(8) as *const u64) as *const u8);
                let entries: Vec<ListItem> = (0..n.min(256) as usize)
                    .map(|i| {
                        let dir = cstr(names.add(i * 32)).to_string();
                        let p = read_param(&r.join(&dir));
                        let text = |f: fn(&SaveParam) -> &[u8]| p.as_ref().map(|p| field_text(f(p))).unwrap_or_default();
                        ListItem { title: text(|p| &p.title), sub: text(|p| &p.sub_title), detail: text(|p| &p.detail), mtime: p.as_ref().map_or(0, |p| p.mtime), dir }
                    })
                    .collect();
                let focus = *(items.add(40) as *const u32);
                // (The named focus's name only when the focus is by name: the field is not
                // meant to be read otherwise.)
                let named_p = *(items.add(48) as *const u64) as *const u8;
                let named = if focus != FOCUS_DIRNAME || named_p.is_null() || !crate::gpu::cp::guest_readable(named_p as u64, 32) { String::new() } else { cstr(named_p).to_string() };
                let sel = list_focus(&entries, focus, &named);
                desc.push_str(&format!(" list of {} (focus {focus})", entries.len()));
                list = Some(SaveList { items: entries, sel, top: (sel + 1).saturating_sub(LIST_ROWS), repeat: None, opened: std::time::Instant::now() });
                root = Some(r);
            }
        }
        let decline = disp == DISP_DELETE;
        let outcome = if list.is_some() {
            "shown for the player to choose"
        } else if !has_buttons {
            "shown until closed"
        } else if decline {
            "declined (delete prompts are not confirmed automatically)"
        } else {
            "accepted"
        };
        let dir_desc = if dir_name.is_empty() || list.is_some() { String::new() } else { format!(" dir '{dir_name}'") };
        crate::info!("save-data dialog: {desc}{dir_desc} -> {outcome}");
        {
            let mut d = DIALOG.lock();
            d.status = DLG_RUNNING;
            d.polled = false;
            d.holds = !has_buttons || list.is_some();
            d.mode = mode;
            d.user_data = user_data;
            d.dir_name = if list.is_some() { String::new() } else { dir_name };
            d.root = root;
            (d.result, d.button) = if decline { (RESULT_CANCELED, BUTTON_NO) } else { (RESULT_OK, BUTTON_OK_YES) };
        }
        // (After the dialog is running: the list's end finishes it. `LIST` is taken before
        // `DIALOG` where both are held.)
        if list.is_some() {
            *LIST.lock() = list;
            LIST_EDITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        0
    }
    fn sceSaveDataDialogClose(param: *const u8) -> i32 {
        // (A list the title closes itself ends as one the player went back from: no save chosen.)
        let closed_list = LIST.lock().take().is_some();
        if closed_list {
            crate::info!("save-data dialog: the title closed the save list");
            LIST_EDITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut d = DIALOG.lock();
        if closed_list {
            d.dir_name.clear();
            (d.result, d.button) = (RESULT_CANCELED, BUTTON_NO);
            d.holds = false;
        }
        if d.status == DLG_RUNNING { d.status = DLG_FINISHED; }
        0
    }
    fn sceSaveDataDialogGetStatus() -> i32 { DIALOG.lock().status }
    fn sceSaveDataDialogUpdateStatus() -> i32 {
        let mut d = DIALOG.lock();
        if d.status == DLG_RUNNING && !d.holds {
            if d.polled { d.status = DLG_FINISHED; }
            d.polled = true;
        }
        d.status
    }
    /// SceSaveDataDialogResult: i32 mode, i32 result, i32 buttonId, pad,
    /// dirName* @16, param* @24, userData @32.
    fn sceSaveDataDialogGetResult(r: *mut u8) -> i32 {
        if r.is_null() { return ERR_PARAMETER; }
        let d = DIALOG.lock();
        if d.status != DLG_FINISHED { return ERR_DIALOG_NOT_FINISHED; }
        *(::platform::guestspace::host(r as u64) as *mut i32) = d.mode;
        *(r.add(4) as *mut i32) = d.result;
        *(r.add(8) as *mut i32) = d.button;
        let dn = *(r.add(16) as *const u64) as *mut u8;
        if !dn.is_null() && !d.dir_name.is_empty() { crate::hle::write_cstr(dn, 32, &d.dir_name); }
        // The chosen save's parameters (a list's).
        let pp = *(r.add(24) as *const u64) as *mut SaveParam;
        if let (false, Some(root), false) = (pp.is_null(), d.root.as_ref(), d.dir_name.is_empty()) {
            if let Some(p) = read_param(&root.join(&d.dir_name)) { std::ptr::write_unaligned(pp, p); }
        }
        *(r.add(32) as *mut u64) = d.user_data;
        0
    }
    fn sceSaveDataDialogIsReadyToDisplay() -> i32 { 1 }
    fn sceSaveDataDialogProgressBarSetValue(target: i32, rate: u32) -> i32 { 0 }
    fn sceSaveDataDialogProgressBarInc(target: i32, delta: u32) -> i32 { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(root: &Path) -> Vec<(String, String)> {
        let mut v = Vec::new();
        for e in std::fs::read_dir(root).unwrap().flatten() {
            if e.path().is_dir() {
                for (n, c) in tree(&e.path()) {
                    v.push((format!("{}/{n}", e.file_name().to_string_lossy()), c));
                }
            } else {
                v.push((e.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(e.path()).unwrap()));
            }
        }
        v.sort();
        v
    }

    /// A write that takes part of what it is given is continued where it stopped; one that
    /// takes nothing fails with the count written.
    #[test]
    fn save_data_memory_short_writes_continue() {
        let mut file = vec![0u8; 16];
        let data: Vec<u8> = (1..=10).collect();
        // (At most 3 bytes a write.)
        let n = write_fully(&data, 4, |b, at| {
            let k = b.len().min(3);
            file[at as usize..at as usize + k].copy_from_slice(&b[..k]);
            Ok(k)
        })
        .unwrap();
        assert_eq!(n, 10);
        assert_eq!(&file[4..14], &data[..]);
        let mut calls = 0;
        let e = write_fully(&data, 0, |b, _| {
            calls += 1;
            Ok(if calls == 1 { b.len().min(4) } else { 0 })
        })
        .unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::WriteZero);
        assert!(e.to_string().contains("0x4 of 0xa"), "{e}");
    }

    /// Set2's descriptors: a descriptor with a count of 0 is one (Astro Bot), a count without
    /// descriptors or over 5 a parameter error, neither nothing at all.
    #[test]
    fn save_data_memory_set2_counts() {
        assert_eq!(set2_count(true, 0), Ok(1));
        assert_eq!(set2_count(true, 3), Ok(3));
        assert_eq!(set2_count(true, 5), Ok(5));
        assert!(set2_count(true, 6).is_err());
        assert_eq!(set2_count(false, 0), Ok(0));
        assert!(set2_count(false, 2).is_err());
    }

    /// Setup creates the slot's file at its size and keeps what is there; a larger setup grows it.
    #[test]
    fn save_data_memory_setup_keeps_contents() {
        let base = std::env::temp_dir().join(format!("dsport-sdmemory-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let f = base.join("1").join("sdmemory").join("memory2.dat");
        assert_eq!(memory_file_setup(&f, 0x100).unwrap(), 0);
        assert_eq!(std::fs::metadata(&f).unwrap().len(), 0x100);
        let mut bytes = std::fs::read(&f).unwrap();
        bytes[0x10] = 0x5a;
        std::fs::write(&f, &bytes).unwrap();
        assert_eq!(memory_file_setup(&f, 0x80).unwrap(), 0x100);
        assert_eq!(memory_file_setup(&f, 0x200).unwrap(), 0x100);
        let after = std::fs::read(&f).unwrap();
        assert_eq!((after.len(), after[0x10]), (0x200, 0x5a));
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A range is refused unless it is within the slot; so is a descriptor without a buffer.
    #[test]
    fn save_data_memory_descriptor_ranges() {
        assert_eq!(descriptor_error(true, 0x10, 0xf0, 0x100), None);
        assert_eq!(descriptor_error(true, 0, 0x100, 0x100), None);
        assert!(descriptor_error(true, 0x11, 0xf0, 0x100).is_some(), "past the end");
        assert!(descriptor_error(true, 1, -1, 0x100).is_some(), "negative offset");
        assert!(descriptor_error(true, u64::MAX, 2, 0x100).is_some(), "overflow");
        assert!(descriptor_error(false, 0, 0, 0x100).is_some(), "no buffer");
    }

    /// Two descriptors, the second bad: nothing is written, the file keeps its size; two good
    /// ones are both written.
    #[test]
    fn save_data_memory_bad_second_descriptor_leaves_the_file_unchanged() {
        let base = std::env::temp_dir().join(format!("dsport-sdmemory-range-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let f = base.join("memory.dat");
        memory_file_setup(&f, 0x100).unwrap();
        let direct = |_: &[u8], w: &mut dyn FnMut() -> std::io::Result<usize>| w();
        let (a, b) = ([0xaau8; 0x10], [0xbbu8; 0x20]);
        let (a, b) = ((a.as_ptr(), 0x10u64), (b.as_ptr(), 0x20u64));
        // (Past the end, a negative offset, no buffer, and a size no buffer could have: refused
        // from the raw values, never taken as a slice.)
        for bad in [(b.0, b.1, 0xf0), (b.0, b.1, -4), (std::ptr::null(), 0, 0x40), (b.0, 1u64 << 63, 0)] {
            match unsafe { memory_write_all(&f, &[(a.0, a.1, 0), bad], direct) } {
                Err(MemoryWriteError::Refused(1, _)) => {}
                r => panic!("{bad:?}: {r:?}"),
            }
            assert_eq!(std::fs::read(&f).unwrap(), vec![0u8; 0x100], "{bad:?}: unchanged");
        }
        unsafe { memory_write_all(&f, &[(a.0, a.1, 0), (b.0, b.1, 0xe0)], direct) }.unwrap();
        let after = std::fs::read(&f).unwrap();
        assert_eq!((after.len(), after[0], after[0x10], after[0xe0], after[0xff]), (0x100, 0xaa, 0, 0xbb, 0xbb));
        assert!(matches!(unsafe { memory_write_all(&base.join("none.dat"), &[(a.0, a.1, 0)], direct) }, Err(MemoryWriteError::NotOpened(_))));
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A read with no buffer, a negative offset or an overflowing range is refused and the buffer
    /// left alone; one past the slot's end reads what is there and zeros after it (older, shorter
    /// slot files); a good one is read; the host write is announced before the buffer is written.
    #[test]
    fn save_data_memory_read_ranges() {
        use crate::platform::files::FileExt;
        let base = std::env::temp_dir().join(format!("dsport-sdmemory-read-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let f = base.join("memory.dat");
        memory_file_setup(&f, 0x100).unwrap();
        let mut bytes = std::fs::read(&f).unwrap();
        bytes[0xf0..].fill(0x5a);
        std::fs::write(&f, &bytes).unwrap();
        let mut buf = [0xeeu8; 0x20];
        let read = |off: u64| move |out: &mut [u8], file: &std::fs::File| file.seek_read(out, off);
        for (size, offset) in [(0x10u64, -1i64), (1u64 << 63, 0), (0x10, i64::MAX)] {
            let r = unsafe { memory_read_from(&f, buf.as_mut_ptr(), size, offset, || (), read(offset.max(0) as u64)) };
            assert!(matches!(r, Err(MemoryWriteError::Refused(0, _))), "{size:#x} at {offset:#x}: {r:?}");
            assert_eq!(buf, [0xee; 0x20], "untouched");
        }
        assert!(read_refused(0, 0x10, 0).is_some(), "no buffer");
        assert!(read_refused(0x1000, 0x10, i64::MAX - 0x10).is_none() && read_refused(0x1000, 0x11, i64::MAX - 0x10).is_some(), "an end past i64::MAX");
        unsafe { memory_read_from(&f, buf.as_mut_ptr(), 0x10, 0xf0, || (), read(0xf0)) }.unwrap();
        assert_eq!((&buf[..0x10], &buf[0x10..]), (&[0x5a; 0x10][..], &[0xee; 0x10][..]));
        // Past the end (a slot set up shorter): what is there, then zeros; announced first.
        let announced = std::cell::Cell::new(false);
        let filled_after = |out: &mut [u8], file: &std::fs::File| {
            assert!(announced.get() && out.iter().all(|&b| b == 0), "announced before the buffer was written");
            file.seek_read(out, 0xf0)
        };
        unsafe { memory_read_from(&f, buf.as_mut_ptr(), 0x20, 0xf0, || announced.set(true), filled_after) }.unwrap();
        assert_eq!((&buf[..0x10], &buf[0x10..]), (&[0x5a; 0x10][..], &[0; 0x10][..]));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn directory_names() {
        for ok in ["GriffinSave.6", "SAVE-01_a", "user@slot", "EnhancedInputUserSettings"] {
            assert!(valid_dir_name(ok), "{ok}");
        }
        // (This port's own folders start with '.', and a name is a single path component.)
        for bad in ["", ".", "..", ".staging", "a/b", "a b", "0123456789012345678901234567890123"] {
            assert!(!valid_dir_name(bad), "{bad}");
        }
    }

    #[test]
    fn saved_parameters_read_back() {
        let mut p: SaveParam = unsafe { std::mem::zeroed() };
        p.title[..4].copy_from_slice(b"Slot");
        p.user_param = 7;
        p.mtime = 1_700_000_000;
        // The structure's size and where the time lies in it are the title's: it passes 0x530.
        let all = param_bytes(&p, 0).unwrap();
        assert_eq!((all.len(), &all[0x508..0x510]), (0x530, &1_700_000_000i64.to_le_bytes()[..]));
        assert_eq!(param_bytes(&p, 1).unwrap(), b"Slot\0");
        assert_eq!(param_bytes(&p, 2).unwrap(), b"\0");
        assert_eq!(param_bytes(&p, 4).unwrap(), 7u32.to_le_bytes());
        assert_eq!(param_bytes(&p, 5).unwrap(), p.mtime.to_le_bytes());
        assert!(param_bytes(&p, 6).is_none());
    }
    #[test]
    fn commit_and_recovery() {
        let base = std::env::temp_dir().join(format!("dsport-savedata-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("SAVE0");
        std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
        std::fs::write(dir.join("USR-DATA"), "old").unwrap();
        std::fs::write(dir.join("sce_sys").join("param.bin"), "p").unwrap();

        // Prepare + write + commit.
        let staging = staging_path(&dir);
        assert_eq!(copy_dir(&dir, &staging).unwrap(), 2);
        std::fs::write(staging.join("USR-DATA"), "new").unwrap();
        commit_dir(&staging, &dir).unwrap();
        assert_eq!(tree(&dir), vec![("USR-DATA".into(), "new".into()), ("sce_sys/param.bin".into(), "p".into())]);
        assert!(!staging.exists() && !old_path(&dir).exists());

        // Crash between the renames: the staged copy wins.
        copy_dir(&dir, &staging).unwrap();
        std::fs::write(staging.join("USR-DATA"), "newer").unwrap();
        std::fs::rename(&dir, old_path(&dir)).unwrap();
        recover(&dir);
        assert_eq!(std::fs::read_to_string(dir.join("USR-DATA")).unwrap(), "newer");
        assert!(!staging.exists() && !old_path(&dir).exists());

        // Prepared but never committed: discarded.
        copy_dir(&dir, &staging).unwrap();
        std::fs::write(staging.join("USR-DATA"), "lost").unwrap();
        recover(&dir);
        assert_eq!(std::fs::read_to_string(dir.join("USR-DATA")).unwrap(), "newer");
        assert!(!staging.exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A prepared transaction lands when its mount is unmounted without INVALIDATE and not with it.
    #[test]
    fn unmount_publishes_a_prepared_transaction_unless_invalidated() {
        let base = std::env::temp_dir().join(format!("dsport-savedata-umount-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("save");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("progress"), "old").unwrap();
        for (publish, want) in [(true, "new"), (false, "new")] {
            let staging = staging_path(&dir);
            copy_dir(&dir, &staging).unwrap();
            std::fs::write(staging.join("progress"), if publish { "new" } else { "dropped" }).unwrap();
            let mut mounts: [Option<Mounted>; 16] = Default::default();
            mounts[3] = Some(Mounted { dir: dir.clone(), writable: false, staging: Some((staging.clone(), 5)) });
            assert_eq!(unmount_slot(&mut mounts, 3, "/savedata3", publish), Some(0));
            assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), want, "publish {publish}");
            assert!(!staging.exists() && mounts[3].is_none());
        }
        // One of its writes failed: the old save stays.
        let staging = staging_path(&dir);
        copy_dir(&dir, &staging).unwrap();
        std::fs::write(staging.join("progress"), "half").unwrap();
        FAILED_STAGING.lock().push(staging.clone());
        let mut mounts: [Option<Mounted>; 16] = Default::default();
        mounts[2] = Some(Mounted { dir: dir.clone(), writable: false, staging: Some((staging.clone(), 6)) });
        assert_eq!(unmount_slot(&mut mounts, 2, "/savedata2", true), Some(0));
        assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "new");
        assert!(!staging.exists() && FAILED_STAGING.lock().is_empty());
        // Without a transaction an unmount changes nothing.
        let mut mounts: [Option<Mounted>; 16] = Default::default();
        mounts[0] = Some(Mounted { dir: dir.clone(), writable: true, staging: None });
        assert_eq!(unmount_slot(&mut mounts, 0, "/savedata0", true), Some(0));
        assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "new");
        assert_eq!(unmount_slot(&mut mounts, 0, "/savedata0", true), None, "nothing mounted there any more");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Publishing at the unmount fails (the save's directory, its parent and the staging side not
    /// writable: no rename, no copy of the old save, no copy over it): the title
    /// gets ERR_INTERNAL, the old save is intact and whole, and nothing of the staging copy stays to
    /// land later; the next mount's `recover` changes nothing. Then a commit by copying that a crash
    /// stopped part way (the marker left): `recover` copies the old save back.
    #[cfg(unix)]
    #[test]
    fn a_failed_publish_returns_an_error_and_keeps_the_old_save() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("dsport-savedata-failpub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let parent = base.join("root");
        let dir = parent.join("save");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("progress"), "old").unwrap();
        std::fs::write(dir.join("extra"), "kept").unwrap();
        let staging = staging_path(&dir);
        copy_dir(&dir, &staging).unwrap();
        std::fs::write(staging.join("progress"), "new").unwrap();
        let mode = |p: &Path, m: u32| std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        for f in ["progress", "extra"] {
            mode(&dir.join(f), 0o444);
        }
        mode(&dir, 0o555);
        let side = staging.parent().unwrap().to_path_buf();
        mode(&side, 0o555);
        mode(&parent, 0o555);
        // (Root writes regardless of the bits: then there is nothing to test.)
        let probe = std::fs::write(parent.join("probe"), b"");
        if probe.is_ok() {
            let _ = std::fs::remove_file(parent.join("probe"));
        } else {
            let mut mounts: [Option<Mounted>; 16] = Default::default();
            mounts[4] = Some(Mounted { dir: dir.clone(), writable: false, staging: Some((staging.clone(), 7)) });
            assert_eq!(unmount_slot(&mut mounts, 4, "/savedata4", true), Some(ERR_INTERNAL));
            assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "old");
            assert_eq!(std::fs::read_to_string(dir.join("extra")).unwrap(), "kept");
            mode(&parent, 0o755);
            mode(&side, 0o755);
            assert!(!old_path(&dir).exists() && !copying_path(&dir).exists());
            // (The staging copy lies beside the save: its removal needed the parent writable;
            // gone or not, the next mount's recover removes it and keeps the old save.)
            recover(&dir);
            assert!(!staging.exists());
            assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "old");
        }
        mode(&parent, 0o755);
        mode(&side, 0o755);
        mode(&dir, 0o755);
        for f in ["progress", "extra"] {
            mode(&dir.join(f), 0o644);
        }
        // A commit by copying stopped after part of the copy (a file the staging copy added
        // already there): the marker and the old copy left. recover copies the old save back
        // exactly: the added file goes.
        copy_dir(&dir, &old_path(&dir)).unwrap();
        std::fs::write(copying_path(&dir), b"").unwrap();
        std::fs::write(dir.join("progress"), "half").unwrap();
        std::fs::write(dir.join("added"), "new file").unwrap();
        recover(&dir);
        assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "old");
        assert!(!dir.join("added").exists(), "a file the interrupted copy added is gone");
        assert!(!copying_path(&dir).exists() && !old_path(&dir).exists());
        // The same state met by a new commit instead of a mount: the old save goes back before
        // anything (it is the only whole one), then the new staging copy lands whole.
        copy_dir(&dir, &old_path(&dir)).unwrap();
        std::fs::write(copying_path(&dir), b"").unwrap();
        std::fs::write(dir.join("progress"), "half").unwrap();
        std::fs::write(dir.join("added"), "new file").unwrap();
        let staging = staging_path(&dir);
        let _ = std::fs::remove_dir_all(&staging);
        copy_dir(old_path(&dir).as_path(), &staging).unwrap();
        std::fs::write(staging.join("progress"), "next").unwrap();
        commit_dir(&staging, &dir).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "next");
        assert_eq!(std::fs::read_to_string(dir.join("extra")).unwrap(), "kept");
        assert!(!dir.join("added").exists());
        assert!(!copying_path(&dir).exists() && !old_path(&dir).exists() && !staging.exists());
        // A marker alone (its old copy already gone): the save is whole and stays, and the next
        // commit lands.
        std::fs::write(copying_path(&dir), b"").unwrap();
        copy_dir(&dir, &staging).unwrap();
        std::fs::write(staging.join("progress"), "after").unwrap();
        commit_dir(&staging, &dir).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("progress")).unwrap(), "after");
        assert_eq!(std::fs::read_to_string(dir.join("extra")).unwrap(), "kept");
        assert!(!copying_path(&dir).exists());
        // A source that isn't there: an error, and nothing in the target is touched.
        assert!(mirror_dir(&base.join("missing"), &dir).is_err());
        assert_eq!(std::fs::read_to_string(dir.join("extra")).unwrap(), "kept");
        // A mirror removes what the source lacks, in sub-folders too, and copies the rest.
        let (a, b) = (base.join("a"), base.join("b"));
        std::fs::create_dir_all(a.join("sub")).unwrap();
        std::fs::write(a.join("sub/x"), "1").unwrap();
        std::fs::create_dir_all(b.join("sub")).unwrap();
        std::fs::write(b.join("sub/y"), "2").unwrap();
        std::fs::write(b.join("z"), "3").unwrap();
        mirror_dir(&a, &b).unwrap();
        assert_eq!(std::fs::read_to_string(b.join("sub/x")).unwrap(), "1");
        assert!(!b.join("sub/y").exists() && !b.join("z").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A save directory is copied once a session, before its first change,
    /// and only the newest BACKUPS copies stay.
    #[test]
    fn backups_once_a_session() {
        let base = std::env::temp_dir().join(format!("dsport-savebackup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        ROOT.set(base.join("saves")).ok();
        let root = ROOT.get().unwrap().clone();
        let dir = root.join("1").join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        std::fs::create_dir_all(dir.join("sce_sys")).unwrap();
        std::fs::write(dir.join("USR-DATA"), "before").unwrap();
        let backups = root.parent().unwrap().join("save-backups").join("1").join("PPSA01341").join("SAVEDATA0PlayerProfile0");
        for k in 0..BACKUPS + 2 {
            std::fs::create_dir_all(backups.join(format!("20000101-0000{k:02}"))).unwrap();
        }
        backup_once(&dir);
        std::fs::write(dir.join("USR-DATA"), "after").unwrap();
        backup_once(&dir);
        let mut kept: Vec<String> = std::fs::read_dir(&backups).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        kept.sort();
        assert_eq!(kept.len(), BACKUPS);
        assert_eq!(std::fs::read_to_string(backups.join(kept.last().unwrap()).join("USR-DATA")).unwrap(), "before");
        assert!(backups.join(kept.last().unwrap()).join("sce_sys").is_dir());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The save list's first selection and its moves (issue #13: Load Game's characters).
    #[test]
    fn save_list_focus_and_moves() {
        let item = |dir: &str, mtime: i64| ListItem { dir: dir.into(), title: String::new(), sub: String::new(), detail: String::new(), mtime };
        let items: Vec<ListItem> = (0..8).map(|i| item(&format!("SAVEDATA0PlayerProfile{i}"), [5, 9, 2, 7, 1, 3, 8, 6][i])).collect();
        assert_eq!(list_focus(&items, 0, ""), 0);
        assert_eq!(list_focus(&items, FOCUS_LIST_TAIL, ""), 7);
        assert_eq!(list_focus(&items, FOCUS_LATEST, ""), 1);
        assert_eq!(list_focus(&items, FOCUS_OLDEST, ""), 4);
        assert_eq!(list_focus(&items, FOCUS_DIRNAME, "SAVEDATA0PlayerProfile3"), 3);
        assert_eq!(list_focus(&items, FOCUS_DIRNAME, "missing"), 0);
        let mut l = SaveList { items, sel: 0, top: 0, repeat: None, opened: std::time::Instant::now() };
        list_move(&mut l, -1);
        assert_eq!((l.sel, l.top), (7, 2));
        list_move(&mut l, 1);
        assert_eq!((l.sel, l.top), (0, 0));
        for _ in 0..6 {
            list_move(&mut l, 1);
        }
        assert_eq!((l.sel, l.top), (6, 1));
        assert_eq!(field_text(b"Name\0\0junk"), "Name");
        assert_eq!(field_text(b"  spaced  "), "spaced");
    }
}
