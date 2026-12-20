//! Convert to .zar: a game's folder or PS5 package (`.pkg`) made into a `.zar` archive, for
//! PriSm5 OS (also `prism5-os --convert`). A package's blocks are Kraken-compressed and
//! only debug packages can be read at all; a `.zar` of the same files is read faster, by every
//! part of PriSm5, and is what Install as an app makes.
//!
//! The archive is written with the `.zar` writer and its compression (`zar::write_source`,
//! `zar::LEVEL`) under a temporary name beside the target (`<name>.zar.partial`), then every
//! file is read back from it and compared byte for byte with the source, and only then is it
//! renamed to its own name. A stop or a failure removes the temporary file. The source is only
//! read: whether to delete it afterwards is the player's choice, which callers ask for.

use crate::zar::{self, Archive, Source, Written};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The free bytes for this user on the drive of `p` (its nearest existing folder).
pub fn free_space(p: &Path) -> Option<u64> {
    let mut d = if p.as_os_str().is_empty() { Path::new(".") } else { p };
    while !d.exists() {
        d = d.parent()?;
        if d.as_os_str().is_empty() { d = Path::new("."); }
    }
    if d.is_file() {
        d = d.parent()?;
        if d.as_os_str().is_empty() { d = Path::new("."); }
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

/// What a conversion is doing, for its progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Writing the archive (the source's bytes read so far, of all of them).
    Writing,
    /// Comparing the new archive with the source (the bytes compared so far, of all of them).
    Verifying,
    /// A drive without hard links needs a copy of the original archive.
    KeepingOriginal,
}

impl Phase {
    pub fn text(self) -> &'static str {
        match self {
            Phase::Writing => "Writing the .zar archive",
            Phase::Verifying => "Checking it against the original",
            Phase::KeepingOriginal => "Keeping the original archive",
        }
    }
}

/// The `.zar` beside a game's folder or package `path`, named after it: `Game.pkg` gives
/// `Game.zar`, the folder `Game v1.07` gives `Game v1.07.zar` (a folder's name is kept whole,
/// dots and all).
pub fn zar_beside(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "game".into());
    let stem = if path.is_dir() {
        name
    } else {
        Path::new(&name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or(name)
    };
    path.with_file_name(format!("{stem}.zar"))
}

/// The compressing threads a conversion uses unless told: the processors, at most 16.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16)
}

/// Whether `src` can be converted (a folder or a package; a `.zar` is one already).
pub fn convertible(src: &Source) -> bool {
    match src {
        Source::Dir(_) => true,
        Source::Zar { archive, .. } => archive.is_pkg(),
    }
}

/// Converts `src` (a game folder or a `.pkg` package) into the `.zar` archive `out`: written
/// under `<out>.partial` with the `.zar` writer's compression on `threads` threads, every file
/// then compared byte for byte with the source, then renamed to `out`. `progress(phase, done,
/// total)` returns false to stop (an `Interrupted` error, nothing left behind). An `out` that is
/// there already is never replaced. The source is never changed or removed.
pub fn convert(src: &Source, out: &Path, threads: usize, progress: &dyn Fn(Phase, u64, u64) -> bool) -> io::Result<Written> {
    convert_with_gdeflate(src, out, threads, false, progress)
}

/// Convert with GDeflate tiles for large files when requested.
pub fn convert_with_gdeflate(src: &Source, out: &Path, threads: usize, gdeflate: bool, progress: &dyn Fn(Phase, u64, u64) -> bool) -> io::Result<Written> {
    if !convertible(src) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "this game is a .zar archive already"));
    }
    if out.exists() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} is there already", out.display())));
    }
    #[cfg(unix)]
    crate::files::archive_output(src.path(), out)?;
    let partial = zar::partial_path(out);
    let written = zar::write_source_into(src, &partial, zar::LEVEL, threads, gdeflate, &|d, t| progress(Phase::Writing, d, t))?;
    let checked = verify(src, &partial, &|d, t| progress(Phase::Verifying, d, t)).and_then(|()| {
        // (A file of that name made meanwhile is kept: the player's, not ours to replace.)
        if out.exists() {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} appeared while converting", out.display())));
        }
        std::fs::rename(&partial, out)
    });
    match checked {
        Ok(()) => Ok(written),
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            Err(e)
        }
    }
}

/// The verified new archive and the untouched original, which the caller may
/// offer to delete only after the player explicitly chooses to do so.
pub struct Rearchived {
    pub written: Written,
    pub archive: PathBuf,
    pub original: PathBuf,
}

fn backup_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".original");
    let first = path.with_file_name(&name);
    if !first.exists() { return first; }
    for i in 1u64.. {
        let mut next = name.clone();
        next.push(format!(".{i}"));
        let candidate = path.with_file_name(next);
        if !candidate.exists() { return candidate; }
    }
    unreachable!()
}

/// Write the chosen profile, compare the entire source, then publish the
/// archive. An in-place update keeps the previous archive at a backup name.
/// The old archive is never removed by this routine.
pub fn rearchive(src: &Source, out: &Path, profile: zar::Profile, threads: usize,
    progress: &dyn Fn(Phase, u64, u64) -> bool) -> io::Result<Rearchived>
{
    let src = src.archive_root();
    let report = zar::inspect_source(&src)?;
    let replacing = !convertible(&src) && src.path().canonicalize()? == out.canonicalize().unwrap_or_else(|_| out.to_path_buf());
    if out.exists() && !replacing {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} already exists", out.display())));
    }
    if replacing && std::fs::symlink_metadata(out)?.file_type().is_symlink() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the archive path is a symbolic link"));
    }
    let partial = zar::partial_path(out);
    #[cfg(unix)]
    crate::files::archive_output(src.path(), if replacing { &partial } else { out })?;
    let free = free_space(out).ok_or_else(|| io::Error::other("cannot determine free space on the archive drive"))?;
    if free < report.temporary_bytes {
        return Err(io::Error::other(format!("need up to {} temporary bytes; {} bytes free", report.temporary_bytes, free)));
    }
    let before = if replacing { Some(std::fs::metadata(out)?) } else { None };
    let original = if replacing { backup_path(out) } else { src.path().to_path_buf() };
    if replacing && original.exists() {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} is an existing original; keep or move it before rearchiving again", original.display())));
    }
    #[cfg(unix)]
    if replacing { crate::files::archive_output(src.path(), &original)?; }
    if !progress(Phase::Writing, 0, report.logical_bytes) {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
    }
    let written = zar::write_profile_into(&src, &partial, profile, threads, &|d,t| progress(Phase::Writing,d,t))?;
    let result = (|| {
        verify(&src, &partial, &|d,t| progress(Phase::Verifying,d,t))?;
        if !progress(Phase::Verifying, report.logical_bytes, report.logical_bytes) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
        }
        if let Some(before) = before {
            let now = std::fs::metadata(out)?;
            if before.len() != now.len() || before.modified()? != now.modified()? {
                return Err(io::Error::other("original archive changed during rearchiving"));
            }
            // A hard link keeps the original inode at the backup name even
            // when the verified partial atomically replaces the live name.
            // On filesystems without hard links, keep a synced copy instead.
            if let Err(link_error) = std::fs::hard_link(out, &original) {
                if original.exists() { return Err(link_error); }
                if free_space(out).is_none_or(|n| n < before.len()) {
                    return Err(io::Error::other("not enough room to retain the original on a drive without hard links"));
                }
                let mut input = std::fs::File::open(out)?;
                let mut backup = std::fs::File::create_new(&original)?;
                let copied = (|| {
                    use std::io::{Read, Write};
                    let mut buf = vec![0u8; 8 << 20];
                    let mut done = 0;
                    loop {
                        if !progress(Phase::KeepingOriginal, done, before.len()) {
                            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                        }
                        let n = input.read(&mut buf)?;
                        if n == 0 { break; }
                        backup.write_all(&buf[..n])?;
                        done += n as u64;
                    }
                    if done != before.len() { return Err(io::Error::other("original archive changed while keeping it")); }
                    backup.sync_all()
                })();
                drop(backup);
                if let Err(e) = copied { let _ = std::fs::remove_file(&original); return Err(e); }
            }
            if let Err(e) = std::fs::rename(&partial, out) {
                let _ = std::fs::remove_file(&original);
                return Err(e);
            }
        } else {
            // A link publishes the verified bytes without overwriting a file
            // that appeared concurrently. For drives without hard links,
            // reserve the name exclusively, then replace our reservation.
            if let Err(e) = std::fs::hard_link(&partial, out) {
                if out.exists() { return Err(e); }
                let reservation = std::fs::File::create_new(out)?;
                drop(reservation);
                if let Err(e) = std::fs::rename(&partial, out) {
                    let _ = std::fs::remove_file(out);
                    return Err(e);
                }
            } else {
                let _ = std::fs::remove_file(&partial);
            }
        }
        Ok(Rearchived { written, archive: out.to_path_buf(), original })
    })();
    if result.is_err() { let _ = std::fs::remove_file(&partial); }
    result
}


/// Compares every file of `src` with the archive `zar`: the same paths, the same bytes.
/// `progress(done, total)` is told the bytes compared and returns false to stop.
pub fn verify(src: &Source, zar: &Path, progress: &dyn Fn(u64, u64) -> bool) -> io::Result<()> {
    let differ = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("the new archive differs from the original: {what}"));
    let made = Source::Zar { archive: Arc::new(Archive::Zar(zar::ZarArchive::open(zar)?)), base: String::new() };
    let files = src.files_under("");
    let theirs = made.files_under("");
    if files != theirs {
        let missing = files.iter().find(|f| !theirs.contains(f));
        let extra = theirs.iter().find(|f| !files.contains(f));
        return Err(differ(match (missing, extra) {
            (Some(m), _) => format!("{m} is missing from it"),
            (_, Some(x)) => format!("it holds {x}, which the original does not"),
            _ => "its file list".into(),
        }));
    }
    let mut total = 0u64;
    for f in &files {
        total += src.len(f)?;
    }
    const CHUNK: usize = 16 << 20;
    let (mut a, mut b) = (vec![0u8; CHUNK], vec![0u8; CHUNK]);
    let mut done = 0u64;
    for f in &files {
        let (sf, mf) = (src.open_file(f)?, made.open_file(f)?);
        let (len, mlen) = (sf.len()?, mf.len()?);
        if len != mlen {
            return Err(differ(format!("{f} is {mlen} bytes, not {len}")));
        }
        let mut off = 0u64;
        while off < len {
            let want = (len - off).min(CHUNK as u64) as usize;
            // (Both sides read at once: a package's and an archive's reads each decode on threads
            // of their own, and neither waits for the other.)
            let (ra, rb) = std::thread::scope(|s| {
                let h = s.spawn(|| read_full(&sf, off, &mut a[..want]));
                let rb = read_full(&mf, off, &mut b[..want]);
                (h.join().unwrap_or_else(|_| Err(io::Error::other("a reading thread failed"))), rb)
            });
            ra?;
            rb?;
            if a[..want] != b[..want] {
                let at = a[..want].iter().zip(&b[..want]).position(|(x, y)| x != y).unwrap_or(0) as u64 + off;
                return Err(differ(format!("{f} at byte {at}")));
            }
            off += want as u64;
            done += want as u64;
            if !progress(done, total) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
            }
        }
    }
    Ok(())
}

/// Fills `buf` from `off` of `f` (an error if it ends first).
fn read_full(f: &zar::SourceFile, mut off: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match f.read_at(off, buf) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "a file ended early")),
            Ok(n) => {
                buf = &mut buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dsconfig-convert-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn folder_game(root: &Path) -> Vec<(String, Vec<u8>)> {
        let files: Vec<(String, Vec<u8>)> = vec![
            ("sce_sys/param.json".into(), br#"{"titleId": "PPSA99999", "contentVersion": "01.000.000"}"#.to_vec()),
            ("eboot.bin".into(), (0..200_000u32).map(|i| (i * 7 + i / 300) as u8).collect()),
            ("data/Level 1.bin".into(), vec![3u8; 3 * zar::BLOCK + 5]),
            ("data/empty".into(), Vec::new()),
        ];
        for (p, d) in &files {
            let full = root.join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, d).unwrap();
        }
        files
    }

    #[test]
    fn preferred_layout_and_rearchive() {
        let d = tmp("rearchive");
        let app = d.join("Game");
        std::fs::create_dir_all(&app).unwrap();
        let data = vec![23u8; 3 * 1024 * 1024];
        std::fs::write(app.join("large.bin"), &data).unwrap();
        std::fs::write(app.join("small.bin"), b"small").unwrap();
        let folder = Source::open(&app).unwrap();
        let report = zar::inspect(&app).unwrap();
        assert_eq!(report.kind, zar::LayoutKind::Folder);
        assert!(!report.matches_preferred);
        let out = d.join("Game.zar");
        convert(&folder, &out, 2, &|_,_,_| true).unwrap();
        let report = zar::inspect(&out).unwrap();
        assert_eq!(report.kind, zar::LayoutKind::ZarV1);
        assert!(report.codecs.zstd > 0 && report.codecs.gdeflate == 0);
        assert!(!report.matches_preferred);
        let old = std::fs::read(&out).unwrap();
        let source = Source::open(&out).unwrap();
        for phase in [Phase::Writing, Phase::Verifying] {
            let err = rearchive(&source, &out, zar::Profile::preferred(), 2, &|p,d,_| p != phase || d == 0).err().unwrap();
            assert_eq!(err.kind(), io::ErrorKind::Interrupted);
            assert_eq!(std::fs::read(&out).unwrap(), old);
            assert!(!zar::partial_path(&out).exists());
            assert!(!backup_path(&out).exists());
        }
        let partial = zar::partial_path(&out);
        std::fs::write(&partial, b"another writer").unwrap();
        assert_eq!(rearchive(&source, &out, zar::Profile::preferred(), 2, &|_,_,_| true).err().unwrap().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&partial).unwrap(), b"another writer");
        std::fs::remove_file(partial).unwrap();
        let made = rearchive(&source, &out, zar::Profile::preferred(), 2, &|_,_,_| true).unwrap();
        assert_eq!(std::fs::read(&made.original).unwrap(), old);
        let report = zar::inspect(&out).unwrap();
        assert_eq!(report.kind, zar::LayoutKind::ZarV2);
        assert_eq!(report.profile, Some(zar::Profile::preferred().version()));
        assert!(report.matches_preferred);
        assert!(report.codecs.gdeflate > 0 && report.codecs.zstd > 0);
        verify(&folder, &out, &|_,_| true).unwrap();
        // Old opened readers remain bound to the original archive.
        assert_eq!(source.read("large.bin").unwrap(), data);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn preferred_profile_threshold() {
        let profile = zar::Profile::preferred();
        assert!(!profile.large_file(zar::LARGE_FILE_MIN - 1));
        assert!(profile.large_file(zar::LARGE_FILE_MIN));
    }

    #[test]
    fn gdeflate_conversion() {
        let d = tmp("gdeflate");
        let app = d.join("Game");
        std::fs::create_dir_all(&app).unwrap();
        let data: Vec<u8> = (0..3 * 1024 * 1024).map(|i| ((i / 64) ^ (i % 16)) as u8).collect();
        std::fs::write(app.join("large.bin"), &data).unwrap();
        std::fs::write(app.join("small.bin"), b"small").unwrap();
        let src = Source::open(&app).unwrap();
        let out = d.join("Game.zar");
        convert_with_gdeflate(&src, &out, 2, true, &|_, _, _| true).unwrap();
        let made = Source::open(&out).unwrap();
        assert_eq!(made.read("large.bin").unwrap(), data);
        assert_eq!(made.read("small.bin").unwrap(), b"small");
        let (stored, actual) = zar::check_hash(&out).unwrap();
        assert_eq!(stored, actual);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn names_beside() {
        let d = tmp("names");
        std::fs::create_dir_all(d.join("Game v1.07")).unwrap();
        assert_eq!(zar_beside(&d.join("Game v1.07")), d.join("Game v1.07.zar"));
        assert_eq!(zar_beside(&d.join("GTA6-PPSA38500.pkg")), d.join("GTA6-PPSA38500.zar"));
        assert_eq!(zar_beside(&d.join("X.PKG")), d.join("X.zar"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn folder_to_zar() {
        let d = tmp("folder");
        let app = d.join("Game");
        let files = folder_game(&app);
        let src = Source::open(&app).unwrap();
        assert!(convertible(&src));
        let out = zar_beside(&app);
        let phases = std::sync::Mutex::new(Vec::new());
        let w = convert(&src, &out, 2, &|p, done, total| {
            let mut v = phases.lock().unwrap();
            if v.last() != Some(&p) {
                v.push(p);
            }
            assert!(done <= total);
            true
        })
        .unwrap();
        assert_eq!(*phases.lock().unwrap(), [Phase::Writing, Phase::Verifying]);
        assert_eq!(w.files, files.len() as u64);
        assert!(out.is_file() && !zar::partial_path(&out).exists());
        // The source is untouched, and the archive holds the same files.
        let z = Source::open(&out).unwrap();
        assert!(z.is_archive() && !convertible(&z));
        for (p, data) in &files {
            assert_eq!(&std::fs::read(app.join(p)).unwrap(), data);
            assert_eq!(&z.read(p).unwrap(), data, "{p}");
        }
        // Never over a file that is there, and not a .zar again.
        assert_eq!(convert(&src, &out, 2, &|_, _, _| true).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(convert(&z, &d.join("again.zar"), 2, &|_, _, _| true).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn stopped_in_either_phase_leaves_nothing() {
        let d = tmp("stop");
        let app = d.join("Game");
        folder_game(&app);
        let src = Source::open(&app).unwrap();
        for stop_in in [Phase::Writing, Phase::Verifying] {
            let out = d.join("Game.zar");
            let e = convert(&src, &out, 1, &|p, _, _| p != stop_in).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::Interrupted);
            assert!(!out.exists() && !zar::partial_path(&out).exists(), "{stop_in:?}");
            assert!(app.join("eboot.bin").is_file());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn verify_finds_differences() {
        let d = tmp("verify");
        let app = d.join("Game");
        folder_game(&app);
        let out = d.join("Game.zar");
        zar::write_folder(&app, &out, 1, 1, &|_, _| true).unwrap();
        let src = Source::open(&app).unwrap();
        verify(&src, &out, &|_, _| true).unwrap();
        // One byte changed in the source after the archive was made.
        let mut e = std::fs::read(app.join("eboot.bin")).unwrap();
        e[150_000] ^= 1;
        std::fs::write(app.join("eboot.bin"), &e).unwrap();
        let err = verify(&src, &out, &|_, _| true).unwrap_err().to_string();
        assert!(err.contains("eboot.bin at byte 150000"), "{err}");
        // A file the archive lacks.
        std::fs::write(app.join("new.txt"), b"x").unwrap();
        let err = verify(&src, &out, &|_, _| true).unwrap_err().to_string();
        assert!(err.contains("new.txt is missing"), "{err}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn package_to_zar() {
        let d = tmp("pkg");
        let pkg = d.join("Synthetic-TEST00001.PKG");
        let inner = ps5pkg::testpkg::write(&pkg).unwrap();
        let src = Source::open(&pkg).unwrap();
        assert!(matches!(&src, Source::Zar { archive, base } if archive.is_pkg() && base.is_empty()));
        assert!(convertible(&src));
        let layout = zar::inspect(&pkg).unwrap();
        assert_eq!(layout.kind, zar::LayoutKind::Package);
        assert!(!layout.matches_preferred);
        assert_eq!(layout.files, src.files_under("").len() as u64);
        let out = zar_beside(&pkg);
        assert_eq!(out, d.join("Synthetic-TEST00001.zar"));
        let seen = AtomicU64::new(0);
        let w = convert(&src, &out, 2, &|p, done, _| {
            if p == Phase::Verifying {
                seen.store(done, Ordering::Relaxed);
            }
            true
        })
        .unwrap();
        let z = Source::open(&out).unwrap();
        // The package's files and its metadata's title files, all of them, byte for byte.
        let want = src.files_under("");
        assert_eq!(z.files_under(""), want);
        assert_eq!(w.files, want.len() as u64);
        assert!(want.iter().any(|f| f == "sce_sys/param.json") && want.iter().any(|f| f == "sce_sys/icon0.png"));
        let total: u64 = want.iter().map(|f| src.len(f).unwrap()).sum();
        assert_eq!(seen.load(Ordering::Relaxed), total);
        for (p, data) in &inner {
            assert_eq!(&z.read(p).unwrap(), data, "{p}");
        }
        assert_eq!(z.read("sce_sys/param.json").unwrap(), src.read("sce_sys/param.json").unwrap());
        assert!(pkg.is_file());
        let _ = std::fs::remove_dir_all(&d);
    }
}
