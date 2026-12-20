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

/// What a conversion is doing, for its progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Writing the archive (the source's bytes read so far, of all of them).
    Writing,
    /// Comparing the new archive with the source (the bytes compared so far, of all of them).
    Verifying,
}

impl Phase {
    pub fn text(self) -> &'static str {
        match self {
            Phase::Writing => "Writing the .zar archive",
            Phase::Verifying => "Checking it against the original",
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

/// Rechecks the archive against the original immediately before removing the original.
/// A missing, changed or unreadable archive, a changed source or cancellation keeps the source.
pub fn delete_verified_original(original: &Path, archive: &Path, progress: &dyn Fn(u64, u64) -> bool) -> io::Result<()> {
    let before = std::fs::metadata(archive)?;
    let original_before = original_snapshot(original)?;
    let source = Source::open(original)?;
    if !convertible(&source) || !before.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the original or archive is invalid"));
    }
    verify(&source, archive, progress)?;
    let original_after = original_snapshot(original)?;
    let after = std::fs::metadata(archive)?;
    if original_before != original_after || file_stamp(&before)? != file_stamp(&after)? || !progress(0, 0) {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "the original or archive changed, or the check was cancelled"));
    }
    // Release the package's open handles before removing it on Windows.
    drop(source);
    if original.is_dir() { std::fs::remove_dir_all(original) } else { std::fs::remove_file(original) }
}

#[derive(PartialEq, Eq)]
struct FileStamp {
    size: u64,
    modified: std::time::SystemTime,
    created: Option<std::time::SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

fn file_stamp(metadata: &std::fs::Metadata) -> io::Result<FileStamp> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Ok(FileStamp {
        size: metadata.len(),
        modified: metadata.modified()?,
        created: metadata.created().ok(),
        #[cfg(unix)]
        identity: (metadata.dev(), metadata.ino(), metadata.ctime(), metadata.ctime_nsec()),
    })
}

fn original_snapshot(original: &Path) -> io::Result<Vec<(std::path::PathBuf, FileStamp)>> {
    let mut pending = vec![original.to_path_buf()];
    let mut files = Vec::new();
    while let Some(path) = pending.pop() {
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.is_dir() {
            for entry in std::fs::read_dir(&path)? {
                pending.push(entry?.path());
            }
        }
        files.push((path, file_stamp(&metadata)?));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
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
    fn deletion_requires_an_unchanged_archive_and_original() {
        let d = tmp("delete");
        let app = d.join("Game");
        folder_game(&app);
        let out = d.join("Game.zar");
        assert!(delete_verified_original(&app, &out, &|_, _| true).is_err());
        assert!(app.is_dir());
        zar::write_folder(&app, &out, 1, 1, &|_, _| true).unwrap();
        assert!(delete_verified_original(&app, &out, &|_, _| false).is_err());
        assert!(app.is_dir());
        std::fs::write(app.join("new.txt"), b"changed").unwrap();
        assert!(delete_verified_original(&app, &out, &|_, _| true).is_err());
        assert!(app.is_dir());
        std::fs::remove_file(app.join("new.txt")).unwrap();
        let changed = std::cell::Cell::new(false);
        assert!(delete_verified_original(&app, &out, &|done, _| {
            if done > 0 && !changed.replace(true) {
                std::fs::write(app.join("new.txt"), b"changed during verification").unwrap();
            }
            true
        }).is_err());
        assert!(app.is_dir());
        std::fs::remove_file(app.join("new.txt")).unwrap();
        delete_verified_original(&app, &out, &|_, _| true).unwrap();
        assert!(!app.exists() && out.is_file());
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
