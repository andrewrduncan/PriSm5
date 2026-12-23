//! A developer tool for the `.zar` support (`dsconfig::zar`), not shipped:
//!
//! - `zartool write <folder> <out.zar> [level] [threads]`: an archive of the folder, with its time
//!   and sizes;
//! - `zartool verify <archive> <folder>`: the archive's integrity hash, and every file of the
//!   folder byte for byte against the archive's (and nothing more in the archive);
//! - `zartool same <a> <b>`: two archives hold the same files, byte for byte (both lists equal,
//!   every file read whole from both on several threads); any read error, short read, or nothing
//!   compared at all is a failure, never "same";
//! - `zartool bench <archive> [threads] [rounds]`: every file decompressed, the rate per thread
//!   count;
//! - `zartool levels <folder> <scratch dir> <level,...>`: archives of the folder at each level
//!   (written to the scratch folder, then removed), their sizes and times, and the rate at which
//!   each reads back.

use dsconfig::zar::{Archive, Source, write_folder};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let code = match a.first().map(String::as_str) {
        Some("write") if a.len() >= 3 => write(Path::new(&a[1]), Path::new(&a[2]), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(dsconfig::zar::LEVEL), a.get(4).and_then(|v| v.parse().ok()).unwrap_or(threads())),
        Some("verify") if a.len() >= 3 => verify(Path::new(&a[1]), Path::new(&a[2])),
        Some("same") if a.len() >= 3 => same_cmd(Path::new(&a[1]), Path::new(&a[2]), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(threads())),
        Some("bench") if a.len() >= 2 => bench(Path::new(&a[1]), a.get(2).and_then(|v| v.parse().ok()), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1)),
        Some("levels") if a.len() >= 4 => levels(Path::new(&a[1]), Path::new(&a[2]), &a[3]),
        Some("readall") if a.len() >= 2 => readall(&a[1..]),
        _ => {
            eprintln!("usage: zartool write <folder> <out.zar> [level] [threads] | verify <archive> <folder> | same <a> <b> [threads] | bench <archive> [threads] [rounds] | levels <folder> <scratch> <l1,l2,...> | readall <file or folder>...");
            2
        }
    };
    std::process::exit(code);
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).max(1)
}

fn write(src: &Path, out: &Path, level: i32, threads: usize) -> i32 {
    let t0 = Instant::now();
    let last = std::sync::Mutex::new(Instant::now());
    let r = write_folder(src, out, level, threads, &|d, t| {
        let mut l = last.lock().unwrap();
        if l.elapsed().as_secs() >= 10 {
            *l = Instant::now();
            eprintln!("  {:.1} of {:.1} GiB read, {:.0} s", gib(d), gib(t), t0.elapsed().as_secs_f64());
        }
        true
    });
    match r {
        Ok(w) => {
            let s = t0.elapsed().as_secs_f64();
            println!("wrote {} files: {:.2} GiB read, archive {:.2} GiB ({:.1}%), level {level}, {threads} threads, {s:.1} s ({:.0} MiB/s read)", w.files, gib(w.bytes_in), gib(w.bytes_out), w.bytes_out as f64 * 100.0 / w.bytes_in.max(1) as f64, w.bytes_in as f64 / s / (1 << 20) as f64);
            0
        }
        Err(e) => {
            eprintln!("write failed: {e}");
            1
        }
    }
}

fn verify(archive: &Path, folder: &Path) -> i32 {
    let t0 = Instant::now();
    match dsconfig::zar::check_hash(archive) {
        Ok((stored, computed)) if stored == computed => println!("integrity hash matches ({:.0} s)", t0.elapsed().as_secs_f64()),
        Ok(_) => {
            eprintln!("integrity hash DIFFERS");
            return 1;
        }
        Err(e) => {
            eprintln!("hash: {e}");
            return 1;
        }
    }
    let zar = match Source::open(archive) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("open: {e}");
            return 1;
        }
    };
    let dir = Source::Dir(folder.to_path_buf());
    let theirs = dir.files_under("");
    let ours = zar.files_under("");
    let (mut bad, mut bytes) = (0u64, 0u64);
    let mut buf_a = vec![0u8; 8 << 20];
    let mut buf_b = vec![0u8; 8 << 20];
    for f in &theirs {
        let (Ok(a), Ok(b)) = (dir.open_file(f), zar.open_file(f)) else {
            eprintln!("missing or unreadable: {f}");
            bad += 1;
            continue;
        };
        let (la, lb) = (a.len().unwrap_or(0), b.len().unwrap_or(u64::MAX));
        if la != lb {
            eprintln!("size differs: {f} ({la} and {lb})");
            bad += 1;
            continue;
        }
        let mut off = 0u64;
        while off < la {
            let n = a.read_at(off, &mut buf_a).unwrap_or(0);
            let m = b.read_at(off, &mut buf_b[..n]).unwrap_or(0);
            if n == 0 || m != n || buf_a[..n] != buf_b[..n] {
                eprintln!("content differs: {f} near {off:#x}");
                bad += 1;
                break;
            }
            off += n as u64;
        }
        bytes += la;
    }
    let extra = ours.len() as i64 - theirs.len() as i64;
    println!("{} files, {:.2} GiB compared in {:.0} s: {bad} differ; the archive has {} files ({extra:+} against the folder)", theirs.len(), gib(bytes), t0.elapsed().as_secs_f64(), ours.len());
    if bad > 0 || extra != 0 {
        1
    } else {
        0
    }
}

/// What `same` found: files and bytes compared in both, and each difference by name.
#[derive(Debug, Default)]
struct Same {
    files: u64,
    bytes: u64,
    differ: Vec<String>,
}

/// Compares two archives' files, both lists and every byte; Err for anything that keeps the
/// answer from being sure (an archive that doesn't open, a read error or short read, nothing
/// compared).
fn same(a: &Path, b: &Path, threads: usize) -> Result<Same, String> {
    let open = |p: &Path| Archive::open(p).map_err(|e| format!("{}: {e}", p.display()));
    let (aa, ab) = (open(a)?, open(b)?);
    let list = |x: &Archive, p: &Path| -> Result<Vec<String>, String> {
        let root = x.lookup("").ok_or(format!("{}: no root folder", p.display()))?;
        Ok(x.files_under(root))
    };
    let (la, lb) = (list(&aa, a)?, list(&ab, b)?);
    let mut out = Same::default();
    let sb: std::collections::BTreeSet<&String> = lb.iter().collect();
    let sa: std::collections::BTreeSet<&String> = la.iter().collect();
    out.differ.extend(la.iter().filter(|f| !sb.contains(f)).map(|f| format!("only in the first: {f}")));
    out.differ.extend(lb.iter().filter(|f| !sa.contains(f)).map(|f| format!("only in the second: {f}")));
    let both: Vec<&String> = la.iter().filter(|f| sb.contains(f)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = std::sync::Mutex::new((Vec::<String>::new(), Vec::<String>::new(), 0u64, 0u64));
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let (mut ba, mut bb) = (vec![0u8; 8 << 20], vec![0u8; 8 << 20]);
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&f) = both.get(i) else { break };
                    let r = (|| -> Result<Option<String>, String> {
                        let na = aa.lookup(f).ok_or(format!("{f}: not found in the first"))?;
                        let nb = ab.lookup(f).ok_or(format!("{f}: not found in the second"))?;
                        let (za, zb) = (aa.file_size(na), ab.file_size(nb));
                        if za != zb {
                            return Ok(Some(format!("size differs: {f} ({za} and {zb})")));
                        }
                        let mut off = 0u64;
                        while off < za {
                            let want = ((za - off) as usize).min(ba.len());
                            let ra = read_full(&aa, na, off, &mut ba[..want]).map_err(|e| format!("{f} at {off:#x} in the first: {e}"))?;
                            let rb = read_full(&ab, nb, off, &mut bb[..want]).map_err(|e| format!("{f} at {off:#x} in the second: {e}"))?;
                            if ra != want || rb != want {
                                return Err(format!("{f}: short read at {off:#x} ({ra} and {rb} of {want})"));
                            }
                            if ba[..want] != bb[..want] {
                                let at = off + ba[..want].iter().zip(&bb[..want]).position(|(x, y)| x != y).unwrap_or(0) as u64;
                                return Ok(Some(format!("content differs: {f} at {at:#x}")));
                            }
                            off += want as u64;
                        }
                        Ok(None)
                    })();
                    let mut g = found.lock().unwrap();
                    match r {
                        Ok(d) => {
                            g.2 += 1;
                            g.3 += aa.lookup(f).map_or(0, |n| aa.file_size(n));
                            g.0.extend(d);
                        }
                        Err(e) => g.1.push(e),
                    }
                }
            });
        }
    });
    let (differ, errors, files, bytes) = found.into_inner().unwrap();
    if !errors.is_empty() {
        return Err(format!("{} read failures, first: {}", errors.len(), errors[0]));
    }
    out.differ.extend(differ);
    out.differ.sort();
    (out.files, out.bytes) = (files, bytes);
    if out.files == 0 || out.bytes == 0 {
        return Err(format!("nothing compared ({} files, {} bytes)", out.files, out.bytes));
    }
    Ok(out)
}

/// Reads until `buf` is full or the file ends: the bytes read.
fn read_full(a: &Archive, node: u32, off: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        let n = a.read_at(node, off + got as u64, &mut buf[got..])?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}

fn same_cmd(a: &Path, b: &Path, threads: usize) -> i32 {
    let t0 = Instant::now();
    match same(a, b, threads) {
        Ok(r) => {
            for d in &r.differ {
                println!("  {d}");
            }
            let verdict = if r.differ.is_empty() { "SAME" } else { "DIFFERENT" };
            println!("{verdict}: {} files, {} bytes ({:.2} GiB) compared in both, {} differences, {threads} threads, {:.0} s", r.files, r.bytes, gib(r.bytes), r.differ.len(), t0.elapsed().as_secs_f64());
            if r.differ.is_empty() { 0 } else { 1 }
        }
        Err(e) => {
            println!("FAILED (not compared): {e} ({:.0} s)", t0.elapsed().as_secs_f64());
            2
        }
    }
}

/// Every file of the archive read (decompressed) on `threads` threads, 8 MiB reads.
fn read_all(a: &Archive, files: &[u32], threads: usize) -> (u64, f64) {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let total = std::sync::atomic::AtomicU64::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut buf = vec![0u8; 8 << 20];
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&n) = files.get(i) else { break };
                    let mut off = 0u64;
                    loop {
                        let got = a.read_at(n, off, &mut buf).expect("read");
                        if got == 0 {
                            break;
                        }
                        off += got as u64;
                    }
                    total.fetch_add(off, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    (total.into_inner(), t0.elapsed().as_secs_f64())
}

fn file_nodes(a: &Archive) -> Vec<u32> {
    let root = a.lookup("").unwrap();
    a.files_under(root).iter().filter_map(|p| a.lookup(p)).collect()
}

fn bench(archive: &Path, threads: Option<usize>, rounds: usize) -> i32 {
    let a = match Archive::open(archive) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("open: {e}");
            return 1;
        }
    };
    let files = file_nodes(&a);
    let list: Vec<usize> = match threads {
        Some(t) => vec![t],
        None => vec![1, 2, 4, 8],
    };
    for t in list {
        for r in 0..rounds {
            let (bytes, s) = read_all(&a, &files, t);
            println!("{t} threads, round {r}: {:.2} GiB in {s:.2} s: {:.0} MiB/s", gib(bytes), bytes as f64 / s / (1 << 20) as f64);
        }
    }
    0
}

/// Every byte of the files and folders given, read in order with 8 MiB reads (the file cache
/// then holds them instead of what it held: the cold A/Bs' eviction), and the rate.
fn readall(paths: &[String]) -> i32 {
    use std::io::Read;
    let t0 = Instant::now();
    let mut files: Vec<PathBuf> = Vec::new();
    for p in paths {
        let p = PathBuf::from(p);
        if p.is_dir() {
            let mut stack = vec![p];
            while let Some(d) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&d) else { continue };
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        stack.push(e.path());
                    } else {
                        files.push(e.path());
                    }
                }
            }
        } else {
            files.push(p);
        }
    }
    let mut buf = vec![0u8; 8 << 20];
    let mut bytes = 0u64;
    for f in &files {
        let Ok(mut h) = std::fs::File::open(f) else { continue };
        while let Ok(n) = h.read(&mut buf) {
            if n == 0 {
                break;
            }
            bytes += n as u64;
        }
    }
    let s = t0.elapsed().as_secs_f64();
    println!("read {} files, {:.2} GiB in {s:.1} s: {:.0} MiB/s", files.len(), gib(bytes), bytes as f64 / s / (1 << 20) as f64);
    0
}

fn levels(folder: &Path, scratch: &Path, list: &str) -> i32 {
    #[cfg(unix)]
    if let Err(e) = dsconfig::files::archive_output(folder, scratch) { eprintln!("scratch directory: {e}"); return 1; }
    let _ = std::fs::create_dir_all(scratch);
    for l in list.split(',').filter_map(|v| v.trim().parse::<i32>().ok()) {
        let out: PathBuf = scratch.join(format!("level{l}.zar"));
        let t0 = Instant::now();
        let w = match write_folder(folder, &out, l, threads(), &|_, _| true) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("level {l}: {e}");
                return 1;
            }
        };
        let ws = t0.elapsed().as_secs_f64();
        let a = Archive::open(&out).expect("open");
        let files = file_nodes(&a);
        // (Twice: the first read takes the archive from the drive, the second from the cache.)
        let (_, _) = read_all(&a, &files, 1);
        let (b1, s1) = read_all(&a, &files, 1);
        println!(
            "level {l}: {:.3} GiB -> {:.3} GiB ({:.1}%), written in {ws:.1} s ({:.0} MiB/s), read back on 1 thread at {:.0} MiB/s",
            gib(w.bytes_in),
            gib(w.bytes_out),
            w.bytes_out as f64 * 100.0 / w.bytes_in.max(1) as f64,
            w.bytes_in as f64 / ws / (1 << 20) as f64,
            b1 as f64 / s1 / (1 << 20) as f64
        );
        drop(a);
        let _ = std::fs::remove_file(&out);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new folder of this test's own under the temporary folder, with two game folders' worth of
    /// files written by `files`, archived: (first archive, second archive).
    fn pair(tag: &str, change: &dyn Fn(&Path)) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("zartool-same-{tag}-{}", std::process::id()));
        for side in ["a", "b"] {
            let d = root.join(side).join("game");
            std::fs::create_dir_all(d.join("sub")).unwrap();
            std::fs::write(d.join("eboot.bin"), vec![7u8; 300_000]).unwrap();
            std::fs::write(d.join("sub/data.bin"), (0..200_000u32).flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            if side == "b" {
                change(&d);
            }
            write_folder(&d, &root.join(side).join("g.zar"), 3, 2, &|_, _| true).unwrap();
        }
        (root.join("a/g.zar"), root.join("b/g.zar"))
    }

    #[test]
    fn equal_archives_are_the_same() {
        let (a, b) = pair("equal", &|_| {});
        let r = same(&a, &b, 3).unwrap();
        assert!(r.differ.is_empty(), "{:?}", r.differ);
        assert_eq!((r.files, r.bytes), (2, 300_000 + 800_000));
    }

    #[test]
    fn a_changed_byte_is_found_by_name_and_place() {
        let (a, b) = pair("byte", &|d| {
            let p = d.join("sub/data.bin");
            let mut v = std::fs::read(&p).unwrap();
            v[654_321] ^= 1;
            std::fs::write(p, v).unwrap();
        });
        let r = same(&a, &b, 3).unwrap();
        assert_eq!(r.differ, vec![format!("content differs: sub/data.bin at {:#x}", 654_321)]);
    }

    #[test]
    fn a_missing_file_is_a_difference() {
        let (a, b) = pair("missing", &|d| std::fs::remove_file(d.join("eboot.bin")).unwrap());
        let r = same(&a, &b, 3).unwrap();
        assert_eq!(r.differ, vec!["only in the first: eboot.bin".to_string()]);
    }

    #[test]
    fn an_unreadable_archive_is_a_failure_never_same() {
        let (a, b) = pair("unreadable", &|_| {});
        std::fs::write(&b, b"not an archive").unwrap();
        assert!(same(&a, &b, 3).is_err());
        let cut = b.with_extension("cut");
        let full = std::fs::read(&a).unwrap();
        std::fs::write(&cut, &full[..full.len() / 2]).unwrap();
        assert!(same(&a, &cut, 3).is_err());
    }
}
