//! Lists a PS5 package's files: `pkgls <file.pkg> [--hash] [--entries] [--cat PATH] [--bench]`.
//!
//! Prints each file's path and size, tab-separated, sorted by path (with `--hash`, a SHA-256 of
//! its contents too), so the listing can be compared with a reference extraction
//! (`find . -type f` plus `shasum -a 256`). `--entries` lists the metadata container's entries
//! instead. `--cat PATH` writes one file to standard output. `--bench` times 64 KiB reads at
//! random offsets of the largest files (cold, then the same offsets again). A summary (content id,
//! counts, timings) goes to standard error.

use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut path = None;
    let (mut hash, mut entries, mut bench) = (false, false, false);
    let mut cat = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--hash" => hash = true,
            "--entries" => entries = true,
            "--bench" => bench = true,
            "--cat" => cat = args.next(),
            _ if path.is_none() && !a.starts_with("--") => path = Some(PathBuf::from(a)),
            _ => {
                eprintln!("usage: pkgls <file.pkg> [--hash] [--entries] [--cat PATH] [--bench]");
                std::process::exit(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!("usage: pkgls <file.pkg> [--hash] [--entries] [--cat PATH] [--bench]");
        std::process::exit(2);
    };

    let t = Instant::now();
    let pkg = match ps5pkg::Package::open(&path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("pkgls: {}: {e}", path.display());
            std::process::exit(1);
        }
    };
    let opened = t.elapsed();
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());

    if let Some(c) = cat {
        let Some(node) = pkg.lookup(&c).filter(|&n| pkg.is_file(n)) else {
            eprintln!("pkgls: no file {c} in the package");
            std::process::exit(1);
        };
        let mut buf = vec![0u8; 4 << 20];
        let mut off = 0u64;
        loop {
            match pkg.read_at(node, off, &mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let _ = out.write_all(&buf[..n]);
                    off += n as u64;
                }
                Err(e) => {
                    eprintln!("pkgls: {c}: {e}");
                    std::process::exit(1);
                }
            }
        }
        return;
    }
    if bench {
        drop(out);
        run_bench(&pkg);
        return;
    }

    if entries {
        for e in pkg.entries() {
            let _ = writeln!(
                out,
                "0x{:04X}\t{}\t{}\t{}\t{}",
                e.id,
                e.size,
                if e.is_encrypted() { "enc" } else { "plain" },
                e.file_name().unwrap_or_default(),
                e.name
            );
        }
        return;
    }

    let t = Instant::now();
    let files = pkg.files_under(0);
    let listed = t.elapsed();
    let t = Instant::now();
    let total: u64 = files.iter().map(|f| pkg.file_size(pkg.lookup(f).unwrap())).sum();
    let mut failed = 0usize;
    if !hash {
        for f in &files {
            let _ = writeln!(out, "{f}\t{}", pkg.file_size(pkg.lookup(f).unwrap()));
        }
    } else {
        // (Files hashed on several workers, largest first; each large read is itself decoded on
        // several threads. Lines come out in path order.)
        pkg.set_threads(4);
        let mut order: Vec<usize> = (0..files.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(pkg.file_size(pkg.lookup(&files[i]).unwrap())));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let lines: Vec<std::sync::Mutex<String>> = files.iter().map(|_| std::sync::Mutex::new(String::new())).collect();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut buf = vec![0u8; 16 << 20];
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&i) = order.get(k) else { break };
                        *lines[i].lock().unwrap() = hash_line(&pkg, &files[i], &mut buf);
                    }
                });
            }
        });
        for l in lines {
            let l = l.into_inner().unwrap();
            if l.contains("\tERROR: ") {
                failed += 1;
            }
            let _ = writeln!(out, "{l}");
        }
    }
    let _ = out.flush();
    eprintln!(
        "{}: {} ({}), {} files, {} bytes; open {:.3} s, list {:.3} s{}{}",
        path.display(),
        pkg.content_id(),
        pkg.title_id(),
        files.len(),
        total,
        opened.as_secs_f64(),
        listed.as_secs_f64(),
        if hash { format!(", hash {:.1} s", t.elapsed().as_secs_f64()) } else { String::new() },
        if failed > 0 { format!(", {failed} FAILED") } else { String::new() },
    );
    if failed > 0 {
        std::process::exit(1);
    }
}

/// 64 KiB reads at pseudo-random offsets of the largest files: cold, then again (cached).
fn run_bench(pkg: &ps5pkg::Package) {
    let mut files: Vec<(u64, String)> = pkg.files_under(0).into_iter().map(|f| (pkg.file_size(pkg.lookup(&f).unwrap()), f)).collect();
    files.sort_by(|a, b| b.cmp(a));
    files.truncate(8);
    if files.is_empty() {
        eprintln!("no files to read");
        return;
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut picks = Vec::new();
    for _ in 0..400 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let (size, f) = &files[(seed % files.len() as u64) as usize];
        let off = if *size > 65536 { (seed >> 8) % (size - 65536) } else { 0 };
        picks.push((pkg.lookup(f).unwrap(), off));
    }
    let mut buf = vec![0u8; 65536];
    for pass in ["cold", "again"] {
        let t = Instant::now();
        let mut worst = 0f64;
        for &(node, off) in &picks {
            let t1 = Instant::now();
            if let Err(e) = pkg.read_at(node, off, &mut buf) {
                eprintln!("read error: {e}");
                std::process::exit(1);
            }
            worst = worst.max(t1.elapsed().as_secs_f64());
        }
        let total = t.elapsed().as_secs_f64();
        eprintln!(
            "{pass}: {} reads of 64 KiB over the {} largest files: {:.3} s, {:.0} us average, {:.1} ms worst",
            picks.len(),
            files.len(),
            total,
            total * 1e6 / picks.len() as f64,
            worst * 1e3
        );
    }
}

/// `path<TAB>size<TAB>sha256` for one file (or `ERROR: ...` in place of the hash).
fn hash_line(pkg: &ps5pkg::Package, f: &str, buf: &mut [u8]) -> String {
    let node = pkg.lookup(f).expect("a listed file looks up");
    let size = pkg.file_size(node);
    let mut h = Sha256::new();
    let mut off = 0u64;
    loop {
        match pkg.read_at(node, off, buf) {
            Ok(0) => break,
            Ok(n) => {
                h.update(&buf[..n]);
                off += n as u64;
            }
            Err(e) => return format!("{f}\t{size}\tERROR: {e}"),
        }
    }
    if off != size {
        return format!("{f}\t{size}\tERROR: ended after {off} bytes");
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("{f}\t{size}\t{hex}")
}
