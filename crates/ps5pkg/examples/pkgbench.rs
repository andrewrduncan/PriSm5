//! Times a PS5 package: `pkgbench <file.pkg> [--gib N] [--cache-mib N]`.
//!
//! Reports the open time, the file-list time, reading `sce_sys/param.json`, MB/s of sequential
//! whole-file reads (single-threaded with 1 MiB reads, single reader with large reads decoded on
//! several threads, and several readers at once), and the latency of random 64 KiB reads. The
//! sequential tests read different files each (about N GiB each, default 2), so the OS cache does
//! not flatter the later ones.

use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut path = None;
    let mut gib = 2.0f64;
    let mut cache_mib = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gib" => gib = args.next().and_then(|v| v.parse().ok()).unwrap_or(gib),
            "--cache-mib" => cache_mib = args.next().and_then(|v| v.parse().ok()),
            _ if path.is_none() => path = Some(PathBuf::from(a)),
            _ => usage(),
        }
    }
    let Some(path) = path else { usage() };

    let t = Instant::now();
    let pkg = ps5pkg::Package::open(&path).unwrap_or_else(|e| {
        eprintln!("pkgbench: {}: {e}", path.display());
        std::process::exit(1)
    });
    println!("open: {:.3} s ({}, {})", t.elapsed().as_secs_f64(), pkg.content_id(), pkg.title_id());
    if let Some(m) = cache_mib {
        pkg.set_cache_mib(m);
    }

    let t = Instant::now();
    let files = pkg.files_under(0);
    println!("list: {:.3} s, {} files", t.elapsed().as_secs_f64(), files.len());
    let t = Instant::now();
    if let Some(n) = pkg.lookup("sce_sys/param.json") {
        let v = pkg.read_all(n).expect("param.json reads");
        println!("read sce_sys/param.json: {:.3} ms, {} bytes", t.elapsed().as_secs_f64() * 1e3, v.len());
    }

    // Files from largest down, handed out to the tests so no two read the same bytes.
    let mut by_size: Vec<(u64, u32)> = files.iter().map(|f| pkg.lookup(f).unwrap()).map(|n| (pkg.file_size(n), n)).collect();
    by_size.sort_by(|a, b| b.cmp(a));
    let budget = (gib * (1u64 << 30) as f64) as u64;
    let mut pool = by_size.clone().into_iter();
    let mut take = |budget: u64| -> Vec<(u32, u64)> {
        let mut got = Vec::new();
        let mut sum = 0;
        while sum < budget {
            let Some((size, n)) = pool.next() else { break };
            let len = size.min(budget - sum);
            got.push((n, len));
            sum += len;
        }
        got
    };

    let read_seq = |set: &[(u32, u64)], chunk: usize| -> u64 {
        let mut buf = vec![0u8; chunk];
        let mut total = 0;
        for &(n, len) in set {
            let mut off = 0;
            while off < len {
                let want = chunk.min((len - off) as usize);
                let r = pkg.read_at(n, off, &mut buf[..want]).expect("read");
                if r == 0 {
                    break;
                }
                off += r as u64;
            }
            total += off;
        }
        total
    };

    pkg.set_threads(1);
    let set = take(budget);
    let t = Instant::now();
    let bytes = read_seq(&set, 1 << 20);
    report("sequential, 1 thread, 1 MiB reads", bytes, t);

    pkg.set_threads(8);
    let set = take(budget);
    let t = Instant::now();
    let bytes = read_seq(&set, 16 << 20);
    report("sequential, 1 reader, 16 MiB reads decoded on 8 threads", bytes, t);

    pkg.set_threads(1);
    let sets: Vec<_> = (0..8).map(|_| take(budget / 8)).collect();
    let t = Instant::now();
    let bytes: u64 = std::thread::scope(|s| {
        let hs: Vec<_> = sets.iter().map(|set| s.spawn(|| read_seq(set, 1 << 20))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    report("sequential, 8 readers at once, 1 MiB reads", bytes, t);

    // Random 64 KiB reads over the largest files (cold, then the same offsets again).
    let big: Vec<(u64, u32)> = by_size.iter().take(16).copied().collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let picks: Vec<(u32, u64)> = (0..500)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (size, n) = big[(seed % big.len() as u64) as usize];
            (n, if size > 65536 { (seed >> 8) % (size - 65536) } else { 0 })
        })
        .collect();
    let mut buf = vec![0u8; 65536];
    for pass in ["cold", "again (cached)"] {
        let mut lat: Vec<f64> = picks
            .iter()
            .map(|&(n, off)| {
                let t = Instant::now();
                pkg.read_at(n, off, &mut buf).expect("read");
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = lat.iter().sum::<f64>() / lat.len() as f64;
        println!(
            "random 64 KiB reads, {pass}: {} reads, average {:.0} us, median {:.0} us, p99 {:.0} us, worst {:.0} us",
            lat.len(),
            avg,
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100],
            lat[lat.len() - 1]
        );
    }
}

fn report(what: &str, bytes: u64, t: Instant) {
    let s = t.elapsed().as_secs_f64();
    println!("{what}: {:.0} MB in {:.2} s = {:.0} MB/s", bytes as f64 / 1e6, s, bytes as f64 / 1e6 / s);
}

fn usage() -> ! {
    eprintln!("usage: pkgbench <file.pkg> [--gib N] [--cache-mib N]");
    std::process::exit(2)
}
