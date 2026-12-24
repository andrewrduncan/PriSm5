//! Scratch census (not committed): shader objects (magic "1234", version 0x18) stored plainly
//! in a game archive's files, by file extension. Usage: shscan <archive> [threads].
use dsconfig::zar::Archive;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let ar = Archive::open(Path::new(&a[0])).expect("open");
    let threads: usize = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(4);
    let root = ar.lookup("").or_else(|| ar.lookup("/")).unwrap_or(0);
    let files = ar.files_under(root);
    let next = std::sync::atomic::AtomicUsize::new(0);
    // ext -> (files, files with objects, objects, distinct code-size+header hashes)
    let by_ext: Mutex<BTreeMap<String, (u64, u64, u64)>> = Mutex::new(BTreeMap::new());
    let hits: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
    let t = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut buf = vec![0u8; 64 << 20];
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    let Some(n) = ar.lookup(f) else { continue };
                    let size = ar.file_size(n);
                    let mut off = 0u64;
                    let mut count = 0u64;
                    while off < size {
                        let got = ar.read_at(n, off, &mut buf).unwrap_or(0);
                        if got < 8 {
                            break;
                        }
                        let b = &buf[..got];
                        let mut j = 0;
                        while j + 8 <= b.len() {
                            if &b[j..j + 4] == b"1234" && b[j + 4..j + 8] == [0x18, 0, 0, 0] {
                                count += 1;
                            }
                            j += 4; // headers are aligned
                        }
                        if got < buf.len() {
                            break;
                        }
                        off += got as u64 - 8;
                    }
                    let ext = f.rsplit_once('.').map_or("(none)".into(), |(_, e)| e.to_ascii_lowercase());
                    let ext = if ext.len() > 8 { "(other)".into() } else { ext };
                    let mut m = by_ext.lock().unwrap();
                    let e = m.entry(ext).or_default();
                    e.0 += 1;
                    if count > 0 {
                        e.1 += 1;
                        e.2 += count;
                        hits.lock().unwrap().push((f.clone(), count));
                    }
                }
            });
        }
    });
    let m = by_ext.into_inner().unwrap();
    let total: u64 = m.values().map(|v| v.2).sum();
    println!("{}: {} files, {} shader objects, {:.0} s", a[0], files.len(), total, t.elapsed().as_secs_f64());
    for (k, v) in &m {
        if v.2 > 0 {
            println!("  .{k}: {} files, {} with objects, {} objects", v.0, v.1, v.2);
        }
    }
    let mut h = hits.into_inner().unwrap();
    h.sort_by(|x, y| y.1.cmp(&x.1));
    for (f, c) in h.iter().take(12) {
        println!("    {c} {f}");
    }
}
