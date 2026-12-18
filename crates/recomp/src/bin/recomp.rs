//! `recomp inventory <game archive or folder or module file> [module path in the game]`: what
//! a module's code holds, for planning its translation (default module: `eboot.bin`).

use std::path::Path;

fn read_module(src: &Path, member: &str) -> Result<Vec<u8>, String> {
    if src.is_file() && dsconfig::zar::is_archive_path(src) {
        let a = dsconfig::zar::Archive::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        let n = a.lookup(member).ok_or_else(|| format!("{member}: not in {}", src.display()))?;
        a.read_all(n).map_err(|e| e.to_string())
    } else if src.is_dir() {
        std::fs::read(src.join(member)).map_err(|e| e.to_string())
    } else {
        std::fs::read(src).map_err(|e| e.to_string())
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("inventory") if a.len() >= 2 => inventory(Path::new(&a[1]), a.get(2).map_or("eboot.bin", String::as_str)),
        _ => Err("usage: recomp inventory <game archive|folder|module> [module path]".into()),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn inventory(src: &Path, member: &str) -> Result<(), String> {
    let t = std::time::Instant::now();
    let img = recomp::image::Image::from_file(read_module(src, member)?)?;
    let inv = recomp::inventory::take(&img)?;
    print!("{}", inv.report());
    println!("(analysed in {:.2?})", t.elapsed());
    Ok(())
}
