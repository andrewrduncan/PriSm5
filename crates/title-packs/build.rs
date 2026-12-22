//! Every pack file built in (`packs/<title ID>/<file>`): `title_packs::FILES`.

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("packs");
    println!("cargo:rerun-if-changed={}", root.display());
    let mut files = Vec::new();
    for pack in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        let dir = pack.path();
        if !dir.is_dir() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", dir.display());
        for f in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let p = f.path();
            if p.extension().is_some_and(|x| x == "patches" || x == "defaults") {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut out = String::from("&[\n");
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
        let pack = f.parent().unwrap().file_name().unwrap().to_string_lossy();
        let name = f.file_name().unwrap().to_string_lossy();
        out += &format!("    File {{ pack: {pack:?}, name: {name:?}, text: include_str!({:?}) }},\n", f.display().to_string());
    }
    out += "]\n";
    std::fs::write(std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("packs.rs"), out).unwrap();
}
