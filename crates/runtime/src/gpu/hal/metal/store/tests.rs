//! The pipeline store: cold and warm builds of the title's compute stages, unreadable files,
//! and the MSL file format.

use super::*;
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLLibrary, MTLMathMode};
use std::time::Instant;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A fresh directory for a test's store.
fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rx-metal-store-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The title capture's compute stages (`METAL_SPV_IN`, default ~/Games/prism5-mac/spv-title).
fn title_compute_stages() -> Option<Vec<Vec<u32>>> {
    let dir = std::env::var("METAL_SPV_IN").unwrap_or_else(|_| format!("{}/Games/prism5-mac/spv-title", std::env::var("HOME").unwrap_or_default()));
    let mut paths: Vec<_> = std::fs::read_dir(&dir).ok()?.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
    paths.sort();
    Some(paths.iter().map(|p| words(&std::fs::read(p).unwrap())).filter(|w| shader::reflect(w).is_ok_and(|r| r.0 == Stage::Compute)).collect())
}

/// Builds every stage through `s` as `build_compute` does: MSL, library, pipeline.
fn build_all(s: &Store, stages: &[Vec<u32>]) -> f64 {
    let o = MTLCompileOptions::new();
    o.setLanguageVersion(MTLLanguageVersion::Version3_1);
    o.setMathMode(MTLMathMode::Safe);
    let t = Instant::now();
    for (i, w) in stages.iter().enumerate() {
        let m = s.to_msl(w, true).unwrap();
        let lib = device().dev.newLibraryWithSource_options_error(&NSString::from_str(&m.source), Some(&o)).unwrap();
        let f = lib.newFunctionWithName(&NSString::from_str(&m.entry)).unwrap();
        s.compute_pipeline(hash_bytes(&[m.source.as_bytes(), m.entry.as_bytes()]), &f).unwrap();
        s.note('c', i as u64);
    }
    t.elapsed().as_secs_f64()
}

fn n(s: &Store, i: usize) -> u64 {
    s.counts[i].load(Ordering::Relaxed)
}

/// A rewritten pair of stages, and a refusal, are made once: a store opened later on the same
/// directory answers without asking again, and one that lost a stage's file makes the pair anew.
#[test]
fn a_rewritten_pair_is_kept_across_sessions() {
    let (v, f) = (words(include_bytes!("../../../../../../rdna/tests/data/corners_vs.spv")), words(include_bytes!("../../../../../../rdna/tests/data/corners_plain_fs.spv")));
    let dir = temp_dir("pair");
    let first = Store::open(Some(&dir), false);
    let made = first.msl_pair(7, || Ok((v.clone(), f.clone()))).unwrap();
    assert_eq!(first.msl_pair(8, || Err("no: \u{e9}".into())).unwrap_err(), "no: \u{e9}");
    first.flush();
    let later = Store::open(Some(&dir), false);
    let kept = later.msl_pair(7, || panic!("made again")).unwrap();
    assert_eq!((&kept.0.source, &kept.1.source), (&made.0.source, &made.1.source));
    assert_eq!((kept.0.stage as u32, kept.1.stage as u32), (made.0.stage as u32, made.1.stage as u32));
    assert_eq!(later.msl_pair(8, || panic!("asked again")).unwrap_err(), "no: \u{e9}");
    let gone = dir.join(later.dir().unwrap().file_name().unwrap()).join("msl").join(format!("{:016x}", Store::msl_key(&v, false)));
    std::fs::remove_file(gone).unwrap();
    let asked = std::cell::Cell::new(false);
    Store::open(Some(&dir), false).msl_pair(7, || { asked.set(true); Ok((v.clone(), f.clone())) }).unwrap();
    assert!(asked.get());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Cold (empty store), then warm in a new store opened on the same directory (no in-memory
/// state: as a new process): every stage's MSL from its file, every pipeline from the archive,
/// and faster.
#[test]
fn cold_then_warm_build_of_the_title_compute_stages() {
    let Some(stages) = title_compute_stages() else {
        eprintln!("store: no title capture; skipped");
        return;
    };
    let dir = temp_dir("warm");
    let cold = Store::open(Some(&dir), false);
    let t_cold = build_all(&cold, &stages);
    cold.flush();
    let sdir = cold.dir().unwrap().to_path_buf();
    assert_eq!(n(&cold, MSL_MADE), stages.len() as u64);
    assert_eq!(std::fs::read_dir(sdir.join("msl")).unwrap().count(), stages.len());
    assert!(sdir.join("pipelines.archive").exists() && sdir.join("keys").exists() && sdir.join("index").exists());
    let cold_compiled = n(&cold, ARCHIVE_MISS);
    drop(cold);
    let warm = Store::open(Some(&dir), false);
    assert!(warm.has('c', 0) && warm.has('c', stages.len() as u64 - 1) && !warm.has('g', 0), "keys kept");
    let t_warm = build_all(&warm, &stages);
    eprintln!(
        "store: {} compute stages, cold {t_cold:.2} s ({} pipelines compiled), warm {t_warm:.2} s ({} MSL from files, {} pipelines from the archive, {} compiled): {:.1}x",
        stages.len(),
        cold_compiled,
        n(&warm, MSL_FILE),
        n(&warm, ARCHIVE_HIT),
        n(&warm, ARCHIVE_MISS),
        t_cold / t_warm
    );
    assert_eq!(n(&warm, MSL_FILE), stages.len() as u64);
    assert_eq!(n(&warm, MSL_MADE), 0);
    assert_eq!(n(&warm, ARCHIVE_HIT), stages.len() as u64, "every pipeline from the archive");
    assert!(t_warm * 2.0 < t_cold, "warm {t_warm:.2} s, cold {t_cold:.2} s");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Garbage in every file: ignored (counted), rebuilt, written again, and read back next time.
#[test]
fn unreadable_files_are_ignored() {
    let vs = words(include_bytes!("../backend/gpu/render/draw_vs.spv"));
    let dir = temp_dir("corrupt");
    // The store's own directory, made by opening it once, then spoiled.
    let sdir = Store::open(Some(&dir), false).dir().unwrap().to_path_buf();
    let key = hash(&[&vs, &[0, shader::MSL_VERSION.0, shader::MSL_VERSION.1, shader::msl_variant(&vs)]]);
    std::fs::write(sdir.join("pipelines.archive"), b"not an archive at all").unwrap();
    std::fs::write(sdir.join("keys"), b"torn").unwrap();
    std::fs::write(sdir.join("msl").join(format!("{key:016x}")), b"RXMSL\0\0\x01 and then nonsense").unwrap();
    let s = Store::open(Some(&dir), false);
    assert!(n(&s, BAD_FILES) >= 2, "archive (in no index) and keys counted");
    assert!(!sdir.join("pipelines.archive").exists(), "an archive in no index is removed");
    let m = s.to_msl(&vs, false).unwrap();
    assert_eq!(m.stage, Stage::Vertex);
    assert_eq!(n(&s, MSL_MADE), 1, "the bad MSL file converted again");
    assert!(n(&s, BAD_FILES) >= 3);
    s.note('g', 7);
    s.flush();
    let again = Store::open(Some(&dir), false);
    assert!(again.has('g', 7));
    again.to_msl(&vs, false).unwrap();
    assert_eq!((n(&again, MSL_FILE), n(&again, BAD_FILES)), (1, 0));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Stores of another identity or schema are removed when this one opens; read-only leaves them.
#[test]
fn other_stores_are_removed() {
    let dir = temp_dir("others");
    std::fs::create_dir_all(dir.join("metal-0-00112233")).unwrap();
    std::fs::create_dir_all(dir.join("vulkan-thing")).unwrap();
    let _ = Store::open(Some(&dir), true);
    assert!(dir.join("metal-0-00112233").exists(), "read-only");
    let s = Store::open(Some(&dir), false);
    assert!(!dir.join("metal-0-00112233").exists());
    assert!(dir.join("vulkan-thing").exists(), "not ours");
    assert!(s.dir().unwrap().file_name().unwrap().to_string_lossy().starts_with(&format!("metal-{SCHEMA}-")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn msl_file_round_trip() {
    let vs = words(include_bytes!("../backend/gpu/render/draw_vs.spv"));
    let m = shader::to_msl(&vs).unwrap();
    let b = encode_msl(&m);
    let d = decode_msl(&b).unwrap();
    assert_eq!((d.source == m.source, d.stage, &d.entry, &d.layout, d.push_constants, d.local_size), (true, m.stage, &m.entry, &m.layout, m.push_constants, m.local_size));
    for cut in [0, 9, b.len() / 2, b.len() - 1] {
        assert!(decode_msl(&b[..cut]).is_none(), "truncated at {cut}");
    }
    let mut flipped = b.clone();
    flipped[b.len() / 2] ^= 0x40;
    assert!(decode_msl(&flipped).is_none(), "a flipped bit");
}

/// A library is taken from its file by a store opened later (as a new process), its function in
/// it and its pipeline found in the archive; a damaged file is compiled again and replaced.
#[test]
fn libraries_are_kept() {
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void kept(device uint* b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] = i * 7u; }";
    let o = MTLCompileOptions::new();
    let dir = temp_dir("lib");
    let build = |s: &Store| {
        let l = s.library(src, "kept", &o).unwrap();
        let f = l.newFunctionWithName(&NSString::from_str("kept")).unwrap();
        s.compute_pipeline(hash_bytes(&[src.as_bytes(), b"kept"]), &f).unwrap();
    };
    let a = Store::open(Some(&dir), false);
    build(&a);
    a.flush();
    let file = a.dir().unwrap().join("lib").join(format!("{:016x}", hash_bytes(&[src.as_bytes()])));
    let saved = std::fs::read(&file).expect("the library's file");
    let b = Store::open(Some(&dir), false);
    assert!(b.holds(src, "kept") && !b.holds("another", "kept"));
    build(&b);
    assert_eq!((n(&b, ARCHIVE_HIT), n(&b, ARCHIVE_MISS), n(&b, WRITTEN), n(&b, BAD_FILES)), (1, 0, 0, 0), "library from its file, pipeline from the archive");
    std::fs::write(&file, b"not a library").unwrap();
    let c = Store::open(Some(&dir), false);
    build(&c);
    assert_eq!((n(&c, BAD_FILES), n(&c, WRITTEN)), (1, 1));
    assert_eq!(std::fs::read(&file).unwrap().len(), saved.len(), "written again");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A program the compiler gave up on is known in later sessions, by how many it was in.
#[test]
fn refused_programs_are_kept_by_session() {
    let root = temp_dir("refused");
    for session in 0..2 {
        let s = Store::open(Some(&root), false);
        assert_eq!(s.refusals().get(&0xAB).map_or(0, |r| r.0), session);
        s.refuse(0xAB, "Internal compiler\nerror");
    }
    let read_only = Store::open(Some(&root), true);
    read_only.refuse(0xAB, "not noted");
    assert_eq!(read_only.refusals(), [(0xAB, (2, "Internal compiler error".to_string()))].into());
    let _ = std::fs::remove_dir_all(&root);
}

/// A pipeline built from an older translator's output is not one the store holds: its record is of
/// the translator too, and stable for the same one.
#[test]
fn built_pipelines_are_recorded_by_translator() {
    assert_eq!(super::made_by(7, "a"), super::made_by(7, "a"));
    assert_ne!(super::made_by(7, "a"), super::made_by(7, "b"));
    assert_ne!(super::made_by(7, "a"), super::made_by(8, "a"));
    let s = Store::open(None, false);
    s.note('c', 7);
    assert!(s.has('c', 7) && !s.has('g', 7) && !s.has('c', 8));
}
