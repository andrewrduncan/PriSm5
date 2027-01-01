//! Read-only census of recorded primitive shaders; never initializes the card.
use super::*;
use std::collections::BTreeSet;

#[test]
#[ignore = "requires DS_NGG_CENSUS_FILES, a title-tab-code-file manifest"]
fn ngg_triangles_in_stored_graphics() {
    let manifest = std::env::var("DS_NGG_CENSUS_FILES").expect("DS_NGG_CENSUS_FILES");
    let manifest = std::fs::read_to_string(manifest).expect("read census manifest");
    // Only keep classification across stores, not every decoded program or its words.
    let mut decoded = HashMap::<u64, Option<(bool, bool)>>::new();
    let mut stores = 0;
    for line in manifest.lines().filter(|s| !s.is_empty()) {
        let (title, path) = line.split_once('\t').expect("title-tab-path");
        let path = std::path::Path::new(path);
        let before = std::fs::metadata(path).unwrap();
        let (codes, passed, bad) = parse_codes(&std::fs::read(path).unwrap());
        let mut primitive = BTreeSet::new();
        let mut culling = BTreeSet::new();
        let mut decode_errors = 0;
        for (&h, code) in &codes {
            let kind = decoded.entry(h).or_insert_with(|| {
                super::super::shaders::decode_named(code, h).ok().map(|i| (
                    rdna::translate::mesh::makes_primitives(&i),
                    rdna::translate::mesh::culls_primitives(&i),
                ))
            });
            match kind {
                Some((p, c)) => { if *p { primitive.insert(h); } if *c { culling.insert(h); } }
                None => decode_errors += 1,
            }
        }
        let txt = path.with_extension("txt");
        let text = std::fs::read_to_string(&txt).ok();
        let (mut rows, mut invalid, mut missing) = (0, 0, 0);
        let mut unfused_tri = BTreeSet::new();
        let mut legacy_tri = BTreeSet::new();
        let mut fused_tri = BTreeSet::new();
        let mut mesh_tri = BTreeSet::new();
        for line in text.as_deref().unwrap_or("").lines().filter_map(|s| s.strip_prefix("G ")) {
            rows += 1;
            let Some(r) = parse_gfx(line) else { invalid += 1; continue };
            if !codes.contains_key(&r.vs) { missing += 1; continue }
            if r.state.rect || r.state.topology_class != 2 || !culling.contains(&r.vs) { continue }
            let exact = r.vs_seen.exact.as_deref().and_then(Spec::from_words);
            if r.vs_seen.fused.is_some() || exact.as_ref().is_some_and(|s| s.fused_back != 0) {
                fused_tri.insert(r.vs);
            } else if let Some(spec) = exact {
                unfused_tri.insert(r.vs);
                if spec.ngg_mesh { mesh_tri.insert(r.vs); }
            } else {
                legacy_tri.insert(r.vs);
            }
        }
        let after = std::fs::metadata(path).unwrap();
        println!("NGG_CENSUS {}", serde_json::json!({
            "title": title, "path": path, "bytes": before.len(),
            "changed_during_read": before.len() != after.len() || before.modified().ok() != after.modified().ok(),
            "codes": codes.len(), "passed_bytes": passed, "bad_headers": bad,
            "decode_errors": decode_errors, "text_present": text.is_some(),
            "gfx_rows": rows, "invalid_gfx_rows": invalid, "gfx_missing_code": missing,
            "primitive": primitive, "culling": culling, "unfused_tri": unfused_tri,
            "legacy_tri": legacy_tri, "fused_tri": fused_tri, "already_mesh_tri": mesh_tri,
        }));
        stores += 1;
    }
    assert!(stores > 0, "empty census");
}
