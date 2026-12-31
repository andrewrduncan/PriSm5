//! `prism5 --compile-bench <min instructions> <max programs>`: how long the
//! driver takes to compile the learned compute programs' pipelines (the
//! first-visit freezes of 2026-10-23: the title's particle programs took
//! 6-12.8 s each). Each program kept in the shader-spec store
//! (`gpu::precompile`) with at least that many instructions, the largest
//! first, is translated for its first learned spec and its pipeline created
//! with the driver's shader cache bypassed (a session nonce in the module,
//! as `DS_SPIRV_NONCE=1`), one at a time on this thread; per program its
//! code hash, instructions, SPIR-V words and the translation and compile
//! times, then the slowest. `DS_CB_HASHES=<hex,...>` takes only those
//! programs; `DS_CB_SPV=<dir>` writes each module as `<hash>.spv` (as
//! translated, without the nonce). Tunables (`DS_*`) change translations as
//! in a run.

use std::time::Instant;

pub(crate) const PREPARATION_ENV: &[&str] = &[
    "DS_PLAIN_MODES", "DS_MAX_RECONV", "DS_NAN_PRESERVE", "DS_PER_LANE", "DS_SG_APPENDS",
    "DS_MARKS_PART", "DS_IMG_DIM_INST", "DS_FMT_SEED", "DS_FMT_RT_ONLY",
    "DS_PIPELINE_BINARIES", "DS_PB_NO_INTERNAL", "DS_PIPELINE_STATS", "DS_PUSH_DESC",
    "DS_SUBGROUP32", "DS_BARY_GS", "DS_GPU_COMPAT", "DS_OUTPUT_SIZE", "DS_RENDER_SIZE",
    "DS_WAIT_IDLE", "DS_PIXEL_INTERLOCK",
    "DS_BATCH_CS",
    "DS_BVH_MISS",
    "DS_CUBE_TABLES",
    "DS_DEPTH_SIDE",
    "DS_DUAL_SOURCE",
    "DS_GPU_DATA_LOADS",
    "DS_GPU_LENGTHS",
    "DS_GPU_PERDRAW",
    "DS_GPU_VSHARP",
    "DS_GPU_VSHARPS",
    "DS_IMAGE_DIM_KEYS",
    "DS_KEEP_SEVERAL",
    "DS_TABLE_DIM_KEYS",
    "DS_LOCKSTEP_FREE",
    "DS_LOCKSTEP_HASHES",
    "DS_LOD_CS",
    "DS_LOD_CS_WAIT",
    "DS_LOD_LATE",
    "DS_LOD_SKIP",
    "DS_LOD_STATS",
    "DS_NULL_FMT",
    "DS_NULL_SHAPE",
    "DS_ODD_NULL",
    "DS_NGG_TRIS",
    "DS_PARTIAL_GROUPS",
    "DS_PAIR_WAVES",
    "DS_PICKED_WRITES",
    "DS_RUNTIME_BUFFER_WRITES",
    "DS_UNBATCH_TESS_MORPH_INTERIOR",
    "DS_VS_OUTLIER",
    "DS_VS_OUTLIER_LOW",
    "DS_BATCH_CS_ONLY",
    "DS_BATCH_CS_SKIP",
    "DS_RT_HW",
    "DS_TR_SET",
    "DS_RAY_WALK",
    "DS_SGPR_PC",
    "DS_SGPR_UBO",
    "DS_LEARN_TABLES",
    "DS_PREP_POOL",
    "DS_LEAN",
    "DS_LEAN_EXPR",
    "DS_LEAN_PAIR",
    "DS_LEAN_POS",
    "DS_LEAN_RUNTIME",
    "DS_GS_MESH",
    "DS_NOOP_PS",
    "DS_RAYS",
    "DS_TESS",
    "DS_WRITE_MARKS",
    "DS_CMP_EMULATE",
    "DS_REG_VARS", "DS_RELATIVE_MIXED",
    "DS_MARKS_LEAN",
    "DS_MARK_TOUCH",
    "DS_TR_BALLAST",
    "DS_OPEN_GROW",
    "DS_EARLY_AUTO",
];

/// Player choices that can change shader specs or the pipeline creation contract.
pub(crate) fn preparation_switch(key: &str) -> bool {
    PREPARATION_ENV.contains(&key) || super::trcache::TRANSLATOR_ENV.contains(&key) || key.starts_with("RDNA_")
}

fn preparation_selectors() -> Vec<(String, String)> {
    let mut vars: Vec<_> = std::env::vars().filter(|(k, _)| preparation_switch(k)
        || matches!(k.as_str(), "VK_DRIVER_FILES" | "VK_ICD_FILENAMES" | "MESA_VK_DEVICE_SELECT" | "AMD_VULKAN_ICD")
        || k.starts_with("RADV_")).collect();
    vars.sort();
    vars
}

/// `DS_CB_GUESS=1`: no compiles; every learned compute program's spec
/// guessed as from its shader object (`shaders::guess_compute_spec`, with
/// its learned RSRC2 and thread-group size) and compared with what its
/// dispatches used, overall and for the engine's own shaders
/// (coredata/enginesupport/shaders); typed buffers' formats by access.
/// A `Debug` string's top-level fields (`Name { a: .., b: .. }`: each `a: ..`), nested braces
/// and brackets kept whole.
fn top_fields(d: &str) -> Vec<String> {
    let Some(start) = d.find('{') else { return vec![d.to_string()] };
    let body = &d[start + 1..d.len().saturating_sub(1)];
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0i32);
    for ch in body.chars() {
        match ch {
            '{' | '[' | '(' => depth += 1,
            '}' | ']' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(cur.trim().to_string());
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(ch);
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn guess_report(src: &dsconfig::zar::Source) -> i32 {
    use rdna::translate::ResSpec;
    use std::collections::HashMap;
    // (Specs depend on the device's features.)
    if let Err(e) = crate::gpu::hal::init() {
        crate::error!("guess report: Vulkan: {e}");
        return 2;
    }
    // The engine's programs by code hash: their directory.
    let mut engine: HashMap<u64, String> = HashMap::new();
    let mut stack: Vec<(String, Option<String>)> = vec![(super::particles::ENGINE_SHADERS.to_string(), None)];
    let mut files = 0;
    while let Some((d, top)) = stack.pop() {
        for e in src.list(&d).unwrap_or_default() {
            let p = format!("{d}/{}", e.name);
            if e.dir {
                let name = top.clone().unwrap_or_else(|| e.name.clone());
                stack.push((p, Some(name)));
            } else if super::particles::has_ext(&e.name, "csdr") {
                files += 1;
                if let Some(v) = src.read(&p).ok().and_then(|b| super::particles::bundle_programs(&b)) {
                    let dir = top.clone().unwrap_or_default();
                    engine.extend(v.iter().filter(|x| x.stage == 0).map(|x| (x.hash, dir.clone())));
                }
            }
        }
    }
    // The particle bundles' programs (compiled at their first dispatch: a
    // guess at level load would have them ready).
    let mut particle: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let pdir = super::particles::PARTICLE_SHADERS;
    for e in src.list(pdir).unwrap_or_default() {
        if let Some(v) = src.read(&format!("{pdir}/{}", e.name)).ok().and_then(|b| super::particles::bundle_programs(&b)) {
            particle.extend(v.iter().map(|x| x.hash));
        }
    }
    // Per engine directory: [specs, equal, format-only, different], and
    // the same for programs binding no image and no typed buffer.
    let mut by_dir: HashMap<String, [u64; 4]> = HashMap::new();
    let mut plain = [0u64; 4];
    crate::info!("guess report: {} engine compute programs in {files} engine shader files", engine.len());
    // [specs, equal, format-only, other] overall, for engine programs and
    // for particle programs.
    let mut n = [[0u64; 4]; 3];
    let mut other_why: HashMap<&'static str, u64> = HashMap::new();
    // Field by field (`Spec`'s top-level fields that differ, guess -> learned), with the
    // preparation's variant rule applied to the guess first (`precompile_all`: LOD statistics
    // off where a dispatch prepares without them).
    let mut fields: HashMap<String, u64> = HashMap::new();
    let mut examples: Vec<String> = Vec::new();
    // The differences in detail: (guess -> learned) image dimensions and
    // classes, and the resource kinds when their counts differ.
    let mut pairs: HashMap<String, u64> = HashMap::new();
    // The same by the programs' origin (particle bundles, engine, other).
    let mut pairs_by: HashMap<String, u64> = HashMap::new();
    // Format-accessed buffers: access pattern -> (format, dst_sel) -> count.
    let mut by_access: HashMap<String, HashMap<(u8, u16), u64>> = HashMap::new();
    let mut engine_learned = 0;
    // Engine specs not equal to the guess: [equal to one of its image-dimension variants, equal
    // to the guess with the LOD rule applied].
    let mut var_equal = [0u64; 5];
    for (h, code, specs) in super::precompile::learned_compute() {
        let Ok(insts) = super::shaders::decode_named(&code, h) else { continue };
        super::shaders::note_program(&code, &insts, h);
        let is_engine = engine.contains_key(&h);
        engine_learned += is_engine as u64;
        for spec in &specs {
            let plan = rdna::analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, false, false);
            let guess = super::shaders::guess_compute_spec(0, &insts, &plan, h, spec.cs_rsrc2, spec.cs_local_size, None);
            let mut actual = spec.clone();
            actual.code_base = guess.code_base;
            // (Keyed as a preparation keys it now.)
            super::shaders::key_learned_spec(h, &insts, &plan, &mut actual);
            {
                let mut g = guess.clone();
                if g.lod_stats && !g.batched && super::shaders::cs_lod_rotation() && !actual.lod_stats {
                    g.lod_stats = false;
                    g.lod_lean = false;
                }
                if g != actual {
                    let (a, b) = (format!("{g:?}"), format!("{actual:?}"));
                    for (fa, fb) in top_fields(&a).iter().zip(top_fields(&b).iter()) {
                        if fa != fb {
                            let name = fa.split(':').next().unwrap_or("?").trim().to_string();
                            *fields.entry(name.clone()).or_default() += 1;
                            if examples.len() < 12 {
                                examples.push(format!("{h:#018x} {name}: {} -> {}", fa.chars().take(160).collect::<String>(), fb.chars().take(160).collect::<String>()));
                            }
                        }
                    }
                }
            }
            let class = if guess == actual {
                1
            } else {
                let mut g2 = guess.clone();
                let mut fmt_only = g2.resources.len() == actual.resources.len();
                if fmt_only {
                    for (r, (a, b)) in g2.resources.iter_mut().zip(&actual.resources).enumerate() {
                        match (&*a, b) {
                            (ResSpec::Buffer { .. }, ResSpec::Buffer { format, dst_sel }) => {
                                if a != b {
                                    // The buffer's format accesses, as a key.
                                    let mut names: Vec<&str> = insts.iter().filter(|i| plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)).filter_map(|i| i.name()).filter(|n| n.contains("_format_")).collect();
                                    names.sort();
                                    names.dedup();
                                    *by_access.entry(names.join("+")).or_default().entry((*format, *dst_sel)).or_default() += 1;
                                }
                                *a = b.clone();
                            }
                            (ResSpec::Image { dim: d1, class: c1, depth: z1, .. }, ResSpec::Image { dim: d2, class: c2, depth: z2, .. }) => {
                                let tag = if particle.contains(&h) { "particle" } else if engine.contains_key(&h) { "engine" } else { "other" };
                                if d1 != d2 {
                                    *other_why.entry("an image's dimension").or_default() += 1;
                                    *pairs.entry(format!("dim {d1:?} -> {d2:?}")).or_default() += 1;
                                    *pairs_by.entry(format!("{tag}: dim {d1:?} -> {d2:?}")).or_default() += 1;
                                } else if c1 != c2 {
                                    *other_why.entry("an image's class").or_default() += 1;
                                    *pairs.entry(format!("class {c1:?} -> {c2:?}")).or_default() += 1;
                                    *pairs_by.entry(format!("{tag}: class {c1:?} -> {c2:?}")).or_default() += 1;
                                    // (The image instructions on that resource.)
                                    let mut ops: Vec<&str> = insts.iter().filter(|i| i.enc == rdna::Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)).filter_map(|i| i.name()).collect();
                                    ops.sort();
                                    ops.dedup();
                                    *pairs_by.entry(format!("{tag}: class {c1:?} -> {c2:?} by [{}]", ops.join(" "))).or_default() += 1;
                                    // And for the ones guessed right, the same key with their class.
                                }
                                if c1 == c2 && d1 == d2 && matches!(c2, rdna::translate::NumClass::Float) && tag == "engine" {
                                    let mut ops: Vec<&str> = insts.iter().filter(|i| i.enc == rdna::Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)).filter_map(|i| i.name()).collect();
                                    ops.sort();
                                    ops.dedup();
                                    *pairs_by.entry(format!("{tag}: Float right by [{}]", ops.join(" "))).or_default() += 1;
                                }
                                if d1 != d2 || c1 != c2 {
                                } else if z1 != z2 {
                                    *other_why.entry("an image's depth view").or_default() += 1;
                                }
                            }
                            _ => {}
                        }
                    }
                    fmt_only = g2 == actual;
                }
                if fmt_only {
                    2
                } else {
                    if g2.resources.len() != actual.resources.len() {
                        // (Another learned spec of the program with the
                        // plan's count: this one an older build's.)
                        let stale = specs.iter().any(|o| o.resources.len() == g2.resources.len());
                        *other_why.entry(if stale { "resource count (another spec of the program has the plan's)" } else { "resource count" }).or_default() += 1;
                        let kinds = |v: &[ResSpec]| v.iter().map(|r| match r { ResSpec::Buffer { .. } => 'b', ResSpec::Image { .. } => 'i', ResSpec::Sampler => 's', ResSpec::TexelSampler => 't', ResSpec::Global => 'g', ResSpec::ResidentImage { .. } => 'h' }).collect::<String>();
                        *pairs.entry(format!("resources {} -> {}", kinds(&g2.resources), kinds(&actual.resources))).or_default() += 1;
                    } else if g2.wave64 != actual.wave64 {
                        *other_why.entry("wave64").or_default() += 1;
                    }
                    3
                }
            };
            for (k, on) in [(0, true), (1, is_engine), (2, particle.contains(&h))] {
                if on {
                    n[k][0] += 1;
                    n[k][class] += 1;
                }
            }
            if class != 1 && is_engine {
                let mut g = guess.clone();
                if g.lod_stats && !g.batched && super::shaders::cs_lod_rotation() && !actual.lod_stats {
                    g.lod_stats = false;
                    g.lod_lean = false;
                }
                // (Typed buffers' formats are read at run time: those differences match.)
                let norm = |s: &rdna::translate::Spec| {
                    let mut s = s.clone();
                    if s.resources.len() == actual.resources.len() {
                        for (a, b) in s.resources.iter_mut().zip(&actual.resources) {
                            if matches!((&*a, b), (ResSpec::Buffer { .. }, ResSpec::Buffer { .. })) {
                                *a = b.clone();
                            }
                        }
                    }
                    s
                };
                if norm(&g) == actual {
                    var_equal[1] += 1;
                } else if super::shaders::guess_dim_variants(&g, if super::shaders::dim_by_instructions() { let (a, b) = super::shaders::d2_resources(&insts, &plan); a | b } else { 0 }).iter().any(|v| norm(v) == actual) {
                    var_equal[0] += 1;
                } else if g.resources.len() == actual.resources.len() {
                    // Upper bounds: the guess with every image's dimension as learned, then also
                    // its depth view, then also its class.
                    let mut u = norm(&g);
                    let set = |u: &mut rdna::translate::Spec, k: u8| {
                        for (a, b) in u.resources.iter_mut().zip(&actual.resources) {
                            if let (ResSpec::Image { dim, depth, class, .. }, ResSpec::Image { dim: d2, depth: z2, class: c2, .. }) = (a, b) {
                                match k {
                                    0 => *dim = *d2,
                                    1 => *depth = *z2,
                                    _ => *class = *c2,
                                }
                            }
                        }
                    };
                    for k in 0..3u8 {
                        set(&mut u, k);
                        if u == actual {
                            var_equal[2 + k as usize] += 1;
                            break;
                        }
                    }
                }
            }
            if let Some(dir) = engine.get(&h) {
                let e = by_dir.entry(dir.clone()).or_default();
                e[0] += 1;
                e[class] += 1;
                // No image and no typed (format) buffer access: the spec is
                // the code's own (formats and image setups come from the
                // title's descriptors at run time).
                let typed = insts.iter().any(|i| i.name().is_some_and(|n| n.contains("_format_")));
                let images = actual.resources.iter().any(|r| matches!(r, ResSpec::Image { .. }));
                if !typed && !images {
                    plain[0] += 1;
                    plain[class] += 1;
                }
            }
        }
    }
    for (k, what) in [(0, "all learned"), (1, "engine"), (2, "particle bundles")] {
        crate::info!("guess report ({what}): {} specs: guess equal {}, equal but for typed buffers' formats {}, different {}", n[k][0], n[k][1], n[k][2], n[k][3]);
    }
    crate::info!("guess report: {engine_learned} of the learned programs are the engine's; other differences: {other_why:?}");
    {
        let progs = bundle_compute(src);
        let engine_variants: usize = progs.iter().map(|p| p.2.len() - 1).sum();
        crate::info!("guess report: the preparation would make {} compute pipelines' specs ({} of them variants of the guess)", progs.iter().map(|p| p.2.len()).sum::<usize>(), engine_variants);
    }
    crate::info!("guess report (engine): of the specs not equal to the guess, {} equal one of its image-dimension variants (`shaders::guess_dim_variants`), {} the guess with the LOD rule and typed buffers' formats; of the rest, equal with the learned image dimensions {}, also their depth views {}, also their classes {}", var_equal[0], var_equal[1], var_equal[2], var_equal[3], var_equal[4]);
    let mut fv: Vec<_> = fields.into_iter().collect();
    fv.sort_by(|a, b| b.1.cmp(&a.1));
    crate::info!("guess report: fields that differ after the preparation's variant rule (count): {fv:?}");
    for e in &examples {
        crate::info!("guess report: example {e}");
    }
    let mut pv: Vec<(&String, &u64)> = pairs.iter().collect();
    pv.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    crate::info!("guess report: differences in detail (guess -> learned): {}", pv.iter().take(24).map(|(k, c)| format!("{k} {c}")).collect::<Vec<_>>().join(", "));
    let mut pb: Vec<(&String, &u64)> = pairs_by.iter().collect();
    pb.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    crate::info!("guess report: image differences by origin (guess -> learned): {}", pb.iter().take(30).map(|(k, c)| format!("{k} {c}")).collect::<Vec<_>>().join(", "));
    crate::info!("guess report (engine programs binding no image and no typed buffer): {} specs: equal {}, format-only {}, different {}", plain[0], plain[1], plain[2], plain[3]);
    let mut dirs: Vec<(&String, &[u64; 4])> = by_dir.iter().collect();
    dirs.sort_by(|a, b| b.1[0].cmp(&a.1[0]).then(a.0.cmp(b.0)));
    let parts: Vec<String> = dirs.iter().map(|(d, x)| format!("{d} {}/{}/{}/{}", x[0], x[1], x[2], x[3])).collect();
    crate::info!("guess report by engine directory (specs/equal/format-only/different): {}", parts.join(", "));
    let mut keys: Vec<(&String, &HashMap<(u8, u16), u64>)> = by_access.iter().collect();
    keys.sort_by_key(|(_, m)| std::cmp::Reverse(m.values().sum::<u64>()));
    let (mut all, mut top) = (0u64, 0u64);
    for (k, m) in keys {
        let mut v: Vec<(&(u8, u16), &u64)> = m.iter().collect();
        v.sort_by_key(|(_, c)| std::cmp::Reverse(**c));
        let total: u64 = m.values().sum();
        all += total;
        top += *v[0].1;
        let list: Vec<String> = v.iter().take(4).map(|((f, d), c)| format!("{f}/{d:#x} {c}")).collect();
        crate::info!("    {k}: {total} ({})", list.join(", "));
    }
    crate::info!("guess report: the most frequent format of each access pattern would be right for {top} of {all} typed buffers");
    0
}

/// RSRC2, the thread-group size and the dispatch modifier a compute shader object holds, as a
/// shader file stores it (its SH register pairs; pointers self-relative
/// until `sceAgcCreateShader` relocates them: `hle::libs::agc::shader`).
fn object_regs(o: &[u8]) -> Option<(u32, [u32; 3], u32)> {
    let rd32 = |at: usize| o.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let rd64 = |at: usize| o.get(at..at + 8).map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]));
    // (Magic "1234", version 0x18; SH registers at 0x20, their count at 0x5C.)
    if rd32(0)? != 0x3433_3231 || rd32(4)? != 0x18 {
        return None;
    }
    let rel = rd64(0x20)?;
    if rel == 0 {
        return None;
    }
    let regs = 0x20usize.checked_add(usize::try_from(rel).ok()?)?;
    let n = *o.get(0x5C)? as usize;
    let (mut rsrc2, mut t) = (None, [1u32; 3]);
    for k in 0..n {
        let e = regs + 8 * k;
        let (r, v) = (rd32(e)?, rd32(e + 4)?);
        match r {
            0x213 => rsrc2 = Some(v),
            0x207..=0x209 => t[(r - 0x207) as usize] = (v & 0xFFFF).max(1),
            _ => {}
        }
    }
    // (The special registers' dispatch modifier, `hle::libs::agc::shader::specials`; 0: none.)
    let modifier = rd64(0x28).filter(|&r| r != 0).and_then(|r| 0x28usize.checked_add(usize::try_from(r).ok()?)?.checked_add(0x10)).and_then(rd32).unwrap_or(0);
    Some((rsrc2?, t, modifier))
}

/// The compute programs of the game's shader files (`DS_CB_BUNDLES`), each
/// with the spec guessed from its shader object, once per code hash.
fn bundle_compute(src: &dsconfig::zar::Source) -> Vec<(u64, std::sync::Arc<Vec<u32>>, Vec<rdna::translate::Spec>)> {
    let sample: u64 = std::env::var("DS_CB_SAMPLE").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(1);
    bundle_compute_sampled(src, sample)
}

/// The programs a preparation's fingerprint translates: one in this many by code hash (~65 of
/// the game's 8,233 compute programs; one in 509, ~16, until 2026-11-21 night, when a change to
/// the translator outside those 16 would have left stale pipelines taken as prepared; the check
/// is cached since, `translation_fingerprint_cached`, so the larger sample costs its first run
/// a second or two).
const FINGERPRINT_SAMPLE: u64 = 127;

/// The preparation's rules (the guessed specs, `shaders::guess_compute_spec`, and the variants
/// made): raised whenever they change, since the fingerprint's sample may not show it (2: an
/// image only loaded from guessed Uint by its words' first uses, 2026-11-13; 3: the engine
/// programs' image-dimension variants, `shaders::guess_dim_variants`, 2026-11-13; 4: their
/// depth-view variants too, 2026-11-13; 5: specs as a hosted session makes them,
/// `fe2::specs_as_hosted`, 2026-11-13; 6: the materials' shader bundles too, 2026-11-13; 7:
/// written 3D images as 2D, `shaders::guess_d3_variant`, 2026-11-13; 8: compute images bound
/// 2D or as 2D arrays keyed by their instructions' dimension, `shaders::d2_resources`, and every
/// combination of up to three compared images' depth views, 2026-11-15; 9: programs noted in
/// the special-mode lists before their guess, `shaders::note_program`, 2026-11-15 night; 10: the
/// spec flag word's bits from 40 up as they are now, `Learn::Pools` 41 and `bvh_hw` 42, after
/// branches had used them otherwise, 2026-12-19).
///
/// Also raised by every change of the analysis that alters a program's resource list
/// (`rdna::analysis::Plan::resources`: their number, order or kinds): exact key specs (`K` lines)
/// and graphics recipes (`G` lines, since 2026-12-25) record resource lists and carry this number;
/// records of another number are passed. Recipes recorded before they carried it are tried, and
/// one whose resources no plan of its program takes is marked dead (`precompile::mark_if_unfit`):
/// 225 of NBA's 1464 recipes failed at every start until then.
pub(crate) const PREPARATION_RULES: u32 = 10;

/// The translation fingerprint of the prepared shaders: a sample of the game's compute
/// programs (`FINGERPRINT_SAMPLE`) translated as `precompile_all` translates them, their
/// SPIR-V hashed. A port update that changes translations changes it; the prepared pipelines
/// then no longer match (the store takes a binary only for the SPIR-V it was made from), so
/// the launcher asks for another preparation (`prepared.txt`'s `translation`).
pub fn translation_fingerprint(src: &dsconfig::zar::Source) -> Result<String, String> {
    // (Specs depend on the device's features.)
    crate::gpu::hal::init().map_err(|e| format!("GPU device: {e}"))?;
    let progs = bundle_compute_sampled(src, FINGERPRINT_SAMPLE);
    if progs.is_empty() {
        return Err("no compute programs found in the game's shader files".into());
    }
    let mut items: Vec<(u64, u64)> = progs
        .into_iter()
        .filter_map(|(h, code, specs)| {
            let mut spec = specs.into_iter().next()?;
            if spec.lod_stats && !spec.batched && super::shaders::cs_lod_rotation() {
                spec.lod_stats = false;
                spec.lod_lean = false;
            }
            let Ok(tr) = super::shaders::translate_code_unkept(&code, h, spec) else {
                FP_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return None;
            };
            Some((h, super::shaders::hash_words(&tr.spirv())))
        })
        .collect();
    items.sort_unstable();
    let fp = items.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, &(h, s)| ((a ^ h).wrapping_mul(0x100_0000_01b3) ^ s).wrapping_mul(0x100_0000_01b3));
    // (Modules declaring maximal reconvergence, `vk::max_reconvergence`, are other code: a store
    // prepared without it is prepared again. Devices without it keep their fingerprints.)
    let fp = if crate::gpu::hal::translation().max_reconvergence { (fp ^ 0x4d52_4331).wrapping_mul(0x100_0000_01b3) } else { fp };
    // (So are modules declaring NaN, infinity and signed-zero preservation, `vk::nan_preserve`.)
    let fp = if crate::gpu::hal::translation().nan_preserve() { (fp ^ 0x4e50_5631 ^ crate::gpu::hal::translation().nan_preserve_widths as u64).wrapping_mul(0x100_0000_01b3) } else { fp };
    let rev=super::precompile::shared::loading::revision();
    let suffix=if rev==0{String::new()}else{format!("-s{rev:016x}")};
    Ok(format!("{fp:016x}-{}-r{PREPARATION_RULES}{suffix}", items.len()))
}

/// The game's shader bundle files the compute programs come from, in the order they are read:
/// the particles' bundles, then the engine's tree before the materials' (a stack), so that a
/// program in both is the engine's and gets its image variants.
fn shader_bundle_files(src: &dsconfig::zar::Source) -> Vec<(String, dsconfig::zar::DirEntry)> {
    shader_bundle_files_with_graphics(src,false)
}
fn shader_bundle_files_with_graphics(src:&dsconfig::zar::Source,include_graphics:bool)->Vec<(String,dsconfig::zar::DirEntry)> {
    let mut files: Vec<(String, dsconfig::zar::DirEntry)> = Vec::new();
    let pdir = super::particles::PARTICLE_SHADERS;
    files.extend(src.list(pdir).unwrap_or_default().into_iter().map(|e| (format!("{pdir}/{}", e.name), e)));
    // The engine's shaders, and the materials' bundles (their compute programs: 58% of a prepared
    // first session's remaining misses, 2026-11-13; a material's `_trinity` bundle repeats its
    // other one's programs, left out).
    let materials = "materials/!cookedshaders";
    let mut stack = vec![materials.to_string(), super::particles::ENGINE_SHADERS.to_string()];
    while let Some(d) = stack.pop() {
        let in_materials = d == materials || d.starts_with(&format!("{materials}/"));
        for e in src.list(&d).unwrap_or_default() {
            let p = format!("{d}/{}", e.name);
            if e.dir {
                stack.push(p);
            } else if include_graphics || !(in_materials && std::path::Path::new(&e.name).file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_trinity"))) {
                files.push((p, e));
            }
        }
    }
    files
}

/// `translation_fingerprint` through its cache (`<dir>/fingerprint.txt`): the fingerprint last
/// computed and what it holds for, this program's `build`, the card and driver, the preparation's
/// rules and the shader bundles' names, sizes and write times. Computing it reads every bundle
/// (12,860 files, 265 MiB) to sample one program in 509, which a slow drive, a virus scanner or a
/// cold file cache can stretch past the check's 60 s watch, leaving the store untrusted at every
/// launcher start (the review of 2026-11-21 night); listing the files takes a fraction of that.
pub fn translation_fingerprint_cached(src: &dsconfig::zar::Source, dir: Option<&std::path::Path>, build: &str) -> Result<String, String> {
    crate::gpu::hal::init().map_err(|e| format!("GPU device: {e}"))?;
    let id = crate::gpu::hal::identity();
    let driver = id.driver;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x100_0000_01b3);
        }
    };
    // (The game's files: in an archive every file has the archive's write time.)
    for (f, e) in shader_bundle_files(src).iter().filter(|(p, _)| super::particles::has_ext(p, "csdr")) {
        mix(f.as_bytes());
        mix(&e.size.to_le_bytes());
        let t = e.modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        mix(&t.to_le_bytes());
    }
    // (Maximal reconvergence changes the fingerprint, `translation_fingerprint`: a key of its own
    // when it is on, the keys without it as they were.)
    let mr = if crate::gpu::hal::translation().max_reconvergence { " mr" } else { "" };
    let np = if crate::gpu::hal::translation().nan_preserve() { " np" } else { "" };
    let rev=super::precompile::shared::loading::revision();
    let suffix=if rev==0{String::new()}else{format!(" s{rev:016x}")};
    let key = format!("{build} {} {driver} r{PREPARATION_RULES} {h:016x}{mr}{np}{suffix}", id.name);
    let file = dir.map(|d| d.join("fingerprint.txt"));
    if let Some(t) = file.as_ref().and_then(|f| std::fs::read_to_string(f).ok()) {
        let get = |k: &str| t.lines().find_map(|l| l.strip_prefix(k).map(|v| v.trim().to_string()));
        if get("key = ").as_deref() == Some(key.as_str()) {
            if let Some(fp) = get("translation = ").filter(|v| !v.is_empty()) {
                crate::info!("translation fingerprint: from its cache (the same build, card, driver and shader files)");
                return Ok(fp);
            }
        }
    }
    FP_MISSES.store(0, std::sync::atomic::Ordering::Relaxed);
    let fp = translation_fingerprint(src)?;
    // (Kept only when whole: a shader file that could not be read, or a sampled program that did
    // not translate, makes a fingerprint the markers' own (made afresh) would not match, and a
    // cached one would say "the game was updated" after every preparation; the review of
    // 2026-11-21 night.)
    let misses = FP_MISSES.load(std::sync::atomic::Ordering::Relaxed);
    if misses > 0 {
        crate::warn!("translation fingerprint: {misses} shader files or sampled programs could not be read or translated: not cached");
    } else if let Some(f) = file {
        let _ = std::fs::write(&f, format!("# The translation fingerprint and what it holds for (the game's check, 2026-11-21 night)\nkey = {key}\ntranslation = {fp}\n"));
    }
    Ok(fp)
}

/// Shader files not read and sampled programs not translated in the last fingerprint
/// (`translation_fingerprint_cached`).
static FP_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The translation keys of the listed versions with a record of use (`precompile::keyed_specs`). The
/// launcher's preparation built every version as a guess, so one too large for a guess
/// (`admission::SAFE_WORDS`) was put off in every preparation, however much memory was free; beside the
/// game it found too little, and the title went without it (Ghost of Yotei, 2026-12-30: one program put
/// off 120 times in one start). The memory rules hold for a proven version as for any other.
/// `DS_PREPARE_PROVEN=0`: all as guesses, as before.
static PROVEN: std::sync::LazyLock<parking_lot::RwLock<std::collections::HashSet<u64>>> = std::sync::LazyLock::new(Default::default);

fn note_proven(keys: impl Iterator<Item = u64>) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_PREPARE_PROVEN").as_deref() != Ok("0")) {
        PROVEN.write().extend(keys);
    }
}

fn is_proven(key: u64) -> bool {
    PROVEN.read().contains(&key)
}

/// `bundle_compute`, one program in `sample` by code hash.
fn bundle_compute_sampled(src: &dsconfig::zar::Source, sample: u64) -> Vec<(u64, std::sync::Arc<Vec<u32>>, Vec<rdna::translate::Spec>)> {
    let graphics=super::precompile::shared::loading::has_graphics();
    let files = shader_bundle_files_with_graphics(src,graphics);
    let mut seen = std::collections::HashSet::new();
    let (mut programs, mut no_object) = (0u64, 0u64);
    let mut out = Vec::new();
    let engine_dir = "coredata/";
    let mut variants = 0u64;
    let mut d3_variants = 0u64;
    for (f, _) in files.iter().filter(|(p, _)| super::particles::has_ext(p, "csdr")) {
        let Some(v) = src.read(f).ok().and_then(|b| super::particles::bundle_programs(&b)) else {
            FP_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        };
        let engine = f.starts_with(engine_dir);
        for p in v {
            if p.stage!=0 && !graphics {continue;}
            if !seen.insert((p.stage,p.hash)) || p.hash % sample != 0 {continue;}
            let code=std::sync::Arc::new(p.code);
            super::precompile::shared::loading::supplied(p.hash,code.clone());
            if p.stage!=0 {continue;}
            programs += 1;
            let modifier=object_regs(&p.object).map_or(0,|(_,_,m)|m);
            let shared=super::precompile::keyed_specs(p.hash,&code,modifier);
            note_proven(shared.iter().filter(|(_,proven)|*proven).map(|(s,_)|super::shaders::key_for_spec(p.hash,s)));
            let shared:Vec<_>=shared.into_iter().map(|(s,_)|s).collect();
            if !shared.is_empty(){out.push((p.hash,code,shared));continue;}
            // The game can learn unlisted programs later; a manual preparation
            // must not turn a short proven list back into thousands of guesses.
            if super::precompile::shared::loading::has_list(){continue;}
            let Some((rsrc2, local, modifier)) = object_regs(&p.object) else {
                no_object += 1;
                continue;
            };
            let Ok(insts) = super::shaders::decode_named(&code, p.hash) else { continue };
            // (Its special translation modes noted first, as the title's load would.)
            super::shaders::note_program(&code, &insts, p.hash);
            let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
            let plan = rdna::analysis::analyze_opts(&insts, user_sgprs, 0, false, false);
            let guess = super::shaders::guess_compute_spec(0, &insts, &plan, p.hash, rsrc2, local, super::shaders::object_wave64(modifier));
            let mut specs = super::shaders::object_builds(0, &insts, &plan, p.hash, rsrc2, local, modifier);
            // (Diagnosis, DS_CB_OBJ=<hex code hash,...>: the preparation's registers and spec.)
            if let Ok(list) = std::env::var("DS_CB_OBJ") {
                if list.split(',').any(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok() == Some(p.hash)) {
                    crate::info!("prep obj: code {:#x} rsrc2 {rsrc2:#x} local {local:?} user_sgprs {user_sgprs} user_base {}: {specs:?}", p.hash, guess.user_base);
                }
            }
            // (The guess first; the engine's image-dimension variants after it.)
            if engine {
                // (2D arrays the dispatches key by their instructions are not flipped to 2D.)
                let keyed2d = if super::shaders::dim_by_instructions() {
                    let (a, b) = super::shaders::d2_resources(&insts, &plan);
                    a | b
                } else {
                    0
                };
                for v in super::shaders::guess_dim_variants(&guess, keyed2d) {
                    if !specs.contains(&v) {
                        specs.push(v);
                    }
                }
                variants += specs.len() as u64 - 1;
            }
            if let Some(v) = super::shaders::guess_d3_variant(&specs[0]).filter(|v| !specs.contains(v)) {
                specs.push(v);
                d3_variants += 1;
            }
            out.push((p.hash, code, specs));
        }
    }
    crate::info!("compile bench: {programs} compute programs in the game's shader files (every {sample}th by code hash): {} guessed, {variants} engine image-dimension variants, {d3_variants} written 3D images as 2D, {no_object} without an object read", out.len());
    out
}

/// A spec's hash (the preparation's duplicates).
fn spec_hash(s: &rdna::translate::Spec) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// `--precompile-all [threads]`: every compute program of the game's shader
/// files with a shader object (`bundle_compute`) has its translation kept on disk
/// and its pipeline made through the pipeline store under the key its
/// dispatches look up, the largest first, on `threads` threads (default 8):
/// later sessions then find it instead of compiling it at the program's
/// first dispatch, wherever the dispatch binds what the guess says (86% of
/// the particle programs' learned specs, FINDINGS.md 2026-11-02 evening).
/// Then the player's own learned specs and graphics recipes whose code their
/// store keeps (`precompile::learned_work`): after an update that translates
/// differently, what their sessions used is made again before they play.
/// Pipelines already in the store take moments. Progress every 10 s in the log, and every
/// second in `progress` (the launcher's: `<programs done> <programs>` and `<code words done>
/// <code words>` lines); when all are done, `marker` records it (the launcher's "prepared": the
/// date, the counts, the device and its driver, for which the pipelines hold).
pub fn precompile_all(src: &dsconfig::zar::Source, threads: usize, progress: Option<&std::path::Path>, marker: Option<&std::path::Path>) -> i32 {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    super::compile::preparing_only();
    if let Err(e) = crate::gpu::hal::init() {
        crate::error!("precompile all: Vulkan: {e}");
        return 2;
    }
    #[cfg(gpu_vulkan)]
    {
        println!("preparation selectors: {:?}", preparation_selectors());
        let expected = std::env::var("DS_PREPARE_EXPECT_IDENTITY").ok();
        match super::pcache::preparation_identity(expected.as_deref()) {
            Ok(identity) => println!("pipeline store identity: {identity}"),
            Err(e) => {
                crate::error!("precompile all: {e}");
                eprintln!("precompile all: {e}");
                return 2;
            }
        }
    }
    super::fixedva::init();
    let t_all = Instant::now();
    let (progs, recipes, total_words, order, quarantined) = work_list(src, threads);
    let all = progs.len() + recipes.len();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let code_done = AtomicU64::new(0);
    let failed = AtomicUsize::new(0);
    let outcomes: Vec<_> = (0..all).map(|_| parking_lot::Mutex::new(PreparationOutcome::Skipped)).collect();
    // (The failed items, made once more after the list: below.)
    let failed_items = parking_lot::Mutex::new(Vec::<usize>::new());
    let compile_ns = AtomicU64::new(0);
    // A stop asked for by the launcher (`<progress>.stop`): the programs being compiled finish,
    // no other starts.
    let stop = std::sync::atomic::AtomicBool::new(false);
    let stop_file = progress.map(|p| p.with_extension("stop"));
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| loop {
                if stop.load(Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Relaxed);
                if i >= all {
                    break;
                }
                let i = order[i];
                let (ns, words, ok) = work_item(&progs, &recipes, i);
                *outcomes[i].lock() = ok;
                compile_ns.fetch_add(ns, Relaxed);
                code_done.fetch_add(words, Relaxed);
                if ok == PreparationOutcome::Failed {
                    failed.fetch_add(1, Relaxed);
                    failed_items.lock().push(i);
                }
                done.fetch_add(1, Relaxed);
            });
        }
        // Progress: programs and code words done, and the time left at
        // the rate of the words so far.
        let mut last = Instant::now();
        let mut last_file = Instant::now();
        let write_progress = || {
            if let Some(p) = progress {
                let t = format!("{} {}\n{} {}\n", done.load(Relaxed), all, code_done.load(Relaxed), total_words);
                let tmp = p.with_extension("tmp");
                if std::fs::write(&tmp, t).is_ok() {
                    let _ = std::fs::rename(&tmp, p);
                }
            }
        };
        write_progress();
        // (A watch: no item made for `ITEM_HANG_SECS` is a compile that does not return, the
        // driver's: stacks into the log, the run ended, `crate::hung`; the launcher begins the
        // step once more, then goes on.)
        const ITEM_HANG_SECS: u64 = 600;
        let (mut seen, mut moved) = (0usize, Instant::now());
        let mut stopped_at: Option<Instant> = None;
        let mut tick = Instant::now();
        while done.load(Relaxed) < all {
            std::thread::sleep(std::time::Duration::from_millis(200));
            // (A gap of over 10 s between these ticks: the PC slept or the process was held. The
            // watches' time starts again, as the self-play's does, `prepplay::watch_hangs`; a lid
            // closed for 10 minutes had read as a compile that does not return; the review of
            // 2026-11-21 night.)
            let now = Instant::now();
            if now.duration_since(tick).as_secs() > 10 {
                crate::info!("precompile all: the process did not run for {:.0} s (the PC asleep or the process held): its watches start again", now.duration_since(tick).as_secs_f64());
                moved = now;
                if stopped_at.is_some() {
                    stopped_at = Some(now);
                }
            }
            tick = now;
            let d = done.load(Relaxed);
            if d != seen {
                (seen, moved) = (d, Instant::now());
            } else if !stop.load(Relaxed) && moved.elapsed().as_secs() >= ITEM_HANG_SECS {
                crate::hung(&format!("precompile all: no program made for {ITEM_HANG_SECS} s ({d} of {all} done): a compile does not return"), crate::prepplay::EXIT_HUNG);
            }
            // (The device lost, or the store's drive full: the run ends with its own status, the
            // launcher's to act on; a stop waits at most a minute for the compiles in flight.)
            if DEVICE_LOST.load(Relaxed) {
                crate::error!("precompile all: the graphics device was lost ({d} of {all} done)");
                crate::log::flush();
                crate::hung("precompile all: the graphics device was lost", crate::EXIT_DEVICE_LOST as i32);
            }
            if super::pcache::store_full() {
                crate::hung(&format!("precompile all: the shader store's drive is full ({} MiB free; {} files not written)", super::pcache::store_free_bytes().unwrap_or(0) >> 20, super::pcache::WRITE_FAILS.load(Relaxed)), crate::prepplay::EXIT_DISK_FULL);
            }
            if super::pcache::store_unwritable() {
                crate::hung(&format!("precompile all: the shader store's folder refuses writes ({} files not written, none written)", super::pcache::WRITE_FAILS.load(Relaxed)), crate::prepplay::EXIT_UNWRITABLE);
            }
            if stop.load(Relaxed) && stopped_at.get_or_insert_with(Instant::now).elapsed().as_secs() >= 60 {
                crate::hung(&format!("precompile all: stopped, but compiles in flight did not return within 60 s ({d} of {all} done)"), 4);
            }
            if !stop.load(Relaxed) && stop_file.as_ref().is_some_and(|f| f.exists()) {
                crate::info!("precompile all: stop asked for at {} of {} programs", done.load(Relaxed), all);
                stop.store(true, Relaxed);
            }
            if stop.load(Relaxed) {
                // (Done once the threads in a compile come back.)
                if next.load(Relaxed) >= all || done.load(Relaxed) >= next.load(Relaxed).min(all) {
                    break;
                }
                continue;
            }
            if last_file.elapsed().as_millis() >= 1000 {
                last_file = Instant::now();
                write_progress();
            }
            if last.elapsed().as_secs() >= 10 {
                last = Instant::now();
                let w = code_done.load(Relaxed) as f64;
                let el = t_all.elapsed().as_secs_f64();
                let left = if w > 0.0 { el * (total_words as f64 - w) / w } else { 0.0 };
                crate::info!("precompile all: {} of {} programs, {:.0}% of the code, {:.0} s, about {:.0} s left", done.load(Relaxed), all, 100.0 * w / total_words.max(1) as f64, el, left);
            }
        }
    });
    if stop.load(Relaxed) {
        crate::info!("precompile all: stopped at {} of {} programs ({:.1} s)", done.load(Relaxed), all, t_all.elapsed().as_secs_f64());
        return 4;
    }
    // (The failed items once more: one that failed for want of memory or a passing driver error
    // is made now, one that fails again stays failed and is counted in the marker. Failures had
    // counted as made and were never tried again; the review of 2026-11-21 night. Items the
    // crash list leaves out fail again at once.)
    let again: Vec<usize> = std::mem::take(&mut *failed_items.lock());
    if !again.is_empty() {
        let (next2, still, done2) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        crate::info!("precompile all: {} failed programs made once more", again.len());
        std::thread::scope(|s| {
            for _ in 0..threads.max(1).min(again.len()) {
                s.spawn(|| loop {
                    if stop.load(Relaxed) {
                        break;
                    }
                    let k = next2.fetch_add(1, Relaxed);
                    if k >= again.len() {
                        break;
                    }
                    let (ns, _, ok) = work_item(&progs, &recipes, again[k]);
                    *outcomes[again[k]].lock() = ok;
                    compile_ns.fetch_add(ns, Relaxed);
                    if !ok.ready() {
                        still.fetch_add(1, Relaxed);
                    }
                    done2.fetch_add(1, Relaxed);
                });
            }
            // (The list's watches here too: its progress written (a third line, so the launcher's
            // no-progress limit sees it move), a compile that does not return, the device lost,
            // the stop file. The review of 2026-11-21 night: this pass ran unwatched, and many slow
            // failures on a slow PC could pass the launcher's limit and end a working step.)
            const AGAIN_HANG_SECS: u64 = 600;
            let (mut seen, mut moved, mut tick, mut last_file) = (0usize, Instant::now(), Instant::now(), Instant::now());
            let mut stopped_at: Option<Instant> = None;
            loop {
                let d = done2.load(Relaxed);
                if d >= again.len() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
                let now = Instant::now();
                if now.duration_since(tick).as_secs() > 10 {
                    moved = now;
                    if stopped_at.is_some() {
                        stopped_at = Some(now);
                    }
                }
                tick = now;
                if d != seen {
                    (seen, moved) = (d, now);
                } else if !stop.load(Relaxed) && moved.elapsed().as_secs() >= AGAIN_HANG_SECS {
                    crate::hung(&format!("precompile all: no failed program made again for {AGAIN_HANG_SECS} s ({d} of {}): a compile does not return", again.len()), crate::prepplay::EXIT_HUNG);
                }
                if DEVICE_LOST.load(Relaxed) {
                    crate::hung("precompile all: the graphics device was lost", crate::EXIT_DEVICE_LOST as i32);
                }
                if !stop.load(Relaxed) && stop_file.as_ref().is_some_and(|f| f.exists()) {
                    crate::info!("precompile all: stop asked for while failed programs were made again ({d} of {})", again.len());
                    stop.store(true, Relaxed);
                }
                if stop.load(Relaxed) {
                    if stopped_at.get_or_insert_with(Instant::now).elapsed().as_secs() >= 60 {
                        crate::hung("precompile all: stopped, but compiles in flight did not return within 60 s", 4);
                    }
                    if next2.load(Relaxed) >= again.len() || d >= next2.load(Relaxed).min(again.len()) {
                        break;
                    }
                    continue;
                }
                if last_file.elapsed().as_millis() >= 1000 {
                    last_file = now;
                    if let Some(p) = progress {
                        let t = format!("{all} {all}\n{total_words} {total_words}\nagain {d} {}\n", again.len());
                        let tmp = p.with_extension("tmp");
                        if std::fs::write(&tmp, t).is_ok() {
                            let _ = std::fs::rename(&tmp, p);
                        }
                    }
                }
            }
        });
        if stop.load(Relaxed) {
            crate::info!("precompile all: stopped while failed programs were made again ({:.1} s)", t_all.elapsed().as_secs_f64());
            return 4;
        }
        crate::info!("precompile all: {} failed programs made once more: {} made, {} failed again", again.len(), again.len() - still.load(Relaxed), still.load(Relaxed));
        failed.store(still.load(Relaxed), Relaxed);
    }
    failed.fetch_add(quarantined,Relaxed);
    crate::info!(
        "precompile all: {} programs in {:.1} s ({:.1} s of pipeline creation over the threads; {} failed)",
        all,
        t_all.elapsed().as_secs_f64(),
        compile_ns.load(Relaxed) as f64 / 1e9,
        failed.load(Relaxed)
    );
    crate::info!("precompile all: {}", super::shaders::preparation_retention_line());
    if let Some(p) = progress {
        let _ = std::fs::write(p, format!("{} {}\n{} {}\n", all, all, total_words, total_words));
    }
    let compute = PreparationCounts::default();
    let graphics = PreparationCounts::default();
    for (i, outcome) in outcomes.iter().enumerate() {
        (if i < progs.len() { &compute } else { &graphics }).record(*outcome.lock());
    }
    for (kind, counts) in [("compute", &compute), ("graphics", &graphics)] {
        let [built, hits, skipped, failed] = counts.snapshot();
        crate::info!("precompile all: {kind}: {built} built, {hits} hits, {skipped} skipped, {failed} failed");
    }
    let empty_class = (!progs.is_empty() && !compute.has_ready()) || (!recipes.is_empty() && !graphics.has_ready());
    if empty_class { crate::error!("precompile all: a nonempty class prepared no pipelines"); }
    if let Some(m) = marker {
        // (The marker counts what the store holds now: those the list left out as held are
        // programs prepared before, as `work_item`'s own skips. Without them a resumed
        // preparation said "0 skipped" after an earlier run had made half the list.)
        let held = LISTED_HELD.load(Relaxed);
        STORED_SKIPS.fetch_add(held as u64, Relaxed);
        let [cb, ch, cs, cf] = compute.snapshot();
        let [gb, gh, gs, gf] = graphics.snapshot();
        let summary = format!("compute_built = {cb}\ncompute_hits = {ch}\ncompute_skipped = {cs}\ncompute_failed = {cf}\ngraphics_built = {gb}\ngraphics_hits = {gh}\ngraphics_skipped = {gs}\ngraphics_failed = {gf}\nwarning = {}\n", if empty_class { "A listed shader class prepared no pipelines; see the preparation log" } else { "" });
        write_marker_summary(src, m, cb + ch + gb + gh + held, all + held + quarantined, cf + gf + quarantined, t_all.elapsed().as_secs_f64(), &summary);
    }
    if quarantined>0 {crate::warn!("precompile all: {quarantined} quarantined entries remain unprepared");return 2;}
    preparation_status(empty_class, std::env::var("DS_PREPARE_STRICT").ok().as_deref() == Some("1"))
}

fn preparation_status(empty_class: bool, strict: bool) -> i32 {
    if empty_class && strict { 2 } else { 0 }
}

/// The prepared shaders' marker (`prepared.txt`, the launcher's "prepared": the date, the
/// counts, the device and its driver, the translation, for which the pipelines hold).
pub fn write_marker(src: &dsconfig::zar::Source, m: &std::path::Path, done: usize, all: usize, failed: usize, seconds: f64) {
    write_marker_summary(src, m, done, all, failed, seconds, "");
}

fn write_marker_summary(src: &dsconfig::zar::Source, m: &std::path::Path, done: usize, all: usize, failed: usize, seconds: f64, summary: &str) {
    let id = crate::gpu::hal::identity();
    let uuid: String = id.cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    // (What the pipelines were translated as: another build that translates differently
    // makes them stale, `translation_fingerprint`.)
    let translation = translation_fingerprint(src).unwrap_or_else(|e| {
        crate::warn!("precompile all: no translation fingerprint ({e})");
        String::new()
    });
    let programs = if done == all { all.to_string() } else { format!("{done} of {all}") };
    // (Of them, those the store held already: made by an earlier preparation or session.)
    let skipped = STORED_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
    let mut t = format!(
        "# The game's shaders prepared ahead (prism5 --precompile-all, or the self-play's sessions); written when they were done\ncoverage_revision = {}\ndate = {}\nprograms = {programs}\nskipped = {skipped}\nfailed = {failed}\nseconds = {seconds:.0}\ndevice = {}\ndriver = {}\ncache_uuid = {uuid}\ntranslation = {translation}\n",
        dsconfig::paths::SHADER_PREPARATION_REVISION,
        crate::utc_stamp(),
        id.name,
        id.driver,
    );
    t.push_str(summary);
    // (Written beside, flushed to the drive, then put in place: a power loss while it was
    // written would leave an empty marker, read as nothing prepared.)
    let tmp = m.with_extension("txt.new");
    let whole = std::fs::File::create(&tmp).and_then(|mut f| {
        use std::io::Write;
        f.write_all(t.as_bytes())?;
        f.sync_all()
    });
    if whole.and_then(|_| std::fs::rename(&tmp, m)).is_err() {
        let _ = std::fs::remove_file(&tmp);
        if let Err(e) = std::fs::write(m, t) {
            crate::warn!("precompile all: cannot write {}: {e}", m.display());
        }
    }
}

/// A compute program's variant to prepare: (code hash, code, spec, code words).
type Prog = (u64, std::sync::Arc<Vec<u32>>, rdna::translate::Spec, usize);

/// Listed compute programs `work_list` left out because the store held them already.
static LISTED_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Work items the store held already (their translation skipped).
pub static STORED_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a pipeline the store holds is taken as made (`DS_STORE_UNTRUSTED=1`, the launcher's:
/// its stale pipelines could not be set aside, so each item goes through the store's own check,
/// which makes a stale one again).
fn store_trusted() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("DS_STORE_UNTRUSTED").ok().as_deref() != Some("1"))
}

/// A work item's pipeline failed with the device lost (`precompile_all` ends with
/// `EXIT_DEVICE_LOST`: the launcher begins the step once more).
static DEVICE_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Per item, never inferred from process-wide counters that other workers can change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreparationOutcome { Built, Hit, Skipped, Failed }
impl PreparationOutcome {
    pub(crate) fn ready(self) -> bool { matches!(self, Self::Built | Self::Hit) }
}

/// Built includes a newly instantiated pipeline; Hit means the store already holds it.
#[derive(Default)]
pub(crate) struct PreparationCounts([std::sync::atomic::AtomicUsize; 4]);
impl PreparationCounts {
    pub(crate) fn record(&self, outcome: PreparationOutcome) {
        self.0[outcome as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn snapshot(&self) -> [usize; 4] {
        self.0.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
    }
    pub(crate) fn has_ready(&self) -> bool { let [built, hits, _, _] = self.snapshot(); built + hits > 0 }
}

#[cfg(test)]
#[test]
fn preparation_requires_real_pipelines_and_keeps_worker_outcomes_separate() {
    let counts = std::sync::Arc::new(PreparationCounts::default());
    counts.record(PreparationOutcome::Skipped);
    counts.record(PreparationOutcome::Failed);
    assert!(!counts.has_ready(), "processed rows alone must not certify preparation");
    std::thread::scope(|scope| {
        for outcome in [PreparationOutcome::Built, PreparationOutcome::Hit] {
            let counts = counts.clone();
            scope.spawn(move || counts.record(outcome));
        }
    });
    assert_eq!(counts.snapshot(), [1, 1, 1, 1]);
    assert!(counts.has_ready());
}

#[cfg(test)]
#[test]
fn partial_preparation_is_nonfatal_and_empty_class_is_strict_only() {
    let graphics = PreparationCounts::default();
    graphics.record(PreparationOutcome::Built);
    graphics.record(PreparationOutcome::Skipped);
    assert_eq!(graphics.snapshot(), [1, 0, 1, 0]);
    assert_eq!(preparation_status(!graphics.has_ready(), false), 0);
    assert_eq!(preparation_status(!PreparationCounts::default().has_ready(), false), 0);
    assert_eq!(preparation_status(!PreparationCounts::default().has_ready(), true), 2);
}

/// This thread's (builds, finds) in the pipeline store, which tell a made item from a found one.
#[cfg(gpu_vulkan)]
fn store_activity() -> (u64, u64) { super::pcache::preparation_activity() }
/// (Only Vulkan's store counts them: elsewhere an item that was found counts as made.)
#[cfg(not(gpu_vulkan))]
fn store_activity() -> (u64, u64) { (0, 0) }

/// Item `i` of a work list (`work_list`) made: its pipeline translated and made through the
/// store (compute), or the learned graphics recipe prepared; (ns, code words, made).
fn work_item(progs: &[Prog], recipes: &[(usize, usize)], i: usize) -> (u64, u64, PreparationOutcome) {
    let before = store_activity();
    let (ns, words, mut outcome) = work_item_inner(progs, recipes, i);
    let after = store_activity();
    if outcome == PreparationOutcome::Built && after.0 == before.0 && after.1 > before.1 {
        outcome = PreparationOutcome::Hit;
    }
    (ns, words, outcome)
}

/// One compute program's build made into the stores, where its dispatches look for it: its
/// translation and its pipeline, neither kept in memory. The launcher's preparation and a running
/// title's build before play (`before_play`).
pub(super) fn prepare_compute(code: &[u32], h: u64, spec: &rdna::translate::Spec) -> Result<(std::time::Duration, PreparationOutcome), String> {
    use PreparationOutcome as Outcome;
    let input = super::shaders::prepared_code(code, h, spec.clone())?;
    let pipeline_held = store_trusted() && super::exec::compute_key_prepared(input.key());
    if pipeline_held && super::shaders::prepared_translation_present(&input) {
        STORED_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Ok((std::time::Duration::ZERO, Outcome::Hit));
    }
    let tr = super::shaders::translate_code_prepared(input)?;
    let d = if pipeline_held { std::time::Duration::ZERO } else { super::exec::store_compute_pipeline(&tr)? };
    Ok((d, if pipeline_held { Outcome::Hit } else { Outcome::Built }))
}

fn work_item_inner(progs: &[Prog], recipes: &[(usize, usize)], i: usize) -> (u64, u64, PreparationOutcome) {
    use PreparationOutcome as Outcome;
    if let Some((h, code, spec, n)) = progs.get(i) {
        let t = Instant::now();
        use super::precompile::shared::{guard,reconcile};
        let key=super::shaders::key_for_spec(*h,spec);
        let id=reconcile::compute_id(key);
        let build=||guard::run_runtime(id,||{
            let result=prepare_compute(code,*h,spec);
            if result.as_ref().is_ok_and(|(_,o)|o.ready()){super::before_play::note_prepared(id,('c',key));}
            result
        },|r|r.as_ref().is_ok_and(|(_,o)|o.ready()));
        let result=if is_proven(key){super::admission::preparing(false,build)}else{build()};
        match result.unwrap_or_else(|e|Err(format!("preparation guard: {e:?}"))) {
            Ok((d, outcome)) => (d.as_nanos() as u64, *n as u64, outcome),
            Err(e) => {
                static WARNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    crate::warn!("precompile all: {h:#018x}: {e}");
                }
                if e.contains("DEVICE_LOST") {
                    DEVICE_LOST.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                (t.elapsed().as_nanos() as u64, *n as u64, Outcome::Failed)
            }
        }
    } else {
        let (r, n) = recipes[i - progs.len()];
        let t = Instant::now();
        let Some(id)=super::precompile::recipe_entry_id(r) else {return (0,n as u64,Outcome::Skipped)};
        let ok=super::precompile::shared::guard::run_runtime(id,||{
            let (outcome,key)=super::exec::with_ahead_key(||super::precompile::prepare_gfx_outcome(r));
            if outcome.ready(){if let Some(key)=key{super::before_play::note_prepared(id,('g',key));}}
            outcome
        },super::precompile::shared::guard::completed).unwrap_or(Outcome::Failed);
        (t.elapsed().as_nanos() as u64, n as u64, ok)
    }
}

/// The background compute preparation of a session (the shader preparation's self-play,
/// `prepplay`): the precompile's work list made on `threads` threads of the lowest priority,
/// so that the game's own work goes first, until it is done or `background_stop` is called.
/// [items, done, failed, code words, words done].
pub static BACKGROUND: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static BACKGROUND_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Starts the background compute preparation (once the device exists).
pub fn background(src: dsconfig::zar::Source, threads: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let r = std::thread::Builder::new().name("gpu-prep-list".into()).spawn(move || {
        crate::log::set_thread_name("gpu-prep-list");
        while !crate::gpu::hal::ready() {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let t0 = Instant::now();
        let (progs, recipes, total_words, order, _quarantined) = work_list(&src, threads);
        let all = progs.len() + recipes.len();
        BACKGROUND[0].store(all as u64, Relaxed);
        BACKGROUND[3].store(total_words as u64, Relaxed);
        crate::info!("background preparation: {all} items on {threads} threads of the lowest priority (listed in {:.1} s)", t0.elapsed().as_secs_f64());
        let list = std::sync::Arc::new((progs, recipes, std::sync::atomic::AtomicUsize::new(0), order));
        let _ = LIST.set((list.clone(), t0));
        for _ in 0..threads.max(1) {
            spawn_list_worker(list.clone(), t0);
        }
        if FULL_START.load(Relaxed) {
            TAIL.store(true, Relaxed);
            let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
            add_workers(cpus.saturating_sub(2), "beside the new game");
        }
    });
    if let Err(e) = r {
        crate::warn!("background preparation: not started ({e})");
    }
}

/// The background list (items, recipes, the next item in order) and when it began, for workers
/// added later (`tail_mode`).
type List = (Vec<Prog>, Vec<(usize, usize)>, std::sync::atomic::AtomicUsize, Vec<usize>);
static LIST: std::sync::OnceLock<(std::sync::Arc<List>, Instant)> = std::sync::OnceLock::new();
static LIST_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The list's rest after the self-play's levels (`tail_mode`), or the new game's whole list
/// (`full_from_start`): every item at normal priority.
static TAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FULL_START: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The new game's list at full speed from its start (`prepplay`: the new game's waits run in
/// real time, so the play keeps its length while the list takes the CPU; the compute step after
/// it has that much less to make): its workers at normal priority and more of them, as
/// `tail_mode` adds them, up to all logical CPUs but two. Called before `background`.
pub fn full_from_start() {
    FULL_START.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn set_priority(normal: bool) {
    use crate::platform::os::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL};
    unsafe { SetThreadPriority(GetCurrentThread(), if normal { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_LOWEST }) };
}

fn spawn_list_worker(list: std::sync::Arc<List>, t0: Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = LIST_WORKERS.fetch_add(1, Relaxed);
    let name = format!("gpu-prep{n}");
    let _ = std::thread::Builder::new().name(name.clone()).stack_size(8 << 20).spawn(move || {
        crate::log::set_thread_name(&name);
        let (progs, recipes, next, order) = (&list.0, &list.1, &list.2, &list.3);
        let all = progs.len() + recipes.len();
        loop {
            if BACKGROUND_STOP.load(Relaxed) {
                break;
            }
            let i = next.fetch_add(1, Relaxed);
            if i >= all {
                break;
            }
            // (In the tail at normal priority: the game waits for the list.)
            set_priority(TAIL.load(Relaxed));
            let (_, words, ok) = work_item(progs, recipes, order[i]);
            if !ok.ready() {
                BACKGROUND[2].fetch_add(1, Relaxed);
            }
            BACKGROUND[4].fetch_add(words, Relaxed);
            let d = BACKGROUND[1].fetch_add(1, Relaxed) + 1;
            if d as usize == all {
                crate::info!("background preparation: all {all} items done in {:.0} s", t0.elapsed().as_secs_f64());
            }
        }
    });
}

/// The self-play only waits for the list now (`prepplay`'s compute tail, the game at 10 frames a
/// second): its workers at normal priority, and more of them up to the PC's logical CPUs while
/// the memory free now allows one more per 1.5 GiB beyond 2 (each compile holds the driver's
/// memory, as the launcher's thread count allows for; 2026-11-20: the list's rest had run on
/// half the CPUs at the lowest priority beside a game still drawing its frames).
pub fn tail_mode() {
    use std::sync::atomic::Ordering::Relaxed;
    if TAIL.swap(true, Relaxed) {
        return;
    }
    let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
    add_workers(cpus, "the rest");
}

/// More list workers up to `max` in all while the memory free now allows one per 1.5 GiB beyond
/// 2 (each compile holds the driver's memory; ~110 MB each measured, the game's own growth kept
/// in reserve), logged with `what`.
fn add_workers(max: usize, what: &str) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((list, t0)) = LIST.get() else { return };
    let have = LIST_WORKERS.load(Relaxed);
    let free_gib = {
        use crate::platform::os::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { 0.0 } else { m.ullAvailPhys as f64 / (1u64 << 30) as f64 }
    };
    let extra = (((free_gib - 2.0) / 1.5).floor().max(0.0) as usize).min(max.saturating_sub(have));
    for _ in 0..extra {
        spawn_list_worker(list.clone(), *t0);
    }
    crate::info!("background preparation: {what} at normal priority on {} threads ({extra} added; {free_gib:.1} GiB of memory free)", have + extra);
}

/// Stops the background compute preparation (the items being made finish).
pub fn background_stop() {
    BACKGROUND_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The precompile's work list: every compute program's variants (guessed, and the engine's image
/// variants), then the player's own learned specs and graphics recipes; with the code words.
fn work_list(src: &dsconfig::zar::Source, threads: usize) -> (Vec<Prog>, Vec<(usize, usize)>, usize, Vec<usize>, usize) {
    // Each program's variants as its dispatches prepare them: with LOD statistics in rotation
    // (`shaders::cs_lod_rotation`) a dispatch is prepared without them first (every first use),
    // and a measuring one (one in `tune lod_cs`, binding counted textures: programs that sample
    // images) with them; the variants without statistics come first, all of them, the largest
    // first (they set the end).
    let mut first = Vec::new();
    let mut second = Vec::new();
    // The engine's image variants: [pipelines, code words].
    let mut variants = [0usize; 2];
    for (h, code, specs) in bundle_compute(src) {
        let n = code.len();
        // (The guess and, for the engine's programs, its image-dimension variants.)
        for (k, spec) in specs.into_iter().enumerate() {
            if super::precompile::shared::loading::has_list() && !is_proven(super::shaders::key_for_spec(h,&spec)) {continue;}
            let (f0, s0) = (first.len(), second.len());
            if spec.lod_stats && !spec.batched && super::shaders::cs_lod_rotation() {
                let mut plain = spec.clone();
                plain.lod_stats = false;
                plain.lod_lean = false;
                first.push((h, code.clone(), plain, n));
                // (The measuring variants: made in the background at a dispatch's first turn to
                // measure since 2026-12-01, none waiting for them, so not prepared, unless
                // `DS_LOD_CS_WAIT=1`. docs/SHADERS.md P2.)
                if super::shaders::lod_cs_wait() && spec.resources.iter().any(|r| matches!(r, rdna::translate::ResSpec::Image { .. })) {
                    second.push((h, code.clone(), spec, n));
                }
            } else {
                first.push((h, code.clone(), spec, n));
            }
            if k > 0 {
                let added = first.len() - f0 + second.len() - s0;
                variants[0] += added;
                variants[1] += added * n;
            }
        }
    }
    first.sort_by(|a, b| b.3.cmp(&a.3));
    second.sort_by(|a, b| b.3.cmp(&a.3));
    crate::info!("precompile all: {} variants dispatches use first, then {} measuring LOD statistics", first.len(), second.len());
    let mut progs: Vec<(u64, std::sync::Arc<Vec<u32>>, rdna::translate::Spec, usize)> = first;
    progs.extend(second);
    // The player's own learned specs and graphics recipes (their store's, kept with their
    // code): what their sessions used, prepared again after an update (`precompile::learned_work`;
    // a spec equal to a guess is made once, the store then holds it).
    let (learned, recipes) = super::precompile::learned_work();
    let guessed = progs.len();
    // (Keys specialized to one buffer format: prepared too. Left out until 2026-12-12 (their
    // dispatches run the run-time variant while the specialized one is made at its first use),
    // but a session's start makes every learned spec of the objects the title creates, these
    // among them (`precompile::run`): a prepared Demon's Souls home's walk still compiled 2,793
    // compute pipelines from source, 250 s of the precompile threads beside the game, all but a
    // few of them these. `DS_FMT_PREPARE=0` leaves them out again.)
    let keep_fmt = std::env::var("DS_FMT_PREPARE").ok().as_deref() != Some("0");
    let mut fmt_left = 0usize;
    {
        let have: std::collections::HashSet<(u64, u64)> = progs.iter().map(|p| (p.0, spec_hash(&p.2))).collect();
        let mut extra: Vec<(u64, std::sync::Arc<Vec<u32>>, rdna::translate::Spec, usize)> = Vec::new();
        for (h, code, specs) in learned {
            for (spec, proven) in specs {
                note_proven(proven.then(|| super::shaders::key_for_spec(h, &spec)).into_iter());
                if !keep_fmt && format_specialized(&spec) {
                    fmt_left += 1;
                    continue;
                }
                if !have.contains(&(h, spec_hash(&spec))) {
                    extra.push((h, code.clone(), spec, code.len()));
                }
            }
        }
        extra.sort_by(|a, b| b.3.cmp(&a.3));
        progs.extend(extra);
    }
    let learned_n = progs.len() - guessed;
    // The exact key specs sessions made (`precompile::exact_work`): every compute pipeline the game
    // itself made, the variants the learned specs cannot name among them.
    let exact_n = {
        let have: std::collections::HashSet<(u64, u64)> = progs.iter().map(|p| (p.0, spec_hash(&p.2))).collect();
        let mut extra: Vec<(u64, std::sync::Arc<Vec<u32>>, rdna::translate::Spec, usize)> = Vec::new();
        for (h, code, mut spec, proven) in super::precompile::exact_work() {
            if super::precompile::shared::loading::has_list() && !proven {continue;}
            // (Its translation modes as this device takes them now: a key spec kept under other
            // modes, as 0.1.0's on a card that now runs the portable translation, would make a
            // pipeline no dispatch looks up.)
            super::shaders::apply_modes(&mut spec, h);
            note_proven(proven.then(|| super::shaders::key_for_spec(h, &spec)).into_iter());
            if !keep_fmt && format_specialized(&spec) {
                fmt_left += 1;
                continue;
            }
            if !have.contains(&(h, spec_hash(&spec))) {
                let n = code.len();
                extra.push((h, code, spec, n));
            }
        }
        extra.sort_by(|a, b| b.3.cmp(&a.3));
        let n = extra.len();
        progs.extend(extra);
        n
    };
    // (`DS_PRECOMPILE_LIMIT=<n>`, a test: the list cut to its first n compute items and n
    // graphics ones, before those stored are left out: a whole preparation's flow in minutes.)
    if super::precompile::shared::loading::has_list() {progs.retain(|(h,_,spec,_)|is_proven(super::shaders::key_for_spec(*h,spec)));}
    let mut recipes = recipes;
    recipes.retain(|&(index,_)|super::precompile::ahead_graphics(index));
    if let Some(n) = std::env::var("DS_PRECOMPILE_LIMIT").ok().and_then(|v| v.parse::<usize>().ok()) {
        progs.truncate(n);
        recipes.truncate(n);
        crate::warn!("precompile all: DS_PRECOMPILE_LIMIT={n}: the list cut to its first {n} compute and graphics items (a test)");
    }
    // Translation validation inflates and decodes a module: do it in work_item's workers,
    // after progress starts, instead of serially scanning thousands of files here.
    let listed = progs.len()+recipes.len();
    use super::precompile::shared::reconcile::{self,Work};
    enum Item {Compute(Prog),Graphics((usize,usize))}
    let wanted=progs.drain(..).map(|p|{
        let key=super::shaders::key_for_spec(p.0,&p.2);
        Work{id:reconcile::compute_id(key),pipeline:Some(('c',key)),value:Item::Compute(p)}
    }).chain(recipes.drain(..).filter_map(|r|super::precompile::recipe_entry_id(r.0).map(|id|Work{id,pipeline:None,value:Item::Graphics(r)}))).collect();
    let plan=reconcile::plan_checked(wanted,|w| {
        #[cfg(gpu_vulkan)]
        { super::pcache::check_binaries(|| {
            let (ok,key)=match &w.value {
                Item::Compute((h,code,spec,_))=>{
                    let Ok(input)=super::shaders::prepared_code(code,*h,spec.clone()) else{return false};
                    let key=input.key();
                    let Ok((_,o))=prepare_compute(code,*h,spec) else{return false};
                    (o.ready(),Some(('c',key)))
                },
                Item::Graphics((i,_))=>{
                    let (o,k)=super::exec::with_ahead_key(||super::precompile::prepare_gfx_outcome(*i));
                    (o.ready(),k.map(|k|('g',k)))
                }
            };
            ok&&key.is_some_and(|k|super::before_play::note_prepared(w.id,k))
        }) }
        #[cfg(not(gpu_vulkan))]
        { let _=w;false }
    });
    let (held,quarantined)=(plan.ready,plan.failed);
    for item in plan.missing {match item {Item::Compute(p)=>progs.push(p),Item::Graphics(r)=>recipes.push(r)}}
    // (`DS_PREPARE_RECENT=1`: only the compute pipelines recent sessions used (`pipeuse::recent`,
    // `DS_PIPE_RECENT` sessions) and no graphics: after an update that translates differently, what
    // the player needs next in minutes. The whole list took 25 minutes for 512 of 21,291 items on
    // an M4 Max (GTA VI, 2026-12-27), most of them of no recent session.)
    if std::env::var("DS_PREPARE_RECENT").ok().as_deref() == Some("1") {
        let left = progs.len();
        keep_recent(&mut progs, super::exec::compute_key_recent);
        crate::info!("precompile all: DS_PREPARE_RECENT=1: {} of the {left} compute pipelines left were used by a recent session; the others and {} graphics pairs are left out", progs.len(), recipes.len());
        recipes.clear();
    }
    LISTED_HELD.store(held, std::sync::atomic::Ordering::Relaxed);
    let gfx_words: usize = recipes.iter().map(|r| r.1).sum();
    let total_words: usize = progs.iter().map(|p| p.3).sum::<usize>() + gfx_words;
    crate::info!(
        "precompile all: {} compute pipelines left to make ({} code words; {held} of the {listed} listed held by the store already; the engine's image variants {} of the listed, {} words; the player's learned specs {learned_n}, the exact specs sessions made {exact_n} more; {fmt_left} keys specialized to one buffer format left to their first use) and {} learned graphics pipelines on {threads} threads",
        progs.len(),
        total_words - gfx_words,
        variants[0],
        variants[1],
        recipes.len()
    );
    // (The order: what took longest in earlier sessions first, graphics pairs among compute
    // (`ctimes`), the rest as listed; 'took' times kept by code hash, so an update keeps them.)
    let times: Vec<u32> = progs.iter().map(|p| super::ctimes::compute_ms(p.0)).chain(recipes.iter().map(|r| {
        let (vs, ps) = super::precompile::recipe_codes(r.0);
        super::ctimes::gfx_ms(vs, ps)
    })).collect();
    let mut order = super::ctimes::order(&times);
    order.sort_by_key(|&i| {
        if i>=progs.len()&&super::precompile::shared::loading::is_secondary(recipes[i-progs.len()].0){return 2;}
        let known=if i<progs.len(){super::precompile::shared::loading::priority(progs[i].0).is_some()}else{let(v,p)=super::precompile::recipe_codes(recipes[i-progs.len()].0);super::precompile::shared::loading::priority(v).is_some()||super::precompile::shared::loading::priority(p).is_some()};
        if known{0}else{1}
    });
    let known = times.iter().filter(|&&t| t > 0).count();
    if known > 0 {
        crate::info!("precompile all: {known} of {} items have a time from earlier sessions: made first, the longest first ({} s in all, the longest {} ms)", times.len(), times.iter().map(|&t| t as u64).sum::<u64>() / 1000, times.iter().max().unwrap_or(&0));
    }
    (progs, recipes, total_words, order, quarantined)
}

/// Leaves the programs whose translation key `recent` knows (`DS_PREPARE_RECENT`).
fn keep_recent(progs: &mut Vec<Prog>, mut recent: impl FnMut(u64) -> bool) {
    progs.retain(|(h, _, spec, _)| recent(h ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ spec_hash(spec).rotate_left(1)));
}

/// Whether `spec` fixes a buffer's format the run-time variant reads at run time
/// (`translate::FORMAT_RT`): made in the background at its first use, not prepared.
fn format_specialized(spec: &rdna::translate::Spec) -> bool {
    spec.resources.iter().any(|r| matches!(r, rdna::translate::ResSpec::Buffer { format, .. } if *format != rdna::translate::FORMAT_RT))
}

/// The process's committed private bytes.
fn private_bytes() -> u64 {
    use crate::platform::os::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    if ok == 0 { 0 } else { c.PrivateUsage as u64 }
}

/// `DS_CB_MEMTEST=<n>` (with `--compile-bench`): the host memory a pipeline
/// made through the pipeline store holds while it lives and after it is
/// destroyed: up to n learned compute pipelines (keyed as the precompile
/// keys them) made and kept, all destroyed, then made and destroyed one at
/// a time; the process's committed bytes after each phase.
fn memtest(n: usize) -> i32 {
    if let Err(e) = crate::gpu::hal::init() {
        crate::error!("memtest: Vulkan: {e}");
        return 2;
    }
    // The translations first (their memory apart from the pipelines').
    let mut trs = Vec::new();
    'progs: for (h, code, _) in super::precompile::learned_compute() {
        for spec in super::precompile::keyed_learned_specs(h, &code, 0) {
            match super::shaders::translate_code_for_spec(&code, h, spec) {
                Ok(tr) => trs.push(tr),
                Err(_) => continue,
            }
            if trs.len() >= n {
                break 'progs;
            }
        }
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // (And the device-local heap's use: the video memory a live pipeline holds, issue #27.)
    let vram = || crate::gpu::hal::device_budget().map_or(0, |(u, _)| u);
    let c0 = private_bytes();
    let v0 = vram();
    crate::info!("memtest: {} translations ready; committed {:.3} GiB, video memory {:.3} GiB", trs.len(), gib(c0), gib(v0));
    let t = Instant::now();
    let mut kept = Vec::new();
    for tr in &trs {
        match super::exec::store_compute_pipeline_parts(tr) {
            Ok(p) => kept.push(p),
            Err(e) => crate::warn!("memtest: {e}"),
        }
    }
    let c1 = private_bytes();
    let v1 = vram();
    crate::info!(
        "memtest: {} pipelines made and kept in {:.1} s: committed {:.3} GiB (+{:.2} MiB a pipeline), video memory {:.3} GiB (+{:.3} MiB a pipeline)",
        kept.len(),
        t.elapsed().as_secs_f64(),
        gib(c1),
        (c1 as f64 - c0 as f64) / (1u64 << 20) as f64 / kept.len().max(1) as f64,
        gib(v1),
        (v1 as f64 - v0 as f64) / (1u64 << 20) as f64 / kept.len().max(1) as f64
    );
    let made = kept.len();
    for p in kept.drain(..) {
        super::exec::destroy_pipeline_parts(p);
    }
    let c2 = private_bytes();
    let v2 = vram();
    crate::info!(
        "memtest: all destroyed: committed {:.3} GiB ({:+.2} MiB a pipeline against before), video memory {:.3} GiB ({:+.3} MiB a pipeline)",
        gib(c2),
        (c2 as f64 - c0 as f64) / (1u64 << 20) as f64 / made.max(1) as f64,
        gib(v2),
        (v2 as f64 - v0 as f64) / (1u64 << 20) as f64 / made.max(1) as f64
    );
    let t = Instant::now();
    for tr in &trs {
        if let Ok(p) = super::exec::store_compute_pipeline_parts(tr) {
            super::exec::destroy_pipeline_parts(p);
        }
    }
    let c3 = private_bytes();
    crate::info!("memtest: made and destroyed one at a time again in {:.1} s: committed {:.3} GiB ({:+.2} MiB a pipeline against before)", t.elapsed().as_secs_f64(), gib(c3), (c3 as f64 - c2 as f64) / (1u64 << 20) as f64 / made.max(1) as f64);
    0
}

/// `DS_CB_SHAPES=1`: no compiles; the game's compute programs (particle
/// bundles and engine shader files) grouped by their code with constants
/// left out: L1 without literal dwords, L2 also without inline constants and
/// SOPK immediates. How many pipelines would serve them if constants were
/// read at run time, by count and by instructions (compile time follows
/// program size), and the largest groups.
fn shapes_report(src: &dsconfig::zar::Source) -> i32 {
    use std::collections::HashMap;
    let mut files: Vec<(String, bool)> = Vec::new();
    let pdir = super::particles::PARTICLE_SHADERS;
    files.extend(src.list(pdir).unwrap_or_default().into_iter().map(|e| (format!("{pdir}/{}", e.name), true)));
    let mut stack = vec![super::particles::ENGINE_SHADERS.to_string()];
    while let Some(d) = stack.pop() {
        for e in src.list(&d).unwrap_or_default() {
            let p = format!("{d}/{}", e.name);
            if e.dir {
                stack.push(p);
            } else {
                files.push((p, false));
            }
        }
    }
    let fnv = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100_0000_01b3);
    };
    // Per class (particle, engine): programs, instructions, and per level the
    // shapes with their member count and instructions.
    let mut seen = std::collections::HashSet::new();
    let mut tot = [(0u64, 0u64); 2];
    let mut shapes: [[HashMap<u64, (u64, u64)>; 2]; 2] = Default::default();
    let mut lits = [0u64; 2];
    for (f, particle) in files.iter().filter(|(p, _)| super::particles::has_ext(p, "csdr")) {
        let Some(v) = src.read(f).ok().and_then(|b| super::particles::bundle_programs(&b)) else { continue };
        for p in v.into_iter().filter(|p| p.stage == 0) {
            if !seen.insert(p.hash) {
                continue;
            }
            let Ok(insts) = rdna::decode_program(&p.code) else { continue };
            let c = (!*particle) as usize;
            let n = insts.len() as u64;
            tot[c].0 += 1;
            tot[c].1 += n;
            let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
            for i in &insts {
                let ext = match i.ext {
                    rdna::Ext::None => 0u64,
                    rdna::Ext::Dpp16(d) => 1 << 40 | d as u64,
                    rdna::Ext::Dpp8(d, fi) => 2 << 40 | (fi as u64) << 32 | d as u64,
                    rdna::Ext::Sdwa(d) => 3 << 40 | d as u64,
                };
                if i.lit.is_some() {
                    lits[c] += 1;
                }
                let base = (i.enc as u64) << 48 | (i.op as u64) << 32;
                fnv(&mut h1, base | i.w0 as u64);
                fnv(&mut h1, i.w1 as u64);
                fnv(&mut h1, ext);
                // L2: constant operands (inline constants and the literal,
                // 128..=255) as one marker; SOPK immediates of the moves,
                // adds and multiplies left out.
                let is_const = |o: u32| (128..=255).contains(&o);
                let (mut w0, mut w1) = (i.w0, i.w1);
                match i.enc {
                    rdna::Enc::Vop3 | rdna::Enc::Vop3p => {
                        for k in 0..3 {
                            if is_const((w1 >> (9 * k)) & 0x1FF) {
                                w1 = (w1 & !(0x1FF << (9 * k))) | (128 << (9 * k));
                            }
                        }
                    }
                    rdna::Enc::Vop1 | rdna::Enc::Vop2 | rdna::Enc::Vopc => {
                        if is_const(w0 & 0x1FF) && !matches!(w0 & 0x1FF, 233 | 234 | 249 | 250) {
                            w0 = (w0 & !0x1FF) | 128;
                        }
                    }
                    rdna::Enc::Sop2 | rdna::Enc::Sopc => {
                        for k in 0..2 {
                            if is_const((w0 >> (8 * k)) & 0xFF) {
                                w0 = (w0 & !(0xFF << (8 * k))) | (128 << (8 * k));
                            }
                        }
                    }
                    rdna::Enc::Sop1 => {
                        if is_const(w0 & 0xFF) {
                            w0 = (w0 & !0xFF) | 128;
                        }
                    }
                    rdna::Enc::Sopk => {
                        // s_movk_i32, s_cmovk_i32, s_addk_i32, s_mulk_i32.
                        if matches!(i.op, 0 | 2 | 15 | 16) {
                            w0 &= !0xFFFF;
                        }
                    }
                    _ => {}
                }
                fnv(&mut h2, base | w0 as u64);
                fnv(&mut h2, w1 as u64);
                fnv(&mut h2, ext);
            }
            for (lvl, h) in [h1, h2].into_iter().enumerate() {
                let e = shapes[lvl][c].entry(h).or_insert((0, 0));
                e.0 += 1;
                e.1 = n;
            }
        }
    }
    for (c, name) in ["particle", "engine"].iter().enumerate() {
        crate::info!("shapes: {name} programs {} ({} instructions, {} with a literal)", tot[c].0, tot[c].1, lits[c]);
        for lvl in 0..2 {
            let m = &shapes[lvl][c];
            let insts: u64 = m.values().map(|v| v.1).sum();
            let singles = m.values().filter(|v| v.0 == 1).count();
            crate::info!(
                "shapes: {name} L{}: {} shapes ({:.1}% of programs), {} instructions to compile ({:.1}%), {singles} programs alone in theirs",
                lvl + 1,
                m.len(),
                100.0 * m.len() as f64 / tot[c].0.max(1) as f64,
                insts,
                100.0 * insts as f64 / tot[c].1.max(1) as f64
            );
            let mut big: Vec<(u64, u64)> = m.values().copied().collect();
            big.sort_by(|a, b| (b.0 * b.1).cmp(&(a.0 * a.1)));
            let top: Vec<String> = big.iter().take(12).map(|(k, n)| format!("{k}x{n}")).collect();
            crate::info!("shapes: {name} L{} largest groups (members x instructions): {}", lvl + 1, top.join(" "));
        }
    }
    0
}

pub fn run(args: &[String], src: &dsconfig::zar::Source) -> i32 {
    if std::env::var("DS_CB_GUESS").ok().as_deref() == Some("1") {
        return guess_report(src);
    }
    if std::env::var("DS_CB_SHAPES").ok().as_deref() == Some("1") {
        return shapes_report(src);
    }
    if let Some(n) = std::env::var("DS_CB_MEMTEST").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
        return memtest(n);
    }
    let min_insts: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(2000);
    let max: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(40);
    let mut only: Vec<u64> = std::env::var("DS_CB_HASHES").map(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default();
    // DS_CB_BINS=<file,...>: programs saved by a run (`shaders/<address>.bin`),
    // found in the store by their code hash (';' separates them too: the
    // run scripts split their variables at commas).
    for f in std::env::var("DS_CB_BINS").map(|v| v.split([',', ';']).filter(|f| !f.is_empty()).map(str::to_string).collect::<Vec<_>>()).unwrap_or_default() {
        let Ok(bytes) = std::fs::read(&f) else {
            crate::warn!("compile bench: cannot read {f}");
            continue;
        };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let Some(last) = rdna::decode_program(&words).ok().and_then(|i| i.last().map(|l| (l.pc / 4 + l.len as u32) as usize)) else { continue };
        let h = super::shaders::hash_words(&words[..last.min(words.len())]);
        crate::info!("compile bench: {f}: code hash {h:#018x}");
        only.push(h);
    }
    let spv_dir = std::env::var("DS_CB_SPV").ok().filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
    let spv_in = std::env::var("DS_CB_SPV_IN").ok().filter(|d| !d.is_empty()).map(std::path::PathBuf::from);
    if let Some(d) = &spv_dir {
        let _ = std::fs::create_dir_all(d);
    }
    // (DS_CB_NONCE=0: modules as translated, which the driver's shader
    // cache may serve.)
    super::exec::FORCE_NONCE.store(std::env::var("DS_CB_NONCE").ok().as_deref() != Some("0"), std::sync::atomic::Ordering::Relaxed);
    if let Err(e) = crate::gpu::hal::init() {
        crate::error!("compile bench: Vulkan: {e}");
        return 2;
    }
    super::fixedva::init();
    // DS_CB_BUNDLES=1: the game's own compute programs (the particle
    // bundles' and the engine's shader files) instead of the learned ones,
    // each with the spec guessed from its shader object: what compiling
    // them all ahead would take (DS_CB_SAMPLE=<n>: every n-th by code
    // hash).
    let source = if std::env::var("DS_CB_BUNDLES").ok().as_deref() == Some("1") { bundle_compute(src) } else { super::precompile::learned_compute() };
    // DS_CB_MAX_INSTS=<n>: programs of at most n instructions.
    let max_insts = std::env::var("DS_CB_MAX_INSTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
    let mut progs: Vec<(u64, std::sync::Arc<Vec<u32>>, Vec<rdna::translate::Spec>, usize)> = source
        .into_iter()
        .filter(|(h, _, specs)| !specs.is_empty() && (only.is_empty() || only.contains(h)))
        .filter_map(|(h, code, specs)| {
            let n = rdna::decode_program(&code).ok()?.len();
            ((n >= min_insts || !only.is_empty()) && n <= max_insts).then_some((h, code, specs, n))
        })
        .collect();
    progs.sort_by(|a, b| b.3.cmp(&a.3));
    progs.truncate(max);
    crate::info!("compile bench: {} programs of {min_insts} instructions or more (the largest first)", progs.len());
    let mut rows: Vec<(u64, usize, usize, f64, f64)> = Vec::new();
    let t_all = Instant::now();
    // DS_CB_PER_LANE=1: translated per lane (`Spec::per_lane`) whatever the
    // learned spec says; 2 with subgroup-decided EXEC branches too (timing:
    // whether the program is right that way is not checked).
    let per_lane = std::env::var("DS_CB_PER_LANE").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    // DS_CB_SPEC=<n>: the program's n-th learned spec (in store order; the
    // last if it has fewer) instead of its first.
    let spec_ix = std::env::var("DS_CB_SPEC").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    for (h, code, specs, n) in &progs {
        let t0 = Instant::now();
        let mut spec = specs[spec_ix.min(specs.len() - 1)].clone();
        if per_lane != 0 {
            spec.per_lane = true;
            spec.lane_votes = per_lane == 2;
        }
        // DS_CB_LOCKSTEP_OFF=1: without lockstep (`Spec::lockstep_off`).
        if std::env::var("DS_CB_LOCKSTEP_OFF").ok().as_deref() == Some("1") {
            spec.lockstep_off = true;
        }
        // DS_CB_SG_WAVES=1: as subgroup waves (`Spec::sg_waves`).
        // DS_CB_WAVE_SG64=1: as on a device with compute subgroups of 64 and maximal
        // reconvergence (`Spec::wave_sg64`).
        if std::env::var("DS_CB_WAVE_SG64").ok().as_deref() == Some("1") {
            spec.wave_sg64 = true;
        }
        if std::env::var("DS_CB_SG_WAVES").ok().as_deref() == Some("1") {
            spec.sg_waves = true;
        }
        // DS_CB_NO_GUARDS=1: VGPR writes without their lane guards
        // (`Spec::lane_guards`; sizing only: wrong under a partial EXEC).
        if std::env::var("DS_CB_NO_GUARDS").ok().as_deref() == Some("1") {
            spec.lane_guards = false;
        }
        // (Learned specs as a preparation keys them now; `DS_CB_FORMATS=1`
        // keeps the formats the learned dispatches had instead of the
        // run-time decode, `FORMAT_RT`: what specializing them would save.)
        if let Ok(insts) = super::shaders::decode_named(code, *h) {
            super::shaders::ray_modes(&mut spec, super::shaders::traces(*h, &insts));
            let plan = rdna::analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, false, false);
            let learned = spec.resources.clone();
            // (Their single formats noted first, as the title's load does.)
            super::shaders::seed_formats(*h, &specs.iter().map(|s| s.resources.as_slice()).collect::<Vec<_>>());
            super::shaders::key_learned_spec(*h, &insts, &plan, &mut spec);
            if std::env::var("DS_CB_FORMATS").ok().as_deref() == Some("1") {
                for (r, l) in spec.resources.iter_mut().zip(learned.iter()) {
                    if matches!(r, rdna::translate::ResSpec::Buffer { format, .. } if *format == rdna::translate::FORMAT_RT) {
                        *r = l.clone();
                    }
                }
            }
        }
        // DS_CB_LOCKSTEP_CENSUS=1: why each program runs in lockstep mode (`rdna::translate::
        // lockstep_census`), one line per program; no translation or compile.
        if matches!(std::env::var("DS_CB_LOCKSTEP_CENSUS").ok().as_deref(), Some("1" | "2")) {
            if let Ok(insts) = super::shaders::decode_named(code, *h) {
                crate::info!("lockstep census: {h:016x} {n} instructions {}", rdna::translate::lockstep_census(&spec, &insts));
                // (`DS_CB_CODE_DIR=<dir>`: each program's words as <hash>.bin, for offline analysis.)
                if let Ok(dir) = std::env::var("DS_CB_CODE_DIR") {
                    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let _ = std::fs::write(format!("{dir}/{h:016x}.bin"), bytes);
                }
                // (=2: each divergent cross-lane operation with the instructions around it.)
                if std::env::var("DS_CB_LOCKSTEP_CENSUS").ok().as_deref() == Some("2") {
                    for pc in rdna::translate::divergent_lane_ops(&insts) {
                        let Some(k) = insts.iter().position(|i| i.pc == pc) else { continue };
                        for i in &insts[k.saturating_sub(10)..(k + 4).min(insts.len())] {
                            crate::info!("lockstep census: {h:016x}   {}{:#06x}: {}", if i.pc == pc { ">" } else { " " }, i.pc, rdna::disasm(i));
                        }
                    }
                }
            }
            continue;
        }
        // (Its translation's warnings follow, logged for shader 0x0: `DS_BARRIER_CENSUS` reads them
        // by this line.)
        crate::info!("compile bench: translating {h:#018x} ({n} instructions, wave64 {}, local size {:?})", spec.wave64, spec.cs_local_size);
        let tr = match super::shaders::translate_code_for_spec(code, *h, spec) {
            Ok(t) => t,
            Err(e) => {
                crate::warn!("compile bench: {h:#018x}: translation failed: {e}");
                continue;
            }
        };
        let translate_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(d) = &spv_dir {
            let bytes: Vec<u8> = tr.spirv().iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(d.join(format!("{h:016x}.spv")), bytes);
        }
        // DS_CB_SPV_IN=<dir>: `<hash>.spv` there replaces the translation's
        // module (the same interface, e.g. `spvval --opt` output).
        let replaced = spv_in.as_ref().and_then(|d| std::fs::read(d.join(format!("{h:016x}.spv"))).ok()).map(|b| {
            let mut t = (*tr).clone();
            t.set_spirv(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            t
        });
        let tr = replaced.as_ref().unwrap_or(&tr);
        // DS_CB_NOCOMPILE=1: translations only (with DS_CB_SPV: the modules
        // for `spvval`).
        if std::env::var("DS_CB_NOCOMPILE").ok().as_deref() == Some("1") {
            rows.push((*h, *n, tr.spirv_len(), translate_ms, 0.0));
            continue;
        }
        match super::exec::bench_compute_pipeline(tr) {
            Ok(d) => {
                let ms = d.as_secs_f64() * 1e3;
                crate::info!("compile bench: {h:#018x}: {n} instructions, {} SPIR-V words{}, translated in {translate_ms:.0} ms, compiled in {ms:.0} ms", tr.spirv_len(), if replaced.is_some() { " (replaced)" } else { "" });
                rows.push((*h, *n, tr.spirv_len(), translate_ms, ms));
            }
            Err(e) => crate::warn!("compile bench: {h:#018x}: pipeline creation failed: {e}"),
        }
    }
    rows.sort_by(|a, b| b.4.total_cmp(&a.4));
    let total: f64 = rows.iter().map(|r| r.4).sum();
    let words: usize = rows.iter().map(|r| r.2).sum();
    crate::info!("compile bench:{}", super::trcache::status());
    crate::info!("compile bench: {} pipelines in {:.1} s ({:.1} s of compiles, {:.1} us per SPIR-V word); slowest:", rows.len(), t_all.elapsed().as_secs_f64(), total / 1e3, total * 1e3 / words.max(1) as f64);
    for (h, n, w, t, c) in rows.iter().take(15) {
        crate::info!("    {h:#018x}: {c:.0} ms ({n} instructions, {w} words, {:.1} us per word; translated in {t:.0} ms)", c * 1e3 / *w as f64);
    }
    // DS_CB_ROWS=<file>: every program's row (code hash, instructions,
    // SPIR-V words, translation and compile ms) as CSV.
    if let Some(f) = std::env::var("DS_CB_ROWS").ok().filter(|f| !f.is_empty()) {
        let csv: String = rows.iter().map(|(h, n, w, t, c)| format!("{h:016x},{n},{w},{t:.1},{c:.1}\n")).collect();
        if let Err(e) = std::fs::write(&f, csv) {
            crate::warn!("compile bench: cannot write {f}: {e}");
        }
    }
    0
}

#[cfg(test)]
mod recent_tests {
    /// `DS_PREPARE_RECENT`: a program stays when its translation key is a recent one; another spec
    /// of the same program has another key and goes.
    /// A version with a record of use passes the door for large builds, a guess of its size does not.
    #[test]
    fn a_proven_version_is_not_built_as_a_guess() {
        use crate::gpu::admission::{deferred, preparing, preparing_guard, SAFE_WORDS};
        super::note_proven([0xb16_0001].into_iter());
        assert!(super::is_proven(0xb16_0001) && !super::is_proven(0xb16_0002));
        // (As `work_item_inner` runs them: the guard's own mark inside.)
        assert!(preparing_guard(|| deferred(SAFE_WORDS + 1)));
        if !crate::gpu::admission::pressure() {
            assert!(!preparing(false, || preparing_guard(|| deferred(SAFE_WORDS + 1))));
        }
    }

    #[test]
    fn only_programs_of_recent_sessions_stay() {
        let spec = |user_sgprs| rdna::translate::Spec { user_sgprs, ..rdna::translate::Spec::compute([8, 8, 1]) };
        let mut progs: Vec<super::Prog> = [4, 5, 6].map(|n| (7, std::sync::Arc::new(vec![0]), spec(n), 1)).into();
        let mut keys = Vec::new();
        super::keep_recent(&mut progs, |k| {
            keys.push(k);
            keys.len() != 2
        });
        assert_eq!(progs.iter().map(|p| p.2.user_sgprs).collect::<Vec<_>>(), [4, 6]);
        keys.dedup();
        assert_eq!(keys.len(), 3);
    }
}

#[cfg(test)]
#[test]
fn a_stored_shader_object_gives_its_registers_and_its_wave_size() {
    let mut o = vec![0u8; 0x100];
    let mut put = |at: usize, v: &[u8]| o[at..at + v.len()].copy_from_slice(v);
    put(0, &0x3433_3231u32.to_le_bytes());
    put(4, &0x18u32.to_le_bytes());
    put(0x20, &0x60u64.to_le_bytes());
    put(0x5C, &[2]);
    for (k, (r, v)) in [(0x213u32, 0x98u32), (0x207, 8)].into_iter().enumerate() {
        put(0x80 + 8 * k, &r.to_le_bytes());
        put(0x84 + 8 * k, &v.to_le_bytes());
    }
    assert_eq!(object_regs(&o), Some((0x98, [8, 1, 1], 0)), "no special registers");
    o[0x28] = 0x78;
    o[0xB0..0xB4].copy_from_slice(&0x8041u32.to_le_bytes());
    assert_eq!(object_regs(&o), Some((0x98, [8, 1, 1], 0x8041)));
    o[0x28..0x30].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(object_regs(&o).map(|r| r.2), Some(0), "a pointer out of the object");
}
