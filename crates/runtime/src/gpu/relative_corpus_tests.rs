//! Compile-only comparison of caller-supplied local shaders; never dispatches them.
use super::*;
use rdna::translate::{self, BindingKind as K};
use std::path::Path;
use std::time::Instant;
fn words(path: &Path) -> Vec<u32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}
pub(super) fn kind(k: K) -> hal::DescKind {
    match k {
        K::SgprUniform => hal::DescKind::UniformBuffer,
        K::Image(_)
        | K::ImageAlt(_)
        | K::CubeFaces(_)
        | K::ImageArray(_)
        | K::CubeFacesArray(_) => hal::DescKind::SampledImage,
        K::StorageImage(_) | K::StorageImageMips(_) | K::StorageImageArray(_) => {
            hal::DescKind::StorageImage
        }
        K::Sampler(_) | K::CompareSampler(_) => hal::DescKind::Sampler,
        _ => hal::DescKind::StorageBuffer,
    }
}
#[test]
#[ignore = "compile-only local corpus, requires Vulkan and RDNA_MIXED_CORPUS; run alone under the GPU turn"]
fn relative_register_corpus_code_and_scratch() {
    let root =
        std::path::PathBuf::from(std::env::var("RDNA_MIXED_CORPUS").expect("external corpus path"));
    let manifest: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(root.join("manifest.json")).unwrap())
            .unwrap();
    let output = root.join("comparison");
    std::fs::create_dir_all(&output).unwrap();
    hal::init().unwrap();
    // Test entry points do not run linux_main's normal learned-store initialization.
    precompile::set_store(root.join("source-store/shaders/shader-specs.txt"));
    let learned = precompile::learned_compute();
    pcache::set_dir(output.join("pipelines"));
    exec::FORCE_NONCE.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut rows = Vec::new();
    for item in manifest {
        let name = item["program"].as_str().unwrap();
        let code = rdna::decode_program(&words(&root.join(format!("{name}.bin")))).unwrap();
        let spec = if item["learned_compute"].as_bool().unwrap_or(false) {
            let hash = u64::from_str_radix(name, 16).unwrap();
            learned
                .iter()
                .find(|(h, _, _)| *h == hash)
                .expect("learned corpus program")
                .2[0]
                .clone()
        } else {
            translate::Spec::from_words(
                std::fs::read_to_string(root.join(format!("{name}.spec")))
                    .unwrap()
                    .trim(),
            )
            .unwrap()
        };
        std::fs::write(output.join(format!("{name}.spec")), spec.to_words()).unwrap();
        let plan = rdna::analysis::analyze_opts(
            &code,
            spec.user_sgprs,
            spec.user_base,
            spec.stage == translate::Stage::Vertex,
            false,
        );
        let mut previous = None;
        let mut previous_warnings = None;
        for fast in [false, true] {
            let mode = if fast { "fast" } else { "reference" };
            let mut spec = spec.clone();
            spec.tr_set &=
                !(translate::tr_set::RELATIVE_ARRAYS | translate::tr_set::RELATIVE_MIXED);
            spec.tr_set |= if fast {
                translate::tr_set::RELATIVE_MIXED
            } else {
                translate::tr_set::RELATIVE_ARRAYS
            };
            let t = Instant::now();
            let out = translate::translate(&code, &plan, &spec).unwrap();
            let translate_ms = t.elapsed().as_secs_f64() * 1000.;
            if fast {
                assert_eq!(
                    Some(&out.warnings),
                    previous_warnings.as_ref(),
                    "warnings changed: {name}"
                );
            } else {
                previous_warnings = Some(out.warnings.clone());
            }
            if !fast {
                previous = Some(out.spirv.clone());
            }
            let identical = out.spirv == *previous.as_ref().unwrap();
            if item["expect_same_code"].as_bool().unwrap_or(false) {
                assert!(
                    identical,
                    "read-only relative corpus should keep byte-identical SPIR-V: {name}"
                );
            }
            let path = output.join(format!("{name}-{mode}.spv"));
            std::fs::write(
                &path,
                out.spirv
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let stage = if spec.stage == translate::Stage::Compute {
                hal::ShaderStages::COMPUTE
            } else {
                hal::ShaderStages::FRAGMENT
            };
            let mut bindings: Vec<_> = exec::descriptor_bindings(&out)
                .map(|b| hal::BindingDesc {
                    binding: b.binding,
                    kind: kind(b.kind),
                    count: b.count,
                    stages: stage,
                })
                .collect();
            let hash = out
                .spirv
                .iter()
                .fold(0x6274_0000_0000_0000u64 | fast as u64, |h, &v| {
                    (h ^ (v as u64)).wrapping_mul(0x100000001b3)
                });
            let before = pcache::source_builds();
            let t = Instant::now();
            let built = if spec.stage == translate::Stage::Compute {
                hal::build_compute(&hal::ComputeBuild {
                    spirv: &out.spirv,
                    bindings: &bindings,
                    push_mode: false,
                    push_constants: &[hal::PushRange {
                        stages: stage,
                        offset: 0,
                        size: 40,
                    }],
                    cache_key: Some(hash),
                    program_hash: None,
                    temporary: None,
                })
                .unwrap()
            } else {
                let vs = words(&root.join(format!("{name}.vs.spv")));
                for b in item["vs_bindings"].as_array().unwrap() {
                    let ty = match b[1].as_u64().unwrap() {
                        6 => hal::DescKind::UniformBuffer,
                        7 => hal::DescKind::StorageBuffer,
                        _ => panic!("unexpected VS descriptor"),
                    };
                    bindings.push(hal::BindingDesc {
                        binding: b[0].as_u64().unwrap() as u32,
                        kind: ty,
                        count: b[2].as_u64().unwrap() as u32,
                        stages: hal::ShaderStages::VERTEX,
                    });
                }
                bindings.sort_by_key(|b| b.binding);
                let stages = [
                    hal::GfxStage {
                        kind: hal::StageKind::Vertex,
                        spirv: &vs,
                        name: "corpus vertex".into(),
                    },
                    hal::GfxStage {
                        kind: hal::StageKind::Fragment,
                        spirv: &out.spirv,
                        name: name.into(),
                    },
                ];
                let colors: Vec<_> = item["colors"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| hal::Format::from_raw(i32::try_from(v.as_u64().unwrap()).unwrap()))
                    .collect();
                let blend: Vec<hal::BlendState> =
                    serde_json::from_value(item["blend"].clone()).unwrap();
                let describe = || format!("local corpus {name} {mode}");
                hal::build_graphics(&hal::GfxBuild {
                    sample_locs: None,
                    stages: &stages,
                    bindings: &bindings,
                    push_mode: false,
                    push_constants: &[hal::PushRange {
                        stages: hal::ShaderStages::VERTEX
                            | hal::ShaderStages::FRAGMENT
                            | hal::ShaderStages::COMPUTE
                            | hal::ShaderStages::MESH,
                        offset: 0,
                        size: 40,
                    }],
                    topology_class: hal::Topology::TriangleList,
                    patches: false,
                    depth_clamp: false,
                    viewport_clamp: false,
                    fill: item["fill"].as_u64().unwrap() as u8,
                    colors: &colors,
                    blend: &blend,
                    depth: hal::Format::from_raw(
                        i32::try_from(item["depth"].as_u64().unwrap()).unwrap(),
                    ),
                    cache_key: hash,
                    code_fingerprint: hash,
                    writes: None,
                    describe: &describe,
                })
                .unwrap()
            };
            let compile_ms = t.elapsed().as_secs_f64() * 1000.;
            let source_builds = pcache::source_builds() - before;
            assert!(
                source_builds > 0,
                "must compile cold, never replay a stored binary"
            );
            rows.push(serde_json::json!({"program":name,"mode":mode,"spirv_words":out.spirv.len(),"translate_ms":translate_ms,"compile_ms":compile_ms,"cache_key":format!("{:016x}",hash),"kind":if spec.stage==translate::Stage::Compute {"c"}else{"g"},"source_builds":source_builds,"same_spirv":identical}));
            hal::destroy_pipeline(built.pipeline);
            hal::destroy_pipeline_layout(built.layout);
            hal::destroy_bind_layout(built.set_layout);
            std::fs::write(
                output.join("rows.json"),
                serde_json::to_vec_pretty(&rows).unwrap(),
            )
            .unwrap();
            eprintln!("RELATIVE_COMPILE {}", rows.last().unwrap());
        }
    }
}
