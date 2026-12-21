#![cfg(target_os = "macos")]
use objc2_foundation::NSString;
use objc2_metal::*;
use rdna::conformance::{self, Case, INPUT_BASE, OUTPUT_BASE, UNWRITTEN};
use std::collections::BTreeMap;

fn launch(case: &Case) -> shader_msl::Launch {
    shader_msl::Launch {
        user_sgprs: 8,
        rsrc1: 0,
        rsrc2: case.rsrc2(),
        threads: [case.threads(), 1, 1],
        wave64: case.wave64,
    }
}

fn run(
    dev: &objc2::runtime::ProtocolObject<dyn MTLDevice>,
    case: &Case,
    msl: &shader_msl::Msl,
) -> Result<Vec<u32>, String> {
    let opts = MTLCompileOptions::new();
    #[allow(deprecated)]
    opts.setFastMathEnabled(false);
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(&msl.source), Some(&opts))
        .map_err(|e| e.localizedDescription().to_string())?;
    let f = lib
        .newFunctionWithName(&NSString::from_str(msl.entry))
        .ok_or("missing entry")?;
    let pipeline = dev
        .newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| e.localizedDescription().to_string())?;
    if pipeline.threadExecutionWidth() != msl.simd_width as usize {
        return Err("unexpected SIMD width".into());
    }
    let buffer = |words: &[u32]| {
        let b = dev
            .newBufferWithLength_options(
                (words.len() * 4).max(4),
                MTLResourceOptions::StorageModeShared,
            )
            .expect("buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr(),
                b.contents().as_ptr().cast(),
                words.len(),
            );
        }
        b
    };
    let input = buffer(&case.input);
    let output = buffer(&vec![UNWRITTEN; case.expect.len()]);
    let user = buffer(&case.user_data(INPUT_BASE, OUTPUT_BASE));
    let entries = [
        2u64,
        INPUT_BASE,
        case.input.len() as u64 * 4,
        input.gpuAddress(),
        OUTPUT_BASE,
        case.expect.len() as u64 * 4,
        output.gpuAddress(),
    ];
    let regions =
        buffer(unsafe { std::slice::from_raw_parts(entries.as_ptr().cast(), entries.len() * 2) });
    let scratch = buffer(&vec![
        0;
        (msl.scratch_bytes_per_lane * case.threads() / 4)
            as usize
    ]);
    let q = dev.newCommandQueue().ok_or("queue")?;
    let cb = q.commandBuffer().ok_or("command buffer")?;
    let enc = cb.computeCommandEncoder().ok_or("encoder")?;
    enc.setComputePipelineState(&pipeline);
    enc.useResource_usage(
        objc2::runtime::ProtocolObject::from_ref(&*input),
        MTLResourceUsage::Read,
    );
    enc.useResource_usage(
        objc2::runtime::ProtocolObject::from_ref(&*output),
        MTLResourceUsage::Read | MTLResourceUsage::Write,
    );
    for (idx, b) in [(2, &user), (3, &regions), (4, &scratch)] {
        unsafe {
            enc.setBuffer_offset_atIndex(Some(b), 0, idx);
        }
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: case.threads() as usize,
            height: 1,
            depth: 1,
        },
    );
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    if cb.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("GPU dispatch: {:?}", cb.error()));
    }
    Ok(unsafe {
        std::slice::from_raw_parts(output.contents().as_ptr().cast::<u32>(), case.expect.len())
    }
    .to_vec())
}

#[test]
fn smoke() {
    let mut a = rdna::asm::Asm::new();
    use rdna::asm::Src::*;
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.vop1("v_mov_b32", 2, I(7));
    a.mubuf("buffer_store_dword", 2, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "smoke".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: vec![7; 32],
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        println!("Smoke GPU dispatch unavailable: no Metal device");
        return;
    };
    let got = run(&dev, &case, &msl).unwrap();
    assert_eq!(got, case.expect);
}

#[test]
fn conformance() {
    let dev = MTLCreateSystemDefaultDevice();
    let mut unrun = 0;
    let mut counts = BTreeMap::new();
    let (mut passed, mut failed, mut unsupported) = (0, 0, 0);
    let cases = conformance::cases();
    for c in &cases {
        objc2::rc::autoreleasepool(
            |_| match shader_msl::translate_dispatch(&c.code, &launch(c)) {
                Err(e) => {
                    unsupported += 1;
                    *counts.entry(e.feature.clone()).or_insert(0) += 1;
                    println!("unsupported {} ({e})", c.name);
                }
                Ok(m) => {
                    if let Ok(dir) = std::env::var("MSL_DUMP_DIR") {
                        std::fs::write(
                            std::path::Path::new(&dir)
                                .join(format!("{}.metal", c.name.replace('/', "_"))),
                            &m.source,
                        )
                        .unwrap();
                    }
                    let Some(dev) = &dev else {
                        unrun += 1;
                        println!("unrun {} (no Metal device)", c.name);
                        return;
                    };
                    match run(dev, c, &m) {
                        Ok(got) => {
                            let diffs = conformance::check(c, &got, 5);
                            if !c.slots.is_empty() {
                                let lanes = c.lanes() as usize;
                                let bad = c
                                    .expect
                                    .chunks(lanes)
                                    .zip(got.chunks(lanes))
                                    .enumerate()
                                    .filter(|(k, (w, g))| {
                                        let default = conformance::Slot::default();
                                        let slot = c.slots.get(*k).unwrap_or(&default);
                                        w.iter()
                                            .zip(*g)
                                            .any(|(&w, &g)| !conformance::matches(slot, w, g))
                                    })
                                    .count();
                                println!("slots {}: {bad}/{} failing", c.name, c.slots.len());
                            }
                            if diffs.is_empty() {
                                passed += 1;
                                println!("pass {}", c.name);
                            } else {
                                failed += 1;
                                println!("fail {}: {}", c.name, diffs.join("\n"));
                            }
                        }
                        Err(e) => {
                            failed += 1;
                            println!("fail {}: {e}", c.name);
                        }
                    }
                }
            },
        );
    }
    println!(
        "{passed} passed, {failed} failed, {unsupported} unsupported of {}",
        cases.len()
    );
    if unrun != 0 {
        println!("{unrun} translated cases unrun (Metal device unavailable)");
    }
    let mut counts: Vec<_> = counts.into_iter().collect();
    counts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (n, c) in counts.into_iter().take(20) {
        println!("{c:5} {n}");
    }
    assert_eq!(failed, 0);
    assert_eq!(unsupported, 0);
    if std::env::var_os("MSL_REQUIRE_GPU").is_some() {
        assert_eq!(unrun, 0, "Metal device unavailable");
    }
}
