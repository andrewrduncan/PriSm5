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
    a.sopp("s_inst_prefetch", 1);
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

#[test]
fn scalar_bitfield_extract() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    for (op, value, control, expected) in [
        ("s_bfe_u32", 0xdeadbeef, 8 << 16 | 8, 0xbe),
        ("s_bfe_i32", 0xdeadbeef, 8 << 16 | 8, 0xffffffbe),
        ("s_bfe_u32", 0xdeadbeef, 32 << 16 | 16, 0xdead),
        ("s_bfe_i32", 0xdeadbeef, 127 << 16 | 16, 0xffffdead),
        ("s_bfe_u32", 0xffffffff, 0, 0),
        ("s_bfe_i32", 0x80000000, 8 << 16 | 30, 0xfffffffe),
    ] {
        let mut a = rdna::asm::Asm::new();
        a.sop1("s_mov_b32", 8, L(value));
        a.sop2(op, 9, S(8), L(control));
        a.sop2("s_cselect_b32", 10, I(1), I(0));
        a.vop2("v_lshlrev_b32", 1, I(3), 0);
        a.vop1("v_mov_b32", 2, S(9));
        a.vop1("v_mov_b32", 3, S(10));
        a.mubuf("buffer_store_dwordx2", 2, 1, 4, I(0), 0, true, false);
        a.end();
        let case = Case {
            name: op.into(),
            wave64: false,
            waves: 1,
            lds: 0,
            code: a.words(),
            input: vec![],
            expect: [expected, u32::from(expected != 0)].repeat(32),
            slots: vec![],
        };
        let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
        assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
    }
}

#[test]
fn sdwa_arithmetic_and_compare() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop1("v_mov_b32", 2, L(0xaabbccdd));
    a.vop1("v_mov_b32", 3, L(0x00008000));
    a.sop1("s_mov_b32", 8, I(2));
    // Add signed byte 1 of v3 (-128) and scalar s8, preserve the
    // other bytes of v2, write byte 2.
    a.vop2("v_add_u32", 2, Code(249), 8);
    a.raw(&[3 | (2 << 8) | (2 << 11) | (1 << 16) | (1 << 19) | (6 << 24) | (1 << 31)]);
    // Compare byte 2 of v2 (unsigned 130) with scalar s8, write SGPR 9.
    a.vopc("v_cmp_gt_u32", Code(249), 8);
    a.raw(&[2 | (9 << 8) | (1 << 15) | (2 << 16) | (6 << 24) | (1 << 31)]);
    a.vop1("v_mov_b32", 3, S(9));
    // VCC true selects the upper byte of v2 with SDWA.
    a.vopc("v_cmp_eq_u32", I(0), 0);
    // Only lane zero gets 0xaa in the low byte; other lanes get 0xdd.
    a.vop2("v_cndmask_b32", 2, Code(249), 2);
    a.raw(&[2 | (2 << 11) | (0 << 16) | (3 << 24)]);
    a.vop2("v_lshlrev_b32", 1, I(3), 0);
    a.mubuf("buffer_store_dwordx2", 2, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "SDWA arithmetic and compare".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: [0xaa82ccaa, 0xffffffff]
            .into_iter()
            .chain([0xaa82ccdd, 0xffffffff].repeat(31))
            .collect(),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn global_dword_access() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(3), 0);
    // Global load with SGPR base s0:s1 and lane byte offset v1.
    a.raw(&[0xdc000000 | (2 << 14) | (0xd << 18), 1 | (2 << 24)]);
    // Global store with SGPR base s4:s5 and lane byte offset v1.
    a.raw(&[
        0xdc000000 | (2 << 14) | (0x1d << 18),
        1 | (2 << 8) | (4 << 16),
    ]);
    // The VGPR-pair form has no scalar base and uses a signed immediate.
    a.vop2("v_add_u32", 5, S(0), 1);
    a.vop2("v_add_u32", 5, I(4), 5);
    a.vop1("v_mov_b32", 6, S(1));
    a.raw(&[
        0xdc000000 | (2 << 14) | (0xd << 18) | 0xffc,
        5 | (125 << 16) | (2 << 24),
    ]);
    a.raw(&[
        0xdc000000 | (2 << 14) | (0x1d << 18) | 256,
        1 | (2 << 8) | (4 << 16),
    ]);
    a.end();
    let case = Case {
        name: "global dword access".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: (0..64).map(|x| 0x12340000 + x).collect(),
        expect: (0..64).map(|x| 0x12340000 + x).collect::<Vec<_>>().repeat(2),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn pack_half_round_toward_zero() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let values = [
        1.0009f32,
        -1.0009,
        65536.0,
        -65536.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
        0.0000001,
        -0.0000001,
    ];
    let input: Vec<_> = values
        .into_iter()
        .cycle()
        .take(64)
        .map(f32::to_bits)
        .collect();
    let expect = input
        .chunks_exact(2)
        .map(|v| {
            u32::from(rdna::emu::f32_to_half_rtz(f32::from_bits(v[0])))
                | (u32::from(rdna::emu::f32_to_half_rtz(f32::from_bits(v[1]))) << 16)
        })
        .collect();
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(3), 0);
    a.mubuf("buffer_load_dwordx2", 2, 1, 0, I(0), 0, true, false);
    a.vop2("v_cvt_pkrtz_f16_f32", 4, V(2), 3);
    a.vop2("v_lshlrev_b32", 5, I(2), 0);
    a.mubuf("buffer_store_dword", 4, 5, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "packed half RTZ".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input,
        expect,
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn float_class_compare() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let values = [
        f32::NEG_INFINITY,
        -1.0,
        -0.0,
        0.0,
        1.0,
        f32::INFINITY,
        f32::NAN,
        2.0,
    ];
    let input = values
        .into_iter()
        .cycle()
        .take(32)
        .map(f32::to_bits)
        .collect();
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
    a.vop1("v_mov_b32", 3, L((1 << 2) | (1 << 6) | (1 << 1)));
    a.vopc("v_cmp_class_f32", V(2), 3);
    a.vop1("v_mov_b32", 4, I(1));
    a.vop2("v_cndmask_b32", 5, I(0), 4);
    a.mubuf("buffer_store_dword", 5, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "float class compare".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input,
        expect: [1, 0, 0, 1, 0, 0, 1, 0].repeat(4),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}
