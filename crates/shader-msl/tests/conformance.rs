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
    unsafe {
        enc.setBytes_length_atIndex(
            std::ptr::NonNull::from(&INPUT_BASE).cast(),
            8,
            shader_msl::CODE_BASE_BUFFER,
        );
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
    a.sopp("s_trap", 2);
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
        expect: (0..64)
            .map(|x| 0x12340000 + x)
            .collect::<Vec<_>>()
            .repeat(2),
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

#[test]
fn capture_arithmetic() {
    use rdna::asm::{Mods, Src::*};
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop1("v_mov_b32", 2, L(2.0f32.to_bits()));
    a.vop1("v_mov_b32", 3, L(3.0f32.to_bits()));
    for (dst, op) in [(8, 0x21), (9, 0x20), (10, 0x2d), (11, 0x2c)] {
        a.raw(&[(op << 25) | (dst << 17) | (3 << 9) | 258, 4.0f32.to_bits()]);
    }
    a.vop1("v_cvt_f32_u32", 12, L(0x80000000));
    a.vop1("v_cos_f32", 13, I(0));
    a.vop1("v_sin_f32", 14, L(0.25f32.to_bits()));
    a.vop1("v_log_f32", 15, L(8.0f32.to_bits()));
    a.vop3(
        "v_cvt_pk_u8_f32",
        16,
        &[L(42.5f32.to_bits()), I(2), S(0)],
        Mods::default(),
    );
    a.vop1("v_cvt_f32_f16", 17, L(0xabcd3e00));
    a.sop1("s_mov_b32", 8, L(0x80000001));
    a.sop2("s_lshl4_add_u32", 9, S(8), I(3));
    a.vop1("v_mov_b32", 18, S(9));
    a.sop2("s_cselect_b32", 9, I(1), I(0));
    a.vop1("v_mov_b32", 19, S(9));
    for (dst, op) in [
        (20, "s_lshl1_add_u32"),
        (21, "s_lshl2_add_u32"),
        (22, "s_lshl3_add_u32"),
    ] {
        a.sop2(op, 9, I(2), I(3));
        a.vop1("v_mov_b32", dst, S(9));
    }
    a.vop1("v_mov_b32", 23, L(0x0000ff00));
    a.vop1("v_cvt_f32_u32", 23, Code(249));
    a.raw(&[23 | (6 << 8) | (1 << 16)]);
    a.vop2("v_lshlrev_b32", 1, I(6), 0);
    for k in 0..4 {
        a.mubuf(
            "buffer_store_dwordx4",
            8 + 4 * k,
            1,
            4,
            I(0),
            16 * k,
            true,
            false,
        );
    }
    a.end();
    let expected = [
        10.0f32.to_bits(),
        11.0f32.to_bits(),
        10.0f32.to_bits(),
        11.0f32.to_bits(),
        (0x80000000u32 as f32).to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        3.0f32.to_bits(),
        (INPUT_BASE as u32 & !(255 << 16)) | (42 << 16),
        1.5f32.to_bits(),
        19,
        1,
        7,
        11,
        19,
        255.0f32.to_bits(),
    ];
    let case = Case {
        name: "capture arithmetic".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: expected.repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn mixed_fma_and_sdwa_conversions() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop1("v_mov_b32", 2, L(0xc0003c00));
    a.vop1("v_mov_b32", 3, L(3.0f32.to_bits()));
    a.vop1("v_mov_b32", 4, L(4.0f32.to_bits()));
    a.vop3p("v_fma_mix_f32", 8, &[V(2), V(3), V(4)], 1, 1, 0, 1);
    a.vop1("v_mov_b32", 9, L(0xaaaa5555));
    a.vop3p("v_fma_mixlo_f16", 9, &[V(2), V(3), V(4)], 0, 1, 0, 0);
    a.vop3p("v_fma_mixhi_f16", 9, &[V(2), V(3), V(4)], 0, 1, 0, 0);
    a.vop1("v_mov_b32", 10, L(0xdeadbeef));
    a.vop1("v_cvt_u32_f32", 10, Code(249));
    a.raw(&[4 | (1 << 8) | (2 << 11) | (6 << 16)]);
    a.vop1("v_cvt_f32_f16", 11, Code(249));
    a.raw(&[2 | (6 << 8) | (5 << 16)]);
    a.vop2("v_lshlrev_b32", 1, I(4), 0);
    a.mubuf("buffer_store_dwordx4", 8, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "mixed FMA and SDWA conversions".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: [
            10.0f32.to_bits(),
            0x47004700,
            0xdead04ef,
            (-2.0f32).to_bits(),
        ]
        .repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn scalar_relative_addressing() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.sop1("s_mov_b32", 124, I(2));
    a.sop1("s_movreld_b32", 8, L(0x12345678));
    a.sop1("s_movrels_b32", 11, S(8));
    a.vop1("v_mov_b32", 2, S(11));
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_store_dword", 2, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "scalar relative addressing".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: vec![0x12345678; 32],
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert!(msl.source.contains("uint s[128]"));
    assert!(!msl.source.contains("uint v[256]"));
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn capture_sdwa_and_packed_norm() {
    use rdna::asm::{Mods, Src::*};
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    for (dst, op, input) in [
        (8, "v_sqrt_f32", 4.0f32),
        (9, "v_rcp_f32", 4.0),
        (10, "v_exp_f32", 3.0),
        (11, "v_log_f32", 8.0),
        (12, "v_floor_f32", 2.75),
    ] {
        a.vop1("v_mov_b32", 2, L(input.to_bits()));
        a.vop1(op, dst, Code(249));
        a.raw(&[2 | (6 << 8) | (6 << 16)]);
    }
    a.vop1("v_mov_b32", 2, L(0x0204));
    a.vop1("v_mov_b32", 3, L(0x0305));
    a.vop2("v_min_u32", 13, Code(249), 3);
    a.raw(&[2 | (6 << 8) | (1 << 16) | (1 << 24)]);
    a.vop2("v_max_u32", 14, Code(249), 3);
    a.raw(&[2 | (6 << 8) | (1 << 16) | (1 << 24)]);
    a.vop3(
        "v_cvt_pknorm_u16_f32",
        15,
        &[L(0.5f32.to_bits()), S(8)],
        Mods::default(),
    );
    // s8 is zero until the scalar program writes it.
    a.vop1("v_cvt_off_f32_i4", 16, I(15));
    a.sop1("s_mov_b64", 8, L(0x00000101));
    a.sop1("s_wqm_b64", 10, S(8));
    a.vop1("v_mov_b32", 17, S(10));
    a.sop1("s_wqm_b32", 11, S(8));
    a.vop1("v_mov_b32", 18, S(11));
    a.vop1("v_mov_b32", 2, L((-2.75f32).to_bits()));
    a.vop1("v_fract_f32", 19, Code(249));
    a.raw(&[2 | (6 << 8) | (6 << 16)]);
    a.vop2("v_lshlrev_b32", 1, I(4), 0);
    a.vop2("v_lshlrev_b32", 2, I(5), 0);
    a.vop2("v_add_u32", 1, V(1), 2);
    for k in 0..3 {
        a.mubuf(
            "buffer_store_dwordx4",
            8 + 4 * k,
            1,
            4,
            I(0),
            16 * k,
            true,
            false,
        );
    }
    a.end();
    let expect = [
        2.0f32.to_bits(),
        0.25f32.to_bits(),
        8.0f32.to_bits(),
        3.0f32.to_bits(),
        2.0f32.to_bits(),
        2,
        3,
        0x8000,
        (-0.0625f32).to_bits(),
        0xf0f,
        0xf0f,
        0.25f32.to_bits(),
    ];
    let case = Case {
        name: "capture SDWA and packed norm".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: expect.repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn structured_nested_loops_and_sparse_registers() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.sop1("s_mov_b32", 8, I(3)); // 0: outer count
    a.sop1("s_mov_b32", 10, I(0)); // 4: accumulator
    a.sop1("s_mov_b32", 9, I(2)); // 8: outer header
    a.sop2("s_add_u32", 10, S(10), I(1)); // 12: inner header
    a.sop2("s_sub_u32", 9, S(9), I(1));
    a.sopc("s_cmp_lg_u32", S(9), I(0));
    a.sopp("s_cbranch_scc1", (-4i16) as u16); // 24 -> 12
    a.sop2("s_sub_u32", 8, S(8), I(1));
    a.sopc("s_cmp_lg_u32", S(8), I(0));
    a.sopp("s_cbranch_scc1", (-8i16) as u16); // 36 -> 8
    a.vop1("v_mov_b32", 250, S(10));
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_store_dword", 250, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "structured nested loops".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: vec![6; 32],
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert!(msl.source.contains("uint v250=0u"));
    assert!(!msl.source.contains("uint s0=0u"));
    assert!(!msl.source.contains("uint s[128]"));
    assert!(!msl.source.contains("uint v[256]"));
    assert!(!msl.source.contains("switch(pc)"));
    assert_eq!(msl.source.matches("do {\n").count(), 2);
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn dynamic_formatted_buffer_load_store() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    for (fmt, d16) in [
        (5, false),
        (12, false),
        (56, false),
        (64, false),
        (29, false),
        (72, false),
        (56, true),
        (29, true),
        (12, true),
    ] {
        let mut a = rdna::asm::Asm::new();
        a.sop2("s_and_b32", 3, S(3), L(!(127 << 12)));
        a.sop2("s_or_b32", 3, S(3), L(fmt << 12));
        a.vop2("v_lshlrev_b32", 1, I(4), 0);
        if d16 {
            a.mubuf("buffer_load_format_d16_xyzw", 2, 1, 0, I(0), 0, true, false);
            a.mubuf("buffer_store_dwordx2", 2, 1, 4, I(0), 0, true, false);
        } else {
            a.mubuf("buffer_load_format_xyzw", 2, 1, 0, I(0), 0, true, false);
            a.mubuf("buffer_store_dwordx4", 2, 1, 4, I(0), 0, true, false);
        }
        a.sop2("s_and_b32", 7, S(7), L(!(127 << 12)));
        a.sop2("s_or_b32", 7, S(7), L(fmt << 12));
        a.mubuf(
            if d16 {
                "buffer_store_format_d16_xyzw"
            } else {
                "buffer_store_format_xyzw"
            },
            2,
            1,
            4,
            I(0),
            512,
            true,
            false,
        );
        a.end();
        let mut case = Case {
            name: format!("dynamic format {fmt} d16={d16}"),
            wave64: false,
            waves: 1,
            lds: 0,
            code: a.words(),
            input: [0x3f003c00, 0x3f800000, 0x40000000, 0x3f000000].repeat(32),
            expect: vec![UNWRITTEN; 256],
            slots: vec![],
        };
        case.expect = rdna::conformance::run_emu(&case).unwrap();
        let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
        assert_eq!(
            run(&dev, &case, &msl).unwrap(),
            case.expect,
            "{}",
            case.name
        );
    }
}

#[test]
fn stencil_export() {
    use rdna::asm::Src::*;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut ps = rdna::asm::Asm::new();
    ps.vop1("v_mov_b32", 1, L(0x125));
    ps.raw(&[0xf8000882, 1 << 8]); // MRTZ, stencil only
    ps.end();
    let spec = shader_msl::Graphics {
        gs_user_sgprs: 0,
        gs_wave64: false,
        mesh_threads: 32,
        ps_user_sgprs: 0,
        ps_wave64: false,
        gs_lds_bytes: 0,
        ps_input_addr: 0,
        ps_input_ena: 0,
        ps_inputs: vec![],
        color_formats: [0; 8],
        color_classes: [0; 8],
        color_permutations: [[0, 1, 2, 3]; 8],
        depth_export: false,
        flip_x: false,
        flip_y: false,
        gl_depth: false,
        screen_position: false,
        raw_xy: false,
        raw_z: false,
    };
    let mut source = shader_msl::translate_graphics(&[], &ps.words(), &spec)
        .unwrap()
        .source;
    source.push_str("\nvertex float4 stencil_vertex(uint id [[vertex_id]]) { return float4(id==1?3.0f:-1.0f,id==2?3.0f:-1.0f,0.0f,1.0f); }\nfragment float4 stencil_check() { return float4(1.0f,0.0f,0.0f,1.0f); }");
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts))
        .unwrap();
    let vertex = lib
        .newFunctionWithName(&NSString::from_str("stencil_vertex"))
        .unwrap();
    let pipeline = |entry| {
        let fragment = lib.newFunctionWithName(&NSString::from_str(entry)).unwrap();
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(Some(&vertex));
        desc.setFragmentFunction(Some(&fragment));
        desc.setStencilAttachmentPixelFormat(MTLPixelFormat::Stencil8);
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }
            .setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .unwrap()
    };
    let write_pipeline = pipeline("rdna_fragment");
    let check_pipeline = pipeline("stencil_check");
    let texture = |format, mode| {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format, 4, 4, false,
            )
        };
        desc.setStorageMode(mode);
        desc.setUsage(MTLTextureUsage::RenderTarget);
        device.newTextureWithDescriptor(&desc).unwrap()
    };
    let color = texture(MTLPixelFormat::RGBA8Unorm, MTLStorageMode::Shared);
    let stencil = texture(MTLPixelFormat::Stencil8, MTLStorageMode::Private);
    let state = |compare, op| {
        let stencil = MTLStencilDescriptor::new();
        stencil.setStencilCompareFunction(compare);
        stencil.setDepthStencilPassOperation(op);
        stencil.setReadMask(255);
        stencil.setWriteMask(255);
        let desc = MTLDepthStencilDescriptor::new();
        desc.setFrontFaceStencil(Some(&stencil));
        desc.setBackFaceStencil(Some(&stencil));
        device.newDepthStencilStateWithDescriptor(&desc).unwrap()
    };
    let write = state(MTLCompareFunction::Always, MTLStencilOperation::Replace);
    let check = state(MTLCompareFunction::Equal, MTLStencilOperation::Keep);
    let pass = MTLRenderPassDescriptor::new();
    let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    a.setTexture(Some(&color));
    a.setLoadAction(MTLLoadAction::Clear);
    a.setStoreAction(MTLStoreAction::Store);
    let a = pass.stencilAttachment();
    a.setTexture(Some(&stencil));
    a.setLoadAction(MTLLoadAction::Clear);
    a.setStoreAction(MTLStoreAction::DontCare);
    a.setClearStencil(0);
    let queue = device.newCommandQueue().unwrap();
    let cb = queue.commandBuffer().unwrap();
    let enc = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
    let dummy = device
        .newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared)
        .unwrap();
    unsafe {
        enc.setFragmentBuffer_offset_atIndex(Some(&dummy), 0, 2);
        enc.setFragmentBuffer_offset_atIndex(Some(&dummy), 0, 3);
    }
    enc.setRenderPipelineState(&write_pipeline);
    enc.setDepthStencilState(Some(&write));
    enc.setStencilReferenceValue(9);
    unsafe {
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.setRenderPipelineState(&check_pipeline);
    enc.setDepthStencilState(Some(&check));
    enc.setStencilReferenceValue(37);
    unsafe {
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.endEncoding();
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    let mut pixels = [0u32; 16];
    unsafe {
        color.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            std::ptr::NonNull::new(pixels.as_mut_ptr().cast()).unwrap(),
            16,
            MTLRegion {
                origin: MTLOrigin { x: 0, y: 0, z: 0 },
                size: MTLSize {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
            },
            0,
        );
    }
    assert_eq!(pixels, [0xff0000ff; 16]);
}

#[test]
fn cube_coordinates_and_scalar_bitset() {
    use rdna::asm::{Mods, Src::*};
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let cases: [([f32; 3], [f32; 4]); 8] = [
        ([4., 2., 1.], [0., -1., -2., 8.]),
        ([-4., 2., 1.], [1., 1., -2., -8.]),
        ([1., 4., 2.], [2., 1., 2., 8.]),
        ([1., -4., 2.], [3., 1., -2., -8.]),
        ([1., 2., 4.], [4., 1., -2., 8.]),
        ([1., 2., -4.], [5., -1., -2., -8.]),
        ([4., 4., 4.], [4., 4., -4., 8.]),
        ([4., 4., 1.], [2., 4., 1., 8.]),
    ];
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(4), 0);
    a.mubuf("buffer_load_dwordx4", 2, 1, 0, I(0), 0, true, false);
    for (k, op) in [
        "v_cubeid_f32",
        "v_cubesc_f32",
        "v_cubetc_f32",
        "v_cubema_f32",
    ]
    .into_iter()
    .enumerate()
    {
        a.vop3(op, 8 + k as u16, &[V(2), V(3), V(4)], Mods::default());
    }
    a.sop1("s_mov_b32", 9, L(0x80000003));
    a.sop1("s_bitset0_b32", 9, I(33));
    a.sop1("s_bitset1_b32", 9, I(34));
    a.vop1("v_mov_b32", 12, S(9));
    a.vop2("v_lshlrev_b32", 1, I(5), 0);
    a.mubuf("buffer_store_dwordx4", 8, 1, 4, I(0), 0, true, false);
    a.mubuf("buffer_store_dword", 12, 1, 4, I(0), 16, true, false);
    a.end();
    let input = cases
        .iter()
        .cycle()
        .take(32)
        .flat_map(|(v, _)| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits(), 0])
        .collect();
    let expect = cases
        .iter()
        .cycle()
        .take(32)
        .flat_map(|(_, v)| {
            [
                v[0].to_bits(),
                v[1].to_bits(),
                v[2].to_bits(),
                v[3].to_bits(),
                0x80000005,
                UNWRITTEN,
                UNWRITTEN,
                UNWRITTEN,
            ]
        })
        .collect();
    let case = Case {
        name: "cube coordinates and scalar bitset".into(),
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
fn paired_lds_and_buffer_atomics() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(4), 0);
    for (k, val) in [11, 22, 33, 44].into_iter().enumerate() {
        a.vop1("v_mov_b32", 2 + k as u16, I(val));
    }
    a.ds("ds_write2st64_b64", 0, 1, 2, 4, 0x0100);
    a.ds("ds_read2st64_b64", 8, 1, 0, 0, 0x0100);
    a.ds("ds_write2_b64", 0, 1, 4, 2, 0x0100);
    a.ds("ds_read2_b64", 12, 1, 0, 0, 0x0100);
    a.ds("ds_write2st64_b32", 0, 1, 2, 3, 0x0200);
    a.ds("ds_read2st64_b32", 16, 1, 0, 0, 0x0200);
    a.ds("ds_write2_b32", 0, 1, 4, 5, 0x0100);
    a.ds("ds_add_u32", 0, 1, 2, 0, 0);
    a.ds("ds_read2_b32", 18, 1, 0, 0, 0x0100);
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_load_ushort", 20, 1, 0, I(0), 2, true, false);
    for (dst, op, value) in [
        (21, "v_ceil_f32", -2.75f32),
        (22, "v_rsq_f32", 4.),
        (23, "v_cvt_f16_f32", 1.5),
    ] {
        a.vop1("v_mov_b32", 2, L(value.to_bits()));
        a.vop1(op, dst, Code(249));
        a.raw(&[2 | (6 << 8) | (6 << 16)]);
    }
    a.vop2("v_lshlrev_b32", 1, I(6), 0);
    for k in 0..4 {
        a.mubuf(
            "buffer_store_dwordx4",
            8 + 4 * k,
            1,
            4,
            I(0),
            16 * k,
            true,
            false,
        );
    }
    // Separate output word for atomics, one per lane. Return the old value.
    a.vop1("v_mov_b32", 2, I(8));
    a.mubuf("buffer_atomic_or", 2, 1, 4, I(0), 0, true, false);
    a.glc();
    a.vop1("v_mov_b32", 3, I(20));
    a.mubuf("buffer_atomic_umax", 3, 1, 4, I(0), 0, true, false);
    a.glc();
    a.vop1("v_mov_b32", 4, I(3));
    a.mubuf("buffer_atomic_sub", 4, 1, 4, I(0), 0, true, false);
    a.glc();
    a.mubuf("buffer_store_dwordx3", 2, 1, 4, I(0), 4, true, false);
    // Verify the non-returning form leaves the source register intact.
    a.vop1("v_mov_b32", 5, I(18));
    a.mubuf("buffer_atomic_sub", 5, 1, 4, I(0), 0, true, false);
    a.mubuf("buffer_store_dword", 5, 1, 4, I(0), 16, true, false);
    a.end();
    let expect = [
        u32::MAX,
        11,
        11,
        20,
        18,
        44,
        11,
        22,
        11,
        22,
        44,
        44,
        0xabcd,
        (-2.0f32).to_bits(),
        0.5f32.to_bits(),
        0x3e00,
    ];
    let case = Case {
        name: "paired LDS and buffer atomics".into(),
        wave64: false,
        waves: 1,
        lds: 2048,
        code: a.words(),
        input: vec![0xabcd1234; 32],
        expect: expect.repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn program_counter_address() {
    use rdna::asm::Src::*;
    let Some(dev) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.sop1("s_getpc_b64", 8, I(0));
    a.vop1("v_mov_b32", 2, S(8));
    a.vop1("v_mov_b32", 3, S(9));
    a.vop2("v_lshlrev_b32", 1, I(3), 0);
    a.mubuf("buffer_store_dwordx2", 2, 1, 4, I(0), 0, true, false);
    a.end();
    let expected = INPUT_BASE + 4;
    let case = Case {
        name: "program counter address".into(),
        wave64: false,
        waves: 1,
        lds: 0,
        code: a.words(),
        input: vec![],
        expect: [expected as u32, (expected >> 32) as u32].repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&dev, &case, &msl).unwrap(), case.expect);
}

#[test]
fn lds_and_signed_pack() {
    use rdna::asm::{Mods, Src::*};
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = rdna::asm::Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.vop1("v_mov_b32", 2, L(0xff));
    a.vop1("v_mov_b32", 3, L(0x35));
    a.ds("ds_write_b32", 0, 1, 2, 0, 0);
    a.sopp("s_waitcnt", 0);
    a.ds("ds_and_b32", 0, 1, 3, 0, 0);
    a.sopp("s_waitcnt_depctr", 0);
    a.ds("ds_read_b32", 4, 1, 0, 0, 0);
    a.sopp("s_waitcnt", 0);
    a.vop1("v_mov_b32", 2, L((-40000i32) as u32));
    a.vop1("v_mov_b32", 3, L(50000));
    a.vop3("v_cvt_pk_i16_i32", 5, &[V(2), V(3)], Mods::default());
    a.vop1("v_mov_b32", 6, L(0xaabbccdd));
    a.vop1("v_mov_b32", 7, L(0x11223344));
    a.sop1("s_mov_b32", 8, I(2));
    a.vop2("v_mul_u32_u24", 6, Code(249), 8);
    a.raw(&[7 | (2 << 8) | (2 << 11) | (1 << 16) | (6 << 24) | (1 << 31)]);
    a.vop1("v_mov_b32", 7, I(0));
    a.vop2("v_lshlrev_b32", 1, I(4), 0);
    a.mubuf("buffer_store_dwordx4", 4, 1, 4, I(0), 0, true, false);
    a.end();
    let case = Case {
        name: "LDS AND and signed saturated pack".into(),
        wave64: false,
        waves: 1,
        lds: 128,
        code: a.words(),
        input: vec![],
        expect: [0x35, 0x7fff8000, 0xaa66ccdd, 0].repeat(32),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert_eq!(run(&device, &case, &msl).unwrap(), case.expect);
}

#[test]
fn wave_or_reduction_matches_both_simd_halves() {
    use rdna::asm::{Asm, Mods, Src::*};
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let mut a = Asm::new();
    // Each row contributes a distinct bit. EXEC excludes the last row.
    a.vop2("v_lshrrev_b32", 1, I(4), 0);
    a.vop1("v_mov_b32", 2, I(1));
    a.vop2("v_lshlrev_b32", 1, V(1), 2);
    a.sop1("s_mov_b32", 127, L(0xffff));
    a.sop1("s_orn2_saveexec_b64", 20, S(126));
    a.vop3("v_cndmask_b32", 1, &[I(0), V(1), S(20)], Mods::default());
    for shift in [1, 2, 4, 8] {
        let mut row = Asm::new();
        row.vop2("v_or_b32", 1, V(1), 1);
        let word = (row.words()[0] & !511) | 250;
        a.raw(&[word, 0xff01_1001 | (shift << 8)]);
    }
    a.vop3("v_permlanex16_b32", 2, &[V(1), I(-1), I(-1)], Mods::default());
    a.vop2("v_or_b32", 1, V(2), 1);
    a.sop1("s_mov_b64", 126, S(20));
    a.vop3("v_readlane_b32", 16, &[V(1), I(31)], Mods::default());
    a.vop3("v_readlane_b32", 17, &[V(1), I(63)], Mods::default());
    a.sop2("s_or_b32", 18, S(16), S(17));
    a.vop1("v_mov_b32", 2, S(18));
    a.vop2("v_lshlrev_b32", 3, I(2), 0);
    a.mubuf("buffer_store_dword", 2, 3, 4, I(0), 0, true, false);
    a.end();

    let case = Case {
        name: "wave OR across two SIMD groups".into(),
        wave64: true, waves: 1, lds: 0, code: a.words(), input: vec![],
        expect: (0..64).map(|i| if i < 48 { 7 } else { UNWRITTEN }).collect(),
        slots: vec![],
    };
    let msl = shader_msl::translate_dispatch(&case.code, &launch(&case)).unwrap();
    assert!(msl.source.contains("wave_reduction_"));
    let got = run(&device, &case, &msl).unwrap();
    assert_eq!(got, case.expect);
}
