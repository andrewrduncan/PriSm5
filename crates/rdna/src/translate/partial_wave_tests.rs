use super::*;
use rspirv::{dr::Operand, spirv::ExecutionMode};

fn local_size(words: &[u32]) -> Vec<u32> {
    rspirv::dr::load_words(words)
        .unwrap()
        .execution_modes
        .iter()
        .find(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::LocalSize)))
        .unwrap()
        .operands
        .iter()
        .skip(2)
        .map(|o| o.unwrap_literal_bit32())
        .collect()
}

#[test]
fn partial_wave_shapes_round_only_the_host_group() {
    for (case, shape) in crate::conformance::partial_wave_cases() {
        let code = crate::decode_program(&case.code).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        for native64 in [false, true] {
            let mut spec = Spec::compute(shape);
            spec.wave64 = case.wave64;
            spec.wave_sg64 = native64;
            spec.cs_rsrc2 = case.rsrc2() | 2 << 11;
            spec.user_sgprs = 8;
            spec.resources = vec![
                ResSpec::Buffer {
                    format: 0,
                    dst_sel: 0
                };
                plan.resources.len()
            ];
            spec.tr_set = tr_set::GIVEN;
            let padded = whole_wave_workgroup(&spec, &code);
            for votes in [false, true] {
                let out = translate_forms(&code, &plan, &spec, votes).unwrap();
                super::tests::spirv_val(&out.spirv).unwrap();
                assert_eq!(
                    local_size(&out.spirv),
                    if padded {
                        [case.threads(), 1, 1]
                    } else {
                        shape
                    },
                    "{} native64={native64} votes={votes}",
                    case.name
                );
            }
            spec.tr_set |= tr_set::NO_WHOLE_WAVES;
            let out = translate(&code, &plan, &spec).unwrap();
            assert_eq!(local_size(&out.spirv), shape);
        }
    }
}

#[test]
fn partial_wave_switch_is_serialized_and_hashed() {
    use std::hash::{Hash, Hasher};
    let hash = |s: &Spec| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    };
    let mut spec = Spec::compute([15, 1, 1]);
    spec.tr_set = tr_set::GIVEN;
    let enabled = hash(&spec);
    spec.tr_set |= tr_set::NO_WHOLE_WAVES;
    let restored = Spec::from_words(&spec.to_words()).unwrap();
    assert_eq!(restored.tr_set, spec.tr_set);
    assert_eq!(hash(&restored), hash(&spec));
    assert_ne!(enabled, hash(&spec));
}

#[test]
fn partial_wave_policy_costs_nothing_for_other_programs() {
    for (case, shape) in crate::conformance::partial_wave_cases() {
        for (code, shape) in [
            (
                crate::decode_program(&[0x7e02_0281, 0xbf81_0000]).unwrap(),
                shape,
            ),
            (
                crate::decode_program(&case.code).unwrap(),
                [case.threads(), 1, 1],
            ),
        ] {
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = Spec::compute(shape);
            spec.wave64 = case.wave64;
            spec.user_sgprs = 8;
            spec.resources = vec![
                ResSpec::Buffer {
                    format: 0,
                    dst_sel: 0
                };
                plan.resources.len()
            ];
            spec.tr_set = tr_set::GIVEN;
            let before = translate(&code, &plan, &spec).unwrap().spirv;
            spec.tr_set |= tr_set::NO_WHOLE_WAVES;
            assert_eq!(translate(&code, &plan, &spec).unwrap().spirv, before);
        }
    }
}

#[test]
fn partial_wave_subset_proof_follows_saves_joins_and_reads() {
    use crate::asm::{Asm, Mods, Src::*};
    for wave64 in [false, true] {
        let width = if wave64 { "b64" } else { "b32" };
        let selected = |a: &Asm, threads| {
            partial_wave::needs_lanes(
                &crate::decode_program(&a.words()).unwrap(),
                wave64,
                [threads, 1, 1],
            )
        };
        let mut a = Asm::new();
        a.sop1(&format!("s_mov_{width}"), 8, S(crate::OP_EXEC_LO));
        a.sop2(
            &format!("s_and_{width}"),
            crate::OP_EXEC_LO,
            S(crate::OP_EXEC_LO),
            S(16),
        );
        a.sop2(
            &format!("s_andn2_{width}"),
            crate::OP_EXEC_LO,
            S(crate::OP_EXEC_LO),
            S(18),
        );
        a.sop2(&format!("s_or_{width}"), 10, S(8), S(crate::OP_EXEC_LO));
        a.sop2(
            &format!("s_cselect_{width}"),
            crate::OP_EXEC_LO,
            S(8),
            S(10),
        );
        a.sop1(&format!("s_and_saveexec_{width}"), 12, S(8));
        a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, S(12));
        a.vop1("v_readfirstlane_b32", 20, V(0));
        a.end();
        assert!(!selected(&a, 1), "saves/restores and first-active read");
        for wide_branch in [false, true] {
            let mut a = Asm::new();
            a.sop1(&format!("s_mov_{width}"), 8, S(crate::OP_EXEC_LO));
            a.sopp("s_cbranch_scc0", 1);
            if wide_branch {
                a.sop1(&format!("s_mov_{width}"), 8, I(-1));
            } else {
                a.sop2(&format!("s_and_{width}"), 8, S(8), S(16));
            }
            a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, S(8));
            a.end();
            assert_eq!(
                selected(&a, 15),
                wide_branch,
                "join requires both incoming masks to be subsets"
            );
        }
        for lane in [3, 31] {
            let mut a = Asm::new();
            a.vop3("v_readlane_b32", 8, &[V(0), I(lane)], Mods::default());
            a.end();
            assert_eq!(selected(&a, 8), lane >= 8);
        }
        let mut a = Asm::new();
        a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, I(-1));
        a.end();
        assert!(selected(&a, 1));
    }
}

#[test]
fn partial_wave_can_regain_known_active_after_exec_is_widened() {
    use crate::asm::{Asm, Src::*};
    let mut a = Asm::new();
    a.vop1("v_mov_b32", 1, I(3));
    a.sop1("s_mov_b64", crate::OP_EXEC_LO, I(-1));
    a.vop1("v_mov_b32", 2, I(5));
    a.end();
    let code = crate::decode_program(&a.words()).unwrap();
    for active in [
        active::known_active_partial(&code, true, true, &Appends::default()),
        active::wave_active_partial(&code, true),
    ] {
        assert!(!active.contains(&code[0].pc));
        assert!(active.contains(&code[2].pc));
    }
}

#[test]
fn partial_wave_native_plan_uses_an_exact_32_lane_driver_contract() {
    use crate::asm::{Asm, Mods, Src::*};
    let mut a = Asm::new();
    a.vop3("v_readlane_b32", 8, &[V(0), I(31)], Mods::default());
    a.end();
    let code = crate::decode_program(&a.words()).unwrap();
    let plan = crate::analysis::analyze(&code, 0, 0);
    let mut spec = Spec::compute([8, 1, 1]);
    spec.wave64 = false;
    spec.wave_sg64 = false;
    spec.tr_set = tr_set::GIVEN | tr_set::NATIVE_WAVES | tr_set::EXACT_WAVE32;
    let out = translate(&code, &plan, &spec).unwrap();
    assert!(
        out.warnings.iter().any(|w| w.contains("not in lockstep")),
        "{:?}",
        out.warnings
    );
    assert_eq!(local_size(&out.spirv), [32, 1, 1]);
}
