use super::*;
use rspirv::{dr::Operand, spirv::ExecutionMode};

fn local_size(words: &[u32]) -> Vec<u32> {
    rspirv::dr::load_words(words).unwrap().execution_modes.iter()
        .find(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::LocalSize))).unwrap()
        .operands.iter().skip(2).map(|o| o.unwrap_literal_bit32()).collect()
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
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
            spec.tr_set = tr_set::GIVEN;
            assert!(whole_wave_workgroup(&spec, &code));
            for votes in [false, true] {
                let out = translate_forms(&code, &plan, &spec, votes).unwrap();
                super::tests::spirv_val(&out.spirv).unwrap();
                assert_eq!(local_size(&out.spirv), [case.threads(), 1, 1], "{} native64={native64} votes={votes}", case.name);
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
    let hash = |s: &Spec| { let mut h = std::collections::hash_map::DefaultHasher::new(); s.hash(&mut h); h.finish() };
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
            (crate::decode_program(&[0x7e02_0281, 0xbf81_0000]).unwrap(), shape),
            (crate::decode_program(&case.code).unwrap(), [case.threads(), 1, 1]),
        ] {
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = Spec::compute(shape);
            spec.wave64 = case.wave64;
            spec.user_sgprs = 8;
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; plan.resources.len()];
            spec.tr_set = tr_set::GIVEN;
            let before = translate(&code, &plan, &spec).unwrap().spirv;
            spec.tr_set |= tr_set::NO_WHOLE_WAVES;
            assert_eq!(translate(&code, &plan, &spec).unwrap().spirv, before);
        }
    }
}
