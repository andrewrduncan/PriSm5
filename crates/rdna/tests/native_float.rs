//! Translation for a device whose float instructions are the console's own (`set_native_float`).
//! A file, so a process, of its own: the switches are the process's.

use rdna::translate::{self, Spec};
use rspirv::{dr::Operand, spirv::Op};

/// The median of three halves is AMD's instruction and that of three f32 is not: as pairs of min
/// and max the first made walls flicker, and the instruction for the second turned races black
/// (a UE5 title, 2026-12-17).
#[test]
fn only_the_median_of_halves_is_amds_instruction() {
    translate::set_native_f16(true);
    translate::set_native_float(true);
    let amds = |words: &[u32]| {
        let code = rdna::decode_program(words).unwrap();
        let plan = rdna::analysis::analyze(&code, 0, 0);
        let out = translate::translate(&code, &plan, &Spec::compute([64, 1, 1])).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).unwrap();
        let set = m.ext_inst_imports.iter().find(|i| matches!(&i.operands[0], Operand::LiteralString(s) if s == "SPV_AMD_shader_trinary_minmax")).map(|i| i.result_id.unwrap());
        let used = m.all_inst_iter().filter(|i| i.class.opcode == Op::ExtInst && set.is_some_and(|s| i.operands[0] == Operand::IdRef(s))).count();
        (used, m.extensions.iter().any(|i| matches!(&i.operands[0], Operand::LiteralString(s) if s == "SPV_AMD_shader_trinary_minmax")))
    };
    // v_med3_f16 v6, v0, v1, v2 ; s_endpgm
    assert_eq!(amds(&[0xD757_0006, 0x040A_0300, 0xBF81_0000]), (1, true));
    // v_med3_f32 v6, v0, v1, v2 ; v_min3_f32 ; v_max3_f32 ; s_endpgm
    assert_eq!(amds(&[0xD557_0006, 0x040A_0300, 0xD551_0007, 0x040A_0300, 0xD554_0008, 0x040A_0300, 0xBF81_0000]), (0, false));
}
