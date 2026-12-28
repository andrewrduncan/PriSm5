//! Generate original, bounded translator fixtures for .bench/ROUND2.md.
use rdna::asm::{Asm, Mods, Src::*};
use rdna::translate::Spec;
use std::path::Path;

fn save(root: &Path, name: &str, a: Asm, spec: Spec) {
    let code = rdna::decode_program(&a.words()).unwrap();
    assert!(code.iter().all(|i| i.name().is_some()), "unknown fixture opcode");
    assert_eq!(Spec::from_words(&spec.to_words()).as_ref(), Some(&spec));
    std::fs::write(root.join(format!("{name}.bin")), a.words().iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    std::fs::write(root.join(format!("{name}.spec")), spec.to_words()).unwrap();
    std::fs::write(root.join(format!("{name}.rdna")), code.iter().map(|i| format!("{:04x}: {}\n", i.pc, i.name().unwrap())).collect::<String>()).unwrap();
}

fn main() {
    let root = Path::new(".bench/round2/fixtures");
    std::fs::create_dir_all(root).unwrap();
    let mut spec = Spec::compute([64, 1, 1]);
    spec.tr_set = rdna::translate::tr_set::GIVEN;
    let mut a = Asm::new();
    a.vop1("v_mov_b32", 0, S(0));
    a.vop1("v_mov_b32", 1, S(1));
    a.raw(&[0xdc388010, 0x047d0000]); // global_load_dwordx4 v[4:7], v[0:1], off offset:16
    a.raw(&[0xdc788010, 0x007d0400]); // global_store_dwordx4 v[0:1], v[4:7], off offset:16
    a.end();
    save(root, "guest", a, spec.clone());

    let mut a = Asm::new();
    // Original ray instruction fixture: inputs in user SGPRs/VGPRs, output consumed by a store.
    for k in 0..12 { a.vop1("v_mov_b32", 10 + k, S(k)); }
    for k in 0..4 { a.sop1("s_mov_b32", 20 + k, S(k)); }
    a.raw(&[0x3c << 26 | (0xe7 & 0x7f) << 18 | 1 << 12 | 0xf << 8 | 1, 5 << 16 | 30 << 8 | 10]);
    a.raw(&[0xdc788000, 0x007d1e00]);
    a.end();
    let mut ray_spec = spec.clone();
    ray_spec.user_sgprs = 12;
    save(root, "ray", a, ray_spec);

    let mut a = Asm::new();
    a.vop1("v_mov_b32", 4, S(0));
    a.vop1("v_mov_b32", 5, S(1));
    for k in 0..8 {
        a.vop3("v_mul_f32", 4, &[V(4), V(5)], Mods { clamp: true, ..Mods::default() });
        a.vop3("v_add_f32", 5, &[V(4), V(5)], Mods::default());
        a.vopc("v_cmp_lt_f32", V(4), 5);
        a.vop2("v_cndmask_b32", 6, V(4), 5);
        a.vop3("v_mad_f32", 4, &[V(4), V(5), V(6)], Mods::default());
        a.vop3("v_min_f32", 5, &[V(4), V(5)], Mods::default());
        a.vop3("v_fma_f32", 6, &[V(4), V(5), V(6)], Mods::default());
        a.vop2("v_xor_b32", 7, I(k), 6);
    }
    a.raw(&[0xdc788000, 0x007d0400]);
    a.end();
    let mut unguarded = Asm::new();
    unguarded.raw(&a.words());
    let mut unguarded_spec = spec.clone();
    unguarded_spec.lane_guards = false;
    save(root, "patterns-unguarded", unguarded, unguarded_spec);
    let mut known = Asm::new();
    known.raw(&a.words());
    let mut known_spec = spec.clone();
    known_spec.known_active = true;
    save(root, "patterns-known", known, known_spec);
    save(root, "patterns", a, spec.clone());

    let mut a = Asm::new();
    a.sop1("s_mov_b32", 8, I(8));
    let loop_word = a.words().len();
    a.vop3("v_writelane_b32", 4, &[S(0), S(1), V(4)], Mods::default());
    a.vop3("v_readlane_b32", 6, &[V(4), S(1)], Mods::default());
    a.vop2("v_add_u32", 5, S(6), 5);
    a.sop2("s_sub_u32", 8, S(8), I(1));
    a.sopc("s_cmp_lg_u32", S(8), I(0));
    let branch_word = a.words().len();
    a.sopp("s_cbranch_scc1", (loop_word as i32 - branch_word as i32 - 1) as u16);
    a.raw(&[0xdc708000, 0x007d0500]);
    a.end();
    save(root, "lanestack", a, spec);
}
