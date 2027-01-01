//! Bounded, unfused primitive assembly with a neighbour-dependent null primitive.
use super::*;

fn triangle_program() -> Vec<u32> {
    let mut a = Asm::new();
    vertex_part(&mut a);
    triangle_exports(&mut a);
    a.words()
}

fn triangle_exports(a: &mut Asm) {
    let m = Mods::default();
    a.sop1("s_mov_b64", EXEC, I(-1));
    a.sopp("s_barrier", 0);
    lane(a, 11);
    // GS_ALLOC_REQ: as many vertices and primitives as came in.
    a.sop2("s_bfe_u32", 22, S(2), L(9 << 16 | 12));
    a.sop2("s_bfe_u32", 23, S(2), L(9 << 16 | 22));
    a.sop2("s_lshl_b32", 23, S(23), I(12));
    a.sop2("s_or_b32", M0, S(22), S(23));
    a.sopp("s_sendmsg", 9);
    // Primitives: the vertices v0 and v1 name (offsets of 4 per vertex).
    exec_below(a, 8);
    a.vop3("v_bfe_u32", 12, &[V(0), I(2), I(14)], m);
    a.vop2("v_lshrrev_b32", 13, I(18), 0);
    a.vop2("v_lshlrev_b32", 13, I(10), 13);
    a.vop2("v_lshrrev_b32", 14, I(2), 1);
    a.vop2("v_lshlrev_b32", 14, I(20), 14);
    a.vop3("v_or3_b32", 12, &[V(12), V(13), V(14)], m);
    // Read the SECOND corner, written by a different lane, to decide the null bit.
    a.vop2("v_lshrrev_b32", 8, I(16), 0);
    a.ds("ds_read_b32", 8, 8, 0, 0, 0);
    a.sopp("s_waitcnt", 0);
    a.vop2("v_and_b32", 8, I(2), 8);
    a.vop2("v_lshlrev_b32", 8, I(30), 8);
    a.vop2("v_or_b32", 12, V(8), 12);
    exp(a, 20, 1, true, [12, 0, 0, 0]);
    // Vertices: corner v17 of primitive v15.
    exec_below(a, 0);
    a.vop2("v_mul_u32_u24", 15, L(0x5556), 11);
    a.vop2("v_lshrrev_b32", 15, I(16), 15);
    a.vop2("v_mul_u32_u24", 16, I(3), 15);
    a.vop2("v_sub_u32", 17, V(11), 16);
    a.vop2("v_lshlrev_b32", 16, I(2), 16);
    for k in 0..3 {
        a.ds("ds_read_b32", 20 + k, 16, 0, 0, 4 * k);
    }
    a.sopp("s_waitcnt", 0);
    a.vop3("v_bfe_u32", 23, &[V(20), I(0), I(3)], m);
    a.vop1("v_mov_b32", 26, L(3.0f32.to_bits()));
    a.vop1("v_mov_b32", 27, I(0));
    a.vop1("v_mov_b32", 28, ONE_F);
    for (corner, v) in [(1, 24), (2, 25)] {
        a.vopc("v_cmp_eq_u32", I(corner), 17);
        a.vop2("v_cndmask_b32", v, MINUS_ONE_F, 26);
    }
    exp(a, 12, 0xF, false, [24, 25, 27, 28]);
    exp(a, 13, 0x4, true, [27, 27, 23, 27]);
    exp(a, 32, 0xF, false, [20, 21, 22, 20]);
    a.end();
}


#[test]
#[ignore = "requires the Vulkan card and DS_NGG_TRIS; run alone under the EVO turn"]
fn unfused_triangle_neighbours_and_culling() {
    unsafe { for (k, v) in [("DS_GPU", "1"), ("DS_FE2", "1"), ("DS_TRACK", "1"), ("DS_GPU_CHECKPOINTS", "1")] { std::env::set_var(k, v); } }
    mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    assert!(super::super::tune::set("par", 0));
    let code = triangle_program();
    let decoded = rdna::decode_program(&code).unwrap();
    assert!(rdna::translate::mesh::culls_primitives(&decoded));
    NGG_TEST_SOURCE.with(|p| *p.borrow_mut() = Some(code));
    let mut bad = 0;
    // Unfused vertices need not select a render-target layer. Keep the first vertex in
    // layer zero; one primitive per draw isolates neighbour communication and null export.
    let inputs = [
        Case { name: "unfused direct", prim: 4, vertices: Vertices::Count(3), pix: Pix::Store },
        Case { name: "unfused 16-bit kept", prim: 4, vertices: Vertices::Indexed(vec![0, 1000, 500], 2), pix: Pix::Store },
        Case { name: "unfused 16-bit culled", prim: 4, vertices: Vertices::Indexed(vec![0, 1002, 500], 2), pix: Pix::Store },
        Case { name: "unfused 32-bit kept", prim: 4, vertices: Vertices::Indexed(vec![0x20000, 0x203E8, 0x201F4], 4), pix: Pix::Store },
        Case { name: "unfused 32-bit culled", prim: 4, vertices: Vertices::Indexed(vec![0x20000, 0x203EA, 0x201F4], 4), pix: Pix::Store },
    ];
    let mut coverage = [0; 2];
    for case in inputs {
        let mut want = vec![UNWRITTEN; LAYERS * SIDE * SIDE * 4];
        let mut kept = 0;
        for t in primitives(&case) {
            if t[1] & 2 != 0 { continue; }
            kept += 1;
            let layer = (t[0] & 7) as usize;
            for px in want[layer * SIDE * SIDE * 4..][..SIDE * SIDE * 4].chunks_exact_mut(4) {
                px.copy_from_slice(&[t[0], t[1], t[2], layer as u32]);
            }
        }
        coverage[(kept != 0) as usize] += 1;
        let got = run(&case).unwrap();
        let diff = differences(&want, &got);
        eprintln!("NGG_TRIANGLE {} kept={kept} bytes={} differences={diff:?}", case.name, got.len()*4);
        bad += !diff.is_empty() as usize;
    }
    NGG_TEST_SOURCE.with(|p| *p.borrow_mut() = None);
    assert_eq!(coverage, [2, 3], "both neighbour-based null and surviving primitives");
    assert_eq!(bad, 0, "neighbour-dependent culling and all three corner values");
}
