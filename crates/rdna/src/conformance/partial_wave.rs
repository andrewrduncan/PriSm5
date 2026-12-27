//! Spare hardware lanes exist outside initial EXEC and can be enabled by scalar instructions.
use super::{Case, UNWRITTEN};
use crate::asm::{Asm, Mods, Src::*};

pub(super) fn cases() -> Vec<(Case, [u32; 3])> {
    let mut cases = Vec::new();
    for (wave64, shape) in [
        (false, [5, 3, 1]),
        (true, [5, 3, 1]),
        (true, [7, 5, 1]),
        (false, [5, 7, 1]),
        (true, [3, 3, 5]),
        (true, [17, 5, 1]),
    ] {
        for barrier in [false, true] {
            let wave = if wave64 { 64 } else { 32 };
            let threads = shape.iter().product::<u32>();
            let physical = threads.next_multiple_of(wave);
            let mut a = Asm::new();
            let index = |a: &mut Asm| {
                a.vop1("v_mov_b32", 9, L(shape[0] * shape[1]));
                a.vop3("v_mul_lo_u32", 8, &[V(2), V(9)], Mods::default());
                a.vop1("v_mov_b32", 9, L(shape[0]));
                a.vop3("v_mul_lo_u32", 9, &[V(1), V(9)], Mods::default());
                a.vop2("v_add_u32", 8, V(8), 9);
                a.vop2("v_add_u32", 8, V(0), 8);
                a.vop2("v_lshlrev_b32", 9, I(2), 8);
            };
            index(&mut a);
            a.vop1("v_mov_b32", 3, I(1));
            a.mubuf("buffer_store_dword", 3, 9, 4, I(0), 0, true, false);
            let width = if wave64 { "b64" } else { "b32" };
            a.sop1(&format!("s_mov_{width}"), 20, S(crate::OP_EXEC_LO));
            a.sop1(
                &format!("s_orn2_saveexec_{width}"),
                22,
                S(crate::OP_EXEC_LO),
            );
            index(&mut a);
            a.vop3("v_mbcnt_lo_u32_b32", 10, &[I(-1), I(0)], Mods::default());
            if wave64 {
                a.vop3("v_mbcnt_hi_u32_b32", 10, &[I(-1), V(10)], Mods::default());
            }
            a.vop1("v_cvt_f32_u32", 3, V(10));
            a.vop2("v_sub_f32", 3, L(200.0f32.to_bits()), 3);
            if barrier {
                // Guest LDS retains its 512-byte capacity; every host invocation reaches the barrier.
                a.ds("ds_write_b32", 0, 9, 3, 0, 0);
                a.sopp("s_barrier", 0);
                a.ds("ds_read_b32", 3, 9, 0, 0, 0);
                a.sopp("s_waitcnt", 0);
            }
            a.vop1("v_mov_b32", 4, L(f32::INFINITY.to_bits()));
            // Plain scalar reads prevent a reduction-specific fixture from hiding absent lanes.
            for lane in 0..wave {
                a.vop3(
                    "v_readlane_b32",
                    12,
                    &[V(3), I(lane as i32)],
                    Mods::default(),
                );
                a.vop2("v_min_f32", 4, S(12), 4);
            }
            a.vop3(
                "v_readlane_b32",
                12,
                &[V(10), I((wave - 1) as i32)],
                Mods::default(),
            );
            a.vop1("v_mov_b32", 5, S(12));
            a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, S(20));
            a.mubuf(
                "buffer_store_dword",
                4,
                9,
                4,
                I(0),
                (4 * physical) as u16,
                true,
                false,
            );
            a.mubuf(
                "buffer_store_dword",
                5,
                9,
                4,
                I(0),
                (8 * physical) as u16,
                true,
                false,
            );
            a.end();
            let mut expect = vec![UNWRITTEN; (3 * physical) as usize];
            for t in 0..threads as usize {
                expect[t] = 1;
                expect[physical as usize + t] = (200.0 - (wave - 1) as f32).to_bits();
                expect[2 * physical as usize + t] = wave - 1;
            }
            cases.push((Case { name: format!("partial wave{wave} {shape:?}: initial mask, spare lane and float minimum, barrier={barrier}"), wave64, waves: physical / wave, lds: if barrier { 512 } else { 0 }, code: a.words(), input: vec![0], expect, slots: vec![] }, shape));
        }
    }
    for wave64 in [false, true] {
        let wave = if wave64 { 64 } else { 32 };
        let width = if wave64 { "b64" } else { "b32" };
        let mut a = Asm::new();
        a.sop1(&format!("s_mov_{width}"), 20, S(crate::OP_EXEC_LO));
        a.sop1(&format!("s_and_saveexec_{width}"), 22, S(20));
        a.sop2(
            &format!("s_andn2_{width}"),
            crate::OP_EXEC_LO,
            S(crate::OP_EXEC_LO),
            I(0),
        );
        a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, S(22));
        a.vop1("v_mov_b32", 3, I(7));
        a.vop1("v_readfirstlane_b32", 12, V(3));
        a.vop1("v_mov_b32", 4, S(12));
        a.mubuf("buffer_store_dword", 4, 0, 4, I(0), 0, false, false);
        a.end();
        let mut expect = vec![UNWRITTEN; wave as usize];
        expect[0] = 7;
        cases.push((
            Case {
                name: format!(
                    "partial wave{wave} subset restores and first-lane read need no padding"
                ),
                wave64,
                waves: 1,
                lds: 0,
                code: a.words(),
                input: vec![0],
                expect,
                slots: vec![],
            },
            [1, 1, 1],
        ));
    }
    cases
}

/// A used, input-dependent lane chain for timing physical group shapes. The unpadded form
/// is a deliberately incorrect fault control when the last lane is absent, not a speed winner.
pub(super) fn race_case(wave64: bool, shape: [u32; 3]) -> Case {
    let shape = shape.map(|n| n.max(1));
    let wave = if wave64 { 64 } else { 32 };
    let threads = shape.iter().product::<u32>();
    let physical = threads.next_multiple_of(wave);
    let width = if wave64 { "b64" } else { "b32" };
    let mut a = Asm::new();
    a.sop1(&format!("s_mov_{width}"), 20, S(crate::OP_EXEC_LO));
    a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, I(-1));
    a.mubuf("buffer_load_dword", 3, 0, 0, I(0), 0, false, false);
    a.sopp("s_waitcnt", 0);
    a.vop3("v_mbcnt_lo_u32_b32", 10, &[I(-1), I(0)], Mods::default());
    if wave64 {
        a.vop3("v_mbcnt_hi_u32_b32", 10, &[I(-1), V(10)], Mods::default());
    }
    a.vop1("v_mov_b32", 11, L(0x45d9_f3b));
    for _ in 0..64 {
        a.vop2("v_lshrrev_b32", 4, I(13), 3);
        a.vop2("v_xor_b32", 3, V(4), 3);
        a.vop3("v_mul_lo_u32", 3, &[V(3), V(11)], Mods::default());
        a.vop2("v_add_u32", 3, V(10), 3);
    }
    a.vop3(
        "v_readlane_b32",
        12,
        &[V(3), I((wave - 1) as i32)],
        Mods::default(),
    );
    a.vop1("v_mov_b32", 4, S(12));
    a.vop1("v_mov_b32", 9, L(shape[0] * shape[1]));
    a.vop3("v_mul_lo_u32", 8, &[V(2), V(9)], Mods::default());
    a.vop1("v_mov_b32", 9, L(shape[0]));
    a.vop3("v_mul_lo_u32", 9, &[V(1), V(9)], Mods::default());
    a.vop2("v_add_u32", 8, V(8), 9);
    a.vop2("v_add_u32", 8, V(0), 8);
    a.vop2("v_lshlrev_b32", 9, I(2), 8);
    a.sop1(&format!("s_mov_{width}"), crate::OP_EXEC_LO, S(20));
    a.mubuf("buffer_store_dword", 4, 9, 4, I(0), 0, true, false);
    a.sop1("s_mov_b32", 16, L(4 * physical));
    a.mubuf("buffer_store_dword", 3, 9, 4, S(16), 0, true, false);
    a.end();
    let seed: u32 = 0x1234_abcd;
    let mut x = seed;
    for _ in 0..64 {
        x = (x ^ (x >> 13))
            .wrapping_mul(0x45d9_f3b)
            .wrapping_add(wave - 1);
    }
    let mut expect = vec![UNWRITTEN; 2 * physical as usize];
    expect[..threads as usize].fill(x);
    for thread in 0..threads {
        let mut own = seed;
        for _ in 0..64 {
            own = (own ^ (own >> 13))
                .wrapping_mul(0x45d9_f3b)
                .wrapping_add(thread % wave);
        }
        expect[physical as usize + thread as usize] = own;
    }
    Case {
        name: format!("partial-wave timing wave{wave} {shape:?}"),
        wave64,
        waves: physical / wave,
        lds: 0,
        code: a.words(),
        input: vec![seed],
        expect,
        slots: vec![],
    }
}
