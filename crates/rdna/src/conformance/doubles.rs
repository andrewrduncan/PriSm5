//! f64 instructions, exact to the bit (GPU only: the interpreter has no doubles). On a device
//! without doubles they run in integers (`translate::softf64`), and this shows its compiler
//! keeps those steps; the steps themselves are tested against the CPU there.

use super::{Case, Slot};
use crate::asm::{Asm, Mods, Src::*};

type Model = fn(f64, f64, f64) -> u64;

/// (instruction, sources; 0 for a VOP1, result dwords, model). A 32-bit source is the low dword.
const OPS: [(&str, usize, usize, Model); 13] = [
    ("v_add_f64", 2, 2, |a, b, _| (a + b).to_bits()),
    ("v_mul_f64", 2, 2, |a, b, _| (a * b).to_bits()),
    ("v_fma_f64", 3, 2, |a, b, c| a.mul_add(b, c).to_bits()),
    ("v_min_f64", 2, 2, |a, b, _| if a < b { a.to_bits() } else { b.to_bits() }),
    ("v_max_f64", 2, 2, |a, b, _| if a > b { a.to_bits() } else { b.to_bits() }),
    ("v_trunc_f64", 0, 2, |a, _, _| a.trunc().to_bits()),
    ("v_cvt_f64_f32", 0, 2, |a, _, _| (low_f32(a) as f64).to_bits()),
    ("v_cvt_f64_i32", 0, 2, |a, _, _| (a.to_bits() as i32 as f64).to_bits()),
    ("v_cvt_f64_u32", 0, 2, |a, _, _| (a.to_bits() as u32 as f64).to_bits()),
    ("v_cvt_i32_f64", 0, 1, |a, _, _| a as i32 as u32 as u64),
    ("v_cvt_u32_f64", 0, 1, |a, _, _| a as u32 as u64),
    ("v_cvt_f32_f64", 0, 1, |a, _, _| (a as f32).to_bits() as u64),
    ("v_rcp_f64", 0, 2, |a, _, _| (1.0 / a).to_bits()),
];

fn low_f32(a: f64) -> f32 {
    f32::from_bits(a.to_bits() as u32)
}

/// `rcp`: the reciprocal too, exact only where it is made of integers.
pub fn case(rcp: bool) -> Case {
    const LANES: usize = 64;
    const ROUNDS: usize = 4;
    // Values of ordinary size (nothing here overflows an f32, is subnormal as one, or is a NaN),
    // the low dword an f32 of ordinary size too; near and far exponents, both signs.
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    let mut value = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let e = 1023 - 40 + (s >> 40) % 80;
        let low = (100 + s % 50) << 23 | (s >> 20) & 0x7F_FFFF | (s >> 5) & 1 << 31;
        f64::from_bits(s & (1 << 63) | e << 52 | (s >> 8 & 0xF_FFFF) << 32 | low)
    };
    let mut args: Vec<[f64; 3]> = (0..LANES * ROUNDS).map(|_| [value(), value(), value()]).collect();
    for (i, v) in args.iter_mut().enumerate() {
        match i % 8 {
            // (Cancellation: next to the opposite of the first, and of the product.)
            0 => v[1] = -f64::from_bits(v[0].to_bits() + i as u64 / 8),
            1 => v[2] = -(v[0] * v[1]),
            _ => {}
        }
    }
    let input = (0..ROUNDS).flat_map(|r| (0..6).map(move |k| (r, k))).flat_map(|(r, k)| args[r * LANES..][..LANES].iter().map(move |v| (v[k / 2].to_bits() >> (32 * (k % 2))) as u32).collect::<Vec<_>>()).collect();
    let mut a = Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    let (mut slots, mut expect) = (Vec::new(), Vec::new());
    for r in 0..ROUNDS {
        for k in 0..6 {
            a.sop1("s_mov_b32", 20, L(((r * 6 + k) * LANES * 4) as u32));
            a.mubuf("buffer_load_dword", 10 + k as u16, 1, 0, S(20), 0, true, false);
        }
        a.sopp("s_waitcnt", 0);
        for (name, n, dwords, model) in &OPS[..OPS.len() - !rcp as usize] {
            match n {
                0 => a.vop1(name, 4, V(10)),
                n => a.vop3(name, 4, &[V(10), V(12), V(14)][..*n], Mods::default()),
            }
            for d in 0..*dwords {
                a.sop1("s_mov_b32", 21, L((slots.len() * LANES * 4) as u32));
                a.mubuf("buffer_store_dword", 4 + d as u16, 1, 4, S(21), 0, true, false);
                slots.push(Slot { name: format!("{name} dword {d} round {r}"), int: true, ..Default::default() });
                expect.extend(args[r * LANES..][..LANES].iter().map(|v| (model(v[0], v[1], v[2]) >> (32 * d)) as u32));
            }
        }
    }
    a.end();
    Case { name: "valu f64".into(), wave64: true, waves: 1, lds: 0, code: a.words(), input, expect, slots }
}
