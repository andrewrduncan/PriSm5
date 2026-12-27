//! Per-instruction 16-bit VALU cases: f16 and 16-bit integer instructions, as VOP3 with each
//! op_sel choice (sources from the low or high halves, the result into either half), as
//! VOPC compares, and packed (VOP3P) with op_sel / op_sel_hi and negation.
//!
//! Each input dword holds two 16-bit grid values. A 16-bit result is compared in the low half
//! (the program masks or shifts it there, so whether the other half is kept or zeroed is not
//! part of these cases). The f16 rules are the titles' float mode (FLOAT_MODE 0xC0: f16
//! denormals kept; IEEE_MODE off: min / max return the other operand for a NaN), rounding to
//! nearest even; models compute in f64 and round once to f16 (exact for add, multiply and
//! the multiply-add's product).

use super::valu::{operands, rounds, LANES};
use super::{Case, Slot};
use crate::asm::{Asm, Mods, Src::*};

/// An f16's value.
pub(super) fn h2f(h: u32) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10) & 31, (h & 0x3FF) as f64);
    s * match e {
        0 => m * 2f64.powi(-24),
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + m) * 2f64.powi(e as i32 - 25),
    }
}

/// `x` rounded to the nearest f16 (ties to even), denormals kept, past the range infinity.
fn f2h(x: f64) -> u32 {
    if x.is_nan() {
        return 0x7E00;
    }
    let s = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_infinite() {
        return s | 0x7C00;
    }
    if a < 2f64.powi(-14) {
        // Denormal: units of 2^-24 (1024 of them is the smallest normal).
        return s | (a * 2f64.powi(24)).round_ties_even() as u32;
    }
    let mut e = a.log2().floor() as i32;
    if 2f64.powi(e) > a {
        e -= 1;
    } else if 2f64.powi(e + 1) <= a {
        e += 1;
    }
    let mut m = (a * 2f64.powi(10 - e)).round_ties_even() as u32;
    if m == 2048 {
        m = 1024;
        e += 1;
    }
    if e + 15 >= 31 {
        return s | 0x7C00;
    }
    s | ((e + 15) as u32) << 10 | (m - 1024)
}

fn nan(h: u32) -> bool {
    h & 0x7C00 == 0x7C00 && h & 0x3FF != 0
}

/// min / max with IEEE_MODE off: a NaN gives the other operand; -0 is below +0.
fn hmin(a: u32, b: u32) -> u32 {
    match (nan(a), nan(b)) {
        (true, _) => b,
        (_, true) => a,
        _ if h2f(a) == h2f(b) => if a & 0x8000 != 0 { a } else { b },
        _ => if h2f(a) < h2f(b) { a } else { b },
    }
}

fn hmax(a: u32, b: u32) -> u32 {
    match (nan(a), nan(b)) {
        (true, _) => b,
        (_, true) => a,
        _ if h2f(a) == h2f(b) => if a & 0x8000 != 0 { b } else { a },
        _ => if h2f(a) > h2f(b) { a } else { b },
    }
}

/// v_med3_f16: the middle value; with a NaN operand, the min3 of the three.
fn hmed3(a: u32, b: u32, c: u32) -> u32 {
    if nan(a) || nan(b) || nan(c) {
        return hmin(hmin(a, b), c);
    }
    let hi = hmax(hmax(a, b), c);
    if hi == a { hmax(b, c) } else if hi == b { hmax(a, c) } else { hmax(a, b) }
}

fn sx(h: u32) -> i32 {
    h as u16 as i16 as i32
}

/// v_ldexp_f16: a * 2^b, b the half as a signed integer; zeros, infinities and NaN unchanged
/// (a NaN quieted); one rounding to f16 (denormals kept, past the range infinity).
fn hldexp(a: u32, b: u32) -> u32 {
    let x = h2f(a);
    if x.is_nan() {
        return 0x7E00;
    }
    if x == 0.0 || x.is_infinite() {
        return a;
    }
    f2h(x * 2f64.powi(sx(b).clamp(-80, 80)))
}

/// A 16-bit operation on the selected halves.
type Model = fn(u32, u32, u32) -> u32;

/// How the instruction is encoded.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// VOP1, source and result in the low halves.
    Vop1,
    /// VOP3 with `n` sources and op_sel (bits 0-2: source halves, bit 3: the result's).
    Vop3(usize, u32),
    /// VOPC (e32, low halves): the lane's bit (0 / 1).
    Cmp,
    /// v_pack_b32_f16: two halves into a dword (op_sel picks the sources' halves).
    Pack(u32),
    /// VOP3P with `n` sources: op_sel, op_sel_hi, neg_lo, neg_hi.
    Packed(usize, u32, u32, u32, u32),
}

struct Op {
    name: &'static str,
    model: Model,
    ulp: u32,
    float: bool,
}

const fn f(name: &'static str, model: Model) -> Op {
    Op { name, model, ulp: 0, float: true }
}
const fn approx(name: &'static str, model: Model) -> Op {
    Op { name, model, ulp: 1, float: true }
}
const fn i(name: &'static str, model: Model) -> Op {
    Op { name, model, ulp: 0, float: false }
}

fn scalar_ops() -> Vec<(Op, usize)> {
    vec![
        (f("v_add_f16", |a, b, _| f2h(h2f(a) + h2f(b))), 2),
        (f("v_sub_f16", |a, b, _| f2h(h2f(a) - h2f(b))), 2),
        (f("v_mul_f16", |a, b, _| f2h(h2f(a) * h2f(b))), 2),
        (f("v_min_f16", |a, b, _| hmin(a, b)), 2),
        (f("v_max_f16", |a, b, _| hmax(a, b)), 2),
        (f("v_fma_f16", |a, b, c| f2h(h2f(a) * h2f(b) + h2f(c))), 3),
        (f("v_ldexp_f16", |a, b, _| hldexp(a, b)), 2),
        (f("v_min3_f16", |a, b, c| hmin(hmin(a, b), c)), 3),
        (f("v_max3_f16", |a, b, c| hmax(hmax(a, b), c)), 3),
        (f("v_med3_f16", hmed3), 3),
        (approx("v_rcp_f16", |a, _, _| f2h(1.0 / h2f(a))), 1),
        (approx("v_sqrt_f16", |a, _, _| f2h(h2f(a).sqrt())), 1),
        // Float to integer: truncated, saturated, a NaN is 0 (Rust's `as`).
        (i("v_cvt_u16_f16", |a, _, _| h2f(a) as u16 as u32), 1),
        (f("v_cvt_f16_u16", |a, _, _| f2h(a as f64)), 1),
        (i("v_add_u16", |a, b, _| (a + b) & 0xFFFF), 2),
        (i("v_sub_u16", |a, b, _| a.wrapping_sub(b) & 0xFFFF), 2),
        (i("v_mul_lo_u16", |a, b, _| (a * b) & 0xFFFF), 2),
        (i("v_lshlrev_b16", |a, b, _| (b << (a & 15)) & 0xFFFF), 2),
        (i("v_lshrrev_b16", |a, b, _| b >> (a & 15)), 2),
        (i("v_ashrrev_i16", |a, b, _| (sx(b) >> (a & 15)) as u32 & 0xFFFF), 2),
        (i("v_max_i16", |a, b, _| sx(a).max(sx(b)) as u32 & 0xFFFF), 2),
        (i("v_min_i16", |a, b, _| sx(a).min(sx(b)) as u32 & 0xFFFF), 2),
        (i("v_max_u16", |a, b, _| a.max(b)), 2),
        (i("v_min_u16", |a, b, _| a.min(b)), 2),
        (i("v_med3_i16", |a, b, c| { let mut v = [sx(a), sx(b), sx(c)]; v.sort(); v[1] as u32 & 0xFFFF }), 3),
        (i("v_mad_u16", |a, b, c| (a * b + c) & 0xFFFF), 3),
    ]
}

/// RDNA2 VOP1 half math and short conversions. Keep these in their own case:
/// an unrelated unsupported ternary instruction must not skip their emulation.
fn unary_ops() -> Vec<Op> {
    vec![
        f("v_cvt_f16_u16", |a, _, _| f2h(a as f64)),
        f("v_cvt_f16_i16", |a, _, _| f2h(sx(a) as f64)),
        i("v_cvt_u16_f16", |a, _, _| h2f(a) as u16 as u32),
        i("v_cvt_i16_f16", |a, _, _| h2f(a) as i16 as u16 as u32),
        approx("v_rcp_f16", |a, _, _| f2h(h2f(a).recip())),
        approx("v_sqrt_f16", |a, _, _| f2h(h2f(a).sqrt())),
        approx("v_rsq_f16", |a, _, _| f2h(h2f(a).sqrt().recip())),
        approx("v_log_f16", |a, _, _| f2h(h2f(a).log2())),
        approx("v_exp_f16", |a, _, _| f2h(h2f(a).exp2())),
        f("v_floor_f16", |a, _, _| f2h(h2f(a).floor())),
        f("v_ceil_f16", |a, _, _| f2h(h2f(a).ceil())),
        f("v_trunc_f16", |a, _, _| f2h(h2f(a).trunc())),
        f("v_rndne_f16", |a, _, _| f2h(h2f(a).round_ties_even())),
        approx("v_fract_f16", |a, _, _| f2h(h2f(a) - h2f(a).floor())),
    ]
}

fn cmp_ops() -> Vec<Op> {
    vec![
        i("v_cmp_lt_f16", |a, b, _| (!nan(a) && !nan(b) && h2f(a) < h2f(b)) as u32),
        i("v_cmp_gt_f16", |a, b, _| (!nan(a) && !nan(b) && h2f(a) > h2f(b)) as u32),
        i("v_cmp_lg_f16", |a, b, _| (!nan(a) && !nan(b) && h2f(a) != h2f(b)) as u32),
        i("v_cmp_neq_f16", |a, b, _| (nan(a) || nan(b) || h2f(a) != h2f(b)) as u32),
        i("v_cmp_lt_i16", |a, b, _| (sx(a) < sx(b)) as u32),
        i("v_cmp_ge_i16", |a, b, _| (sx(a) >= sx(b)) as u32),
        i("v_cmp_eq_u16", |a, b, _| (a == b) as u32),
        i("v_cmp_lt_u16", |a, b, _| (a < b) as u32),
    ]
}

fn packed_ops() -> Vec<(Op, usize)> {
    vec![
        (f("v_pk_add_f16", |a, b, _| f2h(h2f(a) + h2f(b))), 2),
        (f("v_pk_mul_f16", |a, b, _| f2h(h2f(a) * h2f(b))), 2),
        (f("v_pk_fma_f16", |a, b, c| f2h(h2f(a) * h2f(b) + h2f(c))), 3),
        (f("v_pk_min_f16", |a, b, _| hmin(a, b)), 2),
        (f("v_pk_max_f16", |a, b, _| hmax(a, b)), 2),
        (i("v_pk_add_u16", |a, b, _| (a + b) & 0xFFFF), 2),
        (i("v_pk_mul_lo_u16", |a, b, _| (a * b) & 0xFFFF), 2),
        (i("v_pk_max_i16", |a, b, _| sx(a).max(sx(b)) as u32 & 0xFFFF), 2),
    ]
}

/// 16-bit edge values: zeros, ones, halves, f16 range ends, infinities, NaN, denormals; as
/// integers: sign and width boundaries and shift amounts.
fn grid16() -> Vec<u32> {
    vec![
        0x0000, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x3E00, 0xC100, 0x4248, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x0001, 0x03FF,
        0x8200, 0x0400, 0x5640, 0x1419, 0x6400, 0xFFFF, 0x7FFF, 0x000F, 0x0011,
        0x07ff, 0x0800, 0x0801, 0x0803, 0x77ff, 0x7800, 0xf7ff, 0xf800,
    ]
}

/// Input dwords: a grid value in each half (the high one another of the grid's).
fn grid32() -> Vec<u32> {
    let g = grid16();
    let n = g.len();
    (0..n).map(|k| g[k] | g[(k * 7 + 3) % n] << 16).collect()
}

fn half(x: u32, hi: bool) -> u32 {
    if hi { x >> 16 } else { x & 0xFFFF }
}

/// (Integers too: compilers write -1 as a negated 0x7FFF.)
fn neg(x: u32, on: bool) -> u32 {
    if on { x ^ 0x8000 } else { x }
}

/// One output: the program for round `r`'s operands in `v`, into v5, and the model.
fn result(form: Form, o: &Op, x: [u32; 3]) -> u32 {
    let m = o.model;
    match form {
        Form::Vop1 => m(x[0] & 0xffff, 0, 0),
        Form::Vop3(_, s) => m(half(x[0], s & 1 != 0), half(x[1], s & 2 != 0), half(x[2], s & 4 != 0)),
        Form::Cmp => m(x[0] & 0xFFFF, x[1] & 0xFFFF, 0),
        Form::Pack(s) => half(x[0], s & 1 != 0) | half(x[1], s & 2 != 0) << 16,
        Form::Packed(_, s, sh, nl, nh) => {
            let pick = |k: usize, hi_res: bool| {
                let (sel, ng) = if hi_res { (sh, nh) } else { (s, nl) };
                neg(half(x[k], sel >> k & 1 != 0), ng >> k & 1 != 0)
            };
            let lo = m(pick(0, false), pick(1, false), pick(2, false));
            let hi = m(pick(0, true), pick(1, true), pick(2, true));
            lo | hi << 16
        }
    }
}

fn emit(a: &mut Asm, form: Form, o: &Op, v: [u16; 3]) {
    match form {
        Form::Vop1 => {
            a.vop1(o.name, 5, V(v[0]));
            a.vop2("v_and_b32", 5, L(0xffff), 5);
        }
        Form::Vop3(n, s) => {
            a.vop3(o.name, 5, &[V(v[0]), V(v[1]), V(v[2])][..n], Mods { opsel: s, ..Mods::default() });
            if s & 8 != 0 {
                a.vop2("v_lshrrev_b32", 5, I(16), 5);
            } else {
                a.vop2("v_and_b32", 5, L(0xFFFF), 5);
            }
        }
        Form::Cmp => {
            a.vopc(o.name, V(v[0]), v[1]);
            a.vop2("v_cndmask_b32", 5, I(0), 6);
        }
        Form::Pack(s) => a.vop3("v_pack_b32_f16", 5, &[V(v[0]), V(v[1])], Mods { opsel: s, ..Mods::default() }),
        Form::Packed(n, s, sh, nl, nh) => a.vop3p(o.name, 5, &[V(v[0]), V(v[1]), V(v[2])][..n], s, sh, nl, nh),
    }
}

fn label(form: Form, name: &str) -> String {
    match form {
        Form::Vop1 => format!("{name} VOP1"),
        Form::Vop3(_, s) => format!("{name} op_sel:{s:#x}"),
        Form::Cmp => name.to_string(),
        Form::Pack(s) => format!("{name} op_sel:{s:#x}"),
        Form::Packed(_, s, sh, nl, nh) => format!("{name} op_sel:{s} op_sel_hi:{sh} neg_lo:{nl} neg_hi:{nh}"),
    }
}

fn family(name: &str, items: &[(Form, &Op)]) -> Case {
    let lanes = LANES as usize;
    let grid = grid32();
    let rr = rounds(grid.len());
    let mut input = vec![0u32; rr * 3 * lanes];
    for r in 0..rr {
        for l in 0..lanes {
            for (k, x) in operands(&grid, r, l).into_iter().enumerate() {
                input[(r * 3 + k) * lanes + l] = x;
            }
        }
    }
    let mut a = Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.vop1("v_mov_b32", 6, I(1));
    for r in 0..rr {
        for k in 0..3 {
            a.sop1("s_mov_b32", 20, L(((r * 3 + k) * lanes * 4) as u32));
            a.mubuf("buffer_load_dword", (10 + 3 * r + k) as u16, 1, 0, S(20), 0, true, false);
        }
    }
    a.sopp("s_waitcnt", 0);
    let mut slots = Vec::new();
    let mut expect = Vec::new();
    for (i, (form, o)) in items.iter().enumerate() {
        for r in 0..rr {
            let v = [(10 + 3 * r) as u16, (11 + 3 * r) as u16, (12 + 3 * r) as u16];
            emit(&mut a, *form, o, v);
            let slot = i * rr + r;
            a.sop1("s_mov_b32", 21, L((slot * lanes * 4) as u32));
            a.mubuf("buffer_store_dword", 5, 1, 4, S(21), 0, true, false);
            let int = !o.float || *form == Form::Cmp;
            slots.push(Slot { name: format!("{} round {r}", label(*form, o.name)), ulp: o.ulp, int, half: !int, args: Some((r * 3 * lanes, 3)) });
            expect.extend((0..lanes).map(|l| result(*form, o, operands(&grid, r, l))));
        }
    }
    a.end();
    Case { name: format!("valu {name}"), wave64: true, waves: 1, lds: 0, code: a.words(), input, expect, slots }
}

/// The generated 16-bit cases.
pub fn cases() -> Vec<Case> {
    let mut scalar = scalar_ops();
    scalar.retain(|(o, _)| super::BEYOND_MSL || o.name != "v_ldexp_f16");
    let mut items = Vec::new();
    for (o, n) in &scalar {
        // Sources low, sources high, the result into the high half.
        let all = (1u32 << n) - 1;
        for s in [0, all, 8 | (all & 0b101)] {
            items.push((Form::Vop3(*n, s), o));
        }
    }
    let pack = f("v_pack_b32_f16", |_, _, _| 0);
    for s in [0, 1, 2, 3] {
        items.push((Form::Pack(s), &pack));
    }
    let cmps = cmp_ops();
    let cmp_items: Vec<(Form, &Op)> = cmps.iter().map(|o| (Form::Cmp, o)).collect();
    let packed = packed_ops();
    let mut p_items = Vec::new();
    for (o, n) in &packed {
        let all = (1u32 << n) - 1;
        // Halves in place, swapped, mixed; negated.
        let v = [(0, all, 0, 0), (all, 0, 0, 0), (0b101 & all, 0b010 & all, 0, 0), (0, all, 0b001, 0b010 & all)];
        for (s, sh, nl, nh) in v {
            p_items.push((Form::Packed(*n, s, sh, nl, nh), o));
        }
    }
    let mut unary = unary_ops();
    unary.retain(|o| super::BEYOND_MSL || matches!(o.name, "v_cvt_f16_u16" | "v_cvt_u16_f16" | "v_rcp_f16" | "v_sqrt_f16"));
    let unary_items: Vec<_> = unary.iter().flat_map(|o| [
        (Form::Vop1, o), (Form::Vop3(1, 0), o), (Form::Vop3(1, 1), o), (Form::Vop3(1, 9), o),
    ]).collect();
    vec![family("16-bit", &items), family("16-bit compares", &cmp_items), family("packed 16-bit", &p_items), family("16-bit unary and conversions", &unary_items)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_rounding() {
        for h in 0..0x10000u32 {
            if !nan(h) {
                assert_eq!(f2h(h2f(h)), h, "{h:#x}");
            }
        }
        assert_eq!(f2h(65520.0), 0x7C00);
        assert_eq!(f2h(65519.0), 0x7BFF);
        assert_eq!(f2h(1.0 + 2f64.powi(-11)), 0x3C00); // tie to even
        assert_eq!(f2h(2f64.powi(-25)), 0x0000); // half the smallest denormal: tie to even (0)
    }
}
