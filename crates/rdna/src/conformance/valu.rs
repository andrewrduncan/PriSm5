//! Per-instruction VALU cases: each instruction's reference model over a grid of edge values.
//!
//! A family is a set of instructions sharing an input grid; it becomes one wave64 program. The
//! grid's values are paired so every (a, b) pair occurs (c varies with them); `ROUNDS` rounds of
//! 64 lanes hold the pairs. Input round r's operand k is at dword `(r * 3 + k) * 64 + lane`; output
//! slot `op * rounds + r` holds instruction `op`'s results for round r.
//!
//! The models are the hardware's rules as the ISA documents them, under the titles' float mode
//! (FLOAT_MODE 0xC0: f32 denormals flushed to zero, sign kept, in inputs and results; IEEE_MODE
//! off: min / max return the other operand for a NaN). A result NaN matches any NaN (payloads are
//! their own cases); approximations (rcp, rsq, sqrt) may be off by their documented 1 ulp.

use super::{Case, Slot};
use crate::asm::{Asm, Mods, Src::*};

/// How an instruction is encoded and where its operands come from.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// VOP1: d = op(a).
    Vop1,
    /// VOP1 with a 16-bit result: d = a first, then d = op(a), which keeps d's high half.
    Half,
    /// VOP2: d = op(a, b).
    Vop2,
    /// VOP2 accumulating into d: d = c first, then d = op(a, b, d).
    Acc,
    /// VOP3 with `n` sources.
    Vop3(usize),
    /// A compare (VOPC) into VCC: the result is the lane's bit (0 / 1).
    Cmp,
    /// v_cndmask_b32: VCC is c's bit 0; d = vcc ? b : a.
    Cnd,
}

impl Form {
    fn arity(self) -> usize {
        match self {
            Form::Vop1 | Form::Half => 1,
            Form::Vop2 | Form::Cmp => 2,
            Form::Acc | Form::Cnd => 3,
            Form::Vop3(n) => n,
        }
    }
}

struct Op {
    name: &'static str,
    form: Form,
    model: fn(u32, u32, u32) -> u32,
    ulp: u32,
}

const fn op(name: &'static str, form: Form, model: fn(u32, u32, u32) -> u32) -> Op {
    Op { name, form, model, ulp: 0 }
}

const fn approx(name: &'static str, form: Form, model: fn(u32, u32, u32) -> u32) -> Op {
    Op { name, form, model, ulp: 1 }
}

// ---- f32 rules ----

/// An f32 input: a denormal is flushed to a zero of its sign.
fn fi(x: u32) -> f32 {
    let f = f32::from_bits(x);
    if f.is_subnormal() { f32::from_bits(x & 0x8000_0000) } else { f }
}

/// An f32 result: a denormal is flushed to a zero of its sign.
fn fo(f: f32) -> u32 {
    if f.is_subnormal() { f.to_bits() & 0x8000_0000 } else { f.to_bits() }
}

/// min / max with IEEE_MODE off: a NaN operand gives the other operand; -0 is below +0.
fn fmin(a: f32, b: f32) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ if a == b => if a.is_sign_negative() { a } else { b },
        _ => a.min(b),
    }
}

fn fmax(a: f32, b: f32) -> f32 {
    match (a.is_nan(), b.is_nan()) {
        (true, _) => b,
        (_, true) => a,
        _ if a == b => if a.is_sign_negative() { b } else { a },
        _ => a.max(b),
    }
}

/// v_med3_f32: the middle value; with a NaN operand, the min3 of the three.
fn fmed3(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return fmin(fmin(a, b), c);
    }
    // (By bits: -0 is below +0, so a zero's sign picks the middle.)
    let hi = fmax(fmax(a, b), c).to_bits();
    if hi == a.to_bits() { fmax(b, c) } else if hi == b.to_bits() { fmax(a, c) } else { fmax(a, b) }
}

/// v_mad_f32 / v_mac_f32: not fused; the product is rounded (and flushed) before the add.
fn fmad(a: u32, b: u32, c: u32) -> u32 {
    let p = f32::from_bits(fo(fi(a) * fi(b)));
    fo(p + fi(c))
}

fn f32_ops() -> Vec<Op> {
    use Form::*;
    vec![
        op("v_add_f32", Vop2, |a, b, _| fo(fi(a) + fi(b))),
        op("v_sub_f32", Vop2, |a, b, _| fo(fi(a) - fi(b))),
        op("v_subrev_f32", Vop2, |a, b, _| fo(fi(b) - fi(a))),
        op("v_mul_f32", Vop2, |a, b, _| fo(fi(a) * fi(b))),
        op("v_min_f32", Vop2, |a, b, _| fo(fmin(fi(a), fi(b)))),
        op("v_max_f32", Vop2, |a, b, _| fo(fmax(fi(a), fi(b)))),
        op("v_mad_f32", Vop3(3), fmad),
        op("v_mac_f32", Acc, fmad),
        op("v_fma_f32", Vop3(3), |a, b, c| fo(fi(a).mul_add(fi(b), fi(c)))),
        op("v_fmac_f32", Acc, |a, b, c| fo(fi(a).mul_add(fi(b), fi(c)))),
        op("v_min3_f32", Vop3(3), |a, b, c| fo(fmin(fmin(fi(a), fi(b)), fi(c)))),
        op("v_max3_f32", Vop3(3), |a, b, c| fo(fmax(fmax(fi(a), fi(b)), fi(c)))),
        op("v_med3_f32", Vop3(3), |a, b, c| fo(fmed3(fi(a), fi(b), fi(c)))),
        op("v_floor_f32", Vop1, |a, _, _| fo(fi(a).floor())),
        op("v_ceil_f32", Vop1, |a, _, _| fo(fi(a).ceil())),
        op("v_trunc_f32", Vop1, |a, _, _| fo(fi(a).trunc())),
        op("v_rndne_f32", Vop1, |a, _, _| fo(fi(a).round_ties_even())),
        // x - floor(x), below 1.0 (a tiny negative x would round to 1.0); an infinity gives NaN.
        op("v_fract_f32", Vop1, |a, _, _| {
            let x = fi(a);
            let d = x - x.floor();
            fo(if d >= 1.0 { f32::from_bits(0x3F7F_FFFF) } else { d })
        }),
        approx("v_rcp_f32", Vop1, |a, _, _| fo(1.0 / fi(a))),
        approx("v_rsq_f32", Vop1, |a, _, _| fo(1.0 / fi(a).sqrt())),
        approx("v_sqrt_f32", Vop1, |a, _, _| fo(fi(a).sqrt())),
        // Float to integer: truncated, saturated, a NaN is 0 (Rust's `as`).
        op("v_cvt_i32_f32", Vop1, |a, _, _| fi(a) as i32 as u32),
        op("v_cvt_u32_f32", Vop1, |a, _, _| fi(a) as u32),
        op("v_cvt_flr_i32_f32", Vop1, |a, _, _| fi(a).floor() as i32 as u32),
        op("v_cvt_rpi_i32_f32", Vop1, |a, _, _| (fi(a) + 0.5).floor() as i32 as u32),
    ]
}

/// f32 compares: `cond` of the 16 (ordered and unordered forms).
fn fcmp(cond: &str, a: f32, b: f32) -> bool {
    let un = a.is_nan() || b.is_nan();
    match cond {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "lg" => a < b || a > b,
        "ge" => a >= b,
        "o" => !un,
        "u" => un,
        "nge" => !(a >= b),
        "nlg" => !(a < b || a > b),
        "ngt" => !(a > b),
        "nle" => !(a <= b),
        "neq" => !(a == b),
        "nlt" => !(a < b),
        "tru" => true,
        _ => unreachable!(),
    }
}

fn f32_cmp_ops() -> Vec<Op> {
    macro_rules! c {
        ($($c:literal),*) => { vec![$(op(concat!("v_cmp_", $c, "_f32"), Form::Cmp, |a, b, _| fcmp($c, fi(a), fi(b)) as u32)),*] };
    }
    c!("f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru")
}

// ---- integer rules ----

fn sext24(x: u32) -> i64 {
    ((x << 8) as i32 >> 8) as i64
}

fn bfe_u(x: u32, off: u32, w: u32) -> u32 {
    let (off, w) = (off & 31, w & 31);
    if w == 0 { 0 } else { (x >> off) & ((1u64 << w) - 1) as u32 }
}

/// v_ffbh_i32: leading bits equal to the sign before the first that differs; -1 for 0 and -1.
fn ffbh_i(x: u32) -> u32 {
    let n = if x >> 31 != 0 { (!x).leading_zeros() } else { x.leading_zeros() };
    if n == 32 { u32::MAX } else { n }
}

/// v_perm_b32's byte selector over {a, b} (a the high dword).
fn perm_byte(a: u32, b: u32, sel: u32) -> u32 {
    let d = (a as u64) << 32 | b as u64;
    let byte = |i: u32| (d >> (8 * i)) as u32 & 0xFF;
    let sign = |i: u32| if byte(i) & 0x80 != 0 { 0xFF } else { 0 };
    match sel {
        0..=7 => byte(sel),
        8 => sign(1),
        9 => sign(3),
        10 => sign(5),
        11 => sign(7),
        12 => 0,
        _ => 0xFF,
    }
}

fn int_ops() -> Vec<Op> {
    use Form::*;
    vec![
        op("v_mov_b32", Vop1, |a, _, _| a),
        op("v_not_b32", Vop1, |a, _, _| !a),
        op("v_bfrev_b32", Vop1, |a, _, _| a.reverse_bits()),
        op("v_ffbh_u32", Vop1, |a, _, _| if a == 0 { u32::MAX } else { a.leading_zeros() }),
        op("v_ffbl_b32", Vop1, |a, _, _| if a == 0 { u32::MAX } else { a.trailing_zeros() }),
        op("v_ffbh_i32", Vop1, |a, _, _| ffbh_i(a)),
        op("v_cvt_f32_i32", Vop1, |a, _, _| fo(a as i32 as f32)),
        op("v_cvt_f32_u32", Vop1, |a, _, _| fo(a as f32)),
        // f32 -> f16 rounded to nearest even (denormal halves kept, overflow infinite), in the low
        // half; gfx10 keeps the destination's high half.
        op("v_cvt_f16_f32", Half, |a, _, _| (a & 0xFFFF_0000) | crate::emu::f32_to_half(f32::from_bits(a)) as u32),
        op("v_cvt_f32_ubyte0", Vop1, |a, _, _| ((a & 0xFF) as f32).to_bits()),
        op("v_cvt_f32_ubyte1", Vop1, |a, _, _| ((a >> 8 & 0xFF) as f32).to_bits()),
        op("v_cvt_f32_ubyte2", Vop1, |a, _, _| ((a >> 16 & 0xFF) as f32).to_bits()),
        op("v_cvt_f32_ubyte3", Vop1, |a, _, _| ((a >> 24) as f32).to_bits()),
        op("v_add_u32", Vop2, |a, b, _| a.wrapping_add(b)),
        op("v_sub_u32", Vop2, |a, b, _| a.wrapping_sub(b)),
        op("v_subrev_u32", Vop2, |a, b, _| b.wrapping_sub(a)),
        op("v_and_b32", Vop2, |a, b, _| a & b),
        op("v_or_b32", Vop2, |a, b, _| a | b),
        op("v_xor_b32", Vop2, |a, b, _| a ^ b),
        op("v_xnor_b32", Vop2, |a, b, _| !(a ^ b)),
        op("v_lshlrev_b32", Vop2, |a, b, _| b << (a & 31)),
        op("v_lshrrev_b32", Vop2, |a, b, _| b >> (a & 31)),
        op("v_ashrrev_i32", Vop2, |a, b, _| ((b as i32) >> (a & 31)) as u32),
        op("v_min_u32", Vop2, |a, b, _| a.min(b)),
        op("v_max_u32", Vop2, |a, b, _| a.max(b)),
        op("v_min_i32", Vop2, |a, b, _| (a as i32).min(b as i32) as u32),
        op("v_max_i32", Vop2, |a, b, _| (a as i32).max(b as i32) as u32),
        op("v_mul_u32_u24", Vop2, |a, b, _| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)),
        op("v_mul_hi_u32_u24", Vop2, |a, b, _| (((a & 0xFF_FFFF) as u64 * (b & 0xFF_FFFF) as u64) >> 32) as u32),
        op("v_mul_i32_i24", Vop2, |a, b, _| (sext24(a) * sext24(b)) as u32),
        op("v_mul_hi_i32_i24", Vop2, |a, b, _| ((sext24(a) * sext24(b)) >> 32) as u32),
        op("v_cndmask_b32", Cnd, |a, b, c| if c & 1 != 0 { b } else { a }),
        op("v_mul_lo_u32", Vop3(2), |a, b, _| a.wrapping_mul(b)),
        op("v_mul_hi_u32", Vop3(2), |a, b, _| ((a as u64 * b as u64) >> 32) as u32),
        op("v_mul_hi_i32", Vop3(2), |a, b, _| ((a as i32 as i64 * b as i32 as i64) >> 32) as u32),
        op("v_bcnt_u32_b32", Vop3(2), |a, b, _| a.count_ones().wrapping_add(b)),
        op("v_bfm_b32", Vop3(2), |a, b, _| (((1u64 << (a & 31)) - 1) as u32) << (b & 31)),
        op("v_mad_u32_u24", Vop3(3), |a, b, c| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c)),
        op("v_mad_i32_i24", Vop3(3), |a, b, c| (sext24(a) * sext24(b)).wrapping_add(c as i32 as i64) as u32),
        op("v_bfe_u32", Vop3(3), |a, b, c| bfe_u(a, b, c)),
        // Arithmetic shift, then the field sign-extended from its width (a field past bit 31
        // holds copies of the sign).
        op("v_bfe_i32", Vop3(3), |a, b, c| {
            let w = c & 31;
            let x = ((a as i32) >> (b & 31)) as u32 & ((1u64 << w) - 1) as u32;
            if w == 0 { 0 } else { ((x << (32 - w)) as i32 >> (32 - w)) as u32 }
        }),
        op("v_bfi_b32", Vop3(3), |a, b, c| (a & b) | (!a & c)),
        op("v_alignbit_b32", Vop3(3), |a, b, c| (((a as u64) << 32 | b as u64) >> (c & 31)) as u32),
        op("v_alignbyte_b32", Vop3(3), |a, b, c| (((a as u64) << 32 | b as u64) >> (8 * (c & 3))) as u32),
        op("v_perm_b32", Vop3(3), |a, b, c| (0..4).map(|i| perm_byte(a, b, (c >> (8 * i)) & 0xFF) << (8 * i)).sum()),
        op("v_min3_u32", Vop3(3), |a, b, c| a.min(b).min(c)),
        op("v_max3_u32", Vop3(3), |a, b, c| a.max(b).max(c)),
        op("v_med3_u32", Vop3(3), |a, b, c| a.max(b).min(a.min(b).max(c))),
        op("v_min3_i32", Vop3(3), |a, b, c| (a as i32).min(b as i32).min(c as i32) as u32),
        op("v_max3_i32", Vop3(3), |a, b, c| (a as i32).max(b as i32).max(c as i32) as u32),
        op("v_med3_i32", Vop3(3), |a, b, c| {
            let (a, b, c) = (a as i32, b as i32, c as i32);
            a.max(b).min(a.min(b).max(c)) as u32
        }),
        op("v_add3_u32", Vop3(3), |a, b, c| a.wrapping_add(b).wrapping_add(c)),
        op("v_lshl_add_u32", Vop3(3), |a, b, c| (a << (b & 31)).wrapping_add(c)),
        op("v_add_lshl_u32", Vop3(3), |a, b, c| a.wrapping_add(b) << (c & 31)),
        op("v_lshl_or_b32", Vop3(3), |a, b, c| (a << (b & 31)) | c),
        op("v_and_or_b32", Vop3(3), |a, b, c| (a & b) | c),
        op("v_or3_b32", Vop3(3), |a, b, c| a | b | c),
        op("v_xor3_b32", Vop3(3), |a, b, c| a ^ b ^ c),
        op("v_xad_u32", Vop3(3), |a, b, c| (a ^ b).wrapping_add(c)),
        op("v_sad_u32", Vop3(3), |a, b, c| a.abs_diff(b).wrapping_add(c)),
        // Per byte, the rounded average: (a + b + c's bit 0 of that byte) / 2.
        op("v_lerp_u8", Vop3(3), |a, b, c| {
            (0..4).map(|i| {
                let (x, y, r) = ((a >> (8 * i)) & 0xFF, (b >> (8 * i)) & 0xFF, (c >> (8 * i)) & 1);
                ((x + y + r) >> 1) << (8 * i)
            }).sum()
        }),
        op("v_sad_hi_u8", Vop3(3), |a, b, c| ((0..4).map(|i| ((a >> (8 * i)) & 0xFF).abs_diff((b >> (8 * i)) & 0xFF)).sum::<u32>() << 16).wrapping_add(c)),
        op("v_sad_u16", Vop3(3), |a, b, c| (a & 0xFFFF).abs_diff(b & 0xFFFF).wrapping_add((a >> 16).abs_diff(b >> 16)).wrapping_add(c)),
        // Masked: bytes whose src1 byte is 0 do not count.
        op("v_msad_u8", Vop3(3), |a, b, c| (0..4).map(|i| ((a >> (8 * i)) & 0xFF, (b >> (8 * i)) & 0xFF)).filter(|&(_, y)| y != 0).map(|(x, y)| x.abs_diff(y)).sum::<u32>().wrapping_add(c)),
        op("v_sad_u8", Vop3(3), |a, b, c| (0..4).map(|i| ((a >> (8 * i)) & 0xFF).abs_diff((b >> (8 * i)) & 0xFF)).sum::<u32>().wrapping_add(c)),
    ]
}

fn int_cmp_ops() -> Vec<Op> {
    macro_rules! c {
        ($t:literal, $ty:ty, $($c:literal $f:expr),*) => {
            vec![$(op(concat!("v_cmp_", $c, "_", $t), Form::Cmp, |a, b, _| { let f: fn($ty, $ty) -> bool = $f; f(a as $ty, b as $ty) as u32 })),*]
        };
    }
    let mut v = c!("u32", u32, "f" |_, _| false, "lt" |a, b| a < b, "eq" |a, b| a == b, "le" |a, b| a <= b, "gt" |a, b| a > b, "lg" |a, b| a != b, "ge" |a, b| a >= b, "tru" |_, _| true);
    v.extend(c!("i32", i32, "lt" |a, b| a < b, "eq" |a, b| a == b, "le" |a, b| a <= b, "gt" |a, b| a > b, "lg" |a, b| a != b, "ge" |a, b| a >= b));
    v
}

// ---- grids ----

/// f32 edge values: zeros, ones, halves and thirds, both denormal ends, the normal and finite
/// extremes, infinities, quiet and signalling NaNs, integer-precision limits, and ordinary values.
fn f32_grid() -> Vec<u32> {
    let mut v: Vec<u32> = [0.0f32, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.0, -2.5, 3.0, 0.1, -0.7, 100.25, -1.0e6, 16_777_216.0, 8_388_609.0, 0.999_999_94, -1.0e-30, 65_504.0]
        .iter()
        .map(|f| f.to_bits())
        .collect();
    v.extend([0x0000_0001, 0x807F_FFFF, 0x0080_0000, 0x8080_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC1_2345, 0x7F80_0001]);
    v
}

/// f32 values for compares: no denormals (whether a compare flushes them is unverified).
fn f32_cmp_grid() -> Vec<u32> {
    f32_grid().into_iter().filter(|&x| !f32::from_bits(x).is_subnormal()).collect()
}

/// Integer edge values: small, sign and width boundaries, shift amounts past 31, byte patterns.
fn int_grid() -> Vec<u32> {
    vec![0, 1, 2, 3, 7, 24, 31, 32, 33, 0xFF, 0x100, 0xFFFF, 0x1_0000, 0x7F_FFFF, 0x80_0000, 0xFF_FFFF, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFE, 0x1234_5678, 0x8765_4321, 0x5555_5555, 0xAAAA_AAAA, 0x3F80_0000, 0x0302_0100]
}

pub(super) const LANES: u32 = 64;

/// Rounds that hold every (a, b) pair of an `n`-value grid.
pub(super) fn rounds(n: usize) -> usize {
    (n * n).div_ceil(LANES as usize)
}

/// The grid's operands for round r, lane l: every (a, b) pair, c varying with both.
pub(super) fn operands(grid: &[u32], r: usize, l: usize) -> [u32; 3] {
    let n = grid.len();
    let i = r * LANES as usize + l;
    [grid[i % n], grid[(i / n) % n], grid[(i * 7 + i / n * 3 + 5) % n]]
}

/// `int`: the results are integers (no NaN leniency).
fn family(name: &str, grid: &[u32], ops: &[Op], int: bool) -> Case {
    let lanes = LANES as usize;
    let rr = rounds(grid.len());
    let mut input = vec![0u32; rr * 3 * lanes];
    for r in 0..rr {
        for l in 0..lanes {
            for (k, x) in operands(grid, r, l).into_iter().enumerate() {
                input[(r * 3 + k) * lanes + l] = x;
            }
        }
    }
    let mut a = Asm::new();
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.vop1("v_mov_b32", 6, I(1));
    // Round r's operands in v[10 + 3r ..].
    for r in 0..rr {
        for k in 0..3 {
            a.sop1("s_mov_b32", 20, L(((r * 3 + k) * lanes * 4) as u32));
            a.mubuf("buffer_load_dword", (10 + 3 * r + k) as u16, 1, 0, S(20), 0, true, false);
        }
    }
    a.sopp("s_waitcnt", 0);
    let mut slots = Vec::new();
    let mut expect = Vec::new();
    for (i, o) in ops.iter().enumerate() {
        for r in 0..rr {
            let v = |k: usize| (10 + 3 * r + k) as u16;
            match o.form {
                Form::Vop1 => a.vop1(o.name, 5, V(v(0))),
                Form::Half => {
                    a.vop1("v_mov_b32", 5, V(v(0)));
                    a.vop1(o.name, 5, V(v(0)));
                }
                Form::Vop2 => a.vop2(o.name, 5, V(v(0)), v(1)),
                Form::Acc => {
                    a.vop1("v_mov_b32", 5, V(v(2)));
                    a.vop2(o.name, 5, V(v(0)), v(1));
                }
                Form::Vop3(n) => a.vop3(o.name, 5, &[V(v(0)), V(v(1)), V(v(2))][..n], Mods::default()),
                Form::Cmp => {
                    a.vopc(o.name, V(v(0)), v(1));
                    a.vop2("v_cndmask_b32", 5, I(0), 6);
                }
                Form::Cnd => {
                    a.vop2("v_and_b32", 7, I(1), v(2));
                    a.vopc("v_cmp_lg_u32", I(0), 7);
                    a.vop2(o.name, 5, V(v(0)), v(1));
                }
            }
            let slot = i * rr + r;
            a.sop1("s_mov_b32", 21, L((slot * lanes * 4) as u32));
            a.mubuf("buffer_store_dword", 5, 1, 4, S(21), 0, true, false);
            slots.push(Slot { name: format!("{} round {r}", o.name), ulp: o.ulp, int: int || o.form == Form::Cmp, args: Some((r * 3 * lanes, o.form.arity())), ..Default::default() });
            expect.extend((0..lanes).map(|l| {
                let [x, y, z] = operands(grid, r, l);
                (o.model)(x, y, z)
            }));
        }
    }
    a.end();
    Case { name: format!("valu {name}"), wave64: true, waves: 1, lds: 0, code: a.words(), input, expect, slots }
}

/// v_dot2c_f32_f16: the dot product of two pairs of halves plus d, rounded once to f32 (the
/// half products are exact; the f64 sum is exact for this grid) and flushed.
fn dot2(a: u32, b: u32, c: u32) -> u32 {
    use super::valu16::h2f;
    let (x, y) = ([h2f(a & 0xFFFF), h2f(a >> 16)], [h2f(b & 0xFFFF), h2f(b >> 16)]);
    fo((x[0] * y[0] + x[1] * y[1] + fi(c) as f64) as f32)
}

/// Pairs of halves (zeros, ones, a half, the largest, infinity, NaN, denormals) and f32
/// accumulators (ones, 2^32, zeros, infinity, a denormal).
fn dot_grid() -> Vec<u32> {
    const H: [u32; 14] = [0x0000, 0x8000, 0x3C00, 0xBC00, 0x3800, 0x4248, 0x7BFF, 0x7C00, 0x7E00, 0x0001, 0x03FF, 0x5640, 0xC100, 0x1419];
    let n = H.len();
    let mut g: Vec<u32> = (0..n).map(|k| H[k] | H[(k * 5 + 3) % n] << 16).collect();
    g.extend([0x3F80_0000, 0xBF80_0000, 0x4F80_0000, 0, 0x8000_0000, 0x7F80_0000, 0x0040_0000]);
    g
}

/// The f16 dot products. The GPU path adds the products and then the accumulator, rounding
/// twice where the hardware rounds once: within 1 ulp on this grid.
fn dot_ops() -> Vec<Op> {
    vec![approx("v_dot2c_f32_f16", Form::Acc, dot2)]
}

/// The generated VALU cases.
// RDNA2 ISA's frexp/ldexp descriptions: frexp returns a signed significand
// and integer exponent; ldexp scales directly, without a separately rounded
// f32 power of two. Float mode 0xC0 flushes inputs and results.
fn ldexp_reference(a: u32, b: u32) -> u32 {
    let x = fi(a);
    if x == 0.0 || !x.is_finite() { return x.to_bits(); }
    // Beyond these bounds every finite nonzero f32 already becomes zero or infinity.
    fo((x as f64 * 2f64.powi((b as i32).clamp(-1024, 1024))) as f32)
}

fn rare_float_cases() -> Vec<Case> {
    let mut scaling = f32_grid();
    scaling.extend([1, 2, 126, 127, 128, 149, 150, 255, 256, i32::MAX as u32]);
    scaling.extend([-1i32, -2, -126, -127, -128, -149, -150, -255, -256, i32::MIN].map(|x| x as u32));
    let mant = op("v_frexp_mant_f32", Form::Vop1, |a, _, _| {
        let x = fi(a).to_bits();
        if x & 0x7fff_ffff == 0 || x & 0x7f80_0000 == 0x7f80_0000 { x }
        else { (x & 0x807f_ffff) | 0x3f00_0000 }
    });
    let exponent = op("v_frexp_exp_i32_f32", Form::Vop1, |a, _, _| {
        let e = fi(a).to_bits() >> 23 & 255;
        if e == 0 || e == 255 { 0 } else { (e as i32 - 126) as u32 }
    });
    vec![
        family("ldexp f32 edge exponents", &scaling, &[op("v_ldexp_f32", Form::Vop3(2), |a, b, _| ldexp_reference(a, b))], false),
        family("frexp f32 significand", &f32_grid(), &[mant], false),
        // Integer bits must be exact, even when a negative exponent looks like a NaN.
        family("frexp f32 exponent", &f32_grid(), &[exponent], true),
    ]
}

pub fn cases() -> Vec<Case> {
    let dot = super::BEYOND_MSL.then(|| family("f16 dot", &dot_grid(), &dot_ops(), false));
    let mut v = vec![
        family("f32", &f32_grid(), &f32_ops(), false),
        family("f32 compares", &f32_cmp_grid(), &f32_cmp_ops(), true),
        family("integer", &int_grid(), &int_ops(), false),
        family("integer compares", &int_grid(), &int_cmp_ops(), true),
    ];
    v.extend(dot);
    if super::BEYOND_MSL { v.extend(rare_float_cases()); }
    v
}
