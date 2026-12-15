//! Hand-written cases: one behaviour each, mostly the bugs AnyPS5's execution tests found
//! (`astrohybrid-audit.md`), the programs and rules here our own.

use super::{Case, UNWRITTEN};
use crate::asm::{Asm, Mods, Src::*};

/// Prologue: v1 = lane * 4 (the lane's byte offset), v2 = input[lane].
fn prologue(a: &mut Asm) {
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
    a.sopp("s_waitcnt", 0);
}

/// Stores VGPR `v` of every active lane to output slot `slot`.
fn store(a: &mut Asm, v: u16, slot: u32, lanes: u32) {
    a.mubuf("buffer_store_dword", v, 1, 4, I(0), (slot * lanes * 4) as u16, true, false);
}

/// An output of `slots` slots, every dword unwritten.
fn unwritten(slots: u32, lanes: u32) -> Vec<u32> {
    vec![UNWRITTEN; (slots * lanes) as usize]
}

/// The lane `lane` reads in `ds_swizzle_b32` mode `off` (offset1:offset0), within 32 lanes:
/// - offset[15:14] = 3, rotate: by offset[9:5] lanes, to the right when offset[10] is set
///   (lane i reads i + n to the left, i - n to the right), the lane bits in offset[4:0] kept;
/// - offset[15] = 1, quad permute: lane i of each quad reads lane offset[2i+1:2i] of it;
/// - otherwise bitmask: ((lane & and) | or) ^ xor, with and, or, xor in offset[4:0], [9:5],
///   [14:10].
pub fn swizzle_source(off: u32, lane: u32) -> u32 {
    let (hi, l) = (lane & !31, lane & 31);
    if off & 0xC000 == 0xC000 {
        let n = (off >> 5) & 31;
        let n = if off & 0x400 != 0 { (32 - n) & 31 } else { n };
        let keep = off & 31;
        hi | ((l + n) & 31 & !keep) | (l & keep)
    } else if off & 0x8000 != 0 {
        (lane & !3) | ((off >> (2 * (lane & 3))) & 3)
    } else {
        hi | (((l & off & 31) | ((off >> 5) & 31)) ^ ((off >> 10) & 31))
    }
}

/// ds_swizzle_b32 moves its ADDR operand's value (it has no data operand: DATA0 is ignored).
fn swizzle(wave64: bool) -> Case {
    const MODES: [u32; 6] = [
        0x001F,                      // bitmask identity
        0x201F,                      // bitmask, xor 8 (swap groups of 8)
        0x8000 | 0b00_01_10_11,      // quad permute: reverse each quad
        0xC000 | 1 << 5,             // rotate left 1
        0xC000 | 0x400 | 3 << 5,     // rotate right 3
        0xC000 | 0x400 | 5 << 5 | 12, // rotate right 5, lane bits 2-3 kept
    ];
    let lanes = if wave64 { 64 } else { 32 };
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop1("v_mov_b32", 5, I(7)); // DATA0: not the source
    for (k, &off) in MODES.iter().enumerate() {
        a.ds("ds_swizzle_b32", 6, 2, 5, 0, off as u16);
        a.sopp("s_waitcnt", 0);
        store(&mut a, 6, k as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| 0x1000 + l).collect();
    let mut expect = unwritten(MODES.len() as u32, lanes);
    for (k, &off) in MODES.iter().enumerate() {
        for l in 0..lanes {
            expect[k * lanes as usize + l as usize] = input[swizzle_source(off, l) as usize];
        }
    }
    Case { name: if wave64 { "ds_swizzle wave64" } else { "ds_swizzle wave32" }.into(), wave64, code: a.words(), input, expect, slots: vec![] }
}

/// v_writelane_b32's lane select wraps at the wave's size (lane 37 of a wave32 is lane 5), and it
/// writes whatever EXEC holds.
fn writelane() -> Case {
    let lanes = 32;
    let mut a = Asm::new();
    prologue(&mut a);
    a.sop1("s_mov_b32", 20, L(0x1234));
    a.sop1("s_mov_b32", crate::OP_EXEC_LO, I(1));
    a.vop3("v_writelane_b32", 2, &[S(20), I(37)], Mods::default());
    a.sop1("s_mov_b32", crate::OP_EXEC_LO, I(-1));
    store(&mut a, 2, 0, lanes);
    a.end();
    let input: Vec<u32> = (0..lanes).collect();
    let mut expect = input.clone();
    expect[5] = 0x1234;
    Case { name: "v_writelane wraps at the wave size".into(), wave64: false, code: a.words(), input, expect, slots: vec![] }
}

/// v_cmp_lg_f32 is an ordered compare: false when an operand is a NaN.
fn compare_lg() -> Case {
    let lanes = 32;
    // (No denormals: whether a compare flushes them under FLOAT_MODE 0xC0 is unverified.)
    let vals = [f32::NAN, 0.0, -0.0, 1.0, f32::INFINITY, -2.5, -f32::NAN, f32::MIN_POSITIVE];
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop1("v_mov_b32", 4, I(1));
    a.vopc("v_cmp_lg_f32", I(0), 2);
    a.vop2("v_cndmask_b32", 3, I(0), 4); // vcc ? 1 : 0
    store(&mut a, 3, 0, lanes);
    a.end();
    let code = a.words();
    let input: Vec<u32> = (0..lanes).map(|l| vals[l as usize % vals.len()].to_bits()).collect();
    let expect = input.iter().map(|&x| (f32::from_bits(x) != 0.0 && !f32::from_bits(x).is_nan()) as u32).collect();
    Case { name: "v_cmp_lg_f32 with NaNs".into(), wave64: false, code, input, expect, slots: vec![] }
}

/// Formatted stores saturate integers to the component's width and store scaled formats as
/// normalized ones (1.0 the largest value).
fn formatted_store() -> Case {
    const FORMATS: [(u32, &str); 4] = [(5, "8_UINT"), (12, "16_SINT"), (3, "8_USCALED"), (10, "16_SSCALED")];
    let lanes = 32;
    let ints = [0u32, 1, 0xFF, 0x100, 0xFFFF, 0x7FFF, 0x8000, u32::MAX, 0xFFFF_8000, 0xFFFF_FF80];
    let floats = [0.0f32, 0.5, 1.0, 2.0, -0.5, -1.0, -3.0, 0.25, f32::NAN, 255.0];
    let mut a = Asm::new();
    prologue(&mut a);
    // Each format's component to its own dword: v3 = lane * 4 + slot offset, a fresh fill first.
    for (k, &(fmt, _)) in FORMATS.iter().enumerate() {
        let off = (k as u32 * lanes * 4) as u16;
        a.vop1("v_mov_b32", 3, L(UNWRITTEN));
        a.mubuf("buffer_store_dword", 3, 1, 4, I(0), off, true, false);
        // Integer formats take the input as an integer, scaled ones as a float: lanes past the
        // integer table read the float table (input layout below).
        a.mtbuf("tbuffer_store_format_x", 2, 1, 4, I(0), off, true, false, fmt);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| if (l as usize) < 16 { ints[l as usize % ints.len()] } else { floats[l as usize % floats.len()].to_bits() }).collect();
    let mut expect = vec![0u32; FORMATS.len() * lanes as usize];
    for (k, &(fmt, _)) in FORMATS.iter().enumerate() {
        for l in 0..lanes as usize {
            let v = input[l];
            let (bytes, c) = match fmt {
                5 => (1, v.min(0xFF)),
                12 => (2, (v as i32).clamp(-0x8000, 0x7FFF) as u32 & 0xFFFF),
                3 => (1, unorm(f32::from_bits(v), 8)),
                _ => (2, snorm(f32::from_bits(v), 16)),
            };
            let keep = if bytes == 1 { 0xFFFF_FF00 } else { 0xFFFF_0000 };
            expect[k * lanes as usize + l] = UNWRITTEN & keep | c;
        }
    }
    Case { name: "formatted stores saturate".into(), wave64: false, code: a.words(), input, expect, slots: vec![] }
}

/// UNORM: clamp(x, 0, 1) * (2^w - 1), rounded to even; a NaN is 0.
fn unorm(x: f32, w: u32) -> u32 {
    let x = if x.is_nan() { 0.0 } else { x };
    (x.clamp(0.0, 1.0) * ((1u64 << w) - 1) as f32).round_ties_even() as u32
}

/// SNORM: clamp(x, -1, 1) * (2^(w-1) - 1), rounded to even; a NaN is 0.
fn snorm(x: f32, w: u32) -> u32 {
    let x = if x.is_nan() { 0.0 } else { x };
    let r = (x.clamp(-1.0, 1.0) * ((1u64 << (w - 1)) - 1) as f32).round_ties_even() as i32;
    r as u32 & ((1u32 << w) - 1)
}

/// A branch past an early s_endpgm: the blocks after it belong to the program.
pub(super) fn early_end() -> Case {
    let lanes = 32;
    let mut a = Asm::new();
    prologue(&mut a);
    // s20 = input[0] (uniform: every lane loads the same): 0 ends early, else the tail stores.
    a.vop1("v_readfirstlane_b32", 20, V(2));
    a.sopc("s_cmp_eq_u32", S(20), I(0));
    let at = a.words().len();
    a.sopp("s_cbranch_scc0", 0); // patched below: to the tail
    a.vop1("v_mov_b32", 3, I(1));
    store(&mut a, 3, 0, lanes);
    a.end();
    let tail = a.words().len();
    a.vop1("v_mov_b32", 3, I(2));
    store(&mut a, 3, 0, lanes);
    a.end();
    let mut code = a.words();
    code[at] |= (tail - at - 1) as u32 & 0xFFFF;
    let input = vec![5; lanes as usize];
    Case { name: "branch past an early s_endpgm".into(), wave64: false, code, input, expect: vec![2; lanes as usize], slots: vec![] }
}

/// An inline float constant in packed f16 math: its f16 value in the low half, zero in the high
/// one; op_sel_hi clear uses the low half for both results.
fn packed_constant() -> Case {
    let mut a = Asm::new();
    prologue(&mut a);
    // v3 = {1 - 2, 1 + 0}; v4 = {1 - 2, 1 - 2}
    a.vop3p("v_pk_add_f16", 3, &[V(2), Code(245)], 0, 0b11, 0, 0);
    a.vop3p("v_pk_add_f16", 4, &[V(2), Code(245)], 0, 0b01, 0, 0);
    store(&mut a, 3, 0, 32);
    store(&mut a, 4, 1, 32);
    a.end();
    let mut expect = vec![0x3C00_BC00; 32];
    expect.extend([0xBC00_BC00; 32]);
    Case { name: "packed inline constant".into(), wave64: false, code: a.words(), input: vec![0x3C00_3C00; 32], expect, slots: Vec::new() }
}

pub(super) fn all() -> Vec<Case> {
    vec![swizzle(false), swizzle(true), writelane(), packed_constant(), compare_lg(), formatted_store(), early_end(), scratch()]
}

/// SCRATCH memory is each lane's own: dwords, bytes and shorts (signed, D16 into either half)
/// read back what the lane stored, an SGPR address reaches every lane's own copy, and a store
/// with lanes off leaves theirs.
fn scratch() -> Case {
    let lanes = 32;
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop2("v_lshlrev_b32", 3, I(3), 0); // v3 = lane * 8
    a.scratch("scratch_store_dword", 0, 3, 2, None, 0);
    // (Scratch is undefined until written, as on the hardware: clear the dword the byte and
    // short go into.)
    a.vop1("v_mov_b32", 12, I(0));
    a.scratch("scratch_store_dword", 0, 3, 12, None, 4);
    a.scratch("scratch_store_byte", 0, 3, 0, None, 5);
    a.scratch("scratch_store_short_d16_hi", 0, 3, 2, None, 6);
    a.scratch("scratch_load_dword", 4, 3, 0, None, 0);
    a.scratch("scratch_load_dword", 5, 3, 0, None, 4);
    a.scratch("scratch_load_sbyte", 6, 3, 0, None, 3);
    a.vop1("v_mov_b32", 7, I(-1));
    a.scratch("scratch_load_short_d16_hi", 7, 3, 0, None, 6);
    a.sop1("s_mov_b32", 20, L(0x204)); // past every lane's bytes above
    a.scratch("scratch_store_dword", 0, 0, 0, Some(20), -4);
    a.vop1("v_mov_b32", 8, L(0x200));
    a.scratch("scratch_load_dword", 9, 8, 0, None, 0);
    a.scratch("scratch_load_ushort", 10, 3, 0, None, 6);
    a.sop1("s_mov_b32", crate::OP_EXEC_LO, L(0x5555_5555));
    a.scratch("scratch_store_dword", 0, 3, 0, None, 0);
    a.sop1("s_mov_b32", crate::OP_EXEC_LO, I(-1));
    a.scratch("scratch_load_dword", 11, 3, 0, None, 0);
    a.sopp("s_waitcnt", 0);
    for (slot, v) in [4, 5, 6, 7, 9, 10, 11].into_iter().enumerate() {
        store(&mut a, v, slot as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l + 1).wrapping_mul(0x9E37_79B9)).collect();
    let mut expect = unwritten(7, lanes);
    for l in 0..lanes as usize {
        let x = input[l];
        let at = |slot: usize| slot * lanes as usize + l;
        expect[at(0)] = x;
        expect[at(1)] = (x & 0xFFFF_0000) | (l as u32) << 8;
        expect[at(2)] = (x as i32 >> 24) as u32;
        expect[at(3)] = (x & 0xFFFF_0000) | 0xFFFF;
        expect[at(4)] = l as u32;
        expect[at(5)] = x >> 16;
        expect[at(6)] = if l % 2 == 0 { l as u32 } else { x };
    }
    let slots = ["dword", "byte, short_d16_hi stored", "sbyte", "short_d16_hi", "saddr", "ushort", "exec"]
        .iter()
        .map(|n| super::Slot { name: format!("scratch {n}"), int: true, ..Default::default() })
        .collect();
    Case { name: "scratch memory per lane".into(), wave64: false, code: a.words(), input, expect, slots }
}
