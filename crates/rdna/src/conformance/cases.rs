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
    Case { name: if wave64 { "ds_swizzle wave64" } else { "ds_swizzle wave32" }.into(), wave64, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// Lanes read through ds_swizzle_b32 and ds_bpermute_b32 with a third of them off, in a program
/// that also keeps values in LDS and counts a lane mask (what runs in lockstep, or each wave as a
/// subgroup): both stay within 32 lanes, and a lane that is off reads as 0.
fn swaps_between_lanes(wave64: bool, waves: u32) -> Case {
    let lanes = if wave64 { 64 } else { 32 };
    let threads = lanes * waves;
    let (exec, wide) = (crate::OP_EXEC_LO, wave64);
    let mut a = Asm::new();
    prologue(&mut a);
    // LDS holds each thread's input; the threads whose input is a multiple of 3 go off.
    a.ds("ds_write_b32", 0, 1, 2, 0, 0);
    a.sopp("s_barrier", 0);
    a.ds("ds_read_b32", 3, 1, 0, 0, 0);
    a.sopp("s_waitcnt", 0);
    a.vop1("v_mov_b32", 4, L(0xAAAA_AAAB));
    a.vop3("v_mul_lo_u32", 4, &[V(3), V(4)], Mods::default()); // < 2^32 / 3 + 1: a multiple
    a.vopc("v_cmp_lt_u32", L(0x5555_5555), 4);
    a.sop1(if wide { "s_and_saveexec_b64" } else { "s_and_saveexec_b32" }, 20, Code(crate::OP_VCC_LO));
    a.sop1(if wide { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 22, Code(exec));
    a.vop1("v_mov_b32", 5, S(22));
    a.vop2("v_xor_b32", 6, L(13 * 4), 1);
    a.ds("ds_bpermute_b32", 7, 6, 3, 0, 4); // from lane (lane ^ 13) + 1
    a.ds("ds_swizzle_b32", 8, 3, 0, 0, 0x8000 | 0b01_00_11_10); // from the quad's other pair
    a.sopp("s_waitcnt", 0);
    for (k, v) in [5, 7, 8].into_iter().enumerate() {
        store(&mut a, v, k as u32, threads);
    }
    a.end();
    let input: Vec<u32> = (0..threads).map(|t| 1 + t * 7 + t / 5).collect();
    let on = |t: u32| input[t as usize] % 3 != 0;
    let read = |t: u32| if on(t) { input[t as usize] } else { 0 };
    let mut expect = unwritten(3, threads);
    for t in (0..threads).filter(|&t| on(t)) {
        let wave = t - t % lanes;
        let (half, l) = (t - t % 32, t % 32);
        let at = |slot: u32| (slot * threads + t) as usize;
        expect[at(0)] = (wave..wave + lanes).filter(|&x| on(x)).count() as u32;
        expect[at(1)] = read(half + (((t ^ 13) + 1) & 31));
        expect[at(2)] = read(half + swizzle_source(0x8000 | 0b01_00_11_10, l));
    }
    Case { name: format!("lanes swapped, wave{lanes} x{waves}"), wave64, waves, lds: 4 * threads, code: a.words(), input, expect, slots: vec![] }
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
    Case { name: "v_writelane wraps at the wave size".into(), wave64: false, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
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
    Case { name: "v_cmp_lg_f32 with NaNs".into(), wave64: false, waves: 1, lds: 0, code, input, expect, slots: vec![] }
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
    Case { name: "formatted stores saturate".into(), wave64: false, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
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
    Case { name: "branch past an early s_endpgm".into(), wave64: false, waves: 1, lds: 0, code, input, expect: vec![2; lanes as usize], slots: vec![] }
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
    Case { name: "packed inline constant".into(), wave64: false, waves: 1, lds: 0, code: a.words(), input: vec![0x3C00_3C00; 32], expect, slots: Vec::new() }
}

/// One wave as compilers write large programs: registers spilled to LDS lane by lane
/// (`ds_write_addtid_b32`), a compare's mask spilled to a VGPR's lanes and used again later,
/// spills inside an `if` that some lanes leave, and a waterfall loop (the first lane left gives its
/// value, the lanes holding it take it and clear themselves from the mask).
/// Slots: the input back from the spill; 3 x input where the spilled mask is set, input + 7
/// elsewhere; 100 x passes + value of the waterfall; the spill made in the `if`.
fn spills_and_waterfall(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let (exec, vcc) = (crate::OP_EXEC_LO, crate::OP_VCC_LO);
    let mut a = Asm::new();
    prologue(&mut a);
    a.sop1("s_mov_b32", 124, I(16)); // M0: the spills' base
    a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 16);
    a.vop1("v_mov_b32", 6, I(0));
    a.ds("ds_write_addtid_b32", 0, 0, 6, 0, 16 + 256);
    a.vopc("v_cmp_gt_u32", I(50), 2);
    a.vop3("v_writelane_b32", 20, &[S(vcc), I(3)], Mods::default());
    if wave64 {
        a.vop3("v_writelane_b32", 20, &[S(vcc + 1), I(4)], Mods::default());
    }
    // if (input < 50) { spill input + 1 }
    let mut then = Asm::new();
    then.vop2("v_add_u32", 3, I(1), 2);
    then.ds("ds_write_addtid_b32", 0, 0, 3, 0, 16 + 256);
    let then = then.words();
    a.sop1(&format!("s_and_saveexec_b{lanes}"), 8, S(vcc));
    a.sopp("s_cbranch_execz", then.len() as u16);
    a.raw(&then);
    a.sop1(&mask_op("s_mov", wave64), exec, S(8));
    a.vop2("v_add_u32", 5, I(7), 2);
    a.vop3("v_mul_lo_u32", 3, &[I(3), V(2)], Mods::default());
    a.vop1("v_mov_b32", 2, I(0));
    a.ds("ds_read_addtid_b32", 4, 0, 0, 0, 16);
    a.sopp("s_waitcnt", 0);
    // The waterfall over input & 3.
    a.vop2("v_and_b32", 7, I(3), 4);
    a.vop1("v_mov_b32", 8, I(0));
    a.sop1(&mask_op("s_mov", wave64), 10, S(exec));
    let top = a.words().len();
    a.sop1(if wave64 { "s_ff1_i32_b64" } else { "s_ff1_i32_b32" }, 14, S(10));
    a.vop3("v_readlane_b32", 15, &[V(7), S(14)], Mods::default());
    a.vop3("v_cmp_eq_u32", 12, &[S(15), V(7)], Mods::default());
    a.sop1(&format!("s_and_saveexec_b{lanes}"), 16, S(12));
    a.vop2("v_add_u32", 8, L(100), 8);
    a.vop2("v_add_u32", 8, S(15), 8);
    a.sop2(&mask_op("s_andn2", wave64), 10, S(10), S(12));
    a.sop1(&mask_op("s_mov", wave64), exec, S(16));
    let back = top as i32 - (a.words().len() as i32 + 1);
    a.sopp("s_cbranch_scc1", back as i16 as u16);
    // The mask from its spill.
    a.vop3("v_readlane_b32", 18, &[V(20), I(3)], Mods::default());
    if wave64 {
        a.vop3("v_readlane_b32", 19, &[V(20), I(4)], Mods::default());
    }
    a.vop3("v_cndmask_b32", 9, &[V(5), V(3), S(18)], Mods::default());
    a.ds("ds_read_addtid_b32", 10, 0, 0, 0, 16 + 256);
    a.sopp("s_waitcnt", 0);
    for (slot, v) in [4, 9, 8, 10].into_iter().enumerate() {
        store(&mut a, v, slot as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 101).collect();
    let mut expect = input.clone();
    expect.extend(input.iter().map(|&x| if x < 50 { 3 * x } else { x + 7 }));
    expect.extend(input.iter().map(|&x| 100 + (x & 3)));
    expect.extend(input.iter().map(|&x| if x < 50 { x + 1 } else { 0 }));
    Case { name: format!("spills by lane and a waterfall, wave{lanes}"), wave64, waves: 1, lds: 1024, code: a.words(), input, expect, slots: vec![] }
}

/// Registers read by an index (`v_movrels_b32`) in a waterfall loop over the index, as lighting
/// programs read a small table they keep in registers; LDS beside it. The table's entry `i` is
/// three registers holding 100 x input + 3 x i + k.
fn relative_reads(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let exec = crate::OP_EXEC_LO;
    let mut a = Asm::new();
    prologue(&mut a);
    a.sop1("s_mov_b32", 124, I(16)); // M0: the spill's base
    a.ds("ds_write_addtid_b32", 0, 0, 2, 0, 16);
    a.vop3("v_mul_lo_u32", 3, &[L(100), V(2)], Mods::default());
    for k in 0..15 {
        a.vop2("v_add_u32", 10 + k, I(k as i32), 3);
    }
    a.vop3("v_mul_hi_u32", 4, &[V(2), L(0x3333_3334)], Mods::default()); // input / 5
    a.vop3("v_mul_lo_u32", 4, &[I(5), V(4)], Mods::default());
    a.vop2("v_sub_u32", 4, V(2), 4); // input % 5
    a.vop3("v_mul_lo_u32", 4, &[I(3), V(4)], Mods::default());
    a.sop1(&mask_op("s_mov", wave64), 20, S(exec));
    let top = a.words().len();
    a.vop1("v_readfirstlane_b32", 8, V(4));
    a.vopc("v_cmpx_eq_u32", S(8), 4);
    a.sop1("s_mov_b32", 124, S(8));
    for k in 0..3 {
        a.vop1("v_movrels_b32", 30 + k, V(10 + k));
    }
    a.sop2(&mask_op("s_andn2", wave64), 20, S(20), S(exec));
    a.sop1(&mask_op("s_mov", wave64), exec, S(20));
    let back = top as i32 - (a.words().len() as i32 + 1);
    a.sopp("s_cbranch_execnz", back as i16 as u16);
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    a.sop1("s_mov_b32", 124, I(16));
    a.ds("ds_read_addtid_b32", 33, 0, 0, 0, 16);
    a.sopp("s_waitcnt", 0);
    for k in 0..4 {
        store(&mut a, 30 + k, k as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 101).collect();
    let mut expect = Vec::new();
    for k in 0..3 {
        expect.extend(input.iter().map(|&x| 100 * x + 3 * (x % 5) + k));
    }
    expect.extend(&input);
    Case { name: format!("relative reads in a waterfall, wave{lanes}"), wave64, waves: 1, lds: 1024, code: a.words(), input, expect, slots: vec![] }
}

/// Registers read by a loop's counter shifted (`v_movrels_b32` with M0 = counter x 4), as lighting
/// programs walk a table of four registers an entry, its length not a constant of the program. One
/// entry is written between two reads with the same M0: the second read finds the new value.
fn relative_reads_in_a_loop(wave64: bool) -> Case {
    const ENTRIES: u32 = 5;
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop3("v_mul_lo_u32", 3, &[L(100), V(2)], Mods::default());
    for k in 0..4 * ENTRIES as u16 {
        a.vop2("v_add_u32", 10 + k, I(k as i32), 3);
    }
    a.vop1("v_mov_b32", 5, I(ENTRIES as i32));
    a.vop1("v_readfirstlane_b32", 9, V(5));
    for d in 40..43 {
        a.vop1("v_mov_b32", d, I(0));
    }
    a.sop1("s_mov_b32", 8, I(0));
    let top = a.words().len();
    a.sop2("s_lshl_b32", 10, S(8), I(2));
    a.sop1("s_mov_b32", 124, S(10));
    a.vop1("v_movrels_b32", 30, V(10));
    a.vop1("v_movrels_b32", 31, V(13));
    a.vop2("v_add_u32", 13, L(1000), 13); // (entry 0's last register, in every round)
    a.vop1("v_movrels_b32", 32, V(13));
    for k in 0..3 {
        a.vop3("v_mul_lo_u32", 40 + k, &[I(3), V(40 + k)], Mods::default());
        a.vop2("v_add_u32", 40 + k, V(30 + k), 40 + k);
    }
    a.sop2("s_add_u32", 8, S(8), I(1));
    a.sopc("s_cmp_lt_u32", S(8), S(9));
    let back = top as i32 - (a.words().len() as i32 + 1);
    a.sopp("s_cbranch_scc1", back as i16 as u16);
    for k in 0..3 {
        store(&mut a, 40 + k, k as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 101).collect();
    let sum = |f: &dyn Fn(u32) -> u32| (0..ENTRIES).fold(0u32, |s, i| s * 3 + f(i));
    let mut expect: Vec<u32> = input.iter().map(|&x| sum(&|i| 100 * x + 4 * i)).collect();
    expect.extend(input.iter().map(|&x| sum(&|i| 100 * x + 4 * i + 3)));
    expect.extend(input.iter().map(|&x| sum(&|i| 100 * x + 4 * i + 3 + if i == 0 { 1000 } else { 0 })));
    Case { name: format!("relative reads by a loop's counter, wave{lanes}"), wave64, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// Scalar code between vector code that some lanes skip, in a program that counts a lane mask
/// (whole masks: lockstep or the wave as a subgroup): a scalar written between two vector
/// instructions is seen by the second and not by the first, and every lane sees it after.
fn scalars_between(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let exec = crate::OP_EXEC_LO;
    let mut a = Asm::new();
    prologue(&mut a);
    for v in 3..7 {
        a.vop1("v_mov_b32", v, I(9));
    }
    a.sop1("s_mov_b32", 30, I(1));
    a.vopc("v_cmp_gt_u32", I(50), 2);
    a.sop1(if wave64 { "s_and_saveexec_b64" } else { "s_and_saveexec_b32" }, 8, S(crate::OP_VCC_LO));
    a.vop2("v_add_u32", 3, S(30), 2); // input + 1
    a.sop1("s_mov_b32", 31, I(5)); // (read by nothing before it: may go first)
    a.vop2("v_add_u32", 4, S(31), 3); // input + 6
    a.sop2("s_add_u32", 30, S(30), I(6)); // (read before: may not)
    a.vop2("v_add_u32", 5, S(30), 4); // input + 13
    a.vop2("v_lshlrev_b32", 5, I(1), 5);
    a.sop1(if wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 32, S(exec));
    a.vop1("v_mov_b32", 6, S(32));
    a.vop2("v_add_u32", 6, S(31), 6);
    a.vop2("v_add_u32", 6, S(30), 6); // lanes on + 12
    a.sop1(&mask_op("s_mov", wave64), exec, S(8));
    a.sop2("s_add_u32", 33, S(30), S(31));
    a.vop1("v_mov_b32", 7, S(33)); // 12 in every lane
    for k in 0..5 {
        store(&mut a, 3 + k, k as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 101).collect();
    let on = input.iter().filter(|&&x| x < 50).count() as u32;
    let mut expect = Vec::new();
    for f in [|x: u32, _: u32| x + 1, |x, _| x + 6, |x, _| 2 * (x + 13), |_, on| on + 12] {
        expect.extend(input.iter().map(|&x| if x < 50 { f(x, on) } else { 9 }));
    }
    expect.extend(input.iter().map(|_| 12));
    Case { name: format!("scalars between vector code, wave{lanes}"), wave64, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

pub(super) fn all() -> Vec<Case> {
    let mut v = vec![swizzle(false), swizzle(true), writelane(), packed_constant(), compare_lg(), formatted_store(), early_end(), scratch()];
    v.extend([append_of_several_waves(false), append_of_several_waves(true), lds_between_waves(false), lds_between_waves(true)]);
    v.extend([scattered_stores(false), scattered_stores(true)]);
    v.push(exec_halves());
    v.extend([first_bit_of_a_number(false), first_bit_of_a_number(true)]);
    v.extend([lanes_of_both_halves(false), lanes_of_both_halves(true)]);
    v.push(sum_of_a_wave_in_part());
    v.extend([spills_and_waterfall(false), spills_and_waterfall(true)]);
    v.extend([relative_reads(false), relative_reads(true), relative_reads_in_a_loop(false), relative_reads_in_a_loop(true), scalars_between(false), scalars_between(true)]);
    for waves in [1, 4] {
        v.extend([swaps_between_lanes(false, waves), swaps_between_lanes(true, waves)]);
    }
    v.extend([waterfall_in_a_counting_wave(false), waterfall_in_a_counting_wave(true)]);
    for parts in [0b001, 0b010, 0b100, 0b111] {
        for mask in [0x7u64, 0x6, 0xF000_0000_0000_0000, 0] {
            v.push(stores_under_a_loaded_mask(mask, parts));
        }
    }
    for masks in STRAND_MASKS {
        v.extend([strand_mask(false, masks), strand_mask(true, masks)]);
    }
    v
}

/// Mask-word pairs of `strand_mask`: bits below and above 32 in each word.
const STRAND_MASKS: [[u64; 2]; 4] = [
    [0x8000_0001_8000_0001, 0x0000_0002_4000_0004],
    [u64::MAX, 0],
    [0, u64::MAX],
    [0xAAAA_AAAA_5555_5555, 0x0F0F_F0F0_00FF_FF00],
];

/// A hair solver's strand mask (the passes a title runs only in some frames): strand `s` goes on
/// when bit `s & 63` of mask word `s >> 6` is set. The word comes from a table by address (a
/// `global_load_dwordx2` off s[0:1] at offset 280, the word's byte offset in VADDR), the bit by a
/// 64-bit shift of 1 by the strand (`v_lshlrev_b64`, the count taken & 63), the halves ANDed, then
/// `v_cmp_eq_u64 vcc, 0` and a select into v21. Three passes: strands = lanes, lanes + 64, and the
/// input's. Slots per pass: the select, the AND's low and high halves, VCC_LO and VCC_HI as values
/// (VCC_HI preset to 0x5A5A: in wave32 the compare writes VCC_LO alone). The table sits at dword 70.
fn strand_mask(wave64: bool, masks: [u64; 2]) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let vcc = crate::OP_VCC_LO;
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop1("v_mov_b32", 4, I(0));
    for pass in 0..3u32 {
        match pass {
            0 => a.vop1("v_mov_b32", 19, V(0)),
            1 => a.vop2("v_add_u32", 19, I(64), 0),
            _ => a.vop1("v_mov_b32", 19, V(2)),
        }
        a.vop2("v_lshrrev_b32", 10, I(6), 19);
        a.vop3("v_lshlrev_b64", 8, &[V(19), I(1)], Mods::default());
        a.vop2("v_lshlrev_b32", 10, I(3), 10);
        a.global("global_load_dwordx2", 10, 10, 0, Some(0), 280);
        a.sopp("s_waitcnt", 0);
        a.vop2("v_and_b32", 8, V(10), 8);
        a.vop2("v_and_b32", 9, V(11), 9);
        a.sop1("s_mov_b32", vcc + 1, L(0x5A5A));
        a.vopc("v_cmp_eq_u64", I(0), 8);
        a.vop2("v_cndmask_b32", 21, I(1), 4); // vcc ? 0 : 1
        a.vop1("v_mov_b32", 22, Code(vcc));
        a.vop1("v_mov_b32", 23, Code(vcc + 1));
        for (k, r) in [21u16, 8, 9, 22, 23].into_iter().enumerate() {
            store(&mut a, r, pass * 5 + k as u32, lanes);
        }
    }
    a.end();
    let strands: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 128).collect();
    let mut input = vec![0u32; 74];
    input[..lanes as usize].copy_from_slice(&strands);
    for (k, m) in masks.iter().enumerate() {
        (input[70 + 2 * k], input[71 + 2 * k]) = (*m as u32, (*m >> 32) as u32);
    }
    // The rule.
    let mut expect = unwritten(15, lanes);
    for pass in 0..3u32 {
        let of = |l: u32| match pass {
            0 => l,
            1 => l + 64,
            _ => strands[l as usize],
        };
        let and = |l: u32| masks[(of(l) >> 6) as usize] & 1u64 << (of(l) & 63);
        let vmask: u64 = (0..lanes).filter(|&l| and(l) == 0).fold(0, |m, l| m | 1 << l);
        for l in 0..lanes {
            let at = |slot: u32| ((pass * 5 + slot) * lanes + l) as usize;
            let x = and(l);
            expect[at(0)] = (x != 0) as u32;
            expect[at(1)] = x as u32;
            expect[at(2)] = (x >> 32) as u32;
            expect[at(3)] = vmask as u32;
            expect[at(4)] = if wave64 { (vmask >> 32) as u32 } else { 0x5A5A };
        }
    }
    let name = format!("strand mask {:#x}/{:#x} (64-bit shift, AND, v_cmp_eq_u64), wave{lanes}", masks[0], masks[1]);
    Case { name, wave64, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// `s_buffer_load_dwordx2 s[8:9]` from the input, `n` dwords at dword `at`: the SMEM encoding
/// (SDATA s8.., SBASE s[0:3], no SOFFSET).
fn sload(a: &mut Asm, op: u32, sdata: u32, at: u32) {
    a.raw(&[0xF400_0000 | op << 18 | sdata << 6, 0xFA00_0000 | at * 4]);
}

/// A table writer's shape (whole groups were lost where the mask had lane 0 off): EXEC set
/// from a 64-bit mask the group loads with a scalar load, then, by `parts`, (a, bit 0) a branch
/// over the rest when EXEC is 0, (b, bit 1) the base offset loaded with a scalar load after the
/// EXEC write, (c, bit 2) the store's descriptor copied after it; each lane of the mask stores
/// `0x100 | lane` at dword base + its rank. Wave64; the interpreter gives the expected output.
fn stores_under_a_loaded_mask(mask: u64, parts: u32) -> Case {
    let lanes = 64;
    let mut a = Asm::new();
    sload(&mut a, 9, 8, 0); // s_buffer_load_dwordx2 s[8:9], s[0:3], 0
    a.sopp("s_waitcnt", 0);
    a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(8));
    let mut tail = Asm::new();
    if parts & 2 != 0 {
        sload(&mut tail, 8, 10, 2); // s_buffer_load_dword s10, s[0:3], 8
        tail.sopp("s_waitcnt", 0);
    } else {
        tail.sop1("s_mov_b32", 10, I(5));
    }
    let desc = if parts & 4 != 0 {
        tail.sop1("s_mov_b64", 20, S(4));
        tail.sop1("s_mov_b64", 22, S(6));
        20
    } else {
        4
    };
    rank(&mut tail, 1, 8, true);
    tail.vop2("v_add_u32", 1, S(10), 1);
    tail.vop2("v_lshlrev_b32", 1, I(2), 1);
    tail.vop2("v_or_b32", 3, L(0x100), 0);
    tail.mubuf("buffer_store_dword", 3, 1, desc, I(0), 0, true, false);
    if parts & 1 != 0 {
        a.sopp("s_cbranch_execz", tail.words().len() as u16);
    }
    a.raw(&tail.words());
    a.end();
    let input = vec![mask as u32, (mask >> 32) as u32, 5, 0];
    let name = format!("stores under a loaded mask {mask:#x}, {}{}{}", if parts & 1 != 0 { "execz " } else { "" }, if parts & 2 != 0 { "loaded offset " } else { "" }, if parts & 4 != 0 { "copied descriptor" } else { "" });
    let mut c = Case { name, wave64: true, waves: 1, lds: 0, code: a.words(), input, expect: unwritten(2, lanes), slots: vec![] };
    c.expect = super::run_emu(&c).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    // The rule itself, beside the interpreter: lane l of the mask at dword 5 + its rank.
    let mut want = unwritten(2, lanes);
    for (k, l) in (0..64).filter(|l| mask >> l & 1 != 0).enumerate() {
        want[5 + k] = 0x100 | l;
    }
    assert_eq!(c.expect, want, "{}: the interpreter against the rule", c.name);
    c
}

/// A waterfall in a program that also reads lane masks as values (so it runs with whole masks):
/// the first lane left gives an index (`v_readfirstlane`), the lanes holding it take it
/// (`v_cmpx_eq`), read a register by it (`v_movrels`), and clear themselves from a saved mask
/// (`s_andn2`, then EXEC from it, the loop on SCC); then each lane adds what it read to a counter
/// per index (`buffer_atomic_add`), and a compare's mask is ranked (`v_mbcnt`) and counted
/// (`s_bcnt1`). Table entry `i` holds 100 x input + i; the index is input & 3. Slots: the value
/// read, the rank among lanes with input < 50, their count; the four counters after them
/// (starting at UNWRITTEN). The interpreter gives the output, checked against those rules.
fn waterfall_in_a_counting_wave(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let (exec, vcc) = (crate::OP_EXEC_LO, crate::OP_VCC_LO);
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop3("v_mul_lo_u32", 3, &[L(100), V(2)], Mods::default());
    for k in 0..4 {
        a.vop2("v_add_u32", 10 + k, I(k as i32), 3);
    }
    a.vop2("v_and_b32", 4, I(3), 2);
    a.sop1(&mask_op("s_mov", wave64), 24, S(exec));
    a.sop1(&mask_op("s_mov", wave64), 26, S(exec));
    let top = a.words().len();
    a.vop1("v_readfirstlane_b32", 28, V(4));
    a.vopc("v_cmpx_eq_u32", S(28), 4);
    a.sop1("s_mov_b32", 124, S(28));
    a.vop1("v_movrels_b32", 7, V(10));
    a.sop2(&mask_op("s_andn2", wave64), 26, S(26), S(exec));
    a.sop1(&mask_op("s_mov", wave64), exec, S(26));
    let back = top as i32 - (a.words().len() as i32 + 1);
    a.sopp("s_cbranch_scc1", back as i16 as u16);
    a.sop1(&mask_op("s_mov", wave64), exec, S(24));
    a.vop2("v_lshlrev_b32", 3, I(2), 4);
    a.vop2("v_add_u32", 3, L(3 * lanes * 4), 3);
    a.mubuf("buffer_atomic_add", 7, 3, 4, I(0), 0, true, false);
    a.vopc("v_cmp_gt_u32", I(50), 2);
    rank(&mut a, 5, vcc, wave64);
    a.sop1(if wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 30, S(vcc));
    a.vop1("v_mov_b32", 6, S(30));
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    for (slot, v) in [7, 5, 6].into_iter().enumerate() {
        store(&mut a, v, slot as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| (l * 37 + 5) % 101).collect();
    let mut c = Case { name: format!("a waterfall in a wave that counts masks, wave{lanes}"), wave64, waves: 1, lds: 0, code: a.words(), input: input.clone(), expect: unwritten(4, lanes), slots: vec![] };
    c.expect = super::run_emu(&c).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    let mut want = unwritten(4, lanes);
    let small: Vec<u32> = (0..lanes).filter(|&l| input[l as usize] < 50).collect();
    for l in 0..lanes as usize {
        let x = input[l];
        want[l] = 100 * x + (x & 3);
        want[lanes as usize + l] = small.iter().filter(|&&m| (m as usize) < l).count() as u32;
        want[2 * lanes as usize + l] = small.len() as u32;
        let k = 3 * lanes as usize + (x & 3) as usize;
        want[k] = want[k].wrapping_add(100 * x + (x & 3));
    }
    assert_eq!(c.expect, want, "{}: the interpreter against the rule", c.name);
    c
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
    Case { name: "scratch memory per lane".into(), wave64: false, waves: 1, lds: 0, code: a.words(), input, expect, slots }
}

/// EXEC's operations for a wave's size: `s_<op>_b64` or `_b32`.
fn mask_op(op: &str, wave64: bool) -> String {
    format!("{op}_b{}", if wave64 { 64 } else { 32 })
}

/// v`dst` = this lane's rank among the lanes of the mask in s[`mask`].
fn rank(a: &mut Asm, dst: u16, mask: u16, wave64: bool) {
    a.vop3("v_mbcnt_lo_u32_b32", dst, &[S(mask), I(0)], Mods::default());
    if wave64 {
        a.vop3("v_mbcnt_hi_u32_b32", dst, &[S(mask + 1), V(dst)], Mods::default());
    }
}

/// s[12..] = the lowest lane of the mask in s[8..], as `s & -s`.
fn lowest_lane(a: &mut Asm, wave64: bool) {
    a.sop2("s_sub_u32", 12, I(0), S(8));
    if wave64 {
        a.sop2("s_subb_u32", 13, I(0), S(9));
    }
    a.sop2(&mask_op("s_and", wave64), 12, S(12), S(8));
}

/// Four waves append their items (the nonzero inputs) to one list: each wave counts its items'
/// mask, its lowest lane (`s & -s` of the saved, inverted mask of the others) adds the count with
/// one atomic, and every item takes the old count plus its rank. Each item adds 1 to the dword
/// at its place, so a place taken twice or left out shows. (An engine's free list of shadow
/// pages, filled so, held garbage where every lane elected itself.)
/// Slots 0..4: the list; 4..8: each lane's wave's count; then the list's count.
fn append_of_several_waves(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let threads = 4 * lanes;
    let exec = crate::OP_EXEC_LO;
    let mut a = Asm::new();
    prologue(&mut a);
    a.vopc("v_cmp_eq_u32", I(0), 2);
    a.sop1(&mask_op("s_not", wave64), 8, Code(crate::OP_VCC_LO));
    lowest_lane(&mut a, wave64);
    a.sop1(if wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 14, S(8));
    a.vop1("v_mov_b32", 3, S(14));
    a.vop1("v_mov_b32", 7, S(14));
    a.vop1("v_mov_b32", 4, L(threads * 8));
    a.sop1(&mask_op("s_mov", wave64), exec, S(12));
    a.mubuf("buffer_atomic_add", 3, 4, 4, I(0), 0, true, false);
    a.glc();
    a.sopp("s_waitcnt", 0);
    a.vop1("v_readfirstlane_b32", 15, V(3));
    a.sop1(&mask_op("s_mov", wave64), exec, S(8));
    rank(&mut a, 5, 8, wave64);
    // (The count starts at UNWRITTEN.)
    a.sop2("s_sub_u32", 15, S(15), L(UNWRITTEN));
    a.vop2("v_add_u32", 5, S(15), 5);
    a.vop2("v_lshlrev_b32", 5, I(2), 5);
    a.vop1("v_mov_b32", 6, I(1));
    a.mubuf("buffer_atomic_add", 6, 5, 4, I(0), 0, true, false);
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    store(&mut a, 7, 4, lanes);
    a.end();
    // (A different count in each wave.)
    let input: Vec<u32> = (0..threads).map(|t| (t % (t / lanes + 2) == 0) as u32).collect();
    let items: u32 = input.iter().sum();
    let mut expect = vec![UNWRITTEN; threads as usize * 2 + 1];
    expect[..items as usize].fill(UNWRITTEN + 1);
    for t in 0..threads {
        let w = (t / lanes * lanes) as usize;
        expect[(threads + t) as usize] = input[w..w + lanes as usize].iter().sum();
    }
    expect[threads as usize * 2] = UNWRITTEN + items;
    Case { name: format!("append of several waves, wave{lanes}"), wave64, waves: 4, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// One wave started with 11 of its lanes off, as by a dispatch sized in threads that ends inside its
/// workgroup: they store nothing, the masks, counts and ranks of EXEC are without them, they add
/// nothing in LDS and a backward permute reads 0 from them. The size in threads is beside the case.
/// (An engine's update of its ray-tracing boxes is dispatched so.)
/// Slots: EXEC's count; the lane's rank; the sum of the lanes' inputs, made in LDS; lane ^ 1's input.
fn started_in_part(wave64: bool) -> (Case, u32) {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let size = lanes - 11;
    let mut a = Asm::new();
    prologue(&mut a);
    a.sop1(&mask_op("s_mov", wave64), 8, Code(crate::OP_EXEC_LO));
    a.sop1(if wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 14, S(8));
    a.vop1("v_mov_b32", 3, S(14));
    store(&mut a, 3, 0, lanes);
    rank(&mut a, 5, 8, wave64);
    store(&mut a, 5, 1, lanes);
    a.vop1("v_mov_b32", 7, I(0));
    a.ds("ds_write_b32", 0, 7, 7, 0, 0);
    a.ds("ds_add_u32", 0, 7, 2, 0, 0);
    a.ds("ds_read_b32", 6, 7, 0, 0, 0);
    a.sopp("s_waitcnt", 0);
    store(&mut a, 6, 2, lanes);
    a.vop2("v_xor_b32", 8, I(1), 0);
    a.vop2("v_lshlrev_b32", 8, I(2), 8);
    a.ds("ds_bpermute_b32", 9, 8, 2, 0, 0);
    a.sopp("s_waitcnt", 0);
    store(&mut a, 9, 3, lanes);
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| 1000 + l * l).collect();
    let sum = input[..size as usize].iter().sum();
    let mut expect = unwritten(4, lanes);
    for l in 0..size {
        let other = if l ^ 1 < size { input[(l ^ 1) as usize] } else { 0 };
        for (slot, v) in [size, l, sum, other].into_iter().enumerate() {
            expect[slot * lanes as usize + l as usize] = v;
        }
    }
    let name = format!("a wave started in part, wave{lanes}");
    (Case { name, wave64, waves: 1, lds: 512, code: a.words(), input, expect, slots: vec![] }, size)
}

/// The cases dispatched with a size in threads, and that size.
pub(super) fn sized() -> Vec<(Case, u32)> {
    vec![started_in_part(false), started_in_part(true)]
}

/// Every lane of four waves stores runs of 1 to 4 dwords, a byte and a short at its own place, 29
/// dwords from its neighbour's: over several pages, across the ends of pages and of groups of 32
/// dwords. Whoever tracks what a program wrote must miss none of it, and the dwords between stay
/// as they were.
/// A wave of 64 whose EXEC is written a half at a time with no lane or all (review C33): each
/// 32-bit write changes its half's lanes alone. After each write every lane on stores its input.
fn exec_halves() -> Case {
    let mut a = Asm::new();
    prologue(&mut a);
    let (lo, hi) = (crate::OP_EXEC_LO, crate::OP_EXEC_HI);
    // (register, value, the halves on after it: bit 0 the lower.)
    let stages = [(lo, 0, 2), (hi, 0, 0), (lo, -1, 1), (hi, -1, 3), (hi, 0, 1), (lo, 0, 0), (hi, -1, 2)];
    let input: Vec<u32> = (100..164).collect();
    let mut expect = unwritten(stages.len() as u32, 64);
    for (slot, (reg, value, halves)) in stages.into_iter().enumerate() {
        a.sop1("s_mov_b32", reg, I(value));
        store(&mut a, 2, slot as u32, 64);
        for lane in 0..64 {
            if halves & (1 << (lane / 32)) != 0 {
                expect[slot * 64 + lane] = input[lane];
            }
        }
    }
    a.end();
    Case { name: "EXEC of a wave of 64 written a half at a time".into(), wave64: true, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// The first bit of a number as a lane (review C24): `s_ff1` of 32 is 5, of 0x900 is 8, and
/// every lane reads that lane's value; not the first lane of a mask, whatever the shape.
fn first_bit_of_a_number(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let mut a = Asm::new();
    prologue(&mut a);
    for (slot, number) in [32, 0x900].into_iter().enumerate() {
        a.sop1("s_mov_b32", 8, L(number));
        a.sop1("s_ff1_i32_b32", 9, S(8));
        a.vop3("v_readlane_b32", 10, &[V(2), S(9)], Mods::default());
        a.vop1("v_mov_b32", 3, S(10));
        store(&mut a, 3, slot as u32, lanes);
    }
    a.end();
    let input: Vec<u32> = (0..lanes).map(|l| 1000 + l).collect();
    let expect = [vec![1005; lanes as usize], vec![1008; lanes as usize]].concat();
    Case { name: format!("the first bit of a number as a lane, wave{lanes}"), wave64, waves: 1, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// Four waves of 64, each lane reading lanes 0, 31, 32 and 63 of its own wave (review C34);
/// `apart`: in a block the second wave's lanes do not run (its input is 0), so the workgroup's
/// invocations part and no exchange between barriers serves the reads.
fn lanes_of_both_halves(apart: bool) -> Case {
    let threads = 256u32;
    let input: Vec<u32> = (0..threads).map(|l| if apart && (64..128).contains(&l) { 0 } else { 1000 + l }).collect();
    let mut block = Asm::new();
    let mut expect = Vec::new();
    for (slot, lane) in [0u32, 31, 32, 63].into_iter().enumerate() {
        block.vop3("v_readlane_b32", 8, &[V(2), I(lane as i32)], Mods::default());
        block.vop1("v_mov_b32", 3, S(8));
        store(&mut block, 3, slot as u32, threads);
        expect.extend((0..threads).map(|l| if apart && (64..128).contains(&l) { UNWRITTEN } else { input[((l & !63) + lane) as usize] }));
    }
    let block = block.words();
    let mut a = Asm::new();
    prologue(&mut a);
    if apart {
        a.vopc("v_cmpx_lt_u32", I(0), 2);
        a.sopp("s_cbranch_execz", block.len() as u16);
    }
    a.raw(&block);
    a.end();
    Case { name: format!("lanes of both halves of a wave of 64 read, four waves{}", if apart { ", one not there" } else { "" }), wave64: true, waves: 4, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

/// Four waves of 64 each summing its lanes' inputs with EXEC widened (rows by DPP, across rows
/// by a permlane, the halves read at lanes 31 and 63 and added by a vector instruction: no
/// scalar result for `wavered`), some lanes off before: lanes 20-31 of the first wave (lane 31
/// among them), the whole third, lanes 40-63 of the fourth (a last wave in part). The lanes
/// that are off still relay the sums, as the hardware's do with EXEC widened (review C34).
fn sum_of_a_wave_in_part() -> Case {
    let threads = 256u32;
    let off = |l: u32| matches!(l, 20..=31 | 128..=191 | 232..=255);
    let input: Vec<u32> = (0..threads).map(|l| if off(l) { 0 } else { 1 + l * 3 }).collect();
    let mut block = Asm::new();
    block.sop1("s_orn2_saveexec_b64", crate::OP_VCC_LO, S(crate::OP_EXEC_LO));
    block.vop2("v_cndmask_b32", 8, I(0), 2);
    for shift in [1u32, 2, 4, 8] {
        // v_add_u32 v8, dpp(v8, row_shr:shift), v8, every row and bank.
        block.vop2("v_add_u32", 8, Code(250), 8);
        block.raw(&[0xFF00_0000 | (0x110 | shift) << 8 | 8]);
    }
    block.vop3("v_permlanex16_b32", 3, &[V(8), I(-1), I(-1)], Mods { opsel: 2, ..Mods::default() });
    block.vop2("v_add_u32", 8, V(8), 3);
    block.sop1("s_mov_b64", crate::OP_EXEC_LO, S(crate::OP_VCC_LO));
    block.vop3("v_readlane_b32", 8, &[V(8), I(31)], Mods::default());
    block.vop3("v_readlane_b32", 9, &[V(8), I(63)], Mods::default());
    block.vop1("v_mov_b32", 4, S(9));
    block.vop2("v_add_u32", 3, S(8), 4);
    store(&mut block, 3, 0, threads);
    let block = block.words();
    let mut a = Asm::new();
    prologue(&mut a);
    a.vopc("v_cmpx_lt_u32", I(0), 2);
    a.sopp("s_cbranch_execz", block.len() as u16);
    a.raw(&block);
    a.end();
    let expect = (0..threads).map(|l| if off(l) { UNWRITTEN } else { (l & !63..(l & !63) + 64).map(|k| input[k as usize]).sum() }).collect();
    Case { name: "a wave of 64 summed with lanes off, four waves".into(), wave64: true, waves: 4, lds: 0, code: a.words(), input, expect, slots: vec![] }
}

fn scattered_stores(wave64: bool) -> Case {
    const STRIDE: u32 = 29;
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let threads = 4 * lanes;
    let mut a = Asm::new();
    prologue(&mut a);
    a.vop1("v_mov_b32", 9, L(STRIDE * 4));
    a.vop2("v_mul_u32_u24", 3, V(0), 9);
    for k in 0..4 {
        a.vop2("v_add_u32", 4 + k, I(k as i32 * 16), 0); // v4..v7 = lane + 16 k
    }
    for (op, at) in [("buffer_store_dwordx4", 0), ("buffer_store_byte", 17), ("buffer_store_short", 22), ("buffer_store_dwordx2", 32), ("buffer_store_dwordx3", 48), ("buffer_store_dword", 64)] {
        a.mubuf(op, 4, 3, 4, I(0), at, true, false);
    }
    a.end();
    let mut expect = vec![UNWRITTEN; (STRIDE * threads) as usize];
    for t in 0..threads {
        let o = &mut expect[(t * STRIDE) as usize..];
        for (at, n) in [(0, 4), (8, 2), (12, 3), (16, 1)] {
            (0..n).for_each(|k| o[at + k] = t + 16 * k as u32);
        }
        o[4] = UNWRITTEN & !0xFF00 | (t & 0xFF) << 8;
        o[5] = UNWRITTEN & 0xFFFF | t << 16;
    }
    let name = format!("scattered stores, wave{lanes}");
    Case { name, wave64, waves: 4, lds: 0, code: a.words(), input: vec![0; threads as usize], expect, slots: vec![] }
}

/// Four waves pass their counts through LDS: each wave's lowest item writes its count, after an
/// s_barrier the first wave alone (a branch the others do not take) doubles the four counts in
/// place and reads them back with no barrier of its own (a wave's lanes run in lockstep), and
/// after a second s_barrier every lane reads its wave's. Also the upper half of each wave turned
/// on by a constant mask. (A library's running sum over 256 values has these steps.)
/// Slots 0..4: the doubled count; 4..8: 1 in the upper half; 8: the first wave's read back.
fn lds_between_waves(wave64: bool) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let threads = 4 * lanes;
    let exec = crate::OP_EXEC_LO;
    let mut a = Asm::new();
    prologue(&mut a);
    a.vopc("v_cmp_eq_u32", I(0), 2);
    a.sop1(&mask_op("s_not", wave64), 8, Code(crate::OP_VCC_LO));
    lowest_lane(&mut a, wave64);
    a.sop1(if wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }, 14, S(8));
    a.vop1("v_mov_b32", 3, S(14));
    a.vop2("v_lshrrev_b32", 4, I(if wave64 { 6 } else { 5 }), 0);
    a.vop2("v_lshlrev_b32", 4, I(2), 4); // the wave's LDS address
    a.sop1(&mask_op("s_mov", wave64), exec, S(12));
    a.ds("ds_write_b32", 0, 4, 3, 0, 0);
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    a.sopp("s_waitcnt", 0);
    a.sopp("s_barrier", 0);
    // The first wave.
    let mut first = Asm::new();
    first.vop2("v_and_b32", 8, I(3), 0);
    first.vop2("v_lshlrev_b32", 8, I(2), 8); // lanes 0-3 (and by fours): the counts' addresses
    first.vopc("v_cmp_gt_u32", I(4), 0);
    first.sop1(&mask_op("s_mov", wave64), exec, Code(crate::OP_VCC_LO));
    first.ds("ds_read_b32", 9, 8, 0, 0, 0);
    first.sopp("s_waitcnt", 0);
    first.vop2("v_add_u32", 9, V(9), 9);
    first.ds("ds_write_b32", 0, 8, 9, 0, 0);
    first.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    first.ds("ds_read_b32", 10, 8, 0, 0, 0);
    first.sopp("s_waitcnt", 0);
    store(&mut first, 10, 8, lanes);
    let first = first.words();
    a.vopc("v_cmp_gt_u32", L(lanes), 0);
    a.sop1(&mask_op("s_mov", wave64), exec, Code(crate::OP_VCC_LO));
    a.sopp("s_cbranch_execz", first.len() as u16);
    a.raw(&first);
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    a.sopp("s_waitcnt", 0);
    a.sopp("s_barrier", 0);
    a.ds("ds_read_b32", 5, 4, 0, 0, 0);
    a.sopp("s_waitcnt", 0);
    store(&mut a, 5, 0, lanes);
    let half = lanes / 2;
    a.vop1("v_mov_b32", 6, I(0));
    a.sop2(&mask_op("s_bfm", wave64), exec, I(half as i32), I(half as i32));
    a.vop1("v_mov_b32", 6, I(1));
    a.sop1(&mask_op("s_mov", wave64), exec, I(-1));
    store(&mut a, 6, 4, lanes);
    a.end();
    let input: Vec<u32> = (0..threads).map(|t| (t % (t / lanes + 2) == 1) as u32).collect();
    let count = |w: u32| input[(w * lanes) as usize..((w + 1) * lanes) as usize].iter().sum::<u32>();
    let mut expect: Vec<u32> = (0..threads).map(|t| 2 * count(t / lanes)).collect();
    expect.extend((0..threads).map(|t| (t % lanes >= half) as u32));
    expect.extend((0..lanes).map(|l| 2 * count(l & 3)));
    Case { name: format!("LDS between several waves, wave{lanes}"), wave64, waves: 4, lds: 512, code: a.words(), input, expect, slots: vec![] }
}
