//! Generated cases of lane masks: compares, the scalar code that combines their masks, selects
//! by them, the condition code read by vector code, EXEC saved, narrowed and given back, and
//! forward branches over all of it, in a random order from a seed. The interpreter gives what
//! each must store. (Written after a hoisted scalar compare overtook a read of the condition
//! code in a title's programs: no hand-written case had the order.)

use super::{Case, UNWRITTEN};
use crate::asm::{Asm, Mods, Src, Src::*};
use crate::{OP_EXEC_LO, OP_SCC, OP_VCC_LO};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u32) as usize]
    }
}

/// Data VGPRs, mask SGPR pairs and data SGPRs of a generated program (v1, v2: the prologue's;
/// v9: an address or a value to store; v10, v11: floats; s8-s16: EXEC saved; s0-s7: the buffers).
const DATA: [u16; 6] = [3, 4, 5, 6, 7, 8];
const MASKS: [u16; 3] = [20, 22, 24];
const SCALARS: [u16; 4] = [30, 31, 32, 33];
/// Output slots: the registers, the masks, the condition code and a count at the end; then the
/// stores of the middle.
const SLOTS: u32 = 12;
const STORES: u32 = 8;
const FLOAT_COMPARES: [&str; 12] = [
    "v_cmp_lt_f32", "v_cmp_eq_f32", "v_cmp_le_f32", "v_cmp_gt_f32", "v_cmp_lg_f32", "v_cmp_ge_f32", "v_cmp_o_f32", "v_cmp_u_f32", "v_cmp_nge_f32", "v_cmp_nlg_f32", "v_cmp_neq_f32",
    "v_cmp_nlt_f32",
];
const COMPARES: [&str; 6] = ["v_cmp_gt_u32", "v_cmp_lt_u32", "v_cmp_ge_u32", "v_cmp_le_u32", "v_cmp_eq_u32", "v_cmp_lg_u32"];

struct Gen {
    rng: Rng,
    wave64: bool,
    /// Masks are also counted (`s_bcnt1_i32`): a mask read as a value.
    values: bool,
    kinds: u32,
    threads: u32,
    /// Output slots stored to in the middle of the program, of [`STORES`].
    stored: u32,
}

impl Gen {
    fn m(&self, op: &str) -> String {
        format!("{op}_b{}", if self.wave64 { 64 } else { 32 })
    }
    fn data(&mut self) -> u16 {
        self.rng.pick(&DATA)
    }
    /// A vector instruction's first source: a VGPR, a data SGPR, a constant or the condition code.
    fn source(&mut self) -> Src {
        match self.rng.below(8) {
            0..=2 => V(self.data()),
            3 | 4 => S(self.rng.pick(&SCALARS)),
            5 => I(self.rng.below(40) as i32),
            6 => V(2),
            _ => Code(OP_SCC),
        }
    }
    /// A mask to read: one of the pairs, VCC or EXEC.
    fn mask(&mut self) -> Src {
        match self.rng.below(6) {
            0 => Code(OP_VCC_LO),
            1 => Code(OP_EXEC_LO),
            _ => S(self.rng.pick(&MASKS)),
        }
    }
    /// What a compare is against: small numbers (the inputs are below 128) or a register.
    fn against(&mut self) -> Src {
        match self.rng.below(4) {
            0 => S(self.rng.pick(&SCALARS)),
            1 => V(self.data()),
            _ => I(self.rng.below(64) as i32),
        }
    }
    fn steps(&mut self, a: &mut Asm, n: u32, depth: u32) {
        for _ in 0..n {
            self.step(a, depth);
        }
    }
    fn step(&mut self, a: &mut Asm, depth: u32) {
        // (No part of the lanes or branch more than two deep: a load, a store or a first lane.)
        let kind = self.rng.below(32);
        let kind = if depth >= 2 && (16..20).contains(&kind) { kind + 4 } else { kind };
        // (Loops are not nested, nor inside a part of the lanes: a sum there.)
        let kind = if depth > 0 && (24..26).contains(&kind) { 0 } else { kind };
        // (Reads of a mask as a number only in a counted case.)
        let kind = if !self.values && matches!(kind, 27 | 28 | 30 | 31) { 0 } else { kind };
        // (`DS_CONF_MASK_KINDS`, diagnosis: a bit per kind of step; one left out is a sum.)
        let kind = if self.kinds >> kind & 1 != 0 { kind } else { 0 };
        match kind {
            0..=3 => {
                let name = self.rng.pick(&["v_add_u32", "v_xor_b32", "v_and_b32", "v_or_b32", "v_sub_u32"]);
                let (d, s, v) = (self.data(), self.source(), self.data());
                a.vop2(name, d, s, v);
            }
            4 => {
                let (name, s, v) = (self.rng.pick(&COMPARES), self.against(), self.rng.pick(&[2, 3, 4, 5]));
                a.vopc(name, s, v);
            }
            5 | 6 => {
                let (name, d, s, v) = (self.rng.pick(&COMPARES), self.rng.pick(&MASKS), self.against(), self.rng.pick(&[2, 3, 4, 5]));
                a.vop3(name, d, &[s, V(v)], Mods::default());
            }
            7 | 8 => {
                let name = self.rng.pick(&["s_and", "s_or", "s_xor", "s_andn2", "s_orn2", "s_nand", "s_nor", "s_xnor"]);
                let d = if self.rng.below(5) == 0 { OP_VCC_LO } else { self.rng.pick(&MASKS) };
                let (x, y) = (self.mask(), self.mask());
                a.sop2(&self.m(name), d, x, y);
            }
            9 => {
                let (d, s, v) = (self.data(), self.source(), self.data());
                a.vop2("v_cndmask_b32", d, s, v);
            }
            10 | 11 => {
                let (d, x, y, m) = (self.data(), V(self.data()), V(self.data()), self.mask());
                a.vop3("v_cndmask_b32", d, &[x, y, m], Mods::default());
            }
            12 => {
                let name = self.rng.pick(&["s_cmp_lt_u32", "s_cmp_eq_u32", "s_cmp_gt_u32", "s_bitcmp1_b32", "s_bitcmp0_b32"]);
                let (s, n) = (self.rng.pick(&SCALARS), self.rng.below(24) as i32);
                a.sopc(name, S(s), I(n));
            }
            13 | 14 => {
                let (d, s, n) = (self.rng.pick(&SCALARS), self.rng.pick(&SCALARS), self.rng.below(9) as i32 + 1);
                match self.rng.below(4) {
                    0 => a.sop1("s_mov_b32", d, I(n)),
                    1 => a.sop2("s_add_u32", d, S(s), I(n)),
                    2 => a.sop2("s_xor_b32", d, S(s), I(n)),
                    _ => a.sop2("s_cselect_b32", d, S(s), I(n)),
                }
            }
            15 => {
                if self.values {
                    let (d, m) = (self.rng.pick(&SCALARS), self.mask());
                    a.sop1(&format!("s_bcnt1_i32_b{}", if self.wave64 { 64 } else { 32 }), d, m);
                } else {
                    let (d, v) = (self.data(), self.data());
                    a.vop2("v_lshlrev_b32", d, I(1), v);
                }
            }
            // A part of the lanes: EXEC saved, narrowed by a mask or a compare, and given back.
            16 | 17 => {
                if self.rng.below(3) == 0 {
                    a.sop1(&self.m("s_mov"), 8 + 2 * depth as u16, Code(OP_EXEC_LO));
                    let (name, s, v) = (self.rng.pick(&COMPARES).replace("v_cmp_", "v_cmpx_"), self.against(), self.rng.pick(&[2, 3, 4, 5]));
                    a.vopc(&name, s, v);
                } else {
                    let m = self.mask();
                    let name = self.rng.pick(&["s_and_saveexec", "s_andn2_saveexec"]);
                    a.sop1(&self.m(name), 8 + 2 * depth as u16, m);
                }
                let n = 2 + self.rng.below(5);
                self.steps(a, n, depth + 1);
                if self.rng.below(2) == 0 {
                    a.sop1(&self.m("s_mov"), OP_EXEC_LO, S(8 + 2 * depth as u16));
                } else {
                    a.sop2(&self.m("s_or"), OP_EXEC_LO, Code(OP_EXEC_LO), S(8 + 2 * depth as u16));
                }
            }
            // A load from the input at an address of the lane's own making.
            20 | 23 => {
                let (d, v) = (self.data(), self.data());
                a.vop2("v_and_b32", 9, I(31), v);
                a.vop2("v_lshlrev_b32", 9, I(2), 9);
                a.mubuf("buffer_load_dword", d, 9, 0, I(0), 0, true, false);
                a.sopp("s_waitcnt", 0);
            }
            // A store by the lanes that are on, to a slot of its own.
            21 => {
                if self.stored < STORES {
                    let v = self.data();
                    a.mubuf("buffer_store_dword", v, 1, 4, I(0), ((SLOTS + self.stored) * self.threads * 4) as u16, true, false);
                    self.stored += 1;
                }
            }
            22 => {
                let (d, v) = (self.rng.pick(&SCALARS), self.data());
                a.vop1("v_readfirstlane_b32", d, V(v));
            }
            // A waterfall: the lanes with the first lane's value run the steps together, then the
            // lanes with the next one's, until none is left.
            24 => {
                let v = self.rng.pick(&[2, 3, 4, 5]);
                a.sop1(&self.m("s_mov"), 14, Code(OP_EXEC_LO));
                a.sop1(&self.m("s_mov"), 16, Code(OP_EXEC_LO));
                let top = a.words().len() as i32;
                a.vop1("v_readfirstlane_b32", 35, V(v));
                a.vopc("v_cmpx_eq_u32", S(35), v);
                let n = 1 + self.rng.below(4);
                self.steps(a, n, 2);
                a.sop2(&self.m("s_andn2"), 16, S(16), Code(OP_EXEC_LO));
                a.sop1(&self.m("s_mov"), OP_EXEC_LO, S(16));
                a.sopp("s_cbranch_execnz", (top - (a.words().len() as i32 + 1)) as i16 as u16);
                a.sop1(&self.m("s_mov"), OP_EXEC_LO, S(14));
            }
            // A loop of at most three rounds that lanes leave by a compare.
            25 => {
                a.sop1(&self.m("s_mov"), 14, Code(OP_EXEC_LO));
                a.sop1("s_mov_b32", 34, I(3));
                let top = a.words().len() as i32;
                let n = 1 + self.rng.below(4);
                self.steps(a, n, 2);
                let (name, s, v) = (self.rng.pick(&COMPARES), self.against(), self.rng.pick(&[2, 3, 4, 5]));
                a.vopc(name, s, v);
                a.sop2(&self.m("s_andn2"), OP_EXEC_LO, Code(OP_EXEC_LO), Code(OP_VCC_LO));
                a.sopp("s_cbranch_scc0", 3);
                a.sop2("s_sub_u32", 34, S(34), I(1));
                a.sopc("s_cmp_lg_u32", S(34), I(0));
                a.sopp("s_cbranch_scc1", (top - (a.words().len() as i32 + 1)) as i16 as u16);
                a.sop1(&self.m("s_mov"), OP_EXEC_LO, S(14));
            }
            // A compare of floats, some of them NaN, into a mask or VCC.
            26 => {
                let name = self.rng.pick(&FLOAT_COMPARES);
                if self.rng.below(3) == 0 {
                    a.vopc(name, V(10), 11);
                } else {
                    let d = self.rng.pick(&MASKS);
                    let (x, y) = if self.rng.below(2) == 0 { (10, 11) } else { (11, 10) };
                    a.vop3(name, d, &[V(x), V(y)], Mods::default());
                }
            }
            // The first lane of a mask, as a number (-1: none).
            27 => {
                let (d, m) = (self.rng.pick(&SCALARS), self.mask());
                a.sop1(&format!("s_ff1_i32_b{}", if self.wave64 { 64 } else { 32 }), d, m);
            }
            // A lane's rank among the lanes of a mask.
            28 => {
                let (d, m) = (self.data(), self.rng.pick(&MASKS));
                a.vop3("v_mbcnt_lo_u32_b32", d, &[S(m), I(0)], Mods::default());
                if self.wave64 {
                    a.vop3("v_mbcnt_hi_u32_b32", d, &[S(m + 1), V(d)], Mods::default());
                }
            }
            // A sum that takes VCC's bits as carries in and leaves its carries out there.
            29 => {
                let (d, x, y) = (self.data(), self.data(), self.data());
                a.vop2("v_addc_co_u32", d, V(x), y);
            }
            // One lane's value, by its number.
            30 => {
                let (d, v, lane) = (self.rng.pick(&SCALARS), self.data(), self.rng.below(32) as i32);
                a.vop3("v_readlane_b32", d, &[V(v), I(lane)], Mods::default());
            }
            // A mask shifted as a number.
            31 => {
                let (d, m, n) = (self.rng.pick(&SCALARS), self.rng.pick(&MASKS), self.rng.below(31) as i32 + 1);
                let name = self.rng.pick(&["s_lshr_b32", "s_lshl_b32"]);
                a.sop2(name, d, S(m), I(n));
            }
            // A forward branch over a few steps.
            _ => {
                let mut body = Asm::new();
                let n = 1 + self.rng.below(4);
                self.steps(&mut body, n, depth + 1);
                let name = self.rng.pick(&["s_cbranch_vccz", "s_cbranch_vccnz", "s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_execz"]);
                let w = body.words();
                a.sopp(name, w.len() as u16);
                a.raw(&w);
            }
        }
    }
}

fn case(seed: u64, wave64: bool, values: bool, waves: u32) -> Case {
    let lanes: u32 = if wave64 { 64 } else { 32 };
    let threads = lanes * waves;
    let var = |name: &str, or: u32| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let mut g = Gen { rng: Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1), wave64, values, kinds: var("DS_CONF_MASK_KINDS", u32::MAX), threads, stored: 0 };
    let mut a = Asm::new();
    // v1 = lane * 4, v2 = input[lane].
    a.vop2("v_lshlrev_b32", 1, I(2), 0);
    a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
    a.sopp("s_waitcnt", 0);
    for (k, &v) in DATA.iter().enumerate() {
        a.vop3("v_mul_lo_u32", v, &[V(2), L(2 * k as u32 + 3)], Mods::default());
        a.vop2("v_and_b32", v, L(127), v);
    }
    for (k, &s) in SCALARS.iter().enumerate() {
        a.sop1("s_mov_b32", s, I(11 * k as i32 + 5));
    }
    for (k, &m) in MASKS.iter().enumerate() {
        a.vop3(COMPARES[k], m, &[I(20 * k as i32 + 30), V(DATA[k])], Mods::default());
    }
    // (v10, v11: floats of the first registers, v11 a NaN in the lanes of the first mask.)
    a.vop1("v_cvt_f32_u32", 10, V(DATA[0]));
    a.vop1("v_cvt_f32_u32", 11, V(DATA[1]));
    a.vop3("v_cndmask_b32", 11, &[V(11), L(0x7fc0_0000), S(MASKS[0])], Mods::default());
    a.vopc("v_cmp_gt_u32", I(40), 2);
    a.sopc("s_cmp_lt_u32", S(30), I(9));
    // (`DS_CONF_MASK_STEPS`, diagnosis: the first steps alone.)
    let n = (18 + g.rng.below(14)).min(var("DS_CONF_MASK_STEPS", u32::MAX));
    g.steps(&mut a, n, 0);
    // Every lane stores its registers and, as 0 or 1, its bit of each mask.
    a.sop1(&g.m("s_mov"), OP_EXEC_LO, I(-1));
    let store = |a: &mut Asm, v: u16, slot: usize| a.mubuf("buffer_store_dword", v, 1, 4, I(0), (slot as u32 * threads * 4) as u16, true, false);
    for (k, &v) in DATA.iter().enumerate() {
        store(&mut a, v, k);
    }
    let masks = [S(MASKS[0]), S(MASKS[1]), S(MASKS[2]), Code(OP_VCC_LO)];
    for (k, &m) in masks.iter().enumerate() {
        a.vop3("v_cndmask_b32", 9, &[I(0), I(1), m], Mods::default());
        store(&mut a, 9, DATA.len() + k);
    }
    a.vop1("v_mov_b32", 9, Code(OP_SCC));
    store(&mut a, 9, DATA.len() + masks.len());
    // (A counted case counts a mask here whatever its steps were: it reads mask values.)
    if values {
        a.sop1(&format!("s_bcnt1_i32_b{lanes}"), 30, S(MASKS[0]));
        a.vop1("v_mov_b32", 9, S(30));
        store(&mut a, 9, DATA.len() + masks.len() + 1);
    }
    a.end();
    let slots = (SLOTS + STORES) as usize;
    assert_eq!(DATA.len() + masks.len() + 2, SLOTS as usize);
    let input: Vec<u32> = (0..threads).map(|l| (l * 37 + seed as u32 * 11 + 5) % 101).collect();
    let name = format!("masks {seed}{}, wave{lanes}{}", if values { " counted" } else { "" }, if waves > 1 { format!(" x {waves}") } else { String::new() });
    let mut c = Case { name, wave64, waves, lds: 0, code: a.words(), input, expect: vec![UNWRITTEN; slots * threads as usize], slots: vec![] };
    c.expect = super::run_emu(&c).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    c
}

/// The generated cases. By default ten seeds with their masks counted (whole masks: every such
/// case passes on a card), each for both wave sizes, the last two in two waves.
/// `DS_CONF_MASK_SEEDS=n` (diagnosis): n seeds, every fourth counted and every eighth in two
/// waves; the others are translated with each lane a wave of its own where nothing reads a mask
/// value, and the programs are not all of the forms that holds for (a branch on VCC over vector
/// code). `DS_CONF_MASK_VALUES=1`: every one counted, `=2` in two waves.
pub fn cases() -> Vec<Case> {
    let var = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let mut v = Vec::new();
    let Some(seeds) = var("DS_CONF_MASK_SEEDS") else {
        for seed in 1..=10 {
            for wave64 in [false, true] {
                v.push(case(seed, wave64, true, if seed > 8 { 2 } else { 1 }));
            }
        }
        return v;
    };
    let all = var("DS_CONF_MASK_VALUES").unwrap_or(0);
    for seed in 1..=seeds {
        for wave64 in [false, true] {
            v.push(case(seed, wave64, seed % 4 == 0 || all != 0, if seed % 8 == 3 || all == 2 { 2 } else { 1 }));
        }
    }
    v
}
