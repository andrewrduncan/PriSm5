//! Conformance cases: small compute programs with inputs and the outputs the hardware gives.
//!
//! Each case runs one workgroup of one wave (32 or 64 lanes). User SGPRs s[0:3] hold the V# of the
//! input buffer and s[4:7] the V# of the output buffer (raw dword buffers); v0 is the lane. The
//! output starts filled with `UNWRITTEN`. Outputs are laid out by slot: dword `slot * lanes + lane`.
//!
//! The expected outputs come from the rules in this file (each documented with what the hardware
//! does), not from running anything: the interpreter (`run_emu`, the unit tests below) and the GPU
//! path (`prism5 --conformance`, `gpu::rundispatch`) are both checked against them.

use crate::asm::{Asm, Mods, Src::*};
use crate::emu::{Env, Group, Launch};

/// What an output dword holds before the program runs.
pub const UNWRITTEN: u32 = 0xDEAD_BEEF;

/// Where the runners place the buffers (any addresses work: user data carries them).
pub const INPUT_BASE: u64 = 0x1_0000_0000;
pub const OUTPUT_BASE: u64 = 0x2_0000_0000;

pub struct Case {
    pub name: &'static str,
    pub wave64: bool,
    pub code: Vec<u32>,
    pub input: Vec<u32>,
    /// The expected output buffer (its length is the output's).
    pub expect: Vec<u32>,
}

impl Case {
    pub fn lanes(&self) -> u32 {
        if self.wave64 { 64 } else { 32 }
    }

    /// COMPUTE_PGM_RSRC2: 8 user SGPRs, lane ids in v0 only.
    pub fn rsrc2(&self) -> u32 {
        8 << 1
    }

    /// The user data for buffers at `input` and `output`.
    pub fn user_data(&self, input: u64, output: u64) -> Vec<u32> {
        let mut u = raw_buffer(input, self.input.len() as u32 * 4).to_vec();
        u.extend(raw_buffer(output, self.expect.len() as u32 * 4));
        u
    }
}

/// A raw dword buffer's V#: base, no stride, `bytes` records, DST_SEL XYZW, FORMAT 32_FLOAT,
/// RESOURCE_LEVEL 1, OOB_SELECT 3 (raw: out-of-range bytes by offset).
pub fn raw_buffer(base: u64, bytes: u32) -> [u32; 4] {
    let dst_sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, dst_sel | 22 << 12 | 1 << 24 | 3 << 28]
}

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
    Case { name: if wave64 { "ds_swizzle wave64" } else { "ds_swizzle wave32" }, wave64, code: a.words(), input, expect }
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
    Case { name: "v_writelane wraps at the wave size", wave64: false, code: a.words(), input, expect }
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
    Case { name: "v_cmp_lg_f32 with NaNs", wave64: false, code, input, expect }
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
    Case { name: "formatted stores saturate", wave64: false, code: a.words(), input, expect }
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
fn early_end() -> Case {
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
    Case { name: "branch past an early s_endpgm", wave64: false, code, input, expect: vec![2; lanes as usize] }
}

/// Every case.
pub fn cases() -> Vec<Case> {
    vec![swizzle(false), swizzle(true), writelane(), compare_lg(), formatted_store(), early_end()]
}

/// The interpreter's run of `case`: the output buffer.
pub fn run_emu(case: &Case) -> Result<Vec<u32>, String> {
    struct Mem {
        input: Vec<u8>,
        output: Vec<u8>,
    }
    impl Mem {
        fn at(&mut self, addr: u64, len: usize) -> Option<&mut [u8]> {
            for (base, buf) in [(INPUT_BASE, &mut self.input), (OUTPUT_BASE, &mut self.output)] {
                if addr >= base && addr + len as u64 <= base + buf.len() as u64 {
                    let o = (addr - base) as usize;
                    return Some(&mut buf[o..o + len]);
                }
            }
            None
        }
    }
    impl Env for Mem {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
            match self.at(addr, out.len()) {
                Some(b) => {
                    out.copy_from_slice(b);
                    true
                }
                None => false,
            }
        }
        fn write(&mut self, addr: u64, data: &[u8]) {
            if let Some(b) = self.at(addr, data.len()) {
                b.copy_from_slice(data);
            }
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut mem = Mem { input: bytes(&case.input), output: bytes(&vec![UNWRITTEN; case.expect.len()]) };
    let prog = crate::decode_program(&case.code).map_err(|e| e.0)?;
    let launch = Launch {
        wave64: case.wave64,
        local_size: [case.lanes(), 1, 1],
        rsrc2: case.rsrc2(),
        user: case.user_data(INPUT_BASE, OUTPUT_BASE),
        group: [0; 3],
        lds_bytes: 0,
        code_base: 0,
        probe: None,
    };
    Group::new(&prog, &mut mem, launch).run(1_000_000)?;
    Ok(mem.output.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// The first difference between `got` and the case's expected output, as a message.
pub fn check(case: &Case, got: &[u32]) -> Result<(), String> {
    let lanes = case.lanes() as usize;
    match case.expect.iter().zip(got).position(|(e, g)| e != g) {
        None if got.len() == case.expect.len() => Ok(()),
        None => Err(format!("{}: {} output dwords, expected {}", case.name, got.len(), case.expect.len())),
        Some(i) => Err(format!("{}: slot {} lane {} is {:#010x}, expected {:#010x}", case.name, i / lanes, i % lanes, got[i], case.expect[i])),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn interpreter_conforms() {
        let failures: Vec<String> = super::cases().iter().filter_map(|c| super::run_emu(c).and_then(|o| super::check(c, &o)).err()).collect();
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
