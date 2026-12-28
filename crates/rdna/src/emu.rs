//! Reference interpreter of gfx10 compute programs, for validating the
//! SPIR-V translation (`translate`).
//!
//! It runs one workgroup with hardware semantics: the lanes of a wave execute
//! in lockstep under a real EXEC mask, scalar registers exist once per wave,
//! compare results are lane masks, LDS is shared by the waves and s_barrier
//! synchronizes them (waves run in turn between barriers, which is one valid
//! hardware interleaving). Memory and images go through [`Env`]; nothing here
//! touches guest memory directly. Unsupported instructions stop the group
//! with an error rather than guessing.
//!
//! Semantics follow the "RDNA 1.0" Instruction Set Architecture reference
//! guide (AMD, 2020); they are implemented independently of the translator so
//! that the two can be compared.

use crate::format::{self, Num};
use crate::{bits, Enc, Ext, Inst};
use crate::HashMap;

/// Memory, image and logging services for an emulated workgroup.
pub trait Env {
    /// Guest memory read; false when unmapped (the bytes are then zero).
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool;
    fn write(&mut self, addr: u64, data: &[u8]);
    /// Raw texel bits (little-endian dwords) of image `t` at (x, y, z/layer)
    /// of mip `level`; None outside the image or when unavailable.
    fn texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32) -> Option<[u32; 4]>;
    fn store_texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32, raw: [u32; 4]);
}

/// Dispatch parameters of a workgroup.
#[derive(Clone, Debug)]
pub struct Launch {
    pub wave64: bool,
    pub local_size: [u32; 3],
    /// COMPUTE_PGM_RSRC2 (user SGPR count, TGID enables, TG_SIZE, TIDIG count).
    pub rsrc2: u32,
    pub user: Vec<u32>,
    pub group: [u32; 3],
    /// The dispatch's size in threads (USE_THREAD_DIMENSIONS; 0: no limit in that dimension):
    /// lanes past it start with their EXEC bit off.
    pub threads: [u32; 3],
    /// LDS bytes.
    pub lds_bytes: u32,
    /// Address of the program (s_getpc_b64).
    pub code_base: u64,
    /// COMPUTE_PGM_RSRC1's FLOAT_MODE (the titles' 0xC0: f32 denormals flushed in inputs and
    /// results, f16 / f64 kept). Bits [5:4], the f32 denormal mode: 0 flushes both, 3 keeps both.
    pub float_mode: u32,
    /// Debugging, as `translate::Spec::probe`: (pc, vgpr): the VGPR's value
    /// after the instruction at pc replaces the data of every store.
    pub probe: Option<(u32, u32)>,
}

/// `x` with a denormal flushed to a zero of its sign when `flush`.
fn ftz(flush: bool, x: f32) -> f32 {
    if flush && x.is_subnormal() { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}

const VCC: usize = 106;
const M0: usize = 124;
const EXEC: usize = 126;

struct Wave {
    s: [u32; 128],
    v: Vec<[u32; 64]>,
    probe: [u32; 64],
    scc: bool,
    pc: usize,
    done: bool,
    at_barrier: bool,
    id: u32,
}

impl Wave {
    fn exec(&self) -> u64 {
        self.s[EXEC] as u64 | (self.s[EXEC + 1] as u64) << 32
    }
    fn set_exec(&mut self, m: u64) {
        self.s[EXEC] = m as u32;
        self.s[EXEC + 1] = (m >> 32) as u32;
    }
    fn s64(&self, r: usize) -> u64 {
        self.s[r] as u64 | (self.s[(r + 1).min(127)] as u64) << 32
    }
    fn set_s64(&mut self, r: usize, x: u64) {
        if r < 128 && r != 125 {
            self.s[r] = x as u32;
            if r + 1 < 128 {
                self.s[r + 1] = (x >> 32) as u32;
            }
        }
    }
    /// A lane mask from a compare or a carry: one SGPR in a wave of 32 (the next one is
    /// another value's), a pair in a wave of 64.
    fn set_mask(&mut self, r: usize, x: u64, lanes: usize) {
        if lanes > 32 { self.set_s64(r, x) } else { self.set_s(r, x as u32) }
    }
    fn set_s(&mut self, r: usize, x: u32) {
        if r < 128 && r != 125 {
            self.s[r] = x;
        }
    }
}

/// Decoded vector operands (VOP1/2/C/3, SDWA/DPP extensions).
struct Vop {
    dst: u16,
    src: [u16; 3],
    abs: u32,
    neg: u32,
    clamp: bool,
    omod: u32,
    opsel: u32,
    sdst: u16,
    vop3: bool,
    /// SDWA: (dst_sel, dst_unused, src_sel[2], sext[2]).
    sdwa: Option<(u32, u32, [u32; 2], [bool; 2])>,
    /// DPP16 control dword / DPP8 selects.
    dpp16: Option<u32>,
    dpp8: Option<(u32, bool)>,
    /// f32 denormals flushed in inputs and results (`Launch::float_mode`).
    ftz: bool,
}

pub struct Group<'a, E: Env> {
    code: &'a [Inst],
    index: HashMap<u32, usize>,
    env: &'a mut E,
    lds: Vec<u8>,
    /// The global data share (`translate::GDS_BYTES`), zero at the start: GDS instructions use it
    /// with M0's allocation (`gds_address`), as the translator does.
    pub gds: Vec<u8>,
    waves: Vec<Wave>,
    /// Each lane's scratch memory (SCRATCH instructions), by (wave, lane): the translator's
    /// `translate::SCRATCH_DWORDS` dwords, zero at the start.
    scratch: HashMap<(usize, usize), Vec<u32>>,
    lanes: usize,
    launch: Launch,
    /// Executed instructions (all waves), for limits and statistics.
    pub steps: u64,
    /// Optional per-instruction trace callback input: (wave, pc).
    pub trace: Option<Box<dyn FnMut(u32, &Inst, &[u32; 128], &[[u32; 64]]) + 'a>>,
}

type R<T> = Result<T, String>;

fn f(x: u32) -> f32 {
    f32::from_bits(x)
}
fn u(x: f32) -> u32 {
    x.to_bits()
}

fn sext(x: u32, w: u32) -> u32 {
    if w >= 32 {
        x
    } else {
        (((x << (32 - w)) as i32) >> (32 - w)) as u32
    }
}

fn bfe(x: u32, off: u32, w: u32, signed: bool) -> u32 {
    let off = off & 31;
    let w = w & 31;
    if w == 0 {
        return 0;
    }
    if off + w < 32 {
        let v = (x >> off) & ((1u32 << w) - 1);
        if signed { sext(v, w) } else { v }
    } else {
        let v = x >> off;
        if signed { ((x as i32) >> off) as u32 } else { v }
    }
}

pub fn half_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    let bits_ = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal
            let mut e2 = -14i32;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | (((e2 + 127) as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7F80_0000 | (m << 13)
    } else {
        (s << 31) | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits_)
}

pub fn f32_to_half(x: f32) -> u16 {
    // Round to nearest even.
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 0xFF {
        // NaN: quiet, the payload's top bits kept.
        return s | 0x7C00 | if m != 0 { 0x200 | (m >> 13) as u16 } else { 0 };
    }
    let e2 = e - 127 + 15;
    if e2 >= 31 {
        return s | 0x7C00;
    }
    if e2 <= 0 {
        if e2 < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e2) as u32;
        let hm = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let hm = if rem > half || (rem == half && hm & 1 != 0) { hm + 1 } else { hm };
        return s | hm as u16;
    }
    let hm = m >> 13;
    let rem = m & 0x1FFF;
    let mut r = ((e2 as u32) << 10) | hm;
    if rem > 0x1000 || (rem == 0x1000 && hm & 1 != 0) {
        r += 1;
    }
    s | r as u16
}

/// f32 -> f16 rounding toward zero (v_cvt_pkrtz_f16_f32): finite values past
/// the half range give the largest finite half, never infinity.
/// f64 -> f16, round to nearest even, f16 denormals kept, overflow to infinity.
pub fn f64_to_half(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    if x.is_nan() {
        return 0x7E00;
    }
    let a = x.abs();
    if a.is_infinite() || a >= 65520.0 {
        return sign | 0x7C00;
    }
    // units of the smallest denormal (2^-24), or of the value's own ulp for normals
    let e = if a < f64::powi(2.0, -14) { -14 } else { ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023 };
    let ulp = f64::powi(2.0, e - 10);
    let q = (a / ulp).round_ties_even(); // exact: a / ulp has at most 53 significant bits
    let (e, q) = if q >= 2048.0 { (e + 1, q / 2.0) } else { (e, q) };
    if e > 15 {
        return sign | 0x7C00;
    }
    let bits = if q < 1024.0 { q as u16 } else { (((e + 15) as u16) << 10) | (q as u16 - 1024) };
    sign | bits
}

#[cfg(test)]
#[test]
fn f64_to_half_matches_f32_path() {
    // every f16 value and the midpoints between neighbours (ties to even), against f32_to_half
    for h in 0u16..0x7C00 {
        for s in [0u16, 0x8000] {
            let x = half_to_f32(h | s) as f64;
            assert_eq!(f64_to_half(x), h | s, "{h:#x}");
            let y = half_to_f32((h + 1) | s) as f64;
            let mid = (x + y) / 2.0;
            assert_eq!(f64_to_half(mid), f32_to_half(mid as f32), "mid {h:#x}");
        }
    }
    assert_eq!(f64_to_half(65520.0), 0x7C00);
    assert_eq!(f64_to_half(65519.0), 0x7BFF);
}

pub fn f32_to_half_rtz(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 0xFF {
        return s | 0x7C00 | if m != 0 { 0x200 } else { 0 };
    }
    let e2 = e - 127 + 15;
    if e2 >= 31 {
        return s | 0x7BFF;
    }
    if e2 <= 0 {
        if e2 < -10 {
            return s;
        }
        return s | ((m | 0x80_0000) >> (14 - e2) as u32) as u16;
    }
    s | (((e2 as u32) << 10) | (m >> 13)) as u16
}

/// Register value of a raw format component.
fn from_component(raw: u32, w: u32, num: Num) -> u32 {
    let max = if w >= 32 { u32::MAX as f64 } else { ((1u64 << w) - 1) as f64 };
    match num {
        Num::Uint => raw,
        Num::Sint => sext(raw, w),
        Num::Unorm | Num::Srgb => {
            let x = (raw as f64 / max) as f32;
            if num == Num::Srgb && w == 8 {
                u(if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) })
            } else {
                u(x)
            }
        }
        Num::Snorm => {
            let m = ((1u64 << (w - 1)) - 1) as f32;
            u((sext(raw, w) as i32 as f32 / m).max(-1.0))
        }
        Num::Uscaled => u(raw as f32),
        Num::Sscaled => u(sext(raw, w) as i32 as f32),
        Num::Float => match w {
            32 => raw,
            16 => u(half_to_f32(raw as u16)),
            11 | 10 => {
                let mb = w - 5;
                let man = raw & ((1 << mb) - 1);
                let ex = raw >> mb;
                u(half_to_f32(((ex << 10) | (man << (10 - mb))) as u16))
            }
            _ => raw,
        },
    }
}

/// Raw format component of a register value.
fn to_component(v: u32, w: u32, num: Num) -> u32 {
    let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
    let r = match num {
        // Integers saturate to the width; scaled formats store as normalized ones (1.0 the
        // largest value), as the translator's `pack_component`.
        Num::Uint if w < 32 => v.min(mask),
        Num::Sint if w < 32 => (v as i32).clamp(-(1i32 << (w - 1)), (1i32 << (w - 1)) - 1) as u32,
        Num::Uint | Num::Sint => v,
        Num::Unorm => {
            // Preserve the exact product before conversion to the integer component.
            let k = ((1u64 << w) - 1) as f64;
            (f(v).clamp(0.0, 1.0) as f64 * k).round_ties_even() as u32
        }
        Num::Srgb | Num::Uscaled => {
            let k = ((1u64 << w) - 1) as f32;
            (f(v).clamp(0.0, 1.0) * k).round_ties_even() as u32
        }
        Num::Snorm | Num::Sscaled => {
            let k = ((1u64 << (w - 1)) - 1) as f32;
            (f(v).clamp(-1.0, 1.0) * k).round_ties_even() as i32 as u32
        }
        Num::Float => match w {
            32 => v,
            16 => f32_to_half(f(v)) as u32,
            _ => v,
        },
    };
    r & mask
}

/// Splits a raw element (dwords) into register values per format: (values,
/// count of format components).
fn unpack(fmt: u16, raw: &[u32; 4]) -> Option<([u32; 4], usize)> {
    let fm = format::gfx10(fmt).filter(|f| !f.block && f.components() > 0)?;
    let mut out = [0u32, 0, 0, if fm.num.is_float() { u(1.0) } else { 1 }];
    let mut bo = 0u32;
    for (c, &w) in fm.bits.iter().enumerate() {
        let w = w as u32;
        if w == 0 {
            break;
        }
        let dw = raw[(bo / 32) as usize];
        let x = if w == 32 { dw } else { (dw >> (bo % 32)) & ((1u32 << w) - 1) };
        out[c] = from_component(x, w, fm.num);
        bo += w;
    }
    Some((out, fm.components()))
}

fn pack(fmt: u16, vals: &[u32; 4], image_store: bool) -> Option<([u32; 4], u32)> {
    let fm = format::gfx10(fmt).filter(|f| !f.block && f.components() > 0)?;
    let mut raw = [0u32; 4];
    let mut bo = 0u32;
    for (c, &w) in fm.bits.iter().enumerate() {
        let w = w as u32;
        if w == 0 {
            break;
        }
        // The hardware image store converts f32 to half toward zero.
        // Keep the formatted-buffer and VALU conversion rules separate.
        let x = if image_store && w == 16 && matches!(fm.num, Num::Float) {
            u32::from(f32_to_half_rtz(f(vals[c])))
        } else {
            to_component(vals[c], w, fm.num)
        };
        raw[(bo / 32) as usize] |= x << (bo % 32);
        bo += w;
    }
    Some((raw, fm.bytes()))
}

/// Applies a DST_SEL swizzle (3 bits per channel: 0 zero, 1 one, 4..7 x..w).
fn swizzle(vals: &[u32; 4], dst_sel: u32, float: bool) -> [u32; 4] {
    let mut r = [0u32; 4];
    for (k, o) in r.iter_mut().enumerate() {
        *o = match (dst_sel >> (3 * k)) & 7 {
            0 => 0,
            1 => {
                if float {
                    u(1.0)
                } else {
                    1
                }
            }
            s @ 4..=7 => vals[(s - 4) as usize],
            _ => 0,
        };
    }
    r
}

struct Vsharp {
    base: u64,
    stride: u32,
    num_records: u32,
    dst_sel: u32,
    format: u16,
    add_tid: bool,
    swizzle: bool,
    oob: u32,
}

impl Vsharp {
    /// Plain vector buffer bounds. AMD's RDNA ISA §8.1.5 describes payload checks and
    /// per-dword untyped accesses. Native gfx1011 and gfx1036 probes confirm end checks
    /// in modes 0 and 3, despite the older Mesa GFX10 comment.
    fn plain_vector_oob(&self, index: u32, offset: u64, soffset: u32, payload: u64) -> bool {
        if self.format == 0 {
            return true;
        }
        match self.oob {
            0 => index >= self.num_records || offset + payload > self.stride as u64,
            1 => index >= self.num_records,
            2 => self.num_records == 0,
            3 => offset + soffset as u64 + payload > self.num_records as u64,
            _ => unreachable!(),
        }
    }
}

fn vsharp(w: &[u32]) -> Vsharp {
    Vsharp {
        base: w[0] as u64 | ((bits(w[1], 0, 16) as u64) << 32),
        stride: bits(w[1], 16, 14),
        num_records: w[2],
        dst_sel: bits(w[3], 0, 12),
        format: bits(w[3], 12, 7) as u16,
        add_tid: bits(w[3], 23, 1) != 0,
        swizzle: bits(w[1], 31, 1) != 0,
        oob: bits(w[3], 28, 2),
    }
}

struct Tsharp {
    format: u16,
    width: u32,
    height: u32,
    depth: u32,
    dst_sel: u32,
    base_level: u32,
    last_level: u32,
    ty: u32,
    base_array: u32,
}

fn tsharp(w: &[u32; 8]) -> Tsharp {
    Tsharp {
        format: bits(w[1], 20, 9) as u16,
        width: (bits(w[1], 30, 2) | (bits(w[2], 0, 12) << 2)) + 1,
        height: bits(w[2], 14, 14) + 1,
        depth: bits(w[4], 0, 13) + 1,
        dst_sel: bits(w[3], 0, 12),
        base_level: bits(w[3], 12, 4),
        last_level: bits(w[3], 16, 4),
        ty: bits(w[3], 28, 4),
        base_array: bits(w[4], 16, 13),
    }
}

impl<'a, E: Env> Group<'a, E> {
    pub fn new(code: &'a [Inst], env: &'a mut E, launch: Launch) -> Group<'a, E> {
        let index = code.iter().enumerate().map(|(i, x)| (x.pc, i)).collect();
        let lanes = if launch.wave64 { 64 } else { 32 };
        let threads: u32 = launch.local_size.iter().map(|&x| x.max(1)).product();
        let nw = threads.div_ceil(lanes as u32);
        let mut waves = Vec::new();
        for w in 0..nw {
            let mut wave = Wave { s: [0; 128], v: vec![[0u32; 64]; 256], probe: [0; 64], scc: false, pc: 0, done: false, at_barrier: false, id: w };
            let nuser = ((launch.rsrc2 >> 1) & 0x1F) as usize;
            for (i, &x) in launch.user.iter().take(nuser.min(16)).enumerate() {
                wave.s[i] = x;
            }
            let mut sp = nuser;
            for k in 0..3 {
                if launch.rsrc2 & (1 << (7 + k)) != 0 {
                    wave.s[sp] = launch.group[k];
                    sp += 1;
                }
            }
            if launch.rsrc2 & (1 << 10) != 0 {
                // RDNA1 initial compute SGPR: count [5:0], ordered append term
                // [17:6], first-wave flag [31]. In ordinary dispatches without
                // ordered append, the term is the wave's position in the group.
                wave.s[sp] = (nw & 0x3f) | ((w & 0xfff) << 6) | ((w == 0) as u32) << 31;
            }
            let [sx, sy, sz] = launch.local_size.map(|x| x.max(1));
            let mut exec = 0u64;
            for l in 0..lanes {
                let t = w * lanes as u32 + l as u32;
                let id = [launch.group[0] * sx + t % sx, launch.group[1] * sy + (t / sx) % sy, launch.group[2] * sz + t / (sx * sy)];
                if t < threads && (0..3).all(|k| launch.threads[k] == 0 || id[k] < launch.threads[k]) {
                    exec |= 1 << l;
                }
                wave.v[0][l] = t % sx;
                wave.v[1][l] = (t / sx) % sy;
                wave.v[2][l] = t / (sx * sy);
            }
            wave.set_exec(exec);
            waves.push(wave);
        }
        let lds = vec![0u8; launch.lds_bytes.max(4) as usize];
        Group { code, gds: vec![0; crate::translate::GDS_BYTES as usize], index, env, lds, waves, scratch: HashMap::default(), lanes, launch, steps: 0, trace: None }
    }

    /// Runs the group to completion (or until `max_steps` instructions).
    /// Waves take turns one instruction at a time (one hardware interleaving).
    pub fn run(&mut self, max_steps: u64) -> R<()> {
        loop {
            let mut progressed = false;
            loop {
                let mut any = false;
                for w in 0..self.waves.len() {
                    if !self.waves[w].done && !self.waves[w].at_barrier {
                        self.step(w)?;
                        any = true;
                        progressed = true;
                    }
                }
                if self.steps > max_steps {
                    return Err(format!("step limit {max_steps} reached"));
                }
                if !any {
                    break;
                }
            }
            if self.waves.iter().all(|w| w.done) {
                return Ok(());
            }
            if self.waves.iter().all(|w| w.done || w.at_barrier) {
                for w in self.waves.iter_mut() {
                    w.at_barrier = false;
                }
                continue;
            }
            if !progressed {
                return Err("no wave can make progress".into());
            }
        }
    }

    fn lit(&self, ins: &Inst) -> u32 {
        ins.lit.unwrap_or(0)
    }

    /// 32-bit scalar operand.
    fn sop(&self, w: usize, ins: &Inst, op: u16) -> R<u32> {
        let wv = &self.waves[w];
        Ok(match op {
            0..=127 => {
                if op == 125 {
                    0
                } else {
                    wv.s[op as usize]
                }
            }
            128..=192 => (op - 128) as u32,
            193..=208 => (-((op - 192) as i32)) as u32,
            240 => u(0.5),
            241 => u(-0.5),
            242 => u(1.0),
            243 => u(-1.0),
            244 => u(2.0),
            245 => u(-2.0),
            246 => u(4.0),
            247 => u(-4.0),
            248 => 0x3E22_F983,
            235 | 237 => 0,
            251 => (wv.s64(VCC) == 0) as u32,
            252 => (wv.exec() == 0) as u32,
            253 => wv.scc as u32,
            255 => self.lit(ins),
            _ => return Err(format!("{:#x}: unsupported scalar operand {op}", ins.pc)),
        })
    }

    /// 64-bit scalar operand (register pair, sign-extended inline integer).
    fn sop64(&self, w: usize, ins: &Inst, op: u16) -> R<u64> {
        let wv = &self.waves[w];
        Ok(match op {
            0..=127 => {
                if op == 125 {
                    0
                } else {
                    wv.s64(op as usize)
                }
            }
            128..=192 => (op - 128) as u64,
            193..=208 => (-((op - 192) as i64)) as u64,
            240..=248 => {
                let x = f32::from_bits(self.sop(w, ins, op)?) as f64;
                x.to_bits()
            }
            251..=253 => self.sop(w, ins, op)? as u64,
            235 => (crate::translate::SHARED_BASE as u64) << 32,
            237 => (crate::translate::PRIVATE_BASE as u64) << 32,
            255 => self.lit(ins) as u64,
            _ => return Err(format!("{:#x}: unsupported 64-bit operand {op}", ins.pc)),
        })
    }

    fn step(&mut self, w: usize) -> R<()> {
        let pc = self.waves[w].pc;
        let Some(ins) = self.code.get(pc).copied() else {
            self.waves[w].done = true;
            return Ok(());
        };
        self.steps += 1;
        let name = ins.base_name().ok_or_else(|| format!("{:#x}: unknown instruction {:?} op {:#x}", ins.pc, ins.enc, ins.op))?;
        self.waves[w].pc = pc + 1;
        match ins.enc {
            Enc::Sopp => self.sopp(w, &ins, name)?,
            Enc::Sop1 => self.sop1(w, &ins, name)?,
            Enc::Sop2 => self.sop2(w, &ins, name)?,
            Enc::Sopc => self.sopc(w, &ins, name)?,
            Enc::Sopk => self.sopk(w, &ins, name)?,
            Enc::Smem => self.smem(w, &ins, name)?,
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => self.valu(w, &ins, name)?,
            Enc::Vop3p => self.vop3p(w, &ins, name)?,
            Enc::Ds => self.ds(w, &ins, name)?,
            Enc::Mubuf | Enc::Mtbuf => self.buffer(w, &ins, name)?,
            Enc::Global | Enc::Flat => self.global(w, &ins, name)?,
            Enc::Scratch => self.scratch(w, &ins, name)?,
            Enc::Mimg => self.image(w, &ins, name)?,
            _ => return Err(format!("{:#x}: {name} ({:?}) not emulated", ins.pc, ins.enc)),
        }
        if let Some((ppc, pv)) = self.launch.probe {
            if ins.pc == ppc {
                let wv = &mut self.waves[w];
                wv.probe = wv.v[pv as usize & 255];
            }
        }
        if let Some(t) = self.trace.as_mut() {
            let wv = &self.waves[w];
            t(wv.id, &ins, &wv.s, &wv.v);
        }
        Ok(())
    }

    /// Store data: VGPR `r` of lane `l`, or the probe value.
    fn sdata(&self, w: usize, r: usize, l: usize) -> u32 {
        if self.launch.probe.is_some() {
            self.waves[w].probe[l]
        } else {
            self.waves[w].v[r & 255][l]
        }
    }

    fn jump(&mut self, w: usize, ins: &Inst) -> R<()> {
        let t = ins.branch_target().ok_or("branch without target")?;
        let i = *self.index.get(&t).ok_or_else(|| format!("{:#x}: branch to {t:#x} outside the program", ins.pc))?;
        self.waves[w].pc = i;
        Ok(())
    }

    fn sopp(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let wv = &self.waves[w];
        let take = match name {
            "s_endpgm" | "s_endpgm_saved" => {
                self.waves[w].done = true;
                return Ok(());
            }
            "s_branch" => true,
            "s_cbranch_scc0" => !wv.scc,
            "s_cbranch_scc1" => wv.scc,
            "s_cbranch_vccz" => wv.s64(VCC) == 0,
            "s_cbranch_vccnz" => wv.s64(VCC) != 0,
            "s_cbranch_execz" => wv.exec() == 0,
            "s_cbranch_execnz" => wv.exec() != 0,
            "s_barrier" => {
                if self.waves.len() > 1 {
                    self.waves[w].at_barrier = true;
                }
                return Ok(());
            }
            "s_nop" | "s_waitcnt" | "s_sleep" | "s_setprio" | "s_sendmsg" | "s_sendmsghalt" | "s_icache_inv" | "s_inst_prefetch" | "s_clause" | "s_code_end" | "s_waitcnt_depctr" | "s_round_mode" | "s_denorm_mode" | "s_ttracedata" | "s_ttracedata_imm" | "s_incperflevel" | "s_decperflevel" | "s_wait_idle" | "s_trap" => return Ok(()),
            // (No debugger.)
            "s_cbranch_cdbgsys" | "s_cbranch_cdbguser" | "s_cbranch_cdbgsys_or_user" | "s_cbranch_cdbgsys_and_user" => false,
            _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
        };
        if take {
            self.jump(w, ins)?;
        }
        Ok(())
    }

    fn sop1(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let d = ins.sdst() as usize;
        let s = ins.ssrc0();
        if let Some(stem) = name.strip_suffix("_saveexec_b64").or_else(|| name.strip_suffix("_saveexec_b32")).or_else(|| name.strip_suffix("_wrexec_b64")).or_else(|| name.strip_suffix("_wrexec_b32")) {
            let wide = name.ends_with("_b64");
            let a = if wide { self.sop64(w, ins, s)? } else { self.sop(w, ins, s)? as u64 };
            let old = self.waves[w].exec();
            let e = if wide { old } else { old & 0xFFFF_FFFF };
            let n = match stem {
                "s_and" => a & e,
                "s_or" => a | e,
                "s_xor" => a ^ e,
                "s_andn2" => a & !e,
                "s_orn2" => a | !e,
                "s_nand" => !(a & e),
                "s_nor" => !(a | e),
                "s_xnor" => !(a ^ e),
                "s_andn1" => !a & e,
                "s_orn1" => !a | e,
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            };
            let n = if wide { n } else { (n & 0xFFFF_FFFF) | (old & !0xFFFF_FFFF) };
            let wv = &mut self.waves[w];
            if name.contains("wrexec") {
                if wide { wv.set_s64(d, n) } else { wv.set_s(d, n as u32) }
            } else if wide {
                wv.set_s64(d, old)
            } else {
                wv.set_s(d, old as u32)
            }
            wv.set_exec(n);
            wv.scc = if wide { n != 0 } else { n as u32 != 0 };
            return Ok(());
        }
        let a32 = || self.sop(w, ins, s);
        match name {
            "s_mov_b32" => {
                let x = a32()?;
                self.waves[w].set_s(d, x);
            }
            "s_mov_b64" => {
                let x = self.sop64(w, ins, s)?;
                self.waves[w].set_s64(d, x);
            }
            "s_cmov_b32" => {
                let x = a32()?;
                if self.waves[w].scc {
                    self.waves[w].set_s(d, x);
                }
            }
            "s_cmov_b64" => {
                let x = self.sop64(w, ins, s)?;
                if self.waves[w].scc {
                    self.waves[w].set_s64(d, x);
                }
            }
            "s_not_b32" => {
                let x = !a32()?;
                let wv = &mut self.waves[w];
                wv.set_s(d, x);
                wv.scc = x != 0;
            }
            "s_not_b64" => {
                let x = !self.sop64(w, ins, s)?;
                let wv = &mut self.waves[w];
                wv.set_s64(d, x);
                wv.scc = x != 0;
            }
            "s_brev_b32" => {
                let x = a32()?.reverse_bits();
                self.waves[w].set_s(d, x);
            }
            "s_brev_b64" => {
                let x = self.sop64(w, ins, s)?.reverse_bits();
                self.waves[w].set_s64(d, x);
            }
            // Each bit of the 32-bit source twice, bit i into bits 2i and 2i+1 (no SCC).
            "s_bitreplicate_b64_b32" => {
                let x = a32()?;
                let r = (0..32).fold(0u64, |r, i| r | (((x >> i) & 1) as u64 * 3) << (2 * i));
                self.waves[w].set_s64(d, r);
            }
            "s_bcnt0_i32_b32" | "s_bcnt1_i32_b32" => {
                let x = a32()?;
                let r = if name.starts_with("s_bcnt0") { (!x).count_ones() } else { x.count_ones() };
                let wv = &mut self.waves[w];
                wv.set_s(d, r);
                wv.scc = r != 0;
            }
            "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" => {
                let x = self.sop64(w, ins, s)?;
                let r = if name.starts_with("s_bcnt0") { (!x).count_ones() } else { x.count_ones() };
                let wv = &mut self.waves[w];
                wv.set_s(d, r);
                wv.scc = r != 0;
            }
            "s_ff0_i32_b32" | "s_ff1_i32_b32" => {
                let x = a32()?;
                let x = if name.starts_with("s_ff0") { !x } else { x };
                let r = if x == 0 { u32::MAX } else { x.trailing_zeros() };
                self.waves[w].set_s(d, r);
            }
            "s_ff0_i32_b64" | "s_ff1_i32_b64" => {
                let x = self.sop64(w, ins, s)?;
                let x = if name.starts_with("s_ff0") { !x } else { x };
                let r = if x == 0 { u32::MAX } else { x.trailing_zeros() };
                self.waves[w].set_s(d, r);
            }
            "s_flbit_i32_b32" => {
                let x = a32()?;
                self.waves[w].set_s(d, if x == 0 { u32::MAX } else { x.leading_zeros() });
            }
            "s_flbit_i32" => {
                let x = a32()? as i32;
                let y = if x < 0 { !x } else { x } as u32;
                self.waves[w].set_s(d, if x == 0 || x == -1 { u32::MAX } else { y.leading_zeros() });
            }
            "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
                let x = self.sop64(w, ins, s)?;
                let y = if name == "s_flbit_i32_i64" && (x as i64) < 0 { !x } else { x };
                self.waves[w].set_s(d, if y == 0 { u32::MAX } else { y.leading_zeros() });
            }
            "s_sext_i32_i8" => {
                let x = sext(a32()?, 8);
                self.waves[w].set_s(d, x);
            }
            "s_sext_i32_i16" => {
                let x = sext(a32()?, 16);
                self.waves[w].set_s(d, x);
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let b = a32()? & 31;
                let wv = &mut self.waves[w];
                let old = wv.s[d.min(127)];
                wv.set_s(d, if name.ends_with("0_b32") { old & !(1 << b) } else { old | (1 << b) });
            }
            "s_abs_i32" => {
                let x = (a32()? as i32).unsigned_abs();
                let wv = &mut self.waves[w];
                wv.set_s(d, x);
                wv.scc = x != 0;
            }
            // A call or a jump through a register pair: to the instruction at that address (the
            // program's and its linked callees' are at `code_base` plus their pcs); a call
            // leaves the address after itself.
            "s_swappc_b64" | "s_setpc_b64" => {
                let to = self.sop64(w, ins, s)?;
                let next = self.code.get(self.waves[w].pc).map(|i| i.pc).unwrap_or(ins.pc + 4);
                let pc = crate::pcflow::bound_call(ins).unwrap_or(to.wrapping_sub(self.launch.code_base) as u32);
                let i = *self.index.get(&pc).ok_or_else(|| format!("{:#x}: {name} to {to:#x}, no instruction of the program", ins.pc))?;
                if name == "s_swappc_b64" {
                    let back = self.launch.code_base.wrapping_add(next as u64);
                    self.waves[w].set_s64(d, back);
                }
                self.waves[w].pc = i;
            }
            "s_getpc_b64" => {
                let next = self.code.get(self.waves[w].pc).map(|i| i.pc).unwrap_or(ins.pc + 4);
                let a = self.launch.code_base + next as u64;
                self.waves[w].set_s64(d, a);
            }
            "s_movrels_b32" => {
                let m0 = self.waves[w].s[M0];
                let r = (s as u32 + m0) as usize;
                let x = self.waves[w].s[r.min(127)];
                self.waves[w].set_s(d, x);
            }
            "s_movreld_b32" => {
                let x = a32()?;
                let m0 = self.waves[w].s[M0] as usize;
                self.waves[w].set_s(d + m0, x);
            }
            _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
        }
        Ok(())
    }

    fn sop2(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let d = ins.sdst() as usize;
        let (s0, s1) = (ins.ssrc0(), ins.ssrc1());
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide && !name.starts_with("s_lsh") && !name.starts_with("s_ashr") && !name.starts_with("s_bfe") && !name.starts_with("s_bfm") {
            let a = self.sop64(w, ins, s0)?;
            let b = self.sop64(w, ins, s1)?;
            let scc = self.waves[w].scc;
            let r = match name {
                "s_and_b64" => a & b,
                "s_or_b64" => a | b,
                "s_xor_b64" => a ^ b,
                "s_andn2_b64" => a & !b,
                "s_orn2_b64" => a | !b,
                "s_nand_b64" => !(a & b),
                "s_nor_b64" => !(a | b),
                "s_xnor_b64" => !(a ^ b),
                "s_cselect_b64" => {
                    self.waves[w].set_s64(d, if scc { a } else { b });
                    return Ok(());
                }
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            };
            let wv = &mut self.waves[w];
            wv.set_s64(d, r);
            wv.scc = r != 0;
            return Ok(());
        }
        if wide {
            let a = self.sop64(w, ins, s0)?;
            let b = self.sop(w, ins, s1)?;
            let r = match name {
                "s_lshl_b64" => a << (b & 63),
                "s_lshr_b64" => a >> (b & 63),
                "s_ashr_i64" => ((a as i64) >> (b & 63)) as u64,
                "s_bfm_b64" => {
                    let a = self.sop(w, ins, s0)?;
                    let r = (1u64.checked_shl(a & 63).unwrap_or(0).wrapping_sub(1)) << (b & 63);
                    self.waves[w].set_s64(d, r);
                    return Ok(());
                }
                "s_bfe_u64" | "s_bfe_i64" => {
                    let off = b & 63;
                    let wd = (b >> 16) & 0x7F;
                    let x = a >> off;
                    let r = if wd == 0 {
                        0
                    } else if wd >= 64 {
                        x
                    } else {
                        let v = x & ((1u64 << wd) - 1);
                        if name == "s_bfe_i64" { (((v << (64 - wd)) as i64) >> (64 - wd)) as u64 } else { v }
                    };
                    r
                }
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            };
            let wv = &mut self.waves[w];
            wv.set_s64(d, r);
            wv.scc = r != 0;
            return Ok(());
        }
        let a = self.sop(w, ins, s0)?;
        let b = self.sop(w, ins, s1)?;
        let scc = self.waves[w].scc;
        let (r, nscc): (u32, Option<bool>) = match name {
            "s_add_u32" => {
                let (r, c) = a.overflowing_add(b);
                (r, Some(c))
            }
            "s_sub_u32" => {
                let (r, c) = a.overflowing_sub(b);
                (r, Some(c))
            }
            "s_add_i32" => {
                let (r, o) = (a as i32).overflowing_add(b as i32);
                (r as u32, Some(o))
            }
            "s_sub_i32" => {
                let (r, o) = (a as i32).overflowing_sub(b as i32);
                (r as u32, Some(o))
            }
            "s_addc_u32" => {
                let r = a as u64 + b as u64 + scc as u64;
                (r as u32, Some(r >> 32 != 0))
            }
            "s_subb_u32" => {
                let r = (a as u64).wrapping_sub(b as u64).wrapping_sub(scc as u64);
                (r as u32, Some((b as u64 + scc as u64) > a as u64))
            }
            "s_min_i32" => ((a as i32).min(b as i32) as u32, Some((a as i32) < (b as i32))),
            "s_max_i32" => ((a as i32).max(b as i32) as u32, Some((a as i32) > (b as i32))),
            "s_min_u32" => (a.min(b), Some(a < b)),
            "s_max_u32" => (a.max(b), Some(a > b)),
            "s_cselect_b32" => (if scc { a } else { b }, None),
            "s_and_b32" => (a & b, Some(a & b != 0)),
            "s_or_b32" => (a | b, Some(a | b != 0)),
            "s_xor_b32" => (a ^ b, Some(a ^ b != 0)),
            "s_andn2_b32" => (a & !b, Some(a & !b != 0)),
            "s_orn2_b32" => (a | !b, Some(a | !b != 0)),
            "s_nand_b32" => (!(a & b), Some(!(a & b) != 0)),
            "s_nor_b32" => (!(a | b), Some(!(a | b) != 0)),
            "s_xnor_b32" => (!(a ^ b), Some(!(a ^ b) != 0)),
            "s_lshl_b32" => {
                let r = a << (b & 31);
                (r, Some(r != 0))
            }
            "s_lshr_b32" => {
                let r = a >> (b & 31);
                (r, Some(r != 0))
            }
            "s_ashr_i32" => {
                let r = ((a as i32) >> (b & 31)) as u32;
                (r, Some(r != 0))
            }
            "s_bfm_b32" => ((1u32.checked_shl(a & 31).unwrap_or(0).wrapping_sub(1)) << (b & 31), None),
            "s_mul_i32" => (a.wrapping_mul(b), None),
            "s_mul_hi_u32" => (((a as u64 * b as u64) >> 32) as u32, None),
            "s_mul_hi_i32" => (((a as i32 as i64 * b as i32 as i64) >> 32) as u32, None),
            "s_bfe_u32" | "s_bfe_i32" => {
                let r = bfe(a, b & 31, (b >> 16) & 0x7F, name == "s_bfe_i32");
                let r = if (b >> 16) & 0x7F >= 32 { if name == "s_bfe_i32" { ((a as i32) >> (b & 31)) as u32 } else { a >> (b & 31) } } else { r };
                (r, Some(r != 0))
            }
            "s_absdiff_i32" => {
                let r = (a as i32).wrapping_sub(b as i32).unsigned_abs();
                (r, Some(r != 0))
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = name.as_bytes()[6] - b'0';
                let r = ((a as u64) << n) + b as u64;
                (r as u32, Some(r >> 32 != 0))
            }
            "s_pack_ll_b32_b16" => ((a & 0xFFFF) | (b << 16), None),
            "s_pack_lh_b32_b16" => ((a & 0xFFFF) | (b & 0xFFFF_0000), None),
            "s_pack_hh_b32_b16" => ((a >> 16) | (b & 0xFFFF_0000), None),
            _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
        };
        let wv = &mut self.waves[w];
        wv.set_s(d, r);
        if let Some(c) = nscc {
            wv.scc = c;
        }
        Ok(())
    }

    fn sopc(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let (s0, s1) = (ins.ssrc0(), ins.ssrc1());
        let c = if name.ends_with("_u64") {
            let a = self.sop64(w, ins, s0)?;
            let b = self.sop64(w, ins, s1)?;
            match name {
                "s_cmp_eq_u64" => a == b,
                "s_cmp_lg_u64" | "s_cmp_ne_u64" => a != b,
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            }
        } else if name.starts_with("s_bitcmp") {
            if name.ends_with("_b64") {
                let a = self.sop64(w, ins, s0)?;
                let b = self.sop(w, ins, s1)? & 63;
                let bit = (a >> b) & 1;
                if name.starts_with("s_bitcmp0") { bit == 0 } else { bit == 1 }
            } else {
                let a = self.sop(w, ins, s0)?;
                let b = self.sop(w, ins, s1)? & 31;
                let bit = (a >> b) & 1;
                if name.starts_with("s_bitcmp0") { bit == 0 } else { bit == 1 }
            }
        } else {
            let a = self.sop(w, ins, s0)?;
            let b = self.sop(w, ins, s1)?;
            let (cmp, ty) = name["s_cmp_".len()..].rsplit_once('_').unwrap_or(("", ""));
            int_cmp(cmp, a, b, ty == "i32").ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
        };
        self.waves[w].scc = c;
        Ok(())
    }

    fn sopk(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let d = ins.sdst() as usize;
        let imm_s = ins.simm16() as i16 as i32 as u32;
        let imm_u = ins.simm16() as u32;
        match name {
            "s_movk_i32" => self.waves[w].set_s(d, imm_s),
            "s_cmovk_i32" => {
                if self.waves[w].scc {
                    self.waves[w].set_s(d, imm_s);
                }
            }
            "s_addk_i32" => {
                let a = self.waves[w].s[d.min(127)];
                let (r, o) = (a as i32).overflowing_add(imm_s as i32);
                let wv = &mut self.waves[w];
                wv.set_s(d, r as u32);
                wv.scc = o;
            }
            "s_mulk_i32" => {
                let a = self.waves[w].s[d.min(127)];
                self.waves[w].set_s(d, a.wrapping_mul(imm_s));
            }
            "s_getreg_b32" => self.waves[w].set_s(d, 0),
            "s_setreg_b32" | "s_setreg_imm32_b32" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" | "s_version" | "s_subvector_loop_begin" | "s_subvector_loop_end" => {}
            n if n.starts_with("s_cmpk_") => {
                let (cmp, ty) = n["s_cmpk_".len()..].rsplit_once('_').unwrap_or(("", ""));
                let signed = ty == "i32";
                let a = self.waves[w].s[d.min(127)];
                let c = int_cmp(cmp, a, if signed { imm_s } else { imm_u }, signed).ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?;
                self.waves[w].scc = c;
            }
            _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
        }
        Ok(())
    }

    fn smem(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let n = [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)].iter().find(|(s, _)| name.ends_with(s)).map(|x| x.1).unwrap_or(1usize);
        let d = ins.sdst() as usize;
        let sb = ins.smem_sbase() as usize;
        let soff = ins.smem_soffset();
        let off = ins.smem_offset() as i64 + if soff != 125 { self.sop(w, ins, soff)? as i64 } else { 0 };
        if name.starts_with("s_load_dword") {
            let base = self.waves[w].s64(sb) & 0xFFFF_FFFF_FFFF;
            let a = (base as i64 + off) as u64 & !3;
            let mut buf = vec![0u8; 4 * n];
            if !self.env.read(a, &mut buf) {
                return Err(format!("{:#x}: s_load from unmapped {a:#x}", ins.pc));
            }
            for k in 0..n {
                let x = u32::from_le_bytes(buf[4 * k..4 * k + 4].try_into().unwrap());
                self.waves[w].set_s(d + k, x);
            }
        } else if name.starts_with("s_buffer_load_dword") {
            let v = vsharp(&self.waves[w].s[sb..sb + 4]);
            // SMEM uses the descriptor's base, stride and num_records only (RDNA ISA §7.2.1).
            let limit = if v.stride == 0 { v.num_records as u64 } else { v.num_records as u64 * v.stride as u64 };
            for k in 0..n {
                let o = (off as u64 & !3) + 4 * k as u64;
                let x = if o + 4 <= limit {
                    let mut b = [0u8; 4];
                    self.env.read(v.base + o, &mut b);
                    u32::from_le_bytes(b)
                } else {
                    0
                };
                self.waves[w].set_s(d + k, x);
            }
        } else if matches!(name, "s_dcache_inv" | "s_gl1_inv" | "s_dcache_wb") {
        } else if name.starts_with("s_memtime") || name.starts_with("s_memrealtime") {
            self.waves[w].set_s64(d, self.steps);
        } else {
            return Err(format!("{:#x}: {name} not emulated", ins.pc));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Vector ALU

    /// VOP3P: the mixed-precision FMAs (f32 sources, or f16 halves picked by
    /// op_sel when op_sel_hi is set; neg_hi is abs, as in the translator).
    fn vop3p(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        if matches!(name, "v_pk_add_i16" | "v_pk_add_u16" | "v_pk_sub_i16" | "v_pk_sub_u16") && bits(ins.w0, 15, 1) == 0 {
            return self.pk_add16(w, ins, name.starts_with("v_pk_sub"));
        }
        if matches!(name, "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_min_f16" | "v_pk_max_f16" | "v_pk_fma_f16") {
            return self.pk_float16(w, ins, name);
        }
        if !matches!(name, "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16") {
            return Err(format!("{:#x}: {name} (Vop3p) not emulated", ins.pc));
        }
        let v = Vop { dst: ins.vdst(), src: [ins.src(0), ins.src(1), ins.src(2)], abs: 0, neg: 0, clamp: false, omod: 0, opsel: 0, sdst: VCC as u16, vop3: true, sdwa: None, dpp16: None, dpp8: None, ftz: self.f32_flush() };
        let neg = bits(ins.w1, 29, 3);
        let neg_hi = bits(ins.w0, 8, 3);
        let opsel = bits(ins.w0, 11, 3);
        let opsel_hi = bits(ins.w1, 27, 2) | (bits(ins.w0, 14, 1) << 2);
        let clamp = bits(ins.w0, 15, 1) != 0;
        for l in 0..self.lanes {
            if !self.lane_writes(w, &v, l) {
                continue;
            }
            let mut s = [0f32; 3];
            for (k, sk) in s.iter_mut().enumerate() {
                let raw = self.vsrc(w, ins, &v, k, l)?;
                let mut x = if opsel_hi >> k & 1 != 0 { half_to_f32(if opsel >> k & 1 != 0 { (raw >> 16) as u16 } else { raw as u16 }) } else { ftz(self.f32_flush(), f32::from_bits(raw)) };
                if neg_hi >> k & 1 != 0 {
                    x = x.abs();
                }
                if neg >> k & 1 != 0 {
                    x = -x;
                }
                *sk = x;
            }
            let mut r = ftz(self.f32_flush(), s[0].mul_add(s[1], s[2]));
            if clamp {
                r = if r.is_nan() { 0.0 } else { r.clamp(0.0, 1.0) };
            }
            let d = (v.dst & 255) as usize;
            let old = self.waves[w].v[d][l];
            self.waves[w].v[d][l] = match name {
                "v_fma_mix_f32" => r.to_bits(),
                "v_fma_mixlo_f16" => (old & 0xFFFF_0000) | f32_to_half(r) as u32,
                _ => (old & 0xFFFF) | ((f32_to_half(r) as u32) << 16),
            };
        }
        Ok(())
    }

    /// Packed half arithmetic independently selects the two source halves
    /// and sign modifiers. Round each result once to the destination f16.
    fn pk_float16(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let mut v = Vop { dst: ins.vdst(), src: [ins.src(0), ins.src(1), ins.src(2)], abs: 0, neg: 0, clamp: bits(ins.w0, 15, 1) != 0, omod: 0, opsel: 0, sdst: VCC as u16, vop3: true, sdwa: None, dpp16: None, dpp8: None, ftz: self.f32_flush() };
        let select = [bits(ins.w0, 11, 3), bits(ins.w1, 27, 2) | (bits(ins.w0, 14, 1) << 2)];
        let negate = [bits(ins.w1, 29, 3), bits(ins.w0, 8, 3)];
        for lane in 0..self.lanes {
            if !self.lane_writes(w, &v, lane) {
                continue;
            }
            let mut result = 0;
            for half in 0..2 {
                v.opsel = select[half];
                v.neg = negate[half];
                let a = self.fsrc16(w, ins, &v, 0, lane)? as f64;
                let b = self.fsrc16(w, ins, &v, 1, lane)? as f64;
                let value = match name {
                    "v_pk_add_f16" => a + b,
                    "v_pk_mul_f16" => a * b,
                    "v_pk_min_f16" => fmin(a as f32, b as f32) as f64,
                    "v_pk_max_f16" => fmax(a as f32, b as f32) as f64,
                    "v_pk_fma_f16" => a * b + self.fsrc16(w, ins, &v, 2, lane)? as f64,
                    _ => unreachable!(),
                };
                let value = if v.clamp { if value.is_nan() { 0.0 } else { value.clamp(0.0, 1.0) } } else { value };
                result |= u32::from(f64_to_half(value)) << (half * 16);
            }
            self.waves[w].v[(v.dst & 255) as usize][lane] = result;
        }
        Ok(())
    }

    /// v_pk_add / v_pk_sub of 16-bit integers, without clamp: each half on its own, op_sel naming
    /// the sources' halves for the low result and op_sel_hi for the high one, neg and neg_hi
    /// flipping the half's top bit (`translate::alu::pk_isrc`).
    fn pk_add16(&mut self, w: usize, ins: &Inst, sub: bool) -> R<()> {
        let v = Vop { dst: ins.vdst(), src: [ins.src(0), ins.src(1), ins.src(1)], abs: 0, neg: 0, clamp: false, omod: 0, opsel: 0, sdst: VCC as u16, vop3: true, sdwa: None, dpp16: None, dpp8: None, ftz: self.f32_flush() };
        let sel = [bits(ins.w0, 11, 2), bits(ins.w1, 27, 2)];
        let neg = [bits(ins.w1, 29, 2), bits(ins.w0, 8, 2)];
        for l in 0..self.lanes {
            if !self.lane_writes(w, &v, l) {
                continue;
            }
            let raw = [self.vsrc(w, ins, &v, 0, l)?, self.vsrc(w, ins, &v, 1, l)?];
            let mut r = 0;
            for h in 0..2 {
                let x = |k: usize| (raw[k] >> (16 * (sel[h] >> k & 1))) as u16 ^ ((neg[h] >> k & 1) as u16) << 15;
                let y = if sub { x(0).wrapping_sub(x(1)) } else { x(0).wrapping_add(x(1)) };
                r |= (y as u32) << (16 * h);
            }
            self.waves[w].v[(v.dst & 255) as usize][l] = r;
        }
        Ok(())
    }

    /// v_permlane16_b32 / v_permlanex16_b32: lane i of each row of 16 reads
    /// lane sel[i] (4 bits from src1 for i < 8, src2 above) of the same row
    /// or (x16) of the other row of its 32-lane half; op_sel[0] fetches from
    /// inactive lanes, op_sel[1] (bound control) writes the fetched value
    /// even when the source lane is invalid, which otherwise keeps the
    /// destination.
    fn permlane(&mut self, w: usize, ins: &Inst, v: &Vop, name: &str) -> R<()> {
        let s1 = self.sop(w, ins, v.src[1])?;
        let s2 = self.sop(w, ins, v.src[2])?;
        let (fi, bc) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
        let exec = self.waves[w].exec();
        let x = (v.src[0].saturating_sub(256) & 255) as usize;
        let before: Vec<u32> = self.waves[w].v[x].to_vec();
        let d = (v.dst & 255) as usize;
        for l in 0..self.lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let i = l & 15;
            let selw = if i >= 8 { s2 } else { s1 };
            let sel = ((selw >> (4 * (i & 7))) & 15) as usize;
            let mut row = l & !15;
            if name == "v_permlanex16_b32" {
                row ^= 16;
            }
            let src = row | sel;
            let valid = fi || exec >> src & 1 != 0;
            if valid {
                self.waves[w].v[d][l] = before[src];
            } else if bc {
                self.waves[w].v[d][l] = 0;
            }
        }
        Ok(())
    }

    fn vop(&self, ins: &Inst) -> Vop {
        let mut v = Vop { dst: ins.vdst(), src: [ins.src(0), ins.src(1), 0], abs: 0, neg: 0, clamp: false, omod: 0, opsel: 0, sdst: VCC as u16, vop3: false, sdwa: None, dpp16: None, dpp8: None, ftz: self.f32_flush() };
        match ins.enc {
            Enc::Vop3 => {
                v.vop3 = true;
                v.src = [ins.src(0), ins.src(1), ins.src(2)];
                v.neg = ins.vop3_neg();
                v.omod = ins.vop3_omod();
                if ins.is_vop3b() {
                    v.sdst = ins.vop3_sdst();
                } else {
                    v.abs = ins.vop3_abs();
                    v.clamp = ins.vop3_clamp();
                    v.opsel = ins.vop3_opsel();
                    v.sdst = ins.vdst();
                }
            }
            _ => match ins.ext {
                Ext::Sdwa(d) => {
                    v.src[0] = if bits(d, 23, 1) != 0 { bits(d, 0, 8) as u16 } else { 256 + bits(d, 0, 8) as u16 };
                    if ins.enc != Enc::Vop1 {
                        let s1 = bits(ins.w0, 9, 8) as u16;
                        v.src[1] = if bits(d, 31, 1) != 0 { s1 } else { 256 + s1 };
                    }
                    v.neg = bits(d, 20, 1) | (bits(d, 28, 1) << 1);
                    v.abs = bits(d, 21, 1) | (bits(d, 29, 1) << 1);
                    let (ds, du) = if ins.enc == Enc::Vopc {
                        if bits(d, 15, 1) != 0 {
                            v.sdst = bits(d, 8, 7) as u16;
                        }
                        (6, 0)
                    } else {
                        v.clamp = bits(d, 13, 1) != 0;
                        v.omod = bits(d, 14, 2);
                        (bits(d, 8, 3), bits(d, 11, 2))
                    };
                    v.sdwa = Some((ds, du, [bits(d, 16, 3), bits(d, 24, 3)], [bits(d, 19, 1) != 0, bits(d, 27, 1) != 0]));
                }
                Ext::Dpp16(d) => {
                    v.src[0] = 256 + bits(d, 0, 8) as u16;
                    v.neg = bits(d, 20, 1) | (bits(d, 22, 1) << 1);
                    v.abs = bits(d, 21, 1) | (bits(d, 23, 1) << 1);
                    v.dpp16 = Some(d);
                }
                Ext::Dpp8(d, fi) => {
                    v.src[0] = 256 + bits(d, 0, 8) as u16;
                    v.dpp8 = Some((d, fi));
                }
                Ext::None => {}
            },
        }
        v
    }

    /// Raw source `k` of lane `l` (DPP, SDWA selection applied).
    fn vsrc(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<u32> {
        let op = v.src[k];
        let raw = if k == 0 && (v.dpp16.is_some() || v.dpp8.is_some()) {
            let src_lane = self.dpp_lane(w, v, l);
            match src_lane {
                Some(sl) => self.waves[w].v[(op - 256) as usize][sl],
                None => 0,
            }
        } else if op >= 256 {
            self.waves[w].v[(op - 256) as usize][l]
        } else {
            self.sop(w, ins, op)?
        };
        Ok(match v.sdwa {
            Some((_, _, sel, sx)) if k < 2 && sel[k] != 6 => {
                let (off, wd) = if sel[k] < 4 { (sel[k] * 8, 8) } else { ((sel[k] - 4) * 16, 16) };
                let x = (raw >> off) & ((1u32 << wd) - 1);
                if sx[k] { sext(x, wd) } else { x }
            }
            _ => raw,
        })
    }

    /// DPP source lane (None: invalid source, reads 0 / disables the lane).
    fn dpp_lane(&self, w: usize, v: &Vop, l: usize) -> Option<usize> {
        let exec = self.waves[w].exec();
        if let Some((d, fi)) = v.dpp8 {
            let s = (l & !7) | ((d >> 8 >> (3 * (l & 7))) & 7) as usize;
            return if fi || exec >> s & 1 != 0 { Some(s) } else { None };
        }
        let d = v.dpp16?;
        let ctrl = bits(d, 8, 9);
        let fi = bits(d, 18, 1) != 0;
        let row = l & !15;
        let i = l & 15;
        let s = match ctrl {
            0x000..=0x0FF => Some((i & !3) | ((ctrl >> (2 * (i & 3))) & 3) as usize),
            0x101..=0x10F => {
                let n = (ctrl & 15) as usize;
                (i + n <= 15).then_some(i + n)
            }
            0x111..=0x11F => {
                let n = (ctrl & 15) as usize;
                (i >= n).then(|| i - n)
            }
            0x121..=0x12F => Some((i + 16 - (ctrl & 15) as usize) & 15),
            0x140 => Some(15 - i),
            0x141 => Some((i & 8) | (7 - (i & 7))),
            0x150..=0x15F => Some((ctrl & 15) as usize),
            0x160..=0x16F => Some(i ^ (ctrl & 15) as usize),
            _ => None,
        }?;
        let s = row + s;
        if fi || exec >> s & 1 != 0 {
            Some(s)
        } else {
            None
        }
    }

    /// Whether lane `l` writes its result (EXEC, DPP row/bank masks and validity).
    fn lane_writes(&self, w: usize, v: &Vop, l: usize) -> bool {
        if self.waves[w].exec() >> l & 1 == 0 {
            return false;
        }
        if let Some(d) = v.dpp16 {
            let row_mask = bits(d, 28, 4);
            let bank_mask = bits(d, 24, 4);
            if row_mask >> ((l >> 4) & 3) & 1 == 0 || bank_mask >> ((l & 15) >> 2) & 1 == 0 {
                return false;
            }
            let bc = bits(d, 19, 1) != 0;
            if !bc && self.dpp_lane(w, v, l).is_none() {
                return false;
            }
        }
        true
    }

    /// 16-bit source `k` of lane `l` in the low bits: the low half, or the
    /// high half with VOP3 op_sel; inline float constants are f16 encodings.
    fn src16(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<u32> {
        const HALF_CONSTS: [u32; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
        let op = v.src[k];
        let raw = match op {
            240..=248 if !(k == 0 && (v.dpp16.is_some() || v.dpp8.is_some())) => HALF_CONSTS[(op - 240) as usize],
            _ => self.vsrc(w, ins, v, k, l)?,
        };
        let raw = if v.vop3 && v.opsel >> k & 1 != 0 { raw >> 16 } else { raw };
        Ok(raw & 0xFFFF)
    }

    /// f16 source `k` of lane `l` with abs/neg.
    fn fsrc16(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<f32> {
        let mut x = half_to_f32(self.src16(w, ins, v, k, l)? as u16);
        if v.abs >> k & 1 != 0 {
            x = x.abs();
        }
        if v.neg >> k & 1 != 0 {
            x = -x;
        }
        Ok(x)
    }

    /// Whether f32 denormals are flushed (FLOAT_MODE's f32 denormal mode not "keep both").
    fn f32_flush(&self) -> bool {
        (self.launch.float_mode >> 4) & 3 != 3
    }

    fn fsrc(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<f32> {
        let mut x = ftz(v.ftz, f(self.vsrc(w, ins, v, k, l)?));
        if v.abs >> k & 1 != 0 {
            x = x.abs();
        }
        if v.neg >> k & 1 != 0 {
            x = -x;
        }
        Ok(x)
    }

    fn fres(v: &Vop, x: f32) -> u32 {
        let mut x = match v.omod {
            1 => x * 2.0,
            2 => x * 4.0,
            3 => x * 0.5,
            _ => x,
        };
        if v.clamp {
            x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
        }
        u(ftz(v.ftz, x))
    }

    /// Writes a 32-bit result to lane `l` of the VGPR destination (SDWA dst).
    fn vwrite(&mut self, w: usize, v: &Vop, l: usize, x: u32) {
        let d = (v.dst & 255) as usize;
        let x = match v.sdwa {
            Some((ds, du, _, _)) if ds != 6 => {
                let (off, wd) = if ds < 4 { (ds * 8, 8) } else { ((ds - 4) * 16, 16) };
                let mask = ((1u64 << wd) - 1) as u32;
                let field = (x & mask) << off;
                match du {
                    2 => (self.waves[w].v[d][l] & !(mask << off)) | field,
                    1 => (sext(x & mask, wd) << off) & !((1u32 << off).wrapping_sub(1)),
                    _ => field,
                }
            }
            _ => x,
        };
        self.waves[w].v[d][l] = x;
    }

    /// The 64 bits of source `k`: a register pair or a constant (`sop64`).
    fn src64(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<u64> {
        let op = v.src[k];
        if op < 256 {
            return self.sop64(w, ins, op);
        }
        let r = op as usize - 256;
        Ok(self.waves[w].v[r][l] as u64 | (self.waves[w].v[r + 1][l] as u64) << 32)
    }

    /// The double of source `k` (a literal is its high dword), then abs and neg.
    fn fsrc64(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<f64> {
        let bits = self.src64(w, ins, v, k, l)?;
        let x = f64::from_bits(if v.src[k] == 255 { bits << 32 } else { bits });
        let x = if v.abs >> k & 1 != 0 { x.abs() } else { x };
        Ok(if v.neg >> k & 1 != 0 { -x } else { x })
    }

    fn valu(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let v = self.vop(ins);
        let lanes = self.lanes;
        // Compares.
        if let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) {
            let x = name.starts_with("v_cmpx_");
            let (cmp, ty) = rest.rsplit_once('_').ok_or("compare name")?;
            let mut mask = 0u64;
            for l in 0..lanes {
                if self.waves[w].exec() >> l & 1 == 0 {
                    continue;
                }
                let c = match ty {
                    "f32" => {
                        let a = self.fsrc(w, ins, &v, 0, l)?;
                        let b = self.fsrc(w, ins, &v, 1, l)?;
                        if cmp == "class" {
                            class_f32(a, self.vsrc(w, ins, &v, 1, l)?)
                        } else {
                            fcmp(cmp, a, b).ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
                        }
                    }
                    "i32" | "u32" => {
                        let a = self.vsrc(w, ins, &v, 0, l)?;
                        let b = self.vsrc(w, ins, &v, 1, l)?;
                        int_cmp(cmp, a, b, ty == "i32").ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
                    }
                    "i16" | "u16" => {
                        let a = self.src16(w, ins, &v, 0, l)?;
                        let b = self.src16(w, ins, &v, 1, l)?;
                        let (a, b) = if ty == "i16" { (sext(a, 16), sext(b, 16)) } else { (a, b) };
                        int_cmp(cmp, a, b, ty == "i16").ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
                    }
                    "f64" if cmp != "class" => {
                        let a = self.fsrc64(w, ins, &v, 0, l)?;
                        let b = self.fsrc64(w, ins, &v, 1, l)?;
                        fcmp(cmp, a, b).ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
                    }
                    "f16" if cmp != "class" => {
                        let a = self.fsrc16(w, ins, &v, 0, l)?;
                        let b = self.fsrc16(w, ins, &v, 1, l)?;
                        fcmp(cmp, a, b).ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?
                    }
                    _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
                };
                if c {
                    mask |= 1 << l;
                }
            }
            let wv = &mut self.waves[w];
            if x {
                wv.set_exec(mask);
            } else {
                wv.set_mask(v.sdst as usize, mask, lanes);
            }
            return Ok(());
        }
        match name {
            "v_lshlrev_b64" | "v_lshrrev_b64" => {
                let d = (v.dst & 255) as usize;
                for l in 0..lanes {
                    if !self.lane_writes(w, &v, l) {
                        continue;
                    }
                    let by = self.vsrc(w, ins, &v, 0, l)? & 63;
                    let x = self.src64(w, ins, &v, 1, l)?;
                    let x = if name == "v_lshlrev_b64" { x << by } else { x >> by };
                    (self.waves[w].v[d][l], self.waves[w].v[d + 1][l]) = (x as u32, (x >> 32) as u32);
                }
                return Ok(());
            }
            "v_readfirstlane_b32" => {
                let exec = self.waves[w].exec();
                let l = if exec == 0 { 0 } else { exec.trailing_zeros() as usize };
                let x = self.vsrc(w, ins, &v, 0, l)?;
                self.waves[w].set_s(v.dst as usize, x);
                return Ok(());
            }
            "v_readlane_b32" => {
                let l = (self.sop(w, ins, v.src[1])? as usize) & (lanes - 1);
                let x = self.vsrc(w, ins, &v, 0, l)?;
                self.waves[w].set_s(v.dst as usize, x);
                return Ok(());
            }
            "v_writelane_b32" => {
                let x = self.sop(w, ins, v.src[0])?;
                let l = (self.sop(w, ins, v.src[1])? as usize) & (lanes - 1);
                self.waves[w].v[(v.dst & 255) as usize][l] = x;
                return Ok(());
            }
            "v_nop" | "v_pipeflush" | "v_clrexcp" => return Ok(()),
            "v_permlane16_b32" | "v_permlanex16_b32" => return self.permlane(w, ins, &v, name),
            _ => {}
        }
        // Carry-out / carry-in arithmetic (VOP2 writes VCC, VOP3B an SGPR pair).
        if matches!(name, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32") {
            let cin_src = if v.vop3 { v.src[2] as usize } else { VCC };
            let cin = self.waves[w].s64(cin_src);
            let mut cout = 0u64;
            for l in 0..lanes {
                if !self.lane_writes(w, &v, l) {
                    continue;
                }
                let a = self.vsrc(w, ins, &v, 0, l)? as u64;
                let b = self.vsrc(w, ins, &v, 1, l)? as u64;
                let c = (cin >> l) & 1;
                let (r, carry) = match name {
                    "v_add_co_u32" => (a + b, (a + b) >> 32 != 0),
                    "v_sub_co_u32" => (a.wrapping_sub(b), b > a),
                    "v_subrev_co_u32" => (b.wrapping_sub(a), a > b),
                    "v_addc_co_u32" => (a + b + c, (a + b + c) >> 32 != 0),
                    "v_subb_co_u32" => (a.wrapping_sub(b).wrapping_sub(c), b + c > a),
                    _ => (b.wrapping_sub(a).wrapping_sub(c), a + c > b),
                };
                let r = if v.clamp && carry { if name.contains("sub") { 0 } else { u32::MAX as u64 } } else { r };
                self.vwrite(w, &v, l, r as u32);
                if carry {
                    cout |= 1 << l;
                }
            }
            self.waves[w].set_mask(v.sdst as usize, cout, lanes);
            return Ok(());
        }
        let exec = self.waves[w].exec();
        let mut results: Vec<(usize, u32)> = Vec::with_capacity(lanes);
        for l in 0..lanes {
            if !self.lane_writes(w, &v, l) {
                continue;
            }
            let us = |k: usize| self.vsrc(w, ins, &v, k, l);
            let fs = |k: usize| self.fsrc(w, ins, &v, k, l);
            let r: u32 = match name {
                // Source modifiers act on the sign bit (as translated).
                "v_mov_b32" => self.bsrc(w, ins, &v, 0, l)?,
                "v_cndmask_b32" => {
                    let m = if v.vop3 { self.waves[w].s64(v.src[2] as usize) } else { self.waves[w].s64(VCC) };
                    let a = self.bsrc(w, ins, &v, 0, l)?;
                    let b = self.bsrc(w, ins, &v, 1, l)?;
                    if m >> l & 1 != 0 { b } else { a }
                }
                "v_add_f32" => Self::fres(&v, fs(0)? + fs(1)?),
                "v_sub_f32" => Self::fres(&v, fs(0)? - fs(1)?),
                "v_subrev_f32" => Self::fres(&v, fs(1)? - fs(0)?),
                "v_mul_f32" => Self::fres(&v, fs(0)? * fs(1)?),
                "v_mul_legacy_f32" => {
                    let (a, b) = (fs(0)?, fs(1)?);
                    Self::fres(&v, if a == 0.0 || b == 0.0 { 0.0 } else { a * b })
                }
                "v_mac_f32" | "v_fmac_f32" => {
                    let c = ftz(v.ftz, f(self.waves[w].v[(v.dst & 255) as usize][l]));
                    let (a, b) = (fs(0)?, fs(1)?);
                    Self::fres(&v, if name == "v_fmac_f32" { a.mul_add(b, c) } else { ftz(v.ftz, a * b) + c })
                }
                // D.f32 = S0.f16[0] * S1.f16[0] + S0.f16[1] * S1.f16[1] + D.f32: the half products
                // are exact; the sum is rounded once (in f64, exact but for far-apart exponents).
                "v_dot2c_f32_f16" => {
                    let c = ftz(v.ftz, f(self.waves[w].v[(v.dst & 255) as usize][l])) as f64;
                    let (a, b) = (us(0)?, us(1)?);
                    let h = |x: u32, hi: u32| half_to_f32((x >> (16 * hi)) as u16) as f64;
                    Self::fres(&v, (h(a, 0) * h(b, 0) + h(a, 1) * h(b, 1) + c) as f32)
                }
                "v_mad_f32" | "v_fma_f32" => {
                    let (a, b, c) = (fs(0)?, fs(1)?, fs(2)?);
                    Self::fres(&v, if name == "v_fma_f32" { a.mul_add(b, c) } else { ftz(v.ftz, a * b) + c })
                }
                "v_madmk_f32" | "v_fmamk_f32" => {
                    let k = ftz(v.ftz, f(self.lit(ins)));
                    let (a, b) = (fs(0)?, fs(1)?);
                    Self::fres(&v, if name == "v_fmamk_f32" { a.mul_add(k, b) } else { ftz(v.ftz, a * k) + b })
                }
                "v_madak_f32" | "v_fmaak_f32" => {
                    let k = ftz(v.ftz, f(self.lit(ins)));
                    let (a, b) = (fs(0)?, fs(1)?);
                    Self::fres(&v, if name == "v_fmaak_f32" { a.mul_add(b, k) } else { ftz(v.ftz, a * b) + k })
                }
                "v_min_f32" => Self::fres(&v, fmin(fs(0)?, fs(1)?)),
                "v_max_f32" => Self::fres(&v, fmax(fs(0)?, fs(1)?)),
                "v_min3_f32" => Self::fres(&v, fmin(fmin(fs(0)?, fs(1)?), fs(2)?)),
                "v_max3_f32" => Self::fres(&v, fmax(fmax(fs(0)?, fs(1)?), fs(2)?)),
                "v_med3_f32" => {
                    let (a, b, c) = (fs(0)?, fs(1)?, fs(2)?);
                    Self::fres(&v, med3_f32(a, b, c))
                }
                "v_mul_i32_i24" => (sext(us(0)?, 24) as i32).wrapping_mul(sext(us(1)?, 24) as i32) as u32,
                "v_mul_hi_i32_i24" => ((sext(us(0)?, 24) as i32 as i64 * sext(us(1)?, 24) as i32 as i64) >> 32) as u32,
                "v_mul_u32_u24" => (us(0)? & 0xFF_FFFF).wrapping_mul(us(1)? & 0xFF_FFFF),
                "v_mul_hi_u32_u24" => (((us(0)? & 0xFF_FFFF) as u64 * (us(1)? & 0xFF_FFFF) as u64) >> 32) as u32,
                "v_mad_i32_i24" => (sext(us(0)?, 24) as i32).wrapping_mul(sext(us(1)?, 24) as i32).wrapping_add(us(2)? as i32) as u32,
                "v_mad_u32_u24" => (us(0)? & 0xFF_FFFF).wrapping_mul(us(1)? & 0xFF_FFFF).wrapping_add(us(2)?),
                "v_mul_lo_u32" | "v_mul_lo_i32" => us(0)?.wrapping_mul(us(1)?),
                "v_mul_hi_u32" => ((us(0)? as u64 * us(1)? as u64) >> 32) as u32,
                "v_mul_hi_i32" => ((us(0)? as i32 as i64 * us(1)? as i32 as i64) >> 32) as u32,
                "v_min_i32" => (us(0)? as i32).min(us(1)? as i32) as u32,
                "v_max_i32" => (us(0)? as i32).max(us(1)? as i32) as u32,
                "v_min_u32" => us(0)?.min(us(1)?),
                "v_max_u32" => us(0)?.max(us(1)?),
                "v_min3_i32" => (us(0)? as i32).min(us(1)? as i32).min(us(2)? as i32) as u32,
                "v_max3_i32" => (us(0)? as i32).max(us(1)? as i32).max(us(2)? as i32) as u32,
                "v_min3_u32" => us(0)?.min(us(1)?).min(us(2)?),
                "v_max3_u32" => us(0)?.max(us(1)?).max(us(2)?),
                "v_med3_i32" => {
                    let (a, b, c) = (us(0)? as i32, us(1)? as i32, us(2)? as i32);
                    a.min(b).max(a.max(b).min(c)) as u32
                }
                "v_med3_u32" => {
                    let (a, b, c) = (us(0)?, us(1)?, us(2)?);
                    a.min(b).max(a.max(b).min(c))
                }
                "v_lshrrev_b32" => us(1)? >> (us(0)? & 31),
                "v_ashrrev_i32" => ((us(1)? as i32) >> (us(0)? & 31)) as u32,
                "v_lshlrev_b32" => us(1)? << (us(0)? & 31),
                "v_and_b32" => us(0)? & us(1)?,
                "v_or_b32" => us(0)? | us(1)?,
                "v_xor_b32" => us(0)? ^ us(1)?,
                "v_xnor_b32" => !(us(0)? ^ us(1)?),
                "v_not_b32" => !us(0)?,
                "v_bfrev_b32" => us(0)?.reverse_bits(),
                "v_ffbh_u32" => {
                    let x = us(0)?;
                    if x == 0 { u32::MAX } else { x.leading_zeros() }
                }
                "v_ffbl_b32" => {
                    let x = us(0)?;
                    if x == 0 { u32::MAX } else { x.trailing_zeros() }
                }
                "v_ffbh_i32" => {
                    let x = us(0)? as i32;
                    if x == 0 || x == -1 { u32::MAX } else { (if x < 0 { !x } else { x } as u32).leading_zeros() }
                }
                "v_add_u32" | "v_add_nc_u32" => {
                    let (r, c) = us(0)?.overflowing_add(us(1)?);
                    if v.clamp && c { u32::MAX } else { r }
                }
                "v_sub_u32" | "v_sub_nc_u32" => {
                    let (a, b) = (us(0)?, us(1)?);
                    if v.clamp && b > a { 0 } else { a.wrapping_sub(b) }
                }
                "v_subrev_u32" | "v_subrev_nc_u32" => {
                    let (a, b) = (us(0)?, us(1)?);
                    if v.clamp && a > b { 0 } else { b.wrapping_sub(a) }
                }
                "v_add_i32" | "v_add_nc_i32" => {
                    let (a, b) = (us(0)? as i32, us(1)? as i32);
                    if v.clamp { a.saturating_add(b) as u32 } else { a.wrapping_add(b) as u32 }
                }
                "v_sub_i32" | "v_sub_nc_i32" => {
                    let (a, b) = (us(0)? as i32, us(1)? as i32);
                    if v.clamp { a.saturating_sub(b) as u32 } else { a.wrapping_sub(b) as u32 }
                }
                "v_add3_u32" => us(0)?.wrapping_add(us(1)?).wrapping_add(us(2)?),
                "v_xad_u32" => (us(0)? ^ us(1)?).wrapping_add(us(2)?),
                "v_lshl_add_u32" => (us(0)? << (us(1)? & 31)).wrapping_add(us(2)?),
                "v_add_lshl_u32" => us(0)?.wrapping_add(us(1)?) << (us(2)? & 31),
                "v_lshl_or_b32" => (us(0)? << (us(1)? & 31)) | us(2)?,
                "v_and_or_b32" => (us(0)? & us(1)?) | us(2)?,
                "v_or3_b32" => us(0)? | us(1)? | us(2)?,
                "v_xor3_b32" => us(0)? ^ us(1)? ^ us(2)?,
                "v_bfe_u32" => bfe(us(0)?, us(1)?, us(2)?, false),
                "v_bfe_i32" => bfe(us(0)?, us(1)?, us(2)?, true),
                "v_bfi_b32" => {
                    let m = us(0)?;
                    (m & us(1)?) | (!m & us(2)?)
                }
                "v_bfm_b32" => (1u32.checked_shl(us(0)? & 31).unwrap_or(0).wrapping_sub(1)) << (us(1)? & 31),
                "v_bcnt_u32_b32" => us(0)?.count_ones().wrapping_add(us(1)?),
                "v_mbcnt_lo_u32_b32" => {
                    let below = if l >= 32 { u32::MAX } else { (1u32 << l).wrapping_sub(1) };
                    (us(0)? & below).count_ones().wrapping_add(us(1)?)
                }
                "v_mbcnt_hi_u32_b32" => {
                    let below = if l < 32 { 0 } else { (1u32 << (l - 32)).wrapping_sub(1) };
                    (us(0)? & below).count_ones().wrapping_add(us(1)?)
                }
                "v_alignbit_b32" => ((((us(0)? as u64) << 32) | us(1)? as u64) >> (us(2)? & 31)) as u32,
                "v_alignbyte_b32" => ((((us(0)? as u64) << 32) | us(1)? as u64) >> (8 * (us(2)? & 3))) as u32,
                "v_perm_b32" => {
                    let (a, b, sel) = (us(0)?, us(1)?, us(2)?);
                    let bytes = ((a as u64) << 32) | b as u64;
                    let mut r = 0u32;
                    for k in 0..4 {
                        let s = (sel >> (8 * k)) & 0xFF;
                        let byte = match s {
                            0..=7 => ((bytes >> (8 * s)) & 0xFF) as u32,
                            8..=11 => {
                                let src = (bytes >> (8 * ((s - 8) * 2 + 1))) & 0x80;
                                if src != 0 { 0xFF } else { 0 }
                            }
                            12 => 0,
                            _ => 0xFF,
                        };
                        r |= byte << (8 * k);
                    }
                    r
                }
                "v_cvt_f32_i32" => Self::fres(&v, us(0)? as i32 as f32),
                "v_cvt_f32_u32" => Self::fres(&v, us(0)? as f32),
                "v_cvt_u32_f32" => {
                    let x = fs(0)?;
                    if x.is_nan() { 0 } else { x as u32 }
                }
                "v_cvt_i32_f32" => {
                    let x = fs(0)?;
                    if x.is_nan() { 0 } else { x as i32 as u32 }
                }
                "v_cvt_rpi_i32_f32" => (fs(0)? + 0.5).floor() as i32 as u32,
                "v_cvt_flr_i32_f32" => fs(0)?.floor() as i32 as u32,
                "v_cvt_f32_ubyte0" => u((us(0)? & 0xFF) as f32),
                "v_cvt_f32_ubyte1" => u(((us(0)? >> 8) & 0xFF) as f32),
                "v_cvt_f32_ubyte2" => u(((us(0)? >> 16) & 0xFF) as f32),
                "v_cvt_f32_ubyte3" => u((us(0)? >> 24) as f32),
                // (The other half of the destination is kept.)
                "v_cvt_f16_f32" => {
                    let r = f32_to_half(f32::from_bits(Self::fres(&v, fs(0)?))) as u32;
                    let old = self.waves[w].v[(v.dst & 255) as usize][l];
                    if v.sdwa.is_some() {
                        r
                    } else if v.opsel & 8 != 0 {
                        (old & 0xFFFF) | (r << 16)
                    } else {
                        (old & 0xFFFF_0000) | r
                    }
                }
                "v_pk_fmac_f16" => {
                    if ins.enc != Enc::Vop2 || v.sdwa.is_some() {
                        return Err(format!("{:#x}: {name} in this encoding not emulated", ins.pc));
                    }
                    let a = us(0)?;
                    let b = us(1)?;
                    let old = self.waves[w].v[(v.dst & 255) as usize][l];
                    let mut result = 0;
                    for shift in [0, 16] {
                        let x = half_to_f32((a >> shift) as u16) as f64;
                        let y = half_to_f32((b >> shift) as u16) as f64;
                        let z = half_to_f32((old >> shift) as u16) as f64;
                        result |= u32::from(f64_to_half(x * y + z)) << shift;
                    }
                    result
                }
                "v_cvt_f32_f16" => Self::fres(&v, half_to_f32(us(0)? as u16)),
                // Exact f32 widenings retain every f16 value, including denormals. The
                // non-IEEE min/max NaN and signed-zero rules are shared with f32;
                // med3 with any NaN is min3, rather than the finite median.
                "v_min3_f16" | "v_max3_f16" | "v_med3_f16" => {
                    let a = self.fsrc16(w, ins, &v, 0, l)?;
                    let b = self.fsrc16(w, ins, &v, 1, l)?;
                    let c = self.fsrc16(w, ins, &v, 2, l)?;
                    let x = match name {
                        "v_min3_f16" => fmin(fmin(a, b), c),
                        "v_max3_f16" => fmax(fmax(a, b), c),
                        _ => med3_f32(a, b, c),
                    };
                    let h = f32_to_half(f32::from_bits(Self::fres(&v, x))) as u32;
                    let old = self.waves[w].v[(v.dst & 255) as usize][l];
                    if v.sdwa.is_some() {
                        h
                    } else if v.opsel & 8 != 0 {
                        (old & 0xFFFF) | (h << 16)
                    } else {
                        (old & 0xFFFF_0000) | h
                    }
                }
                // f16 arithmetic: exact in f64 (11-bit significands, exponents within 2^-24..2^16), one
                // rounding to f16; the destination's other half is kept (the high half with op_sel[3]).
                "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_fma_f16" | "v_min_f16" | "v_max_f16" | "v_exp_f16" | "v_rcp_f16" | "v_ldexp_f16" => {
                    let a = self.fsrc16(w, ins, &v, 0, l)? as f64;
                    let b = if matches!(name, "v_exp_f16" | "v_rcp_f16" | "v_ldexp_f16") { 0.0 } else { self.fsrc16(w, ins, &v, 1, l)? as f64 };
                    let x = match name {
                        // D.f16 = S0.f16 * 2^S1.i16 (the exponent's low half, signed); past +-80
                        // every finite non-zero half is already infinite or zero.
                        "v_ldexp_f16" => {
                            let k = sext(self.src16(w, ins, &v, 1, l)?, 16) as i32;
                            if a == 0.0 || !a.is_finite() { a } else { a * 2f64.powi(k.clamp(-80, 80)) }
                        }
                        "v_exp_f16" => a.exp2(),
                        "v_rcp_f16" => a.recip(),
                        "v_add_f16" => a + b,
                        "v_sub_f16" => a - b,
                        "v_subrev_f16" => b - a,
                        "v_mul_f16" => a * b,
                        "v_fma_f16" => a * b + self.fsrc16(w, ins, &v, 2, l)? as f64,
                        "v_min_f16" => fmin(a as f32, b as f32) as f64,
                        "v_max_f16" => fmax(a as f32, b as f32) as f64,
                        _ => unreachable!(),
                    };
                    let mut r = f64_to_half(x);
                    if v.clamp {
                        r = f64_to_half(half_to_f32(r).clamp(0.0, 1.0) as f64);
                    }
                    let r = r as u32;
                    let old = self.waves[w].v[(v.dst & 255) as usize][l];
                    if v.sdwa.is_some() {
                        r
                    } else if v.opsel & 8 != 0 {
                        (old & 0xFFFF) | (r << 16)
                    } else {
                        (old & 0xFFFF_0000) | r
                    }
                }

                "v_pack_b32_f16" => {
                    let low = (us(0)? >> (16 * (v.opsel & 1))) & 0xffff;
                    let high = (us(1)? >> (16 * ((v.opsel >> 1) & 1))) & 0xffff;
                    low | high << 16
                }
                "v_cvt_pkrtz_f16_f32" => f32_to_half_rtz(fs(0)?) as u32 | ((f32_to_half_rtz(fs(1)?) as u32) << 16),
                "v_cvt_pk_i16_i32" => {
                    let s = |x: u32| (x as i32).clamp(-32768, 32767) as u32 & 0xFFFF;
                    s(us(0)?) | (s(us(1)?) << 16)
                }
                "v_cvt_pk_u16_u32" => us(0)?.min(0xFFFF) | (us(1)?.min(0xFFFF) << 16),
                "v_cvt_pk_u8_f32" => {
                    let x = fs(0)?;
                    let byte = (us(1)? & 3) * 8;
                    let q = (x.round_ties_even().clamp(0.0, 255.0)) as u32;
                    (us(2)? & !(0xFF << byte)) | (q << byte)
                }
                "v_fract_f32" => {
                    // Below 1.0 (a tiny negative x would round to 1.0); an infinity gives NaN.
                    let x = fs(0)?;
                    let d = x - x.floor();
                    Self::fres(&v, if d >= 1.0 { f32::from_bits(0x3F7F_FFFF) } else { d })
                }
                "v_trunc_f32" => Self::fres(&v, fs(0)?.trunc()),
                "v_ceil_f32" => Self::fres(&v, fs(0)?.ceil()),
                "v_rndne_f32" => Self::fres(&v, fs(0)?.round_ties_even()),
                "v_floor_f32" => Self::fres(&v, fs(0)?.floor()),
                "v_exp_f32" => Self::fres(&v, fs(0)?.exp2()),
                "v_log_f32" => Self::fres(&v, fs(0)?.log2()),
                "v_rcp_f32" | "v_rcp_iflag_f32" => Self::fres(&v, 1.0 / fs(0)?),
                "v_rsq_f32" => Self::fres(&v, 1.0 / fs(0)?.sqrt()),
                "v_sqrt_f32" => Self::fres(&v, fs(0)?.sqrt()),
                "v_sin_f32" => Self::fres(&v, (fs(0)? * std::f32::consts::TAU).sin()),
                "v_cos_f32" => Self::fres(&v, (fs(0)? * std::f32::consts::TAU).cos()),
                "v_ldexp_f32" => Self::fres(&v, fs(0)? * 2f32.powi(us(1)? as i32)),
                "v_frexp_exp_i32_f32" => {
                    let x = fs(0)?;
                    if x == 0.0 || !x.is_finite() { 0 } else { ((x.to_bits() >> 23 & 0xFF) as i32 - 126) as u32 }
                }
                "v_frexp_mant_f32" => {
                    let x = fs(0)?;
                    if x == 0.0 || !x.is_finite() { u(x) } else { (x.to_bits() & 0x807F_FFFF) | (126 << 23) }
                }
                "v_lerp_u8" => {
                    let (a, b, c) = (us(0)?, us(1)?, us(2)?);
                    let mut r = 0;
                    for k in 0..4 {
                        let x = (a >> (8 * k)) & 0xFF;
                        let y = (b >> (8 * k)) & 0xFF;
                        let rr = (c >> (8 * k)) & 1;
                        r |= ((x + y + rr) >> 1) << (8 * k);
                    }
                    r
                }
                "v_sad_u32" => us(0)?.abs_diff(us(1)?).wrapping_add(us(2)?),
                // Sums of the byte (half) differences plus c; sad_hi_u8 adds the sum at bit 16.
                "v_sad_u8" | "v_sad_hi_u8" | "v_sad_u16" | "v_msad_u8" => {
                    let (x, y, c) = (us(0)?, us(1)?, us(2)?);
                    let (w, n) = if name == "v_sad_u16" { (16, 2) } else { (8, 4) };
                    let m = (1u32 << w) - 1;
                    // (msad_u8: bytes whose src1 byte is 0 do not count.)
                    let sum: u32 = (0..n).map(|i| ((x >> (w * i)) & m, (y >> (w * i)) & m)).filter(|&(_, y)| name != "v_msad_u8" || y != 0).map(|(x, y)| x.abs_diff(y)).sum();
                    if name == "v_sad_hi_u8" { (sum << 16).wrapping_add(c) } else { sum.wrapping_add(c) }
                }
                "v_movrels_b32" => {
                    let m0 = self.waves[w].s[M0];
                    let src = ((v.src[0] - 256) as u32 + m0) as usize & 255;
                    self.waves[w].v[src][l]
                }
                "v_movreld_b32" => {
                    let m0 = self.waves[w].s[M0] as usize;
                    let x = us(0)?;
                    let d = ((v.dst & 255) as usize + m0) & 255;
                    results.push((l | (d << 8) | (1 << 20), x));
                    continue;
                }
                "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                    let (x, y, z) = (fs(0)?, fs(1)?, fs(2)?);
                    u(cube(name, x, y, z))
                }
                // 16-bit integer arithmetic (VOP3 on gfx10): the result goes to
                // the low half (the high half with op_sel[3]); the other half
                // is kept.
                "v_add_u16" | "v_sub_u16" | "v_add_i16" | "v_sub_i16" | "v_mul_lo_u16" | "v_max_u16" | "v_max_i16" | "v_min_u16" | "v_min_i16" | "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" | "v_mad_u16" | "v_mad_i16" => {
                    let signed = name.ends_with("i16");
                    let s16 = |k: usize| -> R<u32> {
                        let x = self.src16(w, ins, &v, k, l)?;
                        Ok(if signed { sext(x, 16) } else { x })
                    };
                    let (a, b) = (s16(0)?, s16(1)?);
                    let (ai, bi) = (a as i32, b as i32);
                    let r = match name {
                        "v_add_u16" => {
                            let r = a + b;
                            if v.clamp { r.min(0xFFFF) } else { r }
                        }
                        "v_sub_u16" => {
                            if v.clamp && b > a { 0 } else { a.wrapping_sub(b) }
                        }
                        "v_add_i16" | "v_sub_i16" => {
                            let r = if name == "v_add_i16" { ai + bi } else { ai - bi };
                            (if v.clamp { r.clamp(-32768, 32767) } else { r }) as u32
                        }
                        "v_mul_lo_u16" => a.wrapping_mul(b),
                        "v_max_u16" => a.max(b),
                        "v_min_u16" => a.min(b),
                        "v_max_i16" => ai.max(bi) as u32,
                        "v_min_i16" => ai.min(bi) as u32,
                        "v_lshlrev_b16" => b << (a & 15),
                        "v_lshrrev_b16" => b >> (a & 15),
                        "v_ashrrev_i16" => (sext(b, 16) as i32 >> (a & 15)) as u32,
                        _ => {
                            let c = s16(2)?;
                            let r = a.wrapping_mul(b).wrapping_add(c);
                            match (v.clamp, signed) {
                                (false, _) => r,
                                (true, true) => (r as i32).clamp(-32768, 32767) as u32,
                                (true, false) => r.min(0xFFFF),
                            }
                        }
                    } & 0xFFFF;
                    let old = self.waves[w].v[(v.dst & 255) as usize][l];
                    if v.sdwa.is_some() {
                        r
                    } else if v.opsel & 8 != 0 {
                        (old & 0xFFFF) | (r << 16)
                    } else {
                        (old & 0xFFFF_0000) | r
                    }
                }
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            };
            results.push((l, r));
        }
        let _ = exec;
        for (l, r) in results {
            if l & (1 << 20) != 0 {
                let d = (l >> 8) & 255;
                self.waves[w].v[d][l & 255] = r;
            } else {
                self.vwrite(w, &v, l, r);
            }
        }
        Ok(())
    }

    /// Source `k` with abs/neg as sign-bit operations (moves, selects).
    fn bsrc(&self, w: usize, ins: &Inst, v: &Vop, k: usize, l: usize) -> R<u32> {
        let mut x = self.vsrc(w, ins, v, k, l)?;
        if v.abs >> k & 1 != 0 {
            x &= 0x7FFF_FFFF;
        }
        if v.neg >> k & 1 != 0 {
            x ^= 0x8000_0000;
        }
        Ok(x)
    }

    // -----------------------------------------------------------------------
    // LDS

    fn lds_rd(&self, a: u32, n: usize) -> u64 {
        let mut x = 0u64;
        for k in 0..n {
            let b = self.lds.get(a as usize + k).copied().unwrap_or(0);
            x |= (b as u64) << (8 * k);
        }
        x
    }

    fn lds_wr(&mut self, a: u32, n: usize, x: u64) {
        for k in 0..n {
            if let Some(b) = self.lds.get_mut(a as usize + k) {
                *b = (x >> (8 * k)) as u8;
            }
        }
    }

    /// GDS instructions: append/consume, read/write and 32-bit atomics, one lane after another
    /// (lanes are waves of one, as in the translation). The address is M0's base plus the
    /// offset (plus the VGPR address but for append/consume/ordered count); an access at or
    /// past M0's size is dropped and a returning one gives 0 (`gds_address`).
    fn gds_op(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let lanes = self.lanes;
        let exec = self.waves[w].exec();
        let m0 = self.waves[w].s[M0];
        let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
        let append = matches!(name, "ds_append" | "ds_consume" | "ds_ordered_count");
        let (addr, d0, vd) = (ins.ds_addr() as usize, ins.ds_data0() as usize, ins.vdst() as usize);
        let returns = append || name == "ds_read_b32" || name.contains("_rtn_");
        for l in (0..lanes).filter(|&l| exec >> l & 1 != 0) {
            let rel = if append { off16 } else { off16.wrapping_add(self.waves[w].v[addr][l]) };
            // ds_ordered_count: the counter at M0's base + index × 4 (offset0[7:2]); the offset
            // fields are no address and M0[15:0] no size (as `translate::mem::gds`).
            let at = if name == "ds_ordered_count" {
                Some(((m0 >> 16).wrapping_add(((ins.ds_offset0() >> 2) & 0x3F) * 4) & (crate::translate::GDS_BYTES - 1)) & !3)
            } else {
                gds_address(m0, rel)
            };
            let Some(a) = at else {
                if returns {
                    self.waves[w].v[vd][l] = 0;
                }
                continue;
            };
            let a = a as usize;
            let old = u32::from_le_bytes(self.gds[a..a + 4].try_into().unwrap());
            // (ds_ordered_count's value is in the address VGPR, `vdst, vaddr`.)
            let data = if name == "ds_ordered_count" { self.waves[w].v[addr][l] } else { self.waves[w].v[d0][l] };
            let new = match name {
                "ds_append" => Some(old.wrapping_add(1)),
                "ds_consume" => Some(old.wrapping_sub(1)),
                "ds_ordered_count" | "ds_add_u32" | "ds_add_rtn_u32" => Some(old.wrapping_add(data)),
                "ds_sub_u32" | "ds_sub_rtn_u32" => Some(old.wrapping_sub(data)),
                "ds_write_b32" => Some(data),
                "ds_read_b32" => None,
                _ => return Err(format!("{:#x}: GDS {name} not emulated", ins.pc)),
            };
            if let Some(n) = new {
                self.gds[a..a + 4].copy_from_slice(&n.to_le_bytes());
            }
            if returns {
                self.waves[w].v[vd][l] = old;
            }
        }
        Ok(())
    }

    fn ds(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        if ins.ds_gds() {
            return self.gds_op(w, ins, name);
        }
        let lanes = self.lanes;
        let exec = self.waves[w].exec();
        let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
        let (o0, o1) = (ins.ds_offset0(), ins.ds_offset1());
        let addr = ins.ds_addr() as usize;
        let (d0, d1, vd) = (ins.ds_data0() as usize, ins.ds_data1() as usize, ins.vdst() as usize);
        let active: Vec<usize> = (0..lanes).filter(|&l| exec >> l & 1 != 0).collect();
        match name {
            "ds_swizzle_b32" => {
                // (The source is the ADDR operand: ds_swizzle has no data operand.)
                let a = ins.ds_addr() as usize;
                let src: Vec<u32> = (0..64).map(|l| self.waves[w].v[a][l]).collect();
                for &l in &active {
                    let s = if off16 & 0xC000 == 0xC000 {
                        // Rotate mode: by offset[9:5] lanes within 32, right when offset[10] is set.
                        let n = ((off16 >> 5) & 31) as usize;
                        let n = if off16 & 0x400 != 0 { (32 - n) & 31 } else { n };
                        let keep = (off16 & 31) as usize;
                        (l & !31) | ((((l & 31) + n) & 31 & !keep) | (l & keep))
                    } else if off16 & 0x8000 != 0 {
                        (l & !3) | ((off16 >> (2 * (l & 3))) & 3) as usize
                    } else {
                        let and = (off16 & 31) as usize;
                        let or = ((off16 >> 5) & 31) as usize;
                        let xor = ((off16 >> 10) & 31) as usize;
                        (l & !31) | ((((l & 31) & and) | or) ^ xor)
                    };
                    self.waves[w].v[vd][l] = if exec >> s & 1 != 0 { src[s] } else { 0 };
                }
                return Ok(());
            }
            "ds_bpermute_b32" | "ds_permute_b32" => {
                // (Within 32 lanes: a wave64's halves exchange apart.)
                let src: Vec<u32> = (0..64).map(|l| self.waves[w].v[d0][l]).collect();
                let mut out = self.waves[w].v[vd];
                if name == "ds_permute_b32" {
                    for &l in &active {
                        let t = ((self.waves[w].v[addr][l].wrapping_add(off16)) / 4) as usize & 31 | l & 32;
                        out[t] = src[l];
                    }
                } else {
                    for &l in &active {
                        let s = ((self.waves[w].v[addr][l].wrapping_add(off16)) / 4) as usize & 31 | l & 32;
                        out[l] = if exec >> s & 1 != 0 { src[s] } else { 0 };
                    }
                }
                self.waves[w].v[vd] = out;
                return Ok(());
            }
            _ => {}
        }
        let nb = |n: &str| -> usize {
            if n.ends_with("b128") {
                16
            } else if n.ends_with("b96") {
                12
            } else if n.ends_with("b64") {
                8
            } else {
                4
            }
        };
        for &l in &active {
            let a = if name.ends_with("_addtid_b32") { self.waves[w].s[M0].wrapping_add(l as u32 * 4) } else { self.waves[w].v[addr][l] };
            match name {
                "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" | "ds_write_addtid_b32" => {
                    let n = nb(name) / 4;
                    for k in 0..n {
                        let x = self.waves[w].v[d0 + k][l];
                        self.lds_wr(a.wrapping_add(off16) + 4 * k as u32, 4, x as u64);
                    }
                }
                "ds_write2_b32" | "ds_write2st64_b32" | "ds_write2_b64" | "ds_write2st64_b64" => {
                    let esz = if name.ends_with("b64") { 8 } else { 4 };
                    let st = if name.contains("st64") { 64 } else { 1 };
                    for (o, src) in [(o0, d0), (o1, d1)] {
                        let base = a.wrapping_add(o * esz * st);
                        for k in 0..(esz / 4) as usize {
                            let x = self.waves[w].v[src + k][l];
                            self.lds_wr(base + 4 * k as u32, 4, x as u64);
                        }
                    }
                }
                "ds_write_b8" | "ds_write_b16" | "ds_write_b8_d16_hi" | "ds_write_b16_d16_hi" => {
                    let n = if name.contains("b8") { 1 } else { 2 };
                    let mut x = self.waves[w].v[d0][l];
                    if name.ends_with("_hi") {
                        x >>= 16;
                    }
                    self.lds_wr(a.wrapping_add(off16), n, x as u64);
                }
                "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" | "ds_read_addtid_b32" => {
                    let n = nb(name) / 4;
                    for k in 0..n {
                        let x = self.lds_rd(a.wrapping_add(off16) + 4 * k as u32, 4) as u32;
                        self.waves[w].v[vd + k][l] = x;
                    }
                }
                "ds_read2_b32" | "ds_read2st64_b32" | "ds_read2_b64" | "ds_read2st64_b64" => {
                    let esz = if name.ends_with("b64") { 8 } else { 4 };
                    let st = if name.contains("st64") { 64 } else { 1 };
                    let mut dst = vd;
                    for o in [o0, o1] {
                        let base = a.wrapping_add(o * esz * st);
                        for k in 0..(esz / 4) as usize {
                            let x = self.lds_rd(base + 4 * k as u32, 4) as u32;
                            self.waves[w].v[dst][l] = x;
                            dst += 1;
                        }
                    }
                }
                "ds_read_u8" | "ds_read_i8" | "ds_read_u16" | "ds_read_i16" => {
                    let n = if name.ends_with('8') { 1 } else { 2 };
                    let x = self.lds_rd(a.wrapping_add(off16), n) as u32;
                    self.waves[w].v[vd][l] = if name.contains("_i") { sext(x, 8 * n as u32) } else { x };
                }
                n if n.ends_with("_u32") || n.ends_with("_i32") || n.ends_with("_b32") || matches!(n, "ds_min_f32" | "ds_max_f32" | "ds_min_rtn_f32" | "ds_max_rtn_f32") => {
                    let rtn = n.contains("_rtn_");
                    let op = n.trim_start_matches("ds_").replace("_rtn", "");
                    let ea = a.wrapping_add(off16);
                    let old = self.lds_rd(ea, 4) as u32;
                    let x = self.waves[w].v[d0][l];
                    let y = self.waves[w].v[d1][l];
                    let new = match op.as_str() {
                        "add_u32" => old.wrapping_add(x),
                        "sub_u32" => old.wrapping_sub(x),
                        "rsub_u32" => x.wrapping_sub(old),
                        "inc_u32" => if old >= x { 0 } else { old + 1 },
                        "dec_u32" => if old == 0 || old > x { x } else { old - 1 },
                        "min_i32" => (old as i32).min(x as i32) as u32,
                        "max_i32" => (old as i32).max(x as i32) as u32,
                        "min_u32" => old.min(x),
                        "max_u32" => old.max(x),
                        // (A NaN loses to a number, as `f32::min` and `max` have it.)
                        "min_f32" => f32::from_bits(old).min(f32::from_bits(x)).to_bits(),
                        "max_f32" => f32::from_bits(old).max(f32::from_bits(x)).to_bits(),
                        "and_b32" => old & x,
                        "or_b32" => old | x,
                        "xor_b32" => old ^ x,
                        "mskor_b32" => (old & !x) | y,
                        "wrxchg_b32" => x,
                        "cmpst_b32" => if old == x { y } else { old },
                        _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
                    };
                    self.lds_wr(ea, 4, new as u64);
                    if rtn {
                        self.waves[w].v[vd][l] = old;
                    }
                }
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Buffers

    fn rd(&mut self, a: u64, n: usize) -> Vec<u8> {
        let mut b = vec![0u8; n];
        if !self.env.read(a, &mut b) {
            b.iter_mut().for_each(|x| *x = 0);
        }
        b
    }

    fn buffer(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let lanes = self.lanes;
        let exec = self.waves[w].exec();
        let r = ins.buf_srsrc() as usize;
        let vs = vsharp(&self.waves[w].s[r..r + 4]);
        let soff = self.sop(w, ins, ins.buf_soffset())?;
        let va = ins.buf_vaddr() as usize;
        let vd = ins.vdst() as usize;
        let (idxen, offen) = (ins.buf_idxen(), ins.buf_offen());
        let typed = ins.enc == Enc::Mtbuf || name.contains("_format_");
        let fmt = if ins.enc == Enc::Mtbuf { ins.mtbuf_format() as u16 } else { vs.format };
        let elem = |n: &str| -> (usize, bool) {
            // (bytes, signed) of untyped accesses (a d16 access's size is its byte or short)
            let n = n.strip_suffix("_d16_hi").or_else(|| n.strip_suffix("_d16")).unwrap_or(n);
            if n.ends_with("dwordx4") {
                (16, false)
            } else if n.ends_with("dwordx3") {
                (12, false)
            } else if n.ends_with("dwordx2") {
                (8, false)
            } else if n.ends_with("dword") {
                (4, false)
            } else if n.ends_with("sbyte") {
                (1, true)
            } else if n.ends_with("ubyte") || n.ends_with("_byte") {
                (1, false)
            } else if n.ends_with("sshort") {
                (2, true)
            } else if n.ends_with("ushort") || n.ends_with("_short") {
                (2, false)
            } else {
                (4, false)
            }
        };
        let ncomp = if name.ends_with("_xyzw") {
            4
        } else if name.ends_with("_xyz") {
            3
        } else if name.ends_with("_xy") {
            2
        } else {
            1
        };
        let fm = format::gfx10(fmt);
        let esize = if typed { fm.map(|f| f.bytes()).unwrap_or(4) as u64 } else { elem(name).0 as u64 };
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let mut index = if idxen { self.waves[w].v[va][l] } else { 0 };
            if vs.add_tid {
                index = index.wrapping_add(l as u32);
            }
            let voff = if offen { self.waves[w].v[va + idxen as usize][l] } else { 0 };
            // SOFFSET contributes to the address and the raw bound, but not the structured
            // offset bound. The hardware's VGPR + immediate offset is a 32-bit sum.
            let voffset = voff.wrapping_add(ins.buf_offset()) as u64;
            let offset = if vs.swizzle { voff as u64 + ins.buf_offset() as u64 } else { voffset } + soff as u64;
            let oob_at = |delta: u64, payload: u64| {
                if !vs.swizzle {
                    vs.plain_vector_oob(index, voffset + delta, soff, payload)
                } else {
                    // Swizzled addresses retain the interpreter's earlier approximation.
                    match vs.oob {
                        3 => false,
                        _ if idxen && vs.stride != 0 => index >= vs.num_records || (vs.oob == 0 && offset + esize > vs.stride as u64),
                        _ => {
                            let size = if vs.stride == 0 { vs.num_records as u64 } else { vs.num_records as u64 * vs.stride as u64 };
                            index as u64 * vs.stride as u64 + offset + esize > size
                        }
                    }
                }
            };
            let oob = oob_at(0, esize);
            let a = vs.base + index as u64 * vs.stride as u64 + offset;
            if name.starts_with("buffer_load") || name.starts_with("tbuffer_load") {
                if typed {
                    let mut raw = [0u32; 4];
                    if !oob {
                        let b = self.rd(a, esize as usize);
                        for (k, c) in b.chunks(4).enumerate() {
                            let mut x = [0u8; 4];
                            x[..c.len()].copy_from_slice(c);
                            raw[k] = u32::from_le_bytes(x);
                        }
                    }
                    let vals = if oob { [0; 4] } else {
                        unpack(fmt, &raw).ok_or_else(|| format!("{:#x}: buffer format {fmt} not emulated", ins.pc))?.0
                    };
                    let float = fm.is_some_and(|f| f.num.is_float());
                    let vals = if ins.enc == Enc::Mtbuf || vs.format == 0 { vals } else { swizzle(&vals, vs.dst_sel, float) };
                    if name.contains("_d16_") {
                        // packed: two components a VGPR (x/z low, y/w high), f16 for float and normalized
                        // formats, the low 16 bits for integer ones; d16_hi_x writes the high half; the
                        // halves not written are kept
                        let hi = name.contains("_d16_hi_");
                        for k in 0..ncomp {
                            let x = if float { f32_to_half(f32::from_bits(vals[k])) as u32 } else { vals[k] & 0xFFFF };
                            let half = (k & 1 == 1) || hi;
                            let r = &mut self.waves[w].v[vd + k / 2][l];
                            *r = if half { (*r & 0xFFFF) | (x << 16) } else { (*r & 0xFFFF_0000) | x };
                        }
                    } else {
                        for k in 0..ncomp {
                            self.waves[w].v[vd + k][l] = vals[k];
                        }
                    }
                } else {
                    let (n, signed) = elem(name);
                    if n >= 4 {
                        for k in 0..n / 4 {
                            let delta = 4 * k as u64;
                            let x = if oob_at(delta, 4) { 0 } else {
                                u32::from_le_bytes(self.rd(a + delta, 4)[..4].try_into().unwrap())
                            };
                            self.waves[w].v[vd + k][l] = x;
                        }
                    } else {
                        let b = if oob { vec![0u8; n] } else { self.rd(a, n) };
                        let x = if n == 1 { b[0] as u32 } else { u16::from_le_bytes([b[0], b[1]]) as u32 };
                        let x = if signed { sext(x, 8 * n as u32) } else { x };
                        // A d16 load writes one half of the VGPR (the high one for _d16_hi) and
                        // keeps the other.
                        let r = &mut self.waves[w].v[vd][l];
                        *r = if name.ends_with("_d16_hi") {
                            (*r & 0xFFFF) | (x << 16)
                        } else if name.ends_with("_d16") {
                            (*r & 0xFFFF_0000) | (x & 0xFFFF)
                        } else {
                            x
                        };
                    }
                }
            } else if name.starts_with("buffer_store") || name.starts_with("tbuffer_store") {
                if typed {
                    if oob { continue; }
                    let mut vals = [0u32; 4];
                    if name.contains("_d16_") {
                        let float = fm.is_some_and(|f| f.num.is_float());
                        let hi = name.contains("_d16_hi_");
                        for (k, x) in vals.iter_mut().enumerate().take(ncomp) {
                            let r = self.sdata(w, vd + k / 2, l);
                            let h = if (k & 1 == 1) || hi { r >> 16 } else { r & 0xFFFF };
                            *x = if float {
                                half_to_f32(h as u16).to_bits()
                            } else if fm.is_some_and(|f| f.num == Num::Sint) {
                                sext(h, 16)
                            } else {
                                h
                            };
                        }
                    } else {
                        for (k, x) in vals.iter_mut().enumerate().take(ncomp) {
                            *x = self.sdata(w, vd + k, l);
                        }
                    }
                    let (raw, nbytes) = pack(fmt, &vals, false).ok_or_else(|| format!("{:#x}: buffer format {fmt} not emulated", ins.pc))?;
                    let bytes: Vec<u8> = raw.iter().flat_map(|x| x.to_le_bytes()).take(nbytes as usize).collect();
                    self.env.write(a, &bytes);
                } else {
                    let (n, _) = elem(name);
                    for k in 0..n.div_ceil(4) {
                        let delta = 4 * k as u64;
                        let width = (n - 4 * k).min(4);
                        if !oob_at(delta, width as u64) {
                            // (A _d16_hi store writes the VGPR's high half.)
                            let d = self.sdata(w, vd + k, l);
                            let bytes = if name.ends_with("_d16_hi") { d >> 16 } else { d }.to_le_bytes();
                            self.env.write(a + delta, &bytes[..width]);
                        }
                    }
                }
            } else if let Some(op) = name.strip_prefix("buffer_atomic_") {
                if oob {
                    continue;
                }
                let glc = ins.glc();
                if let Some(op) = op.strip_suffix("_x2") {
                    // (64-bit: the data in vd, vd+1, a cmpswap's compare value in vd+2, vd+3.)
                    let old = u64::from_le_bytes(self.rd(a, 8)[..8].try_into().unwrap());
                    let v = &self.waves[w].v;
                    let x = v[vd][l] as u64 | (v[vd + 1][l] as u64) << 32;
                    let cmp = if op.ends_with("cmpswap") { v[vd + 2][l] as u64 | (v[vd + 3][l] as u64) << 32 } else { 0 };
                    let new = atomic64(op, old, x, cmp).ok_or_else(|| format!("{:#x}: {name} not emulated", ins.pc))?;
                    self.env.write(a, &new.to_le_bytes());
                    if glc {
                        self.waves[w].v[vd][l] = old as u32;
                        self.waves[w].v[vd + 1][l] = (old >> 32) as u32;
                    }
                    continue;
                }
                let old = u32::from_le_bytes(self.rd(a, 4)[..4].try_into().unwrap());
                let x = self.waves[w].v[vd][l];
                let new = match op {
                    "fmin" => fmin32(old, x),
                    "fmax" => fmax32(old, x),
                    "fcmpswap" => {
                        // (Compared as floats: -0 equals +0, NaN equals nothing.)
                        let cmp = self.waves[w].v[vd + 1][l];
                        if f32::from_bits(old) == f32::from_bits(cmp) { x } else { old }
                    }
                    "add" => old.wrapping_add(x),
                    "sub" => old.wrapping_sub(x),
                    "smin" => (old as i32).min(x as i32) as u32,
                    "umin" => old.min(x),
                    "smax" => (old as i32).max(x as i32) as u32,
                    "umax" => old.max(x),
                    "and" => old & x,
                    "or" => old | x,
                    "xor" => old ^ x,
                    "inc" => if old >= x { 0 } else { old + 1 },
                    "dec" => if old == 0 || old > x { x } else { old - 1 },
                    "swap" => x,
                    "cmpswap" => {
                        let cmp = self.waves[w].v[vd + 1][l];
                        if old == cmp { x } else { old }
                    }
                    _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
                };
                self.env.write(a, &new.to_le_bytes());
                if glc {
                    self.waves[w].v[vd][l] = old;
                }
            } else {
                return Err(format!("{:#x}: {name} not emulated", ins.pc));
            }
        }
        Ok(())
    }

    fn global(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let lanes = self.lanes;
        let exec = self.waves[w].exec();
        let saddr = ins.flat_saddr();
        let va = ins.flat_addr() as usize;
        let vd = ins.vdst() as usize;
        let data = ins.flat_data() as usize;
        let off = ins.flat_offset() as i64;
        // Loads and stores of a byte or a short. Memory only (not the LDS or scratch apertures
        // of FLAT).
        let kind = name.trim_start_matches("flat_").trim_start_matches("global_");
        // (bytes, sign-extended, d16: into one half of the VGPR, keeping the other; hi: the high half)
        let small = match kind {
            "load_ubyte" | "store_byte" => Some((1, false, false, false)),
            "load_sbyte" => Some((1, true, false, false)),
            "load_ushort" | "store_short" => Some((2, false, false, false)),
            "load_sshort" => Some((2, true, false, false)),
            "store_byte_d16_hi" => Some((1, false, true, true)),
            "store_short_d16_hi" => Some((2, false, true, true)),
            "load_ubyte_d16" => Some((1, false, true, false)),
            "load_ubyte_d16_hi" => Some((1, false, true, true)),
            "load_sbyte_d16" => Some((1, true, true, false)),
            "load_sbyte_d16_hi" => Some((1, true, true, true)),
            "load_short_d16" => Some((2, false, true, false)),
            "load_short_d16_hi" => Some((2, false, true, true)),
            _ => None,
        };
        let n = if small.is_some() {
            0
        } else if name.ends_with("dwordx4") {
            16
        } else if name.ends_with("dwordx3") {
            12
        } else if name.ends_with("dwordx2") {
            8
        } else if name.ends_with("dword") {
            4
        } else {
            return Err(format!("{:#x}: {name} not emulated", ins.pc));
        };
        if let Some((bytes, signed, d16, hi)) = small {
            for l in 0..lanes {
                if exec >> l & 1 == 0 {
                    continue;
                }
                let base = if saddr != 0x7D && saddr != 0x7F && saddr < 106 { self.waves[w].s64(saddr as usize).wrapping_add(self.waves[w].v[va][l] as u64) } else { self.waves[w].v[va][l] as u64 | (self.waves[w].v[va + 1][l] as u64) << 32 };
                let a = (base as i64 + off) as u64;
                if ins.enc == Enc::Flat && matches!((a >> 32) as u32, crate::translate::SHARED_BASE | crate::translate::PRIVATE_BASE) {
                    return Err(format!("{:#x}: {name} on the LDS or scratch aperture not emulated", ins.pc));
                }
                if kind.starts_with("load") {
                    let b = self.rd(a, bytes);
                    let raw = if bytes == 1 { b[0] as u32 } else { u16::from_le_bytes([b[0], b[1]]) as u32 };
                    let width = 8 * bytes as u32;
                    let v = if signed { ((raw << (32 - width)) as i32 >> (32 - width)) as u32 } else { raw };
                    let old = self.waves[w].v[vd][l];
                    self.waves[w].v[vd][l] = match (d16, hi) {
                        (false, _) => v,
                        (true, false) => (old & 0xFFFF_0000) | (v & 0xFFFF),
                        (true, true) => (old & 0xFFFF) | (v << 16),
                    };
                } else {
                    let x = self.waves[w].v[data][l];
                    let x = if hi { x >> 16 } else { x };
                    self.env.write(a, &x.to_le_bytes()[..bytes]);
                }
            }
            return Ok(());
        }
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let base = if saddr != 0x7D && saddr != 0x7F && saddr < 106 { self.waves[w].s64(saddr as usize).wrapping_add(self.waves[w].v[va][l] as u64) } else { self.waves[w].v[va][l] as u64 | (self.waves[w].v[va + 1][l] as u64) << 32 };
            let a = (base as i64 + off) as u64;
            // FLAT: LDS and the lane's scratch memory have address ranges of their own.
            let aperture = if ins.enc == Enc::Flat { (a >> 32) as u32 } else { 0 };
            let at = (a as u32 & !3) as usize;
            if matches!(aperture, crate::translate::SHARED_BASE | crate::translate::PRIVATE_BASE) {
                let shared = aperture == crate::translate::SHARED_BASE;
                let words = crate::translate::SCRATCH_DWORDS as usize;
                for k in 0..n / 4 {
                    let i = at + 4 * k;
                    if name.contains("_load") {
                        self.waves[w].v[vd + k][l] = if shared { self.lds_rd(i as u32, 4) as u32 } else { self.scratch.get(&(w, l)).and_then(|m| m.get(i / 4)).copied().unwrap_or(0) };
                    } else {
                        let x = self.waves[w].v[data + k][l];
                        if shared {
                            self.lds_wr(i as u32, 4, x as u64);
                        } else if let Some(d) = self.scratch.entry((w, l)).or_insert_with(|| vec![0; words]).get_mut(i / 4) {
                            *d = x;
                        }
                    }
                }
                continue;
            }
            let name = name.replacen("flat_", "global_", 1);
            if name.starts_with("global_load") {
                let b = self.rd(a, n);
                for k in 0..n / 4 {
                    self.waves[w].v[vd + k][l] = u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
                }
            } else if name.starts_with("global_store") {
                let mut bytes = Vec::new();
                for k in 0..n / 4 {
                    bytes.extend_from_slice(&self.waves[w].v[data + k][l].to_le_bytes());
                }
                self.env.write(a, &bytes);
            } else {
                return Err(format!("{:#x}: {name} not emulated", ins.pc));
            }
        }
        Ok(())
    }

    /// SCRATCH, as the translator models it (`translate::mem::scratch`): byte address SADDR
    /// (else the VGPR) plus the offset into the lane's own dwords; dword accesses drop the low
    /// two bits; past `SCRATCH_DWORDS` loads read 0 and stores are dropped.
    fn scratch(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        let n_dw = crate::translate::SCRATCH_DWORDS as usize;
        let exec = self.waves[w].exec();
        let kind = name.strip_prefix("scratch_").unwrap_or(name);
        let sa = ins.flat_saddr() as usize;
        let (vd, data) = (ins.vdst() as usize, ins.flat_data() as usize);
        for l in 0..self.lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let wv = &self.waves[w];
            let base = if sa < crate::OP_NULL as usize { wv.s[sa] } else { wv.v[ins.flat_addr() as usize][l] };
            let a = base.wrapping_add(ins.flat_offset() as u32);
            let (d0, sh) = ((a >> 2) as usize, (a & 3) * 8);
            let mem = self.scratch.entry((w, l)).or_insert_with(|| vec![0; n_dw]);
            let get = |mem: &Vec<u32>, d: usize| mem.get(d).copied().unwrap_or(0);
            let nd = match kind.rsplit('_').next().unwrap_or("") {
                "dword" => 1,
                "dwordx2" => 2,
                "dwordx3" => 3,
                "dwordx4" => 4,
                _ => 0,
            };
            let wv = &mut self.waves[w];
            if let Some(k) = kind.strip_prefix("load_") {
                if nd > 0 {
                    for j in 0..nd {
                        wv.v[vd + j][l] = get(mem, d0 + j);
                    }
                    continue;
                }
                let (width, signed, d16, hi) = match k {
                    "ubyte" => (8, false, false, false),
                    "sbyte" => (8, true, false, false),
                    "ushort" => (16, false, false, false),
                    "sshort" => (16, true, false, false),
                    "ubyte_d16" => (8, false, true, false),
                    "ubyte_d16_hi" => (8, false, true, true),
                    "sbyte_d16" => (8, true, true, false),
                    "sbyte_d16_hi" => (8, true, true, true),
                    "short_d16" => (16, false, true, false),
                    "short_d16_hi" => (16, false, true, true),
                    _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
                };
                // (BitFieldExtract past bit 31 is undefined in SPIR-V; the translator's
                // addresses are byte-aligned for the size here, as the hardware requires.)
                let raw = get(mem, d0) >> sh & ((1u64 << width) - 1) as u32;
                let v = if signed { ((raw << (32 - width)) as i32 >> (32 - width)) as u32 } else { raw };
                wv.v[vd][l] = if d16 {
                    let old = wv.v[vd][l];
                    if hi { (old & 0xFFFF) | (v << 16) } else { (old & 0xFFFF_0000) | (v & 0xFFFF) }
                } else {
                    v
                };
            } else if let Some(k) = kind.strip_prefix("store_") {
                if nd > 0 {
                    for j in 0..nd {
                        if let Some(x) = mem.get_mut(d0 + j) {
                            *x = wv.v[data + j][l];
                        }
                    }
                    continue;
                }
                let (width, hi) = match k {
                    "byte" => (8, false),
                    "byte_d16_hi" => (8, true),
                    "short" => (16, false),
                    "short_d16_hi" => (16, true),
                    _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
                };
                let v = if hi { wv.v[data][l] >> 16 } else { wv.v[data][l] };
                let m = (((1u64 << width) - 1) as u32) << sh;
                if let Some(x) = mem.get_mut(d0) {
                    *x = (*x & !m) | (v << sh & m);
                }
            } else {
                return Err(format!("{:#x}: {name} not emulated", ins.pc));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Images

    /// image_bvh_intersect_ray / image_bvh64_intersect_ray ([`crate::bvh`]).
    fn intersect_ray(&mut self, w: usize, ins: &Inst, wide: bool) -> R<()> {
        let sr = ins.mimg_srsrc() as usize;
        let t: [u32; 4] = std::array::from_fn(|k| self.waves[w].s[sr + k]);
        let base = (t[0] as u64) << 8 | ((t[1] & 0xFF) as u64) << 40;
        let vd = ins.vdst() as usize;
        let exec = self.waves[w].exec();
        for l in (0..self.lanes).filter(|l| exec >> l & 1 != 0) {
            let mut k = 0;
            let mut next = || {
                let r = crate::translate::address_vgpr(ins, k);
                k += 1;
                self.waves[w].v[r as usize][l]
            };
            let node = next() as u64 | if wide { (next() as u64) << 32 } else { 0 };
            let extent = f(next());
            let origin = std::array::from_fn(|_| f(next()));
            let (dir, inv) = if ins.mimg_a16() {
                let p: [u32; 3] = std::array::from_fn(|_| next());
                let h = |k: usize| half_to_f32((p[k / 2] >> (16 * (k % 2))) as u16);
                (std::array::from_fn(h), std::array::from_fn(|c| h(3 + c)))
            } else {
                (std::array::from_fn(|_| f(next())), std::array::from_fn(|_| f(next())))
            };
            let kind = node as u32 & 7;
            let mut bytes = vec![0; crate::bvh::node_bytes(kind)];
            let mapped = self.env.read(base.wrapping_add((node & !7) << 3), &mut bytes);
            let n: Vec<u32> = if mapped { bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect() } else { Vec::new() };
            let ray = crate::bvh::Ray { extent, origin, dir, inv };
            let r = crate::bvh::intersect(&n, kind, &ray, t[1] >> 31 != 0, t[3] >> 24 & 1 != 0);
            for (k, x) in r.into_iter().enumerate() {
                self.waves[w].v[vd + k][l] = x;
            }
        }
        Ok(())
    }

    fn image(&mut self, w: usize, ins: &Inst, name: &str) -> R<()> {
        if name.starts_with("image_bvh") {
            return self.intersect_ray(w, ins, name.starts_with("image_bvh64"));
        }
        let lanes = self.lanes;
        let exec = self.waves[w].exec();
        let r = ins.mimg_srsrc() as usize;
        let mut tw = [0u32; 8];
        // (A 128-bit T#, R128: dwords 4-7 are 0.)
        let n = if ins.mimg_r128() { 4 } else { 8 };
        tw[..n].copy_from_slice(&self.waves[w].s[r..r + n]);
        let t = tsharp(&tw);
        let sr = ins.mimg_ssamp() as usize;
        let samp = [self.waves[w].s[sr], self.waves[w].s[sr + 1], self.waves[w].s[sr + 2], self.waves[w].s[sr + 3]];
        let dmask = ins.mimg_dmask();
        let vd = ins.vdst() as usize;
        let dim = ins.mimg_dim();
        let fm = format::gfx10(t.format);
        let float = fm.is_some_and(|f| f.num.is_float());
        let d16 = ins.mimg_d16() && matches!(name, "image_store" | "image_store_mip" | "image_load" | "image_load_mip");
        let a16 = ins.mimg_a16();
        let integer_image = matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip");
        if (ins.mimg_d16() && !d16) || (a16 && !integer_image) {
            return Err(format!("{:#x}: 16-bit image data/addresses not emulated", ins.pc));
        }
        // Address VGPRs (NSA or consecutive).
        let vaddr0 = bits(ins.w1, 0, 8) as usize;
        let addr_reg = |k: usize| -> usize {
            if k == 0 {
                vaddr0
            } else if ins.nsa.iter().any(|&x| x != 0) && k <= ins.nsa.len() {
                ins.nsa[k - 1] as usize
            } else {
                vaddr0 + k
            }
        };
        let coords = match dim {
            0 => 1,
            1 | 6 => 2,
            2 | 3 | 4 | 5 | 7 => {
                if dim == 4 {
                    2
                } else {
                    3
                }
            }
            _ => 2,
        };
        let ncomp = (dmask.count_ones() as usize).max(1);
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            // Integer A16 coordinates are unsigned halfwords, packed low then high in
            // each address VGPR (including an explicit mip). NSA names packed VGPRs.
            // Sample coordinates have different floating semantics and stay refused.
            let ar = |k: usize| {
                if a16 { (self.waves[w].v[addr_reg(k / 2)][l] >> (16 * (k % 2))) & 0xffff }
                else { self.waves[w].v[addr_reg(k)][l] }
            };
            match name {
                "image_load" | "image_load_mip" => {
                    let x = ar(0);
                    let y = if coords > 1 { ar(1) } else { 0 };
                    let z = if coords > 2 { ar(2) } else { 0 };
                    let mip = if name == "image_load_mip" { ar(coords) } else { 0 };
                    let raw = self.env.texel(&tw, x, y, z, t.base_level + mip);
                    let vals = match raw {
                        Some(r) => {
                            let (v, _) = unpack(t.format, &r).ok_or_else(|| format!("{:#x}: image format {} not emulated", ins.pc, t.format))?;
                            swizzle(&v, t.dst_sel, float)
                        }
                        None => [0; 4],
                    };
                    let mut k = 0;
                    if d16 {
                        // Two components a register, the low half first.
                        for c in (0..4).filter(|c| dmask >> c & 1 != 0) {
                            let h = if float { f32_to_half(f32::from_bits(vals[c])) as u32 } else { vals[c] & 0xFFFF };
                            let r = &mut self.waves[w].v[vd + k / 2][l];
                            *r = if k % 2 == 0 { *r & 0xFFFF_0000 | h } else { *r & 0xFFFF | h << 16 };
                            k += 1;
                        }
                        continue;
                    }
                    for c in 0..4 {
                        if dmask >> c & 1 != 0 {
                            self.waves[w].v[vd + k][l] = vals[c];
                            k += 1;
                        }
                    }
                }
                "image_store" | "image_store_mip" => {
                    let x = ar(0);
                    let y = if coords > 1 { ar(1) } else { 0 };
                    let z = if coords > 2 { ar(2) } else { 0 };
                    let mip = if name == "image_store_mip" { ar(coords) } else { 0 };
                    let mut vals = [0u32; 4];
                    let mut k = 0;
                    for (c, v) in vals.iter_mut().enumerate() {
                        if dmask >> c & 1 != 0 {
                            *v = if d16 {
                                let h = (self.sdata(w, vd + k / 2, l) >> (16 * (k % 2))) as u16;
                                if float { half_to_f32(h).to_bits() } else { h as u32 }
                            } else {
                                self.sdata(w, vd + k, l)
                            };
                            k += 1;
                        }
                    }
                    if x >= t.width || y >= t.height {
                        continue;
                    }
                    let (raw, _) = pack(t.format, &vals, true).ok_or_else(|| format!("{:#x}: image format {} not emulated", ins.pc, t.format))?;
                    self.env.store_texel(&tw, x, y, z, t.base_level + mip, raw);
                }
                n if n.starts_with("image_gather4") => {
                    let mods: Vec<&str> = n.trim_start_matches("image_gather4").split('_').filter(|s| !s.is_empty()).collect();
                    if mods.iter().any(|m| !matches!(*m, "lz" | "l" | "o")) || dim != 1 {
                        return Err(format!("{:#x}: {name} (dim {dim}) not emulated", ins.pc));
                    }
                    let mut k = 0;
                    let (ox, oy) = if mods.contains(&"o") {
                        let o = ar(0);
                        k = 1;
                        (sext(o & 0x3F, 6) as i32, sext((o >> 8) & 0x3F, 6) as i32)
                    } else {
                        (0, 0)
                    };
                    let (uu, vv) = (f(ar(k)), f(ar(k + 1)));
                    // (`_l`: the nearest level, within the sampler's and the view's.)
                    let level = if mods.contains(&"l") {
                        let l = f(ar(k + 2)).max(bits(samp[1], 0, 12) as f32 / 256.0).min(bits(samp[1], 12, 12) as f32 / 256.0);
                        ((l + 0.5).floor().max(0.0) as u32).min(t.last_level.saturating_sub(t.base_level))
                    } else {
                        0
                    };
                    let (tw_, th_) = ((t.width >> level).max(1), (t.height >> level).max(1));
                    let unnorm = ins.mimg_unorm() || bits(samp[0], 15, 1) != 0;
                    let (fx, fy) = if unnorm { (uu - 0.5, vv - 0.5) } else { (uu * tw_ as f32 - 0.5, vv * th_ as f32 - 0.5) };
                    // Fixed-point texel coordinates (8 fractional bits).
                    let q = |x: f32| ((x * 256.0).round() / 256.0).floor() as i32;
                    let (i0, j0) = (q(fx) + ox, q(fy) + oy);
                    let clamp_x = bits(samp[0], 0, 3);
                    let clamp_y = bits(samp[0], 3, 3);
                    let wrap = |i: i32, n: u32, mode: u32| -> Option<u32> {
                        match mode {
                            0 => Some(i.rem_euclid(n as i32) as u32),
                            2 => Some(i.clamp(0, n as i32 - 1) as u32),
                            _ => {
                                if i < 0 || i >= n as i32 {
                                    None
                                } else {
                                    Some(i as u32)
                                }
                            }
                        }
                    };
                    let comp = match dmask {
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => 0,
                    };
                    let mut out = [0u32; 4];
                    for (o, (di, dj)) in out.iter_mut().zip([(0, 1), (1, 1), (1, 0), (0, 0)]) {
                        let (xi, yi) = (wrap(i0 + di, tw_, clamp_x), wrap(j0 + dj, th_, clamp_y));
                        let raw = match (xi, yi) {
                            (Some(x), Some(y)) => self.env.texel(&tw, x, y, 0, t.base_level + level),
                            _ => None,
                        };
                        *o = match raw {
                            Some(r) => {
                                let (v, _) = unpack(t.format, &r).ok_or_else(|| format!("{:#x}: image format {} not emulated", ins.pc, t.format))?;
                                swizzle(&v, t.dst_sel, float)[comp]
                            }
                            None => 0,
                        };
                    }
                    for (k, x) in out.iter().enumerate() {
                        self.waves[w].v[vd + k][l] = *x;
                    }
                }
                n if sample_mods(n).is_some() => {
                    // 2D, 3D and 2D-array sampling at an explicit LOD (`_l`) or LOD 0 (`_lz`, and
                    // plain sampling: no derivatives in compute), as the sampler filters: point
                    // or bilinear texels, no, nearest or linear mips, its LOD clamp and wrap
                    // modes (the check of the spawn programs, 2026-11-14). `_o`: texel offsets
                    // (the first address, 6 signed bits per axis at bits 0, 8 and 16; none on an
                    // array's slice). `_c`: each texel's first component compared with the
                    // reference (the next address) by the S#'s DEPTH_COMPARE_FUNC (word0[14:12],
                    // `ref func texel`), the results filtered as the texels would be (PCF), the
                    // result (r, 0, 0, 1). Integer formats: the nearest texel of the nearest
                    // level, its bits unconverted.
                    let mods = sample_mods(n).unwrap_or_default();
                    if dim != 1 && dim != 2 && dim != 5 {
                        return Err(format!("{:#x}: {name} (dim {dim}) not emulated", ins.pc));
                    }
                    if mods.compare && !float {
                        return Err(format!("{:#x}: {name} of an integer format not emulated", ins.pc));
                    }
                    let k0 = mods.offset as usize + mods.compare as usize;
                    let (ox, oy, oz) = if mods.offset {
                        let o = ar(0);
                        (sext(o & 0x3F, 6) as i32, sext((o >> 8) & 0x3F, 6) as i32, sext((o >> 16) & 0x3F, 6) as i32)
                    } else {
                        (0, 0, 0)
                    };
                    let zref = if mods.compare { f(ar(mods.offset as usize)) } else { 0.0 };
                    // (A fixed-point image, FORMAT 1 = 8_UNORM or 7 = 16_UNORM: the reference clamped
                    // to 0..1, NaN to 0, as the hardware does for fixed-point depth.)
                    let zref = if mods.compare && matches!(t.format, 1 | 7) { if zref.is_nan() { 0.0 } else { zref.clamp(0.0, 1.0) } } else { zref };
                    let (uu, vv) = (f(ar(k0)), f(ar(k0 + 1)));
                    let slice = if dim == 5 { f(ar(k0 + 2)).round().max(0.0) as u32 } else { 0 };
                    let lod_in = if mods.lod { f(ar(k0 + if dim == 5 || dim == 2 { 3 } else { 2 })) } else { 0.0 };
                    let span = t.last_level.saturating_sub(t.base_level);
                    let (min_lod, max_lod) = (bits(samp[1], 0, 12) as f32 / 256.0, bits(samp[1], 12, 12) as f32 / 256.0);
                    let lod = lod_in.max(min_lod).min(max_lod).clamp(0.0, span as f32);
                    // (Integer formats: point texels of the nearest level.)
                    let xy_filter = if float { bits(samp[2], if lod > 0.0 { 22 } else { 20 }, 2) } else { 0 };
                    let mip_filter = if float { bits(samp[2], 26, 2) } else { 1 };
                    let mips: [(u32, f32); 2] = match mip_filter {
                        0 => [(0, 1.0), (0, 0.0)],
                        2 => {
                            let m0 = lod.floor();
                            [(m0 as u32, 1.0 - (lod - m0)), ((m0 as u32 + 1).min(span), lod - m0)]
                        }
                        _ => [(((lod + 0.5).floor() as u32).min(span), 1.0), (0, 0.0)],
                    };
                    let unnorm = ins.mimg_unorm() || bits(samp[0], 15, 1) != 0;
                    let (clamp_x, clamp_y) = (bits(samp[0], 0, 3), bits(samp[0], 3, 3));
                    let wrap = |i: i32, n: u32, mode: u32| -> Option<u32> {
                        let n = n as i32;
                        match mode {
                            0 => Some(i.rem_euclid(n) as u32),
                            1 => {
                                let k = i.rem_euclid(2 * n);
                                Some(if k < n { k } else { 2 * n - 1 - k } as u32)
                            }
                            2 | 3 => Some(i.clamp(0, n - 1) as u32),
                            _ => (i >= 0 && i < n).then_some(i as u32),
                        }
                    };
                    let compare = |t: f32| -> f32 {
                        let pass = match bits(samp[0], 12, 3) {
                            1 => zref < t,
                            2 => zref == t,
                            3 => zref <= t,
                            4 => zref > t,
                            5 => zref != t,
                            6 => zref >= t,
                            7 => true,
                            _ => false,
                        };
                        if pass { 1.0 } else { 0.0 }
                    };
                    let mut acc = [0f32; 4];
                    let mut raw_out = [0u32; 4];
                    for &(m, weight) in &mips {
                        if weight == 0.0 {
                            continue;
                        }
                        let level = t.base_level + m;
                        let (wl, hl) = ((t.width >> level).max(1), (t.height >> level).max(1));
                        let (fx, fy) = if unnorm { (uu, vv) } else { (uu * wl as f32, vv * hl as f32) };
                        let (fx, fy) = (fx + ox as f32, fy + oy as f32);
                        let taps: Vec<(i32, i32, f32)> = if xy_filter & 1 == 0 {
                            vec![(fx.floor() as i32, fy.floor() as i32, 1.0)]
                        } else {
                            let (gx, gy) = (fx - 0.5, fy - 0.5);
                            let (x0, y0) = (gx.floor(), gy.floor());
                            let (ax, ay) = (gx - x0, gy - y0);
                            let (x0, y0) = (x0 as i32, y0 as i32);
                            vec![(x0, y0, (1.0 - ax) * (1.0 - ay)), (x0 + 1, y0, ax * (1.0 - ay)), (x0, y0 + 1, (1.0 - ax) * ay), (x0 + 1, y0 + 1, ax * ay)]
                        };
                        let dl = (t.depth >> level).max(1);
                        let ztaps = if dim == 2 {
                            let fz = f(ar(k0 + 2)) * if unnorm { 1.0 } else { dl as f32 } + oz as f32;
                            if xy_filter & 1 == 0 {
                                vec![(fz.floor() as i32, 1.0)]
                            } else {
                                let gz = fz - 0.5;
                                let z = gz.floor();
                                vec![(z as i32, 1.0 - (gz - z)), (z as i32 + 1, gz - z)]
                            }
                        } else {
                            vec![(slice as i32, 1.0)]
                        };
                        for (i, j, tap) in taps {
                            for &(zi, zw) in &ztaps {
                                if dim == 2 && tap * zw == 0.0 { continue; }
                                let z = if dim == 2 { wrap(zi, dl, bits(samp[0], 6, 3)) } else { Some(slice) };
                                let raw = match (wrap(i, wl, clamp_x), wrap(j, hl, clamp_y), z) {
                                    (Some(x), Some(y), Some(z)) => self.env.texel(&tw, x, y, z, level),
                                    _ => None,
                                };
                                let vals = match raw {
                                    Some(r) => {
                                        let (v, _) = unpack(t.format, &r).ok_or_else(|| format!("{:#x}: image format {} not emulated", ins.pc, t.format))?;
                                        swizzle(&v, t.dst_sel, float)
                                    }
                                    None => [0; 4],
                                };
                                if !float {
                                    raw_out = vals;
                                    continue;
                                }
                                if mods.compare {
                                    acc[0] += weight * tap * zw * compare(f(vals[0]));
                                    continue;
                                }
                                for (a, v) in acc.iter_mut().zip(vals) {
                                    *a += weight * tap * zw * f(v);
                                }
                            }
                        }
                    }
                    if mods.compare {
                        acc[3] = 1.0;
                    }
                    let out: [u32; 4] = if float { acc.map(u) } else { raw_out };
                    let mut k = 0;
                    for (c, x) in out.iter().enumerate() {
                        if dmask >> c & 1 != 0 {
                            self.waves[w].v[vd + k][l] = *x;
                            k += 1;
                        }
                    }
                }
                "image_get_resinfo" => {
                    let mip = ar(0);
                    let vals = [(t.width >> mip).max(1), (t.height >> mip).max(1), if t.ty == 13 || t.ty == 12 { t.depth } else { t.depth }, t.last_level - t.base_level + 1];
                    let mut k = 0;
                    for c in 0..4 {
                        if dmask >> c & 1 != 0 {
                            self.waves[w].v[vd + k][l] = vals[c];
                            k += 1;
                        }
                    }
                }
                _ => return Err(format!("{:#x}: {name} not emulated", ins.pc)),
            }
        }
        let _ = (ncomp, t.base_array);
        Ok(())
    }
}

/// A float atomic's minimum and maximum of two f32 bit patterns: a NaN operand yields the other
/// (IEEE minNum/maxNum), and -0 orders below +0.
fn fmin32(a: u32, b: u32) -> u32 {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() {
        b
    } else if y.is_nan() || x < y || (x == y && a >> 31 != 0) {
        a
    } else {
        b
    }
}

fn fmax32(a: u32, b: u32) -> u32 {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() {
        b
    } else if y.is_nan() || x > y || (x == y && a >> 31 == 0) {
        a
    } else {
        b
    }
}

/// A 64-bit buffer atomic's new value from the old one, the data `x` and a cmpswap's compare
/// value (`_x2` forms; the float ones on f64). None: not emulated.
fn atomic64(op: &str, old: u64, x: u64, cmp: u64) -> Option<u64> {
    let (fo, fx) = (f64::from_bits(old), f64::from_bits(x));
    Some(match op {
        "add" => old.wrapping_add(x),
        "sub" => old.wrapping_sub(x),
        "smin" => (old as i64).min(x as i64) as u64,
        "umin" => old.min(x),
        "smax" => (old as i64).max(x as i64) as u64,
        "umax" => old.max(x),
        "and" => old & x,
        "or" => old | x,
        "xor" => old ^ x,
        "inc" => if old >= x { 0 } else { old + 1 },
        "dec" => if old == 0 || old > x { x } else { old - 1 },
        "swap" => x,
        "cmpswap" => if old == cmp { x } else { old },
        "fcmpswap" => if fo == f64::from_bits(cmp) { x } else { old },
        "fmin" => if fo.is_nan() { x } else if fx.is_nan() || fo < fx || (fo == fx && old >> 63 != 0) { old } else { x },
        "fmax" => if fo.is_nan() { x } else if fx.is_nan() || fo > fx || (fo == fx && old >> 63 == 0) { old } else { x },
        _ => return None,
    })
}

/// The modifiers of an `image_sample` form the interpreter samples (`Emu::image`): an explicit
/// LOD (`_l`), LOD 0 (`_lz`), texel offsets (`_o`), a depth comparison (`_c`). None for other
/// forms (bias, derivatives, LOD clamp, gathers).
#[derive(Default, Clone, Copy)]
struct SampleMods {
    lod: bool,
    offset: bool,
    compare: bool,
}

fn sample_mods(name: &str) -> Option<SampleMods> {
    let rest = name.strip_prefix("image_sample")?;
    let mut m = SampleMods::default();
    let mut lz = false;
    for p in rest.split('_').filter(|p| !p.is_empty()) {
        match p {
            "l" if !m.lod && !lz => m.lod = true,
            "lz" if !m.lod && !lz => lz = true,
            "o" if !m.offset => m.offset = true,
            "c" if !m.compare => m.compare = true,
            _ => return None,
        }
    }
    Some(m)
}

fn int_cmp(cmp: &str, a: u32, b: u32, signed: bool) -> Option<bool> {
    Some(if signed {
        let (a, b) = (a as i32, b as i32);
        match cmp {
            "f" => false,
            "lt" => a < b,
            "eq" => a == b,
            "le" => a <= b,
            "gt" => a > b,
            "lg" | "ne" => a != b,
            "ge" => a >= b,
            "t" | "tru" => true,
            _ => return None,
        }
    } else {
        match cmp {
            "f" => false,
            "lt" => a < b,
            "eq" => a == b,
            "le" => a <= b,
            "gt" => a > b,
            "lg" | "ne" => a != b,
            "ge" => a >= b,
            "t" | "tru" => true,
            _ => return None,
        }
    })
}

fn fcmp<F: PartialOrd>(c: &str, a: F, b: F) -> Option<bool> {
    let un = a.partial_cmp(&b).is_none();
    Some(match c {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "lg" => !un && a != b,
        "ge" => a >= b,
        "o" => !un,
        "u" => un,
        "nge" => !(a >= b),
        "nlg" => !(!un && a != b),
        "ngt" => !(a > b),
        "nle" => !(a <= b),
        "neq" => a != b,
        "nlt" => !(a < b),
        "tru" => true,
        _ => return None,
    })
}

fn class_f32(a: f32, mask: u32) -> bool {
    let b = a.to_bits();
    let neg = b >> 31 != 0;
    let cls = if a.is_nan() {
        if b & 0x40_0000 != 0 { 1 } else { 0 }
    } else if a.is_infinite() {
        if neg { 2 } else { 9 }
    } else if a == 0.0 {
        if neg { 5 } else { 6 }
    } else if a.is_subnormal() {
        if neg { 4 } else { 7 }
    } else if neg {
        3
    } else {
        8
    };
    mask >> cls & 1 != 0
}

fn fmin(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        // -0 orders below +0 (as the hardware does); f32::min may return either zero.
        if a.is_sign_negative() { a } else { b }
    } else {
        a.min(b)
    }
}

fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        // -0 orders below +0 (as the hardware does); f32::max may return either zero.
        if a.is_sign_positive() { a } else { b }
    } else {
        a.max(b)
    }
}

/// V_MED3_F32 as the hardware does it (AMD's RDNA2 ISA reference): with a NaN among the inputs
/// V_MIN3_F32 of them (the smallest of the others, NaN only when all three are), else the median.
fn med3_f32(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        fmin(fmin(a, b), c)
    } else {
        fmax(fmin(a, b), fmin(fmax(a, b), c))
    }
}

fn cube(name: &str, x: f32, y: f32, z: f32) -> f32 {
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    if az >= ax && az >= ay {
        match name {
            "v_cubeid_f32" => if z < 0.0 { 5.0 } else { 4.0 },
            "v_cubesc_f32" => if z < 0.0 { -x } else { x },
            "v_cubetc_f32" => -y,
            _ => 2.0 * z,
        }
    } else if ay >= ax {
        match name {
            "v_cubeid_f32" => if y < 0.0 { 3.0 } else { 2.0 },
            "v_cubesc_f32" => x,
            "v_cubetc_f32" => if y < 0.0 { -z } else { z },
            _ => 2.0 * y,
        }
    } else {
        match name {
            "v_cubeid_f32" => if x < 0.0 { 1.0 } else { 0.0 },
            "v_cubesc_f32" => if x < 0.0 { z } else { -z },
            "v_cubetc_f32" => -y,
            _ => 2.0 * x,
        }
    }
}

#[test]
fn guest_plain_vector_buffer_bounds() {
    let desc = |stride: u32, records: u32, mode: u32| vsharp(&[0, stride << 16, records, (20 << 12) | (mode << 28)]);
    let offsets = [0, 4, 8, 12];
    let cases = [
        (desc(6, 1, 0), [false, true, true, true]),
        (desc(6, 1, 1), [false, false, false, false]),
        (desc(0, 1, 2), [false, false, false, false]),
        (desc(0, 0, 2), [true, true, true, true]),
        (desc(0, 6, 3), [false, true, true, true]),
    ];
    for (v, expected) in cases {
        assert_eq!(offsets.map(|offset| v.plain_vector_oob(0, offset, 0, 4)), expected);
    }
    assert!(desc(6, 1, 0).plain_vector_oob(1, 0, 0, 4));
    assert!(desc(6, 1, 1).plain_vector_oob(1, 0, 0, 4));
    assert!(!desc(6, 1, 0).plain_vector_oob(0, 0, 4, 4));
    assert!(desc(0, 6, 3).plain_vector_oob(0, 0, 4, 4));
    assert!(!desc(6, 6, 3).plain_vector_oob(1, 0, 0, 4));
    assert!(vsharp(&[0, 0, 64, 2 << 28]).plain_vector_oob(0, 0, 0, 4));
}

#[cfg(test)]
mod volume_tests {
    use super::*;
    struct Volume {
        nan: bool,
    }
    impl Env for Volume {
        fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        fn write(&mut self, _: u64, _: &[u8]) {
            panic!("unexpected write")
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, z: u32, _: u32) -> Option<[u32; 4]> {
            Some([if self.nan { f32::NAN } else { 2.0 + z as f32 * 4.0 }.to_bits(), 0, 0, 0])
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {
            panic!("unexpected image write")
        }
    }
    fn launch() -> Launch {
        Launch {
            wave64: true,
            local_size: [8, 8, 1],
            rsrc2: 0,
            user: vec![],
            group: [0; 3],
            threads: [0; 3],
            lds_bytes: 1024,
            code_base: 0,
            float_mode: 0xC0,
            probe: None,
        }
    }

    #[test]
    fn half_image_store_rounds_toward_zero() {
        // The two values are exactly halfway between adjacent half values.
        let values = [0x3f003000, 0xbf003000, 0, 0];
        assert_eq!(pack(29, &values, true).unwrap().0[0], 0xb8013801);
        assert_eq!(pack(29, &values, false).unwrap().0[0], 0xb8023802);
        assert_eq!(f32_to_half(f32::from_bits(values[0])), 0x3802);
        // Subnormal halfway threshold, overflow and infinity.
        for (bits, expected) in [(0x33000001, 0), (0x47800000, 0x7bff), (0x7f800000, 0x7c00)] {
            assert_eq!(pack(13, &[bits, 0, 0, 0], true).unwrap().0[0], expected);
        }
    }

    /// Memory of 16 bytes at 0x1000 for the byte and short loads and stores.
    struct Bytes {
        m: [u8; 16],
    }
    impl Env for Bytes {
        fn read(&mut self, a: u64, out: &mut [u8]) -> bool {
            for (k, b) in out.iter_mut().enumerate() {
                *b = a.checked_sub(0x1000).and_then(|i| self.m.get(i as usize + k)).copied().unwrap_or(0);
            }
            true
        }
        fn write(&mut self, a: u64, bytes: &[u8]) {
            let i = (a - 0x1000) as usize;
            self.m[i..i + bytes.len()].copy_from_slice(bytes);
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }

    /// global_load_ubyte/sbyte/ushort/sshort read the byte or short at their (unaligned) address
    /// and zero- or sign-extend it; the d16 forms fill one half of the VGPR; global_store_byte/short
    /// write only those bytes.
    #[test]
    fn global_byte_and_short_accesses() {
        let mut a = crate::asm::Asm::new();
        a.sop1("s_mov_b32", 0, crate::asm::Src::L(0x1000));
        a.sop1("s_mov_b32", 1, crate::asm::Src::I(0));
        a.vop1("v_mov_b32", 0, crate::asm::Src::L(0));
        a.global("global_load_ubyte", 1, 0, 0, Some(0), 5);
        a.global("global_load_sbyte", 2, 0, 0, Some(0), 5);
        a.global("global_load_ushort", 3, 0, 0, Some(0), 3);
        a.global("global_load_sshort", 4, 0, 0, Some(0), 3);
        a.vop1("v_mov_b32", 5, crate::asm::Src::L(0x1234_56AB));
        for r in [6, 7, 8] {
            a.vop1("v_mov_b32", r, crate::asm::Src::L(0x1234_56AB));
        }
        a.global("global_load_short_d16", 6, 0, 0, Some(0), 3);
        a.global("global_load_short_d16_hi", 7, 0, 0, Some(0), 3);
        a.global("global_load_sbyte_d16", 8, 0, 0, Some(0), 5);
        a.global("global_store_byte", 0, 0, 5, Some(0), 9);
        a.global("global_store_short", 0, 0, 5, Some(0), 13);
        a.end();
        let prog = crate::decode_program(&a.words()).unwrap();
        let mut env = Bytes { m: [0, 1, 2, 0x34, 0x92, 0xF0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] };
        let mut l = launch();
        l.local_size = [1, 1, 1];
        let mut g = Group::new(&prog, &mut env, l);
        g.run(100).unwrap();
        let v = |r: usize| g.waves[0].v[r][0];
        assert_eq!([v(1), v(2), v(3), v(4)], [0xF0, 0xFFFF_FFF0, 0x9234, 0xFFFF_9234]);
        // The d16 forms fill one half and keep the other (v6, v7 start as 0x1234_56AB).
        assert_eq!([v(6), v(7), v(8)], [0x1234_9234, 0x9234_56AB, 0x1234_FFF0]);
        drop(g);
        assert_eq!(env.m[8..16], [8, 0xAB, 10, 11, 12, 0xAB, 0x56, 15]);
    }

    /// s_bitreplicate_b64_b32: bit i of the source into bits 2i and 2i+1 (the masks of a wave64 scan's steps).
    #[test]
    fn bitreplicate_doubles_each_bit() {
        let mut a = crate::asm::Asm::new();
        for (k, v) in [0xAAAA_AAAAu32, 0xCCCC_CCCC, 0xF0F0_F0F0, 0xFF00_FF00, 0x8000_0001].into_iter().enumerate() {
            a.sop1("s_bitreplicate_b64_b32", 2 * k as u16, crate::asm::Src::L(v));
        }
        a.end();
        let prog = crate::decode_program(&a.words()).unwrap();
        let mut env = Volume { nan: false };
        let mut g = Group::new(&prog, &mut env, launch());
        g.run(100).unwrap();
        let s = &g.waves[0].s;
        let got: Vec<u64> = (0..5).map(|k| s[2 * k] as u64 | (s[2 * k + 1] as u64) << 32).collect();
        assert_eq!(got, [0xCCCC_CCCC_CCCC_CCCC, 0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00, 0xFFFF_0000_FFFF_0000, 0xC000_0000_0000_0003]);
    }

    #[test]
    fn tg_size_initial_sgpr_contains_wave_count_order_and_first_wave() {
        let mut env = Volume { nan: false };
        for (wave64, size, count) in [(true, 128, 2), (false, 96, 3)] {
            let mut l = launch();
            l.wave64 = wave64;
            l.local_size = [size, 1, 1];
            l.user = vec![1, 2];
            l.group = [7, 8, 9];
            l.rsrc2 = 4 | (1 << 7) | (1 << 9) | (1 << 10);
            let g = Group::new(&[], &mut env, l);
            assert_eq!(g.waves.len(), count as usize);
            for (i, wave) in g.waves.iter().enumerate() {
                assert_eq!(&wave.s[..4], &[1, 2, 7, 9]);
                assert_eq!(wave.s[4], count | ((i as u32) << 6) | ((i == 0) as u32) << 31);
            }
        }
    }
    fn ins(enc: Enc, w0: u32, w1: u32) -> Inst {
        Inst {
            enc,
            op: 0,
            pc: 0,
            len: 2,
            w0,
            w1,
            lit: None,
            ext: Ext::None,
            nsa: [0; 12],
        }
    }
    fn run_half_trinary(name: &str, values: [u32; 3], mods: crate::asm::Mods) -> u32 {
        use crate::asm::{Asm, Src::V};
        let mut a = Asm::new();
        a.vop3(name, 3, &[V(0), V(1), V(2)], mods);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let mut env = Volume { nan: false };
        let mut l = launch();
        l.local_size = [1, 1, 1];
        let mut g = Group::new(&code, &mut env, l);
        for (i, value) in values.into_iter().enumerate() {
            g.waves[0].v[i][0] = value;
        }
        g.waves[0].v[3][0] = 0xCAFE_BABE;
        g.run(100).unwrap();
        g.waves[0].v[3][0]
    }

    #[test]
    fn half_trinary_selects_halves_modifies_sources_and_preserves_other_half() {
        use crate::asm::Mods;
        let words = [0xC400_3C00, 0xC500_4000, 0xC600_4200]; // low: 1,2,3; high: -4,-5,-6
        for opsel in 0..16 {
            for abs in 0..8 {
                for neg in 0..8 {
                    let mut selected: Vec<f32> = words.iter().enumerate().map(|(k, word)| {
                        let mut x = half_to_f32((word >> (16 * (opsel >> k & 1))) as u16);
                        if abs >> k & 1 != 0 { x = x.abs(); }
                        if neg >> k & 1 != 0 { x = -x; }
                        x
                    }).collect();
                    selected.sort_by(f32::total_cmp);
                    for (name, index) in [("v_min3_f16", 0), ("v_med3_f16", 1), ("v_max3_f16", 2)] {
                        let got = run_half_trinary(name, words, Mods { opsel, abs, neg, ..Mods::default() });
                        let h = f32_to_half(selected[index]) as u32;
                        let expected = if opsel & 8 == 0 { 0xCAFE_0000 | h } else { (h << 16) | 0xBABE };
                        assert_eq!(got, expected, "{name} op_sel {opsel:#x} abs {abs} neg {neg}");
                    }
                }
            }
        }
    }

    #[test]
    fn half_trinary_nan_zero_denormal_and_output_modifiers() {
        use crate::asm::Mods;
        // With any NaN, med3 selects the smallest non-NaN input, not the median.
        for values in [[0x7D01, 0x4000, 0x3C00], [0x4000, 0x7E00, 0x3C00], [0x4000, 0x3C00, 0xFE01]] {
            for (name, expected) in [("v_min3_f16", 0x3C00), ("v_med3_f16", 0x3C00), ("v_max3_f16", 0x4000)] {
                assert_eq!(run_half_trinary(name, values, Mods::default()) & 0xFFFF, expected);
            }
        }
        for name in ["v_min3_f16", "v_med3_f16", "v_max3_f16"] {
            let got = run_half_trinary(name, [0x7E00, 0x7D01, 0xFE01], Mods::default()) as u16;
            assert!(half_to_f32(got).is_nan());
            for values in [[0x7E00, 0x7D01, 0x3C00], [0x7E00, 0x3C00, 0x7D01], [0x3C00, 0x7E00, 0x7D01]] {
                let high = values.map(|h| (h << 16) | 0x4400);
                assert_eq!(run_half_trinary(name, high, Mods { opsel: 15, ..Mods::default() }), 0x3C00_BABE);
            }
        }
        assert_eq!(run_half_trinary("v_min3_f16", [0, 0x8000, 0], Mods::default()) & 0xFFFF, 0x8000);
        assert_eq!(run_half_trinary("v_max3_f16", [0x8000, 0, 0x8000], Mods::default()) & 0xFFFF, 0);
        assert_eq!(run_half_trinary("v_min3_f16", [1, 2, 3], Mods::default()) & 0xFFFF, 1);
        for (omod, expected) in [(0, 0x3800), (1, 0x3C00), (2, 0x4000), (3, 0x3400)] {
            assert_eq!(run_half_trinary("v_min3_f16", [0x3800, 0x4000, 0x4200], Mods { omod, ..Mods::default() }) & 0xFFFF, expected);
        }
        assert_eq!(run_half_trinary("v_max3_f16", [0x4000, 0x4200, 0x4400], Mods { clamp: true, ..Mods::default() }) & 0xFFFF, 0x3C00);
        assert_eq!(run_half_trinary("v_min3_f16", [0xBC00, 0x4200, 0x4400], Mods { clamp: true, ..Mods::default() }) & 0xFFFF, 0);
    }

    #[test]
    fn mixed_fma_obeys_single_denormal_mode_without_flushing_half_inputs() {
        use crate::asm::{Asm, Src::*};
        let run = |name: &str, words: [u32; 2], half: u32, neg: u32, mode: u32| {
            let mut a = Asm::new();
            a.vop3p(name, 3, &[V(0), V(1), I(0)], 0, half, neg, 0);
            a.end();
            let code = crate::decode_program(&a.words()).unwrap();
            let mut env = Volume { nan: false };
            let mut l = launch();
            l.float_mode = mode;
            let mut g = Group::new(&code, &mut env, l);
            g.waves[0].v[0] = [words[0]; 64];
            g.waves[0].v[1] = [words[1]; 64];
            g.waves[0].v[3] = [0xCAFE_BABE; 64];
            g.run(100).unwrap();
            g.waves[0].v[3][0]
        };
        // The first captured mixhi mismatch: f32 negative denormal times f16 -infinity.
        // Flushing the first source makes zero*infinity NaN, rather than +infinity.
        let got = run("v_fma_mixhi_f16", [0x8000_3C00, 0x3C00_FC00], 2, 4, 0xC0);
        assert_eq!(got & 0xFFFF, 0xBABE);
        assert!(half_to_f32((got >> 16) as u16).is_nan());
        assert_eq!(run("v_fma_mixhi_f16", [0x8000_3C00, 0x3C00_FC00], 2, 4, 0xF0), 0x7C00_BABE);
        // The half's smallest denormal survives: it is a normal f32 after widening.
        assert_eq!(run("v_fma_mixlo_f16", [1, 0x3F80_0000], 1, 0, 0xC0), 0xCAFE_0001);
        // The f32 destination observes the same mode for a denormal result.
        assert_eq!(run("v_fma_mix_f32", [0x0080_0000, 0x3F00_0000], 0, 0, 0xC0), 0);
        assert_eq!(run("v_fma_mix_f32", [0x0080_0000, 0x3F00_0000], 0, 0, 0xF0), 0x0040_0000);
    }

    #[test]
    fn packed_half_fmac_reads_both_old_destination_halves() {
        use crate::asm::{Asm, Src::V};
        let mut a = Asm::new();
        a.vop2("v_pk_fmac_f16", 2, V(0), 1);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let mut env = Volume { nan: false };
        let mut g = Group::new(&code, &mut env, launch());
        g.waves[0].v[0] = [0x4000_3C00; 64]; // 2,1
        g.waves[0].v[1] = [0x4400_4200; 64]; // 4,3
        g.waves[0].v[2] = [0x4600_4500; 64]; // 6,5
        g.run(100).unwrap();
        assert_eq!(g.waves[0].v[2][0], 0x4B00_4800); // 14,8
        assert_eq!(g.waves[0].v[0][0], 0x4000_3C00);
        assert_eq!(g.waves[0].v[1][0], 0x4400_4200);
    }

    #[test]
    fn packed_half_minmax_orders_signed_zero_and_ignores_one_nan() {
        let mut env = Volume { nan: false };
        let mut g = Group::new(&[], &mut env, launch());
        let op = ins(Enc::Vop3p, 2, 256 | (257 << 9) | (3 << 27));
        g.waves[0].v[0] = [0x0000_8000; 64];
        g.waves[0].v[1] = [0x8000_0000; 64];
        g.vop3p(0, &op, "v_pk_min_f16").unwrap();
        assert_eq!(g.waves[0].v[2][0], 0x8000_8000);
        g.vop3p(0, &op, "v_pk_max_f16").unwrap();
        assert_eq!(g.waves[0].v[2][0], 0);
        g.waves[0].v[0] = [0x7E00_3C00; 64];
        g.waves[0].v[1] = [0x4000_7D01; 64];
        for name in ["v_pk_min_f16", "v_pk_max_f16"] {
            g.vop3p(0, &op, name).unwrap();
            assert_eq!(g.waves[0].v[2][0], 0x4000_3C00);
        }
    }

    #[test]
    fn packed_half_arithmetic_selects_and_negates_independent_sources() {
        let mut env = Volume { nan: false };
        let mut g = Group::new(&[], &mut env, launch());
        g.waves[0].v[0] = [0x4000_3c00; 64]; // 2, 1
        g.waves[0].v[1] = [0x4400_4200; 64]; // 4, 3
        let packed = ins(Enc::Vop3p, 2 | (2 << 11) | (2 << 8), 256 | (257 << 9) | (1 << 27) | (1 << 29));
        for (name, expected) in [
            ("v_pk_max_f16", 0x4000_4400), // max(2,-3), max(-1,4)
            ("v_pk_add_f16", 0xbc00_4200), // 2-3, -1+4
            ("v_pk_mul_f16", 0xc600_c400), // 2*-3, -1*4
        ] {
            g.vop3p(0, &packed, name).unwrap();
            assert_eq!(g.waves[0].v[2][0], expected);
        }
        g.waves[0].v[0] = [0x7d01_3c00; 64];
        g.waves[0].v[1] = [0x8000_4200; 64];
        let pack = ins(Enc::Vop3, 2 | (3 << 11), 256 | (257 << 9));
        g.valu(0, &pack, "v_pack_b32_f16").unwrap();
        assert_eq!(g.waves[0].v[2][0], 0x8000_7d01);
    }

    #[test]
    fn odd_d16_image_load_preserves_upper_half() {
        let mut env = Volume { nan: false };
        let mut g = Group::new(&[], &mut env, launch());
        // R32_FLOAT, 1x1x2 volume, identity R component selection.
        g.waves[0].s[..8].copy_from_slice(&[0, 22 << 20, 0, (10 << 28) | 0x924, 1, 0, 0, 0]);
        g.waves[0].v[4] = [0xabcd_1234; 64];
        // One selected channel, D16. The synthetic texel at z=0 is 2.0.
        g.image(0, &ins(Enc::Mimg, (2 << 3) | (1 << 8), (4 << 8) | (1 << 31)), "image_load").unwrap();
        assert_eq!(g.waves[0].v[4][0], 0xabcd_4000);
    }

    /// A 4x4 2D image whose texel (x, y) holds x + 10y: as an R32_FLOAT value, or as R32_UINT bits.
    struct Flat {
        int: bool,
    }

    #[test]
    fn integer_a16_image_coordinates_are_packed_unsigned_halves() {
        let mut env = Flat { int: true };
        let mut g = Group::new(&[], &mut env, launch());
        g.waves[0].s[..8].copy_from_slice(&[0, (20 << 20) | (3 << 30), 4095 | (16383 << 14), (9 << 28) | 0x924, 0, 0, 0, 0]);
        g.waves[0].v[0] = [(8195 << 16) | 4097; 64];
        g.waves[0].v[1] = [0xdeadbeef; 64];
        let i = ins(Enc::Mimg, (1 << 3) | (1 << 8), (4 << 8) | (1 << 30));
        g.image(0, &i, "image_load").unwrap();
        assert_eq!(g.waves[0].v[4][0], 4097 + 8195 * 10);
        // Upper coordinate is unsigned, rather than sign-extended.
        g.waves[0].v[0] = [0xfffe0001; 64];
        g.image(0, &i, "image_load").unwrap();
        assert_eq!(g.waves[0].v[4][0], 1 + 65534 * 10);
        assert!(g.image(0, &i, "image_sample_lz").is_err());
    }
    impl Env for Flat {
        fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        fn write(&mut self, _: u64, _: &[u8]) {
            panic!("unexpected write")
        }
        fn texel(&mut self, _: &[u32; 8], x: u32, y: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            let v = x + 10 * y;
            Some([if self.int { v } else { (v as f32).to_bits() }, 0, 0, 0])
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {
            panic!("unexpected image write")
        }
    }

    /// One lane's image_sample of the 4x4 `Flat` image (T# s[0..8], S# s[12..16], 2D, point
    /// filter, clamp), the addresses from v0 on, the result from v4 (dmask `dmask`).
    fn sample_flat(int: bool, name: &str, addr: &[u32], func: u32, dmask: u32) -> [u32; 4] {
        let mut e = Flat { int };
        let mut g = Group::new(&[], &mut e, launch());
        // 4x4 (width-1 in w1[31:30], height-1 in w2[27:14]), format 22 (32_FLOAT) or 20 (32_UINT), type 9 (2D), R selected.
        let format = if int { 20 } else { 22 };
        g.waves[0].s[..8].copy_from_slice(&[0, (format << 20) | (3 << 30), 3 << 14, (9 << 28) | 0x924, 0, 0, 0, 0]);
        g.waves[0].s[12] = 2 | (2 << 3) | (2 << 6) | (func << 12);
        for (k, a) in addr.iter().enumerate() {
            g.waves[0].v[k] = [*a; 64];
        }
        g.image(0, &ins(Enc::Mimg, (1 << 3) | (dmask << 8), (3 << 21) | (4 << 8)), name).unwrap();
        [g.waves[0].v[4][0], g.waves[0].v[5][0], g.waves[0].v[6][0], g.waves[0].v[7][0]]
    }

    #[test]
    fn sampling_with_offsets_comparison_and_integer_formats() {
        let c = 1.5f32 / 4.0; // the centre of texel (1, 1) = 11
        assert_eq!(f32::from_bits(sample_flat(false, "image_sample_lz", &[c.to_bits(), c.to_bits()], 0, 1)[0]), 11.0);
        // `_o`: x +1, y -1 (6-bit fields at bits 0 and 8): texel (2, 0) = 2.
        let o = 1 | (0x3F << 8);
        assert_eq!(f32::from_bits(sample_flat(false, "image_sample_lz_o", &[o, c.to_bits(), c.to_bits()], 0, 1)[0]), 2.0);
        // `_c`: the reference 5 against 11; LESS (1) passes, GREATER (4) fails; the result (r, 0, 0, 1).
        let less = sample_flat(false, "image_sample_c_lz", &[5f32.to_bits(), c.to_bits(), c.to_bits()], 1, 0xF);
        assert_eq!(less.map(f32::from_bits), [1.0, 0.0, 0.0, 1.0]);
        let greater = sample_flat(false, "image_sample_c_lz", &[5f32.to_bits(), c.to_bits(), c.to_bits()], 4, 1);
        assert_eq!(f32::from_bits(greater[0]), 0.0);
        // `_c_lz_o`: the offset first, then the reference: texel (2, 0) = 2 < 5 for GREATER.
        let both = sample_flat(false, "image_sample_c_lz_o", &[o, 5f32.to_bits(), c.to_bits(), c.to_bits()], 4, 1);
        assert_eq!(f32::from_bits(both[0]), 1.0);
        // An integer format: the nearest texel's bits, unconverted.
        assert_eq!(sample_flat(true, "image_sample_lz", &[c.to_bits(), c.to_bits()], 0, 1)[0], 11);
        // Forms not sampled stay refused.
        assert!(sample_mods("image_sample_b").is_none() && sample_mods("image_sample_l_lz").is_none());
        assert!(sample_mods("image_sample_c_lz_o").is_some_and(|m| m.compare && m.offset && !m.lod));
    }

    #[test]
    fn float_atomics_order_nan_and_signed_zero() {
        let (one, two, nan) = (1f32.to_bits(), 2f32.to_bits(), f32::NAN.to_bits());
        let (pz, nz) = (0f32.to_bits(), (-0f32).to_bits());
        assert_eq!((fmin32(one, two), fmax32(one, two)), (one, two));
        assert_eq!((fmin32(nan, two), fmax32(two, nan)), (two, two), "a NaN yields the other operand");
        assert_eq!((fmin32(pz, nz), fmax32(nz, pz)), (nz, pz), "-0 below +0");
        let (a, b) = (1f64.to_bits(), (-3f64).to_bits());
        assert_eq!(atomic64("fmin", a, b, 0), Some(b));
        assert_eq!(atomic64("fmax", a, b, 0), Some(a));
        assert_eq!(atomic64("fcmpswap", a, b, 1f64.to_bits()), Some(b));
        assert_eq!(atomic64("add", u64::MAX, 2, 0), Some(1));
        assert_eq!(atomic64("cmpswap", 7, 9, 8), Some(7));
        assert_eq!(atomic64("csub", 7, 9, 8), None);
    }

    #[test]
    fn volume_sampling_interpolates_depth_and_rejects_nan_history() {
        for nan in [false, true] {
            let mut e = Volume { nan };
            let mut g = Group::new(&[], &mut e, launch());
            // Synthetic 1x1x2 R32_FLOAT, identity R swizzle, trilinear clamp sampler.
            g.waves[0].s[..8].copy_from_slice(&[0, 22 << 20, 0, (10 << 28) | 0x924, 1, 0, 0, 0]);
            g.waves[0].s[12] = 2 | (2 << 3) | (2 << 6);
            g.waves[0].s[14] = 1 << 20;
            for v in &mut g.waves[0].v[..3] {
                *v = [0.5f32.to_bits(); 64];
            }
            g.image(0, &ins(Enc::Mimg, (2 << 3) | (1 << 8), (3 << 21) | (4 << 8)), "image_sample_lz").unwrap();
            let value = f32::from_bits(g.waves[0].v[4][0]);
            if nan {
                assert!(value.is_nan());
                assert!(!class_f32(value, 56));
            } else {
                assert_eq!(value, 4.0);
            }
        }
    }
    #[test]
    fn lane_addressed_spill_keeps_both_wave64_halves_and_exec_mask() {
        let mut e = Volume { nan: false };
        let mut g = Group::new(&[], &mut e, launch());
        g.waves[0].s[M0] = 128;
        for l in 0..64 {
            g.waves[0].v[3][l] = l as u32 + 100;
        }
        g.waves[0].set_exec(0xffff_ffff_ffff_fffe);
        g.ds(0, &ins(Enc::Ds, 0, 3 << 8), "ds_write_addtid_b32").unwrap();
        g.waves[0].set_exec(u64::MAX);
        g.ds(0, &ins(Enc::Ds, 0, 4 << 24), "ds_read_addtid_b32").unwrap();
        assert_eq!(g.waves[0].v[4][0], 0);
        for l in 1..64 {
            assert_eq!(g.waves[0].v[4][l], l as u32 + 100);
        }
    }

    /// A loop over the lanes' own indices and what `laneloop` makes of it leave the same registers,
    /// for lanes of both indices and of EXEC off.
    #[test]
    fn a_folded_lane_loop_gives_what_the_loop_gives() {
        let words = crate::laneloop::example();
        let (looped, folded) = (crate::decode_words(&words).unwrap(), crate::decode_program(&words).unwrap());
        assert!(folded.iter().all(|i| i.name() != Some("v_movrels_b32")));
        for exec in [0xFFFF_FFFFu64, 0x8421_F00F, 0x1, 0] {
            let after = |p: &[Inst]| {
                let mut e = Volume { nan: false };
                let mut g = Group::new(p, &mut e, Launch { wave64: false, ..launch() });
                g.waves[0].s[24] = 0x00FF_FF00;
                for l in 0..32 {
                    g.waves[0].v[0][l] = 1000 + l as u32;
                    g.waves[0].v[1][l] = 2000 + l as u32;
                    g.waves[0].v[31][l] = 3000 + l as u32;
                    g.waves[0].v[26][l] = (if l % 3 == 0 { -1.0f32 } else { 1.0 }).to_bits();
                }
                g.waves[0].set_exec(exec);
                g.run(1000).unwrap();
                let w = &g.waves[0];
                (w.v[31][..32].to_vec(), w.v[9][..32].to_vec(), w.s[17], w.s[crate::OP_EXEC_LO as usize])
            };
            let (a, b) = (after(&looped), after(&folded));
            assert_eq!(a, b, "exec {exec:#x}");
            if exec == 0xFFFF_FFFF {
                assert!(a.0.iter().any(|&x| x < 2000) && a.0.iter().any(|&x| (2000..3000).contains(&x)), "{:?}", a.0);
            }
        }
    }

    /// A compare in a wave of 32 writes one SGPR; in a wave of 64 the pair.
    #[test]
    fn compare_masks_are_as_wide_as_the_wave() {
        // v_cmp_le_u32 s10, s15, v6 (SDWA); s_endpgm
        let p = crate::decode_program(&[0x7d860cf9, 0x06868a0f, 0xBF81_0000]).unwrap();
        for wave64 in [false, true] {
            let mut e = Volume { nan: false };
            let mut g = Group::new(&p, &mut e, Launch { wave64, ..launch() });
            let lanes = if wave64 { 64 } else { 32 };
            g.waves[0].s[15] = 8;
            g.waves[0].s[11] = 0x1234;
            for l in 0..lanes {
                g.waves[0].v[6][l] = if l == 3 || l == 40 { 9 } else { 1 };
            }
            g.waves[0].set_exec(if wave64 { u64::MAX } else { 0xFFFF_FFFF });
            g.run(100).unwrap();
            assert_eq!((g.waves[0].s[10], g.waves[0].s[11]), (8, if wave64 { 1 << 8 } else { 0x1234 }));
        }
    }

    /// ds_swizzle_b32 moves its ADDR operand's value (DATA0 is ignored), in bitmask and rotate
    /// modes; the masked rotation's lanes are the hardware's (AnyPS5's DsSwizzle execution test).
    #[test]
    fn swizzle_reads_addr_and_rotates() {
        let mut e = Volume { nan: false };
        let mut g = Group::new(&[], &mut e, launch());
        for l in 0..64 {
            g.waves[0].v[3][l] = 1000 + l as u32;
            g.waves[0].v[5][l] = 7;
        }
        // vdst v4, addr v3, data0 v5.
        let swz = |g: &mut Group<'_, Volume>, off: u32| {
            g.ds(0, &ins(Enc::Ds, off, (4 << 24) | (5 << 8) | 3), "ds_swizzle_b32").unwrap();
            g.waves[0].v[4]
        };
        // Bitmask identity (and 31, or 0, xor 0).
        let r = swz(&mut g, 0x1F);
        assert!((0..64).all(|l| r[l] == 1000 + l as u32));
        // Rotate left by 1 within 32 lanes.
        let r = swz(&mut g, 0xC000 | (1 << 5));
        assert_eq!((r[0], r[31], r[32], r[63]), (1001, 1000, 1033, 1032));
        // Rotate right by 5, lane bits 2-3 kept.
        let r = swz(&mut g, 0xC000 | 0x400 | (5 << 5) | 0xC);
        for (l, src) in [(0, 19), (1, 16), (4, 23), (5, 4), (16, 3), (17, 0)] {
            assert_eq!(r[l], 1000 + src, "lane {l}");
        }
    }

    #[test]
    fn packed_d16_signed_stores_sign_extend_each_half() {
        struct BufferStore(Vec<u8>);
        impl Env for BufferStore {
            fn read(&mut self, _: u64, _: &mut [u8]) -> bool { false }
            fn write(&mut self, _: u64, bytes: &[u8]) { self.0.extend_from_slice(bytes); }
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> { None }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
        }
        let mut env = BufferStore(Vec::new());
        let mut g = Group::new(&[], &mut env, launch());
        g.waves[0].set_exec(1);
        let store = ins(Enc::Mubuf, 0, (128 << 24) | (3 << 8)); // soffset=0, vdata=v3, srsrc=s[0:3]
        for (fmt, value, name) in [
            (6, 0x0000ffff, "buffer_store_format_d16_x"),  // -1 -> R8_SINT
            (6, 0x80000000, "buffer_store_format_d16_hi_x"), // -32768 -> R8_SINT saturates -128
            (12, 0x00008000, "buffer_store_format_d16_x"), // -32768 -> R16_SINT
            (21, 0xffff0000, "buffer_store_format_d16_hi_x"), // -1 -> R32_SINT
            (28, 0x7fffff80, "buffer_store_format_d16_xy"), // -128, 32767 -> R16G16_SINT
            (5, 0x0000ffff, "buffer_store_format_d16_x"), // UINT retains zero extension/saturates
        ] {
            // A raw byte-bounded view: mode 0 with stride 0 rejects even offset-zero payloads.
            g.waves[0].s[..4].copy_from_slice(&[0, 0, 64, (fmt << 12) | 0x31000000]);
            g.waves[0].v[3][0] = value;
            g.buffer(0, &store, name).unwrap();
        }
        drop(g);
        assert_eq!(env.0, [0xff, 0x80, 0x00, 0x80, 0xff, 0xff, 0xff, 0xff, 0x80, 0xff, 0xff, 0x7f, 0xff]);
    }

    /// Untyped d16 buffer loads write one half of the VGPR and keep the other (a stage that
    /// took the dword at the offset instead read two shorts into the register); _d16_hi
    /// stores write the high half's bytes alone.
    #[test]
    fn untyped_d16_buffer_accesses_touch_one_half() {
        struct Mem(Vec<u8>, Vec<(u64, Vec<u8>)>);
        impl Env for Mem {
            fn read(&mut self, a: u64, out: &mut [u8]) -> bool {
                let a = a as usize;
                out.copy_from_slice(&self.0[a..a + out.len()]);
                true
            }
            fn write(&mut self, a: u64, bytes: &[u8]) { self.1.push((a, bytes.to_vec())); }
            fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> { None }
            fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
        }
        let mut env = Mem(vec![0x11, 0x22, 0xff, 0x81, 0x01, 0x02, 0x00, 0x00], Vec::new());
        let mut g = Group::new(&[], &mut env, launch());
        g.waves[0].set_exec(1);
        g.waves[0].s[..4].copy_from_slice(&[0, 0, 64, (4 << 12) | 0x31000000]);
        // offset 2, vdata v3, srsrc s[0:3], soffset 0.
        let at2 = ins(Enc::Mubuf, 2, (128 << 24) | (3 << 8));
        let load = |g: &mut Group<'_, Mem>, name: &str| {
            g.waves[0].v[3][0] = 0x3c00_3c00;
            g.buffer(0, &at2, name).unwrap();
            g.waves[0].v[3][0]
        };
        assert_eq!(load(&mut g, "buffer_load_short_d16_hi"), 0x81ff_3c00);
        assert_eq!(load(&mut g, "buffer_load_short_d16"), 0x3c00_81ff);
        assert_eq!(load(&mut g, "buffer_load_ubyte_d16_hi"), 0x00ff_3c00);
        assert_eq!(load(&mut g, "buffer_load_sbyte_d16"), 0x3c00_ffff);
        assert_eq!(load(&mut g, "buffer_load_sbyte_d16_hi"), 0xffff_3c00);
        assert_eq!(load(&mut g, "buffer_load_ushort"), 0x0000_81ff);
        assert_eq!(load(&mut g, "buffer_load_dword"), 0x0201_81ff);
        g.waves[0].v[3][0] = 0xbeef_1234;
        g.buffer(0, &at2, "buffer_store_short_d16_hi").unwrap();
        g.buffer(0, &at2, "buffer_store_byte_d16_hi").unwrap();
        g.buffer(0, &at2, "buffer_store_short").unwrap();
        drop(g);
        assert_eq!(env.1, [(2, vec![0xef, 0xbe]), (2, vec![0xef]), (2, vec![0x34, 0x12])]);
    }

    #[test]
    fn unorm_store_rounds_the_exact_product() {
        // Captured packed store value is just below the halfway point;
        // f32 multiplication would round it to 641.5 and then to 642.
        assert_eq!(to_component(0x3f20_8822, 10, Num::Unorm), 641);
        assert_eq!(to_component(0x3f20_8823, 10, Num::Unorm), 642);
        assert_eq!(to_component(0.5f32.to_bits(), 10, Num::Unorm), 512);
        assert_eq!(to_component(0.5f32.to_bits(), 8, Num::Unorm), 128);
        assert_eq!(to_component(f32::NAN.to_bits(), 10, Num::Unorm), 0);
    }

    /// Formatted-store components: integers saturate to the width, scaled formats store as
    /// normalized ones (the hardware's, AnyPS5's FormattedStore execution test).
    #[test]
    fn formatted_store_components_saturate() {
        assert_eq!(to_component(0x100, 8, Num::Uint), 0xFF);
        assert_eq!(to_component(u32::MAX, 8, Num::Uint), 0xFF);
        assert_eq!(to_component(0xFFFF, 16, Num::Sint), 0x7FFF);
        assert_eq!(to_component(0xFFFF_8000, 16, Num::Sint), 0x8000);
        assert_eq!(to_component(1.0f32.to_bits(), 8, Num::Uscaled), 0xFF);
        assert_eq!(to_component(0.5f32.to_bits(), 8, Num::Uscaled), 0x80);
        assert_eq!(to_component((-1.0f32).to_bits(), 16, Num::Sscaled), 0x8001);
    }
}

#[cfg(test)]
mod med3_tests {
    use super::med3_f32;

    /// V_MED3_F32's NaN rule (AMD's RDNA2 ISA reference): a NaN among the inputs gives the
    /// smallest of the others, wherever it stands.
    #[test]
    fn med3_follows_the_hardware_with_nans() {
        let n = f32::NAN;
        assert_eq!(med3_f32(71.0, 5.0, 0.0), 5.0);
        assert_eq!(med3_f32(71.0, -3.0, 0.0), 0.0);
        assert_eq!(med3_f32(71.0, 90.0, 0.0), 71.0);
        // The fog's slice clamp med3(71.0, x, 0): a NaN x gives slice 0, as on the console.
        assert_eq!(med3_f32(71.0, n, 0.0), 0.0);
        assert_eq!(med3_f32(n, 1.0, 0.0), 0.0);
        assert_eq!(med3_f32(2.0, 1.0, n), 1.0);
        assert_eq!(med3_f32(n, n, 2.0), 2.0);
        assert!(med3_f32(n, n, n).is_nan());
    }
}

/// The GDS byte address (dword aligned, within `translate::GDS_BYTES`) of an access at `rel`
/// bytes into the allocation M0 describes: base in M0[31:16], size in bytes in M0[15:0]; None
/// at or past the size (the access is dropped). The translator emits the same rule
/// (`translate::mem::gds`).
pub fn gds_address(m0: u32, rel: u32) -> Option<u32> {
    let (base, size) = (m0 >> 16, m0 & 0xFFFF);
    (rel < size).then(|| (base.wrapping_add(rel) & (crate::translate::GDS_BYTES - 1)) & !3)
}

#[cfg(test)]
mod gds_tests {
    use super::*;

    /// `RDNA_TRY_DIR=<dir>` (development): the instructions of the programs `*.bin` there that
    /// this interpreter lacks, each tried alone.
    #[test]
    fn missing_instructions_of_saved_programs() {
        let Ok(dir) = std::env::var("RDNA_TRY_DIR") else { return };
        let mut missing = std::collections::BTreeMap::<String, u32>::new();
        for path in std::fs::read_dir(&dir).unwrap().flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")) {
            let words: Vec<u32> = std::fs::read(&path).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            for ins in crate::decode_program(&words).unwrap_or_default() {
                let alone = [ins];
                let mut env = Nothing;
                let launch = Launch { wave64: false, local_size: [32, 1, 1], rsrc2: 0, user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 4096, code_base: 0, float_mode: 0xC0, probe: None };
                let mut g = Group::new(&alone, &mut env, launch);
                if let Err(m) = g.step(0) {
                    if m.contains("emulated") || m.contains("unsupported") {
                        let what = m.split_once(": ").map_or(m.as_str(), |x| x.1);
                        *missing.entry(what.to_string()).or_default() += 1;
                    }
                }
            }
        }
        eprintln!("missing: {missing:#?}");
    }

    struct Nothing;
    impl Env for Nothing {
        fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        fn write(&mut self, _: u64, _: &[u8]) {}
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }

    struct NoMem;
    impl Env for NoMem {
        fn read(&mut self, _: u64, _: &mut [u8]) -> bool {
            false
        }
        fn write(&mut self, _: u64, _: &[u8]) {
            panic!("unexpected write")
        }
        fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> {
            None
        }
        fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) {}
    }
    fn launch() -> Launch {
        Launch { wave64: false, local_size: [4, 1, 1], rsrc2: 0, user: vec![], group: [0; 3], threads: [0; 3], lds_bytes: 0, code_base: 0, float_mode: 0xC0, probe: None }
    }
    /// A GDS DS instruction: offset, VGPR address, data, destination.
    fn gds_ins(off: u32, addr: u32, data: u32, vdst: u32) -> Inst {
        Inst { enc: Enc::Ds, op: 0, pc: 0, len: 2, w0: (off & 0xFFFF) | (1 << 17), w1: addr | (data << 8) | (vdst << 24), lit: None, ext: crate::Ext::None, nsa: [0; 12] }
    }
    fn dword(g: &Group<NoMem>, a: usize) -> u32 {
        u32::from_le_bytes(g.gds[a..a + 4].try_into().unwrap())
    }

    #[test]
    fn address_rule_takes_the_base_from_the_high_half() {
        // Astro Bot's allocation: base 0xc60, 32 bytes; its CP clears 0xc68..0xc7c.
        assert_eq!(gds_address(0x0c60_0020, 0x8), Some(0xc68));
        assert_eq!(gds_address(0x0c60_0020, 0x1c), Some(0xc7c));
        assert_eq!(gds_address(0x0c60_0020, 0x20), None);
        assert_eq!(gds_address(0x0c60_0020, u32::MAX), None);
        assert_eq!(gds_address(0, 0), None);
        // A base near the end wraps within the GDS, never out of it.
        assert!(gds_address(0xffff_ffff, 0x10).unwrap() < crate::translate::GDS_BYTES);
    }

    #[test]
    fn gds_add_counts_at_the_allocation_and_drops_past_its_size() {
        let mut e = NoMem;
        let mut g = Group::new(&[], &mut e, launch());
        g.waves[0].s[M0] = 0x0c60_0020;
        g.waves[0].set_exec(0b1111);
        for l in 0..4 {
            g.waves[0].v[1][l] = if l < 3 { 0 } else { 0x20 }; // lane 3: past the size
            g.waves[0].v[2][l] = 1;
        }
        // ds_add_rtn_u32 v3, v1, v2 offset:8 gds
        g.ds(0, &gds_ins(8, 1, 2, 3), "ds_add_rtn_u32").unwrap();
        assert_eq!(dword(&g, 0xc68), 3);
        assert_eq!(dword(&g, 0x28), 0, "the low half is the size, not the base");
        assert_eq!((0..4).map(|l| g.waves[0].v[3][l]).collect::<Vec<_>>(), vec![0, 1, 2, 0]);
        // ds_append v4 offset:0x10 gds: one per lane, pre-op values.
        g.ds(0, &gds_ins(0x10, 0, 0, 4), "ds_append").unwrap();
        assert_eq!(dword(&g, 0xc70), 4);
        assert_eq!((0..4).map(|l| g.waves[0].v[4][l]).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        // ds_read_b32 past the size gives 0.
        for l in 0..4 {
            g.waves[0].v[1][l] = 0x40;
            g.waves[0].v[5][l] = 7;
        }
        g.ds(0, &gds_ins(0, 1, 0, 5), "ds_read_b32").unwrap();
        assert_eq!(g.waves[0].v[5][0], 0);
    }
}
