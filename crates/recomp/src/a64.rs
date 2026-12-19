//! An arm64 (A64) instruction encoder: what the translator emits, one function per instruction
//! form, into a buffer of 32-bit words, with labels for branches.
//!
//! Registers are numbers 0-31. In most data-processing forms 31 is the zero register (`xzr`);
//! in address bases and in `add`/`sub` with an immediate it is `sp`. Every encoding here is
//! checked against the system assembler (tests at the end).

#![allow(clippy::too_many_arguments)]

/// Condition codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
}

impl Cond {
    pub fn invert(self) -> Cond {
        // (Pairs differ in their lowest bit.)
        unsafe { std::mem::transmute::<u32, Cond>(self as u32 ^ 1) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

/// Access sizes, as the `size` field of loads and stores encodes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    B = 0,
    H = 1,
    W = 2,
    X = 3,
}

impl Size {
    pub fn bytes(self) -> u32 {
        1 << self as u32
    }
    pub fn from_bytes(n: u32) -> Size {
        match n {
            1 => Size::B,
            2 => Size::H,
            4 => Size::W,
            _ => Size::X,
        }
    }
}

/// The atomic read-modify-write operations of `ld<op>al`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Add = 0,
    Clr = 1,
    Eor = 2,
    Set = 3,
}

pub const ZR: u32 = 31;
pub const SP: u32 = 31;
pub const LR: u32 = 30;
pub const FP: u32 = 29;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

#[derive(Clone, Copy)]
enum Fix {
    /// `b`/`bl`: 26 bits at 0.
    B26,
    /// `b.cond`, `cbz`: 19 bits at 5.
    B19,
    /// `tbz`: 14 bits at 5.
    B14,
    /// `adr`: 21 bits, split.
    Adr,
}

#[derive(Default)]
pub struct Asm {
    pub code: Vec<u32>,
    labels: Vec<Option<u32>>,
    fixups: Vec<(usize, Label, Fix)>,
}

fn sf(x64: bool) -> u32 {
    (x64 as u32) << 31
}

/// The `N:immr:imms` encoding of a logical immediate, if `v` (of 32 or 64 bits) has one.
pub fn logical_imm(v: u64, x64: bool) -> Option<u32> {
    let v = if x64 { v } else { (v & 0xffff_ffff) | (v << 32) };
    if v == 0 || v == u64::MAX {
        return None;
    }
    // The smallest element size whose repetition gives v.
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (v & mask) != ((v >> half) & mask) {
            break;
        }
        size = half;
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let e = v & mask;
    // e must be a rotated run of ones.
    let ones = e.count_ones();
    // Rotate right until the run starts at bit 0 and is contiguous.
    let rot = (0..size).find(|&r| {
        let x = if r == 0 { e } else { ((e >> r) | (e << (size - r))) & mask };
        x == (1u64 << ones) - 1
    })?;
    // immr: the right rotation that, applied to the run at bit 0, gives e.
    let immr = (size - rot) % size;
    let imms = ((!(size * 2 - 1)) & 0x3f) | (ones - 1);
    let n = (size == 64) as u32;
    Some(n << 22 | immr << 16 | imms << 10)
}

impl Asm {
    pub fn new() -> Asm {
        Asm::default()
    }

    pub fn emit(&mut self, w: u32) {
        self.code.push(w);
    }

    pub fn len(&self) -> usize {
        self.code.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    // --- Labels -------------------------------------------------------------------------

    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, l: Label) {
        self.labels[l.0 as usize] = Some(self.code.len() as u32);
    }

    pub fn new_bound(&mut self) -> Label {
        let l = self.label();
        self.bind(l);
        l
    }

    fn fix(&mut self, l: Label, f: Fix, w: u32) {
        self.fixups.push((self.code.len(), l, f));
        self.emit(w);
    }

    /// Resolves the branches to labels; every label used must be bound.
    pub fn finish(&mut self) -> Result<(), String> {
        for &(at, l, f) in &self.fixups {
            let to = self.labels[l.0 as usize].ok_or_else(|| format!("label {} not bound", l.0))?;
            let d = to as i64 - at as i64;
            let (bits, shift, mask) = match f {
                Fix::B26 => (26, 0, 0x03ff_ffff),
                Fix::B19 => (19, 5, 0x7_ffff << 5),
                Fix::B14 => (14, 5, 0x3fff << 5),
                Fix::Adr => (21, 0, 0),
            };
            if d < -(1 << (bits - 1)) || d >= 1 << (bits - 1) {
                return Err(format!("branch to label {} out of range ({d} words)", l.0));
            }
            let w = &mut self.code[at];
            match f {
                Fix::Adr => {
                    let b = d * 4;
                    *w |= ((b as u32 & 3) << 29) | (((b >> 2) as u32 & 0x7_ffff) << 5);
                }
                _ => *w |= ((d as u32) << shift) & mask,
            }
        }
        self.fixups.clear();
        Ok(())
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.code.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    // --- Data processing: registers -----------------------------------------------------

    fn arith_sr(&mut self, base: u32, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.emit(sf(x64) | base | (sh as u32) << 22 | m << 16 | (amt & 63) << 10 | n << 5 | d);
    }
    pub fn add(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x0b00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn add_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x0b00_0000, x64, d, n, m, sh, amt);
    }
    pub fn adds(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x2b00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn adds_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x2b00_0000, x64, d, n, m, sh, amt);
    }
    pub fn sub(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x4b00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn sub_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x4b00_0000, x64, d, n, m, sh, amt);
    }
    pub fn subs(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x6b00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn subs_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x6b00_0000, x64, d, n, m, sh, amt);
    }
    pub fn and(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x0a00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn ands(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x6a00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn ands_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x6a00_0000, x64, d, n, m, sh, amt);
    }
    pub fn orr(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x2a00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn orr_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x2a00_0000, x64, d, n, m, sh, amt);
    }
    pub fn eor(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x4a00_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn eor_sh(&mut self, x64: bool, d: u32, n: u32, m: u32, sh: Shift, amt: u32) {
        self.arith_sr(0x4a00_0000, x64, d, n, m, sh, amt);
    }
    pub fn bic(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x0a20_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    pub fn orn(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.arith_sr(0x2a20_0000, x64, d, n, m, Shift::Lsl, 0);
    }
    /// `mov d, m` (between general registers; not `sp`).
    pub fn mov(&mut self, x64: bool, d: u32, m: u32) {
        self.orr(x64, d, ZR, m);
    }
    pub fn mvn(&mut self, x64: bool, d: u32, m: u32) {
        self.orn(x64, d, ZR, m);
    }
    pub fn neg(&mut self, x64: bool, d: u32, m: u32) {
        self.sub(x64, d, ZR, m);
    }
    pub fn negs(&mut self, x64: bool, d: u32, m: u32) {
        self.subs(x64, d, ZR, m);
    }
    pub fn cmp(&mut self, x64: bool, n: u32, m: u32) {
        self.subs(x64, ZR, n, m);
    }
    pub fn tst(&mut self, x64: bool, n: u32, m: u32) {
        self.ands(x64, ZR, n, m);
    }

    fn adc_like(&mut self, base: u32, x64: bool, d: u32, n: u32, m: u32) {
        self.emit(sf(x64) | base | m << 16 | n << 5 | d);
    }
    pub fn adc(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.adc_like(0x1a00_0000, x64, d, n, m);
    }
    pub fn adcs(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.adc_like(0x3a00_0000, x64, d, n, m);
    }
    pub fn sbc(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.adc_like(0x5a00_0000, x64, d, n, m);
    }
    pub fn sbcs(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.adc_like(0x7a00_0000, x64, d, n, m);
    }

    fn csel_like(&mut self, base: u32, x64: bool, d: u32, n: u32, m: u32, c: Cond) {
        self.emit(sf(x64) | base | m << 16 | (c as u32) << 12 | n << 5 | d);
    }
    pub fn csel(&mut self, x64: bool, d: u32, n: u32, m: u32, c: Cond) {
        self.csel_like(0x1a80_0000, x64, d, n, m, c);
    }
    pub fn csinc(&mut self, x64: bool, d: u32, n: u32, m: u32, c: Cond) {
        self.csel_like(0x1a80_0400, x64, d, n, m, c);
    }
    pub fn csinv(&mut self, x64: bool, d: u32, n: u32, m: u32, c: Cond) {
        self.csel_like(0x5a80_0000, x64, d, n, m, c);
    }
    pub fn csneg(&mut self, x64: bool, d: u32, n: u32, m: u32, c: Cond) {
        self.csel_like(0x5a80_0400, x64, d, n, m, c);
    }
    /// `cset d, c`: 1 if c holds, else 0.
    pub fn cset(&mut self, x64: bool, d: u32, c: Cond) {
        self.csinc(x64, d, ZR, ZR, c.invert());
    }
    /// `csetm d, c`: all ones if c holds, else 0.
    pub fn csetm(&mut self, x64: bool, d: u32, c: Cond) {
        self.csinv(x64, d, ZR, ZR, c.invert());
    }

    /// `ccmp n, #imm5, #nzcv, c`: if c holds, the flags of `n - imm`; else `nzcv`.
    pub fn ccmp_imm(&mut self, x64: bool, n: u32, imm: u32, nzcv: u32, c: Cond) {
        self.emit(sf(x64) | 0x7a40_0800 | (imm & 31) << 16 | (c as u32) << 12 | n << 5 | (nzcv & 15));
    }
    /// `ccmp n, m, #nzcv, c`.
    pub fn ccmp(&mut self, x64: bool, n: u32, m: u32, nzcv: u32, c: Cond) {
        self.emit(sf(x64) | 0x7a40_0000 | m << 16 | (c as u32) << 12 | n << 5 | (nzcv & 15));
    }

    fn dp2(&mut self, op: u32, x64: bool, d: u32, n: u32, m: u32) {
        self.emit(sf(x64) | 0x1ac0_0000 | m << 16 | op << 10 | n << 5 | d);
    }
    pub fn lslv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b001000, x64, d, n, m);
    }
    pub fn lsrv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b001001, x64, d, n, m);
    }
    pub fn asrv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b001010, x64, d, n, m);
    }
    pub fn rorv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b001011, x64, d, n, m);
    }
    pub fn udiv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b000010, x64, d, n, m);
    }
    pub fn sdiv(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.dp2(0b000011, x64, d, n, m);
    }

    fn dp1(&mut self, op: u32, x64: bool, d: u32, n: u32) {
        self.emit(sf(x64) | 0x5ac0_0000 | op << 10 | n << 5 | d);
    }
    pub fn rbit(&mut self, x64: bool, d: u32, n: u32) {
        self.dp1(0, x64, d, n);
    }
    pub fn rev16(&mut self, x64: bool, d: u32, n: u32) {
        self.dp1(1, x64, d, n);
    }
    /// `rev`: the bytes of the whole register reversed.
    pub fn rev(&mut self, x64: bool, d: u32, n: u32) {
        self.dp1(if x64 { 3 } else { 2 }, x64, d, n);
    }
    pub fn clz(&mut self, x64: bool, d: u32, n: u32) {
        self.dp1(4, x64, d, n);
    }

    fn dp3(&mut self, base: u32, d: u32, n: u32, m: u32, a: u32) {
        self.emit(base | m << 16 | a << 10 | n << 5 | d);
    }
    pub fn madd(&mut self, x64: bool, d: u32, n: u32, m: u32, a: u32) {
        self.dp3(sf(x64) | 0x1b00_0000, d, n, m, a);
    }
    pub fn msub(&mut self, x64: bool, d: u32, n: u32, m: u32, a: u32) {
        self.dp3(sf(x64) | 0x1b00_8000, d, n, m, a);
    }
    pub fn mul(&mut self, x64: bool, d: u32, n: u32, m: u32) {
        self.madd(x64, d, n, m, ZR);
    }
    pub fn smulh(&mut self, d: u32, n: u32, m: u32) {
        self.dp3(0x9b40_0000, d, n, m, ZR);
    }
    pub fn umulh(&mut self, d: u32, n: u32, m: u32) {
        self.dp3(0x9bc0_0000, d, n, m, ZR);
    }
    /// `smull d, wn, wm`: the 64-bit product of two signed 32-bit values.
    pub fn smull(&mut self, d: u32, n: u32, m: u32) {
        self.dp3(0x9b20_0000, d, n, m, ZR);
    }
    pub fn umull(&mut self, d: u32, n: u32, m: u32) {
        self.dp3(0x9ba0_0000, d, n, m, ZR);
    }

    // --- Bitfields ----------------------------------------------------------------------

    fn bfm_like(&mut self, base: u32, x64: bool, d: u32, n: u32, immr: u32, imms: u32) {
        self.emit(sf(x64) | base | (x64 as u32) << 22 | (immr & 63) << 16 | (imms & 63) << 10 | n << 5 | d);
    }
    pub fn sbfm(&mut self, x64: bool, d: u32, n: u32, immr: u32, imms: u32) {
        self.bfm_like(0x1300_0000, x64, d, n, immr, imms);
    }
    pub fn bfm(&mut self, x64: bool, d: u32, n: u32, immr: u32, imms: u32) {
        self.bfm_like(0x3300_0000, x64, d, n, immr, imms);
    }
    pub fn ubfm(&mut self, x64: bool, d: u32, n: u32, immr: u32, imms: u32) {
        self.bfm_like(0x5300_0000, x64, d, n, immr, imms);
    }
    fn width(x64: bool) -> u32 {
        if x64 { 64 } else { 32 }
    }
    pub fn lsl_imm(&mut self, x64: bool, d: u32, n: u32, s: u32) {
        let w = Self::width(x64);
        self.ubfm(x64, d, n, (w - s) % w, w - 1 - s);
    }
    pub fn lsr_imm(&mut self, x64: bool, d: u32, n: u32, s: u32) {
        self.ubfm(x64, d, n, s, Self::width(x64) - 1);
    }
    pub fn asr_imm(&mut self, x64: bool, d: u32, n: u32, s: u32) {
        self.sbfm(x64, d, n, s, Self::width(x64) - 1);
    }
    pub fn ror_imm(&mut self, x64: bool, d: u32, n: u32, s: u32) {
        self.extr(x64, d, n, n, s);
    }
    /// `ubfx d, n, #lsb, #width`.
    pub fn ubfx(&mut self, x64: bool, d: u32, n: u32, lsb: u32, width: u32) {
        self.ubfm(x64, d, n, lsb, lsb + width - 1);
    }
    pub fn sbfx(&mut self, x64: bool, d: u32, n: u32, lsb: u32, width: u32) {
        self.sbfm(x64, d, n, lsb, lsb + width - 1);
    }
    /// `bfi d, n, #lsb, #width`: n's low bits into d at lsb.
    pub fn bfi(&mut self, x64: bool, d: u32, n: u32, lsb: u32, width: u32) {
        let w = Self::width(x64);
        self.bfm(x64, d, n, (w - lsb) % w, width - 1);
    }
    /// `bfxil d, n, #lsb, #width`: n's bits from lsb into d's low bits.
    pub fn bfxil(&mut self, x64: bool, d: u32, n: u32, lsb: u32, width: u32) {
        self.bfm(x64, d, n, lsb, lsb + width - 1);
    }
    pub fn uxtb(&mut self, d: u32, n: u32) {
        self.ubfm(false, d, n, 0, 7);
    }
    pub fn uxth(&mut self, d: u32, n: u32) {
        self.ubfm(false, d, n, 0, 15);
    }
    pub fn sxtb(&mut self, x64: bool, d: u32, n: u32) {
        self.sbfm(x64, d, n, 0, 7);
    }
    pub fn sxth(&mut self, x64: bool, d: u32, n: u32) {
        self.sbfm(x64, d, n, 0, 15);
    }
    pub fn sxtw(&mut self, d: u32, n: u32) {
        self.sbfm(true, d, n, 0, 31);
    }
    pub fn extr(&mut self, x64: bool, d: u32, n: u32, m: u32, lsb: u32) {
        self.emit(sf(x64) | 0x1380_0000 | (x64 as u32) << 22 | m << 16 | (lsb & 63) << 10 | n << 5 | d);
    }

    // --- Immediates ---------------------------------------------------------------------

    fn arith_imm(&mut self, base: u32, x64: bool, d: u32, n: u32, imm: u32, lsl12: bool) {
        self.emit(sf(x64) | base | (lsl12 as u32) << 22 | (imm & 0xfff) << 10 | n << 5 | d);
    }
    /// `add d, n, #imm` (`imm` < 4096, or a multiple of 4096 below 2^24). 31 is `sp` here.
    pub fn add_imm(&mut self, x64: bool, d: u32, n: u32, imm: u32) {
        if imm >= 0x1000 {
            debug_assert!(imm & 0xfff == 0 && imm < 1 << 24);
            self.arith_imm(0x1100_0000, x64, d, n, imm >> 12, true);
        } else {
            self.arith_imm(0x1100_0000, x64, d, n, imm, false);
        }
    }
    pub fn adds_imm(&mut self, x64: bool, d: u32, n: u32, imm: u32) {
        self.arith_imm(0x3100_0000, x64, d, n, imm, false);
    }
    pub fn sub_imm(&mut self, x64: bool, d: u32, n: u32, imm: u32) {
        if imm >= 0x1000 {
            debug_assert!(imm & 0xfff == 0 && imm < 1 << 24);
            self.arith_imm(0x5100_0000, x64, d, n, imm >> 12, true);
        } else {
            self.arith_imm(0x5100_0000, x64, d, n, imm, false);
        }
    }
    pub fn subs_imm(&mut self, x64: bool, d: u32, n: u32, imm: u32) {
        self.arith_imm(0x7100_0000, x64, d, n, imm, false);
    }
    pub fn cmp_imm(&mut self, x64: bool, n: u32, imm: u32) {
        self.subs_imm(x64, ZR, n, imm);
    }

    /// A logical operation with an immediate, if `imm` has an encoding.
    fn logic_imm(&mut self, base: u32, x64: bool, d: u32, n: u32, imm: u64) -> bool {
        match logical_imm(imm, x64) {
            Some(e) => {
                self.emit(sf(x64) | base | e | n << 5 | d);
                true
            }
            None => false,
        }
    }
    /// `and d, n, #imm`; `imm` must have an encoding ([`logical_imm`]; `try_and_imm` when it
    /// may not).
    pub fn and_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) {
        assert!(self.try_and_imm(x64, d, n, imm), "and #{imm:#x}: no encoding");
    }
    pub fn orr_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) {
        assert!(self.try_orr_imm(x64, d, n, imm), "orr #{imm:#x}: no encoding");
    }
    pub fn eor_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) {
        assert!(self.try_eor_imm(x64, d, n, imm), "eor #{imm:#x}: no encoding");
    }
    pub fn ands_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) {
        assert!(self.try_ands_imm(x64, d, n, imm), "ands #{imm:#x}: no encoding");
    }
    pub fn try_and_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) -> bool {
        self.logic_imm(0x1200_0000, x64, d, n, imm)
    }
    pub fn try_orr_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) -> bool {
        self.logic_imm(0x3200_0000, x64, d, n, imm)
    }
    pub fn try_eor_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) -> bool {
        self.logic_imm(0x5200_0000, x64, d, n, imm)
    }
    pub fn try_ands_imm(&mut self, x64: bool, d: u32, n: u32, imm: u64) -> bool {
        self.logic_imm(0x7200_0000, x64, d, n, imm)
    }

    pub fn movz(&mut self, x64: bool, d: u32, imm: u16, hw: u32) {
        self.emit(sf(x64) | 0x5280_0000 | hw << 21 | (imm as u32) << 5 | d);
    }
    pub fn movn(&mut self, x64: bool, d: u32, imm: u16, hw: u32) {
        self.emit(sf(x64) | 0x1280_0000 | hw << 21 | (imm as u32) << 5 | d);
    }
    pub fn movk(&mut self, x64: bool, d: u32, imm: u16, hw: u32) {
        self.emit(sf(x64) | 0x7280_0000 | hw << 21 | (imm as u32) << 5 | d);
    }

    /// Any constant into `d`, in the fewest instructions this knows.
    pub fn mov_imm(&mut self, x64: bool, d: u32, v: u64) {
        let v = if x64 { v } else { v & 0xffff_ffff };
        let parts = if x64 { 4 } else { 2 };
        let half = |i: u32| ((v >> (16 * i)) & 0xffff) as u16;
        let zeros = (0..parts).filter(|&i| half(i) == 0).count();
        let ones = (0..parts).filter(|&i| half(i) == 0xffff).count();
        if zeros < parts as usize - 1 && ones < parts as usize - 1 && v != 0 && logical_imm(v, x64).is_some() {
            self.orr_imm(x64, d, ZR, v);
            return;
        }
        if ones > zeros {
            let mut first = true;
            for i in 0..parts {
                if half(i) != 0xffff {
                    if first {
                        self.movn(x64, d, !half(i), i);
                        first = false;
                    } else {
                        self.movk(x64, d, half(i), i);
                    }
                }
            }
            if first {
                self.movn(x64, d, 0, 0);
            }
        } else {
            let mut first = true;
            for i in 0..parts {
                if half(i) != 0 {
                    if first {
                        self.movz(x64, d, half(i), i);
                        first = false;
                    } else {
                        self.movk(x64, d, half(i), i);
                    }
                }
            }
            if first {
                self.movz(x64, d, 0, 0);
            }
        }
    }

    // --- Loads and stores ---------------------------------------------------------------

    /// `ldr`/`str` with an unsigned offset scaled by the size; `opc` 0 store, 1 load,
    /// 2 load sign-extended to 64 bits, 3 load sign-extended to 32 bits.
    fn ls_uimm(&mut self, size: Size, opc: u32, t: u32, n: u32, off: u32) {
        let s = size as u32;
        debug_assert!(off % (1 << s) == 0 && off >> s < 4096);
        self.emit(0x3900_0000 | s << 30 | opc << 22 | (off >> s) << 10 | n << 5 | t);
    }
    fn ls_unscaled(&mut self, size: Size, opc: u32, t: u32, n: u32, off: i32) {
        debug_assert!((-256..256).contains(&off));
        self.emit(0x3800_0000 | (size as u32) << 30 | opc << 22 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
    }
    fn ls_reg(&mut self, size: Size, opc: u32, t: u32, n: u32, m: u32, scaled: bool) {
        self.emit(0x3820_0800 | (size as u32) << 30 | opc << 22 | m << 16 | 0b011 << 13 | (scaled as u32) << 12 | n << 5 | t);
    }
    /// Whether `off` fits a load or store of `size` with no address arithmetic.
    pub fn fits_offset(size: Size, off: i64) -> bool {
        let s = size as u32;
        (-256..256).contains(&off) || (off >= 0 && off % (1 << s) == 0 && (off >> s) < 4096)
    }
    fn ls_off(&mut self, size: Size, opc: u32, t: u32, n: u32, off: i64) {
        let s = size as u32;
        if off >= 0 && off % (1 << s) == 0 && (off >> s) < 4096 {
            self.ls_uimm(size, opc, t, n, off as u32);
        } else {
            self.ls_unscaled(size, opc, t, n, off as i32);
        }
    }
    /// Zero-extending load of `size` (`w` destination for B/H/W).
    pub fn ldr(&mut self, size: Size, t: u32, n: u32, off: i64) {
        self.ls_off(size, 1, t, n, off);
    }
    /// Sign-extending load to 64 bits (B/H/W).
    pub fn ldrs64(&mut self, size: Size, t: u32, n: u32, off: i64) {
        self.ls_off(size, 2, t, n, off);
    }
    pub fn str(&mut self, size: Size, t: u32, n: u32, off: i64) {
        self.ls_off(size, 0, t, n, off);
    }
    pub fn ldr_reg(&mut self, size: Size, t: u32, n: u32, m: u32, scaled: bool) {
        self.ls_reg(size, 1, t, n, m, scaled);
    }
    pub fn str_reg(&mut self, size: Size, t: u32, n: u32, m: u32, scaled: bool) {
        self.ls_reg(size, 0, t, n, m, scaled);
    }

    /// `ldapr`: a load-acquire (RCpc) of `size` from `[n]`.
    pub fn ldapr(&mut self, size: Size, t: u32, n: u32) {
        self.emit(0x38bf_c000 | (size as u32) << 30 | n << 5 | t);
    }
    /// `ldapur` (LRCPC2): `ldapr` with a 9-bit signed offset.
    pub fn ldapur(&mut self, size: Size, t: u32, n: u32, off: i32) {
        debug_assert!((-256..256).contains(&off));
        self.emit(0x1940_0000 | (size as u32) << 30 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
    }
    /// `stlr`: a store-release of `size` to `[n]`.
    pub fn stlr(&mut self, size: Size, t: u32, n: u32) {
        self.emit(0x089f_fc00 | (size as u32) << 30 | n << 5 | t);
    }
    /// `stlur` (LRCPC2): `stlr` with a 9-bit signed offset.
    pub fn stlur(&mut self, size: Size, t: u32, n: u32, off: i32) {
        debug_assert!((-256..256).contains(&off));
        self.emit(0x1900_0000 | (size as u32) << 30 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
    }
    pub fn ldar(&mut self, size: Size, t: u32, n: u32) {
        self.emit(0x08df_fc00 | (size as u32) << 30 | n << 5 | t);
    }

    /// `stp`/`ldp` of two X registers with a signed offset (a multiple of 8);
    /// `idx` 0 offset, 1 post-index, 3 pre-index.
    fn pair(&mut self, load: bool, idx: u32, t1: u32, t2: u32, n: u32, off: i32) {
        debug_assert!(off % 8 == 0 && (-512..512).contains(&off));
        let base = match idx {
            1 => 0xa880_0000,
            3 => 0xa980_0000,
            _ => 0xa900_0000,
        };
        self.emit(base | (load as u32) << 22 | (((off / 8) as u32) & 0x7f) << 15 | t2 << 10 | n << 5 | t1);
    }
    pub fn stp(&mut self, t1: u32, t2: u32, n: u32, off: i32) {
        self.pair(false, 2, t1, t2, n, off);
    }
    pub fn ldp(&mut self, t1: u32, t2: u32, n: u32, off: i32) {
        self.pair(true, 2, t1, t2, n, off);
    }
    pub fn stp_pre(&mut self, t1: u32, t2: u32, n: u32, off: i32) {
        self.pair(false, 3, t1, t2, n, off);
    }
    pub fn ldp_post(&mut self, t1: u32, t2: u32, n: u32, off: i32) {
        self.pair(true, 1, t1, t2, n, off);
    }

    // --- Vector loads and stores -------------------------------------------------------

    /// `ldr q<t>, [n, #off]` (`off` a multiple of 16 below 65536).
    pub fn ldr_q(&mut self, t: u32, n: u32, off: u32) {
        debug_assert!(off % 16 == 0 && off / 16 < 4096);
        self.emit(0x3dc0_0000 | (off / 16) << 10 | n << 5 | t);
    }
    pub fn str_q(&mut self, t: u32, n: u32, off: u32) {
        debug_assert!(off % 16 == 0 && off / 16 < 4096);
        self.emit(0x3d80_0000 | (off / 16) << 10 | n << 5 | t);
    }

    // --- Atomics (LSE) ------------------------------------------------------------------

    /// `ld<op>al s, t, [n]`: `t` = old `[n]`; `[n]` = old op `s`; acquire and release.
    pub fn ldopal(&mut self, op: AtomicOp, size: Size, s: u32, t: u32, n: u32) {
        self.emit(0x38e0_0000 | (size as u32) << 30 | s << 16 | (op as u32) << 12 | n << 5 | t);
    }
    /// `swpal s, t, [n]`.
    pub fn swpal(&mut self, size: Size, s: u32, t: u32, n: u32) {
        self.emit(0x38e0_8000 | (size as u32) << 30 | s << 16 | n << 5 | t);
    }
    /// `casal s, t, [n]`: if `[n]` == s then `[n]` = t; s = old `[n]`.
    pub fn casal(&mut self, size: Size, s: u32, t: u32, n: u32) {
        self.emit(0x08e0_fc00 | (size as u32) << 30 | s << 16 | n << 5 | t);
    }
    /// `caspal s, s+1, t, t+1, [n]` (64-bit pairs; s and t even).
    pub fn caspal(&mut self, s: u32, t: u32, n: u32) {
        self.emit(0x4860_fc00 | s << 16 | n << 5 | t);
    }

    pub fn dmb_ish(&mut self) {
        self.emit(0xd503_3bbf);
    }
    pub fn dmb_ishld(&mut self) {
        self.emit(0xd503_39bf);
    }
    pub fn dmb_ishst(&mut self) {
        self.emit(0xd503_3abf);
    }

    // --- Branches -----------------------------------------------------------------------

    pub fn b(&mut self, l: Label) {
        self.fix(l, Fix::B26, 0x1400_0000);
    }
    pub fn bl(&mut self, l: Label) {
        self.fix(l, Fix::B26, 0x9400_0000);
    }
    /// `b`/`bl` by a word offset from here (code placed by the caller).
    pub fn b_words(&mut self, link: bool, words: i32) {
        self.emit(if link { 0x9400_0000 } else { 0x1400_0000 } | (words as u32 & 0x03ff_ffff));
    }
    pub fn b_cond(&mut self, c: Cond, l: Label) {
        self.fix(l, Fix::B19, 0x5400_0000 | c as u32);
    }
    pub fn cbz(&mut self, x64: bool, t: u32, l: Label) {
        self.fix(l, Fix::B19, sf(x64) | 0x3400_0000 | t);
    }
    pub fn cbnz(&mut self, x64: bool, t: u32, l: Label) {
        self.fix(l, Fix::B19, sf(x64) | 0x3500_0000 | t);
    }
    pub fn tbz(&mut self, t: u32, bit: u32, l: Label) {
        self.fix(l, Fix::B14, (bit >> 5) << 31 | 0x3600_0000 | (bit & 31) << 19 | t);
    }
    pub fn tbnz(&mut self, t: u32, bit: u32, l: Label) {
        self.fix(l, Fix::B14, (bit >> 5) << 31 | 0x3700_0000 | (bit & 31) << 19 | t);
    }
    pub fn br(&mut self, n: u32) {
        self.emit(0xd61f_0000 | n << 5);
    }
    pub fn blr(&mut self, n: u32) {
        self.emit(0xd63f_0000 | n << 5);
    }
    pub fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }
    /// `adr d, label`.
    pub fn adr(&mut self, d: u32, l: Label) {
        self.fix(l, Fix::Adr, 0x1000_0000 | d);
    }

    // --- Flags and system ---------------------------------------------------------------

    pub fn mrs_nzcv(&mut self, t: u32) {
        self.emit(0xd53b_4200 | t);
    }
    pub fn msr_nzcv(&mut self, t: u32) {
        self.emit(0xd51b_4200 | t);
    }
    /// `cfinv`: C inverted (FEAT_FlagM).
    pub fn cfinv(&mut self) {
        self.emit(0xd500_401f);
    }
    /// `axflag`: floating-point compare flags to the "external" form (FEAT_FlagM2): Z |= V,
    /// C &= !V, N = V = 0.
    pub fn axflag(&mut self) {
        self.emit(0xd500_405f);
    }
    /// `rmif n, #rot, #mask`: the bits of n rotated right by rot into NZCV where mask has ones.
    pub fn rmif(&mut self, n: u32, rot: u32, mask: u32) {
        self.emit(0xba00_0400 | (rot & 63) << 15 | n << 5 | (mask & 15));
    }
    /// `setf8 wn`: N, Z, V from the 8-bit value in n (C unchanged).
    pub fn setf8(&mut self, n: u32) {
        self.emit(0x3a00_080d | n << 5);
    }
    pub fn setf16(&mut self, n: u32) {
        self.emit(0x3a00_480d | n << 5);
    }
    pub fn nop(&mut self) {
        self.emit(0xd503_201f);
    }
    pub fn brk(&mut self, imm: u16) {
        self.emit(0xd420_0000 | (imm as u32) << 5);
    }
    pub fn mov_from_sp(&mut self, d: u32) {
        self.add_imm(true, d, SP, 0);
    }
    pub fn mov_to_sp(&mut self, n: u32) {
        self.add_imm(true, SP, n, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Assembles `src` with the system assembler; its instruction words.
    fn assemble(src: &str) -> Vec<u32> {
        let dir = std::env::temp_dir().join(format!("recomp-a64-{}-{}", std::process::id(), std::thread::current().name().unwrap_or("t").replace("::", "-")));
        std::fs::create_dir_all(&dir).unwrap();
        let (s, o) = (dir.join("t.s"), dir.join("t.o"));
        std::fs::write(&s, format!(".text\n{src}\n")).unwrap();
        let st = std::process::Command::new("clang")
            .args(["-c", "-arch", "arm64", "-march=armv8.6-a+lse+rcpc+flagm", "-x", "assembler"])
            .arg(&s)
            .arg("-o")
            .arg(&o)
            .status()
            .unwrap();
        assert!(st.success(), "assembling:\n{src}");
        let out = std::process::Command::new("otool").arg("-t").arg(&o).output().unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        let mut words = Vec::new();
        for line in text.lines().skip(2) {
            for w in line.split_whitespace().skip(1) {
                words.push(u32::from_str_radix(w, 16).unwrap());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        words
    }

    fn check(a: &Asm, src: &str) {
        let want = assemble(src);
        let lines: Vec<&str> = src.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        assert_eq!(a.code.len(), want.len(), "count");
        for (i, (g, w)) in a.code.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{}: ours {g:#010x}, assembler's {w:#010x}", lines.get(i).unwrap_or(&"?"));
        }
    }

    #[test]
    fn data_processing() {
        let mut a = Asm::new();
        let mut s = String::new();
        let mut t = |a: &mut Asm, f: &dyn Fn(&mut Asm), line: &str| {
            f(a);
            s.push_str(line);
            s.push('\n');
        };
        t(&mut a, &|a| a.add(true, 1, 2, 3), "add x1, x2, x3");
        t(&mut a, &|a| a.add_sh(false, 1, 2, 3, Shift::Lsl, 24), "add w1, w2, w3, lsl #24");
        t(&mut a, &|a| a.adds(false, 4, 5, 6), "adds w4, w5, w6");
        t(&mut a, &|a| a.subs_sh(true, 31, 7, 8, Shift::Asr, 3), "cmp x7, x8, asr #3");
        t(&mut a, &|a| a.sub(true, 9, 10, 11), "sub x9, x10, x11");
        t(&mut a, &|a| a.ands(true, 31, 1, 2), "tst x1, x2");
        t(&mut a, &|a| a.orr(false, 1, 31, 2), "mov w1, w2");
        t(&mut a, &|a| a.eor_sh(true, 3, 4, 5, Shift::Ror, 7), "eor x3, x4, x5, ror #7");
        t(&mut a, &|a| a.bic(true, 1, 2, 3), "bic x1, x2, x3");
        t(&mut a, &|a| a.orn(false, 1, 31, 3), "mvn w1, w3");
        t(&mut a, &|a| a.adc(true, 1, 2, 3), "adc x1, x2, x3");
        t(&mut a, &|a| a.adcs(false, 1, 2, 3), "adcs w1, w2, w3");
        t(&mut a, &|a| a.sbc(true, 1, 2, 3), "sbc x1, x2, x3");
        t(&mut a, &|a| a.sbcs(true, 1, 2, 3), "sbcs x1, x2, x3");
        t(&mut a, &|a| a.csel(true, 1, 2, 3, Cond::Lt), "csel x1, x2, x3, lt");
        t(&mut a, &|a| a.cset(false, 4, Cond::Hi), "cset w4, hi");
        t(&mut a, &|a| a.csetm(true, 4, Cond::Eq), "csetm x4, eq");
        t(&mut a, &|a| a.csinc(true, 1, 2, 3, Cond::Ne), "csinc x1, x2, x3, ne");
        t(&mut a, &|a| a.csneg(false, 1, 2, 3, Cond::Ge), "csneg w1, w2, w3, ge");
        t(&mut a, &|a| a.ccmp_imm(true, 2, 5, 4, Cond::Ne), "ccmp x2, #5, #4, ne");
        t(&mut a, &|a| a.ccmp(false, 2, 3, 0, Cond::Eq), "ccmp w2, w3, #0, eq");
        t(&mut a, &|a| a.lslv(true, 1, 2, 3), "lsl x1, x2, x3");
        t(&mut a, &|a| a.lsrv(false, 1, 2, 3), "lsr w1, w2, w3");
        t(&mut a, &|a| a.asrv(true, 1, 2, 3), "asr x1, x2, x3");
        t(&mut a, &|a| a.rorv(false, 1, 2, 3), "ror w1, w2, w3");
        t(&mut a, &|a| a.udiv(true, 1, 2, 3), "udiv x1, x2, x3");
        t(&mut a, &|a| a.sdiv(false, 1, 2, 3), "sdiv w1, w2, w3");
        t(&mut a, &|a| a.rbit(true, 1, 2), "rbit x1, x2");
        t(&mut a, &|a| a.rev(true, 1, 2), "rev x1, x2");
        t(&mut a, &|a| a.rev(false, 1, 2), "rev w1, w2");
        t(&mut a, &|a| a.rev16(false, 1, 2), "rev16 w1, w2");
        t(&mut a, &|a| a.clz(true, 1, 2), "clz x1, x2");
        t(&mut a, &|a| a.madd(true, 1, 2, 3, 4), "madd x1, x2, x3, x4");
        t(&mut a, &|a| a.msub(false, 1, 2, 3, 4), "msub w1, w2, w3, w4");
        t(&mut a, &|a| a.mul(true, 1, 2, 3), "mul x1, x2, x3");
        t(&mut a, &|a| a.smulh(1, 2, 3), "smulh x1, x2, x3");
        t(&mut a, &|a| a.umulh(1, 2, 3), "umulh x1, x2, x3");
        t(&mut a, &|a| a.smull(1, 2, 3), "smull x1, w2, w3");
        t(&mut a, &|a| a.umull(1, 2, 3), "umull x1, w2, w3");
        t(&mut a, &|a| a.lsl_imm(true, 1, 2, 5), "lsl x1, x2, #5");
        t(&mut a, &|a| a.lsl_imm(false, 1, 2, 24), "lsl w1, w2, #24");
        t(&mut a, &|a| a.lsr_imm(true, 1, 2, 63), "lsr x1, x2, #63");
        t(&mut a, &|a| a.asr_imm(false, 1, 2, 7), "asr w1, w2, #7");
        t(&mut a, &|a| a.ror_imm(true, 1, 2, 9), "ror x1, x2, #9");
        t(&mut a, &|a| a.ubfx(true, 1, 2, 8, 8), "ubfx x1, x2, #8, #8");
        t(&mut a, &|a| a.sbfx(false, 1, 2, 3, 5), "sbfx w1, w2, #3, #5");
        t(&mut a, &|a| a.bfi(true, 1, 2, 8, 8), "bfi x1, x2, #8, #8");
        t(&mut a, &|a| a.bfi(true, 1, 2, 0, 16), "bfxil x1, x2, #0, #16");
        t(&mut a, &|a| a.bfxil(true, 1, 2, 8, 8), "bfxil x1, x2, #8, #8");
        t(&mut a, &|a| a.uxtb(1, 2), "uxtb w1, w2");
        t(&mut a, &|a| a.uxth(1, 2), "uxth w1, w2");
        t(&mut a, &|a| a.sxtb(true, 1, 2), "sxtb x1, w2");
        t(&mut a, &|a| a.sxth(false, 1, 2), "sxth w1, w2");
        t(&mut a, &|a| a.sxtw(1, 2), "sxtw x1, w2");
        t(&mut a, &|a| a.extr(true, 1, 2, 3, 17), "extr x1, x2, x3, #17");
        t(&mut a, &|a| a.add_imm(true, 1, 31, 16), "add x1, sp, #16");
        t(&mut a, &|a| a.add_imm(true, 31, 31, 0x3000), "add sp, sp, #3, lsl #12");
        t(&mut a, &|a| a.sub_imm(false, 1, 2, 4095), "sub w1, w2, #4095");
        t(&mut a, &|a| a.subs_imm(true, 31, 2, 7), "cmp x2, #7");
        t(&mut a, &|a| a.adds_imm(false, 1, 2, 1), "adds w1, w2, #1");
        t(&mut a, &|a| a.and_imm(true, 1, 2, 0xff), "and x1, x2, #0xff");
        t(&mut a, &|a| a.and_imm(false, 1, 2, 0xffff_fff0), "and w1, w2, #0xfffffff0");
        t(&mut a, &|a| a.orr_imm(true, 1, 2, 0x5555_5555_5555_5555), "orr x1, x2, #0x5555555555555555");
        t(&mut a, &|a| a.eor_imm(true, 1, 2, 0x8000_0000_0000_0000), "eor x1, x2, #0x8000000000000000");
        t(&mut a, &|a| a.ands_imm(false, 31, 2, 0x10), "tst w2, #0x10");
        t(&mut a, &|a| a.and_imm(true, 1, 2, 0x0000_ffff_0000_ffff), "and x1, x2, #0x0000ffff0000ffff");
        t(&mut a, &|a| a.and_imm(true, 1, 2, 0xfff0_0000_0000_000f), "and x1, x2, #0xfff000000000000f");
        t(&mut a, &|a| a.movz(true, 1, 0x1234, 2), "movz x1, #0x1234, lsl #32");
        t(&mut a, &|a| a.movn(false, 1, 0, 0), "movn w1, #0");
        t(&mut a, &|a| a.movk(true, 1, 0xbeef, 3), "movk x1, #0xbeef, lsl #48");
        check(&a, &s);
    }

    #[test]
    fn memory_and_branches() {
        let mut a = Asm::new();
        let mut s = String::new();
        let mut t = |a: &mut Asm, f: &dyn Fn(&mut Asm), line: &str| {
            f(a);
            s.push_str(line);
            s.push('\n');
        };
        t(&mut a, &|a| a.ldr(Size::X, 1, 2, 8), "ldr x1, [x2, #8]");
        t(&mut a, &|a| a.ldr(Size::W, 1, 2, -4), "ldur w1, [x2, #-4]");
        t(&mut a, &|a| a.ldr(Size::B, 1, 2, 4095), "ldrb w1, [x2, #4095]");
        t(&mut a, &|a| a.ldr(Size::H, 1, 2, 3), "ldurh w1, [x2, #3]");
        t(&mut a, &|a| a.ldrs64(Size::W, 1, 2, 0), "ldrsw x1, [x2]");
        t(&mut a, &|a| a.ldrs64(Size::B, 1, 2, 1), "ldrsb x1, [x2, #1]");
        t(&mut a, &|a| a.str(Size::X, 1, 31, 16), "str x1, [sp, #16]");
        t(&mut a, &|a| a.str(Size::H, 1, 2, -2), "sturh w1, [x2, #-2]");
        t(&mut a, &|a| a.ldr_reg(Size::X, 1, 2, 3, true), "ldr x1, [x2, x3, lsl #3]");
        t(&mut a, &|a| a.ldr_reg(Size::B, 1, 2, 3, false), "ldrb w1, [x2, x3]");
        t(&mut a, &|a| a.str_reg(Size::W, 1, 2, 3, true), "str w1, [x2, x3, lsl #2]");
        t(&mut a, &|a| a.ldapr(Size::X, 1, 2), "ldapr x1, [x2]");
        t(&mut a, &|a| a.ldapr(Size::B, 1, 2), "ldaprb w1, [x2]");
        t(&mut a, &|a| a.ldapur(Size::W, 1, 2, -8), "ldapur w1, [x2, #-8]");
        t(&mut a, &|a| a.ldapur(Size::H, 1, 2, 6), "ldapurh w1, [x2, #6]");
        t(&mut a, &|a| a.stlr(Size::X, 1, 2), "stlr x1, [x2]");
        t(&mut a, &|a| a.stlr(Size::H, 1, 2), "stlrh w1, [x2]");
        t(&mut a, &|a| a.stlur(Size::X, 1, 2, 255), "stlur x1, [x2, #255]");
        t(&mut a, &|a| a.ldar(Size::W, 1, 2), "ldar w1, [x2]");
        t(&mut a, &|a| a.stp(29, 30, 31, -16), "stp x29, x30, [sp, #-16]");
        t(&mut a, &|a| a.stp_pre(29, 30, 31, -16), "stp x29, x30, [sp, #-16]!");
        t(&mut a, &|a| a.ldp_post(29, 30, 31, 16), "ldp x29, x30, [sp], #16");
        t(&mut a, &|a| a.ldp(1, 2, 3, 24), "ldp x1, x2, [x3, #24]");
        t(&mut a, &|a| a.ldr_q(1, 2, 32), "ldr q1, [x2, #32]");
        t(&mut a, &|a| a.str_q(31, 27, 160), "str q31, [x27, #160]");
        t(&mut a, &|a| a.ldopal(AtomicOp::Add, Size::X, 1, 2, 3), "ldaddal x1, x2, [x3]");
        t(&mut a, &|a| a.ldopal(AtomicOp::Clr, Size::W, 1, 2, 3), "ldclral w1, w2, [x3]");
        t(&mut a, &|a| a.ldopal(AtomicOp::Eor, Size::B, 1, 2, 3), "ldeoralb w1, w2, [x3]");
        t(&mut a, &|a| a.ldopal(AtomicOp::Set, Size::H, 1, 2, 3), "ldsetalh w1, w2, [x3]");
        t(&mut a, &|a| a.swpal(Size::X, 1, 2, 3), "swpal x1, x2, [x3]");
        t(&mut a, &|a| a.casal(Size::W, 1, 2, 3), "casal w1, w2, [x3]");
        t(&mut a, &|a| a.casal(Size::X, 1, 2, 3), "casal x1, x2, [x3]");
        t(&mut a, &|a| a.caspal(4, 6, 3), "caspal x4, x5, x6, x7, [x3]");
        t(&mut a, &|a| a.dmb_ish(), "dmb ish");
        t(&mut a, &|a| a.dmb_ishld(), "dmb ishld");
        t(&mut a, &|a| a.dmb_ishst(), "dmb ishst");
        t(&mut a, &|a| a.br(16), "br x16");
        t(&mut a, &|a| a.blr(17), "blr x17");
        t(&mut a, &|a| a.ret(), "ret");
        t(&mut a, &|a| a.mrs_nzcv(1), "mrs x1, nzcv");
        t(&mut a, &|a| a.msr_nzcv(1), "msr nzcv, x1");
        t(&mut a, &|a| a.cfinv(), "cfinv");
        t(&mut a, &|a| a.axflag(), "axflag");
        t(&mut a, &|a| a.rmif(3, 63, 2), "rmif x3, #63, #2");
        t(&mut a, &|a| a.setf8(3), "setf8 w3");
        t(&mut a, &|a| a.setf16(4), "setf16 w4");
        t(&mut a, &|a| a.nop(), "nop");
        t(&mut a, &|a| a.brk(7), "brk #7");
        check(&a, &s);
    }

    #[test]
    fn labels() {
        let mut a = Asm::new();
        let top = a.new_bound();
        let fwd = a.label();
        a.b_cond(Cond::Ne, fwd);
        a.cbz(true, 3, fwd);
        a.tbnz(4, 40, fwd);
        a.tbz(5, 2, top);
        a.b(top);
        a.bl(fwd);
        a.adr(6, fwd);
        a.bind(fwd);
        a.nop();
        a.finish().unwrap();
        check(&a, "1:\nb.ne 2f\ncbz x3, 2f\ntbnz x4, #40, 2f\ntbz w5, #2, 1b\nb 1b\nbl 2f\nadr x6, 2f\n2:\nnop");
    }

    #[test]
    fn constants() {
        for v in [0u64, 1, 0xffff, 0x10000, 0x1234_5678, 0xffff_ffff, 0xffff_ffff_ffff_fffe, 0x8_0000_0000, 0x1234_5678_9abc_def0, 0xff, 0x5555_5555_5555_5555, u64::MAX, 0xffff_0000_ffff_ffff] {
            let mut a = Asm::new();
            a.mov_imm(true, 1, v);
            let mut b = Asm::new();
            b.mov_imm(false, 2, v);
            // Run them: the emitted words decode to the constant (checked by interpretation).
            assert_eq!(interp_mov(&a.code), v, "{v:#x}");
            assert_eq!(interp_mov(&b.code), v & 0xffff_ffff, "{v:#x} (w)");
        }
    }

    /// The value a sequence of movz/movn/movk/orr-immediate leaves in its register.
    fn interp_mov(code: &[u32]) -> u64 {
        let mut x = 0u64;
        for &w in code {
            let x64 = w >> 31 == 1;
            let hw = (w >> 21) & 3;
            let imm = ((w >> 5) & 0xffff) as u64;
            let mask = if x64 { u64::MAX } else { 0xffff_ffff };
            match w & 0x7f80_0000 {
                0x5280_0000 => x = (imm << (16 * hw)) & mask,
                0x1280_0000 => x = !(imm << (16 * hw)) & mask,
                0x7280_0000 => x = ((x & !(0xffff << (16 * hw))) | imm << (16 * hw)) & mask,
                _ => {
                    // orr #imm: decode N:immr:imms.
                    let n = (w >> 22) & 1;
                    let immr = (w >> 16) & 63;
                    let imms = (w >> 10) & 63;
                    let len = 31 - ((n << 6) | (!imms & 63)).leading_zeros();
                    let size = 1u32 << len;
                    let ones = (imms & (size - 1)) + 1;
                    let mut e = if ones == 64 { u64::MAX } else { (1u64 << ones) - 1 };
                    let emask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
                    if immr > 0 {
                        e = ((e >> immr) | (e << (size - immr))) & emask;
                    }
                    let mut v = 0u64;
                    let mut i = 0;
                    while i < 64 {
                        v |= e << i;
                        i += size;
                    }
                    x = v & mask;
                }
            }
        }
        x
    }
}
