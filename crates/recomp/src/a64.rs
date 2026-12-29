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
    /// `adrp` and the `add` after it, in code that starts on a page.
    Page,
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

    /// The bound labels some `b`/`bl` cannot reach (±128 MiB) or reaches with fewer than `spare`
    /// words left.
    pub fn out_of_reach(&self, spare: i64) -> Vec<Label> {
        self.fixups
            .iter()
            .filter(|&&(at, l, f)| {
                matches!(f, Fix::B26)
                    && self.labels[l.0 as usize].is_some_and(|to| {
                        let d = to as i64 - at as i64;
                        d < spare - (1 << 25) || d >= (1 << 25) - spare
                    })
            })
            .map(|x| x.1)
            .collect()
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
                // (±4 GiB: further than any code.)
                Fix::Page => {
                    let (to, pages) = (4 * to, (to as i64 >> 10) - (at as i64 >> 10));
                    self.code[at] |= ((pages as u32 & 3) << 29) | (((pages >> 2) as u32 & 0x7_ffff) << 5);
                    self.code[at + 1] |= (to & 0xfff) << 10;
                    continue;
                }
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
    /// `str t, [n, #off]!` (pre-index, `off` in -256..256).
    pub fn str_pre(&mut self, size: Size, t: u32, n: u32, off: i32) {
        debug_assert!((-256..256).contains(&off));
        self.emit(0x3800_0c00 | (size as u32) << 30 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
    }
    /// `ldr t, [n], #off` (post-index, `off` in -256..256).
    pub fn ldr_post(&mut self, size: Size, t: u32, n: u32, off: i32) {
        debug_assert!((-256..256).contains(&off));
        self.emit(0x3840_0400 | (size as u32) << 30 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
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

    // --- Vector (Advanced SIMD and scalar floating point) --------------------------------
    //
    // `q`: 128-bit (true) or 64-bit vector. Element sizes: 0 bytes, 1 halfwords, 2 words,
    // 3 doublewords. Floating point: `dbl` false for single, true for double.

    /// A three-register form: `base | q | size | m | n | d`.
    pub fn v3(&mut self, base: u32, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.emit(base | (q as u32) << 30 | (size & 3) << 22 | m << 16 | n << 5 | d);
    }
    /// A two-register form (`size` at 22).
    pub fn v2(&mut self, base: u32, q: bool, size: u32, d: u32, n: u32) {
        self.emit(base | (q as u32) << 30 | (size & 3) << 22 | n << 5 | d);
    }
    fn fsz(dbl: bool) -> u32 {
        (dbl as u32) << 22
    }

    // Floating point, vector.
    pub fn fadd_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_d400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fsub_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ea0_d400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fmul_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_dc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fdiv_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_fc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fmax_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_f400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fmin_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ea0_f400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    /// `fmla d, n, m`: d += n * m (fused).
    pub fn fmla_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_cc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    /// `fmls d, n, m`: d -= n * m (fused).
    pub fn fmls_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ea0_cc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn faddp_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_d400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fcmeq_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_e400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fcmge_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_e400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fcmgt_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2ea0_e400 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn fsqrt_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x2ea1_f800 | Self::fsz(dbl), q, 0, d, n);
    }
    pub fn frecpe_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x0ea1_d800 | Self::fsz(dbl), q, 0, d, n);
    }
    pub fn frsqrte_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x2ea1_d800 | Self::fsz(dbl), q, 0, d, n);
    }
    /// `frecps`/`frsqrts`: a Newton-Raphson step's factor for `frecpe`/`frsqrte`.
    pub fn frecps_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_fc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn frsqrts_v(&mut self, q: bool, dbl: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ea0_fc00 | Self::fsz(dbl), q, 0, d, n, m);
    }
    pub fn frecps_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.emit(0x5e20_fc00 | (dbl as u32) << 22 | m << 16 | n << 5 | d);
    }
    pub fn frsqrts_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.emit(0x5ea0_fc00 | (dbl as u32) << 22 | m << 16 | n << 5 | d);
    }
    /// `ins d.s[0], n.s[0]`: element 0 (32 bits) copied, the others kept.
    pub fn ins_s0(&mut self, d: u32, n: u32) {
        self.emit(0x6e04_0400 | n << 5 | d);
    }
    pub fn fneg_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x2ea0_f800 | Self::fsz(dbl), q, 0, d, n);
    }
    pub fn fabs_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x0ea0_f800 | Self::fsz(dbl), q, 0, d, n);
    }
    /// `fcvtzs`: to signed integers, truncating (saturating, NaN to 0).
    pub fn fcvtzs_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x0ea1_b800 | Self::fsz(dbl), q, 0, d, n);
    }
    /// `fcvtns`: to signed integers, to nearest (ties to even).
    pub fn fcvtns_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x0e21_a800 | Self::fsz(dbl), q, 0, d, n);
    }
    pub fn scvtf_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x0e21_d800 | Self::fsz(dbl), q, 0, d, n);
    }
    pub fn ucvtf_v(&mut self, q: bool, dbl: bool, d: u32, n: u32) {
        self.v2(0x2e21_d800 | Self::fsz(dbl), q, 0, d, n);
    }
    /// `frint<mode>`: 0 nearest even (n), 1 down (m), 2 up (p), 3 zero (z), 4 current (x,
    /// signalling inexact), 5 current (i).
    pub fn frint_v(&mut self, q: bool, dbl: bool, mode: u32, d: u32, n: u32) {
        let base = [0x0e21_8800, 0x0e21_9800, 0x0ea1_8800, 0x0ea1_9800, 0x2e21_9800, 0x2ea1_9800][mode as usize];
        self.v2(base | Self::fsz(dbl), q, 0, d, n);
    }
    /// `fcvtn` (to the low half; `q`: `fcvtn2`, the high half): doubles to singles.
    pub fn fcvtn(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x0e61_6800, q, 0, d, n);
    }
    /// `fcvtl` (`q`: `fcvtl2`): singles to doubles.
    pub fn fcvtl(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x0e61_7800, q, 0, d, n);
    }

    // Integer, vector.
    pub fn add_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_8400, q, size, d, n, m);
    }
    pub fn sub_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_8400, q, size, d, n, m);
    }
    pub fn mul_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_9c00, q, size, d, n, m);
    }
    pub fn cmeq_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_8c00, q, size, d, n, m);
    }
    pub fn cmgt_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_3400, q, size, d, n, m);
    }
    pub fn cmhi_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_3400, q, size, d, n, m);
    }
    pub fn smax_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_6400, q, size, d, n, m);
    }
    pub fn smin_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_6c00, q, size, d, n, m);
    }
    pub fn umax_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_6400, q, size, d, n, m);
    }
    pub fn umin_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_6c00, q, size, d, n, m);
    }
    pub fn sqadd_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_0c00, q, size, d, n, m);
    }
    pub fn uqadd_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_0c00, q, size, d, n, m);
    }
    pub fn sqsub_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_2c00, q, size, d, n, m);
    }
    pub fn uqsub_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_2c00, q, size, d, n, m);
    }
    /// `crc32c{b,h,w,x}` (`size` 0-3): d = CRC-32C of n (the running value) and m's low
    /// 8 << size bits; x86's `crc32` polynomial.
    pub fn crc32c(&mut self, size: u32, d: u32, n: u32, m: u32) {
        let sf = if size == 3 { 1u32 << 31 } else { 0 };
        self.emit(sf | 0x1ac0_5000 | size << 10 | m << 16 | n << 5 | d);
    }
    /// `urhadd`: (n + m + 1) >> 1 per unsigned element, without overflow (x86 `pavgb`/`pavgw`).
    pub fn urhadd_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_1400, q, size, d, n, m);
    }
    /// `sshl`/`ushl`: shift each element by the signed count in m's element (negative: right).
    pub fn sshl_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_4400, q, size, d, n, m);
    }
    pub fn ushl_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_4400, q, size, d, n, m);
    }
    pub fn addp_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_bc00, q, size, d, n, m);
    }
    /// `umull`/`smull` (`q`: the `2` forms, from the high halves): widening multiplies;
    /// `size` the source's element size.
    pub fn umull_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_c000, q, size, d, n, m);
    }
    pub fn smull_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_c000, q, size, d, n, m);
    }
    /// `sqrdmulh`: the high half of 2*n*m, rounded, saturating.
    pub fn sqrdmulh_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_b400, q, size, d, n, m);
    }
    /// `uabd`: |n - m| unsigned.
    pub fn uabd_v(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_7400, q, size, d, n, m);
    }
    /// `uaddlp`: adjacent pairs added, widened (`size` the source's).
    pub fn uaddlp(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x2e20_2800, q, size, d, n);
    }
    /// `fcvtn` to halves (to the low half, the rest zeroed; `q`: `fcvtn2`, the high half):
    /// singles to half precision, rounded as FPCR says.
    pub fn fcvtn_h(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x0e21_6800, q, 0, d, n);
    }
    /// `fcvtl` from halves (`q`: `fcvtl2`): half precision to single.
    pub fn fcvtl_h(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x0e21_7800, q, 0, d, n);
    }
    pub fn and_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e20_1c00, q, 0, d, n, m);
    }
    pub fn bic_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0e60_1c00, q, 0, d, n, m);
    }
    pub fn orr_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ea0_1c00, q, 0, d, n, m);
    }
    pub fn orn_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x0ee0_1c00, q, 0, d, n, m);
    }
    /// `aese d, n`: d = SubBytes(ShiftRows(d ^ n)); `aesd` the inverse steps.
    pub fn aese(&mut self, d: u32, n: u32) {
        self.emit(0x4e28_4800 | n << 5 | d);
    }
    pub fn aesd(&mut self, d: u32, n: u32) {
        self.emit(0x4e28_5800 | n << 5 | d);
    }
    /// `aesmc d, n`: MixColumns; `aesimc` its inverse.
    pub fn aesmc(&mut self, d: u32, n: u32) {
        self.emit(0x4e28_6800 | n << 5 | d);
    }
    pub fn aesimc(&mut self, d: u32, n: u32) {
        self.emit(0x4e28_7800 | n << 5 | d);
    }
    /// `sha1c/sha1p/sha1m d, n, m.4s` (`f` 0, 1, 2): four rounds with the choice, parity or
    /// majority function; d = {a, b, c, d}, the lowest lane first, n = e, m = the rounds' words
    /// with their constant added.
    pub fn sha1_rounds(&mut self, f: u32, d: u32, n: u32, m: u32) {
        self.emit(0x5e00_0000 | f << 12 | m << 16 | n << 5 | d);
    }
    pub fn eor_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e20_1c00, q, 0, d, n, m);
    }
    /// `bsl d, n, m`: d = (d & n) | (!d & m) (d the mask).
    pub fn bsl_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2e60_1c00, q, 0, d, n, m);
    }
    /// `bit d, n, m`: d = (n & m) | (d & !m) (insert n where m).
    pub fn bit_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2ea0_1c00, q, 0, d, n, m);
    }
    /// `bif d, n, m`: d = (d & m) | (n & !m) (insert n where not m).
    pub fn bif_v(&mut self, q: bool, d: u32, n: u32, m: u32) {
        self.v3(0x2ee0_1c00, q, 0, d, n, m);
    }
    /// `mov d.16b, n.16b`.
    pub fn mov_v(&mut self, d: u32, n: u32) {
        self.orr_v(true, d, n, n);
    }
    pub fn not_v(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x2e20_5800, q, 0, d, n);
    }
    pub fn cnt_v(&mut self, q: bool, d: u32, n: u32) {
        self.v2(0x0e20_5800, q, 0, d, n);
    }
    pub fn abs_v(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e20_b800, q, size, d, n);
    }
    pub fn neg_v(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x2e20_b800, q, size, d, n);
    }
    /// `cmlt d, n, #0`: all ones where negative.
    pub fn cmlt0_v(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e20_a800, q, size, d, n);
    }
    /// `cmeq d, n, #0`.
    pub fn cmeq0_v(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e20_9800, q, size, d, n);
    }
    /// `addv`: the sum of all elements (bytes, halfwords, words) into element 0.
    pub fn addv(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e31_b800, q, size, d, n);
    }
    pub fn umaxv(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x2e30_a800, q, size, d, n);
    }
    /// `xtn` (`q`: `xtn2`): narrow each element to half, keeping the low bits. For the
    /// narrowing forms `size` is the source's element size.
    pub fn xtn(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e21_2800, q, size - 1, d, n);
    }
    pub fn sqxtn(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e21_4800, q, size - 1, d, n);
    }
    pub fn uqxtn(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x2e21_4800, q, size - 1, d, n);
    }
    /// `sqxtun`: signed to unsigned, saturating, narrowed.
    pub fn sqxtun(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x2e21_2800, q, size - 1, d, n);
    }
    pub fn rev64_v(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.v2(0x0e20_0800, q, size, d, n);
    }

    /// Shifts by an immediate: `immh:immb` from the element size and amount.
    fn vshift(&mut self, base: u32, q: bool, size: u32, d: u32, n: u32, immhb: u32) {
        let _ = size;
        self.emit(base | (q as u32) << 30 | (immhb & 0x7f) << 16 | n << 5 | d);
    }
    pub fn shl_v(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x0f00_5400, q, size, d, n, esize + sh);
    }
    pub fn ushr_v(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x2f00_0400, q, size, d, n, 2 * esize - sh);
    }
    pub fn sshr_v(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x0f00_0400, q, size, d, n, 2 * esize - sh);
    }
    /// `ushll`/`sshll` (`q`: the `2` forms, from the high half): widen with a left shift.
    pub fn ushll(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x2f00_a400, q, size, d, n, esize + sh);
    }
    pub fn sshll(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x0f00_a400, q, size, d, n, esize + sh);
    }
    /// `shrn` (`q`: `shrn2`): shift right and narrow.
    pub fn shrn(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << (size - 1);
        self.vshift(0x0f00_8400, q, size, d, n, 2 * esize - sh);
    }
    /// `sri d, n, #sh`: shift right and insert (the destination's top bits kept).
    pub fn sri_v(&mut self, q: bool, size: u32, d: u32, n: u32, sh: u32) {
        let esize = 8u32 << size;
        self.vshift(0x2f00_4400, q, size, d, n, 2 * esize - sh);
    }

    /// Permutes: `uzp1`, `trn1`, `zip1`, `uzp2`, `trn2`, `zip2` by `op` 1, 2, 3, 5, 6, 7.
    pub fn perm(&mut self, op: u32, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.v3(0x0e00_0800 | op << 12, q, size, d, n, m);
    }
    pub fn zip1(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(3, q, size, d, n, m);
    }
    pub fn zip2(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(7, q, size, d, n, m);
    }
    pub fn uzp1(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(1, q, size, d, n, m);
    }
    pub fn uzp2(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(5, q, size, d, n, m);
    }
    pub fn trn1(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(2, q, size, d, n, m);
    }
    pub fn trn2(&mut self, q: bool, size: u32, d: u32, n: u32, m: u32) {
        self.perm(6, q, size, d, n, m);
    }
    /// `tbl d, {n..n+regs-1}, m`: bytes by index; out-of-range indices give 0.
    pub fn tbl(&mut self, q: bool, regs: u32, d: u32, n: u32, m: u32) {
        self.emit(0x0e00_0000 | (q as u32) << 30 | m << 16 | (regs - 1) << 13 | n << 5 | d);
    }
    /// `ext d, n, m, #bytes`: bytes from the concatenation m:n starting at `bytes`.
    pub fn ext(&mut self, q: bool, d: u32, n: u32, m: u32, bytes: u32) {
        self.emit(0x2e00_0000 | (q as u32) << 30 | m << 16 | (bytes & 15) << 11 | n << 5 | d);
    }
    fn imm5(size: u32, index: u32) -> u32 {
        ((index << 1) | 1) << size
    }
    /// `dup d.<T>, n.<Ts>[index]`.
    pub fn dup_elem(&mut self, q: bool, size: u32, d: u32, n: u32, index: u32) {
        self.emit(0x0e00_0400 | (q as u32) << 30 | Self::imm5(size, index) << 16 | n << 5 | d);
    }
    /// `dup d.<T>, wn/xn`.
    pub fn dup_gen(&mut self, q: bool, size: u32, d: u32, n: u32) {
        self.emit(0x0e00_0c00 | (q as u32) << 30 | Self::imm5(size, 0) << 16 | n << 5 | d);
    }
    /// `ins d.<Ts>[di], n.<Ts>[si]` (`mov` element).
    pub fn ins_elem(&mut self, size: u32, d: u32, di: u32, n: u32, si: u32) {
        self.emit(0x6e00_0400 | Self::imm5(size, di) << 16 | (si << size) << 11 | n << 5 | d);
    }
    /// `ins d.<Ts>[di], wn/xn`.
    pub fn ins_gen(&mut self, size: u32, d: u32, di: u32, n: u32) {
        self.emit(0x4e00_1c00 | Self::imm5(size, di) << 16 | n << 5 | d);
    }
    /// `umov wd/xd, n.<Ts>[i]` (zero-extended).
    pub fn umov(&mut self, size: u32, d: u32, n: u32, i: u32) {
        self.emit(0x0e00_3c00 | ((size == 3) as u32) << 30 | Self::imm5(size, i) << 16 | n << 5 | d);
    }
    /// `smov xd, n.<Ts>[i]` (sign-extended to 64 bits; bytes, halfwords, words).
    pub fn smov(&mut self, size: u32, d: u32, n: u32, i: u32) {
        self.emit(0x4e00_2c00 | Self::imm5(size, i) << 16 | n << 5 | d);
    }
    /// `pmull d.1q, n.1d, m.1d`: carry-less multiply of the low halves.
    pub fn pmull_1q(&mut self, d: u32, n: u32, m: u32) {
        self.emit(0x0ee0_e000 | m << 16 | n << 5 | d);
    }
    /// `movi d.2d, #0`.
    pub fn zero_v(&mut self, d: u32) {
        self.emit(0x6f00_e400 | d);
    }
    /// `movi d.2d, #-1` (all ones).
    pub fn ones_v(&mut self, d: u32) {
        self.emit(0x6f07_e7e0 | d);
    }
    /// `fmov s/d<d>, w/x<n>` (the rest of the vector cleared).
    pub fn fmov_to_v(&mut self, x64: bool, d: u32, n: u32) {
        self.emit(if x64 { 0x9e67_0000 } else { 0x1e27_0000 } | n << 5 | d);
    }
    /// `fmov w/x<d>, s/d<n>`.
    pub fn fmov_from_v(&mut self, x64: bool, d: u32, n: u32) {
        self.emit(if x64 { 0x9e66_0000 } else { 0x1e26_0000 } | n << 5 | d);
    }

    // Floating point, scalar (`dbl` double).
    fn fs3(&mut self, base: u32, dbl: bool, d: u32, n: u32, m: u32) {
        self.emit(base | Self::fsz(dbl) | m << 16 | n << 5 | d);
    }
    pub fn fadd_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_2800, dbl, d, n, m);
    }
    pub fn fsub_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_3800, dbl, d, n, m);
    }
    pub fn fmul_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_0800, dbl, d, n, m);
    }
    pub fn fdiv_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_1800, dbl, d, n, m);
    }
    pub fn fmax_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_4800, dbl, d, n, m);
    }
    pub fn fmin_s(&mut self, dbl: bool, d: u32, n: u32, m: u32) {
        self.fs3(0x1e20_5800, dbl, d, n, m);
    }
    /// `fcmp n, m`.
    pub fn fcmp_s(&mut self, dbl: bool, n: u32, m: u32) {
        self.fs3(0x1e20_2000, dbl, 0, n, m);
    }
    fn fs1(&mut self, base: u32, dbl: bool, d: u32, n: u32) {
        self.emit(base | Self::fsz(dbl) | n << 5 | d);
    }
    pub fn fsqrt_s(&mut self, dbl: bool, d: u32, n: u32) {
        self.fs1(0x1e21_c000, dbl, d, n);
    }
    pub fn fmov_s(&mut self, dbl: bool, d: u32, n: u32) {
        self.fs1(0x1e20_4000, dbl, d, n);
    }
    pub fn fneg_s(&mut self, dbl: bool, d: u32, n: u32) {
        self.fs1(0x1e21_4000, dbl, d, n);
    }
    pub fn frint_s(&mut self, dbl: bool, mode: u32, d: u32, n: u32) {
        let base = [0x1e24_4000, 0x1e25_4000, 0x1e24_c000, 0x1e25_c000, 0x1e27_4000, 0x1e27_c000][mode as usize];
        self.fs1(base, dbl, d, n);
    }
    /// `frecpe`/`frsqrte` on one element (scalar form).
    pub fn frecpe_s(&mut self, dbl: bool, d: u32, n: u32) {
        self.fs1(0x5ea1_d800, dbl, d, n);
    }
    pub fn frsqrte_s(&mut self, dbl: bool, d: u32, n: u32) {
        self.fs1(0x7ea1_d800, dbl, d, n);
    }
    /// `fcvt`: single to double (`to_dbl`) or double to single.
    pub fn fcvt_s(&mut self, to_dbl: bool, d: u32, n: u32) {
        self.emit(if to_dbl { 0x1e22_c000 } else { 0x1e62_4000 } | n << 5 | d);
    }
    /// `fmadd d, n, m, a`: n * m + a; `fmsub`: a - n * m; `fnmadd`: -(n * m) - a; `fnmsub`:
    /// n * m - a.
    pub fn fmadd_s(&mut self, dbl: bool, d: u32, n: u32, m: u32, a: u32) {
        self.emit(0x1f00_0000 | Self::fsz(dbl) | m << 16 | a << 10 | n << 5 | d);
    }
    pub fn fmsub_s(&mut self, dbl: bool, d: u32, n: u32, m: u32, a: u32) {
        self.emit(0x1f00_8000 | Self::fsz(dbl) | m << 16 | a << 10 | n << 5 | d);
    }
    pub fn fnmadd_s(&mut self, dbl: bool, d: u32, n: u32, m: u32, a: u32) {
        self.emit(0x1f20_0000 | Self::fsz(dbl) | m << 16 | a << 10 | n << 5 | d);
    }
    pub fn fnmsub_s(&mut self, dbl: bool, d: u32, n: u32, m: u32, a: u32) {
        self.emit(0x1f20_8000 | Self::fsz(dbl) | m << 16 | a << 10 | n << 5 | d);
    }
    /// `scvtf s/d<d>, w/x<n>`.
    pub fn scvtf_s(&mut self, dbl: bool, x64: bool, d: u32, n: u32) {
        self.emit(0x1e22_0000 | sf(x64) | Self::fsz(dbl) | n << 5 | d);
    }
    /// `fcvtzs w/x<d>, s/d<n>` (truncating).
    pub fn fcvtzs_s(&mut self, dbl: bool, x64: bool, d: u32, n: u32) {
        self.emit(0x1e38_0000 | sf(x64) | Self::fsz(dbl) | n << 5 | d);
    }
    /// `fcvtns w/x<d>, s/d<n>` (to nearest, ties to even).
    pub fn fcvtns_s(&mut self, dbl: bool, x64: bool, d: u32, n: u32) {
        self.emit(0x1e20_0000 | sf(x64) | Self::fsz(dbl) | n << 5 | d);
    }

    // Vector loads and stores of other sizes.
    /// `ldr` of a single register's low `bytes` (4, 8 or 16; the rest cleared) from
    /// `[n, #off]`.
    pub fn ldr_v(&mut self, bytes: u32, t: u32, n: u32, off: i64) {
        self.ls_v(true, bytes, t, n, off);
    }
    pub fn str_v(&mut self, bytes: u32, t: u32, n: u32, off: i64) {
        self.ls_v(false, bytes, t, n, off);
    }
    fn ls_v(&mut self, load: bool, bytes: u32, t: u32, n: u32, off: i64) {
        // size:opc: B 00:x1, H 01:x1, S 10:x1, D 11:x1, Q 00:1x.
        let (size, opc_hi) = match bytes {
            1 => (0, 0),
            2 => (1, 0),
            4 => (2, 0),
            8 => (3, 0),
            _ => (0, 1),
        };
        let opc = opc_hi << 1 | load as u32;
        let scale = bytes.trailing_zeros();
        if off >= 0 && off % bytes as i64 == 0 && (off >> scale) < 4096 {
            self.emit(0x3d00_0000 | size << 30 | opc << 22 | ((off >> scale) as u32) << 10 | n << 5 | t);
        } else {
            debug_assert!((-256..256).contains(&off));
            self.emit(0x3c00_0000 | size << 30 | opc << 22 | ((off as u32) & 0x1ff) << 12 | n << 5 | t);
        }
    }
    /// `ld1r {t.<T>}, [n]`: one element loaded into every lane.
    pub fn ld1r(&mut self, q: bool, size: u32, t: u32, n: u32) {
        self.emit(0x0d40_c000 | (q as u32) << 30 | size << 10 | n << 5 | t);
    }
    /// `ld1 {t.<T>}[i], [n]`: one element into lane i, the others kept.
    pub fn ld1_lane(&mut self, size: u32, t: u32, i: u32, n: u32) {
        let (q, s, sz, op) = Self::lane_fields(size, i);
        self.emit(0x0d40_0000 | q << 30 | op << 13 | s << 12 | sz << 10 | n << 5 | t);
    }
    /// `st1 {t.<T>}[i], [n]`.
    pub fn st1_lane(&mut self, size: u32, t: u32, i: u32, n: u32) {
        let (q, s, sz, op) = Self::lane_fields(size, i);
        self.emit(0x0d00_0000 | q << 30 | op << 13 | s << 12 | sz << 10 | n << 5 | t);
    }
    fn lane_fields(size: u32, i: u32) -> (u32, u32, u32, u32) {
        // Q:S:size spell the lane: bytes Q:S:size = index; halfwords Q:S:size<1>; words Q:S;
        // doublewords Q.
        match size {
            0 => (i >> 3, (i >> 2) & 1, i & 3, 0),
            1 => (i >> 2, (i >> 1) & 1, (i & 1) << 1, 2),
            2 => (i >> 1, i & 1, 0, 4),
            _ => (i, 0, 1, 4),
        }
    }
    /// `ldr q<t>, label`: a literal (16 bytes) placed by the caller.
    pub fn ldr_q_lit(&mut self, t: u32, l: Label) {
        self.fix(l, Fix::B19, 0x9c00_0000 | t);
    }

    pub fn mrs_fpcr(&mut self, t: u32) {
        self.emit(0xd53b_4400 | t);
    }
    pub fn msr_fpcr(&mut self, t: u32) {
        self.emit(0xd51b_4400 | t);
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
    /// `adr d, #bytes` (from this instruction, within 1 MiB).
    pub fn adr_off(&mut self, d: u32, bytes: i64) {
        debug_assert!((-(1 << 20)..1 << 20).contains(&bytes));
        let b = bytes as u32;
        self.emit(0x1000_0000 | (b & 3) << 29 | ((b >> 2) & 0x7_ffff) << 5 | d);
    }
    /// `adrp d, #pages` (4 KiB pages from this instruction's page, within 4 GiB).
    pub fn adrp(&mut self, d: u32, pages: i64) {
        debug_assert!((-(1 << 20)..1 << 20).contains(&pages));
        let p = pages as u32;
        self.emit(0x9000_0000 | (p & 3) << 29 | ((p >> 2) & 0x7_ffff) << 5 | d);
    }
    /// Where `l` is bound (a word offset), if it is.
    pub fn label_pos(&self, l: Label) -> Option<u32> {
        self.labels[l.0 as usize]
    }
    /// `adr d, label`.
    pub fn adr(&mut self, d: u32, l: Label) {
        self.fix(l, Fix::Adr, 0x1000_0000 | d);
    }

    /// `d` = the address of `l`, however far (`adrp`, `add`): the code starts on a page.
    pub fn adr_far(&mut self, d: u32, l: Label) {
        self.fix(l, Fix::Page, 0x9000_0000 | d);
        self.emit(0x9100_0000 | d << 5 | d);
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
    #[cfg_attr(not(target_os = "macos"), ignore = "needs Apple's clang and otool: runs on macOS (CI's macOS job)")]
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
    #[cfg_attr(not(target_os = "macos"), ignore = "needs Apple's clang and otool: runs on macOS (CI's macOS job)")]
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
        t(&mut a, &|a| a.str_pre(Size::X, 16, 4, -8), "str x16, [x4, #-8]!");
        t(&mut a, &|a| a.ldr_post(Size::X, 16, 4, 8), "ldr x16, [x4], #8");
        t(&mut a, &|a| a.adr_off(1, -12), "adr x1, #-12");
        t(&mut a, &|a| a.adr_off(1, 0x7ffff), "adr x1, #0x7ffff");
        t(&mut a, &|a| a.adrp(2, 3), "adrp x2, #0x3000");
        t(&mut a, &|a| a.adrp(2, -0x10001), "adrp x2, #-0x10001000");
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
    #[cfg_attr(not(target_os = "macos"), ignore = "needs Apple's clang and otool: runs on macOS (CI's macOS job)")]
    fn vector() {
        let mut a = Asm::new();
        let mut s = String::new();
        let mut t = |a: &mut Asm, f: &dyn Fn(&mut Asm), line: &str| {
            f(a);
            s.push_str(line);
            s.push('\n');
        };
        t(&mut a, &|a| a.fadd_v(true, false, 1, 2, 3), "fadd v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fadd_v(true, true, 1, 2, 3), "fadd v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.fsub_v(true, false, 1, 2, 3), "fsub v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fmul_v(false, false, 1, 2, 3), "fmul v1.2s, v2.2s, v3.2s");
        t(&mut a, &|a| a.fdiv_v(true, true, 1, 2, 3), "fdiv v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.fmax_v(true, false, 1, 2, 3), "fmax v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fmin_v(true, false, 1, 2, 3), "fmin v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fmla_v(true, false, 1, 2, 3), "fmla v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fmls_v(true, true, 1, 2, 3), "fmls v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.faddp_v(true, false, 1, 2, 3), "faddp v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fcmeq_v(true, false, 1, 2, 3), "fcmeq v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fcmge_v(true, false, 1, 2, 3), "fcmge v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.fcmgt_v(true, true, 1, 2, 3), "fcmgt v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.fsqrt_v(true, false, 1, 2), "fsqrt v1.4s, v2.4s");
        t(&mut a, &|a| a.frecpe_v(true, false, 1, 2), "frecpe v1.4s, v2.4s");
        t(&mut a, &|a| a.frsqrte_v(true, false, 1, 2), "frsqrte v1.4s, v2.4s");
        t(&mut a, &|a| a.fneg_v(true, false, 1, 2), "fneg v1.4s, v2.4s");
        t(&mut a, &|a| a.fabs_v(true, true, 1, 2), "fabs v1.2d, v2.2d");
        t(&mut a, &|a| a.fcvtzs_v(true, false, 1, 2), "fcvtzs v1.4s, v2.4s");
        t(&mut a, &|a| a.fcvtns_v(true, false, 1, 2), "fcvtns v1.4s, v2.4s");
        t(&mut a, &|a| a.scvtf_v(true, false, 1, 2), "scvtf v1.4s, v2.4s");
        t(&mut a, &|a| a.ucvtf_v(true, true, 1, 2), "ucvtf v1.2d, v2.2d");
        t(&mut a, &|a| a.frint_v(true, false, 0, 1, 2), "frintn v1.4s, v2.4s");
        t(&mut a, &|a| a.frint_v(true, false, 1, 1, 2), "frintm v1.4s, v2.4s");
        t(&mut a, &|a| a.frint_v(true, false, 2, 1, 2), "frintp v1.4s, v2.4s");
        t(&mut a, &|a| a.frint_v(true, true, 3, 1, 2), "frintz v1.2d, v2.2d");
        t(&mut a, &|a| a.frint_v(true, false, 4, 1, 2), "frintx v1.4s, v2.4s");
        t(&mut a, &|a| a.frint_v(true, false, 5, 1, 2), "frinti v1.4s, v2.4s");
        t(&mut a, &|a| a.fcvtn(false, 1, 2), "fcvtn v1.2s, v2.2d");
        t(&mut a, &|a| a.fcvtn(true, 1, 2), "fcvtn2 v1.4s, v2.2d");
        t(&mut a, &|a| a.fcvtl(false, 1, 2), "fcvtl v1.2d, v2.2s");
        t(&mut a, &|a| a.fcvtl(true, 1, 2), "fcvtl2 v1.2d, v2.4s");
        t(&mut a, &|a| a.add_v(true, 2, 1, 2, 3), "add v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.add_v(true, 3, 1, 2, 3), "add v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.sub_v(true, 1, 1, 2, 3), "sub v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.mul_v(true, 2, 1, 2, 3), "mul v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.cmeq_v(true, 0, 1, 2, 3), "cmeq v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.cmgt_v(true, 3, 1, 2, 3), "cmgt v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.cmhi_v(true, 2, 1, 2, 3), "cmhi v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.smax_v(true, 2, 1, 2, 3), "smax v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.smin_v(true, 1, 1, 2, 3), "smin v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.umax_v(true, 0, 1, 2, 3), "umax v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.umin_v(true, 2, 1, 2, 3), "umin v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.sqadd_v(true, 1, 1, 2, 3), "sqadd v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.uqadd_v(true, 1, 1, 2, 3), "uqadd v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.sqsub_v(true, 0, 1, 2, 3), "sqsub v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.uqsub_v(true, 1, 1, 2, 3), "uqsub v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.sshl_v(true, 2, 1, 2, 3), "sshl v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.ushl_v(true, 3, 1, 2, 3), "ushl v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.addp_v(true, 2, 1, 2, 3), "addp v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.and_v(true, 1, 2, 3), "and v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.bic_v(true, 1, 2, 3), "bic v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.orr_v(true, 1, 2, 3), "orr v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.orn_v(true, 1, 2, 3), "orn v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.eor_v(true, 1, 2, 3), "eor v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.bsl_v(true, 1, 2, 3), "bsl v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.bit_v(true, 1, 2, 3), "bit v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.bif_v(true, 1, 2, 3), "bif v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.mov_v(1, 2), "mov v1.16b, v2.16b");
        t(&mut a, &|a| a.not_v(true, 1, 2), "mvn v1.16b, v2.16b");
        t(&mut a, &|a| a.cnt_v(false, 1, 2), "cnt v1.8b, v2.8b");
        t(&mut a, &|a| a.abs_v(true, 2, 1, 2), "abs v1.4s, v2.4s");
        t(&mut a, &|a| a.neg_v(true, 3, 1, 2), "neg v1.2d, v2.2d");
        t(&mut a, &|a| a.cmlt0_v(true, 2, 1, 2), "cmlt v1.4s, v2.4s, #0");
        t(&mut a, &|a| a.cmeq0_v(true, 0, 1, 2), "cmeq v1.16b, v2.16b, #0");
        t(&mut a, &|a| a.addv(false, 0, 1, 2), "addv b1, v2.8b");
        t(&mut a, &|a| a.addv(true, 1, 1, 2), "addv h1, v2.8h");
        t(&mut a, &|a| a.umaxv(true, 0, 1, 2), "umaxv b1, v2.16b");
        t(&mut a, &|a| a.xtn(false, 1, 1, 2), "xtn v1.8b, v2.8h");
        t(&mut a, &|a| a.xtn(true, 2, 1, 2), "xtn2 v1.8h, v2.4s");
        t(&mut a, &|a| a.sqxtn(false, 2, 1, 2), "sqxtn v1.4h, v2.4s");
        t(&mut a, &|a| a.uqxtn(true, 1, 1, 2), "uqxtn2 v1.16b, v2.8h");
        t(&mut a, &|a| a.sqxtun(false, 1, 1, 2), "sqxtun v1.8b, v2.8h");
        t(&mut a, &|a| a.rev64_v(true, 2, 1, 2), "rev64 v1.4s, v2.4s");
        t(&mut a, &|a| a.shl_v(true, 2, 1, 2, 5), "shl v1.4s, v2.4s, #5");
        t(&mut a, &|a| a.shl_v(true, 3, 1, 2, 63), "shl v1.2d, v2.2d, #63");
        t(&mut a, &|a| a.ushr_v(true, 1, 1, 2, 3), "ushr v1.8h, v2.8h, #3");
        t(&mut a, &|a| a.ushr_v(true, 3, 1, 2, 64), "ushr v1.2d, v2.2d, #64");
        t(&mut a, &|a| a.sshr_v(true, 2, 1, 2, 31), "sshr v1.4s, v2.4s, #31");
        t(&mut a, &|a| a.ushll(false, 0, 1, 2, 0), "ushll v1.8h, v2.8b, #0");
        t(&mut a, &|a| a.ushll(true, 1, 1, 2, 0), "ushll2 v1.4s, v2.8h, #0");
        t(&mut a, &|a| a.sshll(false, 2, 1, 2, 0), "sshll v1.2d, v2.2s, #0");
        t(&mut a, &|a| a.shrn(false, 1, 1, 2, 8), "shrn v1.8b, v2.8h, #8");
        t(&mut a, &|a| a.sri_v(true, 2, 1, 2, 4), "sri v1.4s, v2.4s, #4");
        t(&mut a, &|a| a.zip1(true, 2, 1, 2, 3), "zip1 v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.zip2(true, 3, 1, 2, 3), "zip2 v1.2d, v2.2d, v3.2d");
        t(&mut a, &|a| a.uzp1(true, 2, 1, 2, 3), "uzp1 v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.uzp2(true, 1, 1, 2, 3), "uzp2 v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.trn1(true, 2, 1, 2, 3), "trn1 v1.4s, v2.4s, v3.4s");
        t(&mut a, &|a| a.trn2(true, 0, 1, 2, 3), "trn2 v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.tbl(true, 1, 1, 2, 3), "tbl v1.16b, {v2.16b}, v3.16b");
        t(&mut a, &|a| a.aese(1, 2), "aese v1.16b, v2.16b");
        t(&mut a, &|a| a.aesd(1, 2), "aesd v1.16b, v2.16b");
        t(&mut a, &|a| a.aesmc(1, 2), "aesmc v1.16b, v2.16b");
        t(&mut a, &|a| a.aesimc(1, 2), "aesimc v1.16b, v2.16b");
        t(&mut a, &|a| a.tbl(true, 2, 1, 30, 3), "tbl v1.16b, {v30.16b, v31.16b}, v3.16b");
        t(&mut a, &|a| a.ext(true, 1, 2, 3, 4), "ext v1.16b, v2.16b, v3.16b, #4");
        t(&mut a, &|a| a.dup_elem(true, 2, 1, 2, 3), "dup v1.4s, v2.s[3]");
        t(&mut a, &|a| a.dup_elem(true, 3, 1, 2, 1), "dup v1.2d, v2.d[1]");
        t(&mut a, &|a| a.dup_elem(true, 0, 1, 2, 15), "dup v1.16b, v2.b[15]");
        t(&mut a, &|a| a.dup_gen(true, 2, 1, 2), "dup v1.4s, w2");
        t(&mut a, &|a| a.dup_gen(true, 3, 1, 2), "dup v1.2d, x2");
        t(&mut a, &|a| a.ins_elem(2, 1, 2, 3, 1), "mov v1.s[2], v3.s[1]");
        t(&mut a, &|a| a.ins_elem(3, 1, 1, 3, 0), "mov v1.d[1], v3.d[0]");
        t(&mut a, &|a| a.ins_elem(0, 1, 7, 3, 12), "mov v1.b[7], v3.b[12]");
        t(&mut a, &|a| a.ins_gen(2, 1, 3, 4), "mov v1.s[3], w4");
        t(&mut a, &|a| a.ins_gen(3, 1, 1, 4), "mov v1.d[1], x4");
        t(&mut a, &|a| a.umov(2, 1, 2, 3), "mov w1, v2.s[3]");
        t(&mut a, &|a| a.umov(3, 1, 2, 1), "mov x1, v2.d[1]");
        t(&mut a, &|a| a.umov(0, 1, 2, 9), "umov w1, v2.b[9]");
        t(&mut a, &|a| a.smov(2, 1, 2, 1), "smov x1, v2.s[1]");
        t(&mut a, &|a| a.zero_v(5), "movi v5.2d, #0");
        t(&mut a, &|a| a.ones_v(5), "movi v5.2d, #0xffffffffffffffff");
        t(&mut a, &|a| a.fmov_to_v(false, 1, 2), "fmov s1, w2");
        t(&mut a, &|a| a.fmov_to_v(true, 1, 2), "fmov d1, x2");
        t(&mut a, &|a| a.fmov_from_v(false, 1, 2), "fmov w1, s2");
        t(&mut a, &|a| a.fmov_from_v(true, 1, 2), "fmov x1, d2");
        t(&mut a, &|a| a.fadd_s(false, 1, 2, 3), "fadd s1, s2, s3");
        t(&mut a, &|a| a.fsub_s(true, 1, 2, 3), "fsub d1, d2, d3");
        t(&mut a, &|a| a.fmul_s(false, 1, 2, 3), "fmul s1, s2, s3");
        t(&mut a, &|a| a.fdiv_s(true, 1, 2, 3), "fdiv d1, d2, d3");
        t(&mut a, &|a| a.fmax_s(false, 1, 2, 3), "fmax s1, s2, s3");
        t(&mut a, &|a| a.fmin_s(false, 1, 2, 3), "fmin s1, s2, s3");
        t(&mut a, &|a| a.fcmp_s(false, 2, 3), "fcmp s2, s3");
        t(&mut a, &|a| a.fcmp_s(true, 2, 3), "fcmp d2, d3");
        t(&mut a, &|a| a.fsqrt_s(false, 1, 2), "fsqrt s1, s2");
        t(&mut a, &|a| a.fmov_s(true, 1, 2), "fmov d1, d2");
        t(&mut a, &|a| a.fneg_s(false, 1, 2), "fneg s1, s2");
        t(&mut a, &|a| a.frint_s(false, 0, 1, 2), "frintn s1, s2");
        t(&mut a, &|a| a.frint_s(true, 3, 1, 2), "frintz d1, d2");
        t(&mut a, &|a| a.frint_s(false, 5, 1, 2), "frinti s1, s2");
        t(&mut a, &|a| a.frecpe_s(false, 1, 2), "frecpe s1, s2");
        t(&mut a, &|a| a.frsqrte_s(false, 1, 2), "frsqrte s1, s2");
        t(&mut a, &|a| a.fcvt_s(true, 1, 2), "fcvt d1, s2");
        t(&mut a, &|a| a.fcvt_s(false, 1, 2), "fcvt s1, d2");
        t(&mut a, &|a| a.fmadd_s(false, 1, 2, 3, 4), "fmadd s1, s2, s3, s4");
        t(&mut a, &|a| a.fmsub_s(true, 1, 2, 3, 4), "fmsub d1, d2, d3, d4");
        t(&mut a, &|a| a.fnmadd_s(false, 1, 2, 3, 4), "fnmadd s1, s2, s3, s4");
        t(&mut a, &|a| a.fnmsub_s(false, 1, 2, 3, 4), "fnmsub s1, s2, s3, s4");
        t(&mut a, &|a| a.scvtf_s(false, false, 1, 2), "scvtf s1, w2");
        t(&mut a, &|a| a.scvtf_s(true, true, 1, 2), "scvtf d1, x2");
        t(&mut a, &|a| a.fcvtzs_s(false, true, 1, 2), "fcvtzs x1, s2");
        t(&mut a, &|a| a.fcvtzs_s(true, false, 1, 2), "fcvtzs w1, d2");
        t(&mut a, &|a| a.fcvtns_s(false, false, 1, 2), "fcvtns w1, s2");
        t(&mut a, &|a| a.ldr_v(16, 1, 2, 32), "ldr q1, [x2, #32]");
        t(&mut a, &|a| a.ldr_v(4, 1, 2, 8), "ldr s1, [x2, #8]");
        t(&mut a, &|a| a.ldr_v(8, 1, 2, -8), "ldur d1, [x2, #-8]");
        t(&mut a, &|a| a.ldr_v(16, 1, 2, 3), "ldur q1, [x2, #3]");
        t(&mut a, &|a| a.str_v(16, 1, 2, 48), "str q1, [x2, #48]");
        t(&mut a, &|a| a.str_v(4, 1, 2, -4), "stur s1, [x2, #-4]");
        t(&mut a, &|a| a.str_v(8, 1, 2, 16), "str d1, [x2, #16]");
        t(&mut a, &|a| a.ldr_v(2, 1, 2, 2), "ldr h1, [x2, #2]");
        t(&mut a, &|a| a.ldr_v(1, 1, 2, 1), "ldr b1, [x2, #1]");
        t(&mut a, &|a| a.ld1r(true, 2, 1, 2), "ld1r {v1.4s}, [x2]");
        t(&mut a, &|a| a.ld1r(true, 3, 1, 2), "ld1r {v1.2d}, [x2]");
        t(&mut a, &|a| a.ld1_lane(2, 1, 3, 2), "ld1 {v1.s}[3], [x2]");
        t(&mut a, &|a| a.ld1_lane(0, 1, 13, 2), "ld1 {v1.b}[13], [x2]");
        t(&mut a, &|a| a.ld1_lane(1, 1, 5, 2), "ld1 {v1.h}[5], [x2]");
        t(&mut a, &|a| a.ld1_lane(3, 1, 1, 2), "ld1 {v1.d}[1], [x2]");
        t(&mut a, &|a| a.st1_lane(2, 1, 2, 2), "st1 {v1.s}[2], [x2]");
        t(&mut a, &|a| a.umull_v(false, 2, 1, 2, 3), "umull v1.2d, v2.2s, v3.2s");
        t(&mut a, &|a| a.smull_v(true, 1, 1, 2, 3), "smull2 v1.4s, v2.8h, v3.8h");
        t(&mut a, &|a| a.sqrdmulh_v(true, 1, 1, 2, 3), "sqrdmulh v1.8h, v2.8h, v3.8h");
        t(&mut a, &|a| a.uabd_v(true, 0, 1, 2, 3), "uabd v1.16b, v2.16b, v3.16b");
        t(&mut a, &|a| a.uaddlp(true, 0, 1, 2), "uaddlp v1.8h, v2.16b");
        t(&mut a, &|a| a.uaddlp(true, 2, 1, 2), "uaddlp v1.2d, v2.4s");
        t(&mut a, &|a| a.fcvtl_h(false, 1, 2), "fcvtl v1.4s, v2.4h");
        t(&mut a, &|a| a.fcvtl_h(true, 1, 2), "fcvtl2 v1.4s, v2.8h");
        t(&mut a, &|a| a.mrs_fpcr(1), "mrs x1, fpcr");
        t(&mut a, &|a| a.msr_fpcr(1), "msr fpcr, x1");
        check(&a, &s);
    }

    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "needs Apple's clang and otool: runs on macOS (CI's macOS job)")]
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
    fn out_of_reach() {
        // A `b` reaches 2^25 - 1 words forward; the label one word further is out of reach.
        for (gap, far) in [((1usize << 25) - 1, false), (1 << 25, true)] {
            let mut a = Asm::new();
            let to = a.label();
            a.b(to);
            a.code.resize(gap, 0);
            a.bind(to);
            assert_eq!(a.out_of_reach(0).len(), far as usize, "gap {gap}");
            assert_eq!(a.finish().is_err(), far);
        }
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

    /// An address taken page by page, of code before and after, run where it lies.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn far_addresses() {
        let mut a = Asm::new();
        let (back, ahead) = (a.label(), a.label());
        a.emit(0xd503_201f);
        a.bind(back);
        a.ret();
        // (Off a page's start, and pages from both.)
        a.code.resize(5003, 0xd503_201f);
        let at = [a.len(), a.len() + 4];
        for l in [back, ahead] {
            a.adr_far(0, l);
            a.ret();
            a.emit(0xd503_201f);
        }
        a.code.resize(9777, 0xd503_201f);
        a.bind(ahead);
        a.finish().unwrap();
        let code = crate::exec::Code::new(&a.code);
        let got = at.map(|w| unsafe { std::mem::transmute::<u64, extern "C" fn() -> u64>(code.addr() + 4 * w as u64)() });
        assert_eq!(got, [code.addr() + 4, code.addr() + 4 * 9777]);
    }

    /// A branch near the end of its reach is found before it is past it.
    #[test]
    fn branches_with_little_to_spare() {
        let mut a = Asm::new();
        let l = a.label();
        a.b(l);
        a.code.resize((1 << 25) - 10, 0);
        a.bind(l);
        assert_eq!((a.out_of_reach(0).len(), a.out_of_reach(9).len(), a.out_of_reach(10).len()), (0, 0, 1));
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
