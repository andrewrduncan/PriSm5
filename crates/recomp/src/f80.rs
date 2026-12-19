//! 80-bit extended precision floating point (the x87's), in software: exact results rounded
//! as the x87 rounds them (to 24, 53 or 64 bits of precision, in each of its rounding modes,
//! with its full exponent range), its NaN rules, and the exception flags it sets.

use std::cmp::Ordering;

/// An 80-bit value: sign and 15-bit exponent, and a 64-bit significand with an explicit
/// integer bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct F80 {
    pub se: u16,
    pub sig: u64,
}

/// The "real indefinite" a masked invalid operation produces.
pub const INDEFINITE: F80 = F80 { se: 0xffff, sig: 0xc000_0000_0000_0000 };

/// Exception flags, at their FSW positions, and C1 (set when a result was rounded up).
pub mod fl {
    pub const IE: u16 = 1;
    pub const DE: u16 = 2;
    pub const ZE: u16 = 4;
    pub const OE: u16 = 8;
    pub const UE: u16 = 0x10;
    pub const PE: u16 = 0x20;
    pub const SF: u16 = 0x40;
    pub const C1: u16 = 0x200;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rc {
    Nearest,
    Down,
    Up,
    Zero,
}

impl Rc {
    /// From the 2-bit RC field (x87 FCW bits 10-11, MXCSR bits 13-14).
    pub fn from_bits(b: u16) -> Rc {
        [Rc::Nearest, Rc::Down, Rc::Up, Rc::Zero][(b & 3) as usize]
    }
}

/// Precision and rounding (from FCW).
#[derive(Clone, Copy, Debug)]
pub struct Ctl {
    pub prec: u32,
    pub rc: Rc,
}

impl Ctl {
    pub fn from_fcw(fcw: u16) -> Ctl {
        let prec = match (fcw >> 8) & 3 {
            0 => 24,
            2 => 53,
            _ => 64,
        };
        Ctl { prec, rc: Rc::from_bits(fcw >> 10) }
    }
    pub fn full(rc: Rc) -> Ctl {
        Ctl { prec: 64, rc }
    }
}

const BIAS: i32 = 16383;
const INT: u64 = 1 << 63;

fn shr_sticky(x: u128, n: u32) -> u128 {
    if n == 0 {
        x
    } else if n >= 128 {
        (x != 0) as u128
    } else {
        (x >> n) | ((x & ((1u128 << n) - 1)) != 0) as u128
    }
}

impl F80 {
    pub fn from_bytes(b: &[u8]) -> F80 {
        F80 { sig: u64::from_le_bytes(b[0..8].try_into().unwrap()), se: u16::from_le_bytes([b[8], b[9]]) }
    }
    pub fn to_bytes(self) -> [u8; 10] {
        let mut o = [0u8; 10];
        o[0..8].copy_from_slice(&self.sig.to_le_bytes());
        o[8..10].copy_from_slice(&self.se.to_le_bytes());
        o
    }
    pub fn sign(self) -> bool {
        self.se >> 15 != 0
    }
    pub fn exp(self) -> u16 {
        self.se & 0x7fff
    }
    pub fn neg(self) -> F80 {
        F80 { se: self.se ^ 0x8000, ..self }
    }
    pub fn abs(self) -> F80 {
        F80 { se: self.se & 0x7fff, ..self }
    }
    pub fn zero(sign: bool) -> F80 {
        F80 { se: (sign as u16) << 15, sig: 0 }
    }
    pub fn inf(sign: bool) -> F80 {
        F80 { se: (sign as u16) << 15 | 0x7fff, sig: INT }
    }
    pub fn one() -> F80 {
        F80 { se: BIAS as u16, sig: INT }
    }
    pub fn is_nan(self) -> bool {
        self.exp() == 0x7fff && self.sig << 1 != 0 && self.sig & INT != 0
    }
    pub fn is_snan(self) -> bool {
        self.is_nan() && self.sig & (1 << 62) == 0
    }
    pub fn is_inf(self) -> bool {
        self.exp() == 0x7fff && self.sig == INT
    }
    pub fn is_zero(self) -> bool {
        self.exp() == 0 && self.sig == 0
    }
    /// Encodings the x87 no longer accepts: unnormals, pseudo-NaNs and pseudo-infinities.
    pub fn is_unsupported(self) -> bool {
        self.exp() != 0 && self.sig & INT == 0
    }
    pub fn is_denormal(self) -> bool {
        self.exp() == 0 && self.sig != 0
    }
    pub fn quiet(self) -> F80 {
        F80 { sig: self.sig | 1 << 62, ..self }
    }

    /// A finite value as (sign, e, m): value = m * 2^(e - BIAS - 127).
    fn unpack(self) -> (bool, i32, u128) {
        let e = if self.exp() == 0 { 1 } else { self.exp() as i32 };
        (self.sign(), e, (self.sig as u128) << 64)
    }

    /// A finite nonzero value with a normalized 64-bit significand: (sign, e, sig) with
    /// value = sig * 2^(e - BIAS - 63) (e may be below 1).
    fn norm(self) -> (bool, i32, u64) {
        let mut e = if self.exp() == 0 { 1 } else { self.exp() as i32 };
        let lz = self.sig.leading_zeros();
        e -= lz as i32;
        (self.sign(), e, self.sig << lz)
    }
}

/// Rounds value = m * 2^(e - BIAS - 127) to `prec` bits by `rc`.
pub fn round_pack(sign: bool, e: i32, m: u128, prec: u32, rc: Rc, f: &mut u16) -> F80 {
    if m == 0 {
        return F80::zero(sign);
    }
    let lz = m.leading_zeros();
    let mut m = m << lz;
    let mut e = e - lz as i32;
    let tiny = e <= 0;
    if tiny {
        m = shr_sticky(m, (1 - e) as u32);
        e = 0;
    }
    let drop = 128 - prec;
    let mut keep = m >> drop;
    let rest = m & ((1u128 << drop) - 1);
    let half = 1u128 << (drop - 1);
    let inc = match rc {
        Rc::Nearest => rest > half || (rest == half && keep & 1 == 1),
        Rc::Down => sign && rest != 0,
        Rc::Up => !sign && rest != 0,
        Rc::Zero => false,
    };
    if rest != 0 {
        *f |= fl::PE;
        if tiny {
            *f |= fl::UE;
        }
    }
    if inc {
        keep += 1;
        *f |= fl::C1;
    }
    if keep >> prec != 0 {
        keep >>= 1;
        e += 1;
    }
    if e == 0 && keep >> (prec - 1) == 1 {
        e = 1;
    }
    if e >= 0x7fff {
        *f |= fl::OE | fl::PE;
        let to_inf = match rc {
            Rc::Nearest => true,
            Rc::Zero => false,
            Rc::Down => sign,
            Rc::Up => !sign,
        };
        if to_inf {
            *f |= fl::C1;
            return F80::inf(sign);
        }
        *f &= !fl::C1;
        let max = (((1u128 << prec) - 1) << (64 - prec)) as u64;
        return F80 { se: (sign as u16) << 15 | 0x7ffe, sig: max };
    }
    F80 { se: (sign as u16) << 15 | e as u16, sig: (keep << (64 - prec)) as u64 }
}

/// The result of an operation with a NaN or unsupported operand, if there is one: a NaN
/// operand (quieted; of two, the one with the larger significand), else invalid.
fn nan_rule(a: F80, b: Option<F80>, f: &mut u16) -> Option<F80> {
    let ops = [Some(a), b];
    if ops.iter().flatten().any(|x| x.is_unsupported()) {
        *f |= fl::IE;
        return Some(INDEFINITE);
    }
    if ops.iter().flatten().any(|x| x.is_snan()) {
        *f |= fl::IE;
    }
    match (a.is_nan(), b.is_some_and(|b| b.is_nan())) {
        (true, true) => {
            // A quiet NaN over a signaling one; of two of a kind, the larger significand.
            let b = b.unwrap();
            if a.is_snan() != b.is_snan() {
                return Some(if a.is_snan() { b } else { a });
            }
            let (qa, qb) = (a.quiet(), b.quiet());
            Some(if qa.sig > qb.sig || (qa.sig == qb.sig && !a.sign()) { qa } else { qb })
        }
        (true, false) => Some(a.quiet()),
        (false, true) => Some(b.unwrap().quiet()),
        _ => None,
    }
}

fn denormal_check(a: F80, f: &mut u16) {
    if a.is_denormal() {
        *f |= fl::DE;
    }
}

pub fn add(a: F80, b: F80, c: Ctl, f: &mut u16) -> F80 {
    if let Some(r) = nan_rule(a, Some(b), f) {
        return r;
    }
    if a.is_inf() || b.is_inf() {
        if a.is_inf() && b.is_inf() && a.sign() != b.sign() {
            *f |= fl::IE;
            return INDEFINITE;
        }
        return if a.is_inf() { a } else { b };
    }
    denormal_check(a, f);
    denormal_check(b, f);
    if a.is_zero() && b.is_zero() {
        return F80::zero(if a.sign() == b.sign() { a.sign() } else { c.rc == Rc::Down });
    }
    let (sa, ea, ma) = a.unpack();
    let (sb, eb, mb) = b.unpack();
    // Two bits of headroom.
    let (mut sa, mut ea, mut ma, mut sb, mut eb, mut mb) = (sa, ea + 2, ma >> 2, sb, eb + 2, mb >> 2);
    if ea < eb || (ea == eb && ma < mb) {
        std::mem::swap(&mut sa, &mut sb);
        std::mem::swap(&mut ea, &mut eb);
        std::mem::swap(&mut ma, &mut mb);
    }
    let mb = shr_sticky(mb, (ea - eb) as u32);
    let (s, m) = if sa == sb { (sa, ma + mb) } else { (sa, ma - mb) };
    if m == 0 {
        return F80::zero(c.rc == Rc::Down);
    }
    round_pack(s, ea, m, c.prec, c.rc, f)
}

pub fn sub(a: F80, b: F80, c: Ctl, f: &mut u16) -> F80 {
    // (The NaN rule sees b as it is: negating a NaN operand would change the result.)
    if a.is_nan() || b.is_nan() || a.is_unsupported() || b.is_unsupported() {
        return nan_rule(a, Some(b), f).unwrap();
    }
    add(a, b.neg(), c, f)
}

pub fn mul(a: F80, b: F80, c: Ctl, f: &mut u16) -> F80 {
    if let Some(r) = nan_rule(a, Some(b), f) {
        return r;
    }
    let s = a.sign() != b.sign();
    if a.is_inf() || b.is_inf() {
        if a.is_zero() || b.is_zero() {
            *f |= fl::IE;
            return INDEFINITE;
        }
        return F80::inf(s);
    }
    denormal_check(a, f);
    denormal_check(b, f);
    if a.is_zero() || b.is_zero() {
        return F80::zero(s);
    }
    let (_, ea, _) = a.unpack();
    let (_, eb, _) = b.unpack();
    let p = a.sig as u128 * b.sig as u128;
    round_pack(s, ea + eb - BIAS + 1, p, c.prec, c.rc, f)
}

pub fn div(a: F80, b: F80, c: Ctl, f: &mut u16) -> F80 {
    if let Some(r) = nan_rule(a, Some(b), f) {
        return r;
    }
    let s = a.sign() != b.sign();
    if a.is_inf() {
        if b.is_inf() {
            *f |= fl::IE;
            return INDEFINITE;
        }
        return F80::inf(s);
    }
    if b.is_inf() {
        return F80::zero(s);
    }
    denormal_check(a, f);
    denormal_check(b, f);
    if b.is_zero() {
        if a.is_zero() {
            *f |= fl::IE;
            return INDEFINITE;
        }
        *f |= fl::ZE;
        return F80::inf(s);
    }
    if a.is_zero() {
        return F80::zero(s);
    }
    let (_, ea, ma) = a.norm();
    let (_, eb, mb) = b.norm();
    let num = (ma as u128) << 64;
    let q1 = num / mb as u128;
    let r1 = num % mb as u128;
    let n2 = r1 << 62;
    let q = (q1 << 62) | (n2 / mb as u128) | ((n2 % mb as u128) != 0) as u128;
    round_pack(s, ea - eb + BIAS + 1, q, c.prec, c.rc, f)
}

/// The square of a 128-bit value, as (high, low) 128-bit halves.
fn sq(x: u128) -> (u128, u128) {
    let (h, l) = ((x >> 64) as u64 as u128, x as u64 as u128);
    let ll = l * l;
    let hl = h * l;
    let hh = h * h;
    let (mid_lo, mid_hi) = (hl << 65, hl >> 63);
    let (lo, c) = ll.overflowing_add(mid_lo);
    (hh + mid_hi + c as u128, lo)
}

pub fn sqrt(a: F80, c: Ctl, f: &mut u16) -> F80 {
    if let Some(r) = nan_rule(a, None, f) {
        return r;
    }
    if a.is_zero() {
        return a;
    }
    if a.sign() {
        *f |= fl::IE;
        return INDEFINITE;
    }
    if a.is_inf() {
        return a;
    }
    denormal_check(a, f);
    let (_, e, m) = a.norm();
    let mut ex = e - BIAS - 63;
    let mut mm = m as u128;
    if ex & 1 != 0 {
        mm <<= 1;
        ex -= 1;
    }
    // root of mm * 2^128.
    let mut r: u128 = 0;
    for bit in (0..=100).rev() {
        let t = r | 1u128 << bit;
        if sq(t) <= (mm, 0) {
            r = t;
        }
    }
    let exact = sq(r) == (mm, 0);
    let r = r | (!exact) as u128;
    round_pack(false, ex / 2 - 64 + BIAS + 127, r, c.prec, c.rc, f)
}

/// Compares, None when unordered.
pub fn cmp(a: F80, b: F80) -> Option<Ordering> {
    if a.is_nan() || b.is_nan() || a.is_unsupported() || b.is_unsupported() {
        return None;
    }
    if a.is_zero() && b.is_zero() {
        return Some(Ordering::Equal);
    }
    let mag = |x: F80| -> (i32, u64) {
        if x.is_inf() {
            (i32::MAX, 0)
        } else if x.is_zero() {
            (i32::MIN, 0)
        } else {
            let (_, e, m) = x.norm();
            (e, m)
        }
    };
    Some(match (a.sign(), b.sign()) {
        (false, true) => Ordering::Greater,
        (true, false) => Ordering::Less,
        (false, false) => mag(a).cmp(&mag(b)),
        (true, true) => mag(b).cmp(&mag(a)),
    })
}

/// From an IEEE format (`frac` fraction bits, `exp` exponent bits) given as bits.
pub fn from_ieee(bits: u64, frac: u32, exp: u32, f: &mut u16) -> F80 {
    let sign = bits >> (frac + exp) & 1 != 0;
    let e = ((bits >> frac) & ((1 << exp) - 1)) as i32;
    let m = bits & ((1u64 << frac) - 1);
    let emax = (1 << exp) - 1;
    let bias = (1 << (exp - 1)) - 1;
    let s = (sign as u16) << 15;
    if e == emax {
        if m == 0 {
            return F80::inf(sign);
        }
        let v = F80 { se: s | 0x7fff, sig: INT | m << (63 - frac) };
        if v.is_snan() {
            *f |= fl::IE;
        }
        return v.quiet();
    }
    if e == 0 {
        if m == 0 {
            return F80::zero(sign);
        }
        *f |= fl::DE;
        let lz = m.leading_zeros();
        // value = m * 2^(1 - bias - frac) = (m << lz) * 2^(1 - bias - frac - lz).
        let ex = 1 - bias - frac as i32 - lz as i32 + 63 + BIAS;
        return F80 { se: s | ex as u16, sig: m << lz };
    }
    F80 { se: s | (e - bias + BIAS) as u16, sig: INT | m << (63 - frac) }
}

pub fn from_f64(bits: u64, f: &mut u16) -> F80 {
    from_ieee(bits, 52, 11, f)
}
pub fn from_f32(bits: u32, f: &mut u16) -> F80 {
    from_ieee(bits as u64, 23, 8, f)
}

pub fn from_int(v: i64) -> F80 {
    if v == 0 {
        return F80::zero(false);
    }
    let mag = v.unsigned_abs();
    let lz = mag.leading_zeros();
    F80 { se: ((v < 0) as u16) << 15 | (BIAS + 63 - lz as i32) as u16, sig: mag << lz }
}

/// To an IEEE format, rounded by `rc`.
pub fn to_ieee(a: F80, frac: u32, exp: u32, rc: Rc, f: &mut u16) -> u64 {
    let emax = (1i32 << exp) - 1;
    let bias = (1i32 << (exp - 1)) - 1;
    let s = (a.sign() as u64) << (frac + exp);
    let qnan_bit = 1u64 << (frac - 1);
    if a.is_unsupported() {
        *f |= fl::IE;
        return 1u64 << (frac + exp) | (emax as u64) << frac | qnan_bit;
    }
    if a.is_nan() {
        if a.is_snan() {
            *f |= fl::IE;
        }
        let m = (a.sig << 1) >> (64 - frac);
        return s | (emax as u64) << frac | m | qnan_bit;
    }
    if a.is_inf() {
        return s | (emax as u64) << frac;
    }
    if a.is_zero() {
        return s;
    }
    denormal_check(a, f);
    let (sign, e, m) = a.unpack();
    let lz = m.leading_zeros();
    let m = m << lz;
    let mut te = e - lz as i32 - BIAS + bias;
    let mut m = m;
    let tiny = te <= 0;
    if tiny {
        m = shr_sticky(m, (1 - te) as u32);
        te = 0;
    }
    let drop = 127 - frac;
    let mut keep = m >> drop;
    let rest = m & ((1u128 << drop) - 1);
    let half = 1u128 << (drop - 1);
    let inc = match rc {
        Rc::Nearest => rest > half || (rest == half && keep & 1 == 1),
        Rc::Down => sign && rest != 0,
        Rc::Up => !sign && rest != 0,
        Rc::Zero => false,
    };
    if rest != 0 {
        *f |= fl::PE;
        if tiny {
            *f |= fl::UE;
        }
    }
    if inc {
        keep += 1;
        *f |= fl::C1;
    }
    if keep >> (frac + 1) != 0 {
        keep >>= 1;
        te += 1;
    }
    if te == 0 && keep >> frac == 1 {
        te = 1;
    }
    if te >= emax {
        *f |= fl::OE | fl::PE;
        let to_inf = match rc {
            Rc::Nearest => true,
            Rc::Zero => false,
            Rc::Down => sign,
            Rc::Up => !sign,
        };
        return if to_inf {
            *f |= fl::C1;
            s | (emax as u64) << frac
        } else {
            *f &= !fl::C1;
            s | ((emax - 1) as u64) << frac | ((1u64 << frac) - 1)
        };
    }
    s | (te as u64) << frac | (keep as u64 & ((1u64 << frac) - 1))
}

/// Rounds to an integer value by `rc`: (sign, magnitude) or None when it is above 2^64.
fn round_int(a: F80, rc: Rc, f: &mut u16) -> Option<(bool, u128)> {
    if a.is_zero() {
        return Some((a.sign(), 0));
    }
    let (sign, e, m) = a.unpack();
    // value = m * 2^(e - BIAS - 127).
    let sh = e - BIAS - 127;
    if sh >= 0 {
        if sh > 0 && m != 0 && e - BIAS > 64 {
            return None;
        }
        return Some((sign, m << sh));
    }
    let n = (-sh) as u32;
    let (int, rest, half) = if n > 128 {
        (0u128, m, None)
    } else if n == 128 {
        // (Values from 1/2 up to 1.)
        (0, m, Some(1u128 << 127))
    } else {
        (m >> n, m & ((1u128 << n) - 1), Some(1u128 << (n - 1)))
    };
    let inc = match rc {
        Rc::Nearest => match half {
            Some(h) => rest > h || (rest == h && int & 1 == 1),
            None => false,
        },
        Rc::Down => sign && rest != 0,
        Rc::Up => !sign && rest != 0,
        Rc::Zero => false,
    };
    if rest != 0 {
        *f |= fl::PE;
        if inc {
            *f |= fl::C1;
        }
    }
    Some((sign, int + inc as u128))
}

/// To a `bits`-wide integer (as its two's complement bits), rounded by `rc`; out of range,
/// NaN or infinite gives the integer indefinite (the sign bit alone).
pub fn to_int(a: F80, bits: u32, rc: Rc, f: &mut u16) -> u64 {
    let indef = 1u64 << (bits - 1);
    if a.is_nan() || a.is_inf() || a.is_unsupported() {
        *f |= fl::IE;
        return indef;
    }
    denormal_check(a, f);
    let mut g = 0;
    let Some((sign, mag)) = round_int(a, rc, &mut g) else {
        *f |= fl::IE;
        return indef;
    };
    let lim = 1u128 << (bits - 1);
    if (!sign && mag >= lim) || (sign && mag > lim) {
        *f |= fl::IE;
        return indef;
    }
    *f |= g;
    let v = if sign { (mag as i128).wrapping_neg() } else { mag as i128 };
    (v as u64) & if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

pub fn round_to_int(a: F80, rc: Rc, f: &mut u16) -> F80 {
    if a.is_nan() || a.is_unsupported() {
        return nan_rule(a, None, f).unwrap();
    }
    if a.is_inf() || a.is_zero() || a.exp() as i32 - BIAS >= 63 {
        return a;
    }
    denormal_check(a, f);
    let (sign, mag) = round_int(a, rc, f).unwrap();
    if mag == 0 {
        return F80::zero(sign);
    }
    let mut g = 0;
    round_pack(sign, BIAS + 127, mag, 64, rc, &mut g)
}

/// fscale: a * 2^trunc(b).
pub fn scale(a: F80, b: F80, c: Ctl, f: &mut u16) -> F80 {
    if let Some(r) = nan_rule(a, Some(b), f) {
        return r;
    }
    if b.is_inf() {
        if b.sign() {
            if a.is_inf() {
                *f |= fl::IE;
                return INDEFINITE;
            }
            return F80::zero(a.sign());
        }
        if a.is_zero() {
            *f |= fl::IE;
            return INDEFINITE;
        }
        return F80::inf(a.sign());
    }
    if a.is_inf() || a.is_zero() {
        return a;
    }
    denormal_check(a, f);
    denormal_check(b, f);
    let mut g = 0;
    let n = match round_int(b, Rc::Zero, &mut g) {
        Some((s, m)) => {
            let m = m.min(1 << 20) as i32;
            if s { -m } else { m }
        }
        None => {
            if b.sign() {
                -(1 << 20)
            } else {
                1 << 20
            }
        }
    };
    let (s, e, m) = a.unpack();
    round_pack(s, e + n, m, 64, c.rc, f)
}

/// fxtract: (exponent, significand).
pub fn extract(a: F80, f: &mut u16) -> (F80, F80) {
    if let Some(r) = nan_rule(a, None, f) {
        return (r, r);
    }
    if a.is_zero() {
        *f |= fl::ZE;
        return (F80::inf(true), a);
    }
    if a.is_inf() {
        return (F80::inf(false), a);
    }
    denormal_check(a, f);
    let (s, e, m) = a.norm();
    (from_int((e - BIAS) as i64), F80 { se: (s as u16) << 15 | BIAS as u16, sig: m })
}

thread_local! {
    /// Set when an operation gives a result Rosetta 2 is known to get wrong (so a comparison
    /// with it there means nothing): fprem1 with a quotient of 2^63 or more.
    pub static ROSETTA_DIFFERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// fprem (`ieee` false: the quotient truncated) and fprem1 (rounded to nearest): the
/// remainder, the quotient's low three bits, and whether the reduction is partial.
pub fn rem(a: F80, b: F80, ieee: bool, f: &mut u16) -> (F80, u8, bool) {
    if let Some(r) = nan_rule(a, Some(b), f) {
        return (r, 0, false);
    }
    if a.is_inf() || b.is_zero() {
        *f |= fl::IE;
        return (INDEFINITE, 0, false);
    }
    denormal_check(a, f);
    denormal_check(b, f);
    if a.is_zero() || b.is_inf() {
        return (a, 0, false);
    }
    let (sa, ea, ma) = a.norm();
    let (_, eb, mb) = b.norm();
    let d = ea - eb;
    if d < 0 {
        // |a| < |b|: the remainder is a (fprem1: or a - b, when |a| > |b| / 2).
        if ieee && d == -1 && ma > mb {
            // a - sign(a) * |b|: |a| > |b|/2 at the same scale.
            let mut g = 0;
            let bb = if sa { b.abs() } else { b.abs().neg() };
            return (add(a, bb, Ctl::full(Rc::Nearest), &mut g), 1, false);
        }
        return (a, 0, false);
    }
    // Partial when the exponents are 64 or more apart: reduce by (d - 32) - (d - 32) % 32...
    // as the x87 does, by an amount between 32 and 63.
    let (partial, steps) = if d >= 64 { (true, 32 + ((d - 64) % 32) as u32) } else { (false, d as u32) };
    let _ = steps;
    if partial {
        let n = d - (32 + (d - 64) % 32);
        // a's significand reduced modulo b's at the scale 2^(n): exact.
        let num = (ma as u128) << (d - n);
        let r = num % (mb as u128);
        let mut g = 0;
        let v = round_pack(sa, eb + n + 64, r, 64, Rc::Nearest, &mut g);
        return (v, 0, true);
    }
    let num = (ma as u128) << d;
    let mut q = num / mb as u128;
    if ieee && q >= 1 << 63 {
        ROSETTA_DIFFERS.set(true);
    }
    let mut r = num % mb as u128;
    let mut sign = sa;
    if ieee && (2 * r > mb as u128 || (2 * r == mb as u128 && q & 1 == 1)) {
        r = mb as u128 - r;
        q += 1;
        sign = !sign;
    }
    let mut g = 0;
    let v = if r == 0 { F80::zero(sa) } else { round_pack(sign, eb + 64, r, 64, Rc::Nearest, &mut g) };
    (v, (q & 7) as u8, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x: f64) -> F80 {
        let mut f = 0;
        from_f64(x.to_bits(), &mut f)
    }
    fn back(x: F80) -> f64 {
        let mut f = 0;
        f64::from_bits(to_ieee(x, 52, 11, Rc::Nearest, &mut f))
    }

    #[test]
    fn basics() {
        let c = Ctl::full(Rc::Nearest);
        let mut f = 0;
        assert_eq!(back(add(d(1.5), d(2.25), c, &mut f)), 3.75);
        assert_eq!(back(sub(d(1.5), d(2.25), c, &mut f)), -0.75);
        assert_eq!(back(mul(d(1.5), d(-2.0), c, &mut f)), -3.0);
        assert_eq!(back(div(d(1.0), d(3.0), Ctl { prec: 53, rc: Rc::Nearest }, &mut f)), 1.0 / 3.0);
        assert_eq!(back(sqrt(d(2.0), Ctl { prec: 53, rc: Rc::Nearest }, &mut f)), 2f64.sqrt());
        assert_eq!(back(sqrt(d(16.0), c, &mut f)), 4.0);
        assert_eq!(from_int(-5), d(-5.0));
        assert_eq!(to_int(d(2.5), 32, Rc::Nearest, &mut f), 2);
        assert_eq!(to_int(d(-2.5), 32, Rc::Down, &mut f) as u32, -3i32 as u32);
        assert_eq!(to_int(d(0.75), 32, Rc::Nearest, &mut f), 1);
        assert_eq!(to_int(d(0.5), 32, Rc::Nearest, &mut f), 0);
        assert_eq!(to_int(d(0.25), 32, Rc::Nearest, &mut f), 0);
        assert_eq!(back(d(1e-310)), 1e-310);
        let mut g = 0;
        assert_eq!(f32::from_bits(to_ieee(d(0.1), 23, 8, Rc::Nearest, &mut g) as u32), 0.1f32);
        assert_eq!(cmp(d(-0.0), d(0.0)), Some(Ordering::Equal));
        assert_eq!(cmp(d(-1.0), d(0.5)), Some(Ordering::Less));
        let (r, q, p) = rem(d(10.0), d(3.0), true, &mut f);
        assert_eq!((back(r), q, p), (1.0, 3, false));
        let (r, q, _) = rem(d(11.0), d(3.0), true, &mut f);
        assert_eq!((back(r), q), (-1.0, 4));
        assert_eq!(back(round_to_int(d(2.5), Rc::Nearest, &mut f)), 2.0);
        assert_eq!(back(scale(d(3.0), d(2.7), c, &mut f)), 12.0);
        let (e, s) = extract(d(12.0), &mut f);
        assert_eq!((back(e), back(s)), (3.0, 1.5));
    }
}
