//! f64 arithmetic in 64-bit integers, for devices without `shaderFloat64` (Apple GPUs have no
//! doubles at all): Gran Turismo 7's compute programs work in doubles. Results are IEEE's,
//! rounded to nearest even, subnormals kept; a NaN result is the quiet NaN.
//!
//! The steps are written once over [`Alg`]: the translator emits them ([`Emit`]), and the tests
//! run the same steps on the CPU against Rust's own f64.

use super::{e, ok, R, T};
use rspirv::spirv::{self, GlslStd450Op as GLOp, Word};

const SIGN: u64 = 1 << 63;
const FRAC: u64 = (1 << 52) - 1;
const INF: u64 = 0x7FF << 52;
const QNAN: u64 = 0xFFF << 51;

/// The integer operations the steps are made of. Shift amounts are below 64.
pub(super) trait Alg {
    type W: Copy;
    type B: Copy;
    fn c(&mut self, v: u64) -> Self::W;
    fn add(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn sub(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn mul(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn div(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn and(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn or(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn xor(&mut self, a: Self::W, b: Self::W) -> R<Self::W>;
    fn shl(&mut self, a: Self::W, n: Self::W) -> R<Self::W>;
    fn shr(&mut self, a: Self::W, n: Self::W) -> R<Self::W>;
    /// Leading zeros of a value that is not 0 (anything below 64 for 0).
    fn clz(&mut self, a: Self::W) -> R<Self::W>;
    fn eq(&mut self, a: Self::W, b: Self::W) -> R<Self::B>;
    fn lt(&mut self, a: Self::W, b: Self::W) -> R<Self::B>;
    fn sel(&mut self, c: Self::B, a: Self::W, b: Self::W) -> R<Self::W>;
    fn all(&mut self, a: Self::B, b: Self::B) -> R<Self::B>;
    fn any(&mut self, a: Self::B, b: Self::B) -> R<Self::B>;
    fn not(&mut self, a: Self::B) -> R<Self::B>;

    fn andc(&mut self, a: Self::W, k: u64) -> R<Self::W> {
        let k = self.c(k);
        self.and(a, k)
    }
    fn addc(&mut self, a: Self::W, k: u64) -> R<Self::W> {
        let k = self.c(k);
        self.add(a, k)
    }
    fn shlc(&mut self, a: Self::W, k: u64) -> R<Self::W> {
        let k = self.c(k);
        self.shl(a, k)
    }
    fn shrc(&mut self, a: Self::W, k: u64) -> R<Self::W> {
        let k = self.c(k);
        self.shr(a, k)
    }
    fn is(&mut self, a: Self::W, k: u64) -> R<Self::B> {
        let k = self.c(k);
        self.eq(a, k)
    }
    /// 1 for true.
    fn bit(&mut self, c: Self::B) -> R<Self::W> {
        let (o, z) = (self.c(1), self.c(0));
        self.sel(c, o, z)
    }
    /// `a < b` as signed numbers.
    fn slt(&mut self, a: Self::W, b: Self::W) -> R<Self::B> {
        let s = self.c(SIGN);
        let (a, b) = (self.xor(a, s)?, self.xor(b, s)?);
        self.lt(a, b)
    }
}

/// `(hi, lo) >> n` for `n` below 128, bit 0 set if any set bit was shifted out.
fn shr_jam<A: Alg>(a: &mut A, hi: A::W, lo: A::W, n: A::W) -> R<(A::W, A::W)> {
    let (z, k64) = (a.c(0), a.c(64));
    let small = a.lt(n, k64)?;
    let h1 = a.sel(small, hi, z)?;
    let l1 = a.sel(small, lo, hi)?;
    let lost1 = a.sel(small, z, lo)?;
    let m = a.andc(n, 63)?;
    let k63 = a.c(63);
    let up = a.sub(k63, m)?;
    let h2 = a.shr(h1, m)?;
    let low = a.shr(l1, m)?;
    let t = a.shlc(h1, 1)?;
    let t = a.shl(t, up)?;
    let l2 = a.or(low, t)?;
    let t = a.shlc(l1, 1)?;
    let t = a.shl(t, up)?;
    let lost = a.or(t, lost1)?;
    let none = a.is(lost, 0)?;
    let some = a.not(none)?;
    let j = a.bit(some)?;
    Ok((h2, a.or(l2, j)?))
}

/// The double nearest to `(hi, lo) * 2^unit` with sign bit `sign`; a zero keeps the sign.
fn round_pack<A: Alg>(a: &mut A, sign: A::W, hi: A::W, lo: A::W, unit: A::W) -> R<A::W> {
    // The top bit up to bit 127.
    let (z, k64, k1) = (a.c(0), a.c(64), a.c(1));
    let h0 = a.is(hi, 0)?;
    let h = a.sel(h0, lo, hi)?;
    let l = a.sel(h0, z, lo)?;
    let zero = a.is(h, 0)?;
    let n = a.clz(h)?;
    let k63 = a.c(63);
    let down = a.sub(k63, n)?;
    let t = a.shrc(l, 1)?;
    let t = a.shr(t, down)?;
    let h = a.shl(h, n)?;
    let h = a.or(h, t)?;
    let l = a.shl(l, n)?;
    // Its exponent field, were there no smallest one.
    let e = a.addc(unit, 127 + 1023)?;
    let e = a.sub(e, n)?;
    let off = a.sel(h0, k64, z)?;
    let e = a.sub(e, off)?;
    // A subnormal result: down to the smallest exponent's place.
    let tiny = a.slt(e, k1)?;
    let by = a.sub(k1, e)?;
    let k127 = a.c(127);
    let far = a.lt(k127, by)?;
    let by = a.sel(far, k127, by)?;
    let by = a.sel(tiny, by, z)?;
    let e = a.sel(tiny, k1, e)?;
    let (h, l) = shr_jam(a, h, l, by)?;
    let q = a.shrc(h, 11)?;
    let l0 = a.is(l, 0)?;
    let l1 = a.not(l0)?;
    let sticky = a.bit(l1)?;
    let rem = a.andc(h, 0x7FF)?;
    let rem = a.shlc(rem, 1)?;
    let rem = a.or(rem, sticky)?;
    // Above half, or half with an odd quotient.
    let odd = a.andc(q, 1)?;
    let t = a.add(rem, odd)?;
    let half = a.c(0x800);
    let up = a.lt(half, t)?;
    let up = a.bit(up)?;
    // (The implicit bit of `q` adds 1 to the field; a carry out of the rounding goes there too.)
    let f = a.sub(e, k1)?;
    let f = a.shlc(f, 52)?;
    let r = a.add(f, q)?;
    let r = a.add(r, up)?;
    let k2046 = a.c(2046);
    let over = a.slt(k2046, e)?;
    let inf = a.c(INF);
    let r = a.sel(over, inf, r)?;
    let r = a.sel(zero, z, r)?;
    a.or(r, sign)
}

/// (significand with its top bit at 52, or 0; exponent field, below 1 for a subnormal).
fn unpack<A: Alg>(a: &mut A, x: A::W) -> R<(A::W, A::W)> {
    let e = a.shrc(x, 52)?;
    let e = a.andc(e, 0x7FF)?;
    let f = a.andc(x, FRAC)?;
    let sub = a.is(e, 0)?;
    let imp = a.c(1 << 52);
    let m = a.or(f, imp)?;
    let n = a.clz(f)?;
    let k11 = a.c(11);
    let n = a.sub(n, k11)?;
    // (A zero's count means nothing: its shift stays in range, its significand 0.)
    let n = a.andc(n, 63)?;
    let mn = a.shl(f, n)?;
    let k1 = a.c(1);
    let en = a.sub(k1, n)?;
    Ok((a.sel(sub, mn, m)?, a.sel(sub, en, e)?))
}

fn magnitude<A: Alg>(a: &mut A, x: A::W) -> R<A::W> {
    a.andc(x, !SIGN)
}

pub(super) fn is_nan<A: Alg>(a: &mut A, x: A::W) -> R<A::B> {
    let m = magnitude(a, x)?;
    let inf = a.c(INF);
    a.lt(inf, m)
}

/// `x * y + w`, rounded once.
pub(super) fn fma<A: Alg>(a: &mut A, x: A::W, y: A::W, w: A::W) -> R<A::W> {
    let z = a.c(0);
    let ((mx, ex), (my, ey), (mw, ew)) = (unpack(a, x)?, unpack(a, y)?, unpack(a, w)?);
    let sp = a.xor(x, y)?;
    let sp = a.andc(sp, SIGN)?;
    let sw = a.andc(w, SIGN)?;
    // The product, 106 bits, 20 up: its top bit at 124 or 125.
    let lo32 = u32::MAX as u64;
    let (xl, xh, yl, yh) = (a.andc(mx, lo32)?, a.shrc(mx, 32)?, a.andc(my, lo32)?, a.shrc(my, 32)?);
    let (ll, lh, hl, hh) = (a.mul(xl, yl)?, a.mul(xl, yh)?, a.mul(xh, yl)?, a.mul(xh, yh)?);
    let c = a.shrc(ll, 32)?;
    let mid = a.add(lh, hl)?;
    let mid = a.add(mid, c)?;
    let l = a.andc(ll, lo32)?;
    let t = a.shlc(mid, 32)?;
    let pl = a.or(l, t)?;
    let t = a.shrc(mid, 32)?;
    let ph = a.add(hh, t)?;
    let t = a.shrc(pl, 44)?;
    let ph = a.shlc(ph, 20)?;
    let ph = a.or(ph, t)?;
    let pl = a.shlc(pl, 20)?;
    let ep = a.add(ex, ey)?;
    let ep = a.addc(ep, 2170u64.wrapping_neg())?;
    // The addend with its top bit at 124.
    let wh = a.shlc(mw, 8)?;
    let eu = a.addc(ew, 1147u64.wrapping_neg())?;
    // (A zero takes the other's exponent: it moves nothing.)
    let p0 = {
        let (p, q) = (a.is(mx, 0)?, a.is(my, 0)?);
        a.any(p, q)?
    };
    let w0 = a.is(mw, 0)?;
    let ep = a.sel(p0, eu, ep)?;
    let eu = a.sel(w0, ep, eu)?;
    // The one with the smaller exponent moves down to the other's.
    let swap = a.slt(ep, eu)?;
    let (bh, bl) = (a.sel(swap, wh, ph)?, a.sel(swap, z, pl)?);
    let (sh, sl) = (a.sel(swap, ph, wh)?, a.sel(swap, pl, z)?);
    let (eb, es) = (a.sel(swap, eu, ep)?, a.sel(swap, ep, eu)?);
    let sb = a.sel(swap, sw, sp)?;
    let d = a.sub(eb, es)?;
    let k127 = a.c(127);
    let far = a.lt(k127, d)?;
    let d = a.sel(far, k127, d)?;
    let (sh, sl) = shr_jam(a, sh, sl, d)?;
    // Their sum, or the difference and which way it went.
    let same = a.eq(sp, sw)?;
    let al = a.add(bl, sl)?;
    let c = a.lt(al, bl)?;
    let c = a.bit(c)?;
    let ah = a.add(bh, sh)?;
    let ah = a.add(ah, c)?;
    let dl = a.sub(bl, sl)?;
    let c = a.lt(bl, sl)?;
    let c = a.bit(c)?;
    let dh = a.sub(bh, sh)?;
    let dh = a.sub(dh, c)?;
    let k63 = a.c(63);
    let nb = a.shr(dh, k63)?;
    let neg = a.is(nb, 1)?;
    let nl = a.sub(z, dl)?;
    let c = a.is(dl, 0)?;
    let c = a.not(c)?;
    let c = a.bit(c)?;
    let nh = a.sub(z, dh)?;
    let nh = a.sub(nh, c)?;
    let (dh, dl) = (a.sel(neg, nh, dh)?, a.sel(neg, nl, dl)?);
    let flip = a.shlc(nb, 63)?;
    let sd = a.xor(sb, flip)?;
    let any = a.or(dh, dl)?;
    let none = a.is(any, 0)?;
    let sd = a.sel(none, z, sd)?;
    let (h, l) = (a.sel(same, ah, dh)?, a.sel(same, al, dl)?);
    let sign = a.sel(same, sp, sd)?;
    let r = round_pack(a, sign, h, l, eb)?;
    // Infinities and NaNs.
    let inf = a.c(INF);
    let qnan = a.c(QNAN);
    let (ax, ay, aw) = (magnitude(a, x)?, magnitude(a, y)?, magnitude(a, w)?);
    let (ix, iy, iw) = (a.eq(ax, inf)?, a.eq(ay, inf)?, a.eq(aw, inf)?);
    let ip = a.any(ix, iy)?;
    let r = a.sel(iw, w, r)?;
    let spinf = a.or(sp, inf)?;
    let r = a.sel(ip, spinf, r)?;
    let bad = a.all(ip, p0)?;
    let diff = a.not(same)?;
    let t = a.all(ip, iw)?;
    let t = a.all(t, diff)?;
    let bad = a.any(bad, t)?;
    let (nx, ny, nw) = (a.lt(inf, ax)?, a.lt(inf, ay)?, a.lt(inf, aw)?);
    let n = a.any(nx, ny)?;
    let n = a.any(n, nw)?;
    let bad = a.any(bad, n)?;
    a.sel(bad, qnan, r)
}

/// `1 / x`.
pub(super) fn rcp<A: Alg>(a: &mut A, x: A::W) -> R<A::W> {
    let (m, e) = unpack(a, x)?;
    let sign = a.andc(x, SIGN)?;
    let zero = a.is(m, 0)?;
    let k1 = a.c(1);
    let m = a.sel(zero, k1, m)?;
    // 2^107 / m, 11 bits at a time (the remainder has 53).
    let mut r = a.c(1 << 52);
    let mut q = a.div(r, m)?;
    let t = a.mul(q, m)?;
    r = a.sub(r, t)?;
    for _ in 0..5 {
        r = a.shlc(r, 11)?;
        let d = a.div(r, m)?;
        let t = a.mul(d, m)?;
        r = a.sub(r, t)?;
        q = a.shlc(q, 11)?;
        q = a.or(q, d)?;
    }
    let exact = a.is(r, 0)?;
    let some = a.not(exact)?;
    let rest = a.bit(some)?;
    let k = a.c(904);
    let unit = a.sub(k, e)?;
    let r = round_pack(a, sign, q, rest, unit)?;
    let mag = magnitude(a, x)?;
    let inf = a.c(INF);
    let sinf = a.or(sign, inf)?;
    let r = a.sel(zero, sinf, r)?;
    let isinf = a.eq(mag, inf)?;
    let r = a.sel(isinf, sign, r)?;
    let nan = a.lt(inf, mag)?;
    let qnan = a.c(QNAN);
    a.sel(nan, qnan, r)
}

/// Toward zero to a whole number.
pub(super) fn trunc<A: Alg>(a: &mut A, x: A::W) -> R<A::W> {
    let e = a.shrc(x, 52)?;
    let e = a.andc(e, 0x7FF)?;
    let (k1023, k1075) = (a.c(1023), a.c(1075));
    let below = a.lt(e, k1023)?;
    let part = a.lt(e, k1075)?;
    let n = a.sub(k1075, e)?;
    let n = a.andc(n, 63)?;
    let t = a.shr(x, n)?;
    let t = a.shl(t, n)?;
    let r = a.sel(part, t, x)?;
    let sign = a.andc(x, SIGN)?;
    a.sel(below, sign, r)
}

/// The order of values that are not NaN as unsigned numbers (-0 below +0).
fn key<A: Alg>(a: &mut A, x: A::W) -> R<A::W> {
    let ones = a.c(!0);
    let n = a.xor(x, ones)?;
    let s = a.c(SIGN);
    let p = a.or(x, s)?;
    let pos = a.lt(x, s)?;
    a.sel(pos, p, n)
}

/// The smaller (or larger) one; the other if one is a NaN.
pub(super) fn min_max<A: Alg>(a: &mut A, x: A::W, y: A::W, max: bool) -> R<A::W> {
    let (kx, ky) = (key(a, x)?, key(a, y)?);
    let first = if max { a.lt(ky, kx)? } else { a.lt(kx, ky)? };
    let r = a.sel(first, x, y)?;
    let (nx, ny) = (is_nan(a, x)?, is_nan(a, y)?);
    let r = a.sel(ny, x, r)?;
    a.sel(nx, y, r)
}

/// (`x < y`, `x == y`, either is a NaN); the first two mean nothing with a NaN.
pub(super) fn compare<A: Alg>(a: &mut A, x: A::W, y: A::W) -> R<(A::B, A::B, A::B)> {
    let z = a.c(0);
    let plain = |a: &mut A, x| {
        let m = magnitude(a, x)?;
        let zero = a.is(m, 0)?;
        a.sel(zero, z, x)
    };
    let (px, py) = (plain(a, x)?, plain(a, y)?);
    let (kx, ky) = (key(a, px)?, key(a, py)?);
    let (nx, ny) = (is_nan(a, x)?, is_nan(a, y)?);
    Ok((a.lt(kx, ky)?, a.eq(kx, ky)?, a.any(nx, ny)?))
}

/// The f32 with bits `x`, exactly.
pub(super) fn from_f32<A: Alg>(a: &mut A, x: A::W) -> R<A::W> {
    let s = a.andc(x, 1 << 31)?;
    let sign = a.shlc(s, 32)?;
    let e = a.shrc(x, 23)?;
    let e = a.andc(e, 0xFF)?;
    let f = a.andc(x, (1 << 23) - 1)?;
    let sub = a.is(e, 0)?;
    let m = a.addc(f, 1 << 23)?;
    let m = a.sel(sub, f, m)?;
    let k1 = a.c(1);
    let ue = a.sel(sub, k1, e)?;
    let unit = a.addc(ue, 214u64.wrapping_neg())?;
    let z = a.c(0);
    let r = round_pack(a, sign, m, z, unit)?;
    let top = a.is(e, 0xFF)?;
    let whole = a.is(f, 0)?;
    let (inf, qnan) = (a.c(INF), a.c(QNAN));
    let inf = a.or(sign, inf)?;
    let sp = a.sel(whole, inf, qnan)?;
    a.sel(top, sp, r)
}

/// The 32-bit integer `x` (zero-extended), exactly.
pub(super) fn from_int<A: Alg>(a: &mut A, x: A::W, signed: bool) -> R<A::W> {
    let z = a.c(0);
    let unit = a.c(64u64.wrapping_neg());
    if !signed {
        return round_pack(a, z, x, z, unit);
    }
    let s = a.andc(x, 1 << 31)?;
    let pos = a.is(s, 0)?;
    let k = a.c(1 << 32);
    let n = a.sub(k, x)?;
    let m = a.sel(pos, x, n)?;
    let sign = a.shlc(s, 32)?;
    round_pack(a, sign, m, z, unit)
}

/// Toward zero to a 32-bit integer (in the low half), saturating; 0 for a NaN.
pub(super) fn to_int<A: Alg>(a: &mut A, x: A::W, signed: bool) -> R<A::W> {
    let z = a.c(0);
    let e = a.shrc(x, 52)?;
    let e = a.andc(e, 0x7FF)?;
    let f = a.andc(x, FRAC)?;
    let m = a.addc(f, 1 << 52)?;
    let (k1023, k1055, k1075) = (a.c(1023), a.c(1055), a.c(1075));
    let n = a.sub(k1075, e)?;
    let n = a.andc(n, 63)?;
    let m = a.shr(m, n)?;
    let small = a.lt(e, k1023)?;
    let m = a.sel(small, z, m)?;
    let fits = a.lt(e, k1055)?;
    let most = a.c(u32::MAX as u64);
    let m = a.sel(fits, m, most)?;
    let s = a.shrc(x, 63)?;
    let pos = a.is(s, 0)?;
    let r = if signed {
        let k = a.c(i32::MAX as u64);
        let lim = a.add(k, s)?;
        let over = a.lt(lim, m)?;
        let m = a.sel(over, lim, m)?;
        let n = a.sub(z, m)?;
        let r = a.sel(pos, m, n)?;
        a.andc(r, u32::MAX as u64)?
    } else {
        a.sel(pos, m, z)?
    };
    let nan = is_nan(a, x)?;
    a.sel(nan, z, r)
}

/// The steps as the program's instructions.
struct Emit<'a, 'b>(&'a mut T<'b>);

macro_rules! ops {
    ($($name:ident = $op:ident),*) => {$(
        fn $name(&mut self, a: Word, b: Word) -> R<Word> {
            e(self.0.b.$op(self.0.t.u64, None, a, b))
        }
    )*};
}

impl Alg for Emit<'_, '_> {
    type W = Word;
    type B = Word;
    fn c(&mut self, v: u64) -> Word {
        self.0.u64c(v)
    }
    ops!(add = i_add, sub = i_sub, mul = i_mul, div = u_div, and = bitwise_and, or = bitwise_or, xor = bitwise_xor, shl = shift_left_logical, shr = shift_right_logical);
    fn clz(&mut self, a: Word) -> R<Word> {
        let tr = &mut *self.0;
        let (u, v2u, u64t, bt) = (tr.t.u32, tr.t.v2u, tr.t.u64, tr.t.bool_);
        let p = e(tr.b.bitcast(v2u, None, a))?;
        let lo = e(tr.b.composite_extract(u, None, p, [0]))?;
        let hi = e(tr.b.composite_extract(u, None, p, [1]))?;
        let (z, k1, k31, k63) = (tr.u(0), tr.u(1), tr.u(31), tr.u(63));
        let h0 = e(tr.b.i_equal(bt, None, hi, z))?;
        let w = e(tr.b.select(u, None, h0, lo, hi))?;
        // (Never of 0, which has no top bit.)
        let w = e(tr.b.bitwise_or(u, None, w, k1))?;
        let m = tr.glsl1(u, GLOp::FindUMsb, w)?;
        let top = e(tr.b.select(u, None, h0, k63, k31))?;
        let n = e(tr.b.i_sub(u, None, top, m))?;
        e(tr.b.u_convert(u64t, None, n))
    }
    fn eq(&mut self, a: Word, b: Word) -> R<Word> {
        e(self.0.b.i_equal(self.0.t.bool_, None, a, b))
    }
    fn lt(&mut self, a: Word, b: Word) -> R<Word> {
        e(self.0.b.u_less_than(self.0.t.bool_, None, a, b))
    }
    fn sel(&mut self, c: Word, a: Word, b: Word) -> R<Word> {
        e(self.0.b.select(self.0.t.u64, None, c, a, b))
    }
    fn all(&mut self, a: Word, b: Word) -> R<Word> {
        e(self.0.b.logical_and(self.0.t.bool_, None, a, b))
    }
    fn any(&mut self, a: Word, b: Word) -> R<Word> {
        e(self.0.b.logical_or(self.0.t.bool_, None, a, b))
    }
    fn not(&mut self, a: Word) -> R<Word> {
        e(self.0.b.logical_not(self.0.t.bool_, None, a))
    }
}

/// The module's functions of the long operations: (id, type) of [`fma`] and [`rcp`], once used.
pub(super) type Functions = [Option<(Word, Word)>; 2];

fn call(tr: &mut T, which: usize, args: &[Word]) -> R<Word> {
    let u64t = tr.t.u64;
    let (id, _) = match tr.f64_fns[which] {
        Some(f) => f,
        None => {
            let ty = tr.b.type_function(u64t, vec![u64t; args.len()]);
            let f = (tr.b.id(), ty);
            tr.f64_fns[which] = Some(f);
            f
        }
    };
    e(tr.b.function_call(u64t, None, id, args.iter().copied()))
}

/// Defines the functions the program called (after its own function ended).
pub(super) fn emit_functions(tr: &mut T) -> R<()> {
    for which in 0..2 {
        let Some((id, ty)) = tr.f64_fns[which] else { continue };
        let u64t = tr.t.u64;
        e(tr.b.begin_function(u64t, Some(id), spirv::FunctionControl::NONE, ty))?;
        let mut p = [0; 3];
        for x in &mut p[..if which == 0 { 3 } else { 1 }] {
            *x = e(tr.b.function_parameter(u64t))?;
        }
        e(tr.b.begin_block(None))?;
        let r = if which == 0 { fma(&mut Emit(tr), p[0], p[1], p[2])? } else { rcp(&mut Emit(tr), p[0])? };
        ok(tr.b.ret_value(r))?;
        ok(tr.b.end_function())?;
    }
    Ok(())
}

/// An f64 operation on its sources' bits (32-bit ones zero-extended for the conversions from
/// them); the result's bits, or None for one that is not done here (square roots).
pub(super) fn op(tr: &mut T, name: &str, s: &[Word]) -> R<Option<Word>> {
    let one = 1f64.to_bits();
    let add = |tr: &mut T, x, y| {
        let k = tr.u64c(one);
        call(tr, 0, &[x, k, y])
    };
    let r = match name {
        "v_cvt_f64_i32" => from_int(&mut Emit(tr), s[0], true)?,
        "v_cvt_f64_u32" => from_int(&mut Emit(tr), s[0], false)?,
        "v_cvt_f64_f32" => from_f32(&mut Emit(tr), s[0])?,
        "v_cvt_i32_f64" => to_int(&mut Emit(tr), s[0], true)?,
        "v_cvt_u32_f64" => to_int(&mut Emit(tr), s[0], false)?,
        "v_rcp_f64" => call(tr, 1, &[s[0]])?,
        "v_trunc_f64" => trunc(&mut Emit(tr), s[0])?,
        "v_min_f64" | "v_max_f64" => min_max(&mut Emit(tr), s[0], s[1], name == "v_max_f64")?,
        "v_add_f64" => add(tr, s[0], s[1])?,
        "v_fma_f64" => call(tr, 0, &[s[0], s[1], s[2]])?,
        "v_mul_f64" => {
            // (A zero of the product's sign added: a zero product keeps its own.)
            let a = &mut Emit(tr);
            let x = a.xor(s[0], s[1])?;
            let z = a.andc(x, SIGN)?;
            call(tr, 0, &[s[0], s[1], z])?
        }
        _ => return Ok(None),
    };
    Ok(Some(r))
}

/// A double's bits clamped to [0, 1] (a NaN to 0).
pub(super) fn clamp01(tr: &mut T, x: Word) -> R<Word> {
    let a = &mut Emit(tr);
    let (z, one) = (a.c(0), a.c(1f64.to_bits()));
    let x = min_max(a, x, z, true)?;
    min_max(a, x, one, false)
}

/// The compare `cmp` (`v_cmp_<cmp>_f64`) of two doubles' bits; None for one that is not known.
pub(super) fn cmp(tr: &mut T, x: Word, y: Word, cmp: &str) -> R<Option<Word>> {
    let a = &mut Emit(tr);
    let (lt, eq, nan) = compare(a, x, y)?;
    let num = a.not(nan)?;
    let le = a.any(lt, eq)?;
    // (Each `n..` is the opposite of the ordered one, so true with a NaN.)
    let (c, opposite) = match cmp {
        "lt" | "nlt" => (lt, cmp == "nlt"),
        "eq" => (eq, false),
        "le" | "nle" => (le, cmp == "nle"),
        "gt" | "ngt" => (a.not(le)?, cmp == "ngt"),
        "ge" | "nge" => (a.not(lt)?, cmp == "nge"),
        "lg" | "nlg" => (a.not(eq)?, cmp == "nlg"),
        "neq" => (eq, true),
        "o" => return Ok(Some(num)),
        "u" => return Ok(Some(nan)),
        _ => return Ok(None),
    };
    let c = a.all(c, num)?;
    Ok(Some(if opposite { a.not(c)? } else { c }))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Cpu;
    impl Alg for Cpu {
        type W = u64;
        type B = bool;
        fn c(&mut self, v: u64) -> u64 {
            v
        }
        fn add(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a.wrapping_add(b))
        }
        fn sub(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a.wrapping_sub(b))
        }
        fn mul(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a.wrapping_mul(b))
        }
        fn div(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a / b)
        }
        fn and(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a & b)
        }
        fn or(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a | b)
        }
        fn xor(&mut self, a: u64, b: u64) -> R<u64> {
            Ok(a ^ b)
        }
        fn shl(&mut self, a: u64, n: u64) -> R<u64> {
            assert!(n < 64);
            Ok(a << n)
        }
        fn shr(&mut self, a: u64, n: u64) -> R<u64> {
            assert!(n < 64);
            Ok(a >> n)
        }
        fn clz(&mut self, a: u64) -> R<u64> {
            Ok((a | 1).leading_zeros() as u64)
        }
        fn eq(&mut self, a: u64, b: u64) -> R<bool> {
            Ok(a == b)
        }
        fn lt(&mut self, a: u64, b: u64) -> R<bool> {
            Ok(a < b)
        }
        fn sel(&mut self, c: bool, a: u64, b: u64) -> R<u64> {
            Ok(if c { a } else { b })
        }
        fn all(&mut self, a: bool, b: bool) -> R<bool> {
            Ok(a && b)
        }
        fn any(&mut self, a: bool, b: bool) -> R<bool> {
            Ok(a || b)
        }
        fn not(&mut self, a: bool) -> R<bool> {
            Ok(!a)
        }
    }

    fn same(got: u64, want: f64, what: &dyn Fn() -> String) {
        let ok = if want.is_nan() { f64::from_bits(got).is_nan() } else { got == want.to_bits() };
        assert!(ok, "{}: {got:#x}, wanted {:#x}", what(), want.to_bits());
    }

    /// Every step against Rust's own doubles: the edges with each other, and random values, with
    /// exponents near each other (cancellation) and at the ends of the range.
    #[test]
    fn the_steps_agree_with_the_cpus_doubles() {
        let c = &mut Cpu;
        let mut edges: Vec<u64> = vec![0, 1, 2, FRAC, 1 << 52, (1 << 52) + 1, INF - 1, INF, QNAN, INF + 1];
        for x in [1.0, 1.5, 2.0, 3.0, 0.1, 1.0 / 3.0, 0.5, 4294967295.0, 4294967296.0, 2147483647.0, 2147483648.0, 2147483648.5, 2147483649.0, 4503599627370495.5, 4503599627370496.0, 1e-300, 1e300, 1e-160, 1e160, 0.99999999999999988, 1.0000000000000002] {
            edges.push(f64::to_bits(x));
        }
        edges.extend(edges.clone().iter().map(|x| x ^ SIGN));
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let two = |c: &mut Cpu, x: u64, y: u64| {
            let (a, b) = (f64::from_bits(x), f64::from_bits(y));
            let w = || format!("{x:#x} and {y:#x}");
            same(fma(c, x, 1f64.to_bits(), y).unwrap(), a + b, &w);
            same(fma(c, x, y, (x ^ y) & SIGN).unwrap(), a * b, &w);
            let (lt, eq, nan) = compare(c, x, y).unwrap();
            assert_eq!(nan, a.is_nan() || b.is_nan(), "{}", w());
            if !nan {
                assert_eq!((lt, eq), (a < b, a == b), "{}", w());
            }
            for max in [false, true] {
                let r = f64::from_bits(min_max(c, x, y, max).unwrap());
                let want = if max { a.max(b) } else { a.min(b) };
                assert!(r == want || (a.is_nan() && b.is_nan() && r.is_nan()), "{}", w());
            }
        };
        let one = |c: &mut Cpu, x: u64| {
            let a = f64::from_bits(x);
            let w = || format!("{x:#x}");
            same(rcp(c, x).unwrap(), 1.0 / a, &w);
            same(trunc(c, x).unwrap(), a.trunc(), &w);
            assert_eq!(to_int(c, x, true).unwrap(), a as i32 as u32 as u64, "{}", w());
            assert_eq!(to_int(c, x, false).unwrap(), a as u32 as u64, "{}", w());
            let y = x as u32;
            same(from_f32(c, y as u64).unwrap(), f32::from_bits(y) as f64, &w);
            same(from_int(c, y as u64, true).unwrap(), y as i32 as f64, &w);
            same(from_int(c, y as u64, false).unwrap(), y as f64, &w);
        };
        let three = |c: &mut Cpu, x: u64, y: u64, z: u64| {
            let want = f64::from_bits(x).mul_add(f64::from_bits(y), f64::from_bits(z));
            same(fma(c, x, y, z).unwrap(), want, &|| format!("{x:#x} * {y:#x} + {z:#x}"));
        };
        for &x in &edges {
            one(c, x);
            for &y in &edges {
                two(c, x, y);
                for &z in &edges {
                    three(c, x, y, z);
                }
            }
        }
        for v in [0u32, 1, 0x7F_FFFF, 0x80_0000, 0x7F80_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFF80_0000, u32::MAX] {
            one(c, v as u64);
        }
        let mut ran = 0;
        for k in 0..200_000u64 {
            ran += 1;
            let (x, y, z) = (rnd(), rnd(), rnd());
            one(c, x);
            two(c, x, y);
            three(c, x, y, z);
            // Exponents within a few of each other, fractions of few bits every other time.
            let near = |v: u64, d: u64| {
                let f = if k & 1 == 0 { v & FRAC } else { v & FRAC & !0 << (v >> 58).min(51) };
                v & SIGN | (d + (v >> 53) % 60) << 52 | f
            };
            one(c, near(x, 1000));
            two(c, near(x, 1000), near(y, 1000));
            three(c, near(x, 1000), near(y, 1000), near(z, 980));
            three(c, near(x, 500), near(y, 500), near(z, 1));
            // An addend next to the product's opposite: all but a few bits cancel.
            let (p, q) = (near(x, 1000), near(y, 1000));
            let m = -(f64::from_bits(p) * f64::from_bits(q));
            three(c, p, q, m.to_bits());
            three(c, p, q, m.to_bits().wrapping_add(z % 5).wrapping_sub(2));
        }
        assert_eq!(ran, 200_000);
    }
}
