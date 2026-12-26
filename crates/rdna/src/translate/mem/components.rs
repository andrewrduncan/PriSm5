//! Buffer formats: raw bits to components and back.

use super::*;

/// Correctly rounded raw / (2^width - 1), returned as f32 bits. The binary
/// fraction repeats the raw width-bit pattern. Normalise the first copy, then
/// repeat it far enough to obtain the 24-bit significand and its guard bit.
/// For a nonzero numerator there are always more nonzero bits after the guard,
/// so a set guard rounds up (there is no halfway case for the odd denominator).
/// This avoids approximate floating-point division and reciprocal folding.
fn unorm_bits(tr: &mut T, raw: Word, width: Word) -> R<Word> {
    let u = tr.t.u32;
    let zero = tr.u(0);
    let one = tr.u(1);
    let k7 = tr.u(7);
    let k8 = tr.u(8);
    let k23 = tr.u(23);
    let k31 = tr.u(31);
    let bias = tr.u(126);
    // raw | 1 also makes FindUMsb and the following shift defined for zero.
    let nonzero = e(tr.b.bitwise_or(u, None, raw, one))?;
    let msb = tr.glsl1(tr.t.i32, GLOp::FindUMsb, nonzero)?;
    let msb = tr.to_u(msb)?;
    let shift = e(tr.b.i_sub(u, None, k31, msb))?;
    let mut pattern = e(tr.b.shift_left_logical(u, None, raw, shift))?;
    for copies in [1, 2, 4, 8, 16] {
        let copies = tr.u(copies);
        let shift = e(tr.b.i_mul(u, None, width, copies))?;
        // A shift of 32 or more contributes no significant or guard bits.
        // Cap at 31 to avoid undefined SPIR-V shifts.
        let shift = tr.glsl2(u, GLOp::UMin, shift, k31)?;
        let next = e(tr.b.shift_right_logical(u, None, pattern, shift))?;
        pattern = e(tr.b.bitwise_or(u, None, pattern, next))?;
    }
    let significand = e(tr.b.shift_right_logical(u, None, pattern, k8))?;
    let guard = e(tr.b.shift_right_logical(u, None, pattern, k7))?;
    let guard = e(tr.b.bitwise_and(u, None, guard, one))?;
    let rounded = e(tr.b.i_add(u, None, significand, guard))?;
    // Adding the hidden significand bit (and a possible rounding carry) to
    // the exponent one below its actual value forms the IEEE representation.
    let exp = e(tr.b.i_add(u, None, bias, msb))?;
    let exp = e(tr.b.i_sub(u, None, exp, width))?;
    let exp = e(tr.b.shift_left_logical(u, None, exp, k23))?;
    let bits = e(tr.b.i_add(u, None, exp, rounded))?;
    let is_zero = e(tr.b.i_equal(tr.t.bool_, None, raw, zero))?;
    e(tr.b.select(u, None, is_zero, zero, bits))
}

/// Converts a raw component (`bits` wide) to a 32-bit register value.
pub(super) fn convert_component(tr: &mut T, raw: Word, bits_: u32, num: Num) -> R<Word> {
    let u = tr.t.u32;
    let f = tr.t.f32;
    let z = tr.u(0);
    let w = tr.u(bits_);
    let sext = |tr: &mut T| -> R<Word> { if bits_ == 32 { Ok(raw) } else { e(tr.b.bit_field_s_extract(u, None, raw, z, w)) } };
    Ok(match num {
        Num::Unorm => unorm_bits(tr, raw, w)?,
        Num::Srgb => {
            let x = e(tr.b.convert_u_to_f(f, None, raw))?;
            let k = tr.f(((1u64 << bits_) - 1) as f32);
            let r = e(tr.b.f_div(f, None, x, k))?;
            let r = if bits_ == 8 { srgb_to_linear(tr, r)? } else { r };
            tr.to_u(r)?
        }
        Num::Snorm => {
            let s = sext(tr)?;
            let si = tr.to_i(s)?;
            let x = e(tr.b.convert_s_to_f(f, None, si))?;
            let k = tr.f(((1u64 << (bits_ - 1)) - 1) as f32);
            let r = e(tr.b.f_div(f, None, x, k))?;
            let m1 = tr.f(-1.0);
            let r = tr.glsl2(f, GLOp::FMax, r, m1)?;
            tr.to_u(r)?
        }
        Num::Uscaled => {
            let x = e(tr.b.convert_u_to_f(f, None, raw))?;
            tr.to_u(x)?
        }
        Num::Sscaled => {
            let s = sext(tr)?;
            let si = tr.to_i(s)?;
            let x = e(tr.b.convert_s_to_f(f, None, si))?;
            tr.to_u(x)?
        }
        Num::Uint => raw,
        Num::Sint => sext(tr)?,
        Num::Float => match bits_ {
            32 => raw,
            16 => {
                let v = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, raw)?;
                let x = e(tr.b.composite_extract(f, None, v, [0]))?;
                tr.to_u(x)?
            }
            11 | 10 => {
                // Unsigned small float (5-bit exponent, 6/5-bit mantissa):
                // rebias into an f16 (same exponent bias) and convert.
                let mbits = bits_ - 5;
                let mmask = tr.u((1 << mbits) - 1);
                let man = e(tr.b.bitwise_and(u, None, raw, mmask))?;
                let ms = tr.u(mbits);
                let ex = e(tr.b.shift_right_logical(u, None, raw, ms))?;
                let sh = tr.u(10 - mbits);
                let man16 = e(tr.b.shift_left_logical(u, None, man, sh))?;
                let k10 = tr.u(10);
                let ex16 = e(tr.b.shift_left_logical(u, None, ex, k10))?;
                let h = e(tr.b.bitwise_or(u, None, ex16, man16))?;
                let v = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, h)?;
                let x = e(tr.b.composite_extract(f, None, v, [0]))?;
                tr.to_u(x)?
            }
            _ => {
                tr.warn(format!("float buffer component of {bits_} bits unsupported"));
                raw
            }
        },
    })
}

pub(super) fn srgb_to_linear(tr: &mut T, c: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let k = tr.f(0.04045);
    let lin = {
        let d = tr.f(12.92);
        e(tr.b.f_div(f, None, c, d))?
    };
    let pw = {
        let a = tr.f(0.055);
        let s = e(tr.b.f_add(f, None, c, a))?;
        let d = tr.f(1.055);
        let q = e(tr.b.f_div(f, None, s, d))?;
        let g = tr.f(2.4);
        tr.glsl2(f, GLOp::Pow, q, g)?
    };
    let small = e(tr.b.f_ord_less_than_equal(bt, None, c, k))?;
    e(tr.b.select(f, None, small, lin, pw))
}

/// Loads and converts a formatted element: returns 4 register values.
pub(super) fn load_formatted(tr: &mut T, var: Word, addr: Word, fmt: u16) -> R<[Word; 4]> {
    let Some(fm) = format::gfx10(fmt).filter(|f| !f.block && f.components() > 0) else {
        if fmt != 0 {
            tr.warn(format!("buffer format {fmt} unsupported"));
        }
        // FORMAT_INVALID reads return zero.
        let z = tr.u(0);
        return Ok([z, z, z, z]);
    };
    let u = tr.t.u32;
    let size = fm.bytes();
    let ndw = size.div_ceil(4);
    let dws = if size == 8 || size == 16 {
        load_dwords(tr, var, addr, ndw, Bytes::Always)?
    } else {
        let mut dws = Vec::new();
        for k in 0..ndw {
            let off = tr.u(k * 4);
            let a = e(tr.b.i_add(u, None, addr, off))?;
            dws.push(load_bytes(tr, var, a, size.min(4))?);
        }
        dws
    };
    let one_f = tr.u(1.0f32.to_bits());
    let one_i = tr.u(1);
    let z = tr.u(0);
    let mut out = [z, z, z, if fm.num.is_float() { one_f } else { one_i }];
    let mut bo = 0u32;
    for (c, &bw) in fm.bits.iter().enumerate() {
        let bw = bw as u32;
        if bw == 0 {
            break;
        }
        let dw = dws[(bo / 32) as usize];
        let raw = if bw == 32 {
            dw
        } else {
            let o = tr.u(bo % 32);
            let w = tr.u(bw);
            e(tr.b.bit_field_u_extract(u, None, dw, o, w))?
        };
        out[c] = convert_component(tr, raw, bw, fm.num)?;
        bo += bw;
    }
    Ok(out)
}

/// Round a clamped unsigned normalized value after multiplication by 2^w-1.
/// Multiplication by the supplied power of two is exact. Write x * (2^w-1)
/// as floor(x * 2^w) + (fract(x * 2^w) - x). A rounding boundary is crossed
/// when the fraction differs from x by more than one half (or at a tie
/// when the integer part is odd). Subtract one half from the larger value
/// before comparing, which is exact by Sterbenz's lemma at the boundary.
/// This avoids rounding the original product to a float before rounding it
/// to an integer, which can turn a just-below-halfway value into a tie.
fn pack_unorm(tr: &mut T, v: Word, power_of_two: Word) -> R<Word> {
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let zero = tr.u(0);
    let one = tr.u(1);
    let f0 = tr.f(0.0);
    let f1 = tr.f(1.0);
    let half = tr.f(0.5);
    let x = tr.to_f(v)?;
    let x = tr.glsl3(f, GLOp::NClamp, x, f0, f1)?;
    let scaled = e(tr.b.f_mul(f, None, x, power_of_two))?;
    let integral = tr.glsl1(f, GLOp::Floor, scaled)?;
    let fraction = e(tr.b.f_sub(f, None, scaled, integral))?;
    let base = e(tr.b.convert_f_to_u(u, None, integral))?;
    let odd = e(tr.b.bitwise_and(u, None, base, one))?;
    let odd = e(tr.b.i_not_equal(bt, None, odd, zero))?;
    let crosses = |tr: &mut T, a: Word, b: Word| -> R<Word> {
        let a = e(tr.b.f_sub(f, None, a, half))?;
        let greater = e(tr.b.f_ord_greater_than(bt, None, a, b))?;
        let equal = e(tr.b.f_ord_equal(bt, None, a, b))?;
        let tie = e(tr.b.logical_and(bt, None, equal, odd))?;
        let crossed = e(tr.b.logical_or(bt, None, greater, tie))?;
        e(tr.b.select(u, None, crossed, one, zero))
    };
    let up = crosses(tr, fraction, x)?;
    let down = crosses(tr, x, fraction)?;
    let rounded = e(tr.b.i_add(u, None, base, up))?;
    e(tr.b.i_sub(u, None, rounded, down))
}

/// Converts a register value to a raw component (`bits` wide).
pub(super) fn pack_component(tr: &mut T, v: Word, bits_: u32, num: Num) -> R<Word> {
    let u = tr.t.u32;
    let f = tr.t.f32;
    let mask = tr.u(if bits_ >= 32 { u32::MAX } else { (1u32 << bits_) - 1 });
    let r = match num {
        // (USCALED / SSCALED store as UNORM / SNORM do: 1.0 is the largest value, on the
        // hardware as AnyPS5's FormattedStore execution test has it.)
        Num::Unorm => {
            let power_of_two = tr.f((1u64 << bits_) as f32);
            pack_unorm(tr, v, power_of_two)?
        }
        Num::Srgb | Num::Snorm | Num::Uscaled | Num::Sscaled => {
            let num = match num {
                Num::Uscaled => Num::Unorm,
                Num::Sscaled => Num::Snorm,
                n => n,
            };
            let x = tr.to_f(v)?;
            let (lo, k) = if num == Num::Snorm { (-1.0, ((1u64 << (bits_ - 1)) - 1) as f32) } else { (0.0, ((1u64 << bits_) - 1) as f32) };
            let lo = tr.f(lo);
            let one = tr.f(1.0);
            let c = tr.glsl3(f, GLOp::NClamp, x, lo, one)?;
            // A NaN converts to 0 on the hardware (the D3D rule); NClamp gives the lower
            // bound, which is that 0 for UNORM but -1 for SNORM.
            let c = if num == Num::Snorm {
                let n = crate::translate::alu::nan_bits(tr, x)?;
                let z = tr.f(0.0);
                e(tr.b.select(f, None, n, z, c))?
            } else {
                c
            };
            let kk = tr.f(k);
            let s = e(tr.b.f_mul(f, None, c, kk))?;
            let rn = tr.glsl1(f, GLOp::RoundEven, s)?;
            let i = e(tr.b.convert_f_to_s(tr.t.i32, None, rn))?;
            tr.to_u(i)?
        }
        // Integers saturate to the width (unsigned / signed).
        Num::Uint if bits_ < 32 => tr.glsl2(u, GLOp::UMin, v, mask)?,
        Num::Sint if bits_ < 32 => {
            let i32t = tr.t.i32;
            let vi = tr.to_i(v)?;
            let hi = tr.i(((1i64 << (bits_ - 1)) - 1) as i32);
            let lo = tr.i((-(1i64 << (bits_ - 1))) as i32);
            let si = tr.glsl3(i32t, GLOp::SClamp, vi, lo, hi)?;
            tr.to_u(si)?
        }
        Num::Uint | Num::Sint => v,
        Num::Float => match bits_ {
            32 => v,
            16 => {
                let x = tr.to_f(v)?;
                crate::translate::alu::f_to_half_sat(tr, x)?
            }
            _ => {
                tr.warn(format!("float buffer store component of {bits_} bits unsupported"));
                v
            }
        },
    };
    e(tr.b.bitwise_and(u, None, r, mask))
}

/// Packs `n` register values per format and stores the element.
pub(super) fn store_formatted(tr: &mut T, var: Word, addr: Word, vals: &[Word], fmt: u16, bytes: Bytes) -> R<()> {
    let Some(fm) = format::gfx10(fmt).filter(|f| !f.block && f.components() > 0) else {
        tr.warn(format!("formatted store of format {fmt} unsupported"));
        return Ok(());
    };
    let u = tr.t.u32;
    let size = fm.bytes();
    let ndw = size.div_ceil(4) as usize;
    let mut dws: Vec<Word> = (0..ndw).map(|_| tr.u(0)).collect();
    let mut bo = 0u32;
    for (c, &bw) in fm.bits.iter().enumerate() {
        let bw = bw as u32;
        if bw == 0 || c >= vals.len() {
            break;
        }
        let raw = pack_component(tr, vals[c], bw, fm.num)?;
        let sh = tr.u(bo % 32);
        let placed = e(tr.b.shift_left_logical(u, None, raw, sh))?;
        let k = (bo / 32) as usize;
        dws[k] = e(tr.b.bitwise_or(u, None, dws[k], placed))?;
        bo += bw;
    }
    if size >= 4 {
        store_dwords(tr, var, addr, &dws, bytes)
    } else {
        store_bytes(tr, var, addr, dws[0], size)
    }
}

/// `FORMAT_RT`: packs `vals` per the format the V# names when the program
/// runs (`rt_format_entry`'s table, as `load_formatted_rt` reads it: each
/// component converted by the format's class to its width, placed at its
/// offset) and stores the element in the size the table gives (1, 2, 4, 8,
/// 12 or 16 bytes), marking those bytes for resource `r`. A format outside
/// the table stores nothing, as FORMAT_INVALID does. Call inside the
/// store's active-lanes block.
pub(super) fn store_formatted_rt(tr: &mut T, var: Word, addr: Word, vals: &[Word], r: usize) -> R<()> {
    let (Some(w3), Some(table)) = (tr.rt_word3, tr.fmt_table) else { return Err("a run-time format store without its V# or table".into()) };
    let (u, f, bt, i32t) = (tr.t.u32, tr.t.f32, tr.t.bool_, tr.t.i32);
    let c = |tr: &mut T, v: u32| tr.u(v);
    let (k12, k7f) = (c(tr, 12), c(tr, 0x7F));
    let id = e(tr.b.shift_right_logical(u, None, w3, k12))?;
    let id = e(tr.b.bitwise_and(u, None, id, k7f))?;
    let pt = tr.b.type_pointer(None, StorageClass::Private, u);
    let p = e(tr.b.access_chain(pt, None, table, [id]))?;
    let ent = e(tr.b.load(u, None, p, None, []))?;
    let (k63, k7, k24, k31, k1, k3, z) = (c(tr, 63), c(tr, 7), c(tr, 24), c(tr, 31), c(tr, 1), c(tr, 3), c(tr, 0));
    let class = e(tr.b.shift_right_logical(u, None, ent, k24))?;
    let class = e(tr.b.bitwise_and(u, None, class, k7))?;
    let valid = e(tr.b.shift_right_logical(u, None, ent, k31))?;
    let valid = e(tr.b.i_not_equal(bt, None, valid, z))?;
    let is = |tr: &mut T, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_equal(bt, None, class, kk))
    };
    let cl: Vec<Word> = (0..7).map(|k| is(tr, k)).collect::<R<_>>()?;
    // Widths and offsets (bits), the element's bytes.
    let mut w = [z; 4];
    let mut o = [z; 4];
    for k in 0..4 {
        let sh = c(tr, 6 * k as u32);
        let x = e(tr.b.shift_right_logical(u, None, ent, sh))?;
        w[k] = e(tr.b.bitwise_and(u, None, x, k63))?;
        if k > 0 {
            o[k] = e(tr.b.i_add(u, None, o[k - 1], w[k - 1]))?;
        }
    }
    let bits_ = e(tr.b.i_add(u, None, o[3], w[3]))?;
    let bytes = e(tr.b.shift_right_logical(u, None, bits_, k3))?;
    let (f0, fm1, f1) = (tr.f(0.0), tr.f(-1.0), tr.f(1.0));
    let (k32, all, k16, k5) = (c(tr, 32), c(tr, u32::MAX), c(tr, 16), c(tr, 5));
    let kj: Vec<Word> = (0..4).map(|j| c(tr, j)).collect();
    let mut dws = [z; 4];
    for (k, &v) in vals.iter().enumerate().take(4) {
        let wk = w[k];
        // The component's mask: (1 << w) - 1, all bits at 32 (no shift by
        // 32), none at 0.
        let wide = e(tr.b.u_greater_than_equal(bt, None, wk, k32))?;
        let ws = e(tr.b.bitwise_and(u, None, wk, k31))?;
        let one_sh = e(tr.b.shift_left_logical(u, None, k1, ws))?;
        let m = e(tr.b.i_sub(u, None, one_sh, k1))?;
        let mask = e(tr.b.select(u, None, wide, all, m))?;
        // UNORM: clamp(x, 0, 1) * (2^w - 1); SNORM: clamp(x, -1, 1) *
        // (2^(w-1) - 1); rounded to even, as `pack_component`.
        let x = tr.to_f(v)?;
        let umax = e(tr.b.convert_u_to_f(f, None, mask))?;
        let wm1 = e(tr.b.i_sub(u, None, wk, k1))?;
        let wm1 = e(tr.b.bitwise_and(u, None, wm1, k31))?;
        let half = e(tr.b.shift_left_logical(u, None, k1, wm1))?;
        let half = e(tr.b.i_sub(u, None, half, k1))?;
        let smax = e(tr.b.convert_u_to_f(f, None, half))?;
        let un = tr.glsl3(f, GLOp::NClamp, x, f0, f1)?;
        let un = e(tr.b.f_mul(f, None, un, umax))?;
        let un = tr.glsl1(f, GLOp::RoundEven, un)?;
        let un = e(tr.b.convert_f_to_s(i32t, None, un))?;
        let un = tr.to_u(un)?;
        let unorm_power = e(tr.b.i_add(u, None, mask, k1))?;
        let unorm_power = e(tr.b.convert_u_to_f(f, None, unorm_power))?;
        let exact_unorm = pack_unorm(tr, v, unorm_power)?;
        let sn = tr.glsl3(f, GLOp::NClamp, x, fm1, f1)?;
        // (A NaN to 0, not NClamp's -1: the hardware's rule, as `pack_component`.)
        let nx = crate::translate::alu::nan_bits(tr, x)?;
        let sn = e(tr.b.select(f, None, nx, f0, sn))?;
        let sn = e(tr.b.f_mul(f, None, sn, smax))?;
        let sn = tr.glsl1(f, GLOp::RoundEven, sn)?;
        let sn = e(tr.b.convert_f_to_s(i32t, None, sn))?;
        let sn = tr.to_u(sn)?;
        // UINT / SINT saturate to the width (unsigned / signed); USCALED / SSCALED store as
        // UNORM / SNORM do (`pack_component`).
        let ui = tr.glsl2(u, GLOp::UMin, v, mask)?;
        let vi = tr.to_i(v)?;
        // [-2^(w-1), 2^(w-1) - 1]: the low bound is !half.
        let shi = tr.to_i(half)?;
        let slo = e(tr.b.not(i32t, None, shi))?;
        let si = tr.glsl3(i32t, GLOp::SClamp, vi, slo, shi)?;
        let si = tr.to_u(si)?;
        let h = crate::translate::alu::f_to_half_sat(tr, x)?;
        let is16 = e(tr.b.i_equal(bt, None, wk, k16))?;
        let fl = e(tr.b.select(u, None, is16, h, v))?;
        // By the class (0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5
        // SINT, 6 FLOAT).
        let mut raw = v;
        for (kc, val) in [(0usize, exact_unorm), (1, sn), (2, un), (3, sn), (4, ui), (5, si), (6, fl)] {
            raw = e(tr.b.select(u, None, cl[kc], val, raw))?;
        }
        let raw = e(tr.b.bitwise_and(u, None, raw, mask))?;
        // Placed at its offset in its dword (the table keeps components
        // inside one dword).
        let bit = e(tr.b.bitwise_and(u, None, o[k], k31))?;
        let di = e(tr.b.shift_right_logical(u, None, o[k], k5))?;
        let placed = e(tr.b.shift_left_logical(u, None, raw, bit))?;
        for (j, dw) in dws.iter_mut().enumerate() {
            let at = e(tr.b.i_equal(bt, None, di, kj[j]))?;
            let add = e(tr.b.select(u, None, at, placed, z))?;
            *dw = e(tr.b.bitwise_or(u, None, *dw, add))?;
        }
    }
    let two = tr.u(2);
    let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
    for size in [1u32, 2, 4, 8, 12, 16] {
        let ks = tr.u(size);
        let at = e(tr.b.i_equal(bt, None, bytes, ks))?;
        let at = e(tr.b.logical_and(bt, None, valid, at))?;
        let dw = dws;
        tr.guarded(at, &mut |tr| {
            if size >= 4 {
                store_dwords(tr, var, addr, &dw[..(size / 4) as usize], Bytes::Never)?;
                mark_dwords(tr, r, d0, size / 4)
            } else {
                store_bytes(tr, var, addr, dw[0], size)?;
                mark_bytes(tr, r, addr, size)
            }
        })?;
    }
    Ok(())
}

/// Applies V# DST_SEL to formatted-load results.
/// `FORMAT_RT`: the `n` outputs of a formatted load of the format the V#
/// names when the program runs, decoded through `rt_format_entry`'s table:
/// each output takes the component its DST_SEL names (word 3 bits 0-11: 0
/// zero, 1 one, 4-7 component X-W, else its own), loads the dword holding
/// it and converts it by the format's class. A format outside the table
/// reads zero, as FORMAT_INVALID does.
pub(super) fn load_formatted_rt(tr: &mut T, var: Word, addr: Word, n: usize) -> R<[Word; 4]> {
    let (Some(w3), Some(table)) = (tr.rt_word3, tr.fmt_table) else { return Err("a run-time format access without its V# or table".into()) };
    let (u, f32t, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let c = |tr: &mut T, v: u32| tr.u(v);
    let (k12, k7f) = (c(tr, 12), c(tr, 0x7F));
    let id = e(tr.b.shift_right_logical(u, None, w3, k12))?;
    let id = e(tr.b.bitwise_and(u, None, id, k7f))?;
    let pt = tr.b.type_pointer(None, StorageClass::Private, u);
    let p = e(tr.b.access_chain(pt, None, table, [id]))?;
    let ent = e(tr.b.load(u, None, p, None, []))?;
    let (k63, k7, k24, k31, k5, k3, k4, z) = (c(tr, 63), c(tr, 7), c(tr, 24), c(tr, 31), c(tr, 5), c(tr, 3), c(tr, 4), c(tr, 0));
    let class = e(tr.b.shift_right_logical(u, None, ent, k24))?;
    let class = e(tr.b.bitwise_and(u, None, class, k7))?;
    let valid = e(tr.b.shift_right_logical(u, None, ent, k31))?;
    let valid = e(tr.b.i_not_equal(bt, None, valid, z))?;
    let is = |tr: &mut T, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_equal(bt, None, class, kk))
    };
    let (one_f, one_i) = (c(tr, 1.0f32.to_bits()), c(tr, 1));
    // The class's traits: signed (SNORM, SSCALED, SINT), normalized (UNORM,
    // SNORM), integer (UINT, SINT), float.
    let cl: Vec<Word> = (0..7).map(|k| is(tr, k)).collect::<R<_>>()?;
    let any = |tr: &mut T, ks: &[usize]| -> R<Word> {
        let mut x = cl[ks[0]];
        for &k in &ks[1..] {
            x = e(tr.b.logical_or(bt, None, x, cl[k]))?;
        }
        Ok(x)
    };
    let signed = any(tr, &[1, 3, 5])?;
    let norm = any(tr, &[0, 1])?;
    let int_class = any(tr, &[4, 5])?;
    let float_class = cl[6];
    let one = e(tr.b.select(u, None, int_class, one_i, one_f))?;
    // Widths and their offsets.
    let mut w = [z; 4];
    let mut o = [z; 4];
    for k in 0..4 {
        let sh = c(tr, 6 * k as u32);
        let x = e(tr.b.shift_right_logical(u, None, ent, sh))?;
        w[k] = e(tr.b.bitwise_and(u, None, x, k63))?;
        if k > 0 {
            o[k] = e(tr.b.i_add(u, None, o[k - 1], w[k - 1]))?;
        }
    }
    let mut out = [z; 4];
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let sh = c(tr, 3 * k as u32);
        let sel = e(tr.b.shift_right_logical(u, None, w3, sh))?;
        let sel = e(tr.b.bitwise_and(u, None, sel, k7))?;
        // The source component: sel 4-7 names X-W, other values this one.
        let named = e(tr.b.u_greater_than_equal(bt, None, sel, k4))?;
        let m4 = e(tr.b.i_sub(u, None, sel, k4))?;
        let kk = c(tr, k as u32);
        let comp = e(tr.b.select(u, None, named, m4, kk))?;
        let (mut wc, mut oc) = (w[0], o[0]);
        for j in 1..4 {
            let kj = c(tr, j as u32);
            let at = e(tr.b.i_equal(bt, None, comp, kj))?;
            wc = e(tr.b.select(u, None, at, w[j], wc))?;
            oc = e(tr.b.select(u, None, at, o[j], oc))?;
        }
        // Its dword (the table keeps components inside one; the first
        // from the element's byte address, a 1- or 2-byte element in its
        // low bits) and bits.
        let di = e(tr.b.shift_right_logical(u, None, oc, k5))?;
        let four = c(tr, 4);
        let dbytes = e(tr.b.i_mul(u, None, di, four))?;
        let a = e(tr.b.i_add(u, None, addr, dbytes))?;
        let dw = load_bytes(tr, var, a, 4)?;
        let bit = e(tr.b.bitwise_and(u, None, oc, k31))?;
        let raw = e(tr.b.bit_field_u_extract(u, None, dw, bit, wc))?;
        // (Sign-extended in a u32: the base's type; ConvertSToF reads it
        // as signed.)
        let sxu = e(tr.b.bit_field_s_extract(u, None, dw, bit, wc))?;
        let xi = e(tr.b.select(u, None, signed, sxu, raw))?;
        let fu = e(tr.b.convert_u_to_f(f32t, None, raw))?;
        let fs = e(tr.b.convert_s_to_f(f32t, None, sxu))?;
        let xf = e(tr.b.select(f32t, None, signed, fs, fu))?;
        // Normalized: over 2^w - 1 (2^(w-1) - 1 signed; w 32 kept in
        // range), SNORM's -2^(w-1) clamped to -1.
        let k32 = c(tr, 32);
        let full = e(tr.b.u_greater_than_equal(bt, None, wc, k32))?;
        let one_u = c(tr, 1);
        let p2 = e(tr.b.shift_left_logical(u, None, one_u, wc))?;
        let maxu = e(tr.b.i_sub(u, None, p2, one_u))?;
        let all = c(tr, u32::MAX);
        let maxu = e(tr.b.select(u, None, full, all, maxu))?;
        let maxs = e(tr.b.shift_right_logical(u, None, maxu, one_u))?;
        let scale = e(tr.b.select(u, None, signed, maxs, maxu))?;
        let scale = e(tr.b.convert_u_to_f(f32t, None, scale))?;
        let nf = e(tr.b.f_div(f32t, None, xf, scale))?;
        let m1 = tr.f(-1.0);
        let nf = tr.glsl2(f32t, GLOp::FMax, nf, m1)?;
        // FLOAT: 16 or 32 bits (the table has no other width).
        let k16 = c(tr, 16);
        let half = e(tr.b.i_equal(bt, None, wc, k16))?;
        let h = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, raw)?;
        let h = e(tr.b.composite_extract(f32t, None, h, [0]))?;
        let hu = tr.to_u(h)?;
        let flt = e(tr.b.select(u, None, half, hu, raw))?;
        let nf = tr.to_u(nf)?;
        let unorm = unorm_bits(tr, raw, wc)?;
        let nf = e(tr.b.select(u, None, cl[0], unorm, nf))?;
        let xf = tr.to_u(xf)?;
        let v = e(tr.b.select(u, None, norm, nf, xf))?;
        let v = e(tr.b.select(u, None, int_class, xi, v))?;
        let v = e(tr.b.select(u, None, float_class, flt, v))?;
        // An absent component: 0, the fourth one.
        let absent = e(tr.b.i_equal(bt, None, wc, z))?;
        let w_comp = e(tr.b.i_equal(bt, None, comp, k3))?;
        let dflt = e(tr.b.select(u, None, w_comp, one, z))?;
        let v = e(tr.b.select(u, None, absent, dflt, v))?;
        let v = e(tr.b.select(u, None, valid, v, z))?;
        // DST_SEL 0 and 1.
        let is1 = e(tr.b.i_equal(bt, None, sel, one_u))?;
        let v = e(tr.b.select(u, None, is1, one, v))?;
        let is0 = e(tr.b.i_equal(bt, None, sel, z))?;
        *slot = e(tr.b.select(u, None, is0, z, v))?;
    }
    Ok(out)
}

pub(super) fn apply_dst_sel(tr: &mut T, v: [Word; 4], dst_sel: u16, float: bool) -> [Word; 4] {
    let one = if float { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
    let z = tr.u(0);
    let mut out = v;
    for (c, o) in out.iter_mut().enumerate() {
        let sel = (dst_sel >> (c * 3)) & 7;
        *o = match sel {
            0 => z,
            1 => one,
            4..=7 => v[(sel - 4) as usize],
            _ => v[c],
        };
    }
    out
}
