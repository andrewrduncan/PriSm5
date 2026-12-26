//! Where a hull program puts its outputs in its threadgroup's off-chip slot, read from its code.
//!
//! A merged LS-HS program writes its patches' control points and constants to the off-chip ring
//! with buffer stores whose scalar offset is the threadgroup's slot (s2 of the merged stage) and
//! whose address is a function of the relative patch id (v1[7:0]) and the control point id
//! (v1[12:8]). Compilers lay a slot out from both ends (one hull program: 640 bytes of control
//! points a patch from the start, 96 bytes of constants a patch from 0x8000 down), so how many
//! patches fit one slot depends on the program. [`layout`] follows those addresses as
//! `a * rel + b * cp + c` through the integer arithmetic compilers use for them, and
//! [`Layout::fits`] gives the most patches a slot keeps apart.

use crate::{Enc, Ext, Inst, OP_LITERAL, OP_VGPR0};

/// An address as a function of the relative patch id and the control point id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aff {
    pub rel: i64,
    pub cp: i64,
    pub c: i64,
}

impl Aff {
    const fn k(c: i64) -> Aff {
        Aff { rel: 0, cp: 0, c }
    }
    fn add(self, o: Aff) -> Aff {
        Aff { rel: self.rel + o.rel, cp: self.cp + o.cp, c: self.c + o.c }
    }
    fn scale(self, k: i64) -> Aff {
        Aff { rel: self.rel * k, cp: self.cp * k, c: self.c * k }
    }
    fn konst(self) -> Option<i64> {
        (self.rel == 0 && self.cp == 0).then_some(self.c)
    }
}

/// What a register holds as far as [`layout`] follows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    /// The merged stage's v1 as it came in: rel | cp << 8.
    Ids,
    Aff(Aff),
}

/// One store to the slot: its first byte at `at` + `size`, for every patch and control point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    pub at: Aff,
    pub size: u32,
}

/// The slot's stores of a hull program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub stores: Vec<Store>,
    /// Stores to the slot whose address this does not follow.
    pub unknown: u32,
    /// The first of them (its byte offset in its half), for the log.
    pub first_unknown: Option<u32>,
}

/// The slot's stores of a merged program's two halves, each read from its own start with the ids
/// in v1 (the back half reads them there; the front half's later use of v1 does not reach it). The
/// front half is read up to its jump to the back half (`s_setpc_b64`) or its end: what follows in
/// memory is not its code.
pub fn layout_of_halves(front: &[Inst], back: Option<&[Inst]>, slot_sgpr: u16) -> Layout {
    let end = front.iter().position(|i| matches!(i.name(), Some("s_setpc_b64" | "s_endpgm"))).map_or(front.len(), |k| k + 1);
    let mut l = layout(&front[..end], slot_sgpr);
    if let Some(b) = back {
        let m = layout(b, slot_sgpr);
        l.stores.extend(m.stores);
        l.first_unknown = l.first_unknown.or(m.first_unknown);
        l.unknown += m.unknown;
    }
    l
}

impl Layout {
    /// The most patches (at most `max`) whose stores stay within a slot of `slot` bytes and do not
    /// meet: the stores that move up with the patch id end below those that move down. `None`
    /// where an address is not known or not even one patch fits.
    pub fn fits(&self, max: u32, out_cp: u32, slot: u64) -> Option<u32> {
        if self.unknown != 0 || self.stores.is_empty() || max == 0 {
            return None;
        }
        let ok = |p: u32| -> bool {
            let (mut up_end, mut down_start) = (0i64, i64::MAX);
            for s in &self.stores {
                let span = |k: i64, n: u32| if k < 0 { (k * (n as i64 - 1), 0) } else { (0, k * (n as i64 - 1)) };
                let (rl, rh) = span(s.at.rel, p);
                let (cl, ch) = span(s.at.cp, out_cp.max(1));
                let lo = s.at.c + rl + cl;
                let hi = s.at.c + rh + ch + s.size as i64;
                if lo < 0 || hi > slot as i64 {
                    return false;
                }
                if s.at.rel > 0 {
                    up_end = up_end.max(hi);
                } else if s.at.rel < 0 {
                    down_start = down_start.min(lo);
                }
            }
            up_end <= down_start
        };
        if !ok(1) {
            return None;
        }
        // (`ok` holds for every count below one it holds for.)
        let (mut lo, mut hi) = (1, max);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if ok(mid) { lo = mid } else { hi = mid - 1 }
        }
        Some(lo)
    }
}

fn store_bytes(name: &str) -> Option<u32> {
    let n = name.strip_prefix("buffer_store_").or_else(|| name.strip_prefix("tbuffer_store_"))?;
    Some(match n {
        "byte" | "format_d16_x" => 1,
        "short" | "format_x" | "dword" | "format_d16_xy" => 4,
        "dwordx2" | "format_xy" => 8,
        "dwordx3" | "format_xyz" => 12,
        "dwordx4" | "format_xyzw" => 16,
        _ if n.starts_with("byte") => 1,
        _ if n.starts_with("short") => 2,
        _ => 16,
    })
}

/// The slot's stores of a merged LS-HS program (its halves in order), the slot offset in SGPR
/// `slot_sgpr` (2) and the ids in v1. Registers are followed in program order: a value written on
/// one path and read on another is taken as the last written, and anything else as unknown.
pub fn layout(code: &[Inst], slot_sgpr: u16) -> Layout {
    let mut v: [Option<Val>; 256] = [None; 256];
    let mut s: [Option<i64>; 128] = [None; 128];
    v[1] = Some(Val::Ids);
    let mut out = Layout::default();
    for ins in code {
        let Some(name) = ins.name() else { continue };
        match ins.enc {
            Enc::Sop1 | Enc::Sopk | Enc::Sop2 => {
                let d = ins.sdst() as usize;
                let val = match (ins.enc, name) {
                    (Enc::Sopk, "s_movk_i32") => Some(ins.simm16() as i16 as i64),
                    (Enc::Sop1, "s_mov_b32") => sconst(ins, ins.ssrc0(), &s),
                    _ => None,
                };
                if d < 128 {
                    s[d] = val;
                    if name.ends_with("_b64") && d + 1 < 128 {
                        s[d + 1] = None;
                    }
                }
            }
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => {
                let d = ins.vdst() as usize;
                let val = valu(ins, name, &v, &s);
                if ins.enc == Enc::Vop3 && crate::vop3_kind(ins.op) == crate::Vop3Kind::FromVopc {
                    continue;
                }
                if d < 256 {
                    v[d] = val;
                }
            }
            Enc::Mubuf | Enc::Mtbuf => {
                if let Some(size) = store_bytes(name) {
                    if ins.buf_soffset() != slot_sgpr {
                        continue;
                    }
                    let at = if ins.buf_idxen() {
                        None
                    } else if ins.buf_offen() {
                        match v[ins.buf_vaddr() as usize] {
                            Some(Val::Aff(a)) => Some(a),
                            _ => None,
                        }
                    } else {
                        Some(Aff::k(0))
                    };
                    match at {
                        Some(a) => out.stores.push(Store { at: a.add(Aff::k(ins.buf_offset() as i64)), size }),
                        None => {
                            out.unknown += 1;
                            out.first_unknown.get_or_insert(ins.pc);
                        }
                    }
                } else if !name.contains("store") && !name.contains("atomic") || name.contains("_rtn") || ins.glc() && name.contains("atomic") {
                    forget(&mut v, ins.vdst(), written_dwords(ins, name));
                }
            }
            Enc::Smem => {
                let d = ins.sdst() as usize;
                for k in 0..16 {
                    if d + k < 128 {
                        s[d + k] = None;
                    }
                }
            }
            Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Mimg | Enc::Vop3p | Enc::Vintrp => {
                if !name.contains("store") && !name.contains("write") || name.contains("_rtn") {
                    forget(&mut v, ins.vdst(), written_dwords(ins, name));
                }
            }
            _ => {}
        }
    }
    out
}

/// VGPRs `n` from `d` on hold values this does not follow.
fn forget(v: &mut [Option<Val>; 256], d: u16, n: usize) {
    for k in 0..n {
        if let Some(x) = v.get_mut(d as usize + k) {
            *x = None;
        }
    }
}

/// The dwords a memory instruction writes to its VGPRs (from its name; an image load's from its
/// channel mask, plus one for a residency status); 4 where the name does not say.
fn written_dwords(ins: &Inst, name: &str) -> usize {
    if ins.enc == Enc::Mimg {
        return (ins.mimg_dmask().count_ones() as usize).max(1) + (ins.mimg_tfe_lwe() != 0) as usize;
    }
    let tail = name.rsplit('_').next().unwrap_or("");
    let n: usize = match tail {
        "x" | "dword" | "b32" | "u8" | "i8" | "u16" | "i16" | "ubyte" | "sbyte" | "ushort" | "sshort" | "byte" | "short" | "f32" | "u32" | "i32" => 1,
        "xy" | "dwordx2" | "b64" | "f64" | "u64" | "i64" => 2,
        "xyz" | "dwordx3" | "b96" => 3,
        "xyzw" | "dwordx4" | "b128" => 4,
        _ => 4,
    };
    // (ds_read2: two of them; a 16-bit format load packs two channels a dword.)
    let n = if name.starts_with("ds_read2") { 2 * n } else { n };
    if name.contains("_d16_") { n.div_ceil(2) } else { n }
}

fn sconst(ins: &Inst, code: u16, s: &[Option<i64>; 128]) -> Option<i64> {
    match code {
        0..=105 => s[code as usize],
        106..=127 => s[code as usize],
        128..=192 => Some(code as i64 - 128),
        193..=208 => Some(-(code as i64 - 192)),
        OP_LITERAL => ins.lit.map(|l| l as i64),
        _ => None,
    }
}

/// A source of a VALU instruction, with an SDWA byte select of the ids.
fn src(ins: &Inst, i: usize, v: &[Option<Val>; 256], s: &[Option<i64>; 128]) -> Option<Val> {
    let (code, sel) = match ins.ext {
        Ext::Sdwa(d) if ins.enc != Enc::Vop3 => {
            let (c, scalar, sel) = if i == 0 { (d & 0xFF, d >> 23 & 1 != 0, d >> 16 & 7) } else { ((ins.w0 >> 9) & 0xFF, d >> 31 & 1 != 0, d >> 24 & 7) };
            (if scalar { c as u16 } else { OP_VGPR0 + c as u16 }, sel)
        }
        Ext::None => (ins.src(i), 6),
        _ => return None,
    };
    let val = if code >= OP_VGPR0 { v[(code - OP_VGPR0) as usize]? } else { Val::Aff(Aff::k(sconst(ins, code, s)?)) };
    match (val, sel) {
        (x, 6) => Some(x),
        (Val::Ids, 0) => Some(Val::Aff(Aff { rel: 1, cp: 0, c: 0 })),
        (Val::Ids, 1) => Some(Val::Aff(Aff { rel: 0, cp: 1, c: 0 })),
        (Val::Aff(a), sel) => {
            let k = a.konst()?;
            let sh = [0, 8, 16, 24, 0, 16][sel as usize % 6];
            let mask = if sel < 4 { 0xFF } else { 0xFFFF };
            Some(Val::Aff(Aff::k((k >> sh) & mask)))
        }
        _ => None,
    }
}

fn valu(ins: &Inst, name: &str, v: &[Option<Val>; 256], s: &[Option<i64>; 128]) -> Option<Val> {
    if ins.enc == Enc::Vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_omod() != 0 || ins.vop3_clamp()) {
        return None;
    }
    let name = name.strip_suffix("_e64").unwrap_or(name);
    let aff = |i: usize| match src(ins, i, v, s)? {
        Val::Aff(a) => Some(a),
        Val::Ids => None,
    };
    let k = |i: usize| aff(i)?.konst();
    let a = match name {
        "v_mov_b32" => return src(ins, 0, v, s),
        "v_and_b32" => {
            let (x, m) = match (src(ins, 0, v, s)?, src(ins, 1, v, s)?) {
                (Val::Ids, Val::Aff(m)) | (Val::Aff(m), Val::Ids) => (Val::Ids, m.konst()?),
                (Val::Aff(a), Val::Aff(b)) => return Some(Val::Aff(Aff::k(a.konst()? & b.konst()?))),
                _ => return None,
            };
            match (x, m) {
                (Val::Ids, 0xFF) => Aff { rel: 1, cp: 0, c: 0 },
                _ => return None,
            }
        }
        "v_bfe_u32" => match (src(ins, 0, v, s)?, k(1)?, k(2)?) {
            (Val::Ids, 0, 8) => Aff { rel: 1, cp: 0, c: 0 },
            (Val::Ids, 8, 5) => Aff { rel: 0, cp: 1, c: 0 },
            _ => return None,
        },
        "v_lshrrev_b32" => match (k(0)?, src(ins, 1, v, s)?) {
            (8, Val::Ids) => Aff { rel: 0, cp: 1, c: 0 },
            _ => return None,
        },
        "v_add_u32" | "v_add_nc_u32" => aff(0)?.add(aff(1)?),
        "v_add3_u32" => aff(0)?.add(aff(1)?).add(aff(2)?),
        "v_sub_u32" | "v_sub_nc_u32" => aff(0)?.add(aff(1)?.scale(-1)),
        "v_subrev_u32" | "v_subrev_nc_u32" => aff(1)?.add(aff(0)?.scale(-1)),
        "v_mul_u32_u24" | "v_mul_lo_u32" => mul(aff(0)?, aff(1)?)?,
        "v_mad_u32_u24" => mul(aff(0)?, aff(1)?)?.add(aff(2)?),
        "v_lshlrev_b32" => aff(1)?.scale(1 << k(0)?.clamp(0, 31)),
        "v_lshl_add_u32" => aff(0)?.scale(1 << k(1)?.clamp(0, 31)).add(aff(2)?),
        "v_add_lshl_u32" => aff(0)?.add(aff(1)?).scale(1 << k(2)?.clamp(0, 31)),
        _ => return None,
    };
    Some(Val::Aff(a))
}

fn mul(a: Aff, b: Aff) -> Option<Aff> {
    match (a.konst(), b.konst()) {
        (Some(x), _) => Some(b.scale(x)),
        (_, Some(y)) => Some(a.scale(y)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Mods, Src::*};

    /// A title's hull program, its slot addresses as it computes them: control points at
    /// 0x280 * rel + 0xa0 * cp (up to 148 bytes in), constants at 0x8000 - 0x60 * (rel + 1).
    fn race_hull() -> Vec<Inst> {
        let mut a = Asm::new();
        a.vop3("v_bfe_u32", 26, &[V(1), I(8), I(5)], Mods::default());
        a.vop2("v_and_b32", 27, L(0xFF), 1);
        a.vop2("v_mul_u32_u24", 19, L(0xA0), 26);
        a.vop3("v_mad_u32_u24", 28, &[L(0x280), V(27), V(19)], Mods::default());
        a.mubuf("buffer_store_dwordx4", 11, 28, 84, S(2), 68, true, false);
        a.mubuf("buffer_store_dwordx3", 23, 28, 84, S(2), 136, true, false);
        a.mubuf("buffer_store_dword", 12, 28, 84, S(2), 0, true, false);
        a.vop2("v_add_u32", 4, I(1), 27);
        a.vop2("v_mul_u32_u24", 5, I(24), 27);
        a.vop2("v_mul_u32_u24", 4, L(0x60), 4);
        // (The factors go to the factor ring, s4: not the slot's.)
        a.mubuf("buffer_store_dwordx4", 0, 5, 8, S(4), 0, true, false);
        a.vop2("v_sub_u32", 4, L(0x8000), 4);
        for off in [0, 16, 32, 48, 64, 80] {
            a.mubuf("buffer_store_dword", 16, 4, 84, S(2), off, true, false);
        }
        a.end();
        crate::decode_program(&a.words()).unwrap()
    }

    #[test]
    fn a_hull_of_640_byte_patches_keeps_44_of_63_in_a_32_kib_slot() {
        let l = layout(&race_hull(), 2);
        assert_eq!(l.unknown, 0);
        assert_eq!(l.stores.len(), 9, "{l:?}");
        assert_eq!(l.stores[1], Store { at: Aff { rel: 0x280, cp: 0xA0, c: 136 }, size: 12 });
        assert_eq!(l.stores[3], Store { at: Aff { rel: -0x60, cp: 0, c: 0x8000 - 0x60 }, size: 4 });
        // 640 p - 12 <= 0x8000 - 96 p: 44 patches.
        assert_eq!(l.fits(63, 4, 0x8000), Some(44));
        assert_eq!(l.fits(32, 4, 0x8000), Some(32));
    }

    #[test]
    fn a_hull_whose_patches_fit_keeps_them_all() {
        // 192 bytes a patch (4 points of 48) from the slot's start: 63 in 12 KiB.
        let mut a = Asm::new();
        a.vop3("v_bfe_u32", 3, &[V(1), I(8), I(5)], Mods::default());
        a.vop2("v_mul_u32_u24", 2, L(0x30), 3);
        a.vop2("v_and_b32", 14, L(0xFF), 1);
        a.vop3("v_mad_u32_u24", 11, &[L(0xC0), V(14), V(2)], Mods::default());
        a.mubuf("buffer_store_dwordx4", 4, 11, 12, S(2), 32, true, false);
        a.end();
        let l = layout(&crate::decode_program(&a.words()).unwrap(), 2);
        assert_eq!(l.fits(63, 4, 0x8000), Some(63));
    }

    #[test]
    fn a_store_whose_address_is_not_followed_leaves_the_count_as_it_is() {
        let mut a = Asm::new();
        a.vop2("v_and_b32", 27, L(0xFF), 1);
        a.vop2("v_mul_f32", 28, L(0x280), 27);
        a.mubuf("buffer_store_dword", 12, 28, 84, S(2), 0, true, false);
        a.end();
        let l = layout(&crate::decode_program(&a.words()).unwrap(), 2);
        assert_eq!(l.unknown, 1);
        assert_eq!(l.fits(63, 4, 0x8000), None);
    }

    #[test]
    fn a_one_dword_load_leaves_the_registers_after_it_alone() {
        // (A title's hull program loads into v23 with v26 holding the point id.)
        let mut a = Asm::new();
        a.vop3("v_bfe_u32", 26, &[V(1), I(8), I(5)], Mods::default());
        a.vop2("v_and_b32", 27, L(0xFF), 1);
        a.mubuf("buffer_load_format_x", 23, 0, 20, I(0), 0, false, true);
        a.ds("ds_read_b32", 24, 15, 0, 0, 12);
        a.vop2("v_mul_u32_u24", 19, L(0xA0), 26);
        a.vop3("v_mad_u32_u24", 28, &[L(0x280), V(27), V(19)], Mods::default());
        a.mubuf("buffer_store_dword", 12, 28, 84, S(2), 0, true, false);
        a.end();
        let l = layout(&crate::decode_program(&a.words()).unwrap(), 2);
        assert_eq!(l.stores, vec![Store { at: Aff { rel: 0x280, cp: 0xA0, c: 0 }, size: 4 }], "{l:?}");
    }

    #[test]
    fn an_sdwa_byte_of_the_ids_is_the_patch_or_the_point() {
        // As a title has it: v_mul_u32_u24 v19, vcc_lo, v1 sdwa(src1 b0), vcc_lo = 0x160.
        let mut a = Asm::new();
        a.sopk("s_movk_i32", crate::OP_VCC_LO, 0x160);
        a.raw(&[(0x0B << 25) | (19 << 17) | (1 << 9) | 249, 0x6A | 1 << 23 | 6 << 16 | 0 << 24 | 6 << 8]);
        a.mubuf("buffer_store_dword", 12, 19, 84, S(2), 0, true, false);
        a.end();
        let l = layout(&crate::decode_program(&a.words()).unwrap(), 2);
        assert_eq!(l.stores, vec![Store { at: Aff { rel: 0x160, cp: 0, c: 0 }, size: 4 }], "{l:?}");
    }
}
