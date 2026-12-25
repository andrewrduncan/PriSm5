//! Where a program's computed memory reads start, as far as its scalar part says before it runs:
//! a walk over the scalar instructions with the draw's user data (`walk`), evaluating scalar
//! arithmetic, branches whose condition is known and scalar loads (memory through `read`), and
//! following which vector registers hold a scalar value or have one added in. At each vector
//! load whose address the lanes compute, the scalar base added into that address is a root (the
//! table, list or buffer the lanes index); every address a scalar load reads is noted too (the
//! records that lead there). A measurement aid: what it cannot evaluate it leaves unknown, and it
//! stops at a branch it cannot decide, never guessing a value.

use crate::{Enc, Ext, Inst, OP_NULL, OP_VCC_HI, OP_VCC_LO};
use std::collections::HashMap;

/// What `walk` found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Roots {
    /// 64-bit scalar bases added into the addresses of vector loads the lanes compute.
    pub vector_bases: Vec<u64>,
    /// Addresses scalar loads read (each load's first byte).
    pub scalar_reads: Vec<u64>,
    /// Why the walk ended: "end", "steps", or the instruction it could not decide.
    pub stopped: &'static str,
}

const STEPS: usize = 8000;
const OP_VGPR0: u16 = 256;
const OP_LITERAL: u16 = 255;

/// Walks `code` from its start with user SGPRs `user` at `user_base`; `read` gives the dword at a
/// guest address (None: not readable).
pub fn walk(code: &[Inst], user: &[u32], user_base: u16, read: &mut dyn FnMut(u64) -> Option<u32>) -> Roots {
    let at: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let mut s: [Option<u32>; 128] = [None; 128];
    for (k, &w) in user.iter().enumerate() {
        if let Some(r) = s.get_mut(user_base as usize + k) {
            *r = Some(w);
        }
    }
    let mut scc: Option<bool> = None;
    // Vector registers holding one scalar value in every lane, and those whose value has a known
    // scalar added in (the base of an address the lanes compute).
    let (mut uniform, mut based): (HashMap<u16, u32>, HashMap<u16, u32>) = (HashMap::new(), HashMap::new());
    let mut out = Roots { stopped: "steps", ..Default::default() };
    let mut k = 0usize;
    for _ in 0..STEPS {
        let Some(i) = code.get(k) else {
            out.stopped = "end";
            return out;
        };
        let name = i.name().unwrap_or("");
        k += 1;
        let val = |s: &[Option<u32>; 128], op: u16| -> Option<u32> {
            match op {
                0..=127 => s[op as usize],
                128..=192 => Some((op - 128) as u32),
                193..=208 => Some((-((op - 192) as i32)) as u32),
                OP_LITERAL => i.lit,
                _ => None,
            }
        };
        match i.enc {
            Enc::Sopp => {
                if i.is_endpgm() {
                    out.stopped = "end";
                    return out;
                }
                let take = match name {
                    "s_branch" => Some(true),
                    "s_cbranch_scc0" => scc.map(|c| !c),
                    "s_cbranch_scc1" => scc,
                    // (Some lane is running: a wave with none does nothing at all.)
                    "s_cbranch_execz" => Some(false),
                    "s_cbranch_execnz" => Some(true),
                    n if n.starts_with("s_cbranch") => None,
                    _ => Some(false),
                };
                match (take, i.branch_target()) {
                    (Some(true), Some(t)) => match at.get(&t) {
                        Some(&j) => k = j,
                        None => {
                            out.stopped = "branch outside the code";
                            return out;
                        }
                    },
                    (Some(_), _) => {}
                    (None, _) => {
                        out.stopped = name;
                        return out;
                    }
                }
            }
            Enc::Sopc => {
                let (a, b) = (val(&s, i.ssrc0()), val(&s, i.ssrc1()));
                scc = a.zip(b).and_then(|(a, b)| {
                    let (x, y) = (a as i32, b as i32);
                    Some(match name {
                        "s_cmp_eq_u32" | "s_cmp_eq_i32" => a == b,
                        "s_cmp_lg_u32" | "s_cmp_lg_i32" => a != b,
                        "s_cmp_lt_u32" => a < b,
                        "s_cmp_le_u32" => a <= b,
                        "s_cmp_gt_u32" => a > b,
                        "s_cmp_ge_u32" => a >= b,
                        "s_cmp_lt_i32" => x < y,
                        "s_cmp_le_i32" => x <= y,
                        "s_cmp_gt_i32" => x > y,
                        "s_cmp_ge_i32" => x >= y,
                        "s_bitcmp1_b32" => a >> (b & 31) & 1 != 0,
                        "s_bitcmp0_b32" => a >> (b & 31) & 1 == 0,
                        _ => return None,
                    })
                });
            }
            Enc::Sopk => {
                let d = i.sdst() as usize;
                let imm = i.simm16() as i16 as i32 as u32;
                if name.starts_with("s_cmpk") {
                    scc = None;
                } else if d < 128 {
                    s[d] = match name {
                        "s_movk_i32" => Some(imm),
                        "s_addk_i32" => s[d].map(|v| v.wrapping_add(imm)),
                        "s_mulk_i32" => s[d].map(|v| v.wrapping_mul(imm)),
                        _ => None,
                    };
                }
            }
            Enc::Sop1 => {
                let d = i.sdst() as usize;
                let a = val(&s, i.ssrc0());
                let wide = name.ends_with("_b64");
                if d < 127 {
                    match name {
                        "s_mov_b32" => s[d] = a,
                        "s_mov_b64" => {
                            s[d] = a;
                            s[d + 1] = if i.ssrc0() < 127 { s[i.ssrc0() as usize + 1] } else { a.map(|_| 0) };
                        }
                        "s_not_b32" => s[d] = a.map(|v| !v),
                        "s_bitset1_b32" => s[d] = s[d].zip(a).map(|(v, b)| v | 1 << (b & 31)),
                        "s_bitset0_b32" => s[d] = s[d].zip(a).map(|(v, b)| v & !(1 << (b & 31))),
                        _ => {
                            s[d] = None;
                            if wide {
                                s[d + 1] = None;
                            }
                        }
                    }
                }
            }
            Enc::Sop2 => {
                let d = i.sdst() as usize;
                let (a, b) = (val(&s, i.ssrc0()), val(&s, i.ssrc1()));
                let pair = |op: u16| -> Option<u64> { if op < 127 { s[op as usize].zip(s[op as usize + 1]).map(|(l, h)| l as u64 | (h as u64) << 32) } else { None } };
                if d >= 127 {
                    continue;
                }
                let v: Option<u32> = match name {
                    "s_add_u32" => a.zip(b).map(|(a, b)| {
                        let (r, c) = a.overflowing_add(b);
                        scc = Some(c);
                        r
                    }),
                    "s_addc_u32" => a.zip(b).zip(scc).map(|((a, b), c)| {
                        let r = a as u64 + b as u64 + c as u64;
                        scc = Some(r >> 32 != 0);
                        r as u32
                    }),
                    "s_sub_u32" => a.zip(b).map(|(a, b)| {
                        scc = Some(b > a);
                        a.wrapping_sub(b)
                    }),
                    "s_subb_u32" => a.zip(b).zip(scc).map(|((a, b), c)| {
                        let r = (a as u64).wrapping_sub(b as u64).wrapping_sub(c as u64);
                        scc = Some((b as u64 + c as u64) > a as u64);
                        r as u32
                    }),
                    "s_add_i32" => a.zip(b).map(|(a, b)| a.wrapping_add(b)),
                    "s_sub_i32" => a.zip(b).map(|(a, b)| a.wrapping_sub(b)),
                    "s_mul_i32" => a.zip(b).map(|(a, b)| a.wrapping_mul(b)),
                    "s_and_b32" => a.zip(b).map(|(a, b)| a & b),
                    "s_or_b32" => a.zip(b).map(|(a, b)| a | b),
                    "s_xor_b32" => a.zip(b).map(|(a, b)| a ^ b),
                    "s_andn2_b32" => a.zip(b).map(|(a, b)| a & !b),
                    "s_lshl_b32" => a.zip(b).map(|(a, b)| a << (b & 31)),
                    "s_lshr_b32" => a.zip(b).map(|(a, b)| a >> (b & 31)),
                    "s_ashr_i32" => a.zip(b).map(|(a, b)| ((a as i32) >> (b & 31)) as u32),
                    "s_min_u32" => a.zip(b).map(|(a, b)| a.min(b)),
                    "s_max_u32" => a.zip(b).map(|(a, b)| a.max(b)),
                    "s_cselect_b32" => scc.and_then(|c| if c { a } else { b }),
                    "s_pack_ll_b32_b16" => a.zip(b).map(|(a, b)| (a & 0xffff) | b << 16),
                    "s_bfe_u32" => a.zip(b).map(|(a, b)| {
                        let (off, w) = (b & 31, (b >> 16) & 0x7f);
                        if w == 0 { 0 } else { (a >> off) & (if w >= 32 { u32::MAX } else { (1 << w) - 1 }) }
                    }),
                    "s_lshl_b64" => {
                        let r = pair(i.ssrc0()).zip(b).map(|(p, b)| p << (b & 63));
                        s[d + 1] = r.map(|r| (r >> 32) as u32);
                        r.map(|r| r as u32)
                    }
                    _ => {
                        if name.ends_with("_b64") || name.ends_with("_u64") {
                            s[d + 1] = None;
                        }
                        None
                    }
                };
                s[d] = v;
            }
            Enc::Smem => {
                let base = i.smem_sbase();
                let off = i.smem_offset() as i64 + if i.smem_soffset() != OP_NULL { val(&s, i.smem_soffset()).map_or(i64::MIN, |v| v as i64) } else { 0 };
                let n = name.rsplit("dwordx").next().and_then(|x| x.parse::<usize>().ok()).filter(|_| name.contains("dwordx")).unwrap_or(1);
                let addr = if name.starts_with("s_buffer_load") {
                    s.get(base as usize).copied().flatten().zip(s.get(base as usize + 1).copied().flatten()).map(|(w0, w1)| w0 as u64 | ((w1 & 0xffff) as u64) << 32)
                } else if name.starts_with("s_load") {
                    s.get(base as usize).copied().flatten().zip(s.get(base as usize + 1).copied().flatten()).map(|(l, h)| l as u64 | (h as u64) << 32)
                } else {
                    None
                };
                let d = i.sdst() as usize;
                let addr = addr.filter(|_| off != i64::MIN).map(|a| a.wrapping_add(off as u64));
                if let Some(a) = addr {
                    out.scalar_reads.push(a);
                }
                for j in 0..n {
                    if d + j < 128 {
                        s[d + j] = addr.and_then(|a| read(a + 4 * j as u64));
                    }
                }
            }
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => {
                let d = i.vdst();
                let ext = !matches!(i.ext, Ext::None);
                let src = |n: usize| i.src(n);
                if i.enc == Enc::Vop3 && i.is_vop3b() {
                    let sd = i.vop3_sdst() as usize;
                    if sd < 128 {
                        s[sd] = None;
                    }
                }
                if name == "v_readfirstlane_b32" {
                    if (d as usize) < 128 {
                        s[d as usize] = None;
                    }
                    continue;
                }
                let scalar = |n: usize| -> Option<u32> { let o = src(n); if o < OP_VGPR0 { val(&s, o) } else { uniform.get(&(o - OP_VGPR0)).copied() } };
                let (u, b) = if ext {
                    (None, None)
                } else if name == "v_mov_b32" {
                    (scalar(0), None)
                } else if matches!(name, "v_add_u32" | "v_add_nc_u32" | "v_add_co_u32" | "v_add3_u32") {
                    let n = if name == "v_add3_u32" { 3 } else { 2 };
                    let pick = (0..n).find_map(|j| {
                        let o = src(j);
                        if o < OP_VGPR0 { if o < 128 { s[o as usize] } else { None } } else { based.get(&(o - OP_VGPR0)).copied() }
                    });
                    (None, pick)
                } else {
                    (None, None)
                };
                if i.enc == Enc::Vop1 || i.enc == Enc::Vop2 || i.enc == Enc::Vop3 {
                    // (VOPC writes VCC, not a vector register.)
                    if name.starts_with("v_cmp") {
                        s[OP_VCC_LO as usize] = None;
                        s[OP_VCC_HI as usize] = None;
                        continue;
                    }
                    match u {
                        Some(v) => {
                            uniform.insert(d, v);
                        }
                        None => {
                            uniform.remove(&d);
                        }
                    }
                    match b {
                        Some(v) => {
                            based.insert(d, v);
                        }
                        None => {
                            based.remove(&d);
                        }
                    }
                }
            }
            Enc::Vopc => {
                s[OP_VCC_LO as usize] = None;
                s[OP_VCC_HI as usize] = None;
            }
            Enc::Global | Enc::Flat => {
                if name.contains("load") {
                    let sa = i.flat_saddr();
                    let va = i.flat_addr();
                    let base = if sa >= 0x7c {
                        uniform.get(&(va + 1)).zip(based.get(&va)).map(|(&h, &l)| l as u64 | (h as u64) << 32)
                    } else {
                        s[sa as usize].zip(s[sa as usize + 1]).map(|(l, h)| l as u64 | (h as u64) << 32)
                    };
                    if let Some(b) = base {
                        out.vector_bases.push(b);
                    }
                    let n = name.rsplit("dwordx").next().and_then(|x| x.parse::<u16>().ok()).filter(|_| name.contains("dwordx")).unwrap_or(1);
                    for j in 0..n {
                        uniform.remove(&(i.vdst() + j));
                        based.remove(&(i.vdst() + j));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    /// A base read from a buffer whose descriptor is user data, then added into a lane's address
    /// and loaded through: the base is found, and so is the read that gave it.
    #[test]
    fn a_loaded_base_added_into_a_lane_address_is_a_root() {
        let mut a = Asm::new();
        a.sop1("s_mov_b32", 0, S(4));
        a.sop1("s_mov_b32", 1, S(5));
        // s_buffer_load_dwordx2 s[14:15], s[0:3], 0xc
        a.raw(&[0x3D << 26 | 9 << 18 | 14 << 6, (OP_NULL as u32) << 25 | 0xc]);
        a.vop2("v_add_u32", 5, S(14), 0);
        a.vop1("v_mov_b32", 6, S(15));
        // global_load_dword v1, v[5:6], off
        a.raw(&[0x37 << 26 | 12 << 18 | 2 << 14, 5 | 0x7d << 16 | 1 << 24]);
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        let names: Vec<&str> = code.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(names[2], "s_buffer_load_dwordx2");
        assert_eq!(names[5], "global_load_dword");
        let mem: HashMap<u64, u32> = [(0x1000_000c, 0x2000), (0x1000_0010, 0x800)].into_iter().collect();
        let r = walk(&code, &[0x1000_0000, 0], 4, &mut |a| mem.get(&a).copied());
        assert_eq!(r.scalar_reads, vec![0x1000_000c]);
        assert_eq!(r.vector_bases, vec![0x800_0000_2000]);
        assert_eq!(r.stopped, "end");
    }

    /// A branch on a condition only the lanes know ends the walk with what it found so far; one on
    /// a known condition is followed.
    #[test]
    fn branches_follow_known_conditions_and_stop_at_unknown_ones() {
        let mut a = Asm::new();
        a.sopc("s_cmp_eq_u32", S(9), I(0));
        a.sopp("s_cbranch_scc1", 1);
        a.end();
        a.end();
        let code = crate::decode_program(&a.words()).unwrap();
        assert_eq!(walk(&code, &[], 0, &mut |_| None).stopped, "s_cbranch_scc1");
        assert_eq!(walk(&code, &[0], 9, &mut |_| None).stopped, "end");
    }
}
