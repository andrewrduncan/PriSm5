//! Values that a vertex program hands to its pixel program and that are the same all over a draw.
//!
//! NBA 2K27 packs the number of a draw (a user-data word of the vertex program) into the upper bits
//! of an exported parameter, next to an index of the instance. The pixel program takes it out of
//! the parameter again to find its material in a list. For the pixel program alone that is a value
//! only a lane knows; with the vertex program at hand the CPU can tell it before the draw runs.

use crate::{Enc, Inst, OP_EXEC_LO, OP_LITERAL, OP_VGPR0};
use crate::HashMap;

/// Bits [shift, shift + width) of a pixel input as its triangle's first vertex has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlatField {
    pub attr: u8,
    pub chan: u8,
    pub shift: u8,
    pub width: u8,
}

/// The bits of a user-data word that a `FlatField` holds: its number and the first of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UserField {
    pub word: u16,
    pub shift: u8,
}

/// The two sources of a VOP2 as operands: those of an SDWA form too, where it reads whole dwords as
/// they are and writes a whole one.
fn vop2_sources(ins: &Inst) -> Option<[u16; 2]> {
    if ins.enc != Enc::Vop2 {
        return (ins.ext == crate::Ext::None).then(|| [ins.src(0), ins.src(1)]);
    }
    match ins.ext {
        crate::Ext::None => Some([ins.src(0), ins.src(1)]),
        crate::Ext::Sdwa(d) => {
            // (DST_SEL and both SRC_SELs 6: the dword. No clamp, omod, sext, neg or abs.)
            const PLAIN: u32 = 6 << 8 | 6 << 16 | 6 << 24;
            const LOOKED_AT: u32 = 0x7F3F_E700;
            let of = |scalar: bool, n: u16| if scalar { n } else { OP_VGPR0 + n };
            (d & LOOKED_AT == PLAIN).then(|| [of(d >> 23 & 1 != 0, (d & 0xFF) as u16), of(d >> 31 != 0, (ins.w0 >> 9 & 0xFF) as u16)])
        }
        _ => None,
    }
}

/// A constant operand's value.
fn constant(ins: &Inst, op: u16) -> Option<u32> {
    match op {
        OP_LITERAL => ins.lit,
        128..=192 => Some(op as u32 - 128),
        _ => None,
    }
}

fn writes_exec(ins: &Inst) -> bool {
    ins.base_name().is_some_and(|n| n.contains("wrexec")) || crate::translate::writes_sgpr(ins, OP_EXEC_LO) || crate::translate::writes_sgpr(ins, OP_EXEC_LO + 1)
}

/// Whether an instruction writes SGPR `s`.
pub(crate) fn writes_sgpr(ins: &Inst, s: u16) -> bool {
    if ins.enc != Enc::Smem {
        return crate::translate::writes_sgpr(ins, s);
    }
    // (As many as the load reads: `translate::writes_sgpr` takes sixteen for every one.)
    let name = ins.base_name().unwrap_or("");
    let n = match name.rsplit("dword").next() {
        Some("") => 1,
        Some("x2") => 2,
        Some("x4") => 4,
        Some("x8") => 8,
        _ => 16,
    };
    (ins.sdst()..ins.sdst() + n).contains(&s)
}

/// A program and what a search for a register's origin needs to know of it.
struct Origins<'a> {
    code: &'a [Inst],
    writes: Vec<std::ops::Range<u16>>,
    /// Per instruction: a branch goes to it, or it follows one.
    starts: Vec<bool>,
    /// The lowest target of a branch backwards from each instruction or a later one.
    back: Vec<u32>,
}

impl<'a> Origins<'a> {
    /// None for a program with computed jumps or calls (where they lead is not looked at here).
    fn of(code: &'a [Inst]) -> Option<Origins<'a>> {
        if code.iter().any(|i| i.base_name().is_some_and(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"))) {
            return None;
        }
        // (A VGPR written by a number in M0 may be any: what one held before is lost behind it, and
        // no more. NBA 2K27's players look their material up long before such a write.)
        let writes = |i: &Inst| match i.base_name() {
            Some(n) if n.starts_with("v_movreld") || n.starts_with("v_movrelsd") => 0..256,
            _ => crate::analysis::written_vgprs(i),
        };
        let targets: std::collections::HashSet<u32> = code.iter().filter_map(Inst::branch_target).collect();
        let starts = (0..code.len()).map(|k| targets.contains(&code[k].pc) || k > 0 && code[k - 1].branch_target().is_some()).collect();
        let mut back = vec![u32::MAX; code.len()];
        let mut low = u32::MAX;
        for (k, i) in code.iter().enumerate().rev() {
            low = low.min(i.branch_target().filter(|&t| t <= i.pc).unwrap_or(u32::MAX));
            back[k] = low;
        }
        Some(Origins { code, writes: code.iter().map(writes).collect(), starts, back })
    }

    /// The instruction that VGPR `v` has its value from where instruction `at` reads it: the last
    /// one before it in its block, for the same lanes, or the only one in the program (a lane that
    /// did not run that one would read nothing defined).
    fn vgpr(&self, at: usize, v: u16) -> Option<usize> {
        let mut k = at;
        while k > 0 && !self.starts[k] {
            k -= 1;
            if self.writes[k].contains(&v) {
                return Some(k);
            }
            if writes_exec(&self.code[k]) {
                break;
            }
        }
        let mut all = (0..self.code.len()).filter(|&k| self.writes[k].contains(&v));
        all.next().filter(|_| all.next().is_none())
    }

    /// Whether SGPR `s` still holds what the program started with where instruction `at` reads it.
    fn untouched(&self, at: usize, s: u16) -> bool {
        // (A loop around it brings what follows it before it.)
        let end = if self.back[at] <= self.code[at].pc { self.code.len() } else { at };
        !self.code[..end].iter().any(|i| writes_sgpr(i, s))
    }

    /// The instruction that SGPR `s` has its value from where instruction `at` reads it: the last
    /// one before it, if every way to `at` leads through that one.
    fn sgpr(&self, at: usize, s: u16) -> Option<usize> {
        let k = (0..at).rev().find(|&k| writes_sgpr(&self.code[k], s))?;
        let (from, to) = (self.code[k].pc, self.code[at].pc);
        // (A branch over it, or a loop that brings a later write.)
        let over = self.code[..k].iter().any(|i| i.branch_target().is_some_and(|t| t > from && t <= to));
        let later = self.back[at] <= to && self.code[at..].iter().any(|i| writes_sgpr(i, s));
        (!over && !later && !self.code.iter().any(|i| i.base_name().is_some_and(|n| n.starts_with("s_movreld")))).then_some(k)
    }

    /// `below` for an operand that is an SGPR or a VGPR.
    fn operand_below(&self, at: usize, op: u16, bits: u8) -> bool {
        if let Some(v) = op.checked_sub(OP_VGPR0) {
            return self.below(at, v, bits);
        }
        let Some(k) = self.sgpr(at, op) else { return false };
        let i = &self.code[k];
        match i.base_name() {
            Some("s_and_b32") => [i.ssrc0(), i.ssrc1()].into_iter().filter_map(|o| constant(i, o)).any(|m| (m as u64) < 1 << bits),
            Some("s_lshr_b32") => constant(i, i.ssrc1()).is_some_and(|n| 32 - (n & 31) <= bits as u32),
            _ => false,
        }
    }

    /// `field` for an operand that is an SGPR or a VGPR.
    fn operand_field(&self, at: usize, op: u16, f: FlatField, users: std::ops::Range<u16>) -> Option<UserField> {
        if let Some(v) = op.checked_sub(OP_VGPR0) {
            return self.field(at, v, f, users);
        }
        if users.contains(&op) && self.untouched(at, op) {
            return Some(UserField { word: op - users.start, shift: f.shift });
        }
        let k = self.sgpr(at, op)?;
        let i = &self.code[k];
        match i.base_name()? {
            "s_mov_b32" => self.operand_field(k, i.ssrc0(), f, users),
            "s_lshl_b32" => {
                let n = (constant(i, i.ssrc1())? & 31) as u8;
                (n <= f.shift).then(|| self.operand_field(k, i.ssrc0(), FlatField { shift: f.shift - n, ..f }, users)).flatten()
            }
            "s_or_b32" => self.either(k, [i.ssrc0(), i.ssrc1()], f, users),
            _ => None,
        }
    }

    /// The field of `a | b`, instruction `at`'s operands, from the one that has it while the other
    /// ends below it.
    fn either(&self, at: usize, [a, b]: [u16; 2], f: FlatField, users: std::ops::Range<u16>) -> Option<UserField> {
        [(a, b), (b, a)].into_iter().find_map(|(has, low)| self.operand_below(at, low, f.shift).then(|| self.operand_field(at, has, f, users.clone())).flatten())
    }

    /// Whether a VGPR read by instruction `at` is below 1 << `bits` in every lane.
    fn below(&self, at: usize, v: u16, bits: u8) -> bool {
        let Some(k) = self.vgpr(at, v) else { return false };
        let i = &self.code[k];
        if i.ext != crate::Ext::None {
            return false;
        }
        let first = constant(i, i.src(0));
        match i.base_name() {
            Some("v_and_b32") => first.is_some_and(|m| (m as u64) < 1 << bits),
            Some("v_lshrrev_b32") => first.is_some_and(|n| 32 - (n & 31) <= bits as u32),
            _ => false,
        }
    }

    /// The user-data bits in bits [shift, shift + width) of VGPR `v` as instruction `at` reads it.
    fn field(&self, at: usize, v: u16, f: FlatField, users: std::ops::Range<u16>) -> Option<UserField> {
        let k = self.vgpr(at, v)?;
        let i = &self.code[k];
        if f.shift as u32 + f.width as u32 > 32 {
            return None;
        }
        // (NBA 2K27's players: the same packing in SGPRs, joined on the way to the export.)
        if i.base_name() == Some("v_or_b32") {
            return self.either(k, vop2_sources(i)?, f, users);
        }
        if i.ext != crate::Ext::None {
            return None;
        }
        let s = i.src(0);
        let of_user = |shift: u8| (users.contains(&s) && self.untouched(k, s)).then(|| UserField { word: s - users.start, shift });
        match i.base_name()? {
            "v_mov_b32" => of_user(f.shift),
            // user word << n | something below the field
            "v_lshl_or_b32" => {
                let n = (constant(i, i.src(1))? & 31) as u8;
                let low = i.src(2).checked_sub(OP_VGPR0)?;
                (n <= f.shift && self.below(k, low, f.shift)).then(|| of_user(f.shift - n)).flatten()
            }
            // something below the field, by its mask | what holds the field
            "v_and_or_b32" => {
                let low = [i.src(0), i.src(1)].into_iter().filter_map(|o| constant(i, o)).any(|m| (m as u64) < 1 << f.shift);
                low.then(|| self.operand_field(k, i.src(2), f, users)).flatten()
            }
            _ => None,
        }
    }
}

/// Where a pixel program reads a pixel input's value at the first vertex back into an SGPR: the
/// v_readfirstlane_b32s by pc, each with the input's number and channel.
pub fn flat_reads(code: &[Inst]) -> HashMap<u32, (u8, u8)> {
    // (2: the first vertex's own value, no difference to it.)
    const P0: u16 = 2;
    let Some(o) = Origins::of(code) else { return HashMap::default() };
    let read = |k: usize| {
        let v = code[k].src(0).checked_sub(OP_VGPR0)?;
        let i = &code[o.vgpr(k, v)?];
        (i.enc == Enc::Vintrp && i.base_name() == Some("v_interp_mov_f32") && i.intrp_vsrc() == P0).then(|| (code[k].pc, (i.intrp_attr() as u8, i.intrp_chan() as u8)))
    };
    (0..code.len()).filter(|&k| code[k].base_name() == Some("v_readfirstlane_b32") && code[k].ext == crate::Ext::None).filter_map(read).collect()
}

/// The bits of the vertex program's user data that are `f` of its exported parameter `param`
/// (`f.attr` is the pixel program's number for it), for every vertex of a draw. The user data lies
/// in the `user_sgprs` SGPRs from `user_base` on.
pub fn exported(code: &[Inst], user_sgprs: u16, user_base: u16, param: u8, f: FlatField) -> Option<UserField> {
    let o = Origins::of(code)?;
    let mut found = None;
    for (k, i) in code.iter().enumerate() {
        if i.enc != Enc::Exp || i.exp_target() != 32 + param as u32 || i.exp_en() >> f.chan & 1 == 0 {
            continue;
        }
        if i.exp_compr() {
            return None;
        }
        let v = i.exp_src(f.chan as usize);
        let one = o.field(k, v, f, user_base..user_base + user_sgprs)?;
        // (Two exports of one parameter, each on its way through the program.)
        if found.is_some_and(|x| x != one) {
            return None;
        }
        found = Some(one);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Mods, Src, Src::*};

    /// `v15 = s[8 + 18] << 20 | v8 & mask`, exported as parameter 0, after what `before` adds.
    fn vertex(mask: u32, before: impl Fn(&mut Asm), after: impl Fn(&mut Asm)) -> Vec<Inst> {
        let mut a = Asm::new();
        before(&mut a);
        a.vop2("v_and_b32", 1, L(mask), 8);
        a.vop3("v_lshl_or_b32", 15, &[S(26), I(20), V(1)], Mods::default());
        after(&mut a);
        a.vop1("v_mov_b32", 1, I(0));
        a.raw(&[0xf800_0201, 0x0000_000f]); // exp param0, v15, off, off, off
        a.end();
        crate::decode_program(&a.words()).unwrap()
    }

    #[test]
    fn a_draw_number_in_a_parameter() {
        let f = FlatField { attr: 5, chan: 0, shift: 20, width: 12 };
        let find = |code: &[Inst], f| exported(code, 22, 8, 0, f);
        let none = |_: &mut Asm| {};
        let plain = vertex(0xF_FFFF, none, none);
        assert_eq!(find(&plain, f), Some(UserField { word: 18, shift: 0 }));
        assert_eq!(find(&plain, FlatField { shift: 24, width: 4, ..f }), Some(UserField { word: 18, shift: 4 }));
        // The part that differs from vertex to vertex, a channel and a parameter not exported.
        assert_eq!(find(&plain, FlatField { shift: 16, width: 16, ..f }), None);
        assert_eq!(find(&plain, FlatField { chan: 1, ..f }), None);
        assert_eq!(exported(&plain, 22, 8, 1, f), None);
        // Not user data (18 words of it, or the register written before).
        assert_eq!(exported(&plain, 18, 8, 0, f), None);
        assert_eq!(find(&vertex(0xF_FFFF, |a| a.sop1("s_mov_b32", 26, I(1)), none), f), None);
        assert_eq!(find(&vertex(0xF_FFFF, none, |a| a.sop1("s_mov_b32", 26, I(1))), f), Some(UserField { word: 18, shift: 0 }));
        // A load of two words next to it, and one of four over it.
        assert_eq!(find(&vertex(0xF_FFFF, |a| a.raw(&[0xf404_0604, 0xfa00_0000]), none), f), Some(UserField { word: 18, shift: 0 })); // s_load_dwordx2 s[24:25], s[8:9]
        assert_eq!(find(&vertex(0xF_FFFF, |a| a.raw(&[0xf408_0604, 0xfa00_0000]), none), f), None); // s_load_dwordx4 s[24:27], s[8:9]
        // A typed load of two components after it: next to it, and over it.
        assert_eq!(find(&vertex(0xF_FFFF, none, |a| a.raw(&[0xe9f1_1000, 0x8001_0c04])), f), Some(UserField { word: 18, shift: 0 })); // tbuffer_load_format_xy v12, v4, s[4:7]
        assert_eq!(find(&vertex(0xF_FFFF, none, |a| a.raw(&[0xe9f1_1000, 0x8001_0e04])), f), None); // the same to v14
        // The other part may reach into the field.
        assert_eq!(find(&vertex(0x1F_FFFF, none, none), f), None);
        // Written again for some of the lanes.
        let some = |a: &mut Asm| {
            a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(30));
            a.vop1("v_mov_b32", 15, I(0));
            a.sop1("s_mov_b64", crate::OP_EXEC_LO, S(32));
        };
        assert_eq!(find(&vertex(0xF_FFFF, none, some), f), None);
    }

    #[test]
    fn a_draw_number_packed_in_scalars() {
        const VCC: u16 = crate::OP_VCC_LO;
        let f = FlatField { attr: 0, chan: 0, shift: 20, width: 12 };
        // vcc_lo = s23 << 20; vcc_hi = s5 & mask; v13 = vcc_hi | vcc_lo; exp param0, v13
        let program = |mask: u32, sdwa: u32, first: &dyn Fn(&mut Asm), between: &dyn Fn(&mut Asm)| {
            let mut a = Asm::new();
            first(&mut a);
            a.sop2("s_lshl_b32", VCC, S(23), I(20));
            a.sop2("s_and_b32", VCC + 1, S(5), L(mask));
            between(&mut a);
            a.raw(&[0x381a_d4f9, sdwa]); // v_or_b32 v13, vcc_hi, vcc_lo sdwa
            a.raw(&[0xf800_0201, 0x0000_000d]); // exp param0, v13, off, off, off
            a.end();
            crate::decode_program(&a.words()).unwrap()
        };
        let find = |code: &[Inst]| exported(code, 16, 8, 0, f);
        let none = |_: &mut Asm| {};
        const WHOLE: u32 = 0x8686_066b;
        let plain = program(0xF_FFFF, WHOLE, &none, &none);
        assert!(plain.iter().any(|i| i.base_name() == Some("v_or_b32") && vop2_sources(i) == Some([VCC + 1, VCC])), "{plain:?}");
        assert_eq!(find(&plain), Some(UserField { word: 15, shift: 0 }));
        // The low part reaches into the field; a half of a source, a sign, a byte written.
        assert_eq!(find(&program(0x1F_FFFF, WHOLE, &none, &none)), None);
        for d in [0x8586_066b, 0x8685_066b, 0x868e_066b, 0x8686_056b, 0x9686_066b, 0x8686_266b] {
            assert_eq!(find(&program(0xF_FFFF, d, &none, &none)), None, "{d:#x}");
        }
        // The draw number overwritten before, and a part of the pair after.
        assert_eq!(find(&program(0xF_FFFF, WHOLE, &|a| a.sop1("s_mov_b32", 23, I(1)), &none)), None);
        assert_eq!(find(&program(0xF_FFFF, WHOLE, &none, &|a| a.sop1("s_mov_b32", VCC, I(1)))), None);
        // A branch over the shift: what the register holds then is not known.
        assert_eq!(find(&program(0xF_FFFF, WHOLE, &|a| a.raw(&[0xbf84_0001]), &none)), None); // s_cbranch_scc0 +1
        // One to the shift itself is no matter.
        assert_eq!(find(&program(0xF_FFFF, WHOLE, &|a| a.raw(&[0xbf84_0001, 0xbf80_0000]), &none)), Some(UserField { word: 15, shift: 0 }));
    }

    #[test]
    fn a_draw_number_joined_with_a_masked_index() {
        const VCC: u16 = crate::OP_VCC_LO;
        let f = FlatField { attr: 0, chan: 0, shift: 20, width: 12 };
        // vcc_lo = s26 << 20; v13 = v8 & mask | vcc_lo; exp param0, v13
        let find = |mask: Src, before: Option<u16>, f: FlatField| {
            let mut a = Asm::new();
            if let Some(s) = before {
                a.sop1("s_mov_b32", s, I(1));
            }
            a.sop2("s_lshl_b32", VCC, S(26), I(20));
            a.vop3("v_and_or_b32", 13, &[V(8), mask, S(VCC)], Mods::default());
            a.raw(&[0xf800_0201, 0x0000_000d]); // exp param0, v13, off, off, off
            a.end();
            exported(&crate::decode_program(&a.words()).unwrap(), 19, 8, 0, f)
        };
        assert_eq!(find(L(0xF_FFFF), None, f), Some(UserField { word: 18, shift: 0 }));
        // A mask that reaches into the field, one that is not a constant, the index itself.
        assert_eq!(find(L(0x1F_FFFF), None, f), None);
        assert_eq!(find(S(5), None, f), None);
        assert_eq!(find(L(0xF_FFFF), None, FlatField { shift: 0, width: 20, ..f }), None);
        // The draw number overwritten before.
        assert_eq!(find(L(0xF_FFFF), Some(26), f), None);
    }

    #[test]
    fn a_pixel_input_read_by_the_first_lane() {
        let read = |interp: u32, between: Option<u16>| {
            let mut a = Asm::new();
            a.raw(&[interp]);
            if let Some(v) = between {
                a.vop1("v_mov_b32", v, I(0));
            }
            a.vop1("v_readfirstlane_b32", 6, V(3));
            a.end();
            flat_reads(&crate::decode_program(&a.words()).unwrap()).into_values().next()
        };
        assert_eq!(read(0xc80e_0002, None), Some((0, 0))); // v_interp_mov_f32 v3, p0, attr0.x
        assert_eq!(read(0xc80e_0902, Some(4)), Some((2, 1))); // ... attr2.y
        assert_eq!(read(0xc80e_0000, None), None); // p10: a difference
        assert_eq!(read(0xc80e_0002, Some(3)), None);
        // A VGPR written by a number in M0: any, so nothing is known behind it, but all before it.
        let indexed = |first: bool| {
            let mut a = Asm::new();
            a.raw(&[0xc80e_0002]);
            if first {
                a.vop1("v_movreld_b32", 9, V(8));
            }
            a.vop1("v_readfirstlane_b32", 6, V(3));
            if !first {
                a.vop1("v_movreld_b32", 9, V(8));
            }
            a.end();
            flat_reads(&crate::decode_program(&a.words()).unwrap()).into_values().next()
        };
        assert_eq!((indexed(false), indexed(true)), (Some((0, 0)), None));
    }
}
