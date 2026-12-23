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
fn writes_sgpr(ins: &Inst, s: u16) -> bool {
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
    /// None for a program with computed jumps or calls (where they lead is not looked at here) or
    /// one that writes VGPRs by a number in M0.
    fn of(code: &'a [Inst]) -> Option<Origins<'a>> {
        if code.iter().any(|i| i.base_name().is_some_and(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64") || n.starts_with("v_movreld") || n.starts_with("v_movrelsd"))) {
            return None;
        }
        let targets: std::collections::HashSet<u32> = code.iter().filter_map(Inst::branch_target).collect();
        let starts = (0..code.len()).map(|k| targets.contains(&code[k].pc) || k > 0 && code[k - 1].branch_target().is_some()).collect();
        let mut back = vec![u32::MAX; code.len()];
        let mut low = u32::MAX;
        for (k, i) in code.iter().enumerate().rev() {
            low = low.min(i.branch_target().filter(|&t| t <= i.pc).unwrap_or(u32::MAX));
            back[k] = low;
        }
        Some(Origins { code, writes: code.iter().map(crate::analysis::written_vgprs).collect(), starts, back })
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
        if i.ext != crate::Ext::None || f.shift as u32 + f.width as u32 > 32 {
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
    use crate::asm::{Asm, Mods, Src::*};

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
    }
}
