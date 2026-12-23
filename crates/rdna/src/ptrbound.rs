//! How far past their base pointer a vertex program's global loads can read, from the program's own
//! address arithmetic: exact upper bounds or none.
//!
//! A pointer that the program reads at a computed offset (`global_load_* v, v_off, s[base]`) has no
//! size of its own, so the runtime binds it to the end of its mapping, at most 256 MiB, and every
//! draw places all of that (Astro Bot's Sky Garden: 97 vertex programs, ~4 ms a frame of
//! placements, rig run 8d35a686 run-astro-load-004515). Their offsets are mostly the vertex or
//! instance index times a stride plus a constant, sometimes masked. This follows each register's
//! value as an upper bound `vertex·V + instance·I + k·user[s] + c` (V, I: the largest vertex and
//! instance index of a draw; user[s]: a user SGPR's value), which the runtime evaluates per draw.
//!
//! Exact or nothing: an instruction that is not modelled makes everything it may write unknown,
//! and a pointer one of whose loads has an unknown offset has no bound. Arithmetic is 32-bit and
//! wraps; each bound carries the largest value any step towards it can take (`PtrBound::peak`), and
//! the runtime refuses a bound whose peak reaches 2^32.

use crate::analysis::{Plan, ResKind};
use crate::uniform::Cfg;
use crate::{Enc, Ext, Inst, HashMap};

/// An upper bound `vertex·V + instance·I + user.1·user[user.0] + c`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Lin {
    pub vertex: u64,
    pub instance: u64,
    pub user: Option<(u8, u64)>,
    pub c: u64,
}

/// Coefficients past this make a value unknown (no draw makes such a bound useful).
const BIG: u64 = 1 << 40;

impl Lin {
    fn konst(c: u64) -> Lin {
        Lin { c, ..Lin::default() }
    }

    fn ok(self) -> Option<Lin> {
        (self.vertex < BIG && self.instance < BIG && self.c < BIG && self.user.is_none_or(|u| u.1 < BIG)).then_some(self)
    }

    fn add(self, o: Lin) -> Option<Lin> {
        let user = match (self.user, o.user) {
            (None, u) | (u, None) => u,
            (Some((a, k)), Some((b, l))) if a == b => Some((a, k + l)),
            _ => return None,
        };
        Lin { vertex: self.vertex + o.vertex, instance: self.instance + o.instance, user, c: self.c + o.c }.ok()
    }

    fn scale(self, k: u64) -> Option<Lin> {
        if k >= BIG {
            return None;
        }
        Lin { vertex: self.vertex * k, instance: self.instance * k, user: self.user.map(|(r, u)| (r, u * k)), c: self.c * k }.ok()
    }

    /// An upper bound of the value shifted right by `k`: each term divided, rounded up.
    fn shr(self, k: u32) -> Lin {
        let d = |x: u64| x.div_ceil(1 << k);
        Lin { vertex: d(self.vertex), instance: d(self.instance), user: self.user.map(|(r, u)| (r, d(u))), c: d(self.c) }
    }

    /// A bound of both (each term's larger coefficient).
    fn max(self, o: Lin) -> Option<Lin> {
        let user = match (self.user, o.user) {
            (None, u) | (u, None) => u,
            (Some((a, k)), Some((b, l))) if a == b => Some((a, k.max(l))),
            _ => return None,
        };
        Some(Lin { vertex: self.vertex.max(o.vertex), instance: self.instance.max(o.instance), user, c: self.c.max(o.c) })
    }

    /// The bound for a draw whose largest vertex index is `v` and instance index `i`, with user
    /// data `user` (None: a user SGPR it names is not there, or it overflows).
    pub fn eval(&self, v: u64, i: u64, user: &[u32]) -> Option<u64> {
        let u = match self.user {
            Some((r, k)) => k.checked_mul(*user.get(r as usize)? as u64)?,
            None => 0,
        };
        self.vertex.checked_mul(v)?.checked_add(self.instance.checked_mul(i)?)?.checked_add(u)?.checked_add(self.c)
    }

    fn is_const(&self) -> Option<u64> {
        (self.vertex == 0 && self.instance == 0 && self.user.is_none()).then_some(self.c)
    }
}

/// One load's reach: one past the last byte it can read from the base (`size`), and the largest
/// value a step of its offset's arithmetic can take (`peak`; at 2^32 and more, a step may have
/// wrapped and `size` says nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtrBound {
    pub size: Lin,
    pub peak: Lin,
}

/// The bytes from its base that a pointer's loads (`bounds`) read for a draw, or None when one of
/// them may have wrapped or names user data that is not there.
pub fn reach(loads: &[PtrBound], v: u64, i: u64, user: &[u32]) -> Option<u64> {
    let mut most = 0;
    for b in loads {
        if b.peak.eval(v, i, user)? >= 1 << 32 {
            return None;
        }
        most = most.max(b.size.eval(v, i, user)?);
    }
    Some(most)
}

/// A register's value: unknown, or an upper bound and its peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Top,
    B(Lin, Lin),
}

impl Val {
    fn of(v: Option<Lin>, peak: Option<Lin>) -> Val {
        match (v, peak) {
            (Some(v), Some(p)) => match p.max(v) {
                Some(p) => Val::B(v, p),
                None => Val::Top,
            },
            _ => Val::Top,
        }
    }

    fn konst(c: u64) -> Val {
        Val::B(Lin::konst(c), Lin::konst(c))
    }

    fn join(self, o: Val) -> Val {
        if self == o { self } else { Val::Top }
    }
}

/// SGPRs 0..128, VGPRs at 256 + n.
const REGS: usize = 512;
const VGPR: usize = 256;
const VCC: usize = 106;

type State = Vec<Val>;

fn read(st: &State, ins: &Inst, code: u16) -> Val {
    match code {
        0..=105 => st[code as usize],
        128..=192 => Val::konst(code as u64 - 128),
        crate::OP_LITERAL => ins.lit.map_or(Val::Top, |l| Val::konst(l as u64)),
        256..=511 => st[code as usize],
        _ => Val::Top,
    }
}

fn set(st: &mut State, r: usize, v: Val) {
    if r < REGS {
        st[r] = v;
    }
}

fn top(st: &mut State, from: usize, n: usize) {
    for r in from..(from + n).min(REGS) {
        st[r] = Val::Top;
    }
}

/// Binary operations on two bounds (None: unknown).
fn bin(a: Val, b: Val, f: impl Fn(Lin, Lin) -> Option<Lin>) -> Val {
    match (a, b) {
        (Val::B(x, p), Val::B(y, q)) => Val::of(f(x, y), p.max(q)),
        _ => Val::Top,
    }
}

/// `a` times `b`, one of them a constant.
fn mul(a: Val, b: Val) -> Val {
    bin(a, b, |x, y| match (x.is_const(), y.is_const()) {
        (Some(k), _) => y.scale(k),
        (_, Some(k)) => x.scale(k),
        _ => None,
    })
}

fn shl(a: Val, k: Val) -> Val {
    match k {
        Val::B(k, _) => match k.is_const() {
            Some(k) => mul(a, Val::konst(1 << (k & 31))),
            None => Val::Top,
        },
        Val::Top => Val::Top,
    }
}

fn shr(a: Val, k: Val) -> Val {
    match (a, k) {
        (Val::B(x, p), Val::B(k, _)) => match k.is_const() {
            Some(k) => Val::B(x.shr((k & 31) as u32), p),
            None => Val::Top,
        },
        _ => Val::Top,
    }
}

/// `a & b`: at most the constant one (or the smaller constant).
fn and(a: Val, b: Val) -> Val {
    let c = |v: Val| match v {
        Val::B(x, _) => x.is_const(),
        Val::Top => None,
    };
    match (c(a), c(b)) {
        (Some(x), Some(y)) => Val::konst(x.min(y)),
        (Some(m), _) | (_, Some(m)) => Val::konst(m),
        _ => Val::Top,
    }
}

fn add(a: Val, b: Val) -> Val {
    bin(a, b, Lin::add)
}

/// A bitfield of `w` bits (`w` the operand's low 5 bits).
fn field(w: Val) -> Val {
    match w {
        Val::B(w, _) => match w.is_const() {
            Some(w) => Val::konst((1u64 << (w & 31)) - 1),
            None => Val::Top,
        },
        Val::Top => Val::Top,
    }
}

/// Bytes a global load reads.
fn load_bytes(name: &str) -> u64 {
    if name.ends_with("dwordx4") {
        16
    } else if name.ends_with("dwordx3") {
        12
    } else if name.ends_with("dwordx2") {
        8
    } else {
        4
    }
}

/// The state after `ins`.
fn step(st: &mut State, ins: &Inst) {
    // (Promoted forms carry an `_e64` in the tables: the same operation.)
    let name = ins.name().unwrap_or("");
    let name = name.strip_suffix("_e64").unwrap_or(name);
    let plain = matches!(ins.ext, Ext::None);
    let s = |st: &State, i: usize| read(st, ins, ins.src(i));
    match ins.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => {
            let vop3 = ins.enc == Enc::Vop3;
            let mods = vop3 && (ins.vop3_abs() != 0 || ins.vop3_neg() != 0 || ins.vop3_omod() != 0 || ins.vop3_clamp() || ins.vop3_opsel() != 0);
            let d = VGPR + ins.vdst() as usize;
            // (Whatever else: the VGPR and its neighbour, VCC, and an SGPR destination.)
            if name.contains("movrel") {
                top(st, VGPR, 256);
                return;
            }
            if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") || name.starts_with("v_cmp") {
                top(st, ins.vdst() as usize, 2);
                top(st, VCC, 2);
                return;
            }
            if vop3 && ins.is_vop3b() {
                top(st, ins.vop3_sdst() as usize, 2);
            }
            top(st, VCC, 2);
            let v = if !plain || mods {
                Val::Top
            } else {
                match name {
                    "v_mov_b32" => s(st, 0),
                    "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" | "v_or_b32" => add(s(st, 0), s(st, 1)),
                    "v_mul_u32_u24" | "v_mul_lo_u32" => mul(s(st, 0), s(st, 1)),
                    "v_lshlrev_b32" => shl(s(st, 1), s(st, 0)),
                    "v_lshrrev_b32" => shr(s(st, 1), s(st, 0)),
                    "v_and_b32" => and(s(st, 0), s(st, 1)),
                    "v_cndmask_b32" => match (s(st, 0), s(st, 1)) {
                        (Val::B(x, p), Val::B(y, q)) => Val::of(x.max(y), p.max(q)),
                        _ => Val::Top,
                    },
                    "v_mad_u32_u24" => add(mul(s(st, 0), s(st, 1)), s(st, 2)),
                    "v_lshl_add_u32" | "v_lshl_or_b32" => add(shl(s(st, 0), s(st, 1)), s(st, 2)),
                    "v_add_lshl_u32" => shl(add(s(st, 0), s(st, 1)), s(st, 2)),
                    "v_and_or_b32" => add(and(s(st, 0), s(st, 1)), s(st, 2)),
                    "v_bfe_u32" => field(s(st, 2)),
                    _ => Val::Top,
                }
            };
            top(st, d, 2);
            set(st, d, v);
        }
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            if name.contains("movrel") {
                top(st, 0, 128);
                return;
            }
            let d = ins.sdst() as usize;
            let ss = |st: &State, i: u16| read(st, ins, i);
            let v = match name {
                "s_mov_b32" => ss(st, ins.ssrc0()),
                "s_movk_i32" => match ins.simm16() {
                    k if k & 0x8000 == 0 => Val::konst(k as u64),
                    _ => Val::Top,
                },
                "s_add_u32" | "s_add_i32" | "s_or_b32" => add(ss(st, ins.ssrc0()), ss(st, ins.ssrc1())),
                "s_mul_i32" => mul(ss(st, ins.ssrc0()), ss(st, ins.ssrc1())),
                "s_lshl_b32" => shl(ss(st, ins.ssrc0()), ss(st, ins.ssrc1())),
                "s_lshr_b32" => shr(ss(st, ins.ssrc0()), ss(st, ins.ssrc1())),
                "s_and_b32" => and(ss(st, ins.ssrc0()), ss(st, ins.ssrc1())),
                "s_bfe_u32" => match ss(st, ins.ssrc1()) {
                    Val::B(x, _) => match x.is_const() {
                        Some(f) => field(Val::konst(f >> 16)),
                        None => Val::Top,
                    },
                    Val::Top => Val::Top,
                },
                _ => Val::Top,
            };
            top(st, d, 2);
            set(st, d, v);
        }
        Enc::Smem => top(st, ins.sdst() as usize, 16),
        Enc::Vop3p | Enc::Vintrp => top(st, VGPR + ins.vdst() as usize, 2),
        Enc::Vopc => top(st, VCC, 2),
        Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Global | Enc::Flat | Enc::Scratch => top(st, VGPR + ins.vdst() as usize, 5),
        Enc::Sopc | Enc::Sopp | Enc::Exp => {}
    }
}

/// Per resource of `plan` that is a pointer only read: the reach of each of its loads, when every
/// one of them has a bound. User-data word `k` (of `user_sgprs`) starts in SGPR `user_base + k`
/// (as `analysis::analyze`: 8 in merged and NGG stages); `vertex`: a vertex program, whose v5 and
/// v8 hold the vertex and instance index (`translate`'s inputs).
pub fn bounds(code: &[Inst], plan: &Plan, user_sgprs: u32, user_base: u32, vertex: bool) -> HashMap<usize, Vec<PtrBound>> {
    let mut entry = vec![Val::Top; REGS];
    for k in 0..user_sgprs {
        let r = (user_base + k) as usize;
        if r < VCC {
            let u = Lin { user: Some((k as u8, 1)), ..Lin::default() };
            entry[r] = Val::B(u, u);
        }
    }
    if vertex {
        let v = Lin { vertex: 1, ..Lin::default() };
        let i = Lin { instance: 1, ..Lin::default() };
        entry[VGPR + 5] = Val::B(v, v);
        entry[VGPR + 8] = Val::B(i, i);
    }
    let cfg = Cfg::new(code);
    let nb = cfg.starts.len();
    let mut at: Vec<Option<State>> = vec![None; nb + 1];
    if nb == 0 {
        return HashMap::default();
    }
    at[0] = Some(entry);
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let Some(mut st) = at[b].clone() else { continue };
        for ins in &code[cfg.starts[b]..cfg.end(b)] {
            step(&mut st, ins);
        }
        for &n in &cfg.succ[b] {
            if n >= nb {
                continue;
            }
            let next = match &at[n] {
                None => st.clone(),
                Some(o) => o.iter().zip(&st).map(|(a, b)| a.join(*b)).collect(),
            };
            if at[n].as_ref() != Some(&next) {
                at[n] = Some(next);
                work.push(n);
            }
        }
    }
    // The loads, from each block's state at its start.
    let mut out: HashMap<usize, Option<Vec<PtrBound>>> = HashMap::default();
    for b in 0..nb {
        let Some(mut st) = at[b].clone() else { continue };
        for ins in &code[cfg.starts[b]..cfg.end(b)] {
            if ins.enc == Enc::Global && ins.flat_saddr() != crate::OP_NULL {
                if let Some(&(r, _)) = plan.inst_res.get(&ins.pc) {
                    let name = ins.name().unwrap_or("");
                    let e = out.entry(r).or_insert_with(|| Some(Vec::new()));
                    let load = name.starts_with("global_load");
                    let off = ins.flat_offset();
                    match (load, off >= 0, st[VGPR + ins.flat_addr() as usize]) {
                        (true, true, Val::B(v, p)) => match v.add(Lin::konst(off as u64 + load_bytes(name))) {
                            Some(size) => {
                                if let (Some(list), Some(peak)) = (e.as_mut(), p.max(size)) {
                                    list.push(PtrBound { size, peak });
                                } else {
                                    *e = None;
                                }
                            }
                            None => *e = None,
                        },
                        _ => *e = None,
                    }
                }
            }
            step(&mut st, ins);
        }
    }
    out.into_iter()
        .filter(|(r, _)| plan.resources.get(*r).is_some_and(|x| x.kind == ResKind::Global && !x.written))
        .filter_map(|(r, l)| l.map(|mut l| {
            l.sort_unstable_by_key(|b| (b.size.c, b.size.vertex, b.size.instance));
            l.dedup();
            (r, l)
        }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    fn of(a: &Asm, user: u32) -> HashMap<usize, Vec<PtrBound>> {
        let code = crate::decode_program(&a.words()).unwrap();
        let plan = crate::analysis::analyze(&code, user as u16, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        bounds(&code, &plan, user, 0, true)
    }

    /// A vertex's 48-byte record and an instance's 16-byte one, 8 bytes in: the reach per draw.
    #[test]
    fn records_by_vertex_and_instance_reach_the_last_ones_end() {
        let mut a = Asm::new();
        a.vop2("v_mul_u32_u24", 0, I(48), 5);
        a.global("global_load_dwordx4", 10, 0, 0, Some(2), 8);
        a.vop2("v_lshlrev_b32", 1, I(4), 8);
        a.global("global_load_dword", 14, 1, 0, Some(4), 0);
        a.end();
        let b = of(&a, 8);
        let r = |res: usize| reach(&b[&res], 99, 3, &[0; 8]);
        // (Resources by first use: the vertices', then the instances'.)
        assert_eq!((r(0), r(1)), (Some(99 * 48 + 8 + 16), Some(3 * 16 + 4)));
    }

    /// A mask bounds an offset whatever it was made of; an offset loaded from memory has none.
    #[test]
    fn a_mask_bounds_and_a_loaded_offset_does_not() {
        let mut a = Asm::new();
        a.global("global_load_dword", 1, 0, 0, Some(6), 0); // v1 = loaded, unknown
        a.vop2("v_and_b32", 2, L(0xfff0), 1);
        a.global("global_load_dwordx2", 3, 2, 0, Some(2), 4);
        a.global("global_load_dword", 4, 1, 0, Some(4), 0);
        a.end();
        let b = of(&a, 8);
        assert_eq!(reach(&b[&1], 1 << 20, 0, &[0; 8]), Some(0xfff0 + 4 + 8));
        assert!(!b.contains_key(&2));
    }

    /// A user SGPR's value in the offset is the draw's; a step that may wrap refuses the bound.
    #[test]
    fn user_offsets_count_and_wrapping_refuses() {
        let mut a = Asm::new();
        a.vop3("v_mul_lo_u32", 0, &[V(5), L(0x100)], Default::default());
        a.vop2("v_add_u32", 0, S(6), 0);
        a.global("global_load_dword", 1, 0, 0, Some(2), 0);
        a.end();
        let b = of(&a, 8);
        let mut user = [0u32; 8];
        user[6] = 0x1000;
        assert_eq!(reach(&b[&0], 10, 0, &user), Some(10 * 0x100 + 0x1000 + 4));
        assert_eq!(reach(&b[&0], 1 << 24, 0, &user), None);
    }

    /// A loop that changes the offset each time round leaves it unknown.
    #[test]
    fn an_offset_changed_in_a_loop_has_no_bound() {
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 0, V(5));
        a.vop2("v_add_u32", 0, I(16), 0); // loop head
        a.global("global_load_dword", 1, 0, 0, Some(2), 0);
        a.sopp("s_cbranch_scc1", 0xfffc); // back to the add
        a.end();
        assert!(of(&a, 8).is_empty());
    }
}
